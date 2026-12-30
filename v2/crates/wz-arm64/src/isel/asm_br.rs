//! Clean-room AArch64 `asm_goto` / `asm_goto_with_outputs` (`Opcode::InlineAsmBr`)
//! lowering, template label substitution, regalloc operand builder, and emitter helper.
//!
//! Designed as a self-contained module ready to be wired into `MKind::InlineAsmBr`
//! (`vcode.rs` / `isel/mod.rs` / `emit.rs`) in ~10 lines:
//! 1. `isel/mod.rs`: call [`prepare_inline_asm_br`], attach `prepared.m_ops` and
//!    `prepared.steps` to `MKind::InlineAsmBr`, and record `cfg` edges to
//!    `prepared.fallthrough` + `prepared.label_targets`.
//! 2. `emit.rs`: resolve each `MBlock` target to its `enc::Label` and invoke
//!    [`emit_inline_asm_br_steps`].

#![allow(dead_code)]

use rustc_hash::FxHashMap;
use wz_asm::lexer::parse_numeric_label_ref;
use wz_ir::{AsmData, AsmOperandKind, BlockId, GlobalRef, Inst, TypeId};
use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass, VReg};

use crate::CodegenError;
use crate::abi::type_parts;
use crate::enc::{Assembler, Cond, Gpr, Label, Size};
use crate::regs::pv;
use crate::vcode::{AsmGpr, AsmStep, InlineAsmBrData, MKind, OpList};

use super::{
    ArgSlot, Lower, ParsedConstraint, VecMod, check_asm_out_type, default_gpr_size,
    default_vec_mod, parse_cond_code, parse_constraint, parse_statement, split_asm_operands,
};

/// Canonical internal assembler label prefix for `InlineAsmBr` block targets.
pub const ASM_BR_LABEL_PREFIX: &str = ".Lasm_br_";

/// Formats the internal assembler label name targeting IR block `block`.
#[inline]
pub fn format_asm_br_label(block: BlockId) -> String {
    format!("{ASM_BR_LABEL_PREFIX}{}", block.raw())
}

/// Target of a branch/call/ADR reference inside an AArch64 `InlineAsmBr` template.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AsmBrTarget {
    /// Index into `PreparedInlineAsmBr::label_targets` (targeting a successor `VBlock`).
    Block(u32),
    /// Internal numeric label (`1f`/`1b`) local to the inline asm template.
    Numeric { num: u32, forward: bool },
}

/// One parsed instruction or branch step inside an AArch64 `InlineAsmBr` template.
#[derive(Clone, Debug, PartialEq)]
pub enum AsmBrStep {
    /// Standard parsed AArch64 `AsmStep` (reuses existing `emit` step encoder).
    Step(AsmStep),
    /// Template-local numeric label definition (`1:`).
    NumericLabel(u32),
    /// `b` / `b.<cond>` to a block target or local numeric label.
    Branch { cond: Option<Cond>, target: AsmBrTarget },
    /// `bl` to a block target or local numeric label.
    Bl(AsmBrTarget),
    /// `cbz` / `cbnz` to a block target or local numeric label.
    Cbz {
        size: Size,
        nonzero: bool,
        rt: AsmGpr,
        target: AsmBrTarget,
    },
    /// `tbz` / `tbnz` to a block target or local numeric label.
    Tbz {
        rt: AsmGpr,
        bit: u8,
        nonzero: bool,
        target: AsmBrTarget,
    },
    /// `adr rd, target` loading the PC-relative address of a block target or local label.
    Adr { rd: AsmGpr, target: AsmBrTarget },
}

/// Fully prepared AArch64 `InlineAsmBr` payload ready for `MKind::InlineAsmBr`.
pub struct PreparedInlineAsmBr {
    pub steps: Vec<AsmBrStep>,
    pub m_ops: OpList,
    pub fallthrough: Option<BlockId>,
    pub label_targets: Vec<BlockId>,
    pub out_vregs: Vec<(VReg, TypeId)>,
    pub pure_asm: bool,
    pub nomem: bool,
    pub may_unwind: bool,
    pub noreturn: bool,
}

impl PreparedInlineAsmBr {
    /// Returns all IR successor blocks (`fallthrough` if present, followed by `label_targets`).
    pub fn all_successors(&self) -> Vec<BlockId> {
        let mut out =
            Vec::with_capacity(self.label_targets.len() + usize::from(self.fallthrough.is_some()));
        if let Some(ft) = self.fallthrough {
            out.push(ft);
        }
        out.extend_from_slice(&self.label_targets);
        out
    }
}

/// Lowers AArch64 `Opcode::InlineAsmBr` into [`PreparedInlineAsmBr`]:
/// - Parses `[fallthrough_or_INVALID, label_0, label_1, ...]` from `inst`.
/// - Builds full regalloc `OpList` (`Use`, `Def`, `EarlyClobber`, `Tied`, `CallClobberSet`).
/// - Substitutes `AsmOperandKind::Label(idx)` placeholders with `.Lasm_br_<block_id>` and
///   parses all `b`/`b.<cond>`/`bl`/`cbz`/`cbnz`/`tbz`/`tbnz`/`adr` branch steps.
pub fn prepare_inline_asm_br(
    lower: &mut Lower<'_>,
    inst: &Inst,
) -> Result<PreparedInlineAsmBr, CodegenError> {
    let asm: AsmData = lower
        .f
        .aux_asm
        .get(inst.aux as usize)
        .cloned()
        .ok_or_else(|| CodegenError::new("wz-arm64: invalid InlineAsmBr index".into()))?;
    let x18_free = !lower.mi.m.target.reserves_x18();

    let raw_ops = lower.f.inst_raw_operands(inst);
    let Some((&ft_raw, raw_labels)) = raw_ops.split_first() else {
        return Err(CodegenError::new(
            "wz-arm64: InlineAsmBr missing fallthrough/label operand words".into(),
        ));
    };
    let ft_bb = BlockId::new(ft_raw);
    let fallthrough = ft_bb.is_valid().then_some(ft_bb);
    let label_targets: Vec<BlockId> = raw_labels.iter().map(|&raw| BlockId::new(raw)).collect();

    let parsed_clobs = super::asm_late::parse_arm64_clobbers(
        &asm.clobbers,
        x18_free,
        lower.call_clobber_set(),
        "inline asm_br",
    )?;
    let (literal_gprs, literal_vecs) =
        super::asm_late::collect_template_literal_regs(&asm.template, x18_free);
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
            match parse_constraint(c, x18_free) {
                Ok(ParsedConstraint::FixedGpr(p, _)) => { explicit_fixed_gprs.insert(p); }
                Ok(ParsedConstraint::FixedVec(p, _)) => {
                    explicit_fixed_vecs.insert(p);
                    fixed_vecs_used.insert(p);
                }
                _ => {}
            }
        }
    }
    let in_low16_avoid = parsed_clobs.early_clobber_vecs.union(literal_vecs);
    let out_low16_avoid = parsed_clobs.explicit_clobber_vecs.union(in_low16_avoid);

    let pick_vreg_low16 = |used: &mut PRegSet, exclude: PRegSet| -> Result<PReg, CodegenError> {
        for n in 0..16u8 {
            let p = pv(n);
            if !used.contains(p) && !exclude.contains(p) {
                used.insert(p);
                return Ok(p);
            }
        }
        Err(CodegenError::unsupported(
            "inline asm_br exhausted available `vreg_low16` registers",
        ))
    };

    let mut o = OpList::default();
    let mut arg_slots: Vec<ArgSlot> = Vec::with_capacity(asm.operands.len());
    let mut out_vregs: Vec<(VReg, TypeId)> = Vec::new();
    let mut label_operand_map: FxHashMap<usize, (u32, String)> = FxHashMap::default();
    let mut label_name_to_idx: FxHashMap<String, u32> = FxHashMap::default();

    for (op_pos, op) in asm.operands.iter().enumerate() {
        match op {
            AsmOperandKind::In { constraint, value } => {
                let parsed = parse_constraint(constraint, x18_free)?;
                let expected_class = parsed.reg_class();
                let in_v = lower.asm_in_vreg(*value, expected_class, constraint)?;
                let ty = lower.ty(*value);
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
                    ParsedConstraint::AnyReg(_) => {
                        let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                        ArgSlot::Vec {
                            op_idx: idx,
                            default_mod: default_vec_mod(ty),
                        }
                    }
                    ParsedConstraint::VRegLow16 => {
                        let p = pick_vreg_low16(&mut fixed_vecs_used, in_low16_avoid)?;
                        let idx = o.push_unbounded(Operand::Use(in_v, Constraint::Fixed(p)));
                        ArgSlot::Vec {
                            op_idx: idx,
                            default_mod: default_vec_mod(ty),
                        }
                    }
                    ParsedConstraint::FixedVec(p, vm) => {
                        let idx = o.push_unbounded(Operand::Use(in_v, Constraint::Fixed(p)));
                        ArgSlot::Vec {
                            op_idx: idx,
                            default_mod: vm,
                        }
                    }
                    ParsedConstraint::ScratchGpr(_, _) | ParsedConstraint::ScratchVec(_, _) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br scratch register constraint `{constraint}`"
                        )));
                    }
                };
                arg_slots.push(slot);
            }
            AsmOperandKind::Out { constraint, ty } | AsmOperandKind::LateOut { constraint, ty } => {
                let is_late = matches!(op, AsmOperandKind::LateOut { .. });
                let parsed = parse_constraint(constraint, x18_free)?;
                check_asm_out_type(*ty, parsed.reg_class(), constraint)?;
                let (class, c, default_size, default_vm) = match parsed {
                    ParsedConstraint::AnyReg(cls) => {
                        (cls, Constraint::AnyReg, default_gpr_size(*ty), default_vec_mod(*ty))
                    }
                    ParsedConstraint::VRegLow16 => {
                        let p = pick_vreg_low16(&mut fixed_vecs_used, out_low16_avoid)?;
                        (RegClass::Vec128, Constraint::Fixed(p), Size::X, default_vec_mod(*ty))
                    }
                    ParsedConstraint::FixedGpr(p, sz) => {
                        (RegClass::Gpr64, Constraint::Fixed(p), sz, VecMod::D)
                    }
                    ParsedConstraint::FixedVec(p, vm) => {
                        (RegClass::Vec128, Constraint::Fixed(p), Size::X, vm)
                    }
                    ParsedConstraint::ScratchGpr(_, _) | ParsedConstraint::ScratchVec(_, _) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br scratch register constraint `{constraint}`"
                        )));
                    }
                };
                let out_v = lower.vc.new_vreg(class);
                let oper = if is_late {
                    Operand::Def(out_v, c)
                } else {
                    Operand::EarlyClobber(out_v, c)
                };
                let idx = o.push_unbounded(oper);
                if *ty != TypeId::VOID {
                    out_vregs.push((out_v, *ty));
                }
                if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr {
                        op_idx: idx,
                        default_size,
                    });
                } else {
                    arg_slots.push(ArgSlot::Vec {
                        op_idx: idx,
                        default_mod: default_vm,
                    });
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
                let parsed = parse_constraint(constraint, x18_free)?;
                let expected_class = parsed.reg_class();
                let in_v = lower.asm_in_vreg(*in_value, expected_class, constraint)?;
                check_asm_out_type(*out_ty, expected_class, constraint)?;
                let slot_ty = if *out_ty == TypeId::VOID {
                    lower.ty(*in_value)
                } else {
                    *out_ty
                };
                let (class, use_c, default_size, default_vm) = match parsed {
                    ParsedConstraint::AnyReg(cls) => (
                        cls,
                        Constraint::AnyReg,
                        default_gpr_size(slot_ty),
                        default_vec_mod(slot_ty),
                    ),
                    ParsedConstraint::VRegLow16 => {
                        let p = pick_vreg_low16(&mut fixed_vecs_used, out_low16_avoid)?;
                        (
                            RegClass::Vec128,
                            Constraint::Fixed(p),
                            Size::X,
                            default_vec_mod(slot_ty),
                        )
                    }
                    ParsedConstraint::FixedGpr(p, sz) => {
                        (RegClass::Gpr64, Constraint::Fixed(p), sz, VecMod::D)
                    }
                    ParsedConstraint::FixedVec(p, vm) => {
                        (RegClass::Vec128, Constraint::Fixed(p), Size::X, vm)
                    }
                    ParsedConstraint::ScratchGpr(_, _) | ParsedConstraint::ScratchVec(_, _) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br scratch register constraint `{constraint}`"
                        )));
                    }
                };
                let effective_in = if is_late {
                    in_v
                } else {
                    let copy_v = lower.vc.new_vreg(class);
                    lower.mov(copy_v, in_v);
                    copy_v
                };
                let use_idx = o.push_unbounded(Operand::Use(effective_in, use_c));
                let out_v = lower.vc.new_vreg(class);
                let def_c = match use_c {
                    Constraint::Fixed(p) => Constraint::Fixed(p),
                    _ => Constraint::Tied(usize::from(use_idx)),
                };
                o.push_unbounded(Operand::Def(out_v, def_c));
                if *out_ty != TypeId::VOID {
                    out_vregs.push((out_v, *out_ty));
                }
                if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr {
                        op_idx: use_idx,
                        default_size,
                    });
                } else {
                    arg_slots.push(ArgSlot::Vec {
                        op_idx: use_idx,
                        default_mod: default_vm,
                    });
                }
            }
            AsmOperandKind::Const(v) => arg_slots.push(ArgSlot::Const(*v)),
            AsmOperandKind::Sym(gref) => arg_slots.push(match *gref {
                GlobalRef::Func(id) => ArgSlot::Function(
                    *lower.mi.func_syms.get(id.index()).ok_or_else(|| {
                        CodegenError::new("wz-arm64: inline asm_br references invalid FuncId".into())
                    })?,
                ),
                GlobalRef::Data(id) => ArgSlot::Data(*lower.mi.data_syms.get(id.index()).ok_or_else(|| {
                    CodegenError::new("wz-arm64: inline asm_br references invalid DataId".into())
                })?),
            }),
            AsmOperandKind::Label(lbl_idx) => {
                let Some(&target_bb) = label_targets.get(*lbl_idx as usize) else {
                    return Err(CodegenError::new(format!(
                        "wz-arm64: InlineAsmBr label index {lbl_idx} out of bounds (len={})",
                        label_targets.len()
                    )));
                };
                let idx_u32 = u32::from(*lbl_idx);
                let formatted = format_asm_br_label(target_bb);
                label_name_to_idx.insert(formatted.clone(), idx_u32);
                label_operand_map.insert(op_pos, (idx_u32, formatted));
                arg_slots.push(ArgSlot::LabelPlaceholder);
            }
        }
    }

    super::asm_late::append_early_clobber_guards(
        &mut lower.vc, &mut o, x18_free,
        parsed_clobs.early_clobber_gprs, parsed_clobs.early_clobber_vecs,
        literal_gprs, literal_vecs, explicit_fixed_gprs, explicit_fixed_vecs,
    );
    if !parsed_clobs.clobber_set.is_empty() {
        o.clobbers = Some(parsed_clobs.clobber_set);
    }

    let substituted = substitute_label_placeholders(&asm.template, &label_operand_map);
    let steps = parse_arm64_br_template(&substituted, &arg_slots, &label_name_to_idx)?;

    for step in &steps {
        if let AsmBrStep::Step(ref s) = *step {
            super::asm_late::validate_arm64_asm_step(s, &o)?;
        }
    }

    Ok(PreparedInlineAsmBr {
        steps,
        m_ops: o,
        fallthrough,
        label_targets,
        out_vregs,
        pure_asm: asm.options.pure_asm,
        nomem: asm.options.nomem,
        may_unwind: asm.options.may_unwind,
        noreturn: asm.options.noreturn,
    })
}

/// Replaces `{N}` and `${N}` placeholders targeting `AsmOperandKind::Label` operands with
/// their canonical `.Lasm_br_<block_id>` label names.
pub fn substitute_label_placeholders(
    template: &str,
    label_operand_map: &FxHashMap<usize, (u32, String)>,
) -> String {
    if label_operand_map.is_empty() {
        return template.to_owned();
    }
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let is_dollar_brace =
            bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{';
        let is_brace = bytes[i] == b'{';
        if is_dollar_brace || is_brace {
            let start = if is_dollar_brace { i + 2 } else { i + 1 };
            if let Some(rel_end) = template[start..].find('}') {
                let inner = &template[start..start + rel_end];
                let idx_str = inner.split(':').next().unwrap_or("");
                if !idx_str.is_empty()
                    && idx_str.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(op_idx) = idx_str.parse::<usize>()
                    && let Some((_, lbl_name)) = label_operand_map.get(&op_idx)
                {
                    out.push_str(lbl_name);
                    i = start + rel_end + 1;
                    continue;
                }
            }
        }
        let ch = template[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_arm64_br_template(
    template: &str,
    slots: &[ArgSlot],
    label_name_to_idx: &FxHashMap<String, u32>,
) -> Result<Vec<AsmBrStep>, CodegenError> {
    let stripped = wz_asm::lexer::strip_comments(template, wz_asm::CommentStyle::Arm64)
        .map_err(|e| CodegenError::new(e.to_string()))?;
    let mut steps = Vec::new();

    for raw_line in stripped.lines() {
        for raw_stmt in raw_line.split(';') {
            let mut stmt = raw_stmt.trim();
            if stmt.is_empty() {
                continue;
            }
            while let Some(colon) = stmt.find(':') {
                let head = stmt[..colon].trim();
                if !head.is_empty() && head.bytes().all(|b| b.is_ascii_digit()) {
                    let num: u32 = head.parse().map_err(|_| {
                        CodegenError::unsupported(&format!("inline asm_br numeric label `{head}`"))
                    })?;
                    steps.push(AsmBrStep::NumericLabel(num));
                    stmt = stmt[colon + 1..].trim();
                } else {
                    break;
                }
            }
            if stmt.is_empty() {
                continue;
            }

            if let Some(br_step) = try_parse_arm64_br_stmt(stmt, slots, label_name_to_idx)? {
                steps.push(br_step);
                continue;
            }

            match parse_statement(stmt, slots)? {
                super::ParsedStmt::Step(step) => steps.push(AsmBrStep::Step(step)),
                super::ParsedStmt::Branch {
                    cond,
                    target: super::AsmLabelTarget::Numeric(label_num, forward),
                } => {
                    steps.push(AsmBrStep::Branch {
                        cond,
                        target: AsmBrTarget::Numeric {
                            num: label_num,
                            forward,
                        },
                    });
                }
                super::ParsedStmt::Bl {
                    target: super::AsmLabelTarget::Numeric(label_num, forward),
                } => {
                    steps.push(AsmBrStep::Bl(AsmBrTarget::Numeric {
                        num: label_num,
                        forward,
                    }));
                }
                super::ParsedStmt::Cbz {
                    size,
                    nonzero,
                    rt,
                    target: super::AsmLabelTarget::Numeric(label_num, forward),
                } => {
                    steps.push(AsmBrStep::Cbz {
                        size,
                        nonzero,
                        rt,
                        target: AsmBrTarget::Numeric {
                            num: label_num,
                            forward,
                        },
                    });
                }
                super::ParsedStmt::Adr {
                    rd,
                    target: super::AsmLabelTarget::Numeric(label_num, forward),
                } => {
                    steps.push(AsmBrStep::Adr {
                        rd,
                        target: AsmBrTarget::Numeric {
                            num: label_num,
                            forward,
                        },
                    });
                }
                super::ParsedStmt::Branch {
                    target: super::AsmLabelTarget::Named(name),
                    ..
                }
                | super::ParsedStmt::Bl {
                    target: super::AsmLabelTarget::Named(name),
                }
                | super::ParsedStmt::Cbz {
                    target: super::AsmLabelTarget::Named(name),
                    ..
                }
                | super::ParsedStmt::Adr {
                    target: super::AsmLabelTarget::Named(name),
                    ..
                } => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm_br named label target `{name}`"
                    )));
                }
            }
        }
    }
    Ok(steps)
}

fn resolve_arm64_target(
    tok: &str,
    label_name_to_idx: &FxHashMap<String, u32>,
) -> Option<AsmBrTarget> {
    let t = tok.trim();
    if let Some(&idx) = label_name_to_idx.get(t) {
        return Some(AsmBrTarget::Block(idx));
    }
    if let Some((num, forward)) = parse_numeric_label_ref(t) {
        return Some(AsmBrTarget::Numeric { num, forward });
    }
    None
}

fn try_parse_arm64_br_stmt(
    stmt: &str,
    slots: &[ArgSlot],
    label_name_to_idx: &FxHashMap<String, u32>,
) -> Result<Option<AsmBrStep>, CodegenError> {
    let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnem = sp.next().unwrap_or("").to_ascii_lowercase();
    let rest = sp.next().unwrap_or("").trim();
    if rest.is_empty() {
        return Ok(None);
    }
    let ops = split_asm_operands(rest);

    if mnem == "b" && ops.len() == 1 {
        if let Some(target) = resolve_arm64_target(ops[0], label_name_to_idx) {
            return Ok(Some(AsmBrStep::Branch { cond: None, target }));
        }
        return Ok(None);
    }
    if mnem == "bl" && ops.len() == 1 {
        if let Some(target) = resolve_arm64_target(ops[0], label_name_to_idx) {
            return Ok(Some(AsmBrStep::Bl(target)));
        }
        return Ok(None);
    }
    if ops.len() == 1
        && let Some(cond_s) = mnem
            .strip_prefix("b.")
            .or_else(|| (mnem.len() == 3 && mnem.starts_with('b')).then_some(&mnem[1..]))
        && let Some(cond) = parse_cond_code(cond_s)
    {
        if let Some(target) = resolve_arm64_target(ops[0], label_name_to_idx) {
            return Ok(Some(AsmBrStep::Branch {
                cond: Some(cond),
                target,
            }));
        }
        return Ok(None);
    }
    if matches!(mnem.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        if let Some(target) = resolve_arm64_target(ops[1], label_name_to_idx) {
            let (rt, size) = parse_asm_gpr_for_br(ops[0], slots)?;
            return Ok(Some(AsmBrStep::Cbz {
                size,
                nonzero: mnem == "cbnz",
                rt,
                target,
            }));
        }
        return Ok(None);
    }
    if matches!(mnem.as_str(), "tbz" | "tbnz") && ops.len() == 3 {
        if let Some(target) = resolve_arm64_target(ops[2], label_name_to_idx) {
            let (rt, _) = parse_asm_gpr_for_br(ops[0], slots)?;
            let bit_s = ops[1].trim().trim_start_matches('#');
            let bit: u8 = bit_s.parse().map_err(|_| {
                CodegenError::unsupported(&format!("inline asm_br `tbz`/`tbnz` bit `{bit_s}`"))
            })?;
            return Ok(Some(AsmBrStep::Tbz {
                rt,
                bit,
                nonzero: mnem == "tbnz",
                target,
            }));
        }
        return Ok(None);
    }
    if mnem == "adr" && ops.len() == 2 {
        if let Some(target) = resolve_arm64_target(ops[1], label_name_to_idx) {
            let (rd, _) = parse_asm_gpr_for_br(ops[0], slots)?;
            return Ok(Some(AsmBrStep::Adr { rd, target }));
        }
        return Ok(None);
    }

    Ok(None)
}

fn parse_asm_gpr_for_br(tok: &str, slots: &[ArgSlot]) -> Result<(AsmGpr, Size), CodegenError> {
    let t = tok.trim();
    if let Some(inner) = t
        .strip_prefix("${")
        .or_else(|| t.strip_prefix('{'))
        .and_then(|s| s.strip_suffix('}'))
    {
        let (idx_s, mod_s) = match inner.split_once(':') {
            Some((a, b)) => (a, Some(b)),
            None => (inner, None),
        };
        if let Ok(idx) = idx_s.parse::<usize>()
            && let Some(ArgSlot::Gpr {
                op_idx,
                default_size,
            }) = slots.get(idx)
        {
            let sz = match mod_s {
                Some("w") => Size::W,
                Some("x") => Size::X,
                _ => *default_size,
            };
            return Ok((AsmGpr::Op(*op_idx), sz));
        }
    }
    let (g, sz) = super::parse_fixed_gpr(t)?;
    Ok((AsmGpr::Fixed(g), sz))
}

/// Emits lowered AArch64 [`AsmBrStep`]s directly into `asm`, resolving [`AsmBrTarget::Block`]
/// through `block_labels` (`VBlock` `Label`s) and [`AsmBrTarget::Numeric`] through template-local labels.
pub fn emit_inline_asm_br_steps(
    asm: &mut Assembler,
    steps: &[AsmBrStep],
    block_labels: &[Label],
    resolve_gpr: &mut dyn FnMut(AsmGpr) -> Result<Gpr, CodegenError>,
    emit_std_step: &mut dyn FnMut(&mut Assembler, &AsmStep) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    struct Wrap<'a> {
        asm: &'a mut Assembler,
        resolve_gpr: &'a mut dyn FnMut(AsmGpr) -> Result<Gpr, CodegenError>,
        emit_std_step: &'a mut dyn FnMut(&mut Assembler, &AsmStep) -> Result<(), CodegenError>,
    }
    let mut w = Wrap {
        asm,
        resolve_gpr,
        emit_std_step,
    };
    emit_inline_asm_br_steps_ctx(
        &mut w,
        steps,
        block_labels,
        |c| c.asm,
        |c, r| (c.resolve_gpr)(r),
        |c, st| (c.emit_std_step)(c.asm, st),
    )
}

/// Context-parameterized variant of [`emit_inline_asm_br_steps`] allowing callers (such as
/// `Emitter`) to reuse their existing `AsmStep` emission method without splitting borrows.
pub fn emit_inline_asm_br_steps_ctx<C>(
    ctx: &mut C,
    steps: &[AsmBrStep],
    block_labels: &[Label],
    asm_mut: impl Fn(&mut C) -> &mut Assembler,
    resolve_gpr: impl Fn(&mut C, AsmGpr) -> Result<Gpr, CodegenError>,
    emit_std_step: impl Fn(&mut C, &AsmStep) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let mut numeric_defs: Vec<(u32, usize, Label)> = Vec::new();
    for (idx, st) in steps.iter().enumerate() {
        if let AsmBrStep::NumericLabel(n) = *st {
            numeric_defs.push((n, idx, asm_mut(ctx).new_label()));
        }
    }

    let resolve_target = |target: AsmBrTarget, pos: usize| -> Result<Label, CodegenError> {
        match target {
            AsmBrTarget::Block(idx) => block_labels.get(idx as usize).copied().ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-arm64: InlineAsmBr target label index {idx} out of bounds"
                ))
            }),
            AsmBrTarget::Numeric { num, forward } => {
                let found = if forward {
                    numeric_defs
                        .iter()
                        .find(|&&(n, p, _)| n == num && p > pos)
                        .map(|&(_, _, l)| l)
                } else {
                    numeric_defs
                        .iter()
                        .rev()
                        .find(|&&(n, p, _)| n == num && p < pos)
                        .map(|&(_, _, l)| l)
                };
                found.ok_or_else(|| {
                    let dir = if forward { 'f' } else { 'b' };
                    CodegenError::unsupported(&format!(
                        "inline asm_br undefined numeric label `{num}{dir}`"
                    ))
                })
            }
        }
    };

    let mut num_cursor = 0usize;
    for (idx, st) in steps.iter().enumerate() {
        match st {
            AsmBrStep::NumericLabel(_) => {
                let (_, _, lbl) = numeric_defs[num_cursor];
                num_cursor += 1;
                asm_mut(ctx).bind(lbl);
            }
            AsmBrStep::Step(step) => emit_std_step(ctx, step)?,
            AsmBrStep::Branch { cond, target } => {
                let lbl = resolve_target(*target, idx)?;
                let asm = asm_mut(ctx);
                match cond {
                    Some(c) => asm.b_cond(*c, lbl),
                    None => asm.b(lbl),
                }
            }
            AsmBrStep::Bl(target) => {
                let lbl = resolve_target(*target, idx)?;
                asm_mut(ctx).bl(lbl);
            }
            AsmBrStep::Cbz {
                size,
                nonzero,
                rt,
                target,
            } => {
                let r = resolve_gpr(ctx, *rt)?;
                let lbl = resolve_target(*target, idx)?;
                let asm = asm_mut(ctx);
                if *nonzero {
                    asm.cbnz(*size, r, lbl);
                } else {
                    asm.cbz(*size, r, lbl);
                }
            }
            AsmBrStep::Tbz {
                rt,
                bit,
                nonzero,
                target,
            } => {
                let r = resolve_gpr(ctx, *rt)?;
                let lbl = resolve_target(*target, idx)?;
                let asm = asm_mut(ctx);
                if *nonzero {
                    asm.tbnz(r, *bit, lbl);
                } else {
                    asm.tbz(r, *bit, lbl);
                }
            }
            AsmBrStep::Adr { rd, target } => {
                let r = resolve_gpr(ctx, *rd)?;
                let lbl = resolve_target(*target, idx)?;
                asm_mut(ctx).adr(r, lbl);
            }
        }
    }
    Ok(())
}

impl Lower<'_> {
    /// Lowers `Opcode::InlineAsmBr` into [`MKind::InlineAsmBr`] and registers its outputs
    /// (single or `TypeId::TOKEN` multi-output for `ExtractResult`).
    pub(crate) fn lower_inline_asm_br(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let prepared = prepare_inline_asm_br(self, inst)?;
        let fallthrough = prepared.fallthrough.map(|bb| self.edge(bb));
        let label_targets = prepared
            .label_targets
            .iter()
            .map(|&bb| self.edge(bb))
            .collect();
        let succ_count = self.cfg.blocks[self.cur as usize].succs.len();
        let needs_local_exit = succ_count == 1 && !prepared.m_ops.is_empty();
        let needs_trailing_trap = succ_count == 0 && prepared.m_ops.has_def();
        let local_exit = needs_local_exit || needs_trailing_trap;
        self.emit(
            MKind::InlineAsmBr(Box::new(InlineAsmBrData {
                steps: prepared.steps,
                fallthrough: if local_exit { None } else { fallthrough },
                label_targets,
                noreturn: prepared.noreturn && !needs_trailing_trap,
                local_exit,
            })),
            prepared.m_ops,
        );
        self.block_vconst_cache.clear();
        self.fconst_hoist.block_fconst_cache.clear();
        if inst.result.is_valid() {
            let ty = self.ty(inst.result);
            if ty == TypeId::TOKEN {
                if prepared.out_vregs.len() < 2 {
                    return Err(CodegenError::new(format!(
                        "wz-arm64: token inline asm_br requires >= 2 outputs, found {}",
                        prepared.out_vregs.len()
                    )));
                }
                let outs: Vec<VReg> = prepared.out_vregs.into_iter().map(|(v, _)| v).collect();
                self.multi_results.insert(inst.result, outs);
            } else {
                let parts = type_parts(ty)?;
                if parts.len() != prepared.out_vregs.len() {
                    return Err(CodegenError::new(format!(
                        "wz-arm64: inline asm_br output count {} does not match result type {ty}",
                        prepared.out_vregs.len()
                    )));
                }
                if !prepared.out_vregs.is_empty() {
                    let outs: Vec<VReg> = prepared.out_vregs.into_iter().map(|(v, _)| v).collect();
                    self.set(inst.result, outs);
                }
            }
        }
        if needs_local_exit {
            let target = self.cfg.blocks[self.cur as usize].succs[0];
            self.emit_jump(target, None)?;
        } else if needs_trailing_trap {
            self.emit(MKind::Trap { imm: 1 }, OpList::default());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::A64Inst;

    #[test]
    fn substitutes_arm64_label_placeholders_and_emits_branch_steps() {
        let mut map = FxHashMap::default();
        let lbl0 = format_asm_br_label(BlockId::new(2));
        let lbl1 = format_asm_br_label(BlockId::new(5));
        map.insert(0usize, (0u32, lbl0.clone()));
        map.insert(1usize, (1u32, lbl1.clone()));
        let sub = substitute_label_placeholders("cbz x0, ${0}; b {1}", &map);
        assert_eq!(sub, format!("cbz x0, {lbl0}; b {lbl1}"));

        let mut name_map = FxHashMap::default();
        name_map.insert(lbl0, 0);
        name_map.insert(lbl1, 1);
        let steps = parse_arm64_br_template("1: cbz x0, .Lasm_br_2; b.ne 1b; b .Lasm_br_5", &[], &name_map)
            .expect("must parse arm64 asm_br template");
        assert_eq!(steps.len(), 4);

        let mut asm = Assembler::new();
        let l0 = asm.new_label();
        let l1 = asm.new_label();
        emit_inline_asm_br_steps(
            &mut asm,
            &steps,
            &[l0, l1],
            &mut |g| match g {
                AsmGpr::Fixed(r) => Ok(r),
                AsmGpr::Op(_) => Ok(Gpr::new(0)),
            },
            &mut |_, _| Ok(()),
        )
        .unwrap();
        asm.bind(l0);
        asm.emit(A64Inst::Ret { rn: Gpr::LR });
        asm.bind(l1);
        asm.emit(A64Inst::Ret { rn: Gpr::LR });
        let out = asm.finish().unwrap();
        assert_eq!(out.code.len(), 20);
    }
}
