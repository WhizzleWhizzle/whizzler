//! Clean-room x86-64 `asm_goto` / `asm_goto_with_outputs` (`Opcode::InlineAsmBr`)
//! lowering, template label substitution, regalloc operand builder, and emitter helper.
//!
//! Designed as a self-contained module ready to be wired into `MKind::InlineAsmBr`
//! (`vcode.rs` / `isel/mod.rs` / `emit/scalar.rs`) in ~10 lines:
//! 1. `isel/mod.rs`: call [`prepare_inline_asm_br`], attach `prepared.m_ops` and
//!    `prepared.into_data(...)` to `MKind::InlineAsmBr`, and record `cfg` successor edges
//!    to `prepared.fallthrough` + `prepared.label_targets`.
//! 2. `emit/scalar.rs`: resolve each `MBlock` target to its `LabelId` and invoke
//!    [`emit_inline_asm_br_steps`].

#![allow(dead_code)]

use rustc_hash::FxHashMap;
use wz_asm::lexer::parse_numeric_label_ref;
use wz_ir::{AsmData, AsmOperandKind, BlockId, GlobalRef, Inst, TypeId};
use wz_regalloc::{Constraint, Operand, PRegSet, RegClass, VReg};

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Cc, Gpr, GprSize, KReg, LabelId, Mem, SymRef};
use crate::global_asm::parse_cc;
use crate::regs::{SCRATCH_VEC_IDX, preg_gpr, preg_k, preg_ymm, preg_zmm, vec_reg_of};
use crate::vcode::{
    AsmInst, AsmPrefixes, AsmRegRef, AsmZeroOp, MKind, def_any, use_any,
};

use super::{
    ArgSlot, LowerCtx, ParsedConstraint, ValRep, collect_literal_fixed_regs, parse_constraint,
    parse_gpr_name, parse_statement, reg_class_vec_width, strip_asm_comments,
    type_default_gpr_size,
};

/// Canonical internal assembler label prefix for `InlineAsmBr` block targets.
pub const ASM_BR_LABEL_PREFIX: &str = ".Lasm_br_";

/// Formats the internal assembler label name targeting IR block `block`.
#[inline]
pub fn format_asm_br_label(block: BlockId) -> String {
    format!("{ASM_BR_LABEL_PREFIX}{}", block.raw())
}

/// Target of a branch/call/RIP-relative reference inside an `InlineAsmBr` template.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AsmBrTarget {
    /// Index into `PreparedInlineAsmBr::label_targets` (targeting a successor `VBlock`).
    Block(u32),
    /// Internal numeric label (`1f`/`1b`) local to the inline asm template.
    Numeric { num: u32, forward: bool },
}

/// One parsed instruction or control-transfer step inside an x86-64 `InlineAsmBr` template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AsmBrStep {
    /// Standard parsed inline-asm instruction (reuses existing `emit_inline_asm` encoder).
    Inst(AsmInst),
    /// Function-local numeric label definition (`1:`).
    NumericLabel(u32),
    /// Unconditional jump (`jmp`) to a block target or local numeric label.
    Jmp(AsmBrTarget),
    /// Conditional jump (`jcc`) to a block target or local numeric label.
    Jcc { cc: Cc, target: AsmBrTarget },
    /// Direct call (`call`) to a block target or local numeric label.
    Call(AsmBrTarget),
    /// RIP-relative address load (`lea dst, [rip + target]`) of a block target or local label.
    LeaRip { dst: AsmRegRef, target: AsmBrTarget },
}

/// Fully prepared `InlineAsmBr` payload ready for `MKind::InlineAsmBr` emission and CFG wiring.
#[derive(Clone, Debug)]
pub struct PreparedInlineAsmBr {
    /// Parsed instruction & branch steps.
    pub steps: Vec<AsmBrStep>,
    /// Complete `wz-regalloc` operands (`Use`, `Def`, `EarlyClobber`, `Tied`, guards, `CallClobberSet`).
    pub m_ops: Vec<Operand>,
    /// Optional fallthrough IR block (`None` when `options.noreturn` is set).
    pub fallthrough: Option<BlockId>,
    /// Ordered IR successor blocks corresponding to `AsmOperandKind::Label(0..N)`.
    pub label_targets: Vec<BlockId>,
    /// Whether `options.noreturn` is active.
    pub noreturn: bool,
    /// Multi-output `(VReg, TypeId)` list when the instruction produces `TypeId::TOKEN`.
    pub token_out_vregs: Vec<(VReg, TypeId)>,
}

impl PreparedInlineAsmBr {
    /// Returns all unique IR successor blocks (`fallthrough` if present, followed by `label_targets`).
    pub fn all_successors(&self) -> Vec<BlockId> {
        let mut out = Vec::with_capacity(self.label_targets.len() + usize::from(self.fallthrough.is_some()));
        if let Some(ft) = self.fallthrough {
            out.push(ft);
        }
        out.extend_from_slice(&self.label_targets);
        out
    }
}

/// Lowers `Opcode::InlineAsmBr` into [`PreparedInlineAsmBr`]:
/// - Parses `[fallthrough_or_INVALID, label_0, label_1, ...]` from `inst` operands.
/// - Builds full regalloc `m_ops` with `Use` / `Def` / `EarlyClobber` / `Tied` / clobbers / literal guards.
/// - Substitutes `AsmOperandKind::Label(idx)` placeholders with `.Lasm_br_<block_id>` and resolves
///   all branch/call/RIP-relative references to [`AsmBrTarget::Block`].
pub fn prepare_inline_asm_br(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<PreparedInlineAsmBr, CodegenError> {
    let asm: AsmData = ctx
        .func
        .aux_asm
        .get(inst.aux as usize)
        .cloned()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid InlineAsmBr index".to_owned()))?;

    let raw_ops = ctx.func.inst_raw_operands(&inst);
    let Some((&ft_raw, raw_labels)) = raw_ops.split_first() else {
        return Err(CodegenError::new(
            "wz-x86_64: InlineAsmBr missing fallthrough/label operand words".to_owned(),
        ));
    };
    let ft_bb = BlockId::new(ft_raw);
    let fallthrough = ft_bb.is_valid().then_some(ft_bb);
    let label_targets: Vec<BlockId> = raw_labels.iter().map(|&raw| BlockId::new(raw)).collect();

    if !asm.options.nostack {
        ctx.has_inline_asm = true;
    }
    if !asm.options.preserves_flags {
        ctx.flush_carry_before_clobber();
    }

    let is_token_multi_out = inst.result.is_valid() && ctx.result_ty(inst) == TypeId::TOKEN;
    let result_vregs: Vec<VReg> = if inst.result.is_valid() && !is_token_multi_out {
        match ctx.val_reps[inst.result.index()] {
            ValRep::None => Vec::new(),
            ValRep::Single(v) => vec![v],
            ValRep::Pair(a, b) => vec![a, b],
            ValRep::Triple(..) => {
                return Err(CodegenError::unsupported(
                    "inline asm_br with triple-register result",
                ));
            }
        }
    } else {
        Vec::new()
    };
    let mut token_out_vregs: Vec<(VReg, TypeId)> = Vec::new();

    let parsed_clobs = super::asm_late::parse_x86_clobbers(&asm.clobbers, ctx, "inline asm_br")?;
    let mut clobber_set = parsed_clobs.clobber_set;
    let explicit_clobber_gprs = parsed_clobs.explicit_clobber_gprs;
    let early_clobber_gprs = parsed_clobs.early_clobber_gprs;

    let mut explicit_fixed_gprs = PRegSet::empty();
    let mut fixed_vec_banks: u32 = 0;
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
                Ok(ParsedConstraint::FixedGpr(g, _)) => {
                    explicit_fixed_gprs.insert(preg_gpr(g));
                }
                Ok(ParsedConstraint::FixedVec(p, _)) => {
                    if let Some((vr, _)) = vec_reg_of(p)
                        && vr.enc() < 32
                    {
                        fixed_vec_banks |= 1u32 << vr.enc();
                    }
                }
                _ => {}
            }
        }
    }
    let mut fixed_gprs_used = explicit_fixed_gprs;

    let mut m_ops: Vec<Operand> = Vec::new();
    let mut arg_slots: Vec<ArgSlot> = Vec::with_capacity(asm.operands.len());
    let mut label_operand_map: FxHashMap<usize, (u32, String)> = FxHashMap::default();
    let mut label_name_to_idx: FxHashMap<String, u32> = FxHashMap::default();
    let mut out_cursor = 0usize;

    let mut take_out_vreg = |class: RegClass, ctx: &mut LowerCtx<'_>| -> VReg {
        if let Some(&v) = result_vregs.get(out_cursor) {
            out_cursor += 1;
            v
        } else {
            out_cursor += 1;
            ctx.vcode.new_vreg(class)
        }
    };

    let implicit_abcd_avoid = super::asm_late::template_implicit_abcd_avoid(&asm.template);
    let pick_abcd = |used: &mut PRegSet, exclude: PRegSet| -> Result<Gpr, CodegenError> {
        for g in [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx] {
            let p = preg_gpr(g);
            if !used.contains(p) && !exclude.contains(p) && !implicit_abcd_avoid.contains(p) {
                used.insert(p);
                return Ok(g);
            }
        }
        Err(CodegenError::unsupported(
            "inline asm_br exhausted available `reg_abcd` registers",
        ))
    };

    for (op_pos, op) in asm.operands.iter().enumerate() {
        match op {
            AsmOperandKind::In { constraint, value } => {
                let parsed = parse_constraint(constraint, ctx)?;
                let in_v = ctx.val_reg(*value)?;
                let ty = ctx.val_ty(*value);
                let (c, slot) = match parsed {
                    ParsedConstraint::AnyReg(RegClass::Gpr64) => (
                        Constraint::AnyReg,
                        ArgSlot::Gpr {
                            op_idx: m_ops.len() as u16,
                            default_size: type_default_gpr_size(ty),
                        },
                    ),
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut fixed_gprs_used, early_clobber_gprs)?;
                        (
                            Constraint::Fixed(preg_gpr(g)),
                            ArgSlot::Gpr {
                                op_idx: m_ops.len() as u16,
                                default_size: type_default_gpr_size(ty),
                            },
                        )
                    }
                    ParsedConstraint::KReg { .. } | ParsedConstraint::FixedKReg(_) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br opmask constraint `{constraint}`"
                        )));
                    }
                    ParsedConstraint::FixedGpr(g, sz) => (
                        Constraint::Fixed(preg_gpr(g)),
                        ArgSlot::Gpr {
                            op_idx: m_ops.len() as u16,
                            default_size: sz,
                        },
                    ),
                    ParsedConstraint::AnyReg(cls) => (
                        Constraint::AnyReg,
                        ArgSlot::Vec {
                            op_idx: m_ops.len() as u16,
                            default_width: reg_class_vec_width(cls),
                        },
                    ),
                    ParsedConstraint::FixedVec(p, cls) => (
                        Constraint::Fixed(p),
                        ArgSlot::Vec {
                            op_idx: m_ops.len() as u16,
                            default_width: reg_class_vec_width(cls),
                        },
                    ),
                };
                m_ops.push(Operand::Use(in_v, c));
                arg_slots.push(slot);
            }
            AsmOperandKind::Out { constraint, ty } | AsmOperandKind::LateOut { constraint, ty } => {
                let is_late = matches!(op, AsmOperandKind::LateOut { .. });
                let parsed = parse_constraint(constraint, ctx)?;
                let (class, c, default_size) = match parsed {
                    ParsedConstraint::AnyReg(cls) => {
                        (cls, Constraint::AnyReg, type_default_gpr_size(*ty))
                    }
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut fixed_gprs_used, explicit_clobber_gprs)?;
                        (
                            RegClass::Gpr64,
                            Constraint::Fixed(preg_gpr(g)),
                            type_default_gpr_size(*ty),
                        )
                    }
                    ParsedConstraint::FixedGpr(g, sz) => {
                        (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), sz)
                    }
                    ParsedConstraint::FixedVec(p, cls) => {
                        (cls, Constraint::Fixed(p), GprSize::B64)
                    }
                    ParsedConstraint::KReg { .. } | ParsedConstraint::FixedKReg(_) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br opmask constraint `{constraint}`"
                        )));
                    }
                };
                let out_v = take_out_vreg(class, ctx);
                if is_token_multi_out {
                    token_out_vregs.push((out_v, *ty));
                }
                let idx = m_ops.len() as u16;
                if is_late {
                    m_ops.push(Operand::Def(out_v, c));
                } else {
                    m_ops.push(Operand::EarlyClobber(out_v, c));
                }
                if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr {
                        op_idx: idx,
                        default_size,
                    });
                } else {
                    arg_slots.push(ArgSlot::Vec {
                        op_idx: idx,
                        default_width: reg_class_vec_width(class),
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
                let is_in_late_out = matches!(op, AsmOperandKind::InLateOut { .. });
                let parsed = parse_constraint(constraint, ctx)?;
                let in_v = ctx.val_reg(*in_value)?;
                let (class, use_c, default_size) = match parsed {
                    ParsedConstraint::AnyReg(cls) => {
                        (cls, Constraint::AnyReg, type_default_gpr_size(*out_ty))
                    }
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut fixed_gprs_used, explicit_clobber_gprs)?;
                        (
                            RegClass::Gpr64,
                            Constraint::Fixed(preg_gpr(g)),
                            type_default_gpr_size(*out_ty),
                        )
                    }
                    ParsedConstraint::FixedGpr(g, sz) => {
                        (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), sz)
                    }
                    ParsedConstraint::FixedVec(p, cls) => {
                        (cls, Constraint::Fixed(p), GprSize::B64)
                    }
                    ParsedConstraint::KReg { .. } | ParsedConstraint::FixedKReg(_) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm_br opmask constraint `{constraint}`"
                        )));
                    }
                };
                let effective_in_v = if is_in_late_out {
                    in_v
                } else {
                    let copy_v = ctx.vcode.new_vreg(class);
                    ctx.vcode
                        .push_inst(MKind::Copy, &[use_any(in_v), def_any(copy_v)]);
                    copy_v
                };
                let out_v = take_out_vreg(class, ctx);
                if is_token_multi_out {
                    token_out_vregs.push((out_v, *out_ty));
                }
                let use_idx = m_ops.len();
                m_ops.push(Operand::Use(effective_in_v, use_c));
                let def_c = match use_c {
                    Constraint::Fixed(p) => Constraint::Fixed(p),
                    _ => Constraint::Tied(use_idx),
                };
                m_ops.push(Operand::Def(out_v, def_c));
                if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr {
                        op_idx: use_idx as u16,
                        default_size,
                    });
                } else {
                    arg_slots.push(ArgSlot::Vec {
                        op_idx: use_idx as u16,
                        default_width: reg_class_vec_width(class),
                    });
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
            AsmOperandKind::Label(lbl_idx) => {
                let Some(&target_bb) = label_targets.get(*lbl_idx as usize) else {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: InlineAsmBr label index {lbl_idx} out of bounds (len={})",
                        label_targets.len()
                    )));
                };
                let idx_u32 = u32::from(*lbl_idx);
                let formatted = format_asm_br_label(target_bb);
                label_name_to_idx.insert(formatted.clone(), idx_u32);
                label_operand_map.insert(op_pos, (idx_u32, formatted));
                arg_slots.push(ArgSlot::Sym(SymRef(0)));
            }
        }
    }

    let allow_evex = ctx.features.supports_avx512();
    let allow_evex_vl = allow_evex && ctx.features.avx512vl;
    let substituted = substitute_label_placeholders(&asm.template, &label_operand_map);
    let steps = parse_asm_br_template(
        &substituted,
        asm.options.att_syntax,
        &arg_slots,
        &m_ops,
        &label_name_to_idx,
        allow_evex,
        allow_evex_vl,
    )?;

    // Reserve literal physical registers referenced by standard instructions inside the template.
    let mut reserved_literal_gprs = PRegSet::empty();
    let mut reserved_literal_vec_banks: u32 = 0;
    let mut template_uses_wide_avx = false;
    let mut has_vzeroupper = false;
    let mut has_vzeroall = false;

    for step in &steps {
        match step {
            AsmBrStep::Inst(ai) => {
                collect_literal_fixed_regs(
                    ai,
                    &mut reserved_literal_gprs,
                    &mut reserved_literal_vec_banks,
                    &mut template_uses_wide_avx,
                );
                if matches!(ai, AsmInst::Zero(AsmZeroOp::Vzeroupper)) {
                    has_vzeroupper = true;
                } else if matches!(ai, AsmInst::Ext(e) if super::super::asm_x86_ext::is_vzeroall(e)) {
                    has_vzeroall = true;
                }
            }
            AsmBrStep::LeaRip {
                dst: AsmRegRef::Fixed(g),
                ..
            } => {
                reserved_literal_gprs.insert(preg_gpr(*g));
            }
            _ => {}
        }
    }

    if template_uses_wide_avx {
        ctx.vcode.uses_wide_avx = true;
    }
    if ctx.features.supports_avx() && (has_vzeroupper || has_vzeroall) {
        for n in 0..16u8 {
            if n == SCRATCH_VEC_IDX {
                continue;
            }
            if has_vzeroall {
                clobber_set.insert(crate::regs::preg_xmm(n));
            }
            clobber_set.insert(preg_ymm(n));
            if ctx.features.supports_avx512() {
                clobber_set.insert(preg_zmm(n));
            }
        }
    }
    super::asm_late::append_x86_early_clobber_guards(
        ctx,
        &mut m_ops,
        allow_evex,
        reserved_literal_gprs.union(early_clobber_gprs),
        reserved_literal_vec_banks | parsed_clobs.early_clobber_vec_banks,
        explicit_fixed_gprs,
        fixed_vec_banks,
    );
    if ctx.features.supports_avx512() {
        for k in KReg::ALL.into_iter().skip(1) {
            if reserved_literal_gprs.contains(preg_k(k)) {
                clobber_set.insert(preg_k(k));
            }
        }
    }
    if !clobber_set.is_empty() {
        m_ops.push(Operand::CallClobberSet(clobber_set));
    }

    Ok(PreparedInlineAsmBr {
        steps,
        m_ops,
        fallthrough,
        label_targets,
        noreturn: asm.options.noreturn,
        token_out_vregs,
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

fn strip_leading_prefixes<'a>(mut stmt: &'a str, prefixes: &mut AsmPrefixes) -> &'a str {
    loop {
        let trimmed = stmt.trim_start();
        let split_at = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        let word = &trimmed[..split_at];
        if word.eq_ignore_ascii_case("lock") {
            prefixes.lock = true;
        } else if word.eq_ignore_ascii_case("xacquire") {
            prefixes.xacquire = true;
        } else if word.eq_ignore_ascii_case("xrelease") {
            prefixes.xrelease = true;
        } else {
            return trimmed;
        }
        stmt = &trimmed[split_at..];
    }
}

fn parse_asm_br_template(
    template: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    m_ops: &[Operand],
    label_name_to_idx: &FxHashMap<String, u32>,
    allow_evex: bool,
    allow_evex_vl: bool,
) -> Result<Vec<AsmBrStep>, CodegenError> {
    let cleaned = strip_asm_comments(template)?;
    let mut steps = Vec::new();
    let mut pending_prefixes = AsmPrefixes::default();

    for raw_line in cleaned.split('\n') {
        for raw_stmt in raw_line.split(';') {
            let mut stmt = raw_stmt.trim();
            if stmt.is_empty() {
                continue;
            }
            // Peel leading numeric labels (`1: ...`).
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

            let after_prefix = strip_leading_prefixes(stmt, &mut pending_prefixes);
            if after_prefix.is_empty() {
                continue;
            }
            let prefixes = std::mem::take(&mut pending_prefixes);

            if prefixes.is_empty()
                && let Some(br_step) =
                    try_parse_br_step(after_prefix, att_syntax, slots, label_name_to_idx)?
            {
                steps.push(br_step);
                continue;
            }

            let inst = parse_statement(
                after_prefix,
                prefixes,
                att_syntax,
                slots,
                m_ops,
                allow_evex,
                allow_evex_vl,
            )
            .or_else(|e| {
                super::super::asm_x86_sys::try_parse_table_fallback(
                    after_prefix,
                    prefixes,
                    att_syntax,
                )
                .or_else(|| {
                    super::asm_late::try_parse_deferred_table(
                        after_prefix,
                        prefixes,
                        att_syntax,
                        slots,
                        m_ops,
                    )
                })
                .ok_or(e)
            })?;
            steps.push(AsmBrStep::Inst(inst));
        }
    }

    if !pending_prefixes.is_empty() {
        return Err(CodegenError::unsupported(
            "dangling inline asm_br prefix without following instruction",
        ));
    }
    Ok(steps)
}

fn resolve_br_target(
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

fn try_parse_br_step(
    stmt: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    label_name_to_idx: &FxHashMap<String, u32>,
) -> Result<Option<AsmBrStep>, CodegenError> {
    let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnem = sp.next().unwrap_or("").to_ascii_lowercase();
    let rest = sp.next().unwrap_or("").trim();
    if rest.is_empty() {
        return Ok(None);
    }

    if matches!(mnem.as_str(), "jmp" | "jmpq") {
        if let Some(target) = resolve_br_target(rest, label_name_to_idx) {
            return Ok(Some(AsmBrStep::Jmp(target)));
        }
        return Ok(None);
    }
    if matches!(mnem.as_str(), "call" | "callq") {
        if let Some(target) = resolve_br_target(rest, label_name_to_idx) {
            return Ok(Some(AsmBrStep::Call(target)));
        }
        return Ok(None);
    }
    if let Some(cc) = mnem.strip_prefix('j').and_then(parse_cc) {
        if let Some(target) = resolve_br_target(rest, label_name_to_idx) {
            return Ok(Some(AsmBrStep::Jcc { cc, target }));
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm_br branch target `{rest}` in `{stmt}`"
        )));
    }
    if matches!(mnem.as_str(), "lea" | "leaq")
        && let Some((lhs, rhs)) = rest.split_once(',')
    {
        let (dst_s, src_s) = if att_syntax {
            (rhs.trim(), lhs.trim())
        } else {
            (lhs.trim(), rhs.trim())
        };
        let rip_target = if att_syntax {
            src_s
                .strip_suffix("(%rip)")
                .or_else(|| src_s.strip_suffix("(%RIP)"))
                .and_then(|s| resolve_br_target(s.trim(), label_name_to_idx))
        } else {
            src_s
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .and_then(|inner| {
                    let (a, b) = inner.split_once('+')?;
                    if a.trim().eq_ignore_ascii_case("rip") {
                        resolve_br_target(b.trim(), label_name_to_idx)
                    } else if b.trim().eq_ignore_ascii_case("rip") {
                        resolve_br_target(a.trim(), label_name_to_idx)
                    } else {
                        None
                    }
                })
        };
        if let Some(target) = rip_target {
            let dst = parse_gpr_ref_for_br(dst_s, att_syntax, slots)?;
            return Ok(Some(AsmBrStep::LeaRip { dst, target }));
        }
    }

    Ok(None)
}

fn parse_gpr_ref_for_br(
    tok: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<AsmRegRef, CodegenError> {
    let s = tok.trim();
    if let Some((slot_idx, _)) = super::parse_placeholder(s)
        && let Some(ArgSlot::Gpr { op_idx, .. }) = slots.get(slot_idx)
    {
        return Ok(AsmRegRef::Op(*op_idx));
    }
    let reg_s = if att_syntax {
        s.strip_prefix('%').unwrap_or(s)
    } else {
        s
    };
    if let Some((g, _)) = parse_gpr_name(&reg_s.to_ascii_lowercase()) {
        return Ok(AsmRegRef::Fixed(g));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm_br `lea` destination `{tok}`"
    )))
}

/// Emits lowered [`AsmBrStep`]s directly into `asm`, resolving [`AsmBrTarget::Block`] through
/// `block_labels` (`VBlock` `LabelId`s) and [`AsmBrTarget::Numeric`] through template-local labels.
pub fn emit_inline_asm_br_steps(
    asm: &mut Assembler,
    steps: &[AsmBrStep],
    block_labels: &[LabelId],
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    emit_std_inst: &mut dyn FnMut(&mut Assembler, &AsmInst) -> Result<(), CodegenError>,
    noreturn: bool,
) -> Result<(), CodegenError> {
    let mut numeric_defs: Vec<(u32, usize, LabelId)> = Vec::new();
    for (idx, st) in steps.iter().enumerate() {
        if let AsmBrStep::NumericLabel(n) = *st {
            numeric_defs.push((n, idx, asm.create_label()));
        }
    }

    let resolve_target = |target: AsmBrTarget, pos: usize| -> Result<LabelId, CodegenError> {
        match target {
            AsmBrTarget::Block(idx) => block_labels.get(idx as usize).copied().ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-x86_64: InlineAsmBr target label index {idx} out of bounds"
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
                asm.bind_label(lbl);
            }
            AsmBrStep::Inst(ai) => emit_std_inst(asm, ai)?,
            AsmBrStep::Jmp(t) => {
                let lbl = resolve_target(*t, idx)?;
                asm.jmp_label(lbl);
            }
            AsmBrStep::Jcc { cc, target } => {
                let lbl = resolve_target(*target, idx)?;
                asm.jcc_label(*cc, lbl);
            }
            AsmBrStep::Call(t) => {
                let lbl = resolve_target(*t, idx)?;
                asm.call_label(lbl);
            }
            AsmBrStep::LeaRip { dst, target } => {
                let d = resolve_gpr(*dst)?;
                let lbl = resolve_target(*target, idx)?;
                asm.lea(GprSize::B64, d, Mem::rip_label(lbl))?;
            }
        }
    }
    if noreturn {
        asm.ud2();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_target::ObjectFormat;

    #[test]
    fn substitutes_label_placeholders_and_emits_branch_steps() {
        let mut map = FxHashMap::default();
        let lbl0 = format_asm_br_label(BlockId::new(3));
        let lbl1 = format_asm_br_label(BlockId::new(7));
        map.insert(1usize, (0u32, lbl0.clone()));
        map.insert(2usize, (1u32, lbl1.clone()));
        let sub = substitute_label_placeholders("test {0}, {0}; jz ${1}; jmp {2}", &map);
        assert_eq!(sub, format!("test {{0}}, {{0}}; jz {lbl0}; jmp {lbl1}"));

        let mut name_map = FxHashMap::default();
        name_map.insert(lbl0, 0);
        name_map.insert(lbl1, 1);
        let steps = parse_asm_br_template(
            "1: jz .Lasm_br_3; jmp 1b",
            false,
            &[],
            &[],
            &name_map,
            false,
            false,
        )
            .expect("must parse asm_br template");
        assert_eq!(steps.len(), 3);

        let mut asm = Assembler::new();
        let l0 = asm.create_label();
        let l1 = asm.create_label();
        emit_inline_asm_br_steps(
            &mut asm,
            &steps,
            &[l0, l1],
            &mut |_| Ok(Gpr::Rax),
            &mut |_, _| Ok(()),
            false,
        )
        .unwrap();
        asm.bind_label(l0);
        asm.ret();
        asm.bind_label(l1);
        asm.ret();
        let code = asm.finish(ObjectFormat::Elf).unwrap();
        assert!(!code.bytes.is_empty());
    }
}
