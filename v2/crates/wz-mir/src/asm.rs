//! Inline assembly (`AsmBuilderMethods`) and module-level global assembly
//! (`AsmCodegenMethods`) lowering to `wz-ir` `AsmData` / `Module::global_asm`.

use std::fmt::Write as _;

use rustc_ast::{InlineAsmOptions, InlineAsmTemplatePiece};
use rustc_codegen_ssa::mir::operand::OperandValue;
use rustc_codegen_ssa::traits::{
    AsmBuilderMethods, AsmCodegenMethods, BuilderMethods, GlobalAsmOperandRef, InlineAsmOperandRef,
    LayoutTypeCodegenMethods, MiscCodegenMethods, StaticBuilderMethods,
};
use rustc_hir::def::DefKind;
use rustc_middle::mir::interpret::{GlobalAlloc, Scalar};
use rustc_middle::ty::layout::HasTyCtxt;
use rustc_middle::ty::{self, Instance, Ty};
use rustc_span::Span;
use rustc_target::asm::InlineAsmRegOrRegClass;

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, BlockId, DataReloc, DataRelocKind, DataSection, GlobalRef,
    InstFlags, Linkage, Opcode, TypeId, ValueFlags, Visibility,
};
use wz_target::{Arch, Os};

use crate::builder::WzBuilder;
use crate::cx::{HoistedConstKey, WzCodegenCx};
use crate::repr::{WzBasicBlock, WzFunclet, WzType, WzValue};

fn format_reg_constraint(reg: InlineAsmRegOrRegClass) -> String {
    match reg {
        InlineAsmRegOrRegClass::Reg(r) => r.name().to_string(),
        InlineAsmRegOrRegClass::RegClass(c) => format!("{c:?}"),
    }
}

fn scalar_const_to_i128(scalar: Scalar, ty: Ty<'_>) -> i128 {
    let bits = scalar.to_bits(scalar.size()).discard_err().unwrap_or(0);
    match ty.kind() {
        ty::Int(i) => {
            let w = i.bit_width().unwrap_or(64) as u32;
            if w >= 128 {
                bits as i128
            } else {
                let shift = 128 - w;
                ((bits as i128) << shift) >> shift
            }
        }
        _ => bits as i128,
    }
}

fn discarded_out_type_for_constraint(constraint: &str) -> TypeId {
    let trimmed = constraint.trim();
    let class_name = trimmed
        .find('(')
        .and_then(|open| trimmed.strip_suffix(')').map(|s| &s[open + 1..]))
        .unwrap_or(trimmed)
        .trim();
    match class_name {
        "xmm_reg" | "vreg" | "vreg_low16" | "qreg" => TypeId::V128_I64,
        "ymm_reg" => TypeId::V256_I64,
        "zmm_reg" => TypeId::V512_I64,
        "kreg" | "kreg0" => TypeId::I16,
        "dreg" | "dreg_low16" | "dreg_low8" | "x87_reg" => TypeId::F64,
        "sreg" | "sreg_low16" => TypeId::F32,
        "preg" => TypeId::I64,
        _ => TypeId::I64,
    }
}

fn render_template_remapped(
    template: &[InlineAsmTemplatePiece],
    operand_map: &[Option<usize>],
) -> String {
    let mut out = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => out.push_str(s),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx,
                modifier,
                span: _,
            } => {
                let mapped_idx = operand_map
                    .get(*operand_idx)
                    .copied()
                    .flatten()
                    .unwrap_or(*operand_idx);
                if let Some(m) = modifier {
                    let _ = write!(out, "${{{mapped_idx}:{m}}}");
                } else {
                    let _ = write!(out, "${{{mapped_idx}}}");
                }
            }
        }
    }
    out
}

fn lower_asm_options(options: InlineAsmOptions) -> AsmOptions {
    AsmOptions {
        pure_asm: options.contains(InlineAsmOptions::PURE),
        nomem: options.contains(InlineAsmOptions::NOMEM),
        readonly: options.contains(InlineAsmOptions::READONLY),
        preserves_flags: options.contains(InlineAsmOptions::PRESERVES_FLAGS),
        noreturn: options.contains(InlineAsmOptions::NORETURN),
        nostack: options.contains(InlineAsmOptions::NOSTACK),
        att_syntax: options.contains(InlineAsmOptions::ATT_SYNTAX),
        may_unwind: options.contains(InlineAsmOptions::MAY_UNWIND),
    }
}

impl<'tcx> AsmCodegenMethods<'tcx> for WzCodegenCx<'tcx> {
    #[cfg(wz_rustc_1_100_plus)]
    fn codegen_global_asm(
        &mut self,
        template: &[InlineAsmTemplatePiece],
        operands: &[GlobalAsmOperandRef<'tcx>],
        options: InlineAsmOptions,
        line_spans: &[Span],
        _extra_rust_target_features: &[String],
    ) {
        self.codegen_global_asm_inner(template, operands, options, line_spans);
    }

    #[cfg(not(wz_rustc_1_100_plus))]
    fn codegen_global_asm(
        &mut self,
        template: &[InlineAsmTemplatePiece],
        operands: &[GlobalAsmOperandRef<'tcx>],
        options: InlineAsmOptions,
        line_spans: &[Span],
    ) {
        self.codegen_global_asm_inner(template, operands, options, line_spans);
    }

    fn mangled_name(&self, instance: Instance<'tcx>) -> String {
        self.mangled_name_inner(instance)
    }
}

/// Wraps a rendered `global_asm!` body with x86-64 syntax switching directives
/// when `InlineAsmOptions::ATT_SYNTAX` is set, restoring `.intel_syntax noprefix`
/// afterward so AT&T mode never leaks into subsequent `global_asm!` blocks in the same CGU.
fn wrap_global_asm_syntax(arch: Arch, options: InlineAsmOptions, body: &str) -> String {
    if arch == Arch::X86_64 && options.contains(InlineAsmOptions::ATT_SYNTAX) {
        let mut out = String::with_capacity(
            ".att_syntax\n".len() + body.len() + "\n.intel_syntax noprefix\n".len(),
        );
        out.push_str(".att_syntax\n");
        out.push_str(body);
        if !body.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(".intel_syntax noprefix\n");
        out
    } else {
        body.to_owned()
    }
}

impl<'tcx> WzCodegenCx<'tcx> {
    fn codegen_global_asm_inner(
        &mut self,
        template: &[InlineAsmTemplatePiece],
        operands: &[GlobalAsmOperandRef<'tcx>],
        options: InlineAsmOptions,
        line_spans: &[Span],
    ) {
        let diag_span = line_spans.first().copied().unwrap_or(rustc_span::DUMMY_SP);
        let mut rendered = String::new();
        for piece in template {
            match piece {
                InlineAsmTemplatePiece::String(s) => rendered.push_str(s),
                InlineAsmTemplatePiece::Placeholder { operand_idx, .. } => {
                    match operands.get(*operand_idx) {
                        Some(GlobalAsmOperandRef::Const { value, ty }) => match value {
                            Scalar::Ptr(ptr, _) => {
                                let (prov, offset) = ptr.prov_and_relative_offset();
                                let off = offset.bytes();
                                match self.tcx.global_alloc(prov.alloc_id()) {
                                    GlobalAlloc::Function { instance } => {
                                        rendered.push_str(&self.mangled_name(instance));
                                        if off != 0 {
                                            let _ = write!(rendered, "+{off}");
                                        }
                                    }
                                    GlobalAlloc::Static(def_id) => {
                                        rendered.push_str(
                                            &self.mangled_name(Instance::mono(self.tcx, def_id)),
                                        );
                                        if off != 0 {
                                            let _ = write!(rendered, "+{off}");
                                        }
                                    }
                                    _ => {
                                        self.tcx.dcx().span_fatal(
                                            diag_span,
                                            "wz-mir: global_asm! pointer constant to anonymous allocation is unsupported",
                                        );
                                    }
                                }
                            }
                            Scalar::Int(_) => {
                                let v = scalar_const_to_i128(*value, *ty);
                                let _ = write!(rendered, "{v}");
                            }
                        },
                        Some(GlobalAsmOperandRef::SymThreadLocalStatic { def_id }) => {
                            let raw = self.tcx.symbol_name(Instance::mono(self.tcx, *def_id)).name;
                            rendered.push_str(raw.strip_prefix('\x01').unwrap_or(raw));
                        }
                        None => {
                            let _ = write!(rendered, "${{{operand_idx}}}");
                        }
                    }
                }
            }
        }
        let wrapped = wrap_global_asm_syntax(self.target.arch, options, &rendered);
        self.push_global_asm(wrapped);
    }

    fn mangled_name_inner(&self, instance: Instance<'tcx>) -> String {
        // Ensure referenced `sym` items are registered in the IR module so inline-asm
        // `.rdata` table lowerings can resolve them to exact `FuncId`/`DataId` `GlobalRef`s.
        match self.tcx.def_kind(instance.def_id()) {
            DefKind::Static { .. } => {
                let _ = self.get_or_declare_static(instance.def_id());
            }
            DefKind::Fn
            | DefKind::AssocFn
            | DefKind::Closure
            | DefKind::SyntheticCoroutineBody
            | DefKind::Ctor(..) => {
                let _ = self.get_fn(instance);
            }
            _ => {}
        }
        let raw = self.tcx.symbol_name(instance).name;
        if let Some(verbatim) = raw.strip_prefix('\x01') {
            verbatim.to_string()
        } else if self.target.os == Os::MacOs {
            format!("_{raw}")
        } else {
            raw.to_string()
        }
    }
}

impl<'a, 'tcx> AsmBuilderMethods<'tcx> for WzBuilder<'a, 'tcx> {
    fn codegen_inline_asm(
        &mut self,
        template: &[InlineAsmTemplatePiece],
        operands: &[InlineAsmOperandRef<'tcx, Self>],
        options: InlineAsmOptions,
        line_spans: &[Span],
        _instance: Instance<'_>,
        dest: Option<WzBasicBlock>,
        catch_funclet: Option<(WzBasicBlock, Option<&WzFunclet>)>,
    ) {
        let diag_span = line_spans.first().copied().unwrap_or(self.cur_span);
        if catch_funclet.is_some() {
            self.tcx().dcx().span_fatal(
                diag_span,
                "wz-mir: inline `asm!` with `options(may_unwind)` and an active unwind landing pad is unsupported",
            );
        }
        let mut asm_opts = lower_asm_options(options);

        let mut ir_operands = Vec::with_capacity(operands.len());
        let mut operand_map: Vec<Option<usize>> = Vec::with_capacity(operands.len());
        let mut clobbers = Vec::new();
        let mut label_targets: Vec<BlockId> = Vec::new();
        let mut out_places: Vec<(
            Option<rustc_codegen_ssa::mir::place::PlaceRef<'tcx, WzValue>>,
            TypeId,
        )> = Vec::new();

        for op in operands {
            match op {
                InlineAsmOperandRef::In { reg, value } => {
                    let constraint = format_reg_constraint(*reg);
                    let ty = self.cx().immediate_backend_type(value.layout);
                    let ir_ty = match ty {
                        WzType::Ir(t) if t.is_memory_type() => t,
                        _ => TypeId::I64,
                    };
                    let val = match value.val {
                        OperandValue::Immediate(v) => self.ensure_scalar(v, ir_ty),
                        OperandValue::Ref(pv) => {
                            let loaded = self.load(WzType::Ir(ir_ty), pv.llval, pv.align);
                            self.ensure_scalar(loaded, ir_ty)
                        }
                        OperandValue::Pair(a, _) => self.ensure_scalar(a, ir_ty),
                        OperandValue::ZeroSized => self.hoist_const_int(ir_ty, 0),
                    };
                    operand_map.push(Some(ir_operands.len()));
                    ir_operands.push(AsmOperandKind::In {
                        constraint,
                        value: val,
                    });
                }
                InlineAsmOperandRef::Out { reg, late, place } => {
                    let constraint = format_reg_constraint(*reg);
                    if let Some(p) = place {
                        let ir_ty = match self.cx().immediate_backend_type(p.layout) {
                            WzType::Ir(t) if t.is_memory_type() => t,
                            _ => TypeId::I64,
                        };
                        operand_map.push(Some(ir_operands.len()));
                        if *late {
                            ir_operands.push(AsmOperandKind::LateOut {
                                constraint,
                                ty: ir_ty,
                            });
                        } else {
                            ir_operands.push(AsmOperandKind::Out {
                                constraint,
                                ty: ir_ty,
                            });
                        }
                        out_places.push((Some(*p), ir_ty));
                    } else if matches!(reg, InlineAsmRegOrRegClass::Reg(_)) {
                        operand_map.push(None);
                        if *late {
                            clobbers.push(constraint);
                        } else {
                            // Non-late `out("reg") _` is an early clobber: inputs must not
                            // alias this register before the assembly reads them.
                            clobbers.push(format!("&{constraint}"));
                        }
                    } else {
                        // Discarded register-class output (`out(reg|xmm_reg|ymm_reg|...) _`):
                        // pick a register-class-matching IR type and keep template operand
                        // indices and result extraction indices synchronized.
                        let ir_ty = discarded_out_type_for_constraint(&constraint);
                        operand_map.push(Some(ir_operands.len()));
                        if *late {
                            ir_operands.push(AsmOperandKind::LateOut {
                                constraint,
                                ty: ir_ty,
                            });
                        } else {
                            ir_operands.push(AsmOperandKind::Out {
                                constraint,
                                ty: ir_ty,
                            });
                        }
                        out_places.push((None, ir_ty));
                    }
                }
                InlineAsmOperandRef::InOut {
                    reg,
                    late,
                    in_value,
                    out_place,
                } => {
                    let constraint = format_reg_constraint(*reg);
                    let ir_ty = match self.cx().immediate_backend_type(in_value.layout) {
                        WzType::Ir(t) if t.is_memory_type() => t,
                        _ => TypeId::I64,
                    };
                    let in_val = match in_value.val {
                        OperandValue::Immediate(v) => self.ensure_scalar(v, ir_ty),
                        OperandValue::Ref(pv) => {
                            let loaded = self.load(WzType::Ir(ir_ty), pv.llval, pv.align);
                            self.ensure_scalar(loaded, ir_ty)
                        }
                        OperandValue::Pair(a, _) => self.ensure_scalar(a, ir_ty),
                        OperandValue::ZeroSized => self.hoist_const_int(ir_ty, 0),
                    };
                    operand_map.push(Some(ir_operands.len()));
                    if *late {
                        ir_operands.push(AsmOperandKind::InLateOut {
                            constraint,
                            in_value: in_val,
                            out_ty: ir_ty,
                        });
                    } else {
                        ir_operands.push(AsmOperandKind::InOut {
                            constraint,
                            in_value: in_val,
                            out_ty: ir_ty,
                        });
                    }
                    // Always push an entry into `out_places` (even when `out_place` is `None`)
                    // so output extraction indices stay 1-to-1 with `AsmData::operands`.
                    out_places.push((*out_place, ir_ty));
                }
                InlineAsmOperandRef::Const { value, ty } => {
                    operand_map.push(Some(ir_operands.len()));
                    match value {
                        Scalar::Ptr(ptr, _) => {
                            let (prov, offset) = ptr.prov_and_relative_offset();
                            if offset.bytes() != 0 {
                                self.tcx().dcx().span_fatal(
                                    diag_span,
                                    format!(
                                        "wz-mir: inline `asm!` symbol operand with non-zero byte offset +{} is unsupported",
                                        offset.bytes()
                                    ),
                                );
                            }
                            let gref = self.cx().resolve_alloc_id(prov.alloc_id());
                            ir_operands.push(AsmOperandKind::Sym(gref));
                        }
                        Scalar::Int(_) => {
                            ir_operands.push(AsmOperandKind::Const(scalar_const_to_i128(
                                *value, *ty,
                            )));
                        }
                    }
                }
                InlineAsmOperandRef::SymThreadLocalStatic { def_id } => {
                    operand_map.push(Some(ir_operands.len()));
                    let static_val = self.get_static(*def_id);
                    if let Some(gref) = self.cx().try_global_ref_of(static_val) {
                        ir_operands.push(AsmOperandKind::Sym(gref));
                    } else {
                        let data_id = self.cx().declare_extern_data_symbol(
                            self.tcx()
                                .symbol_name(Instance::mono(self.tcx(), *def_id))
                                .name,
                        );
                        ir_operands.push(AsmOperandKind::Sym(GlobalRef::Data(data_id)));
                    }
                }
                InlineAsmOperandRef::Label { label } => {
                    let label_idx = u16::try_from(label_targets.len()).unwrap_or_else(|_| {
                        self.tcx().dcx().span_fatal(
                            diag_span,
                            "wz-mir: inline `asm!` exceeds u16::MAX label operands",
                        )
                    });
                    label_targets.push(label.block);
                    operand_map.push(Some(ir_operands.len()));
                    ir_operands.push(AsmOperandKind::Label(label_idx));
                }
            }
        }

        let template_str = render_template_remapped(template, &operand_map);

        if label_targets.is_empty()
            && self.try_lower_rodata_table_asm(&template_str, &ir_operands, &clobbers, &out_places)
        {
            if options.contains(InlineAsmOptions::NORETURN) {
                self.unreachable();
            } else if let Some(target) = dest {
                self.br(target);
            }
            return;
        }

        let res_ty = match out_places.as_slice() {
            [] => TypeId::VOID,
            [(_, t)] => *t,
            [(_, a), (_, b)] => TypeId::pair(*a, *b).unwrap_or(TypeId::TOKEN),
            _ => TypeId::TOKEN,
        };

        // `asm_goto` / `asm_goto_with_outputs` -> `Opcode::InlineAsmBr` terminator!
        if !label_targets.is_empty() {
            let is_noreturn = options.contains(InlineAsmOptions::NORETURN) || dest.is_none();
            if is_noreturn {
                asm_opts.noreturn = true;
            }
            let asm_data = AsmData {
                template: template_str,
                operands: ir_operands,
                clobbers,
                options: asm_opts,
            };

            let has_stored_outputs = out_places.iter().any(|(p, _)| p.is_some());
            let mut edge_trampolines: Vec<(BlockId, BlockId)> = Vec::new();
            let fallthrough_bb = if is_noreturn {
                BlockId::INVALID
            } else {
                let real_ft = dest.expect("non-noreturn asm_goto must have fallthrough block").block;
                if has_stored_outputs {
                    let tramp = self.cx.state.borrow_mut().append_block(self.func);
                    edge_trampolines.push((tramp, real_ft));
                    tramp
                } else {
                    real_ft
                }
            };

            let mut eff_labels: Vec<BlockId> = Vec::with_capacity(label_targets.len());
            for real_lbl in label_targets {
                if has_stored_outputs {
                    let tramp = self.cx.state.borrow_mut().append_block(self.func);
                    edge_trampolines.push((tramp, real_lbl));
                    eff_labels.push(tramp);
                } else {
                    eff_labels.push(real_lbl);
                }
            }

            let mut words = Vec::with_capacity(1 + eff_labels.len());
            words.push(fallthrough_bb.raw());
            words.extend(eff_labels.iter().map(|b| b.raw()));

            let aux = {
                let mut st = self.cx.state.borrow_mut();
                let func = st
                    .module
                    .defined_func_mut(self.func)
                    .expect("inline_asm_br in defined function");
                let idx = u16::try_from(func.aux_asm.len()).unwrap_or_else(|_| {
                    self.tcx().dcx().span_fatal(
                        diag_span,
                        "wz-mir: function exceeded u16::MAX inline asm entries",
                    )
                });
                func.aux_asm.push(asm_data);
                idx
            };

            let result_val = if res_ty.is_void() {
                self.emit_void(Opcode::InlineAsmBr, InstFlags::NONE, &words, aux);
                None
            } else {
                Some(
                    self.emit_val(
                        Opcode::InlineAsmBr,
                        InstFlags::NONE,
                        res_ty,
                        ValueFlags::NONE,
                        &words,
                        aux,
                    )
                    .1,
                )
            };

            if has_stored_outputs {
                let saved_block = self.block;
                for (tramp_bb, real_target_bb) in edge_trampolines {
                    self.block = tramp_bb;
                    match out_places.as_slice() {
                        [] => {}
                        [(place, t)] => {
                            if let (Some(p), Some(v)) = (place, result_val) {
                                let ssa_v = self.ssa(v, *t);
                                OperandValue::Immediate(ssa_v).store(self, *p);
                            }
                        }
                        many => {
                            if let Some(v) = result_val {
                                for (idx, (place, t)) in many.iter().enumerate() {
                                    let out_idx = u16::try_from(idx).unwrap_or_else(|_| {
                                        self.tcx().dcx().span_fatal(
                                            diag_span,
                                            format!(
                                                "wz-mir: inline `asm!` with {} output operands exceeds u16::MAX",
                                                many.len()
                                            ),
                                        )
                                    });
                                    let extracted = self.emit_inst(
                                        Opcode::ExtractResult,
                                        *t,
                                        &[v.raw()],
                                        out_idx,
                                        InstFlags::NONE,
                                    );
                                    if let Some(p) = place {
                                        let ssa_v = self.ssa(extracted, *t);
                                        OperandValue::Immediate(ssa_v).store(self, *p);
                                    }
                                }
                            }
                        }
                    }
                    self.br(WzBasicBlock {
                        func: self.func,
                        block: real_target_bb,
                    });
                }
                self.block = saved_block;
            }
            return;
        }

        let asm_data = AsmData {
            template: template_str,
            operands: ir_operands,
            clobbers,
            options: asm_opts,
        };

        let result_val = self.emit_inline_asm(res_ty, asm_data);

        match out_places.as_slice() {
            [] => {}
            [(place, t)] => {
                if let (Some(p), Some(v)) = (place, result_val) {
                    let ssa_v = self.ssa(v, *t);
                    OperandValue::Immediate(ssa_v).store(self, *p);
                }
            }
            many => {
                if let Some(v) = result_val {
                    for (idx, (place, t)) in many.iter().enumerate() {
                        let out_idx = u16::try_from(idx).unwrap_or_else(|_| {
                            self.tcx().dcx().span_fatal(
                                diag_span,
                                format!(
                                    "wz-mir: inline `asm!` with {} output operands exceeds u16::MAX",
                                    many.len()
                                ),
                            )
                        });
                        let extracted = self.emit_inst(
                            Opcode::ExtractResult,
                            *t,
                            &[v.raw()],
                            out_idx,
                            InstFlags::NONE,
                        );
                        if let Some(p) = place {
                            let ssa_v = self.ssa(extracted, *t);
                            OperandValue::Immediate(ssa_v).store(self, *p);
                        }
                    }
                }
            }
        }

        if options.contains(InlineAsmOptions::NORETURN) {
            self.unreachable();
        } else if let Some(target) = dest {
            self.br(target);
        }
    }
}

// ===========================================================================
// Read-only `.pushsection .rdata` data-table inline `asm!` lowering
// (enables Rust's `panic_unwind/src/seh.rs` `throw_exception` MSVC SEH table)
// ===========================================================================

enum ParsedTableRelocTarget {
    SelfData,
    Global(GlobalRef),
    SymbolName(String),
}

struct ParsedTableReloc {
    offset: u32,
    target: ParsedTableRelocTarget,
    addend: i64,
    kind: DataRelocKind,
}

struct ParsedRodataTable {
    align: u32,
    bytes: Vec<u8>,
    relocs: Vec<ParsedTableReloc>,
    load_offset: u32,
}

enum PendingTableReloc {
    LocalLabel {
        offset: u32,
        stmt_idx: usize,
        label_num: u32,
        is_forward: bool,
        extra_addend: i64,
        kind: DataRelocKind,
    },
    Global {
        offset: u32,
        target: GlobalRef,
        addend: i64,
        kind: DataRelocKind,
    },
    SymbolName {
        offset: u32,
        name: String,
        addend: i64,
        kind: DataRelocKind,
    },
}

fn is_gpr_constraint(constraint: &str) -> bool {
    matches!(
        constraint,
        "reg"
            | "X86(reg)"
            | "X86(reg_abcd)"
            | "X86(reg_byte)"
            | "AArch64(reg)"
            | "rax"
            | "rbx"
            | "rcx"
            | "rdx"
            | "rsi"
            | "rdi"
            | "rbp"
            | "r8"
            | "r9"
            | "r10"
            | "r11"
            | "r12"
            | "r13"
            | "r14"
            | "r15"
            | "x0"
            | "x1"
            | "x2"
            | "x3"
            | "x4"
            | "x5"
            | "x6"
            | "x7"
            | "x8"
            | "x9"
            | "x10"
            | "x11"
            | "x12"
            | "x13"
            | "x14"
            | "x15"
            | "x16"
            | "x17"
            | "x18"
            | "x19"
            | "x20"
            | "x21"
            | "x22"
            | "x23"
            | "x24"
            | "x25"
            | "x26"
            | "x27"
            | "x28"
            | "x29"
            | "x30"
    )
}

fn strip_asm_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return &line[..i];
            }
            if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn peel_numeric_label(s: &str) -> Option<(u32, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i >= bytes.len() || bytes[i] != b':' {
        return None;
    }
    if i + 1 < bytes.len() && bytes[i + 1] == b':' {
        return None;
    }
    let num: u32 = s[..i].parse().ok()?;
    Some((num, s[i + 1..].trim_start()))
}

fn parse_numeric_label_ref(s: &str) -> Option<(u32, bool)> {
    let s = s.trim();
    if s.len() < 2 {
        return None;
    }
    let (digits, dir) = s.split_at(s.len() - 1);
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let is_forward = match dir {
        "f" | "F" => true,
        "b" | "B" => false,
        _ => return None,
    };
    let num: u32 = digits.parse().ok()?;
    Some((num, is_forward))
}

fn parse_placeholder_idx(s: &str) -> Option<usize> {
    let s = s.trim();
    if s == "{}" {
        return Some(0);
    }
    let inner = if let Some(rest) = s.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
        rest
    } else if let Some(rest) = s.strip_prefix('{').and_then(|r| r.strip_suffix('}')) {
        rest
    } else {
        return None;
    };
    let idx_part = match inner.split_once(':') {
        Some((idx, modifier)) => {
            if modifier.is_empty() || !modifier.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return None;
            }
            idx
        }
        None => inner,
    };
    if idx_part.is_empty() || !idx_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    idx_part.parse().ok()
}

fn matches_out_placeholder(s: &str, out_op_idx: usize) -> bool {
    parse_placeholder_idx(s) == Some(out_op_idx)
}

fn split_mnemonic_and_args(stmt: &str) -> Option<(&str, &str)> {
    let stmt = stmt.trim();
    let idx = stmt.find(char::is_whitespace)?;
    Some((&stmt[..idx], stmt[idx..].trim()))
}

fn parse_x86_lea(stmt: &str, out_op_idx: usize) -> Option<(u32, bool)> {
    let (mnem, rest) = split_mnemonic_and_args(stmt)?;
    if !mnem.eq_ignore_ascii_case("lea") && !mnem.eq_ignore_ascii_case("leaq") {
        return None;
    }
    let (lhs, rhs) = rest.split_once(',')?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();

    // Intel syntax: `lea ${0}, [rip + 2f]` or `lea ${0}, [2f + rip]`
    if matches_out_placeholder(lhs, out_op_idx) {
        let mut mem = rhs;
        for prefix in ["qword ptr", "dword ptr", "ptr"] {
            if mem.len() > prefix.len()
                && mem[..prefix.len()].eq_ignore_ascii_case(prefix)
                && mem.as_bytes()[prefix.len()].is_ascii_whitespace()
            {
                mem = mem[prefix.len()..].trim_start();
                break;
            }
        }
        let inner = mem.strip_prefix('[')?.strip_suffix(']')?.trim();
        let (a, b) = inner.split_once('+')?;
        let a = a.trim();
        let b = b.trim();
        if a.eq_ignore_ascii_case("rip") {
            return parse_numeric_label_ref(b);
        }
        if b.eq_ignore_ascii_case("rip") {
            return parse_numeric_label_ref(a);
        }
        return None;
    }

    // AT&T syntax: `leaq 2f(%rip), ${0}` / `lea 2f(%rip), ${0}`
    if matches_out_placeholder(rhs, out_op_idx) && lhs.len() > 6 {
        let split_at = lhs.len() - 6;
        if lhs[split_at..].eq_ignore_ascii_case("(%rip)") {
            return parse_numeric_label_ref(lhs[..split_at].trim());
        }
    }

    None
}

fn parse_arm64_adrp_add(s0: &str, s1: &str, out_op_idx: usize) -> Option<(u32, bool)> {
    let (m0, r0) = split_mnemonic_and_args(s0)?;
    if !m0.eq_ignore_ascii_case("adrp") {
        return None;
    }
    let (dst0, lbl0_str) = r0.split_once(',')?;
    if !matches_out_placeholder(dst0, out_op_idx) {
        return None;
    }
    let lbl0 = parse_numeric_label_ref(lbl0_str)?;

    let (m1, r1) = split_mnemonic_and_args(s1)?;
    if !m1.eq_ignore_ascii_case("add") {
        return None;
    }
    let mut parts = r1.split(',');
    let dst1 = parts.next()?.trim();
    let src1 = parts.next()?.trim();
    let lo12 = parts.next()?.trim();
    if parts.next().is_some() {
        return None;
    }
    if !matches_out_placeholder(dst1, out_op_idx) || !matches_out_placeholder(src1, out_op_idx) {
        return None;
    }
    if lo12.len() <= 6 || !lo12[..6].eq_ignore_ascii_case(":lo12:") {
        return None;
    }
    let lbl1 = parse_numeric_label_ref(&lo12[6..])?;
    if lbl0 != lbl1 {
        return None;
    }
    Some(lbl0)
}

fn parse_arm64_adr(s0: &str, out_op_idx: usize) -> Option<(u32, bool)> {
    let (m0, r0) = split_mnemonic_and_args(s0)?;
    if !m0.eq_ignore_ascii_case("adr") {
        return None;
    }
    let (dst0, lbl0_str) = r0.split_once(',')?;
    if !matches_out_placeholder(dst0, out_op_idx) {
        return None;
    }
    parse_numeric_label_ref(lbl0_str)
}

fn parse_int_literal(s: &str) -> Option<i128> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r.trim_start())
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r.trim_start())
    } else {
        (false, s)
    };
    let mag: u128 = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        if hex.is_empty() {
            return None;
        }
        u128::from_str_radix(hex, 16).ok()?
    } else {
        rest.parse::<u128>().ok()?
    };
    if neg {
        const MIN_ABS: u128 = (i128::MAX as u128) + 1;
        if mag > MIN_ABS {
            return None;
        }
        if mag == MIN_ABS {
            Some(i128::MIN)
        } else {
            Some(-(mag as i128))
        }
    } else {
        i128::try_from(mag).ok()
    }
}

fn parse_int_expr(s: &str, ir_operands: &[AsmOperandKind]) -> Option<i128> {
    let s = s.trim();
    if let Some(idx) = parse_placeholder_idx(s) {
        return match ir_operands.get(idx) {
            Some(AsmOperandKind::Const(v)) => Some(*v),
            _ => None,
        };
    }
    parse_int_literal(s)
}

fn strip_imgrel_suffix(s: &str) -> Option<&str> {
    let s = s.trim();
    const SUFFIX: &str = "@IMGREL";
    if s.len() > SUFFIX.len() && s[s.len() - SUFFIX.len()..].eq_ignore_ascii_case(SUFFIX) {
        Some(s[..s.len() - SUFFIX.len()].trim_end())
    } else {
        None
    }
}

fn split_sym_and_addend<'s>(s: &'s str, ir_operands: &[AsmOperandKind]) -> (&'s str, i64) {
    let s = s.trim();
    let bytes = s.as_bytes();
    let mut brace_depth = 0usize;
    let mut in_quotes = false;
    let mut last_op: Option<(usize, u8)> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                brace_depth = brace_depth.saturating_sub(1);
            } else if brace_depth == 0 && i > 0 && matches!(b, b'+' | b'-') {
                last_op = Some((i, b));
            }
        }
    }
    if let Some((pos, op)) = last_op {
        let lhs = s[..pos].trim();
        let rhs = s[pos + 1..].trim();
        if !lhs.is_empty()
            && let Some(delta) = parse_int_expr(rhs, ir_operands)
        {
            let signed = if op == b'+' {
                i64::try_from(delta).ok()
            } else {
                delta.checked_neg().and_then(|v| i64::try_from(v).ok())
            };
            if let Some(addend) = signed {
                return (lhs, addend);
            }
        }
    }
    (s, 0)
}

fn is_valid_asm_symbol_name(s: &str) -> bool {
    let raw = s.strip_prefix('\x01').unwrap_or(s);
    !raw.is_empty()
        && !raw.bytes().any(|b| {
            b.is_ascii_whitespace()
                || b.is_ascii_control()
                || matches!(b, b'[' | b']' | b'(' | b')' | b',' | b';')
        })
}

fn parse_reloc_expr(
    expr: &str,
    offset: u32,
    stmt_idx: usize,
    kind: DataRelocKind,
    ir_operands: &[AsmOperandKind],
) -> Option<PendingTableReloc> {
    let (base_raw, addend) = split_sym_and_addend(expr, ir_operands);
    let base = base_raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(base_raw)
        .trim();
    if let Some((label_num, is_forward)) = parse_numeric_label_ref(base) {
        return Some(PendingTableReloc::LocalLabel {
            offset,
            stmt_idx,
            label_num,
            is_forward,
            extra_addend: addend,
            kind,
        });
    }
    if let Some(idx) = parse_placeholder_idx(base) {
        return match ir_operands.get(idx) {
            Some(AsmOperandKind::Sym(gref)) => Some(PendingTableReloc::Global {
                offset,
                target: *gref,
                addend,
                kind,
            }),
            _ => None,
        };
    }
    if is_valid_asm_symbol_name(base) {
        return Some(PendingTableReloc::SymbolName {
            offset,
            name: base.to_owned(),
            addend,
            kind,
        });
    }
    None
}

fn is_rodata_pushsection(arg: &str) -> bool {
    let sec_tok = arg.split(',').next().unwrap_or("").trim();
    let sec_tok = sec_tok
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches('"');
    sec_tok == ".rdata"
        || sec_tok.starts_with(".rdata$")
        || sec_tok == ".rodata"
        || sec_tok.starts_with(".rodata.")
}

fn pad_to_align(bytes: &mut Vec<u8>, align: u32, fill: u8) {
    let a = align as usize;
    if a <= 1 {
        return;
    }
    let rem = bytes.len() % a;
    if rem != 0 {
        bytes.resize(bytes.len() + (a - rem), fill);
    }
}

fn resolve_numeric_label(
    defs: &[(usize, u32, u32)],
    use_stmt_idx: usize,
    label_num: u32,
    is_forward: bool,
) -> Option<u32> {
    if is_forward {
        defs.iter()
            .find(|&&(def_idx, num, _)| num == label_num && def_idx > use_stmt_idx)
            .map(|&(_, _, off)| off)
    } else {
        defs.iter()
            .rev()
            .find(|&&(def_idx, num, _)| num == label_num && def_idx < use_stmt_idx)
            .map(|&(_, _, off)| off)
    }
}

/// Attempts to recognize and parse a pure read-only `.pushsection .rdata` data-table +
/// address-load inline `asm!` template (such as Rust `panic_unwind/src/seh.rs`
/// `throw_exception`). Returns `None` if any line or operand does not match the exact
/// data-table pattern, causing the caller to fall back cleanly to regular `Opcode::InlineAsm`.
fn parse_rodata_table_asm(
    template: &str,
    ir_operands: &[AsmOperandKind],
    clobbers: &[String],
    arch: Arch,
) -> Option<ParsedRodataTable> {
    if !clobbers.is_empty() {
        return None;
    }

    let mut out_op_idx: Option<usize> = None;
    for (idx, op) in ir_operands.iter().enumerate() {
        match op {
            AsmOperandKind::Out { constraint, .. } | AsmOperandKind::LateOut { constraint, .. } => {
                if out_op_idx.is_some() || !is_gpr_constraint(constraint) {
                    return None;
                }
                out_op_idx = Some(idx);
            }
            AsmOperandKind::Const(_) | AsmOperandKind::Sym(_) => {}
            AsmOperandKind::In { .. }
            | AsmOperandKind::InOut { .. }
            | AsmOperandKind::InLateOut { .. }
            | AsmOperandKind::Label(_) => return None,
        }
    }
    let out_op_idx = out_op_idx?;

    let mut in_pushsection = false;
    let mut saw_pushsection = false;
    let mut stmt_idx: usize = 0;

    let mut code_stmts: Vec<(usize, String)> = Vec::new();
    let mut label_defs: Vec<(usize, u32, u32)> = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    let mut pending_relocs: Vec<PendingTableReloc> = Vec::new();
    let mut max_align: u32 = 1;

    for raw_line in template.lines() {
        let mut line = strip_asm_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if !in_pushsection {
            if let Some((dir, rest)) = split_mnemonic_and_args(line)
                && dir.eq_ignore_ascii_case(".pushsection")
            {
                if saw_pushsection || !is_rodata_pushsection(rest) {
                    return None;
                }
                in_pushsection = true;
                saw_pushsection = true;
                continue;
            }
            code_stmts.push((stmt_idx, line.to_owned()));
            stmt_idx += 1;
            continue;
        }

        // Inside `.pushsection .rdata ... .popsection`
        if line.eq_ignore_ascii_case(".popsection") {
            in_pushsection = false;
            continue;
        }

        while let Some((label_num, rest)) = peel_numeric_label(line) {
            let off = u32::try_from(bytes.len()).ok()?;
            label_defs.push((stmt_idx, label_num, off));
            stmt_idx += 1;
            line = rest;
        }
        if line.is_empty() {
            continue;
        }

        let (dir, rest) = split_mnemonic_and_args(line)?;
        let dir_lower = dir.to_ascii_lowercase();
        match dir_lower.as_str() {
            ".p2align" => {
                let mut parts = rest.split(',');
                let pow_v = parse_int_expr(parts.next()?, ir_operands)?;
                let pow = u32::try_from(pow_v).ok()?;
                if pow > 12 {
                    return None;
                }
                let fill = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(f) => u8::try_from(parse_int_expr(f, ir_operands)?).ok()?,
                    None => 0,
                };
                let align = 1u32 << pow;
                max_align = max_align.max(align);
                pad_to_align(&mut bytes, align, fill);
            }
            ".balign" => {
                let mut parts = rest.split(',');
                let align_v = parse_int_expr(parts.next()?, ir_operands)?;
                let align = u32::try_from(align_v).ok()?;
                if align == 0 || !align.is_power_of_two() || align > 4096 {
                    return None;
                }
                let fill = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(f) => u8::try_from(parse_int_expr(f, ir_operands)?).ok()?,
                    None => 0,
                };
                max_align = max_align.max(align);
                pad_to_align(&mut bytes, align, fill);
            }
            ".align" => {
                let mut parts = rest.split(',');
                let val = u32::try_from(parse_int_expr(parts.next()?, ir_operands)?).ok()?;
                let align = match arch {
                    Arch::AArch64 => {
                        if val > 12 {
                            return None;
                        }
                        1u32 << val
                    }
                    Arch::X86_64 => {
                        if val == 0 || !val.is_power_of_two() || val > 4096 {
                            return None;
                        }
                        val
                    }
                    Arch::Wasm32 => return None,
                };
                let fill = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(f) => u8::try_from(parse_int_expr(f, ir_operands)?).ok()?,
                    None => 0,
                };
                max_align = max_align.max(align);
                pad_to_align(&mut bytes, align, fill);
            }
            ".zero" | ".space" | ".skip" => {
                let mut parts = rest.split(',');
                let count = usize::try_from(parse_int_expr(parts.next()?, ir_operands)?).ok()?;
                if count > 65_536 {
                    return None;
                }
                let fill = match parts.next().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(f) => u8::try_from(parse_int_expr(f, ir_operands)?).ok()?,
                    None => 0,
                };
                bytes.resize(bytes.len().checked_add(count)?, fill);
            }
            ".rva" => {
                let mut saw_item = false;
                for raw_item in rest.split(',') {
                    let item = raw_item.trim();
                    if item.is_empty() || parse_int_expr(item, ir_operands).is_some() {
                        return None;
                    }
                    saw_item = true;
                    let off = u32::try_from(bytes.len()).ok()?;
                    let reloc = parse_reloc_expr(
                        item,
                        off,
                        stmt_idx,
                        DataRelocKind::ImgRel32,
                        ir_operands,
                    )?;
                    pending_relocs.push(reloc);
                    bytes.extend_from_slice(&[0u8; 4]);
                }
                if !saw_item {
                    return None;
                }
            }
            ".byte" | ".short" | ".word" | ".2byte" | ".hword" | ".long" | ".4byte" | ".int"
            | ".quad" | ".8byte" => {
                let width: usize = match dir_lower.as_str() {
                    ".byte" => 1,
                    ".short" | ".2byte" | ".hword" => 2,
                    ".word" => {
                        if arch == Arch::AArch64 {
                            4
                        } else {
                            2
                        }
                    }
                    ".long" | ".4byte" | ".int" => 4,
                    ".quad" | ".8byte" => 8,
                    _ => unreachable!(),
                };
                let mut saw_item = false;
                for raw_item in rest.split(',') {
                    let item = raw_item.trim();
                    if item.is_empty() {
                        return None;
                    }
                    saw_item = true;
                    let off = u32::try_from(bytes.len()).ok()?;
                    if let Some(base_expr) = strip_imgrel_suffix(item) {
                        if width != 4 {
                            return None;
                        }
                        let reloc = parse_reloc_expr(
                            base_expr,
                            off,
                            stmt_idx,
                            DataRelocKind::ImgRel32,
                            ir_operands,
                        )?;
                        pending_relocs.push(reloc);
                        bytes.extend_from_slice(&[0u8; 4]);
                    } else if let Some(int_val) = parse_int_expr(item, ir_operands) {
                        let le = (int_val as u128).to_le_bytes();
                        bytes.extend_from_slice(&le[..width]);
                    } else if width == 8 {
                        let reloc = parse_reloc_expr(
                            item,
                            off,
                            stmt_idx,
                            DataRelocKind::AbsPtr,
                            ir_operands,
                        )?;
                        pending_relocs.push(reloc);
                        bytes.extend_from_slice(&[0u8; 8]);
                    } else {
                        return None;
                    }
                }
                if !saw_item {
                    return None;
                }
            }
            _ => return None,
        }
        stmt_idx += 1;
    }

    if in_pushsection || !saw_pushsection || bytes.is_empty() {
        return None;
    }

    // Match the single address-load instruction(s) outside `.pushsection ... .popsection`.
    let (load_stmt_idx, load_label_num, load_is_forward) = match code_stmts.as_slice() {
        [(idx, s0)] => {
            let (lbl, fwd) =
                parse_x86_lea(s0, out_op_idx).or_else(|| parse_arm64_adr(s0, out_op_idx))?;
            (*idx, lbl, fwd)
        }
        [(idx0, s0), (_, s1)] => {
            let (lbl, fwd) = parse_arm64_adrp_add(s0, s1, out_op_idx)?;
            (*idx0, lbl, fwd)
        }
        _ => return None,
    };

    let load_offset =
        resolve_numeric_label(&label_defs, load_stmt_idx, load_label_num, load_is_forward)?;

    let mut relocs = Vec::with_capacity(pending_relocs.len());
    for pending in pending_relocs {
        match pending {
            PendingTableReloc::LocalLabel {
                offset,
                stmt_idx: use_idx,
                label_num,
                is_forward,
                extra_addend,
                kind,
            } => {
                let target_off = resolve_numeric_label(&label_defs, use_idx, label_num, is_forward)?;
                let addend = i64::from(target_off).checked_add(extra_addend)?;
                relocs.push(ParsedTableReloc {
                    offset,
                    target: ParsedTableRelocTarget::SelfData,
                    addend,
                    kind,
                });
            }
            PendingTableReloc::Global {
                offset,
                target,
                addend,
                kind,
            } => {
                relocs.push(ParsedTableReloc {
                    offset,
                    target: ParsedTableRelocTarget::Global(target),
                    addend,
                    kind,
                });
            }
            PendingTableReloc::SymbolName {
                offset,
                name,
                addend,
                kind,
            } => {
                relocs.push(ParsedTableReloc {
                    offset,
                    target: ParsedTableRelocTarget::SymbolName(name),
                    addend,
                    kind,
                });
            }
        }
    }

    Some(ParsedRodataTable {
        align: max_align.max(1),
        bytes,
        relocs,
        load_offset,
    })
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    fn resolve_asm_symbol_ref(&self, raw_name: &str) -> GlobalRef {
        let norm = self.cx.normalize_symbol_name(raw_name);
        {
            let st = self.cx.state.borrow();
            if let Some(&fid) = st.func_by_name.get(norm) {
                return GlobalRef::Func(fid);
            }
            if let Some(&did) = st.data_by_name.get(norm) {
                return GlobalRef::Data(did);
            }
            if self.cx.target.os == Os::MacOs {
                if let Some(unprefixed) = norm.strip_prefix('_') {
                    if let Some(&fid) = st.func_by_name.get(unprefixed) {
                        return GlobalRef::Func(fid);
                    }
                    if let Some(&did) = st.data_by_name.get(unprefixed) {
                        return GlobalRef::Data(did);
                    }
                }
                let verbatim = format!("\x01{norm}");
                if let Some(&fid) = st.func_by_name.get(&verbatim) {
                    return GlobalRef::Func(fid);
                }
                if let Some(&did) = st.data_by_name.get(&verbatim) {
                    return GlobalRef::Data(did);
                }
            }
        }
        let did = self.cx.declare_extern_data_symbol(norm);
        GlobalRef::Data(did)
    }

    fn try_lower_rodata_table_asm(
        &mut self,
        template_str: &str,
        ir_operands: &[AsmOperandKind],
        clobbers: &[String],
        out_places: &[(
            Option<rustc_codegen_ssa::mir::place::PlaceRef<'tcx, WzValue>>,
            TypeId,
        )],
    ) -> bool {
        let [(out_place, out_ty)] = out_places else {
            return false;
        };
        if *out_ty != TypeId::PTR && !out_ty.is_int() {
            return false;
        }
        let Some(parsed) =
            parse_rodata_table_asm(template_str, ir_operands, clobbers, self.cx.target.arch)
        else {
            return false;
        };

        // Pre-resolve external symbol references before mutating the data-object table.
        let mut resolved_targets: Vec<(u32, Option<GlobalRef>, i64, DataRelocKind)> =
            Vec::with_capacity(parsed.relocs.len());
        for rel in parsed.relocs {
            let target = match rel.target {
                ParsedTableRelocTarget::SelfData => None,
                ParsedTableRelocTarget::Global(gref) => Some(gref),
                ParsedTableRelocTarget::SymbolName(name) => {
                    Some(self.resolve_asm_symbol_ref(&name))
                }
            };
            resolved_targets.push((rel.offset, target, rel.addend, rel.kind));
        }

        let data_id = {
            let mut st = self.cx.state.borrow_mut();
            let name = st.next_anon_name("asm_rdata");
            let did = st.module.add_data_object(
                name.clone(),
                parsed.align,
                DataSection::Rodata,
                parsed.bytes,
            );
            {
                let obj = &mut st.module.data_objects[did.index()];
                obj.linkage = Linkage::Internal;
                obj.visibility = Visibility::Hidden;
                obj.writable = false;
                obj.relocs.reserve(resolved_targets.len());
                for (offset, target, addend, kind) in resolved_targets {
                    obj.relocs.push(DataReloc {
                        offset,
                        target: target.unwrap_or(GlobalRef::Data(did)),
                        addend,
                        kind,
                    });
                }
            }
            st.data_by_name.insert(name, did);
            did
        };

        let ptr_val = self.cx.state.borrow_mut().materialize_hoisted_const(
            self.func,
            HoistedConstKey::GlobalAddr(GlobalRef::Data(data_id), i64::from(parsed.load_offset)),
        );

        if let Some(place) = out_place {
            let val_id = if *out_ty == TypeId::PTR {
                ptr_val
            } else {
                self.emit_inst(
                    Opcode::PtrToInt,
                    *out_ty,
                    &[ptr_val.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            let ssa_v = self.ssa(val_id, *out_ty);
            OperandValue::Immediate(ssa_v).store(self, *place);
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{DataId, FuncId};

    #[test]
    fn parse_panic_unwind_seh_x86_64_table() {
        let template = "\
lea ${0}, [rip + 2f]
.pushsection .rdata,\"dr\"
.p2align 2
2:
.long 0
.long exception_cleanup@IMGREL
.long 0
.long 3f@IMGREL
3:
.long 1
.long 4f@IMGREL
4:
.long 0
.long TYPE_DESCRIPTOR@IMGREL
.long 0
.long -1
.long 0
.long ${1}
.long exception_copy@IMGREL
.popsection";
        let ops = vec![
            AsmOperandKind::Out {
                constraint: "X86(reg)".to_owned(),
                ty: TypeId::PTR,
            },
            AsmOperandKind::Const(24),
        ];
        let parsed = parse_rodata_table_asm(template, &ops, &[], Arch::X86_64)
            .expect("x86-64 SEH table must parse");
        assert_eq!(parsed.align, 4);
        assert_eq!(parsed.load_offset, 0);
        assert_eq!(parsed.bytes.len(), 52);
        assert_eq!(&parsed.bytes[16..20], &1u32.to_le_bytes());
        assert_eq!(&parsed.bytes[36..40], &(-1i32).to_le_bytes());
        assert_eq!(&parsed.bytes[44..48], &24u32.to_le_bytes());
        assert_eq!(parsed.relocs.len(), 5);
        assert_eq!(parsed.relocs[0].offset, 4);
        assert_eq!(parsed.relocs[0].kind, DataRelocKind::ImgRel32);
        assert!(matches!(
            parsed.relocs[0].target,
            ParsedTableRelocTarget::SymbolName(ref s) if s == "exception_cleanup"
        ));
        assert_eq!(parsed.relocs[1].offset, 12);
        assert_eq!(parsed.relocs[1].addend, 16);
        assert!(matches!(
            parsed.relocs[1].target,
            ParsedTableRelocTarget::SelfData
        ));
        assert_eq!(parsed.relocs[2].offset, 20);
        assert_eq!(parsed.relocs[2].addend, 24);
        assert!(matches!(
            parsed.relocs[2].target,
            ParsedTableRelocTarget::SelfData
        ));
        assert_eq!(parsed.relocs[3].offset, 28);
        assert!(matches!(
            parsed.relocs[3].target,
            ParsedTableRelocTarget::SymbolName(ref s) if s == "TYPE_DESCRIPTOR"
        ));
        assert_eq!(parsed.relocs[4].offset, 48);
        assert!(matches!(
            parsed.relocs[4].target,
            ParsedTableRelocTarget::SymbolName(ref s) if s == "exception_copy"
        ));
    }

    #[test]
    fn parse_panic_unwind_seh_aarch64_table_with_sym_operands() {
        let template = "\
adrp ${0}, 2f
add ${0}, ${0}, :lo12:2f
.pushsection .rdata,\"dr\"
.p2align 2
2:
.long 0
.long ${1}@IMGREL
.long 0
.long 3f@IMGREL
3:
.long 1
.long 4f@IMGREL
4:
.long 0
.long ${2}@IMGREL
.long 0
.long -1
.long 0
.long ${3}
.long ${4}@IMGREL
.popsection";
        let ops = vec![
            AsmOperandKind::Out {
                constraint: "AArch64(reg)".to_owned(),
                ty: TypeId::PTR,
            },
            AsmOperandKind::Sym(GlobalRef::Func(FuncId::new(10))),
            AsmOperandKind::Sym(GlobalRef::Data(DataId::new(20))),
            AsmOperandKind::Const(32),
            AsmOperandKind::Sym(GlobalRef::Func(FuncId::new(11))),
        ];
        let parsed = parse_rodata_table_asm(template, &ops, &[], Arch::AArch64)
            .expect("aarch64 SEH table must parse");
        assert_eq!(parsed.align, 4);
        assert_eq!(parsed.load_offset, 0);
        assert_eq!(parsed.bytes.len(), 52);
        assert_eq!(&parsed.bytes[44..48], &32u32.to_le_bytes());
        assert_eq!(parsed.relocs.len(), 5);
        assert!(matches!(
            parsed.relocs[0].target,
            ParsedTableRelocTarget::Global(GlobalRef::Func(f)) if f == FuncId::new(10)
        ));
        assert!(matches!(
            parsed.relocs[3].target,
            ParsedTableRelocTarget::Global(GlobalRef::Data(d)) if d == DataId::new(20)
        ));
    }

    #[test]
    fn parse_att_syntax_and_nonzero_load_offset_and_msvc_symbol_with_at() {
        let template = "\
.pushsection .rdata,\"dr\"
.p2align 3
.quad 0x1122334455667788
2:
.long ??_7type_info@@6B@@IMGREL
.popsection
leaq 2b(%rip), ${0}";
        let ops = vec![AsmOperandKind::Out {
            constraint: "reg".to_owned(),
            ty: TypeId::I64,
        }];
        let parsed = parse_rodata_table_asm(template, &ops, &[], Arch::X86_64)
            .expect("AT&T backward label table must parse");
        assert_eq!(parsed.align, 8);
        assert_eq!(parsed.load_offset, 8);
        assert_eq!(parsed.bytes.len(), 12);
        assert_eq!(parsed.relocs.len(), 1);
        assert_eq!(parsed.relocs[0].offset, 8);
        assert!(matches!(
            parsed.relocs[0].target,
            ParsedTableRelocTarget::SymbolName(ref s) if s == "??_7type_info@@6B@"
        ));
    }

    #[test]
    fn rejects_non_rodata_or_extra_instructions() {
        let ops = vec![AsmOperandKind::Out {
            constraint: "X86(reg)".to_owned(),
            ty: TypeId::PTR,
        }];
        // Writable `.data` section must not be lowered to `.rodata`.
        let bad_sec = "lea ${0}, [rip + 2f]\n.pushsection .data\n2:\n.long 0\n.popsection";
        assert!(parse_rodata_table_asm(bad_sec, &ops, &[], Arch::X86_64).is_none());

        // Extra runtime instruction must fall back to regular InlineAsm.
        let extra_inst = "nop\nlea ${0}, [rip + 2f]\n.pushsection .rdata,\"dr\"\n2:\n.long 0\n.popsection";
        assert!(parse_rodata_table_asm(extra_inst, &ops, &[], Arch::X86_64).is_none());

        // Non-GPR output class must not match.
        let xmm_ops = vec![AsmOperandKind::Out {
            constraint: "X86(xmm_reg)".to_owned(),
            ty: TypeId::F64,
        }];
        let valid = "lea ${0}, [rip + 2f]\n.pushsection .rdata,\"dr\"\n2:\n.long 0\n.popsection";
        assert!(parse_rodata_table_asm(valid, &xmm_ops, &[], Arch::X86_64).is_none());
    }

    #[test]
    fn global_asm_att_syntax_restores_intel_syntax_for_subsequent_blocks() {
        let att_block = wrap_global_asm_syntax(
            Arch::X86_64,
            InlineAsmOptions::ATT_SYNTAX,
            "movq %rdi, %rax",
        );
        let intel_block = wrap_global_asm_syntax(
            Arch::X86_64,
            InlineAsmOptions::empty(),
            "mov rax, rdi",
        );

        assert_eq!(
            att_block,
            ".att_syntax\nmovq %rdi, %rax\n.intel_syntax noprefix\n"
        );
        assert_eq!(intel_block, "mov rax, rdi");

        // When concatenated in one CGU, the active syntax directive entering the
        // second block must be `.intel_syntax noprefix`, never leaked `.att_syntax`.
        let combined = format!("{att_block}\n{intel_block}");
        let mut active_att = false;
        let mut intel_seen_in_intel_mode = false;
        for line in combined.lines().map(str::trim) {
            if line == ".att_syntax" || line.starts_with(".att_syntax ") {
                active_att = true;
            } else if line == ".intel_syntax noprefix" {
                active_att = false;
            } else if line == "mov rax, rdi" {
                assert!(!active_att, "ATT syntax leaked into subsequent Intel global_asm block");
                intel_seen_in_intel_mode = true;
            }
        }
        assert!(intel_seen_in_intel_mode);

        // Trailing newline in AT&T body must not break directive placement.
        let att_with_nl = wrap_global_asm_syntax(
            Arch::X86_64,
            InlineAsmOptions::ATT_SYNTAX,
            "nop\n",
        );
        assert_eq!(att_with_nl, ".att_syntax\nnop\n.intel_syntax noprefix\n");

        // Non-x86-64 architectures must never emit x86 `.att_syntax`/`.intel_syntax`.
        let arm_block = wrap_global_asm_syntax(
            Arch::AArch64,
            InlineAsmOptions::ATT_SYNTAX,
            "ret",
        );
        assert_eq!(arm_block, "ret");
    }

    #[test]
    fn render_template_remaps_indices_across_discarded_fixed_reg_clobbers() {
        use rustc_span::DUMMY_SP;

        // Simulates:
        //   asm!("mov {2:e}, {1:e}\nadd {2}, {4}",
        //        out("rax") _,       // orig 0 -> None (clobber)
        //        in(reg) src,        // orig 1 -> ir 0
        //        out(reg) dst,       // orig 2 -> ir 1
        //        out("rcx") _,       // orig 3 -> None (clobber)
        //        const 7)            // orig 4 -> ir 2
        let template = vec![
            InlineAsmTemplatePiece::String("mov ".into()),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx: 2,
                modifier: Some('e'),
                span: DUMMY_SP,
            },
            InlineAsmTemplatePiece::String(", ".into()),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx: 1,
                modifier: Some('e'),
                span: DUMMY_SP,
            },
            InlineAsmTemplatePiece::String("\nadd ".into()),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx: 2,
                modifier: None,
                span: DUMMY_SP,
            },
            InlineAsmTemplatePiece::String(", ".into()),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx: 4,
                modifier: None,
                span: DUMMY_SP,
            },
        ];
        let map = [None, Some(0), Some(1), None, Some(2)];
        assert_eq!(
            render_template_remapped(&template, &map),
            "mov ${1:e}, ${0:e}\nadd ${1}, ${2}"
        );
    }

    #[test]
    fn discarded_out_type_matches_vector_and_predicate_register_classes() {
        assert_eq!(discarded_out_type_for_constraint("X86(reg)"), TypeId::I64);
        assert_eq!(discarded_out_type_for_constraint("X86(reg_abcd)"), TypeId::I64);
        assert_eq!(discarded_out_type_for_constraint("X86(xmm_reg)"), TypeId::V128_I64);
        assert_eq!(discarded_out_type_for_constraint("X86(ymm_reg)"), TypeId::V256_I64);
        assert_eq!(discarded_out_type_for_constraint("X86(zmm_reg)"), TypeId::V512_I64);
        assert_eq!(discarded_out_type_for_constraint("X86(kreg)"), TypeId::I16);
        assert_eq!(discarded_out_type_for_constraint("X86(kreg0)"), TypeId::I16);
        assert_eq!(discarded_out_type_for_constraint("AArch64(reg)"), TypeId::I64);
        assert_eq!(discarded_out_type_for_constraint("AArch64(vreg)"), TypeId::V128_I64);
        assert_eq!(discarded_out_type_for_constraint("AArch64(vreg_low16)"), TypeId::V128_I64);
        assert_eq!(discarded_out_type_for_constraint("Arm(qreg)"), TypeId::V128_I64);
        assert_eq!(discarded_out_type_for_constraint("AArch64(preg)"), TypeId::I64);
    }

    #[test]
    fn parse_rodata_table_word_width_is_4b_on_aarch64_and_2b_on_x86_64() {
        let arm_ops = vec![AsmOperandKind::Out {
            constraint: "AArch64(reg)".to_owned(),
            ty: TypeId::PTR,
        }];
        let arm_tpl = "\
adr ${0}, 2f
.pushsection .rdata,\"dr\"
.p2align 2
2:
.word 0x11223344
.hword 0x5566
.short 0x7788
.word target_fn@IMGREL
.popsection";
        let arm = parse_rodata_table_asm(arm_tpl, &arm_ops, &[], Arch::AArch64)
            .expect("AArch64 .word must be 4 bytes and support @IMGREL");
        assert_eq!(arm.bytes.len(), 12);
        assert_eq!(&arm.bytes[0..4], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&arm.bytes[4..6], &0x5566u16.to_le_bytes());
        assert_eq!(&arm.bytes[6..8], &0x7788u16.to_le_bytes());
        assert_eq!(arm.relocs.len(), 1);
        assert_eq!(arm.relocs[0].offset, 8);
        assert_eq!(arm.relocs[0].kind, DataRelocKind::ImgRel32);

        let x86_ops = vec![AsmOperandKind::Out {
            constraint: "X86(reg)".to_owned(),
            ty: TypeId::PTR,
        }];
        let x86_tpl = "\
lea ${0}, [rip + 2f]
.pushsection .rdata,\"dr\"
2:
.word 0x1234, 0x5678
.popsection";
        let x86 = parse_rodata_table_asm(x86_tpl, &x86_ops, &[], Arch::X86_64)
            .expect("x86-64 .word must stay 2 bytes");
        assert_eq!(x86.bytes, [0x34, 0x12, 0x78, 0x56]);

        // x86-64 2-byte `.word` must reject 4-byte `@IMGREL` relocations.
        let bad_x86 = "lea ${0}, [rip + 2f]\n.pushsection .rdata,\"dr\"\n2:\n.word target_fn@IMGREL\n.popsection";
        assert!(parse_rodata_table_asm(bad_x86, &x86_ops, &[], Arch::X86_64).is_none());
    }

    #[test]
    fn parse_rodata_table_supports_coff_rva_directive() {
        let ops = vec![
            AsmOperandKind::Out {
                constraint: "X86(reg)".to_owned(),
                ty: TypeId::PTR,
            },
            AsmOperandKind::Sym(GlobalRef::Func(FuncId::new(7))),
        ];
        let template = "\
lea ${0}, [rip + 2f]
.pushsection .rdata,\"dr\"
.p2align 2
2:
.rva exception_cleanup, 3f
3:
.rva ${1} + 4
.popsection";
        let parsed = parse_rodata_table_asm(template, &ops, &[], Arch::X86_64)
            .expect("COFF .rva directive must parse");
        assert_eq!(parsed.bytes.len(), 12);
        assert_eq!(parsed.relocs.len(), 3);
        assert_eq!(parsed.relocs[0].offset, 0);
        assert_eq!(parsed.relocs[0].kind, DataRelocKind::ImgRel32);
        assert!(matches!(
            parsed.relocs[0].target,
            ParsedTableRelocTarget::SymbolName(ref s) if s == "exception_cleanup"
        ));
        assert_eq!(parsed.relocs[1].offset, 4);
        assert_eq!(parsed.relocs[1].kind, DataRelocKind::ImgRel32);
        assert_eq!(parsed.relocs[1].addend, 8);
        assert!(matches!(
            parsed.relocs[1].target,
            ParsedTableRelocTarget::SelfData
        ));
        assert_eq!(parsed.relocs[2].offset, 8);
        assert_eq!(parsed.relocs[2].kind, DataRelocKind::ImgRel32);
        assert_eq!(parsed.relocs[2].addend, 4);
        assert!(matches!(
            parsed.relocs[2].target,
            ParsedTableRelocTarget::Global(GlobalRef::Func(f)) if f == FuncId::new(7)
        ));

        // Bare integer literal `.rva 0` must be rejected rather than treated as a symbol.
        let bad_rva = "lea ${0}, [rip + 2f]\n.pushsection .rdata,\"dr\"\n2:\n.rva 0\n.popsection";
        assert!(parse_rodata_table_asm(bad_rva, &ops, &[], Arch::X86_64).is_none());
    }
}
