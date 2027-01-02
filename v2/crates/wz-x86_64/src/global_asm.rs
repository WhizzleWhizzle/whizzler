//! Clean-room pure-Rust x86-64 module-level `global_asm!` assembler built on
//! the shared [`wz_asm`] GAS frontend and [`crate::enc::Assembler`].
//!
//! Zero `unsafe` code, zero `libLLVM` dependency. Supports Intel (default) and
//! AT&T syntax (`.intel_syntax noprefix` / `.att_syntax`), local numeric labels
//! (`1:`/`1f`/`1b`), PIC/RIP-relative symbols, GAS macros/conditionals, DWARF
//! `.cfi_*` unwind records, and Windows x64 `.seh_*` unwind records.

use rustc_hash::FxHashMap;
use wz_asm::directives::SyntaxMode;
use wz_asm::driver::{
    ArchAsmEmitter, AssembledFunctionBody, ExistingSymbols, FnEvent, FunctionAsmInput,
    GlobalAsmFunctionAlias, SymbolResolver, assemble_global_asm, linker_name_for_ir,
};
use wz_asm::expr::{ExprEnv, ExprValue, RelocModifier, eval_expr};
use wz_asm::lexer::{parse_numeric_label_ref, split_csv_respecting_quotes};
use wz_asm::AsmError;
use wz_ir::{FuncEntry, Module};
use wz_obj::{
    Linkage as ObjLinkage, ObjSymbolId, Relocation, SectionKind as ObjSectionKind, UnwindRecord,
    Visibility as ObjVisibility,
};
use wz_target::Arch;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp, ShiftOp};
use crate::enc::regs::{Cc, Gpr, GprRm, GprSize, LabelId, Mem, Scale, Segment, SymRef, SymReloc, VecReg, VecRm};
use crate::enc::table_emit::{AsmSymLookup, try_emit_x86_table_asm};

/// One x86-64 function symbol assembled from a module-level `global_asm!` block.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub unwind: Option<UnwindRecord>,
}

/// One static data object (or zero-byte section anchor) assembled from `global_asm!`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmData {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section: ObjSectionKind,
    pub section_override: Option<String>,
    pub comdat: Option<String>,
    pub bytes: Vec<u8>,
    pub zero_fill_len: u64,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub retained: bool,
}

/// An external symbol referenced solely by `global_asm!` (not already declared by IR).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmExtern {
    pub sym: SymRef,
    pub name: String,
    pub weak_import: bool,
}

/// Complete assembled output of all `module.global_asm` blocks on x86-64.
#[derive(Clone, Debug, Default)]
pub struct GlobalAsmOutput {
    pub functions: Vec<GlobalAsmFunction>,
    pub function_aliases: Vec<GlobalAsmFunctionAlias>,
    pub data: Vec<GlobalAsmData>,
    pub externs: Vec<GlobalAsmExtern>,
    pub weak_extern_syms: Vec<SymRef>,
}

/// Compiles all non-empty `module.global_asm` blocks into x86-64 machine code,
/// data objects, relocations, and DWARF/SEH unwind records.
pub fn compile_global_asm(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<GlobalAsmOutput, CodegenError> {
    compile_global_asm_with_extern_data(module, func_syms, data_syms, &[], next_sym)
}

pub(crate) fn compile_global_asm_with_extern_data(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    extern_data: &[bool],
    next_sym: &mut u32,
) -> Result<GlobalAsmOutput, CodegenError> {
    if module.global_asm.iter().all(|s| s.trim().is_empty()) {
        return Ok(GlobalAsmOutput::default());
    }

    let obj_fmt = module.target.object_format();
    let mut existing = ExistingSymbols::default();
    for (idx, entry) in module.func_index.iter().enumerate() {
        let sym = ObjSymbolId(func_syms[idx].0);
        match *entry {
            FuncEntry::Extern(ei) => {
                let lname = linker_name_for_ir(&module.extern_funcs[ei as usize].name, obj_fmt);
                existing.extern_funcs.entry(lname.clone()).or_insert(sym);
                existing.all_syms.entry(lname).or_insert(sym);
            }
            FuncEntry::Defined(fi) => {
                let lname = linker_name_for_ir(&module.functions[fi as usize].name, obj_fmt);
                existing.all_syms.entry(lname).or_insert(sym);
            }
        }
    }
    for (idx, d) in module.data_objects.iter().enumerate() {
        let lname = linker_name_for_ir(&d.name, obj_fmt);
        let sym = ObjSymbolId(data_syms[idx].0);
        if extern_data.get(idx).copied().unwrap_or(false) {
            existing.extern_data.entry(lname.clone()).or_insert(sym);
        }
        existing.all_syms.entry(lname).or_insert(sym);
    }

    let mut emitter = X86_64AsmEmitter;
    let out = assemble_global_asm(&module.global_asm, module.target, &existing, next_sym, &mut emitter)
        .map_err(|e| CodegenError::new(format!("wz-x86_64: global_asm failed: {e}")))?;

    Ok(GlobalAsmOutput {
        function_aliases: out.function_aliases,
        functions: out
            .functions
            .into_iter()
            .map(|f| GlobalAsmFunction {
                sym: SymRef(f.sym.0),
                name: f.name,
                linkage: f.linkage,
                visibility: f.visibility,
                section_override: f.section_override,
                comdat: f.comdat,
                bytes: f.bytes,
                align: f.align,
                relocs: f.relocs,
                unwind: f.unwind,
            })
            .collect(),
        data: out
            .data_objects
            .into_iter()
            .map(|d| GlobalAsmData {
                sym: SymRef(d.sym.0),
                name: d.name,
                linkage: d.linkage,
                visibility: d.visibility,
                section: d.section,
                section_override: d.section_override,
                comdat: d.comdat,
                bytes: d.bytes,
                zero_fill_len: d.zero_fill_len,
                align: d.align,
                relocs: d.relocs,
                retained: d.retained,
            })
            .collect(),
        externs: out
            .extern_syms
            .into_iter()
            .map(|e| GlobalAsmExtern {
                sym: SymRef(e.sym.0),
                name: e.name,
                weak_import: e.weak_import,
            })
            .collect(),
        weak_extern_syms: out
            .weak_extern_syms
            .into_iter()
            .map(|s| SymRef(s.0))
            .collect(),
    })
}

/// Pure-Rust x86-64 [`ArchAsmEmitter`] implementation.
pub struct X86_64AsmEmitter;

impl ArchAsmEmitter for X86_64AsmEmitter {
    fn arch(&self) -> Arch {
        Arch::X86_64
    }

    fn default_syntax(&self) -> SyntaxMode {
        SyntaxMode::Intel
    }

    fn default_text_align(&self) -> u32 {
        1
    }

    fn assemble_function(
        &mut self,
        input: &FunctionAsmInput<'_>,
        resolver: &mut dyn SymbolResolver,
    ) -> Result<AssembledFunctionBody, AsmError> {
        let mut a = Assembler::new();
        let mut numeric_defs: Vec<(u32, usize, LabelId)> = Vec::new();
        let mut local_defs: FxHashMap<String, LabelId> = FxHashMap::default();
        let mut event_markers: Vec<LabelId> = Vec::with_capacity(input.events.len());

        for (idx, ev) in input.events.iter().enumerate() {
            event_markers.push(a.create_marker_label());
            match ev {
                FnEvent::NumericLabel(num) => {
                    numeric_defs.push((*num, idx, a.create_label()));
                }
                FnEvent::LocalLabel(name) => {
                    if local_defs.contains_key(name) {
                        return Err(AsmError::new(format!(
                            "duplicate local label `{name}` in `{}`",
                            input.name
                        )));
                    }
                    local_defs.insert(name.clone(), a.create_label());
                }
                _ => {}
            }
        }

        let mut num_cursor = 0usize;
        for (idx, ev) in input.events.iter().enumerate() {
            a.bind_label(event_markers[idx]);
            match ev {
                FnEvent::NumericLabel(_) => {
                    let (_, _, lbl) = numeric_defs[num_cursor];
                    num_cursor += 1;
                    a.bind_label(lbl);
                }
                FnEvent::LocalLabel(name) => {
                    a.bind_label(local_defs[name]);
                }
                FnEvent::RawBytes(bytes) => {
                    a.emit_raw(bytes);
                }
                FnEvent::Align { align, fill } => {
                    let cur = a.offset();
                    let mask = align.saturating_sub(1);
                    let rem = cur & mask;
                    if rem != 0 {
                        let pad = (align - rem) as usize;
                        if *fill == 0 || *fill == 0x90 {
                            a.nop_len(pad);
                        } else {
                            let buf = vec![*fill; pad];
                            a.emit_raw(&buf);
                        }
                    }
                }
                FnEvent::Cfi(_) | FnEvent::Seh(_) => {}
                FnEvent::Instruction {
                    mnemonic,
                    operands,
                    syntax,
                    raw_stmt,
                } => {
                    let ctx = InstCtx {
                        func_name: input.name,
                        event_idx: idx,
                        syntax: *syntax,
                        equ_env: input.equ_env,
                        numeric_defs: &numeric_defs,
                        local_defs: &local_defs,
                    };
                    emit_x86_instruction(&mut a, mnemonic, operands, raw_stmt, &ctx, resolver)?;
                }
            }
        }

        let assembled = a
            .finish(input.target.object_format())
            .map_err(|e| AsmError::new(format!("encode error in `{}`: {e}", input.name)))?;
        let event_offsets = event_markers
            .into_iter()
            .map(|lbl| assembled.label_offsets[lbl.0 as usize])
            .collect();

        Ok(AssembledFunctionBody {
            bytes: assembled.bytes,
            align: input.align.max(assembled.align),
            relocs: assembled.relocs,
            event_offsets,
        })
    }
}

struct InstCtx<'a> {
    func_name: &'a str,
    event_idx: usize,
    syntax: SyntaxMode,
    equ_env: &'a ExprEnv,
    numeric_defs: &'a [(u32, usize, LabelId)],
    local_defs: &'a FxHashMap<String, LabelId>,
}

impl<'a> InstCtx<'a> {
    fn find_numeric(&self, num: u32, forward: bool) -> Result<LabelId, AsmError> {
        let found = if forward {
            self.numeric_defs
                .iter()
                .find(|&&(n, p, _)| n == num && p > self.event_idx)
                .map(|&(_, _, l)| l)
        } else {
            self.numeric_defs
                .iter()
                .rev()
                .find(|&&(n, p, _)| n == num && p < self.event_idx)
                .map(|&(_, _, l)| l)
        };
        found.ok_or_else(|| {
            let dir = if forward { 'f' } else { 'b' };
            AsmError::new(format!(
                "undefined numeric label `{num}{dir}` in `{}`",
                self.func_name
            ))
        })
    }
}

#[derive(Clone, Debug)]
enum ParsedOp {
    Gpr(Gpr, GprSize),
    Vec(VecReg),
    Mem(Mem, Option<GprSize>),
    SegAbs(Segment, i32, Option<GprSize>),
    Imm(i128),
    BranchLabel,
    BranchSym,
}

fn emit_x86_instruction(
    a: &mut Assembler,
    raw_mnem: &str,
    raw_ops: &str,
    raw_stmt: &str,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<(), AsmError> {
    let mut lock = false;
    let mut mnem_owned = raw_mnem.to_ascii_lowercase();
    let mut ops_str = raw_ops.trim();
    let mut rep = false;
    let mut repne = false;

    loop {
        match mnem_owned.as_str() {
            "lock" => {
                lock = true;
            }
            "rep" | "repe" | "repz" => {
                rep = true;
            }
            "repne" | "repnz" => {
                repne = true;
            }
            _ => break,
        }
        let mut sp = ops_str.splitn(2, |c: char| c.is_ascii_whitespace());
        mnem_owned = sp.next().unwrap_or("").to_ascii_lowercase();
        ops_str = sp.next().unwrap_or("").trim();
    }

    if rep {
        a.emit_raw(&[0xF3]);
    } else if repne {
        a.emit_raw(&[0xF2]);
    }

    let att = ctx.syntax == SyntaxMode::Att;

    // Leading `{evex}` / `{vex}` pseudo-prefixes go straight to the clean-room table emitter.
    if matches!(mnem_owned.as_str(), "{evex}" | "{vex}" | "{vex2}" | "{vex3}") {
        return emit_via_table_fallback(a, &mnem_owned, ops_str, att, lock, ctx, resolver, raw_stmt);
    }

    // Zero-operand instructions.
    if ops_str.is_empty() {
        return emit_zero_op(a, &mnem_owned, raw_stmt).or_else(|_| {
            emit_via_table_fallback(a, &mnem_owned, "", att, lock, ctx, resolver, raw_stmt)
        });
    }

    // Split operands respecting parentheses/brackets/quotes.
    let raw_op_list: Vec<&str> = split_csv_respecting_quotes(ops_str)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    // Control-flow branches & calls (handled before AT&T suffix stripping so `jb`/`jl`/`je` aren't stripped!).
    if raw_op_list.len() == 1 {
        if try_emit_branch_or_call(a, &mnem_owned, raw_op_list[0], att, ctx, resolver)?.is_some() {
            return Ok(());
        }
        if mnem_owned == "ret" || mnem_owned == "retq" {
            let imm = eval_imm_operand(raw_op_list[0], att, ctx.equ_env)?;
            let imm16 = u16::try_from(imm)
                .map_err(|_| AsmError::new(format!("`ret` immediate out of u16: `{raw_stmt}`")))?;
            a.emit_raw(&[0xC2]);
            a.emit_raw(&imm16.to_le_bytes());
            return Ok(());
        }
        if mnem_owned == "int" {
            let imm = eval_imm_operand(raw_op_list[0], att, ctx.equ_env)?;
            let v = u8::try_from(imm)
                .map_err(|_| AsmError::new(format!("`int` vector out of u8: `{raw_stmt}`")))?;
            if v == 3 {
                a.int3();
            } else {
                a.int_imm(v);
            }
            return Ok(());
        }
    }

    // Strip AT&T size suffix (`b`/`w`/`l`/`q`) where appropriate.
    let (mnem, att_size) = if att {
        strip_att_suffix(&mnem_owned)
    } else {
        (mnem_owned.as_str(), None)
    };

    // Fast path for standard GP/legacy forms; fall back to clean-room `isa_tables` + `table_emit`
    // for all v1.2 x86-64 extensions (BMI/ADX/CET/system/SSE–AVX2/FMA/VNNI/AVX-512/AMX/x87).
    let fast_res: Option<Result<(), AsmError>> = if raw_op_list.len() == 1
        && let Some(cc) = mnem.strip_prefix("set").and_then(parse_cc)
    {
        match parse_operand(raw_op_list[0], att, ctx, resolver)
            .and_then(|op| op_to_gpr_rm(&op, raw_stmt))
        {
            Ok(rm) => Some(a.setcc(cc, rm).map_err(|e| AsmError::new(e.to_string()))),
            Err(e) => Some(Err(e)),
        }
    } else if raw_op_list.len() == 1 {
        match parse_operand(raw_op_list[0], att, ctx, resolver) {
            // The table's 64-bit forms can otherwise swallow a suffix mismatch.
            Ok(op @ (ParsedOp::Gpr(..) | ParsedOp::Imm(_))) if matches!(mnem, "push" | "pop") => {
                return emit_unary_op(a, mnem, att_size, lock, &op, raw_stmt);
            }
            Ok(op) => match try_emit_unary_special(a, mnem, &op, raw_stmt) {
                Ok(Some(())) => Some(Ok(())),
                Ok(None) => Some(emit_unary_op(a, mnem, att_size, lock, &op, raw_stmt)),
                Err(e) => Some(Err(e)),
            },
            Err(e) => Some(Err(e)),
        }
    } else if raw_op_list.len() == 2 {
        let (dst_s, src_s) = if att {
            (raw_op_list[1], raw_op_list[0])
        } else {
            (raw_op_list[0], raw_op_list[1])
        };
        match (
            parse_operand(dst_s, att, ctx, resolver),
            parse_operand(src_s, att, ctx, resolver),
        ) {
            (Ok(dst), Ok(src))
                if mnem == "mov"
                    && matches!(
                        dst,
                        ParsedOp::Gpr(..) | ParsedOp::Mem(..) | ParsedOp::SegAbs(..)
                    )
                    && matches!(
                        src,
                        ParsedOp::Gpr(..)
                            | ParsedOp::Mem(..)
                            | ParsedOp::SegAbs(..)
                            | ParsedOp::Imm(_)
                    ) =>
            {
                return emit_binary_op(
                    a,
                    mnem,
                    &mnem_owned,
                    att_size,
                    lock,
                    &dst,
                    &src,
                    raw_stmt,
                );
            }
            (Ok(dst), Ok(src)) => Some(emit_binary_op(
                a,
                mnem,
                &mnem_owned,
                att_size,
                lock,
                &dst,
                &src,
                raw_stmt,
            )),
            (Err(e), _) | (_, Err(e)) => Some(Err(e)),
        }
    } else if raw_op_list.len() == 3 && mnem == "imul" {
        let (dst_s, src_s, imm_s) = if att {
            (raw_op_list[2], raw_op_list[1], raw_op_list[0])
        } else {
            (raw_op_list[0], raw_op_list[1], raw_op_list[2])
        };
        match (
            parse_operand(dst_s, att, ctx, resolver),
            parse_operand(src_s, att, ctx, resolver),
            eval_imm_operand(imm_s, att, ctx.equ_env),
        ) {
            (Ok(ParsedOp::Gpr(d, dsz)), Ok(src), Ok(imm)) => {
                if let (Ok(imm32), Ok(rm)) = (i32::try_from(imm), op_to_gpr_rm(&src, raw_stmt)) {
                    let eff_sz = att_size.unwrap_or(dsz);
                    Some(
                        a.imul_rri(eff_sz, d, rm, imm32)
                            .map_err(|e| AsmError::new(e.to_string())),
                    )
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };

    if let Some(Ok(())) = fast_res {
        return Ok(());
    }

    let mut lookup = GlobalAsmSymLookup { ctx, resolver };
    match try_emit_x86_table_asm(a, &mnem_owned, ops_str, att, lock, &mut lookup) {
        Ok(true) => Ok(()),
        Ok(false) => {
            if let Some(Err(fast_err)) = fast_res {
                Err(fast_err)
            } else {
                Err(AsmError::unsupported(format!(
                    "x86-64 global_asm instruction `{raw_stmt}`"
                )))
            }
        }
        Err(msg) => Err(AsmError::new(format!("{msg} in `{raw_stmt}`"))),
    }
}

struct GlobalAsmSymLookup<'a, 'b> {
    ctx: &'a InstCtx<'a>,
    resolver: &'b mut dyn SymbolResolver,
}

impl AsmSymLookup for GlobalAsmSymLookup<'_, '_> {
    fn eval_imm(&self, expr: &str) -> Option<i128> {
        match eval_expr(expr.trim(), self.ctx.equ_env).ok()? {
            ExprValue::Abs(v) => Some(v),
            ExprValue::Sym { .. } | ExprValue::SymDiff { .. } => None,
        }
    }

    fn resolve_rip_mem(&mut self, sym: &str, addend: i64, got: bool) -> Option<Mem> {
        if let Some((num, fwd)) = parse_numeric_label_ref(sym) {
            let lbl = self.ctx.find_numeric(num, fwd).ok()?;
            return Some(Mem::RipLabel {
                label: lbl,
                addend: i32::try_from(addend).ok()?,
            });
        }
        if let Some(&lbl) = self.ctx.local_defs.get(sym) {
            return Some(Mem::RipLabel {
                label: lbl,
                addend: i32::try_from(addend).ok()?,
            });
        }
        let id = self.resolver.resolve(sym);
        let reloc = if got {
            SymReloc::GotPcRel
        } else {
            SymReloc::PcRel
        };
        Some(Mem::RipSym {
            sym: SymRef(id.0),
            reloc,
            addend,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_via_table_fallback(
    a: &mut Assembler,
    mnem: &str,
    ops_str: &str,
    att: bool,
    lock: bool,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
    raw_stmt: &str,
) -> Result<(), AsmError> {
    let mut lookup = GlobalAsmSymLookup { ctx, resolver };
    match try_emit_x86_table_asm(a, mnem, ops_str, att, lock, &mut lookup) {
        Ok(true) => Ok(()),
        Ok(false) => Err(AsmError::unsupported(format!(
            "x86-64 global_asm instruction `{raw_stmt}`"
        ))),
        Err(msg) => Err(AsmError::new(format!("{msg} in `{raw_stmt}`"))),
    }
}

fn emit_zero_op(a: &mut Assembler, mnem: &str, raw_stmt: &str) -> Result<(), AsmError> {
    match mnem {
        "ret" | "retq" => a.ret(),
        "nop" => a.nop_len(1),
        "pause" => a.pause(),
        "mfence" => a.mfence(),
        "lfence" => a.lfence(),
        "sfence" => a.sfence(),
        "ud2" => a.ud2(),
        "int3" => a.int3(),
        "cpuid" => a.cpuid(),
        "rdtsc" => a.rdtsc(),
        "rdtscp" => a.rdtscp(),
        "xgetbv" => a.xgetbv(),
        "cld" => a.cld(),
        "std" => a.std_flag(),
        "vzeroupper" => a.vzeroupper(),
        "syscall" => a.emit_raw(&[0x0F, 0x05]),
        "sysenter" => a.emit_raw(&[0x0F, 0x34]),
        "leave" | "leaveq" => a.emit_raw(&[0xC9]),
        "hlt" => a.emit_raw(&[0xF4]),
        "endbr64" => a.emit_raw(&[0xF3, 0x0F, 0x1E, 0xFA]),
        "cbw" | "cbtw" => a.emit_raw(&[0x66, 0x98]),
        "cwde" | "cwtl" => a.emit_raw(&[0x98]),
        "cdqe" | "cltq" => a.cdqe(),
        "cdq" | "cltd" => a.cdq(),
        "cqo" | "cqto" => a.cqo(),
        "movsb" => a.emit_raw(&[0xA4]),
        "movsq" => a.emit_raw(&[0x48, 0xA5]),
        "stosb" => a.emit_raw(&[0xAA]),
        "stosq" => a.emit_raw(&[0x48, 0xAB]),
        _ => {
            return Err(AsmError::unsupported(format!(
                "x86-64 0-operand instruction `{raw_stmt}`"
            )));
        }
    }
    Ok(())
}

fn try_emit_branch_or_call(
    a: &mut Assembler,
    mnem: &str,
    target_tok: &str,
    att: bool,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<Option<()>, AsmError> {
    let is_jmp = matches!(mnem, "jmp" | "jmpq");
    let is_call = matches!(mnem, "call" | "callq");
    let jcc = if !is_jmp && !is_call {
        mnem.strip_prefix('j').and_then(parse_cc)
    } else {
        None
    };

    if !is_jmp && !is_call && jcc.is_none() {
        return Ok(None);
    }

    let trimmed = target_tok.trim();
    // Indirect jump/call: AT&T `*%rax` / `*(%rax)` or Intel `rax` / `[rax]` / `qword ptr [rax]`.
    if let Some(ind) = trimmed.strip_prefix('*') {
        let op = parse_operand(ind.trim(), att, ctx, resolver)?;
        match op {
            ParsedOp::Gpr(g, _) => {
                if is_jmp {
                    a.jmp_reg(g);
                } else if is_call {
                    a.call_reg(g);
                } else {
                    return Err(AsmError::unsupported("indirect conditional jump"));
                }
            }
            ParsedOp::Mem(m, _) => {
                if is_jmp {
                    a.jmp_mem(m).map_err(|e| AsmError::new(e.to_string()))?;
                } else if is_call {
                    a.call_mem(m).map_err(|e| AsmError::new(e.to_string()))?;
                } else {
                    return Err(AsmError::unsupported("indirect conditional jump"));
                }
            }
            _ => return Err(AsmError::new(format!("invalid indirect branch target `{trimmed}`"))),
        }
        return Ok(Some(()));
    }

    // Check Intel indirect register / memory target (`jmp rax`, `call [rax + 8]`).
    if !att {
        if let Some((g, GprSize::B64)) = parse_gpr_name(trimmed) {
            if is_jmp {
                a.jmp_reg(g);
                return Ok(Some(()));
            }
            if is_call {
                a.call_reg(g);
                return Ok(Some(()));
            }
        }
        if trimmed.contains('[') {
            let op = parse_operand(trimmed, false, ctx, resolver)?;
            if let ParsedOp::Mem(m, _) = op {
                if is_jmp {
                    a.jmp_mem(m).map_err(|e| AsmError::new(e.to_string()))?;
                    return Ok(Some(()));
                }
                if is_call {
                    a.call_mem(m).map_err(|e| AsmError::new(e.to_string()))?;
                    return Ok(Some(()));
                }
            }
        }
    }

    // Direct numeric label (`1f`/`1b`), local label, or external symbol (stripping `@PLT`).
    if let Some((num, forward)) = parse_numeric_label_ref(trimmed) {
        let lbl = ctx.find_numeric(num, forward)?;
        if is_jmp {
            a.jmp_label(lbl);
        } else if is_call {
            a.call_label(lbl);
        } else if let Some(cc) = jcc {
            a.jcc_label(cc, lbl);
        }
        return Ok(Some(()));
    }

    let sym_name = trimmed
        .strip_suffix("@PLT")
        .or_else(|| trimmed.strip_suffix("@plt"))
        .unwrap_or(trimmed);
    if let Some(&lbl) = ctx.local_defs.get(sym_name) {
        if is_jmp {
            a.jmp_label(lbl);
        } else if is_call {
            a.call_label(lbl);
        } else if let Some(cc) = jcc {
            a.jcc_label(cc, lbl);
        }
        return Ok(Some(()));
    }

    let target_sym = SymRef(resolver.resolve(sym_name).0);
    if is_jmp {
        a.jmp_sym(target_sym);
    } else if is_call {
        a.call_sym(target_sym);
    } else {
        return Err(AsmError::unsupported(format!(
            "conditional jump to external symbol `{sym_name}`"
        )));
    }
    Ok(Some(()))
}

fn try_emit_unary_special(
    a: &mut Assembler,
    mnem: &str,
    op: &ParsedOp,
    raw_stmt: &str,
) -> Result<Option<()>, AsmError> {
    let reg_ext = match mnem {
        "prefetchnta" => Some((0x0F, 0x18, 0u8)),
        "prefetcht0" => Some((0x0F, 0x18, 1u8)),
        "prefetcht1" => Some((0x0F, 0x18, 2u8)),
        "prefetcht2" => Some((0x0F, 0x18, 3u8)),
        "fxsave" => Some((0x0F, 0xAE, 0u8)),
        "fxrstor" => Some((0x0F, 0xAE, 1u8)),
        "ldmxcsr" => Some((0x0F, 0xAE, 2u8)),
        "stmxcsr" => Some((0x0F, 0xAE, 3u8)),
        _ => None,
    };
    let Some((b0, b1, ext)) = reg_ext else {
        return Ok(None);
    };
    let ParsedOp::Mem(mem, _) = op else {
        return Err(AsmError::new(format!(
            "`{mnem}` requires memory operand: `{raw_stmt}`"
        )));
    };
    emit_mem_opcode_ext(a, b0, b1, ext, *mem)?;
    Ok(Some(()))
}

fn emit_mem_opcode_ext(
    a: &mut Assembler,
    b0: u8,
    b1: u8,
    ext: u8,
    mem: Mem,
) -> Result<(), AsmError> {
    match mem {
        Mem::Base { base, disp, seg } => {
            if let Some(s) = seg {
                a.emit_raw(&[s as u8]);
            }
            if base.high_bit() {
                a.emit_raw(&[0x41]);
            }
            a.emit_raw(&[b0, b1]);
            let rm = base.low3();
            let (mod_bits, disp_len) = if disp == 0 && rm != 5 {
                (0u8, 0usize)
            } else if (-128..=127).contains(&disp) {
                (1u8, 1usize)
            } else {
                (2u8, 4usize)
            };
            a.emit_raw(&[(mod_bits << 6) | ((ext & 7) << 3) | rm]);
            if rm == 4 {
                a.emit_raw(&[0x24]);
            }
            if disp_len == 1 {
                a.emit_raw(&[(disp as i8) as u8]);
            } else if disp_len == 4 {
                a.emit_raw(&disp.to_le_bytes());
            }
            Ok(())
        }
        _ => Err(AsmError::unsupported(
            "complex addressing mode for prefetch/fxsave/mxcsr",
        )),
    }
}

fn emit_unary_op(
    a: &mut Assembler,
    mnem: &str,
    att_size: Option<GprSize>,
    lock: bool,
    op: &ParsedOp,
    raw_stmt: &str,
) -> Result<(), AsmError> {
    match (mnem, op) {
        ("push" | "pop", ParsedOp::Gpr(g, width)) => {
            if !matches!(width, GprSize::B16 | GprSize::B64)
                || att_size.is_some_and(|size| size != *width)
            {
                return Err(AsmError::new(format!("invalid {mnem} width in `{raw_stmt}`")));
            }
            // The operand-size override must precede the register's REX prefix.
            if *width == GprSize::B16 {
                a.emit_raw(&[0x66]);
            }
            if mnem == "push" {
                a.push(*g);
            } else {
                a.pop(*g);
            }
            return Ok(());
        }
        ("push", ParsedOp::Imm(v)) => {
            match att_size.unwrap_or(GprSize::B64) {
                GprSize::B16 => {
                    let word = *v as i16;
                    if let Ok(byte) = i8::try_from(word) {
                        a.emit_raw(&[0x66, 0x6a, byte as u8]);
                    } else {
                        a.emit_raw(&[0x66, 0x68]);
                        a.emit_raw(&word.to_le_bytes());
                    }
                }
                GprSize::B64 => {
                    let imm32 = i32::try_from(*v)
                        .map_err(|_| AsmError::new(format!("`push` immediate out of i32: `{raw_stmt}`")))?;
                    a.push_imm32(imm32);
                }
                _ => return Err(AsmError::new(format!("invalid push width in `{raw_stmt}`"))),
            }
            return Ok(());
        }
        ("push" | "pop", _) => {
            return Err(AsmError::unsupported(format!(
                "x86-64 `{mnem}` operand in `{raw_stmt}`"
            )));
        }
        _ => {}
    }

    let size = infer_unary_size(op, att_size);
    let rm = op_to_gpr_rm(op, raw_stmt)?;
    match mnem {
        "inc" => a.inc_rm_prefixed(size, rm, lock, None),
        "dec" => a.dec_rm_prefixed(size, rm, lock, None),
        "neg" => a.neg_prefixed(size, rm, lock, None),
        "not" => a.not_prefixed(size, rm, lock, None),
        "mul" => a.mul_r(size, rm),
        "imul" => a.imul_r(size, rm),
        "div" => a.div_r(size, rm),
        "idiv" => a.idiv_r(size, rm),
        "bswap" => {
            let GprRm::Reg(g) = rm else {
                return Err(AsmError::new(format!("`bswap` requires register: `{raw_stmt}`")));
            };
            a.bswap(size, g)
        }
        _ => {
            return Err(AsmError::unsupported(format!(
                "x86-64 unary instruction `{raw_stmt}`"
            )));
        }
    }
    .map_err(|e| AsmError::new(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn emit_binary_op(
    a: &mut Assembler,
    mnem: &str,
    full_mnem: &str,
    att_size: Option<GprSize>,
    lock: bool,
    dst: &ParsedOp,
    src: &ParsedOp,
    raw_stmt: &str,
) -> Result<(), AsmError> {
    // CMOVcc
    if let Some(cc) = mnem.strip_prefix("cmov").and_then(parse_cc) {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!("`cmov` dst must be GPR: `{raw_stmt}`")));
        };
        let sz = att_size.unwrap_or(*dsz);
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        a.cmovcc(cc, sz, *d, rm)
            .map_err(|e| AsmError::new(e.to_string()))?;
        return Ok(());
    }

    // MOVZX / MOVSX / MOVSXD (including AT&T mnemonics movzbq, movzbl, movzwq, movzwl, movsbq, movslq, etc.)
    if let Some((is_signed, src_sz, dst_sz_opt)) = parse_mov_ext_mnemonic(full_mnem) {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!(
                "`{full_mnem}` dst must be GPR: `{raw_stmt}`"
            )));
        };
        let dst_sz = dst_sz_opt.unwrap_or(*dsz);
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        let res = if is_signed && src_sz == GprSize::B32 && dst_sz == GprSize::B64 {
            a.movsxd(*d, rm)
        } else if is_signed {
            a.movsx(dst_sz, *d, src_sz, rm)
        } else {
            a.movzx(dst_sz, *d, src_sz, rm)
        };
        return res.map_err(|e| AsmError::new(e.to_string()));
    }
    if mnem == "movzx" || mnem == "movsx" {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!("`{mnem}` dst must be GPR: `{raw_stmt}`")));
        };
        let src_sz = match src {
            ParsedOp::Gpr(_, ssz) => *ssz,
            ParsedOp::Mem(_, Some(msz)) => *msz,
            _ => GprSize::B8,
        };
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        let res = if mnem == "movsx" {
            a.movsx(*dsz, *d, src_sz, rm)
        } else {
            a.movzx(*dsz, *d, src_sz, rm)
        };
        return res.map_err(|e| AsmError::new(e.to_string()));
    }
    if mnem == "movsxd" {
        let ParsedOp::Gpr(d, _) = dst else {
            return Err(AsmError::new(format!("`movsxd` dst must be GPR: `{raw_stmt}`")));
        };
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        return a.movsxd(*d, rm).map_err(|e| AsmError::new(e.to_string()));
    }

    // LEA
    if mnem == "lea" {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!("`lea` dst must be GPR: `{raw_stmt}`")));
        };
        let ParsedOp::Mem(m, _) = src else {
            return Err(AsmError::new(format!("`lea` src must be memory: `{raw_stmt}`")));
        };
        let sz = att_size.unwrap_or(*dsz);
        return a.lea(sz, *d, *m).map_err(|e| AsmError::new(e.to_string()));
    }

    // SSE / Vector moves & common SIMD ops (`movaps`, `movups`, `movdqa`, `movdqu`, `movss`, `movsd`, `movq`, `movd`, `pxor`, etc.)
    if matches!(dst, ParsedOp::Vec(_)) || matches!(src, ParsedOp::Vec(_)) {
        return emit_vec_binary_op(a, full_mnem, dst, src, raw_stmt);
    }

    // MOV / MOVABS (including AT&T `movq` / `movd` on GPRs/memory)
    let is_mov = mnem == "mov" || matches!(full_mnem, "movabs" | "movabsq" | "movq");
    if is_mov {
        let mov_att_size = if full_mnem == "movq" {
            Some(GprSize::B64)
        } else {
            att_size
        };
        let sz = infer_binary_size(dst, src, mov_att_size);
        match (dst, src) {
            (ParsedOp::Gpr(d, dsz), ParsedOp::Gpr(s, ssz)) => {
                if dsz != ssz || mov_att_size.is_some_and(|a_sz| a_sz != *dsz) {
                    return Err(AsmError::new(format!(
                        "mismatched register widths in `{raw_stmt}`"
                    )));
                }
                return a.mov_rr(*dsz, *d, *s).map_err(|e| AsmError::new(e.to_string()));
            }
            (ParsedOp::Gpr(d, dsz), ParsedOp::SegAbs(seg, disp, msz)) => {
                let eff_sz = mov_att_size.or(*msz).unwrap_or(*dsz);
                if eff_sz != GprSize::B64 || *dsz != GprSize::B64 {
                    return Err(AsmError::unsupported(format!(
                        "non-64-bit segment-offset load `{raw_stmt}`"
                    )));
                }
                let seg_prefix = match seg {
                    Segment::Fs => 0x64u8,
                    Segment::Gs => 0x65u8,
                };
                let rex = 0x48 | (u8::from(d.high_bit()) << 2);
                let modrm = (d.low3() << 3) | 0x04;
                a.emit_raw(&[seg_prefix, rex, 0x8B, modrm, 0x25]);
                a.emit_raw(&disp.to_le_bytes());
                return Ok(());
            }
            (ParsedOp::Gpr(d, dsz), ParsedOp::Mem(m, msz)) => {
                if msz.is_some_and(|ms| ms != *dsz)
                    || mov_att_size.is_some_and(|a_sz| a_sz != *dsz)
                {
                    return Err(AsmError::new(format!(
                        "mismatched operand widths in `{raw_stmt}`"
                    )));
                }
                return a.mov_rm(*dsz, *d, *m).map_err(|e| AsmError::new(e.to_string()));
            }
            (ParsedOp::Mem(m, msz), ParsedOp::Gpr(s, ssz)) => {
                if msz.is_some_and(|ms| ms != *ssz)
                    || mov_att_size.is_some_and(|a_sz| a_sz != *ssz)
                {
                    return Err(AsmError::new(format!(
                        "mismatched operand widths in `{raw_stmt}`"
                    )));
                }
                return a.mov_mr(*ssz, *m, *s).map_err(|e| AsmError::new(e.to_string()));
            }
            (ParsedOp::Gpr(d, _), ParsedOp::Imm(v)) => {
                let v64 = *v as i64;
                if full_mnem.starts_with("movabs")
                    || (sz == GprSize::B64 && !(-2_147_483_648i64..=2_147_483_647i64).contains(&v64))
                {
                    a.mov_ri64(*d, v64 as u64);
                } else {
                    a.mov_ri32(sz, *d, v64 as i32);
                }
                return Ok(());
            }
            (ParsedOp::Mem(m, msz), ParsedOp::Imm(v)) => {
                let Some(eff_sz) = mov_att_size.or(*msz) else {
                    return Err(AsmError::new(format!(
                        "ambiguous memory operand size in `{raw_stmt}`"
                    )));
                };
                let imm32 = i32::try_from(*v as i64).map_err(|_| {
                    AsmError::new(format!("`mov` memory immediate out of i32: `{raw_stmt}`"))
                })?;
                return a
                    .mov_mi(eff_sz, *m, imm32)
                    .map_err(|e| AsmError::new(e.to_string()));
            }
            _ => {}
        }
    }

    // XCHG / XADD / CMPXCHG
    if mnem == "xchg" {
        let sz = infer_binary_size(dst, src, att_size);
        return match (dst, src) {
            (ParsedOp::Gpr(d, _), ParsedOp::Gpr(s, _)) => a.xchg(sz, *d, *s),
            (ParsedOp::Mem(m, _), ParsedOp::Gpr(s, _)) => {
                a.xchg_rm_prefixed(sz, *s, GprRm::Mem(*m), lock, None)
            }
            (ParsedOp::Gpr(d, _), ParsedOp::Mem(m, _)) => {
                a.xchg_rm_prefixed(sz, *d, GprRm::Mem(*m), lock, None)
            }
            _ => return Err(AsmError::unsupported(format!("`xchg` operands: `{raw_stmt}`"))),
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }
    if mnem == "xadd" {
        let sz = infer_binary_size(dst, src, att_size);
        let ParsedOp::Gpr(s, _) = src else {
            return Err(AsmError::new(format!("`xadd` src must be GPR: `{raw_stmt}`")));
        };
        let rm = op_to_gpr_rm(dst, raw_stmt)?;
        return a
            .xadd_prefixed(sz, rm, *s, lock, None)
            .map_err(|e| AsmError::new(e.to_string()));
    }
    if mnem == "cmpxchg" {
        let sz = infer_binary_size(dst, src, att_size);
        let ParsedOp::Gpr(s, _) = src else {
            return Err(AsmError::new(format!(
                "`cmpxchg` src must be GPR: `{raw_stmt}`"
            )));
        };
        let rm = op_to_gpr_rm(dst, raw_stmt)?;
        return a
            .cmpxchg_prefixed(sz, rm, *s, lock, None)
            .map_err(|e| AsmError::new(e.to_string()));
    }

    // Standard ALU (`add`, `or`, `adc`, `sbb`, `and`, `sub`, `xor`, `cmp`)
    if let Some(alu) = parse_alu_op(mnem) {
        let sz = infer_binary_size(dst, src, att_size);
        return match (dst, src) {
            (ParsedOp::Gpr(d, _), ParsedOp::Gpr(s, _)) => a.alu_rr(alu, sz, *d, *s),
            (ParsedOp::Gpr(d, _), ParsedOp::Mem(m, _)) => a.alu_rm(alu, sz, *d, *m),
            (ParsedOp::Mem(m, _), ParsedOp::Gpr(s, _)) => {
                a.alu_mr_prefixed(alu, sz, *m, *s, lock, None)
            }
            (ParsedOp::Gpr(d, _), ParsedOp::Imm(v)) => {
                let imm32 = (*v as i64) as i32;
                a.alu_ri(alu, sz, GprRm::Reg(*d), imm32)
            }
            (ParsedOp::Mem(m, _), ParsedOp::Imm(v)) => {
                let imm32 = (*v as i64) as i32;
                a.alu_ri_prefixed(alu, sz, GprRm::Mem(*m), imm32, lock, None)
            }
            _ => return Err(AsmError::unsupported(format!("ALU operands: `{raw_stmt}`"))),
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }

    // TEST
    if mnem == "test" {
        let sz = infer_binary_size(dst, src, att_size);
        return match (dst, src) {
            (ParsedOp::Gpr(d, _), ParsedOp::Gpr(s, _)) => a.test_rr(sz, *d, *s),
            (ParsedOp::Mem(m, _), ParsedOp::Gpr(s, _)) => a.test_rm(sz, GprRm::Mem(*m), *s),
            (ParsedOp::Gpr(d, _), ParsedOp::Mem(m, _)) => a.test_rm(sz, GprRm::Mem(*m), *d),
            (ParsedOp::Gpr(d, _), ParsedOp::Imm(v)) => {
                a.test_ri(sz, GprRm::Reg(*d), (*v as i64) as i32)
            }
            (ParsedOp::Mem(m, _), ParsedOp::Imm(v)) => {
                a.test_ri(sz, GprRm::Mem(*m), (*v as i64) as i32)
            }
            _ => return Err(AsmError::unsupported(format!("`test` operands: `{raw_stmt}`"))),
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }

    // IMUL 2-operand
    if mnem == "imul" {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!("`imul` dst must be GPR: `{raw_stmt}`")));
        };
        let sz = att_size.unwrap_or(*dsz);
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        return a.imul_rr(sz, *d, rm).map_err(|e| AsmError::new(e.to_string()));
    }

    // Shifts & rotates
    if let Some(sh) = parse_shift_op(mnem) {
        let sz = infer_unary_size(dst, att_size);
        let rm = op_to_gpr_rm(dst, raw_stmt)?;
        return match src {
            ParsedOp::Gpr(Gpr::Rcx, GprSize::B8) => a.shift_cl(sh, sz, rm),
            ParsedOp::Imm(v) => a.shift_imm(sh, sz, rm, (*v as u64 & 0xff) as u8),
            _ => {
                return Err(AsmError::new(format!(
                    "shift count must be `cl` or immediate: `{raw_stmt}`"
                )));
            }
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }

    // Bit test / scan / popcnt / tzcnt / lzcnt
    if matches!(mnem, "bt" | "bts" | "btr" | "btc") {
        let sz = infer_binary_size(dst, src, att_size);
        let rm = op_to_gpr_rm(dst, raw_stmt)?;
        return match (mnem, src) {
            ("bt", ParsedOp::Gpr(s, _)) => a.bt_rr(sz, rm, *s),
            ("bt", ParsedOp::Imm(v)) => a.bt_ri(sz, rm, *v as u8),
            ("bts", ParsedOp::Gpr(s, _)) => a.bts_rr_prefixed(sz, rm, *s, lock, None),
            ("bts", ParsedOp::Imm(v)) => a.bts_ri_prefixed(sz, rm, *v as u8, lock, None),
            ("btr", ParsedOp::Gpr(s, _)) => a.btr_rr_prefixed(sz, rm, *s, lock, None),
            ("btr", ParsedOp::Imm(v)) => a.btr_ri_prefixed(sz, rm, *v as u8, lock, None),
            ("btc", ParsedOp::Gpr(s, _)) => a.btc_rr_prefixed(sz, rm, *s, lock, None),
            ("btc", ParsedOp::Imm(v)) => a.btc_ri_prefixed(sz, rm, *v as u8, lock, None),
            _ => return Err(AsmError::unsupported(format!("bit op `{raw_stmt}`"))),
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }
    if matches!(mnem, "bsf" | "bsr" | "tzcnt" | "lzcnt" | "popcnt") {
        let ParsedOp::Gpr(d, dsz) = dst else {
            return Err(AsmError::new(format!("`{mnem}` dst must be GPR: `{raw_stmt}`")));
        };
        let sz = att_size.unwrap_or(*dsz);
        let rm = op_to_gpr_rm(src, raw_stmt)?;
        return match mnem {
            "bsf" => a.bsf(sz, *d, rm),
            "bsr" => a.bsr(sz, *d, rm),
            "tzcnt" => a.tzcnt(sz, *d, rm),
            "lzcnt" => a.lzcnt(sz, *d, rm),
            "popcnt" => a.popcnt(sz, *d, rm),
            _ => unreachable!(),
        }
        .map_err(|e| AsmError::new(e.to_string()));
    }

    Err(AsmError::unsupported(format!(
        "x86-64 binary instruction `{raw_stmt}`"
    )))
}

fn emit_vec_binary_op(
    a: &mut Assembler,
    mnem: &str,
    dst: &ParsedOp,
    src: &ParsedOp,
    raw_stmt: &str,
) -> Result<(), AsmError> {
    let res = match (mnem, dst, src) {
        ("movaps", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movaps_rm(*d, VecRm::Reg(*s)),
        ("movaps", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movaps_rm(*d, VecRm::Mem(*m)),
        ("movaps", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movaps_mr(*m, *s),
        ("movups", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movups_rm(*d, VecRm::Reg(*s)),
        ("movups", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movups_rm(*d, VecRm::Mem(*m)),
        ("movups", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movups_mr(*m, *s),
        ("movdqa", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movdqa_rm(*d, VecRm::Reg(*s)),
        ("movdqa", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movdqa_rm(*d, VecRm::Mem(*m)),
        ("movdqa", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movdqa_mr(*m, *s),
        ("movdqu", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movdqu_rm(*d, VecRm::Reg(*s)),
        ("movdqu", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movdqu_rm(*d, VecRm::Mem(*m)),
        ("movdqu", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movdqu_mr(*m, *s),
        ("movss", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movss_rm(*d, VecRm::Reg(*s)),
        ("movss", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movss_rm(*d, VecRm::Mem(*m)),
        ("movss", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movss_mr(*m, *s),
        ("movsd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movsd_rm(*d, VecRm::Reg(*s)),
        ("movsd", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movsd_rm(*d, VecRm::Mem(*m)),
        ("movsd", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movsd_mr(*m, *s),
        ("movq", ParsedOp::Vec(d), ParsedOp::Gpr(s, _)) => a.movq_to_xmm(*d, GprRm::Reg(*s)),
        ("movq", ParsedOp::Gpr(d, _), ParsedOp::Vec(s)) => a.movq_from_xmm(GprRm::Reg(*d), *s),
        ("movq", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.movq_xmm_rm(*d, VecRm::Reg(*s)),
        ("movq", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.movq_xmm_rm(*d, VecRm::Mem(*m)),
        ("movq", ParsedOp::Mem(m, _), ParsedOp::Vec(s)) => a.movq_xmm_mr(*m, *s),
        ("movd", ParsedOp::Vec(d), ParsedOp::Gpr(s, _)) => a.movd_to_xmm(*d, GprRm::Reg(*s)),
        ("movd", ParsedOp::Gpr(d, _), ParsedOp::Vec(s)) => a.movd_from_xmm(GprRm::Reg(*d), *s),
        ("pxor", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.pxor(*d, VecRm::Reg(*s)),
        ("pxor", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.pxor(*d, VecRm::Mem(*m)),
        ("por", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.por(*d, VecRm::Reg(*s)),
        ("por", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.por(*d, VecRm::Mem(*m)),
        ("pand", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.pand(*d, VecRm::Reg(*s)),
        ("pand", ParsedOp::Vec(d), ParsedOp::Mem(m, _)) => a.pand(*d, VecRm::Mem(*m)),
        ("pandn", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.pandn(*d, VecRm::Reg(*s)),
        ("xorps", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.xorps(*d, VecRm::Reg(*s)),
        ("xorpd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.xorpd(*d, VecRm::Reg(*s)),
        ("paddq", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.paddq(*d, VecRm::Reg(*s)),
        ("psubq", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.psubq(*d, VecRm::Reg(*s)),
        ("addss", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.addss(*d, VecRm::Reg(*s)),
        ("addsd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.addsd(*d, VecRm::Reg(*s)),
        ("subss", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.subss(*d, VecRm::Reg(*s)),
        ("subsd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.subsd(*d, VecRm::Reg(*s)),
        ("mulss", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.mulss(*d, VecRm::Reg(*s)),
        ("mulsd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.mulsd(*d, VecRm::Reg(*s)),
        ("divss", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.divss(*d, VecRm::Reg(*s)),
        ("divsd", ParsedOp::Vec(d), ParsedOp::Vec(s)) => a.divsd(*d, VecRm::Reg(*s)),
        _ => {
            return Err(AsmError::unsupported(format!(
                "x86-64 vector instruction `{raw_stmt}`"
            )));
        }
    };
    res.map_err(|e| AsmError::new(e.to_string()))
}

fn parse_operand(
    raw: &str,
    att: bool,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<ParsedOp, AsmError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(AsmError::new("empty x86-64 operand"));
    }

    if att {
        // Immediate `$expr`.
        if let Some(imm_s) = s.strip_prefix('$') {
            let v = eval_expr(imm_s.trim(), ctx.equ_env)?
                .as_abs()
                .ok_or_else(|| AsmError::unsupported(format!("symbolic immediate `{s}`")))?;
            return Ok(ParsedOp::Imm(v));
        }
        // Register `%reg` (unless segment override `%fs:...` / `%gs:...`).
        if let Some(reg_s) = s.strip_prefix('%')
            && !reg_s.contains(':')
        {
            if let Some((g, sz)) = parse_gpr_name(reg_s) {
                return Ok(ParsedOp::Gpr(g, sz));
            }
            if let Some(v) = parse_vec_name(reg_s) {
                return Ok(ParsedOp::Vec(v));
            }
            return Err(AsmError::unsupported(format!("AT&T register `{s}`")));
        }
        // AT&T memory operand: `[%fs:|%gs:]disp(%base[,%idx[,scale]])` or `sym(%rip)`.
        if s.contains('(') || s.starts_with("%fs:") || s.starts_with("%gs:") {
            return parse_att_mem(s, ctx, resolver);
        }
        // Bare label / constant fallback.
        if let Some((num, fwd)) = parse_numeric_label_ref(s) {
            let _ = ctx.find_numeric(num, fwd)?;
            return Ok(ParsedOp::BranchLabel);
        }
        if let Ok(ExprValue::Abs(v)) = eval_expr(s, ctx.equ_env) {
            return Ok(ParsedOp::Imm(v));
        }
        return Ok(ParsedOp::BranchSym);
    }

    // Intel syntax:
    // Optional size qualifier (`byte ptr`, `word ptr`, `dword ptr`, `qword ptr`, `xmmword ptr`).
    let (size_hint, rest) = strip_intel_size_prefix(s);
    if size_hint.is_some() || rest.contains('[') {
        return parse_intel_mem(rest, size_hint, ctx, resolver);
    }
    if let Some((g, sz)) = parse_gpr_name(rest) {
        return Ok(ParsedOp::Gpr(g, sz));
    }
    if let Some(v) = parse_vec_name(rest) {
        return Ok(ParsedOp::Vec(v));
    }
    if let Some((num, fwd)) = parse_numeric_label_ref(rest) {
        let _ = ctx.find_numeric(num, fwd)?;
        return Ok(ParsedOp::BranchLabel);
    }
    match eval_expr(rest, ctx.equ_env)? {
        ExprValue::Abs(v) => Ok(ParsedOp::Imm(v)),
        ExprValue::Sym { .. } => Ok(ParsedOp::BranchSym),
        _ => Err(AsmError::unsupported(format!("Intel operand `{s}`"))),
    }
}

fn strip_intel_size_prefix(s: &str) -> (Option<GprSize>, &str) {
    let lower = s.to_ascii_lowercase();
    for (prefix, sz) in [
        ("qword ptr ", Some(GprSize::B64)),
        ("dword ptr ", Some(GprSize::B32)),
        ("word ptr ", Some(GprSize::B16)),
        ("byte ptr ", Some(GprSize::B8)),
        ("xmmword ptr ", None),
        ("oword ptr ", None),
        ("ymmword ptr ", None),
        ("ptr ", None),
    ] {
        if lower.starts_with(prefix) {
            return (sz, s[prefix.len()..].trim_start());
        }
    }
    (None, s)
}

fn parse_intel_mem(
    raw: &str,
    size_hint: Option<GprSize>,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<ParsedOp, AsmError> {
    let mut s = raw.trim();
    let mut seg = None;
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("fs:") {
        seg = Some(Segment::Fs);
        s = s[3..].trim_start();
    } else if lower.starts_with("gs:") {
        seg = Some(Segment::Gs);
        s = s[3..].trim_start();
    }

    let (outer_disp, inner) = s
        .strip_suffix(']')
        .and_then(|body| {
            body.find('[')
                .map(|lb| (body[..lb].trim(), body[lb + 1..].trim()))
        })
        .ok_or_else(|| AsmError::new(format!("expected `[...]` memory operand, got `{raw}`")))?;

    // Check RIP-relative: `[rip + sym + off]`, `sym[rip]`, `[rip + 1f]`, `[rip + sym@GOTPCREL]`.
    let inner_lower = inner.to_ascii_lowercase();
    if inner_lower == "rip" || inner_lower.starts_with("rip ") || inner_lower.starts_with("rip+") || inner_lower.starts_with("rip-") {
        let tail = inner[3..].trim();
        let combined;
        let expr_s = if outer_disp.is_empty() {
            if tail.is_empty() {
                return Err(AsmError::unsupported("bare `[rip]` without symbol or label"));
            }
            tail.strip_prefix('+').map(str::trim).unwrap_or(tail)
        } else if tail.is_empty() {
            outer_disp
        } else {
            combined = format!("{outer_disp} + {tail}");
            &combined
        };
        return Ok(ParsedOp::Mem(resolve_rip_expr(expr_s, ctx, resolver)?, size_hint));
    }

    // Parse additive terms `disp[base + index*scale + disp2]`.
    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, Scale)> = None;
    let mut disp: i64 = if outer_disp.is_empty() {
        0
    } else {
        let v = eval_expr(outer_disp, ctx.equ_env)?
            .as_abs()
            .ok_or_else(|| AsmError::new(format!("non-constant displacement `{outer_disp}` in `{raw}`")))?;
        i64::try_from(v)
            .map_err(|_| AsmError::new(format!("displacement {v} out of i64 range in `{raw}`")))?
    };

    for (sign, term) in split_signed_terms(inner) {
        if let Some((lhs, rhs)) = term.split_once('*') {
            let (reg_s, scale_s) = if parse_gpr_name(lhs.trim()).is_some() {
                (lhs.trim(), rhs.trim())
            } else {
                (rhs.trim(), lhs.trim())
            };
            let Some((g, GprSize::B64)) = parse_gpr_name(reg_s) else {
                return Err(AsmError::new(format!("invalid index register `{reg_s}` in `{raw}`")));
            };
            let sc_val = eval_expr(scale_s, ctx.equ_env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("invalid scale `{scale_s}`")))?;
            let scale = Scale::from_bytes(sc_val as u8)
                .ok_or_else(|| AsmError::new(format!("scale `{sc_val}` must be 1, 2, 4, or 8")))?;
            if sign < 0 {
                return Err(AsmError::new("negative index register in memory operand"));
            }
            index = Some((g, scale));
        } else if let Some((g, GprSize::B64)) = parse_gpr_name(term) {
            if sign < 0 {
                return Err(AsmError::new("negative base register in memory operand"));
            }
            if base.is_none() {
                base = Some(g);
            } else if index.is_none() {
                index = Some((g, Scale::S1));
            } else {
                return Err(AsmError::new(format!("too many registers in `{raw}`")));
            }
        } else {
            let v = eval_expr(term, ctx.equ_env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("non-constant displacement `{term}` in `{raw}`")))?;
            disp = disp.wrapping_add(sign * (v as i64));
        }
    }

    let disp32 = i32::try_from(disp)
        .map_err(|_| AsmError::new(format!("displacement {disp} out of i32 range in `{raw}`")))?;

    match (base, index) {
        (Some(b), None) => Ok(ParsedOp::Mem(
            Mem::Base {
                base: b,
                disp: disp32,
                seg,
            },
            size_hint,
        )),
        (Some(b), Some((idx, scale))) => Ok(ParsedOp::Mem(
            Mem::BaseIndex {
                base: b,
                index: idx,
                scale,
                disp: disp32,
                seg,
            },
            size_hint,
        )),
        (None, Some((idx, scale))) => Ok(ParsedOp::Mem(
            Mem::IndexDisp {
                index: idx,
                scale,
                disp: disp32,
                seg,
            },
            size_hint,
        )),
        (None, None) => {
            if let Some(s) = seg {
                Ok(ParsedOp::SegAbs(s, disp32, size_hint))
            } else {
                Err(AsmError::unsupported(format!(
                    "absolute memory address `{raw}` without base register"
                )))
            }
        }
    }
}

fn parse_att_mem(
    raw: &str,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<ParsedOp, AsmError> {
    let mut s = raw.trim();
    let mut seg = None;
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("%fs:") {
        seg = Some(Segment::Fs);
        s = s[4..].trim();
    } else if lower.starts_with("%gs:") {
        seg = Some(Segment::Gs);
        s = s[4..].trim();
    }

    let Some(lparen) = s.find('(') else {
        if let Some(seg) = seg {
            let d = eval_expr(s, ctx.equ_env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("invalid segment offset `{raw}`")))?;
            let disp32 = i32::try_from(d)
                .map_err(|_| AsmError::new(format!("segment offset out of i32: `{raw}`")))?;
            return Ok(ParsedOp::SegAbs(seg, disp32, None));
        }
        return Err(AsmError::unsupported(format!("AT&T memory operand `{raw}`")));
    };
    let rparen = s
        .rfind(')')
        .ok_or_else(|| AsmError::new(format!("missing `)` in AT&T memory operand `{raw}`")))?;
    let disp_str = s[..lparen].trim();
    let inside = s[lparen + 1..rparen].trim();
    let parts: Vec<&str> = inside.split(',').map(str::trim).collect();

    if parts.len() == 1 && parts[0].eq_ignore_ascii_case("%rip") {
        return Ok(ParsedOp::Mem(resolve_rip_expr(disp_str, ctx, resolver)?, None));
    }

    let disp32 = if disp_str.is_empty() {
        0i32
    } else {
        let v = eval_expr(disp_str, ctx.equ_env)?
            .as_abs()
            .ok_or_else(|| AsmError::new(format!("non-constant displacement `{disp_str}`")))?;
        i32::try_from(v)
            .map_err(|_| AsmError::new(format!("displacement {v} out of i32 range")))?
    };

    let base = if parts.first().is_some_and(|p| !p.is_empty()) {
        let reg_s = parts[0].strip_prefix('%').unwrap_or(parts[0]);
        let Some((g, GprSize::B64)) = parse_gpr_name(reg_s) else {
            return Err(AsmError::new(format!("invalid AT&T base register `{}`", parts[0])));
        };
        Some(g)
    } else {
        None
    };

    let index = if parts.get(1).is_some_and(|p| !p.is_empty()) {
        let reg_s = parts[1].strip_prefix('%').unwrap_or(parts[1]);
        let Some((g, GprSize::B64)) = parse_gpr_name(reg_s) else {
            return Err(AsmError::new(format!("invalid AT&T index register `{}`", parts[1])));
        };
        let scale = if let Some(sc_s) = parts.get(2).filter(|p| !p.is_empty()) {
            let sc_v = eval_expr(sc_s, ctx.equ_env)?
                .as_abs()
                .ok_or_else(|| AsmError::new(format!("invalid AT&T scale `{sc_s}`")))?;
            Scale::from_bytes(sc_v as u8)
                .ok_or_else(|| AsmError::new(format!("AT&T scale `{sc_v}` must be 1/2/4/8")))?
        } else {
            Scale::S1
        };
        Some((g, scale))
    } else {
        None
    };

    match (base, index) {
        (Some(b), None) => Ok(ParsedOp::Mem(
            Mem::Base {
                base: b,
                disp: disp32,
                seg,
            },
            None,
        )),
        (Some(b), Some((idx, scale))) => Ok(ParsedOp::Mem(
            Mem::BaseIndex {
                base: b,
                index: idx,
                scale,
                disp: disp32,
                seg,
            },
            None,
        )),
        (None, Some((idx, scale))) => Ok(ParsedOp::Mem(
            Mem::IndexDisp {
                index: idx,
                scale,
                disp: disp32,
                seg,
            },
            None,
        )),
        (None, None) => Err(AsmError::unsupported(format!("AT&T memory operand `{raw}`"))),
    }
}

fn resolve_rip_expr(
    expr_s: &str,
    ctx: &InstCtx<'_>,
    resolver: &mut dyn SymbolResolver,
) -> Result<Mem, AsmError> {
    if let Some((num, fwd)) = parse_numeric_label_ref(expr_s) {
        let lbl = ctx.find_numeric(num, fwd)?;
        return Ok(Mem::rip_label(lbl));
    }
    let val = eval_expr(expr_s, ctx.equ_env)?;
    match val {
        ExprValue::Sym {
            name,
            addend,
            modifier,
        } => {
            if let Some((num, fwd)) = parse_numeric_label_ref(&name) {
                let lbl = ctx.find_numeric(num, fwd)?;
                return Ok(Mem::RipLabel {
                    label: lbl,
                    addend: addend as i32,
                });
            }
            if modifier.is_none()
                && let Some(&lbl) = ctx.local_defs.get(&name)
            {
                return Ok(Mem::RipLabel {
                    label: lbl,
                    addend: addend as i32,
                });
            }
            let reloc = match modifier {
                None => SymReloc::PcRel,
                Some(RelocModifier::GotPcRel | RelocModifier::GotPcRelX | RelocModifier::Got) => {
                    SymReloc::GotPcRel
                }
                Some(RelocModifier::GotTpOff) => SymReloc::TlsIe,
                Some(RelocModifier::TpOff) => SymReloc::TlsLe,
                Some(RelocModifier::Tlvp) => SymReloc::TlsTlv,
                Some(RelocModifier::SecRel) => SymReloc::CoffSecRel,
                Some(other) => {
                    return Err(AsmError::unsupported(format!(
                        "RIP-relative relocation modifier `{other:?}`"
                    )));
                }
            };
            let sym = SymRef(resolver.resolve(&name).0);
            Ok(Mem::rip_sym(sym, reloc, addend))
        }
        _ => Err(AsmError::unsupported(format!(
            "RIP-relative expression `{expr_s}`"
        ))),
    }
}

fn split_signed_terms(s: &str) -> Vec<(i64, &str)> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut sign = 1i64;
    let mut start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' || bytes[i] == b'-' {
            let term = s[start..i].trim();
            if !term.is_empty() {
                out.push((sign, term));
            }
            sign = if bytes[i] == b'-' { -1 } else { 1 };
            start = i + 1;
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push((sign, tail));
    }
    out
}

fn eval_imm_operand(tok: &str, att: bool, env: &ExprEnv) -> Result<i128, AsmError> {
    let s = tok.trim();
    let inner = if att { s.strip_prefix('$').unwrap_or(s) } else { s };
    eval_expr(inner, env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("expected constant immediate, got `{tok}`")))
}

fn op_to_gpr_rm(op: &ParsedOp, raw_stmt: &str) -> Result<GprRm, AsmError> {
    match op {
        ParsedOp::Gpr(g, _) => Ok(GprRm::Reg(*g)),
        ParsedOp::Mem(m, _) => Ok(GprRm::Mem(*m)),
        _ => Err(AsmError::new(format!(
            "expected GPR or memory operand in `{raw_stmt}`"
        ))),
    }
}

fn infer_unary_size(op: &ParsedOp, att_size: Option<GprSize>) -> GprSize {
    if let Some(sz) = att_size {
        return sz;
    }
    match op {
        ParsedOp::Gpr(_, sz) => *sz,
        ParsedOp::Mem(_, Some(sz)) => *sz,
        _ => GprSize::B64,
    }
}

fn infer_binary_size(dst: &ParsedOp, src: &ParsedOp, att_size: Option<GprSize>) -> GprSize {
    if let Some(sz) = att_size {
        return sz;
    }
    if let ParsedOp::Gpr(_, sz) = dst {
        return *sz;
    }
    if let ParsedOp::Gpr(_, sz) = src {
        return *sz;
    }
    if let ParsedOp::Mem(_, Some(sz)) = dst {
        return *sz;
    }
    if let ParsedOp::Mem(_, Some(sz)) = src {
        return *sz;
    }
    GprSize::B64
}

fn strip_att_suffix(mnem: &str) -> (&str, Option<GprSize>) {
    // Preserve mnemonics whose base name ends in b/w/l/q.
    if matches!(
        mnem,
        "sub"
            | "mul"
            | "imul"
            | "shl"
            | "sal"
            | "rol"
            | "movabs"
            | "movsxd"
            | "movzx"
            | "movsx"
            | "call"
            | "movsd"
            | "movss"
            | "movd"
            | "movq"
            | "addsd"
            | "subsd"
            | "mulsd"
            | "divsd"
            | "paddq"
            | "psubq"
            | "paddb"
            | "paddw"
            | "paddd"
    ) || mnem.starts_with("set")
        || mnem.starts_with("movzb")
        || mnem.starts_with("movzw")
        || mnem.starts_with("movsb")
        || mnem.starts_with("movsw")
        || mnem.starts_with("movsl")
    {
        return (mnem, None);
    }
    if mnem.len() >= 3 {
        let (base, last) = mnem.split_at(mnem.len() - 1);
        let sz = match last {
            "b" => Some(GprSize::B8),
            "w" => Some(GprSize::B16),
            "l" => Some(GprSize::B32),
            "q" => Some(GprSize::B64),
            _ => None,
        };
        if let Some(sz) = sz {
            let is_known = base.starts_with("cmov")
                || matches!(
                    base,
                    "mov"
                        | "lea"
                        | "add"
                        | "adc"
                        | "sub"
                        | "sbb"
                        | "and"
                        | "or"
                        | "xor"
                        | "cmp"
                        | "test"
                        | "inc"
                        | "dec"
                        | "neg"
                        | "not"
                        | "push"
                        | "pop"
                        | "xchg"
                        | "xadd"
                        | "cmpxchg"
                        | "mul"
                        | "imul"
                        | "div"
                        | "idiv"
                        | "shl"
                        | "sal"
                        | "shr"
                        | "sar"
                        | "rol"
                        | "ror"
                        | "bt"
                        | "bts"
                        | "btr"
                        | "btc"
                        | "bsf"
                        | "bsr"
                        | "tzcnt"
                        | "lzcnt"
                        | "popcnt"
                        | "bswap"
                );
            if is_known {
                return (base, Some(sz));
            }
        }
    }
    (mnem, None)
}

fn parse_mov_ext_mnemonic(m: &str) -> Option<(bool, GprSize, Option<GprSize>)> {
    match m {
        "movzbw" => Some((false, GprSize::B8, Some(GprSize::B16))),
        "movzbl" => Some((false, GprSize::B8, Some(GprSize::B32))),
        "movzbq" => Some((false, GprSize::B8, Some(GprSize::B64))),
        "movzwl" => Some((false, GprSize::B16, Some(GprSize::B32))),
        "movzwq" => Some((false, GprSize::B16, Some(GprSize::B64))),
        "movsbw" => Some((true, GprSize::B8, Some(GprSize::B16))),
        "movsbl" => Some((true, GprSize::B8, Some(GprSize::B32))),
        "movsbq" => Some((true, GprSize::B8, Some(GprSize::B64))),
        "movswl" => Some((true, GprSize::B16, Some(GprSize::B32))),
        "movswq" => Some((true, GprSize::B16, Some(GprSize::B64))),
        "movslq" => Some((true, GprSize::B32, Some(GprSize::B64))),
        _ => None,
    }
}

fn parse_alu_op(m: &str) -> Option<AluOp> {
    match m {
        "add" => Some(AluOp::Add),
        "or" => Some(AluOp::Or),
        "adc" => Some(AluOp::Adc),
        "sbb" => Some(AluOp::Sbb),
        "and" => Some(AluOp::And),
        "sub" => Some(AluOp::Sub),
        "xor" => Some(AluOp::Xor),
        "cmp" => Some(AluOp::Cmp),
        _ => None,
    }
}

fn parse_shift_op(m: &str) -> Option<ShiftOp> {
    match m {
        "rol" => Some(ShiftOp::Rol),
        "ror" => Some(ShiftOp::Ror),
        "shl" | "sal" => Some(ShiftOp::Shl),
        "shr" => Some(ShiftOp::Shr),
        "sar" => Some(ShiftOp::Sar),
        _ => None,
    }
}

/// Parses an x86-64 condition code suffix (`e`/`z`, `ne`/`nz`, `l`, `ge`, `b`, `ae`, ...).
pub(crate) fn parse_cc(s: &str) -> Option<Cc> {
    match s {
        "o" => Some(Cc::O),
        "no" => Some(Cc::No),
        "b" | "c" | "nae" => Some(Cc::B),
        "ae" | "nb" | "nc" => Some(Cc::Ae),
        "e" | "z" => Some(Cc::E),
        "ne" | "nz" => Some(Cc::Ne),
        "be" | "na" => Some(Cc::Be),
        "a" | "nbe" => Some(Cc::A),
        "s" => Some(Cc::S),
        "ns" => Some(Cc::Ns),
        "p" | "pe" => Some(Cc::P),
        "np" | "po" => Some(Cc::Np),
        "l" | "nge" => Some(Cc::L),
        "ge" | "nl" => Some(Cc::Ge),
        "le" | "ng" => Some(Cc::Le),
        "g" | "nle" => Some(Cc::G),
        _ => None,
    }
}

fn parse_gpr_name(s: &str) -> Option<(Gpr, GprSize)> {
    match s.to_ascii_lowercase().as_str() {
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

fn parse_vec_name(s: &str) -> Option<VecReg> {
    let lower = s.to_ascii_lowercase();
    let rest = lower.strip_prefix("xmm")?;
    let n: u8 = rest.parse().ok()?;
    (n < 16).then_some(VecReg::new(n))
}
