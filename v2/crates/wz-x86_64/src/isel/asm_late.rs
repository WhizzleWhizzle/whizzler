//! Post-regalloc concrete x86-64 inline-assembly support, early-clobber `&reg`
//! handling, `reg_abcd` implicit-register avoidance, and checked table emission.
//!
//! Unifies register-allocated Rust `asm!` placeholders (`${0}`, `${1:e}`,
//! `${2:x}`, `${3:z}`, `const` immediates) with the 1,037 mnemonics / 2,254
//! forms in `enc::isa_tables` + `enc::table_emit` for both Intel and AT&T syntax.

use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass};
use wz_target::CallingConv;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Gpr, GprSize, KReg, VecReg, VecWidth};
use crate::enc::table_emit::{AsmSymLookup, TableRegUsage, try_emit_x86_table_asm_with_usage};
use crate::regs::{
    SCRATCH_VEC_IDX, call_clobbers, call_clobbers_for_target, preg_gpr, preg_k, preg_xmm,
    preg_zmm, vec_reg_of,
};
use crate::vcode::{AsmInst, AsmPrefixes, AsmRegRef, AsmVecRegRef};

use super::{
    ArgSlot, LowerCtx, apply_modifier, apply_vec_modifier, normalize_constraint_str,
    parse_gpr_name, parse_placeholder, parse_vec_name,
};

/// Parsed x86-64 inline-assembly clobbers split by late (`DefPt`) vs
/// early-clobber (`UsePt`, marked with leading `&` from non-late `out("reg") _`).
pub(super) struct ParsedX86Clobbers {
    pub(super) clobber_set: PRegSet,
    pub(super) explicit_clobber_gprs: PRegSet,
    pub(super) early_clobber_gprs: PRegSet,
    pub(super) early_clobber_vec_banks: u32,
    pub(super) explicit_clobber_kregs: u8,
}

fn vec_reg_number(name: &str) -> Option<(&str, u8)> {
    let (family, number) = name.split_at_checked(3)?;
    matches!(family, "xmm" | "ymm" | "zmm")
        .then(|| number.parse().ok())
        .flatten()
        .map(|number| (family, number))
}

/// Registers 16 to 31 exist only with AVX-512, so without it no value can live in one.
fn is_missing_vec_reg(name: &str, avx512: bool) -> bool {
    !avx512 && vec_reg_number(name).is_some_and(|(_, number)| (16..32).contains(&number))
}

/// A clobber may name a register wider than the enabled features use. Only the part the compiler
/// keeps values in has to be saved.
fn widest_present_vec_reg(name: &str, avx: bool, avx512: bool) -> String {
    match vec_reg_number(name) {
        Some(("zmm", number)) if !avx512 && avx => format!("ymm{number}"),
        Some(("zmm" | "ymm", number)) if !avx && !avx512 => format!("xmm{number}"),
        _ => name.to_owned(),
    }
}

pub(super) fn parse_x86_clobbers(
    clobbers: &[String],
    ctx: &LowerCtx<'_>,
    err_ctx: &str,
) -> Result<ParsedX86Clobbers, CodegenError> {
    let mut clobber_set = PRegSet::empty();
    let mut explicit_clobber_gprs = PRegSet::empty();
    let mut early_clobber_gprs = PRegSet::empty();
    let mut early_clobber_vec_banks: u32 = 0;
    let mut explicit_clobber_kregs: u8 = 0;

    for clob in clobbers {
        let trimmed = clob.trim();
        let (is_early, body) = match trimmed.strip_prefix('&') {
            Some(rest) => (true, rest.trim()),
            None => (false, trimmed),
        };
        let norm = normalize_constraint_str(body);
        if norm.is_empty() {
            continue;
        }
        match norm.as_str() {
            "cc" | "memory" | "dirflag" | "fpsr" | "flags" | "mxcsr" | "fpcr"
            | "mm0" | "mm1" | "mm2" | "mm3" | "mm4" | "mm5" | "mm6" | "mm7"
            | "st" | "st(0)" | "st(1)" | "st(2)" | "st(3)" | "st(4)" | "st(5)" | "st(6)" | "st(7)"
            | "st0" | "st1" | "st2" | "st3" | "st4" | "st5" | "st6" | "st7"
            | "tmm0" | "tmm1" | "tmm2" | "tmm3" | "tmm4" | "tmm5" | "tmm6" | "tmm7" => {}
            "c" | "c-unwind" | "system" | "system-unwind" => {
                clobber_set = clobber_set.union(call_clobbers_for_target(
                    &ctx.mi.module.target,
                    CallingConv::C,
                    ctx.features,
                ));
            }
            "sysv64" | "sysv64-unwind" => {
                clobber_set = clobber_set.union(call_clobbers(CallingConv::SysV64, ctx.features));
            }
            "win64" | "win64-unwind" | "efiapi" => {
                clobber_set = clobber_set.union(call_clobbers(CallingConv::Win64, ctx.features));
            }
            other => {
                if let Some((g, _)) = parse_gpr_name(other) {
                    let p = preg_gpr(g);
                    clobber_set.insert(p);
                    explicit_clobber_gprs.insert(p);
                    if is_early {
                        early_clobber_gprs.insert(p);
                    }
                } else if is_missing_vec_reg(other, ctx.features.supports_avx512()) {
                } else if let Some((p, _)) = parse_vec_name(
                    &widest_present_vec_reg(
                        other,
                        ctx.features.supports_avx(),
                        ctx.features.supports_avx512(),
                    ),
                    ctx,
                )? {
                    clobber_set.insert(p);
                    if let Some((vr, _)) = vec_reg_of(p)
                        && vr.enc() < 32
                    {
                        let n = vr.enc();
                        if n < 16 || (ctx.features.supports_avx512() && ctx.features.avx512vl) {
                            clobber_set.insert(crate::regs::preg_xmm(n));
                            if ctx.features.supports_avx() {
                                clobber_set.insert(crate::regs::preg_ymm(n));
                            }
                        }
                        if ctx.features.supports_avx512() {
                            clobber_set.insert(crate::regs::preg_zmm(n));
                        }
                        if is_early {
                            early_clobber_vec_banks |= 1u32 << n;
                        }
                    }
                } else if let Some(k) = parse_kreg_name(other) {
                    if ctx.features.supports_avx512() && k.enc() != 0 {
                        clobber_set.insert(preg_k(k));
                    }
                    explicit_clobber_kregs |= 1u8 << k.enc();
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "{err_ctx} clobber `{clob}`"
                    )));
                }
            }
        }
    }

    Ok(ParsedX86Clobbers {
        clobber_set,
        explicit_clobber_gprs,
        early_clobber_gprs,
        early_clobber_vec_banks,
        explicit_clobber_kregs,
    })
}

/// Resolves a literal symbol name spliced by `rustc_codegen_ssa` (`sym STATIC` / `sym FUNC`)
/// or written directly in inline asm (e.g. `call stack_call_trampoline`) against the module's
/// data objects, functions, extern functions, and pre-scanned inline-asm external symbols.
pub(super) fn resolve_x86_module_sym(
    mi: &crate::isel::ModuleInfo<'_>,
    raw: &str,
) -> Option<crate::enc::regs::SymRef> {
    let os = mi.module.target.os;
    let alt = if os == wz_target::Os::MacOs {
        raw.strip_prefix('_')
    } else {
        None
    };
    let matches_name = |name: &str| name == raw || alt.is_some_and(|a| name == a);
    for (idx, d) in mi.module.data_objects.iter().enumerate() {
        if matches_name(&d.name) {
            return mi.data_syms.get(idx).copied();
        }
    }
    for f in &mi.module.functions {
        if matches_name(&f.name) {
            return mi.func_syms.get(f.id.index()).copied();
        }
    }
    for ext in &mi.module.extern_funcs {
        if matches_name(&ext.name) {
            return mi.func_syms.get(ext.id.index()).copied();
        }
    }
    for (name, sym) in mi.inline_asm_externs() {
        if matches_name(name) {
            return Some(*sym);
        }
    }
    None
}

fn is_x86_ident_not_reg(tok: &str) -> bool {
    let Some(first) = tok.as_bytes().first().copied() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    if !tok
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
    {
        return false;
    }
    parse_gpr_name(tok).is_none()
        && vec_reg_number(&tok.to_ascii_lowercase()).is_none()
        && parse_kreg_name(tok).is_none()
}

/// Deterministically pre-scans x86-64 inline `asm!` templates for literal external
/// branch/call targets (`call`/`callq`/`jmp`/`jmpq`) not already declared in `module`.
pub(crate) fn pre_scan_x86_inline_asm_externs(
    module: &wz_ir::Module,
    next_sym: &mut u32,
) -> Vec<(String, crate::enc::regs::SymRef)> {
    if module.functions.iter().all(|f| f.aux_asm.is_empty()) {
        return Vec::new();
    }
    let os = module.target.os;
    let normalize = |raw: &str| -> String {
        if os == wz_target::Os::MacOs {
            raw.strip_prefix('_').unwrap_or(raw).to_owned()
        } else {
            raw.to_owned()
        }
    };
    let mut known: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
    for d in &module.data_objects {
        known.insert(d.name.clone());
    }
    for f in &module.functions {
        known.insert(f.name.clone());
    }
    for ext in &module.extern_funcs {
        known.insert(ext.name.clone());
    }

    let mut out = Vec::new();
    for f in &module.functions {
        for asm in &f.aux_asm {
            let mut local_labels: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
            let mut stmts = Vec::new();
            for line in asm.template.lines() {
                let no_comment = line
                    .split("//")
                    .next()
                    .unwrap_or(line)
                    .split('#')
                    .next()
                    .unwrap_or(line);
                for raw_stmt in no_comment.split(';') {
                    let mut s = raw_stmt.trim();
                    while let Some((lbl, rest)) = s.split_once(':') {
                        let lbl_t = lbl.trim();
                        if !lbl_t.is_empty()
                            && !lbl_t.contains(char::is_whitespace)
                            && !lbl_t.starts_with('{')
                            && !lbl_t.starts_with('$')
                        {
                            local_labels.insert(lbl_t.to_owned());
                            s = rest.trim();
                        } else {
                            break;
                        }
                    }
                    if !s.is_empty() {
                        stmts.push(s);
                    }
                }
            }
            for stmt in stmts {
                let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                let mn = split.next().unwrap_or("").to_ascii_lowercase();
                if !matches!(mn.as_str(), "call" | "callq" | "jmp" | "jmpq") {
                    continue;
                }
                let tgt = split.next().unwrap_or("").trim();
                let core = tgt
                    .strip_suffix("@PLT")
                    .or_else(|| tgt.strip_suffix("@plt"))
                    .unwrap_or(tgt)
                    .trim();
                if core.is_empty()
                    || local_labels.contains(core)
                    || !is_x86_ident_not_reg(core)
                {
                    continue;
                }
                let norm = normalize(core);
                if known.insert(norm.clone()) {
                    let sym = crate::enc::regs::SymRef(*next_sym);
                    *next_sym += 1;
                    out.push((norm, sym));
                }
            }
        }
    }
    out
}

pub(super) fn parse_kreg_name(s: &str) -> Option<KReg> {
    let rest = s.strip_prefix('k')?;
    let n: u8 = rest.parse().ok()?;
    KReg::from_enc(n)
}

/// Returns `true` if `stmt` is a standard DWARF `.cfi_*` metadata directive that
/// emits no machine bytes inside function-level `asm!` / `naked_asm!` templates
/// (mirroring `wz-arm64`'s inline-asm `.cfi_*` handling).
pub(super) fn is_ignored_inline_asm_cfi_directive(stmt: &str) -> bool {
    let trimmed = stmt.trim_start();
    if trimmed.len() <= 5 || !trimmed[..5].eq_ignore_ascii_case(".cfi_") {
        return false;
    }
    let end = trimmed
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(trimmed.len());
    matches!(
        trimmed[..end].to_ascii_lowercase().as_str(),
        ".cfi_startproc"
            | ".cfi_endproc"
            | ".cfi_def_cfa"
            | ".cfi_def_cfa_offset"
            | ".cfi_def_cfa_register"
            | ".cfi_def_cfa_expression"
            | ".cfi_adjust_cfa_offset"
            | ".cfi_offset"
            | ".cfi_rel_offset"
            | ".cfi_restore"
            | ".cfi_remember_state"
            | ".cfi_restore_state"
            | ".cfi_same_value"
            | ".cfi_undefined"
            | ".cfi_register"
            | ".cfi_escape"
            | ".cfi_expression"
            | ".cfi_val_offset"
            | ".cfi_val_expression"
            | ".cfi_val_encoded_addr"
            | ".cfi_signal_frame"
            | ".cfi_personality"
            | ".cfi_lsda"
            | ".cfi_sections"
            | ".cfi_return_column"
            | ".cfi_b_key_frame"
            | ".cfi_negate_ra_state"
    )
}

/// Expands GAS preprocessor directives (`.macro`/`.endm`/`.purgem`, `.rept`/`.irp`/`.irpc`,
/// `.if*`, `.equ`/`.set`) inside an x86-64 inline-assembly template using [`wz_asm::macros`].
/// Fast-paths templates containing no preprocessor directives to avoid unnecessary allocations.
pub(super) fn expand_inline_asm_macros(template: &str) -> Result<String, CodegenError> {
    if !template_has_gas_preprocessor(template) {
        return Ok(template.to_owned());
    }
    let mut pp = wz_asm::macros::MacroPreprocessor::new();
    let out = pp
        .preprocess(template, wz_asm::lexer::CommentStyle::HashAnywhere)
        .map_err(|e| CodegenError::new(format!("wz-x86_64: inline asm macro expansion failed: {e}")))?;
    Ok(out.lines.join("\n"))
}

fn template_has_gas_preprocessor(template: &str) -> bool {
    if !template.contains('.') {
        return false;
    }
    for line in template.split(['\n', ';']) {
        let trimmed = line.trim_start();
        if !trimmed.starts_with('.') {
            continue;
        }
        let end = trimmed
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(trimmed.len());
        let head = &trimmed[..end];
        if head.eq_ignore_ascii_case(".macro")
            || head.eq_ignore_ascii_case(".endm")
            || head.eq_ignore_ascii_case(".purgem")
            || head.eq_ignore_ascii_case(".rept")
            || head.eq_ignore_ascii_case(".irp")
            || head.eq_ignore_ascii_case(".irpc")
            || head.eq_ignore_ascii_case(".endr")
            || head.eq_ignore_ascii_case(".if")
            || head.eq_ignore_ascii_case(".ifeq")
            || head.eq_ignore_ascii_case(".ifne")
            || head.eq_ignore_ascii_case(".iflt")
            || head.eq_ignore_ascii_case(".ifle")
            || head.eq_ignore_ascii_case(".ifgt")
            || head.eq_ignore_ascii_case(".ifge")
            || head.eq_ignore_ascii_case(".ifdef")
            || head.eq_ignore_ascii_case(".ifndef")
            || head.eq_ignore_ascii_case(".ifb")
            || head.eq_ignore_ascii_case(".ifnb")
            || head.eq_ignore_ascii_case(".ifc")
            || head.eq_ignore_ascii_case(".ifnc")
            || head.eq_ignore_ascii_case(".else")
            || head.eq_ignore_ascii_case(".elseif")
            || head.eq_ignore_ascii_case(".endif")
            || head.eq_ignore_ascii_case(".equ")
            || head.eq_ignore_ascii_case(".set")
            || head.eq_ignore_ascii_case(".equiv")
            || head.eq_ignore_ascii_case(".altmacro")
            || head.eq_ignore_ascii_case(".noaltmacro")
        {
            return true;
        }
    }
    false
}

/// Scans `template` (outside `${...}` placeholders) for literal `k0..k7` mask
/// register references so `kreg` / `kreg0` operand selection never collides with them.
pub(super) fn template_literal_kregs(template: &str) -> u8 {
    let mut mask = 0u8;
    let mut stripped = String::with_capacity(template.len());
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'}' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            stripped.push(' ');
        } else {
            stripped.push(bytes[i] as char);
            i += 1;
        }
    }
    for tok in stripped
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
    {
        if let Some(k) = parse_kreg_name(tok) {
            mask |= 1u8 << k.enc();
        }
    }
    mask
}

/// Computes GPRs among `{rax, rcx, rdx, rbx}` implicitly read or written by
/// instructions in `template` so `reg_abcd` allocation avoids them.
pub(super) fn template_implicit_abcd_avoid(template: &str) -> PRegSet {
    let mut avoid = PRegSet::empty();
    let lower = template.to_ascii_lowercase();
    for raw_line in lower.split(['\n', ';']) {
        let line = raw_line.trim();
        for tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            match tok {
                "cmpxchg" | "cmpxchgb" | "cmpxchgw" | "cmpxchgl" | "cmpxchgq" => {
                    avoid.insert(preg_gpr(Gpr::Rax));
                }
                "cmpxchg16b" | "cmpxchg8b" | "cpuid" => {
                    avoid.insert(preg_gpr(Gpr::Rax));
                    avoid.insert(preg_gpr(Gpr::Rbx));
                    avoid.insert(preg_gpr(Gpr::Rcx));
                    avoid.insert(preg_gpr(Gpr::Rdx));
                }
                "rdtsc" | "div" | "idiv" | "mul" | "divb" | "divw" | "divl" | "divq"
                | "idivb" | "idivw" | "idivl" | "idivq" | "mulb" | "mulw" | "mull" | "mulq"
                | "mulx" => {
                    avoid.insert(preg_gpr(Gpr::Rax));
                    avoid.insert(preg_gpr(Gpr::Rdx));
                }
                "rdtscp" | "xgetbv" | "xsetbv" => {
                    avoid.insert(preg_gpr(Gpr::Rax));
                    avoid.insert(preg_gpr(Gpr::Rcx));
                    avoid.insert(preg_gpr(Gpr::Rdx));
                }
                "rep" | "repe" | "repz" | "repne" | "repnz" => {
                    avoid.insert(preg_gpr(Gpr::Rcx));
                }
                _ => {}
            }
        }
    }
    avoid
}

/// Emits `EarlyClobber` guards for both early-clobber `&reg` clobbers and
/// literal fixed registers referenced in the template (excluding explicit `Fixed` operands).
pub(super) fn append_x86_early_clobber_guards(
    ctx: &mut LowerCtx<'_>,
    m_ops: &mut Vec<Operand>,
    allow_evex: bool,
    guard_gprs: PRegSet,
    guard_vec_banks: u32,
    explicit_fixed_gprs: PRegSet,
    explicit_fixed_vec_banks: u32,
) {
    for g in Gpr::ALL {
        if matches!(g, Gpr::Rsp | Gpr::Rbp | Gpr::R11) {
            continue;
        }
        let p = preg_gpr(g);
        if guard_gprs.contains(p) && !explicit_fixed_gprs.contains(p) {
            let guard = ctx.vcode.new_vreg(RegClass::Gpr64);
            m_ops.push(Operand::EarlyClobber(guard, Constraint::Fixed(p)));
        }
    }
    for n in 0..(if allow_evex { 32u8 } else { 16u8 }) {
        if n == SCRATCH_VEC_IDX {
            continue;
        }
        if (guard_vec_banks & (1u32 << n)) != 0 && (explicit_fixed_vec_banks & (1u32 << n)) == 0 {
            let (cls, p) = if n < 16 {
                (RegClass::Vec128, preg_xmm(n))
            } else {
                (RegClass::Vec512, preg_zmm(n))
            };
            let guard = ctx.vcode.new_vreg(cls);
            m_ops.push(Operand::EarlyClobber(guard, Constraint::Fixed(p)));
        }
    }
}

/// One piece of a deferred x86-64 `isa_tables` operand string.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum X86DeferredPart {
    Lit(String),
    Gpr {
        op_idx: u16,
        size: GprSize,
        high_byte: bool,
        prepend_pct: bool,
    },
    Vec {
        op_idx: u16,
        width: VecWidth,
        can_be_high16: bool,
        prepend_pct: bool,
    },
}

/// Post-regalloc concrete x86-64 `isa_tables` instruction assembled once
/// `wz-regalloc` assigns exact physical GPRs and vector registers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct X86DeferredTable {
    pub mnem: String,
    pub parts: Vec<X86DeferredPart>,
    pub att_syntax: bool,
    pub lock: bool,
    /// Implicit/literal fixed-register usage discovered by dry-run probing.
    pub usage: TableRegUsage,
}

struct ConstOnlyLookup;
impl AsmSymLookup for ConstOnlyLookup {
    fn eval_imm(&self, expr: &str) -> Option<i128> {
        let s = expr.trim();
        let (neg, body) = if let Some(r) = s.strip_prefix('-') {
            (true, r.trim())
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r.trim())
        } else {
            (false, s)
        };
        let mag = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            i128::from_str_radix(h, 16).ok()?
        } else {
            body.parse::<i128>().ok()?
        };
        Some(if neg { -mag } else { mag })
    }
    fn resolve_rip_mem(&mut self, _: &str, _: i64, _: bool) -> Option<crate::enc::regs::Mem> {
        None
    }
}

fn format_gpr_name(g: Gpr, size: GprSize, high_byte: bool) -> Result<&'static str, CodegenError> {
    if high_byte {
        return match g {
            Gpr::Rax => Ok("ah"),
            Gpr::Rcx => Ok("ch"),
            Gpr::Rdx => Ok("dh"),
            Gpr::Rbx => Ok("bh"),
            _ => Err(CodegenError::unsupported(
                "inline asm `:h` high-byte modifier requires `reg_abcd` (`rax`/`rcx`/`rdx`/`rbx`)",
            )),
        };
    }
    Ok(match size {
        GprSize::B64 => match g {
            Gpr::Rax => "rax", Gpr::Rcx => "rcx", Gpr::Rdx => "rdx", Gpr::Rbx => "rbx",
            Gpr::Rsp => "rsp", Gpr::Rbp => "rbp", Gpr::Rsi => "rsi", Gpr::Rdi => "rdi",
            Gpr::R8 => "r8",   Gpr::R9 => "r9",   Gpr::R10 => "r10", Gpr::R11 => "r11",
            Gpr::R12 => "r12", Gpr::R13 => "r13", Gpr::R14 => "r14", Gpr::R15 => "r15",
        },
        GprSize::B32 => match g {
            Gpr::Rax => "eax",  Gpr::Rcx => "ecx",  Gpr::Rdx => "edx",  Gpr::Rbx => "ebx",
            Gpr::Rsp => "esp",  Gpr::Rbp => "ebp",  Gpr::Rsi => "esi",  Gpr::Rdi => "edi",
            Gpr::R8 => "r8d",   Gpr::R9 => "r9d",   Gpr::R10 => "r10d", Gpr::R11 => "r11d",
            Gpr::R12 => "r12d", Gpr::R13 => "r13d", Gpr::R14 => "r14d", Gpr::R15 => "r15d",
        },
        GprSize::B16 => match g {
            Gpr::Rax => "ax",   Gpr::Rcx => "cx",   Gpr::Rdx => "dx",   Gpr::Rbx => "bx",
            Gpr::Rsp => "sp",   Gpr::Rbp => "bp",   Gpr::Rsi => "si",   Gpr::Rdi => "di",
            Gpr::R8 => "r8w",   Gpr::R9 => "r9w",   Gpr::R10 => "r10w", Gpr::R11 => "r11w",
            Gpr::R12 => "r12w", Gpr::R13 => "r13w", Gpr::R14 => "r14w", Gpr::R15 => "r15w",
        },
        GprSize::B8 => match g {
            Gpr::Rax => "al",   Gpr::Rcx => "cl",   Gpr::Rdx => "dl",   Gpr::Rbx => "bl",
            Gpr::Rsp => "spl",  Gpr::Rbp => "bpl",  Gpr::Rsi => "sil",  Gpr::Rdi => "dil",
            Gpr::R8 => "r8b",   Gpr::R9 => "r9b",   Gpr::R10 => "r10b", Gpr::R11 => "r11b",
            Gpr::R12 => "r12b", Gpr::R13 => "r13b", Gpr::R14 => "r14b", Gpr::R15 => "r15b",
        },
    })
}

fn format_vec_name(v: VecReg, width: VecWidth) -> String {
    let pfx = match width {
        VecWidth::V128 => "xmm",
        VecWidth::V256 => "ymm",
        VecWidth::V512 => "zmm",
    };
    format!("{pfx}{}", v.enc())
}

/// Attempts to lower an x86-64 statement containing `${N}` / `{N}` placeholders
/// into a `SysAsmInst::DeferredTable` backed by `isa_tables` + `table_emit`.
pub(super) fn try_parse_deferred_table(
    stmt: &str,
    prefixes: AsmPrefixes,
    att_syntax: bool,
    slots: &[ArgSlot],
    m_ops: &[Operand],
) -> Option<AsmInst> {
    if prefixes.xacquire || prefixes.xrelease {
        return None;
    }
    let trimmed = stmt.trim();
    let split = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let mnem = trimmed[..split].to_ascii_lowercase();
    let ops_str = trimmed[split..].trim();
    if !ops_str.contains('{') {
        return None;
    }

    let mut parts = Vec::new();
    let mut has_reg_placeholder = false;
    let bytes = ops_str.as_bytes();
    let mut i = 0usize;
    let mut lit_start = 0usize;

    while i < bytes.len() {
        let is_dollar_brace =
            bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{';
        let is_bare_brace =
            bytes[i] == b'{' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if is_dollar_brace || is_bare_brace {
            let brace_start = if is_dollar_brace { i + 2 } else { i + 1 };
            let close_rel = ops_str[brace_start..].find('}')?;
            let token_end = brace_start + close_rel + 1;
            let token = &ops_str[i..token_end];
            let Some((idx, modifier)) = parse_placeholder(token) else {
                i += 1;
                continue;
            };
            if i > lit_start {
                parts.push(X86DeferredPart::Lit(ops_str[lit_start..i].to_owned()));
            }
            let already_pct = att_syntax
                && parts
                    .last()
                    .is_some_and(|p| matches!(p, X86DeferredPart::Lit(s) if s.ends_with('%')));
            match *slots.get(idx)? {
                ArgSlot::Const(v) => {
                    if modifier.is_some() {
                        return None;
                    }
                    parts.push(X86DeferredPart::Lit(v.to_string()));
                }
                ArgSlot::Gpr {
                    op_idx,
                    default_size,
                } => {
                    let (size, high_byte) = if modifier == Some('h') {
                        (GprSize::B8, true)
                    } else {
                        (apply_modifier(default_size, modifier).ok()?, false)
                    };
                    has_reg_placeholder = true;
                    parts.push(X86DeferredPart::Gpr {
                        op_idx,
                        size,
                        high_byte,
                        prepend_pct: att_syntax && !already_pct,
                    });
                }
                ArgSlot::Vec {
                    op_idx,
                    default_width,
                } => {
                    let width = apply_vec_modifier(default_width, modifier).ok()?;
                    has_reg_placeholder = true;
                    parts.push(X86DeferredPart::Vec {
                        op_idx,
                        width,
                        can_be_high16: default_width == VecWidth::V512,
                        prepend_pct: att_syntax && !already_pct,
                    });
                }
                ArgSlot::FixedKReg(k) => {
                    if modifier.is_some() {
                        return None;
                    }
                    let pfx = if att_syntax && !already_pct { "%" } else { "" };
                    parts.push(X86DeferredPart::Lit(format!("{pfx}k{}", k.enc())));
                }
                ArgSlot::Sym(_) => return None,
            }
            i = token_end;
            lit_start = i;
        } else {
            i += 1;
        }
    }
    if lit_start < bytes.len() {
        parts.push(X86DeferredPart::Lit(ops_str[lit_start..].to_owned()));
    }

    // If only Const/FixedKReg placeholders existed, assemble immediately into TableEncoded.
    if !has_reg_placeholder {
        let mut rendered = String::new();
        for p in &parts {
            if let X86DeferredPart::Lit(s) = p {
                rendered.push_str(s);
            }
        }
        let mut scratch = Assembler::new();
        let mut lookup = ConstOnlyLookup;
        let usage = try_emit_x86_table_asm_with_usage(
            &mut scratch,
            &mnem,
            &rendered,
            att_syntax,
            prefixes.lock,
            &mut lookup,
        )
        .ok()??;
        return Some(AsmInst::Ext(super::super::asm_x86_ext::ExtAsmInst::Sys(
            super::super::asm_x86_sys::SysAsmInst::TableEncoded {
                bytes: scratch.encoder().bytes().to_vec(),
                usage,
            },
        )));
    }

    // Probe with BOTH low and high distinct non-fixed registers (honoring Fixed constraints).
    // Any instruction requiring restricted registers (e.g. `:h` on non-ABCD or high-16 zmm
    // on VEX-only forms) fails closed right here during isel!
    let low_usage = probe_deferred_table(&mnem, &parts, att_syntax, prefixes.lock, m_ops, false)?;
    let hi_usage = probe_deferred_table(&mnem, &parts, att_syntax, prefixes.lock, m_ops, true)?;

    // Intersect usage from low & high probes to retain ONLY true implicit/literal fixed regs
    // (dropping the dummy registers we synthesized for placeholder slots).
    let mut implicit_gprs = Vec::new();
    for &g in &low_usage.gprs {
        if hi_usage.gprs.contains(&g) && !implicit_gprs.contains(&g) {
            implicit_gprs.push(g);
        }
    }
    let usage = TableRegUsage {
        gprs: implicit_gprs,
        vec_banks: low_usage.vec_banks & hi_usage.vec_banks,
        uses_wide_avx: low_usage.uses_wide_avx || hi_usage.uses_wide_avx,
        uses_kreg: low_usage.uses_kreg || hi_usage.uses_kreg,
    };

    Some(AsmInst::Ext(super::super::asm_x86_ext::ExtAsmInst::Sys(
        super::super::asm_x86_sys::SysAsmInst::DeferredTable(Box::new(X86DeferredTable {
            mnem,
            parts,
            att_syntax,
            lock: prefixes.lock,
            usage,
        })),
    )))
}

fn fixed_preg(m_ops: &[Operand], op_idx: u16) -> Option<PReg> {
    match m_ops.get(usize::from(op_idx))? {
        Operand::Use(_, Constraint::Fixed(p))
        | Operand::Def(_, Constraint::Fixed(p))
        | Operand::EarlyClobber(_, Constraint::Fixed(p)) => Some(*p),
        _ => None,
    }
}

fn probe_deferred_table(
    mnem: &str,
    parts: &[X86DeferredPart],
    att_syntax: bool,
    lock: bool,
    m_ops: &[Operand],
    high: bool,
) -> Option<TableRegUsage> {
    const LOW_GPRS: [Gpr; 8] = [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx, Gpr::Rsi, Gpr::Rdi, Gpr::R8, Gpr::R9,
    ];
    const HI_GPRS: [Gpr; 8] = [
        Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::Rbx,
    ];
    const LOW_VECS: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    const HI_VECS_16: [u8; 8] = [10, 11, 12, 13, 14, 9, 8, 7];
    const HI_VECS_32: [u8; 8] = [20, 21, 22, 23, 24, 25, 26, 27];

    let mut fixed_gpr_mask = 0u16;
    let mut fixed_vec_mask = 0u32;
    let mut gpr_assign: Vec<(u16, Gpr)> = Vec::new();
    let mut vec_assign: Vec<(u16, u8)> = Vec::new();
    for p in parts {
        match *p {
            X86DeferredPart::Gpr { op_idx, .. } => {
                if let Some(pr) = fixed_preg(m_ops, op_idx) {
                    let g = Gpr::from_enc(pr.0)?;
                    fixed_gpr_mask |= 1u16 << g.enc();
                }
            }
            X86DeferredPart::Vec { op_idx, .. } => {
                if let Some(pr) = fixed_preg(m_ops, op_idx) {
                    let v = vec_reg_of(pr)?.0;
                    fixed_vec_mask |= 1u32 << v.enc();
                }
            }
            X86DeferredPart::Lit(_) => {}
        }
    }
    let mut used_gpr_mask = fixed_gpr_mask;
    let mut used_vec_mask = fixed_vec_mask;
    for p in parts {
        match *p {
            X86DeferredPart::Gpr { op_idx, .. } => {
                if fixed_preg(m_ops, op_idx).is_none()
                    && !gpr_assign.iter().any(|&(k, _)| k == op_idx)
                {
                    let pool = if high { &HI_GPRS } else { &LOW_GPRS };
                    let g = *pool
                        .iter()
                        .find(|g| (used_gpr_mask & (1u16 << g.enc())) == 0)
                        .unwrap_or(&pool[0]);
                    used_gpr_mask |= 1u16 << g.enc();
                    gpr_assign.push((op_idx, g));
                }
            }
            X86DeferredPart::Vec {
                op_idx,
                width,
                can_be_high16,
                ..
            } => {
                if fixed_preg(m_ops, op_idx).is_none()
                    && !vec_assign.iter().any(|&(k, _)| k == op_idx)
                {
                    let pool = if !high {
                        &LOW_VECS
                    } else if width == VecWidth::V512 || can_be_high16 {
                        &HI_VECS_32
                    } else {
                        &HI_VECS_16
                    };
                    let enc = *pool
                        .iter()
                        .find(|&&e| (used_vec_mask & (1u32 << e)) == 0)
                        .unwrap_or(&pool[0]);
                    used_vec_mask |= 1u32 << enc;
                    vec_assign.push((op_idx, enc));
                }
            }
            X86DeferredPart::Lit(_) => {}
        }
    }

    let mut rendered = String::new();
    for p in parts {
        match *p {
            X86DeferredPart::Lit(ref s) => rendered.push_str(s),
            X86DeferredPart::Gpr {
                op_idx,
                size,
                high_byte,
                prepend_pct,
            } => {
                let g = if let Some(pr) = fixed_preg(m_ops, op_idx) {
                    Gpr::from_enc(pr.0)?
                } else {
                    gpr_assign
                        .iter()
                        .find(|&&(k, _)| k == op_idx)
                        .map(|&(_, g)| g)?
                };
                if prepend_pct {
                    rendered.push('%');
                }
                rendered.push_str(format_gpr_name(g, size, high_byte).ok()?);
            }
            X86DeferredPart::Vec {
                op_idx,
                width,
                prepend_pct,
                ..
            } => {
                let vr = if let Some(pr) = fixed_preg(m_ops, op_idx) {
                    vec_reg_of(pr)?.0
                } else {
                    let enc = vec_assign
                        .iter()
                        .find(|&&(k, _)| k == op_idx)
                        .map(|&(_, e)| e)?;
                    VecReg::new(enc)
                };
                if prepend_pct {
                    rendered.push('%');
                }
                rendered.push_str(&format_vec_name(vr, width));
            }
        }
    }

    let mut scratch = Assembler::new();
    let mut lookup = ConstOnlyLookup;
    try_emit_x86_table_asm_with_usage(&mut scratch, mnem, &rendered, att_syntax, lock, &mut lookup)
        .ok()?
}

/// Emits machine bytes for a deferred x86-64 `isa_tables` instruction using
/// the physical registers assigned by `wz-regalloc`.
pub(crate) fn emit_deferred_table(
    asm: &mut Assembler,
    resolve_gpr: &mut dyn FnMut(AsmRegRef) -> Result<Gpr, CodegenError>,
    resolve_vec: &mut dyn FnMut(AsmVecRegRef) -> Result<VecReg, CodegenError>,
    def: &X86DeferredTable,
) -> Result<(), CodegenError> {
    let mut rendered = String::new();
    for part in &def.parts {
        match *part {
            X86DeferredPart::Lit(ref s) => rendered.push_str(s),
            X86DeferredPart::Gpr {
                op_idx,
                size,
                high_byte,
                prepend_pct,
            } => {
                let g = resolve_gpr(AsmRegRef::Op(op_idx))?;
                if prepend_pct {
                    rendered.push('%');
                }
                rendered.push_str(format_gpr_name(g, size, high_byte)?);
            }
            X86DeferredPart::Vec {
                op_idx,
                width,
                prepend_pct,
                ..
            } => {
                let v = resolve_vec(AsmVecRegRef::Op(op_idx))?;
                if prepend_pct {
                    rendered.push('%');
                }
                rendered.push_str(&format_vec_name(v, width));
            }
        }
    }
    let mut lookup = ConstOnlyLookup;
    let emitted = try_emit_x86_table_asm_with_usage(
        asm,
        &def.mnem,
        &rendered,
        def.att_syntax,
        def.lock,
        &mut lookup,
    )
    .map_err(|e| CodegenError::unsupported(&e))?;
    if emitted.is_none() {
        return Err(CodegenError::unsupported(&format!(
            "inline asm deferred x86 table assembly failed for `{} {}`",
            def.mnem, rendered
        )));
    }
    Ok(())
}

/// Rejects unconstrained `zmm_reg` (`RegClass::Vec512`, allocatable to `zmm16..31`)
/// operands on legacy SSE / VEX-only `AsmInst` variants so emission can never fail
/// non-deterministically under high register pressure (`VectorRegRequiresEvex`).
pub(super) fn validate_x86_zmm_operands(
    insts: &[AsmInst],
    slots: &[ArgSlot],
    m_ops: &[Operand],
) -> Result<(), CodegenError> {
    let is_unconstrained_zmm = |r: AsmVecRegRef| -> bool {
        let AsmVecRegRef::Op(op_idx) = r else {
            return false;
        };
        if fixed_preg(m_ops, op_idx).is_some() {
            return false;
        }
        slots.iter().any(|s| {
            matches!(
                *s,
                ArgSlot::Vec {
                    op_idx: idx,
                    default_width: VecWidth::V512,
                } if idx == op_idx
            )
        })
    };
    let op_has_unconstrained_zmm = |op: &crate::vcode::AsmOperand| -> bool {
        matches!(*op, crate::vcode::AsmOperand::VecReg { reg, .. } if is_unconstrained_zmm(reg))
    };

    for ai in insts {
        let bad = match ai {
            AsmInst::VecBinary { dst, src, .. } => {
                op_has_unconstrained_zmm(dst) || op_has_unconstrained_zmm(src)
            }
            AsmInst::VecBinaryImm { dst, src, .. } => {
                is_unconstrained_zmm(*dst) || op_has_unconstrained_zmm(src)
            }
            AsmInst::VecTernary {
                width,
                dst,
                src1,
                src2,
                ..
            } if *width != VecWidth::V512 => {
                is_unconstrained_zmm(*dst)
                    || is_unconstrained_zmm(*src1)
                    || op_has_unconstrained_zmm(src2)
            }
            AsmInst::VecTernaryImm {
                width,
                dst,
                src1,
                src2,
                ..
            } if *width != VecWidth::V512 => {
                is_unconstrained_zmm(*dst)
                    || is_unconstrained_zmm(*src1)
                    || op_has_unconstrained_zmm(src2)
            }
            AsmInst::VecQuaternary {
                dst,
                src1,
                src2,
                src3,
                ..
            } => {
                is_unconstrained_zmm(*dst)
                    || is_unconstrained_zmm(*src1)
                    || is_unconstrained_zmm(*src2)
                    || is_unconstrained_zmm(*src3)
            }
            _ => false,
        };
        if bad {
            return Err(CodegenError::unsupported(
                "inline asm legacy SSE/VEX instruction cannot take unconstrained `zmm_reg` (use `xmm_reg`/`ymm_reg`)",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{ModuleCtx, compile_module};
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Signature,
        TypeId, verify_module,
    };
    use wz_target::{CpuFeatures, TargetSpec, X86_64Features};

    fn compile_x86(features: X86_64Features, m: &Module) -> Result<Vec<u8>, crate::CodegenError> {
        let mut m = m.clone();
        m.target.features = CpuFeatures::X86_64(features);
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
        let compiled = compile_module(&m, &ctx)?;
        Ok(compiled.functions[0].bytes.clone())
    }

    #[test]
    fn deferred_table_assembles_avx512_vnni_and_gfni_with_placeholders() {
        let feat = X86_64Features::x86_64_v4();
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(feat);
        let mut m = Module::new(target);
        let fid = m.define_function(
            "x86_deferred_vec",
            Signature::new(
                vec![TypeId::V512_I64, TypeId::V512_I64, TypeId::V512_I64],
                vec![TypeId::V512_I64],
                CallingConv::SysV64,
            ),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let p2 = fb.param(2);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: concat!(
                            "vpdpbusd ${0:z}, ${1:z}, ${2:z}\n",
                            "vgf2p8affineqb ${0:z}, ${1:z}, ${2:z}, ${3}\n",
                        )
                        .into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "zmm_reg".into(),
                                in_value: p0,
                                out_ty: TypeId::V512_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "zmm_reg".into(),
                                value: p1,
                            },
                            AsmOperandKind::In {
                                constraint: "zmm_reg".into(),
                                value: p2,
                            },
                            AsmOperandKind::Const(0x1b),
                        ],
                        clobbers: vec![],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V512_I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        let bytes = compile_x86(feat, &m).expect("deferred x86_64 table ops should compile");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn early_clobber_ampersand_prevents_reg_abcd_collision_on_x86() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let fid = m.define_function(
            "x86_ec_abcd",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "xor eax, eax\nmov ${0}, ${1}".into(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "reg".into(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "reg_abcd".into(),
                                value: p0,
                            },
                        ],
                        clobbers: vec!["&rax".into()],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        let bytes = compile_x86(X86_64Features::default(), &m)
            .expect("x86_64 early-clobber &rax with in(reg_abcd) should compile");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn kreg_constraint_bridges_gpr_mask_into_avx512() {
        let feat = X86_64Features::x86_64_v4();
        let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        target.features = CpuFeatures::X86_64(feat);
        let mut m = Module::new(target);
        let fid = m.define_function(
            "x86_kreg",
            Signature::new(
                vec![TypeId::V512_I64, TypeId::V512_I64, TypeId::I16],
                vec![TypeId::V512_I64],
                CallingConv::SysV64,
            ),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let mask = fb.param(2);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "vpaddd ${0:z} {${2}}{z}, ${0:z}, ${1:z}".into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "zmm_reg".into(),
                                in_value: p0,
                                out_ty: TypeId::V512_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "zmm_reg".into(),
                                value: p1,
                            },
                            AsmOperandKind::In {
                                constraint: "kreg".into(),
                                value: mask,
                            },
                        ],
                        clobbers: vec![],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V512_I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        let bytes = compile_x86(feat, &m).expect("kreg inline asm should compile");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn pulp_global_asm_avx_and_avx512_forms_compile() {
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        m.global_asm.push(
            r#"
.globl pulp_probe
pulp_probe:
    vmovss xmm0, [rax + 0]
    vmovss [rax + 0 + 8], xmm0
    vmovsd xmm0, [rax + 0]
    vmovsd [rax + 0 + 8], xmm0
    vpinsrd xmm0, xmm0, [rax + 0 + 8], 0x2
    vpinsrq xmm0, xmm0, [rax + 0 + 8], 0x1
    vinsertf128 ymm0, ymm0, [rax + 0 + 16], 0x1
    vextractf128 [rax + 0 + 16], ymm0, 0x1
    vinsertf64x2 ymm0, ymm0, [rax + 0 + 16], 0x1
    vinsertf64x2 zmm0, zmm0, [rax + 0 + 16], 0x1
    vinsertf64x4 zmm0, zmm0, [rax + 0 + 32], 0x1
    vextractf64x2 [rax + 0 + 16], ymm0, 0x1
    vextractf64x2 [rax + 0 + 16], zmm0, 0x1
    vextractf64x4 [rax + 0 + 32], zmm0, 0x1
    vpslldq xmm0, xmm0, 4
    vpsrldq xmm0, xmm0, 4
    vmovups zmm0, [rax]
    ret
"#
            .to_owned(),
        );
        let mut next_sym = 0u32;
        let out = crate::global_asm::compile_global_asm(&m, &[], &[], &mut next_sym)
            .expect("pulp global_asm AVX/AVX-512 sequence should assemble");
        assert_eq!(out.functions.len(), 1);
        assert!(out.functions[0].bytes.len() > 64);
    }

    #[test]
    fn inline_asm_gas_macros_and_avx512_sha256_compile() {
        let feat = X86_64Features {
            avx: true,
            avx2: true,
            avx512f: true,
            avx512bw: true,
            avx512vl: true,
            ..X86_64Features::default()
        };

        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let fid = m.define_function(
            "sha256_macro_probe",
            Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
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
            let state = fb.param(0);
            let k_ptr = fb.param(1);
            let mask_ptr = fb.param(2);
            let template = r#"
.macro LOAD_ROW dst, offset
    mov rax, qword ptr [r8 + \offset]
    vmovdqu32 \dst, zmmword ptr [rax]
    add rax, 64
    mov qword ptr [r8 + \offset], rax
.endm
.macro PAIR_DWORDS lo, hi
    vpunpckldq zmm0, \lo, \hi
    vpunpckhdq \hi, \lo, \hi
    vmovdqa32 \lo, zmm0
.endm
.macro ROUNDS4 abef, cdgh, sched, offset
    vpaddd xmm0, \sched, xmmword ptr [${1} + \offset]
    sha256rnds2 \cdgh, \abef, xmm0
    vpshufd xmm0, xmm0, 14
    sha256rnds2 \abef, \cdgh, xmm0
.endm
    mov r8, ${0}
    mov r9, ${1}
    LOAD_ROW zmm16, 0
    LOAD_ROW zmm17, 8
    PAIR_DWORDS zmm16, zmm17
    vpunpcklqdq zmm0, zmm16, zmm17
    vpunpckhqdq zmm1, zmm16, zmm17
    vshufi32x4 zmm2, zmm0, zmm1, 0x44
    vmovdqu8 ymm15, ymmword ptr [${2}]
    vshufi32x4 zmm15, zmm15, zmm15, 0x44
    vpshufb zmm16, zmm16, zmm15
    vpaddd zmm8, zmm8, dword ptr [r9]{1to16}
    vprord zmm9, zmm4, 6
    vpsrld zmm14, zmm16, 10
    vpternlogd zmm9, zmm10, zmm14, 0x96
    vmovdqu32 zmm0, zmmword ptr [${0}]
    vmovdqu32 zmmword ptr [${0} + 64], zmm1
    ROUNDS4 xmm1, xmm2, xmm5, 0
    sha256msg1 xmm5, xmm6
    sha256msg2 xmm5, xmm8
    vzeroupper
.purgem LOAD_ROW
.purgem PAIR_DWORDS
.purgem ROUNDS4
"#;
            let _ = fb
                .inline_asm(
                    AsmData {
                        template: template.into(),
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: state,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: k_ptr,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: mask_ptr,
                            },
                        ],
                        clobbers: vec![
                            "rax".into(),
                            "r8".into(),
                            "r9".into(),
                            "xmm0".into(),
                            "xmm1".into(),
                            "xmm2".into(),
                            "xmm4".into(),
                            "xmm5".into(),
                            "xmm6".into(),
                            "xmm8".into(),
                            "xmm9".into(),
                            "xmm10".into(),
                            "xmm14".into(),
                            "xmm15".into(),
                            "xmm16".into(),
                            "xmm17".into(),
                        ],
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::VOID,
                );
            fb.ret(&[]);
        }
        let bytes = compile_x86(feat, &m).expect("macro + AVX-512 + SHA-NI inline asm should compile");
        assert!(bytes.len() > 64);
    }

    #[test]
    fn naked_asm_cfi_directives_compile_cleanly() {
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let fid = m.define_function(
            "wasmtime_fiber_start_probe",
            Signature::new(vec![], vec![], CallingConv::Naked),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let template = r#"
.cfi_startproc simple
.cfi_def_cfa rsp, 0
.cfi_escape 0x0f, 0x05, 0x77, 0x08, 0x06, 0x11, 0x10
.cfi_offset rip, -8
.cfi_offset rbp, -16
mov rdi, qword ptr [rsp]
mov rsi, qword ptr [rsp + 8]
call rax
ud2
.cfi_endproc
"#;
            let _ = fb.inline_asm(
                AsmData {
                    template: template.into(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions {
                        noreturn: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::VOID,
            );
            fb.unreachable();
        }
        let bytes = compile_x86(X86_64Features::baseline(), &m)
            .expect("naked_asm with .cfi_* directives should compile");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn naked_asm_leading_disp_intel_mem_compiles_cleanly() {
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let fid = m.define_function(
            "wasmtime_fiber_switch_probe",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Naked),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let template = r#"
push rbp
push rbx
push r12
push r13
push r14
push r15
mov rax, -0x10[rdi]
mov -0x10[rdi], rsp
mov rcx, qword ptr 8[rsp]
mov rdx, 0x20[rdi + rax*4 - 8]
mov rsp, rax
pop r15
pop r14
pop r13
pop r12
pop rbx
pop rbp
ret
"#;
            let _ = fb.inline_asm(
                AsmData {
                    template: template.into(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        let bytes = compile_x86(X86_64Features::baseline(), &m)
            .expect("naked_asm with Intel leading-displacement memory operands should compile");
        assert!(bytes.len() >= 32);
    }

    #[test]
    fn mmx_and_x87_clobbers_compile_cleanly() {
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let fid = m.define_function(
            "sbpf_mmx_clobber_probe",
            Signature::new(vec![], vec![], CallingConv::SysV64),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "nop".into(),
                    operands: vec![],
                    clobbers: vec![
                        "mm0".into(),
                        "mm7".into(),
                        "st(0)".into(),
                        "st(7)".into(),
                        "tmm0".into(),
                        "mxcsr".into(),
                    ],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        let bytes = compile_x86(X86_64Features::baseline(), &m)
            .expect("MMX/x87/AMX inline asm clobbers should compile");
        assert!(!bytes.is_empty());
    }

    #[test]
    fn inline_asm_call_to_external_trampoline_symbol_emits_helper_extern() {
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let sig = Signature::new(vec![], vec![], CallingConv::SysV64);
        let fid = m.define_function("call_trampoline", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "call stack_call_trampoline\nnop".into(),
                    operands: vec![],
                    clobbers: vec!["C".into()],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        let func_syms = [crate::enc::regs::SymRef(10)];
        let ctx = crate::ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 11,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = crate::compile_module(&m, &ctx).expect("external call symbol must compile");
        let ext = compiled
            .helper_externs
            .iter()
            .find(|h| h.name == "stack_call_trampoline")
            .expect("stack_call_trampoline must be emitted as HelperExtern");
        assert!(
            compiled.functions[0]
                .relocs
                .iter()
                .any(|r| r.symbol.0 == ext.sym.0),
            "compiled function must carry a relocation targeting stack_call_trampoline"
        );
    }
}

#[cfg(test)]
mod clobber_tests {
    use super::{is_missing_vec_reg, widest_present_vec_reg};

    #[test]
    fn wide_clobbers_shrink_to_the_registers_in_use() {
        assert_eq!(widest_present_vec_reg("zmm3", false, false), "xmm3");
        assert_eq!(widest_present_vec_reg("zmm3", true, false), "ymm3");
        assert_eq!(widest_present_vec_reg("zmm3", true, true), "zmm3");
        assert_eq!(widest_present_vec_reg("ymm3", false, false), "xmm3");
        assert_eq!(widest_present_vec_reg("rax", false, false), "rax");
        assert!(is_missing_vec_reg("zmm16", false));
        assert!(!is_missing_vec_reg("zmm16", true));
        assert!(!is_missing_vec_reg("xmm15", false));
    }
}
