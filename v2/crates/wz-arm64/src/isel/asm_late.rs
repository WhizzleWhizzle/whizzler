//! Post-regalloc concrete AArch64 inline-assembly support, early-clobber/literal
//! register guarding, named-label helpers, and checked emission helpers.
//!
//! Unifies register-allocated Rust `asm!` placeholders (`${0:v}.4s`, `${1:x}`,
//! etc.) with the register-concrete encoders (`asm_neon_ext`, `asm_neon_ldst`,
//! `asm_forms/*`, and all 547 mnemonics / 1,279 forms in `isa_tables`).

use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass};
use wz_target::Os;

use crate::CodegenError;
use crate::enc::{A64Inst, Gpr, Size, VArr, VReg};
use crate::regs::{gpr, is_sve_p, is_sve_z, is_vec, preg, pv, px, vreg, zreg};
use crate::vcode::{AsmDeferred, AsmFpr, AsmStep, DeferredPart, OpList};

use super::{
    ArgSlot, VecMod, is_allocatable_gpr, parse_gpr_operand, parse_gpr_reg_name, parse_placeholder,
    parse_vec_reg_name,
};

/// Parsed AArch64 inline-assembly clobber masks split by late (`DefPt`) vs
/// early-clobber (`UsePt`, marked with leading `&` from non-late `out("reg") _`).
pub(super) struct ParsedArm64Clobbers {
    pub(super) clobber_set: PRegSet,
    pub(super) explicit_clobber_vecs: PRegSet,
    pub(super) early_clobber_gprs: PRegSet,
    pub(super) early_clobber_vecs: PRegSet,
}

pub(super) fn parse_arm64_clobbers(
    clobbers: &[String],
    os: Os,
    call_clobbers: PRegSet,
    err_ctx: &str,
) -> Result<ParsedArm64Clobbers, CodegenError> {
    let has_sve = call_clobbers.contains(crate::regs::pz(0));
    let mut clobber_set = PRegSet::empty();
    let mut explicit_clobber_vecs = PRegSet::empty();
    let mut early_clobber_gprs = PRegSet::empty();
    let mut early_clobber_vecs = PRegSet::empty();

    for clob in clobbers {
        let trimmed = clob.trim();
        let (is_early, body) = match trimmed.strip_prefix('&') {
            Some(rest) => (true, rest.trim()),
            None => (false, trimmed),
        };
        let norm = body.to_ascii_lowercase();
        if norm.is_empty() {
            continue;
        }
        match norm.as_str() {
            "cc" | "memory" | "nzcv" | "flags" | "fpsr" | "fpcr" | "ffr" => {}
            "c" | "c-unwind" | "system" | "system-unwind" | "aapcs64" | "aapcs64-unwind"
            | "apple-aapcs64" | "apple_aapcs64" | "efiapi" => {
                clobber_set = clobber_set.union(call_clobbers);
            }
            other => {
                if let Some((n, _)) = parse_gpr_reg_name(other) {
                    if is_allocatable_gpr(n, os) {
                        let p = px(n);
                        clobber_set.insert(p);
                        if is_early {
                            early_clobber_gprs.insert(p);
                        }
                    }
                } else if let Some((n, _)) = parse_vec_reg_name(other) {
                    if n < 31 {
                        let p = pv(n);
                        clobber_set.insert(p);
                        if has_sve {
                            clobber_set.insert(crate::regs::pz(n));
                        }
                        explicit_clobber_vecs.insert(p);
                        if is_early {
                            early_clobber_vecs.insert(p);
                        }
                    }
                } else if let Some(rest) = other.strip_prefix('p')
                    && let Ok(n) = rest.parse::<u8>()
                    && n < 16
                {
                    // SVE predicate registers `p0..=p14` (`p15` is scratch).
                    if has_sve && n < 15 {
                        clobber_set.insert(crate::regs::pp(n));
                    }
                } else if let Some(rest) = other.strip_prefix('z')
                    && let Ok(n) = rest.parse::<u8>()
                    && n < 32
                {
                    // SVE vector registers `z0..=z31` alias NEON `v0..=v31`.
                    if n < 31 {
                        let p = pv(n);
                        clobber_set.insert(p);
                        if has_sve {
                            clobber_set.insert(crate::regs::pz(n));
                        }
                        explicit_clobber_vecs.insert(p);
                        if is_early {
                            early_clobber_vecs.insert(p);
                        }
                    }
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "{err_ctx} clobber `{clob}`"
                    )));
                }
            }
        }
    }

    Ok(ParsedArm64Clobbers {
        clobber_set,
        explicit_clobber_vecs,
        early_clobber_gprs,
        early_clobber_vecs,
    })
}

/// Scans an inline-assembly template for hardcoded physical GPR and vector
/// register references (outside `${...}` placeholders, comments, and directives)
/// so `wz-regalloc` reserves them via `EarlyClobber` guards when they are not
/// already bound as explicit fixed operands.
pub(super) fn collect_template_literal_regs(template: &str, os: Os) -> (PRegSet, PRegSet) {
    let mut gprs = PRegSet::empty();
    let mut vecs = PRegSet::empty();
    let Ok(cleaned) = super::strip_asm_comments(template) else {
        return (gprs, vecs);
    };

    for raw_stmt in cleaned.split(['\n', ';']) {
        let mut stmt = raw_stmt.trim();
        while let Some((_, rest)) = strip_any_leading_label(stmt) {
            stmt = rest.trim();
        }
        if stmt.is_empty() || stmt.starts_with('#') || stmt.starts_with('.') {
            continue;
        }
        // Skip the mnemonic (first whitespace-delimited token) so mnemonics like `b`/`s` never match.
        let Some((_, rest)) = stmt.split_once(|c: char| c.is_ascii_whitespace()) else {
            continue;
        };
        scan_operand_tokens_for_regs(rest, os, &mut gprs, &mut vecs);
    }

    (gprs, vecs)
}

fn scan_operand_tokens_for_regs(s: &str, os: Os, gprs: &mut PRegSet, vecs: &mut PRegSet) {
    // Strip `${...}` placeholders before scanning tokens.
    let bytes = s.as_bytes();
    let mut stripped = String::with_capacity(s.len());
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

    for tok in stripped.split([',', ' ', '\t', '[', ']', '{', '}', '!']) {
        let t = tok.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with(':') {
            continue;
        }
        // Handle vector register range `{v8.4s-v11.4s}`.
        if let Some((lhs, rhs)) = t.split_once('-')
            && let (Some(a), Some(b)) = (vec_reg_index(lhs), vec_reg_index(rhs))
        {
            let count = ((b + 32 - a) & 31) + 1;
            if (2..=4).contains(&count) {
                for k in 0..count {
                    let r = (a + k) & 31;
                    if r < 31 {
                        vecs.insert(pv(r));
                    }
                }
                continue;
            }
        }
        let head = t.split_once('.').map_or(t, |(h, _)| h).to_ascii_lowercase();
        if let Some((n, _)) = parse_gpr_reg_name(&head) {
            if is_allocatable_gpr(n, os) {
                gprs.insert(px(n));
            }
        } else if let Some((n, _)) = parse_vec_reg_name(&head) {
            if n < 31 {
                vecs.insert(pv(n));
            }
        } else if let Some(rest) = head.strip_prefix('z')
            && let Ok(n) = rest.parse::<u8>()
            && n < 31
        {
            vecs.insert(pv(n));
        }
    }
}

fn vec_reg_index(tok: &str) -> Option<u8> {
    let head = tok.trim().split_once('.').map_or(tok.trim(), |(h, _)| h);
    let low = head.to_ascii_lowercase();
    let n: u8 = low.strip_prefix('v')?.parse().ok()?;
    (n < 32).then_some(n)
}

/// Emits `Operand::EarlyClobber` guards for early-clobber `&reg` clobbers and
/// literal fixed registers in the template that are not bound as explicit `Fixed` operands.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_early_clobber_guards(
    vc: &mut crate::vcode::VCode,
    o: &mut OpList,
    os: Os,
    early_gprs: PRegSet,
    early_vecs: PRegSet,
    literal_gprs: PRegSet,
    literal_vecs: PRegSet,
    explicit_fixed_gprs: PRegSet,
    explicit_fixed_vecs: PRegSet,
) {
    let guard_gprs = early_gprs.union(literal_gprs);
    for n in 0..=28u8 {
        if !is_allocatable_gpr(n, os) {
            continue;
        }
        let p = px(n);
        if guard_gprs.contains(p) && !explicit_fixed_gprs.contains(p) {
            let v = vc.new_vreg(RegClass::Gpr64);
            o.push_unbounded(Operand::EarlyClobber(v, Constraint::Fixed(p)));
        }
    }
    let guard_vecs = early_vecs.union(literal_vecs);
    for n in 0..31u8 {
        let p = pv(n);
        if guard_vecs.contains(p) && !explicit_fixed_vecs.contains(p) {
            let v = vc.new_vreg(RegClass::Vec128);
            o.push_unbounded(Operand::EarlyClobber(v, Constraint::Fixed(p)));
        }
    }
}

/// Strips either a numeric local label (`1:`) or a named local label (`.Lloop:` / `L_foo:`).
pub(super) fn strip_any_leading_label(s: &str) -> Option<(String, &str)> {
    let colon = s.find(':')?;
    if colon == 0 {
        return None;
    }
    let name = &s[..colon];
    if name.bytes().all(|b| b.is_ascii_digit()) {
        return Some((name.to_owned(), &s[colon + 1..]));
    }
    // Named local label: `.L...` or valid identifier (not starting with a digit, no whitespace).
    let first = name.as_bytes()[0];
    let valid_start = first == b'.' || first == b'_' || first.is_ascii_alphabetic();
    let valid_rest = name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'));
    // Guard against directives containing `:` (like `:lo12:`) by requiring no whitespace before `:`.
    if valid_start && valid_rest && !name.eq_ignore_ascii_case(".text") {
        // Only treat as a label if it's not a directive with operands on the same token.
        if first == b'.' && !name.starts_with(".L") && !name.starts_with(".l") {
            return None;
        }
        return Some((name.to_owned(), &s[colon + 1..]));
    }
    None
}

/// Parses a named local label target token (e.g. `.Lloop`, `L_done`).
pub(super) fn parse_named_label_ref(tok: &str) -> Option<String> {
    let t = tok.trim();
    if t.is_empty() || t.contains('$') || t.starts_with('#') {
        return None;
    }
    let first = t.as_bytes()[0];
    let ok_start = first == b'.' || first == b'_' || first.is_ascii_alphabetic();
    let ok_all = t
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'));
    if !ok_start || !ok_all {
        return None;
    }
    if first == b'.' && !t.starts_with(".L") && !t.starts_with(".l") {
        return None;
    }
    Some(t.to_owned())
}

/// Resolves a literal symbol name spliced by `rustc_codegen_ssa` (`sym STATIC` / `sym FUNC`)
/// or written directly in inline asm (e.g. `bl _stack_call_trampoline`) against the module's
/// data objects, functions, extern functions, and pre-scanned inline-asm external symbols.
pub(super) fn resolve_module_sym(
    mi: &crate::isel::ModuleInfo<'_>,
    raw: &str,
) -> Option<crate::enc::SymRef> {
    let os = mi.m.target.os;
    let alt = if os == Os::MacOs {
        raw.strip_prefix('_')
    } else {
        None
    };
    let matches_name = |name: &str| name == raw || alt.is_some_and(|a| name == a);
    for (idx, d) in mi.m.data_objects.iter().enumerate() {
        if matches_name(&d.name) {
            return mi.data_syms.get(idx).copied();
        }
    }
    for f in &mi.m.functions {
        if matches_name(&f.name) {
            return mi.func_syms.get(f.id.index()).copied();
        }
    }
    for ext in &mi.m.extern_funcs {
        if matches_name(&ext.name) {
            return mi.func_syms.get(ext.id.index()).copied();
        }
    }
    for (name, sym) in &mi.inline_asm_externs {
        if matches_name(name) {
            return Some(*sym);
        }
    }
    None
}

fn is_arm64_ident_not_reg(tok: &str) -> bool {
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
    let lower = tok.to_ascii_lowercase();
    if matches!(lower.as_str(), "sp" | "wsp" | "xzr" | "wzr" | "lr" | "fp") {
        return false;
    }
    if let Some(rest) = lower.strip_prefix('x').or_else(|| lower.strip_prefix('w'))
        && rest.parse::<u8>().is_ok_and(|n| n <= 30)
    {
        return false;
    }
    true
}

/// Deterministically pre-scans inline `asm!` templates for literal external symbol
/// references (`bl`/`b`/`adrp`/`add :lo12:`/`.reference`) not already declared in `m`.
pub(crate) fn pre_scan_inline_asm_externs(
    m: &wz_ir::Module,
    next_sym: &mut u32,
) -> Vec<(String, crate::enc::SymRef)> {
    if m.functions.iter().all(|f| f.aux_asm.is_empty()) {
        return Vec::new();
    }
    let os = m.target.os;
    let normalize = |raw: &str| -> String {
        if os == Os::MacOs {
            raw.strip_prefix('_').unwrap_or(raw).to_owned()
        } else {
            raw.to_owned()
        }
    };
    let mut known: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
    for d in &m.data_objects {
        known.insert(d.name.clone());
    }
    for f in &m.functions {
        known.insert(f.name.clone());
    }
    for ext in &m.extern_funcs {
        known.insert(ext.name.clone());
    }

    let mut out = Vec::new();
    for f in &m.functions {
        for asm in &f.aux_asm {
            let Ok(cleaned) = super::strip_asm_comments(&asm.template) else {
                continue;
            };
            let mut local_labels: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
            let mut stmts = Vec::new();
            for raw_stmt in cleaned.split(['\n', ';']) {
                let mut stmt = raw_stmt.trim();
                while let Some((lbl, rest)) = strip_any_leading_label(stmt) {
                    if !lbl.bytes().all(|b| b.is_ascii_digit()) {
                        local_labels.insert(lbl);
                    }
                    stmt = rest.trim();
                }
                if !stmt.is_empty() {
                    stmts.push(stmt);
                }
            }
            for stmt in stmts {
                let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                let mn = split.next().unwrap_or("").to_ascii_lowercase();
                let ops_str = split.next().unwrap_or("").trim();
                let raw_tok = match mn.as_str() {
                    "b" | "bl" | ".reference" | ".lazy_reference" => ops_str,
                    "adrp" => {
                        let Some((_, rhs)) = ops_str.split_once(',') else {
                            continue;
                        };
                        let t = rhs.trim();
                        t.strip_suffix("@PAGE")
                            .or_else(|| t.strip_suffix("@page"))
                            .unwrap_or(t)
                            .trim()
                    }
                    "add" => {
                        let mut parts = ops_str.splitn(3, ',');
                        let _ = (parts.next(), parts.next());
                        let Some(off) = parts.next().map(str::trim) else {
                            continue;
                        };
                        let Some(core) = off
                            .strip_prefix("#:lo12:")
                            .or_else(|| off.strip_prefix(":lo12:"))
                            .or_else(|| off.strip_prefix("#:LO12:"))
                            .or_else(|| off.strip_prefix(":LO12:"))
                            .or_else(|| off.strip_suffix("@PAGEOFF"))
                            .or_else(|| off.strip_suffix("@pageoff"))
                        else {
                            continue;
                        };
                        core.trim()
                    }
                    _ => continue,
                };
                let core = raw_tok
                    .strip_suffix("@PLT")
                    .or_else(|| raw_tok.strip_suffix("@plt"))
                    .unwrap_or(raw_tok)
                    .trim();
                if core.is_empty()
                    || core.contains('$')
                    || local_labels.contains(core)
                    || !is_arm64_ident_not_reg(core)
                {
                    continue;
                }
                let norm = normalize(core);
                if known.insert(norm.clone()) {
                    let sym = crate::enc::SymRef(*next_sym);
                    *next_sym += 1;
                    out.push((norm, sym));
                }
            }
        }
    }
    out
}

/// Returns `true` if the inline assembly steps or clobber list may modify `x30` (LR),
/// requiring the enclosing function's frame layout to save/restore `x29`/`x30` (`is_call = true`).
pub(super) fn steps_or_clobbers_touch_lr(steps: &[AsmStep], clobbers: &[String]) -> bool {
    let step_calls = steps.iter().any(|s| match s {
        AsmStep::CallSym(_) | AsmStep::Bl { .. } | AsmStep::Blr(_) => true,
        AsmStep::Raw(A64Inst::Bl { .. } | A64Inst::Blr { .. }) => true,
        AsmStep::Deferred(d) => matches!(
            d.mnemonic.as_str(),
            "bl" | "blr" | "blraa" | "blrab" | "blraaz" | "blrabz"
        ),
        _ => false,
    });
    if step_calls {
        return true;
    }
    clobbers.iter().any(|c| {
        let norm = c.trim().trim_start_matches('&').trim().to_ascii_lowercase();
        matches!(
            norm.as_str(),
            "x30"
                | "w30"
                | "lr"
                | "c"
                | "c-unwind"
                | "system"
                | "system-unwind"
                | "aapcs64"
                | "aapcs64-unwind"
                | "apple-aapcs64"
                | "apple_aapcs64"
                | "efiapi"
        )
    })
}

/// Parses `adrp rd, (${sym}|sym)[@PAGE]` and `add rd, rn, (:lo12:sym|sym@PAGEOFF)`.
pub(super) fn try_parse_sym_page_op(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
    sym_lookup: &dyn Fn(&str) -> Option<crate::enc::SymRef>,
) -> Option<Result<AsmStep, CodegenError>> {
    let resolve_sym_token = |core: &str| -> Option<Result<crate::enc::SymRef, CodegenError>> {
        if let Some((idx, None)) = parse_placeholder(core) {
            return match slots.get(idx)? {
                ArgSlot::Data(s) | ArgSlot::Function(s) => Some(Ok(*s)),
                _ => Some(Err(CodegenError::unsupported(
                    "inline asm page relocation requires a `sym` operand",
                ))),
            };
        }
        sym_lookup(core).map(Ok)
    };
    match (mnemonic, ops) {
        ("adrp", [dst, sym_tok]) => {
            let trimmed = sym_tok.trim();
            let core = trimmed
                .strip_suffix("@PAGE")
                .or_else(|| trimmed.strip_suffix("@page"))
                .unwrap_or(trimmed)
                .trim();
            let sym = match resolve_sym_token(core)? {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            let (rd, sz) = match parse_gpr_operand(dst, slots) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            if sz != Size::X {
                return Some(Err(CodegenError::unsupported(
                    "inline asm `adrp` requires a 64-bit destination register",
                )));
            }
            Some(Ok(AsmStep::AdrpSym { rd, sym }))
        }
        ("add", [dst, src, off_tok]) => {
            let trimmed = off_tok.trim();
            let core = trimmed
                .strip_prefix("#:lo12:")
                .or_else(|| trimmed.strip_prefix(":lo12:"))
                .or_else(|| trimmed.strip_prefix("#:LO12:"))
                .or_else(|| trimmed.strip_prefix(":LO12:"))
                .or_else(|| trimmed.strip_suffix("@PAGEOFF"))
                .or_else(|| trimmed.strip_suffix("@pageoff"))?
                .trim();
            let sym = match resolve_sym_token(core)? {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            let (rd, sz0) = match parse_gpr_operand(dst, slots) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let (rn, sz1) = match parse_gpr_operand(src, slots) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            if sz0 != Size::X || sz1 != Size::X {
                return Some(Err(CodegenError::unsupported(
                    "inline asm `:lo12:`/`@PAGEOFF` `add` requires 64-bit registers",
                )));
            }
            Some(Ok(AsmStep::AddPageOffSym { rd, rn, sym }))
        }
        (".reference" | ".lazy_reference", [sym_tok]) => {
            let sym = match resolve_sym_token(sym_tok.trim())? {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };
            Some(Ok(AsmStep::ReferenceSym(sym)))
        }
        (".p2align" | ".balign" | ".align", [align_tok, rest @ ..]) if rest.len() <= 2 => {
            Some(parse_arm64_align_directive(mnemonic, align_tok, rest, slots))
        }
        _ => None,
    }
}

fn parse_align_const_u32(tok: &str, slots: &[ArgSlot]) -> Result<u32, CodegenError> {
    let t = tok.trim();
    if let Some((idx, None)) = parse_placeholder(t) {
        if let Some(ArgSlot::Const(v)) = slots.get(idx) {
            return u32::try_from(*v)
                .map_err(|_| CodegenError::unsupported("inline asm alignment out of range"));
        }
        return Err(CodegenError::unsupported(
            "inline asm alignment placeholder requires a `const` operand",
        ));
    }
    let val = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
    } else {
        t.parse::<u32>()
    };
    val.map_err(|_| CodegenError::unsupported(&format!("invalid inline asm alignment `{t}`")))
}

fn parse_arm64_align_directive(
    mnemonic: &str,
    align_tok: &str,
    rest: &[&str],
    slots: &[ArgSlot],
) -> Result<AsmStep, CodegenError> {
    let raw = parse_align_const_u32(align_tok, slots)?;
    let bytes = match mnemonic {
        // On AArch64 (both ELF and Mach-O), `.align N` and `.p2align N` specify 2^N bytes.
        ".p2align" | ".align" => {
            if raw > 12 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic} {raw}` exceeds 4096-byte alignment"
                )));
            }
            1u32 << raw
        }
        ".balign" => {
            if raw == 0 {
                1
            } else if !raw.is_power_of_two() || raw > 4096 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic} {raw}` must be a power of two <= 4096"
                )));
            } else {
                raw
            }
        }
        _ => unreachable!(),
    };
    if bytes > 4 && rest.iter().any(|s| !s.trim().is_empty()) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` custom fill or max-skip is not supported"
        )));
    }
    Ok(AsmStep::Align(bytes))
}

/// Scans module inline-assembly templates for Mach-O `.reference` / `.lazy_reference`
/// symbol directives so the object emitter marks those symbols `N_NO_DEAD_STRIP`
/// (even when a function body is served from the monomorphization cache).
pub(crate) fn collect_inline_asm_retained(mi: &crate::isel::ModuleInfo<'_>) -> Vec<crate::enc::SymRef> {
    let mut out = Vec::new();
    for f in &mi.m.functions {
        for asm in &f.aux_asm {
            if !asm.template.contains(".reference") && !asm.template.contains(".lazy_reference") {
                continue;
            }
            let Ok(cleaned) = super::strip_asm_comments(&asm.template) else {
                continue;
            };
            for raw_stmt in cleaned.split(['\n', ';']) {
                let mut stmt = raw_stmt.trim();
                while let Some((_, rest)) = strip_any_leading_label(stmt) {
                    stmt = rest.trim();
                }
                let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                let mn = split.next().unwrap_or("").to_ascii_lowercase();
                if !matches!(mn.as_str(), ".reference" | ".lazy_reference") {
                    continue;
                }
                let tok = split.next().unwrap_or("").trim();
                let sym = if let Some((idx, None)) = parse_placeholder(tok) {
                    match asm.operands.get(idx) {
                        Some(wz_ir::AsmOperandKind::Sym(wz_ir::GlobalRef::Func(id))) => {
                            mi.func_syms.get(id.index()).copied()
                        }
                        Some(wz_ir::AsmOperandKind::Sym(wz_ir::GlobalRef::Data(id))) => {
                            mi.data_syms.get(id.index()).copied()
                        }
                        _ => None,
                    }
                } else {
                    resolve_module_sym(mi, tok)
                };
                if let Some(s) = sym && !out.contains(&s) {
                    out.push(s);
                }
            }
        }
    }
    out
}

/// Attempts to parse an instruction containing `${...}` placeholders into an
/// `AsmStep::Deferred` backed by `asm_neon_ext`, `asm_neon_ldst`, `asm_forms`,
/// and `isa_tables`.
pub(super) fn try_parse_deferred(
    mnemonic: &str,
    ops: &[&str],
    slots: &[ArgSlot],
) -> Option<AsmStep> {
    if !ops.iter().any(|s| s.contains('$')) {
        return None;
    }
    // Never assemble PC-relative branch/call/addressing mnemonics into raw words
    // (those require label or symbol relocation resolution in the base parser).
    if matches!(
        mnemonic,
        "b" | "bl" | "cbz" | "cbnz" | "tbz" | "tbnz" | "adr" | "adrp"
    ) || mnemonic.starts_with("b.")
    {
        return None;
    }
    let mut parsed_ops = Vec::with_capacity(ops.len());
    let mut has_reg_placeholder = false;

    for &op in ops {
        let parts = parse_deferred_operand(op, slots, &mut has_reg_placeholder)?;
        parsed_ops.push(parts);
    }

    // If all placeholders were Const immediates (no register placeholders), try
    // assembling immediately as a concrete RawWord!
    if !has_reg_placeholder {
        let rendered: Vec<String> = parsed_ops
            .iter()
            .map(|parts| {
                let mut s = String::new();
                for p in parts {
                    if let DeferredPart::Lit(l) = p {
                        s.push_str(l);
                    }
                }
                s
            })
            .collect();
        let refs: Vec<&str> = rendered.iter().map(String::as_str).collect();
        let word = assemble_concrete(mnemonic, &refs)?;
        return Some(AsmStep::Raw(A64Inst::RawWord(word)));
    }

    let def = AsmDeferred {
        mnemonic: mnemonic.to_owned(),
        operands: parsed_ops,
    };
    // Initial sanity probe with distinct low registers (full OpList-aware probing
    // runs in `validate_arm64_asm_steps` once all constraints are finalized).
    if dry_run_deferred(&def, None, ProbeMode::LowDistinct).is_none()
        && dry_run_deferred(&def, None, ProbeMode::LowConsecutive).is_none()
    {
        return None;
    }
    Some(AsmStep::Deferred(Box::new(def)))
}

fn parse_deferred_operand(
    op: &str,
    slots: &[ArgSlot],
    has_reg_placeholder: &mut bool,
) -> Option<Vec<DeferredPart>> {
    let mut parts = Vec::new();
    let bytes = op.as_bytes();
    let mut i = 0usize;
    let mut lit_start = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            if i > lit_start {
                parts.push(DeferredPart::Lit(op[lit_start..i].to_owned()));
            }
            let close = op[i + 2..].find('}')?;
            let token = &op[i..i + 2 + close + 1];
            let (idx, modifier) = parse_placeholder(token)?;
            match *slots.get(idx)? {
                ArgSlot::Const(v) => {
                    if modifier.is_some() {
                        return None;
                    }
                    parts.push(DeferredPart::Lit(v.to_string()));
                }
                ArgSlot::Gpr {
                    op_idx,
                    default_size,
                } => {
                    let is_w = match modifier {
                        None => default_size == Size::W,
                        Some("x" | "X") => false,
                        Some("w" | "W") => true,
                        _ => return None,
                    };
                    *has_reg_placeholder = true;
                    parts.push(DeferredPart::Gpr { op_idx, is_w });
                }
                ArgSlot::Vec {
                    op_idx,
                    default_mod,
                } => {
                    let prefix = match modifier {
                        None => match default_mod {
                            VecMod::V => 'v',
                            VecMod::Q => 'q',
                            VecMod::D => 'd',
                            VecMod::S => 's',
                            VecMod::H => 'h',
                            VecMod::B => 'b',
                        },
                        Some(m) if m.len() == 1 => {
                            let c = m.as_bytes()[0].to_ascii_lowercase() as char;
                            if matches!(c, 'v' | 'q' | 'd' | 's' | 'h' | 'b') {
                                c
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    };
                    *has_reg_placeholder = true;
                    parts.push(DeferredPart::Vec { op_idx, prefix });
                }
                ArgSlot::SveZ { op_idx } => {
                    if !matches!(modifier, None | Some("z" | "Z")) {
                        return None;
                    }
                    *has_reg_placeholder = true;
                    parts.push(DeferredPart::SveZ { op_idx });
                }
                ArgSlot::SveP { op_idx } => {
                    if !matches!(modifier, None | Some("p" | "P")) {
                        return None;
                    }
                    *has_reg_placeholder = true;
                    parts.push(DeferredPart::SveP { op_idx });
                }
                ArgSlot::FixedGpr(g, default_size) => {
                    let is_w = match modifier {
                        None => default_size == Size::W,
                        Some("x" | "X") => false,
                        Some("w" | "W") => true,
                        _ => return None,
                    };
                    let pfx = if is_w { 'w' } else { 'x' };
                    parts.push(DeferredPart::Lit(format!("{pfx}{}", g.hw())));
                }
                ArgSlot::FixedVec(v, default_mod) => {
                    let pfx = match modifier {
                        None => match default_mod {
                            VecMod::V => 'v',
                            VecMod::Q => 'q',
                            VecMod::D => 'd',
                            VecMod::S => 's',
                            VecMod::H => 'h',
                            VecMod::B => 'b',
                        },
                        Some(m) if m.len() == 1 => {
                            let c = m.as_bytes()[0].to_ascii_lowercase() as char;
                            if matches!(c, 'v' | 'q' | 'd' | 's' | 'h' | 'b') {
                                c
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    };
                    parts.push(DeferredPart::Lit(format!("{pfx}{}", v.hw())));
                }
                ArgSlot::Function(_) | ArgSlot::Data(_) | ArgSlot::LabelPlaceholder => return None,
            }
            i = i + 2 + close + 1;
            lit_start = i;
        } else {
            i += 1;
        }
    }
    if lit_start < bytes.len() {
        parts.push(DeferredPart::Lit(op[lit_start..].to_owned()));
    }
    // Reject if any unparsed `$` remains.
    if parts
        .iter()
        .any(|p| matches!(p, DeferredPart::Lit(s) if s.contains('$')))
    {
        return None;
    }
    Some(parts)
}

#[derive(Clone, Copy)]
enum ProbeMode {
    LowDistinct,
    LowConsecutive,
    HighOddDistinct,
    HighEvenDistinct,
    MidLow16Distinct,
}

fn assemble_concrete(mn: &str, ops: &[&str]) -> Option<u32> {
    if let Some(Ok(AsmStep::Raw(A64Inst::RawWord(w)))) =
        super::super::asm_neon_ext::try_parse_ext(mn, ops, &[])
    {
        return Some(w);
    }
    if let Some(AsmStep::Raw(A64Inst::RawWord(w))) = super::forms::step(mn, ops) {
        return Some(w);
    }
    None
}

fn fixed_preg_of(o: &OpList, op_idx: u16) -> Option<PReg> {
    match o.get(usize::from(op_idx))? {
        Operand::Use(_, Constraint::Fixed(p))
        | Operand::Def(_, Constraint::Fixed(p))
        | Operand::EarlyClobber(_, Constraint::Fixed(p)) => Some(p),
        _ => None,
    }
}

fn dry_run_deferred(def: &AsmDeferred, o: Option<&OpList>, mode: ProbeMode) -> Option<u32> {
    const GPR_LOW: [u32; 8] = [2, 5, 8, 11, 14, 1, 4, 7];
    const GPR_CONSEC: [u32; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    const GPR_HI_ODD: [u32; 8] = [19, 21, 23, 25, 27, 13, 15, 11];
    const GPR_HI_EVEN: [u32; 8] = [20, 22, 24, 26, 28, 12, 14, 10];
    const GPR_MID: [u32; 8] = [9, 11, 13, 15, 10, 12, 14, 8];
    const VEC_LOW: [u32; 8] = [1, 4, 7, 10, 13, 2, 5, 8];
    const VEC_CONSEC: [u32; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    const VEC_HI_ODD: [u32; 8] = [17, 19, 21, 23, 25, 27, 29, 30];
    const VEC_HI_EVEN: [u32; 8] = [18, 20, 22, 24, 26, 28, 30, 16];
    const VEC_MID: [u32; 8] = [9, 11, 13, 15, 8, 10, 12, 14];
    const PRED_LOW: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 0];
    const PRED_HI: [u32; 8] = [9, 11, 13, 10, 12, 14, 8, 7];

    let gpr_pool = match mode {
        ProbeMode::LowDistinct => &GPR_LOW,
        ProbeMode::LowConsecutive => &GPR_CONSEC,
        ProbeMode::HighOddDistinct => &GPR_HI_ODD,
        ProbeMode::HighEvenDistinct => &GPR_HI_EVEN,
        ProbeMode::MidLow16Distinct => &GPR_MID,
    };
    let vec_pool = match mode {
        ProbeMode::LowDistinct => &VEC_LOW,
        ProbeMode::LowConsecutive => &VEC_CONSEC,
        ProbeMode::HighOddDistinct => &VEC_HI_ODD,
        ProbeMode::HighEvenDistinct => &VEC_HI_EVEN,
        ProbeMode::MidLow16Distinct => &VEC_MID,
    };
    let pred_pool = match mode {
        ProbeMode::LowDistinct | ProbeMode::LowConsecutive => &PRED_LOW,
        ProbeMode::HighOddDistinct | ProbeMode::HighEvenDistinct | ProbeMode::MidLow16Distinct => {
            &PRED_HI
        }
    };

    // Collect fixed registers first so non-fixed probe slots never collide with explicit fixed operands.
    let mut used_gpr_mask = 0u32;
    let mut used_vec_mask = 0u32;
    let mut used_pred_mask = 0u16;
    for op in &def.operands {
        for part in op {
            match *part {
                DeferredPart::Gpr { op_idx, .. } => {
                    if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                        used_gpr_mask |= 1u32 << gpr(p).hw();
                    }
                }
                DeferredPart::Vec { op_idx, .. } => {
                    if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                        if !is_vec(p) {
                            return None;
                        }
                        used_vec_mask |= 1u32 << vreg(p).hw();
                    }
                }
                DeferredPart::SveZ { op_idx } => {
                    if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                        if !is_sve_z(p) {
                            return None;
                        }
                        used_vec_mask |= 1u32 << zreg(p).hw();
                    }
                }
                DeferredPart::SveP { op_idx } => {
                    if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                        if !is_sve_p(p) {
                            return None;
                        }
                        used_pred_mask |= 1u16 << preg(p).hw();
                    }
                }
                DeferredPart::Lit(_) => {}
            }
        }
    }

    let mut gpr_assign: Vec<(u16, u32)> = Vec::new();
    let mut vec_assign: Vec<(u16, u32)> = Vec::new();
    let mut pred_assign: Vec<(u16, u32)> = Vec::new();
    for op in &def.operands {
        for part in op {
            match *part {
                DeferredPart::Gpr { op_idx, .. } => {
                    if o.and_then(|ol| fixed_preg_of(ol, op_idx)).is_none()
                        && !gpr_assign.iter().any(|&(k, _)| k == op_idx)
                    {
                        let hw = *gpr_pool
                            .iter()
                            .find(|&&r| (used_gpr_mask & (1u32 << r)) == 0)
                            .unwrap_or(&gpr_pool[0]);
                        used_gpr_mask |= 1u32 << hw;
                        gpr_assign.push((op_idx, hw));
                    }
                }
                DeferredPart::Vec { op_idx, .. } | DeferredPart::SveZ { op_idx } => {
                    if o.and_then(|ol| fixed_preg_of(ol, op_idx)).is_none()
                        && !vec_assign.iter().any(|&(k, _)| k == op_idx)
                    {
                        let hw = *vec_pool
                            .iter()
                            .find(|&&r| (used_vec_mask & (1u32 << r)) == 0)
                            .unwrap_or(&vec_pool[0]);
                        used_vec_mask |= 1u32 << hw;
                        vec_assign.push((op_idx, hw));
                    }
                }
                DeferredPart::SveP { op_idx } => {
                    if o.and_then(|ol| fixed_preg_of(ol, op_idx)).is_none()
                        && !pred_assign.iter().any(|&(k, _)| k == op_idx)
                    {
                        let hw = *pred_pool
                            .iter()
                            .find(|&&r| (used_pred_mask & (1u16 << r)) == 0)
                            .unwrap_or(&pred_pool[0]);
                        used_pred_mask |= 1u16 << hw;
                        pred_assign.push((op_idx, hw));
                    }
                }
                DeferredPart::Lit(_) => {}
            }
        }
    }

    let rendered: Vec<String> = def
        .operands
        .iter()
        .map(|parts| {
            let mut s = String::new();
            for part in parts {
                match *part {
                    DeferredPart::Lit(ref l) => s.push_str(l),
                    DeferredPart::Gpr { op_idx, is_w } => {
                        let hw = if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                            gpr(p).hw()
                        } else {
                            gpr_assign
                                .iter()
                                .find(|&&(k, _)| k == op_idx)
                                .map_or(gpr_pool[0], |&(_, r)| r)
                        };
                        s.push(if is_w { 'w' } else { 'x' });
                        s.push_str(&hw.to_string());
                    }
                    DeferredPart::Vec { op_idx, prefix } => {
                        let hw = if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                            vreg(p).hw()
                        } else {
                            vec_assign
                                .iter()
                                .find(|&&(k, _)| k == op_idx)
                                .map_or(vec_pool[0], |&(_, r)| r)
                        };
                        s.push(prefix);
                        s.push_str(&hw.to_string());
                    }
                    DeferredPart::SveZ { op_idx } => {
                        let hw = if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                            zreg(p).hw()
                        } else {
                            vec_assign
                                .iter()
                                .find(|&&(k, _)| k == op_idx)
                                .map_or(vec_pool[0], |&(_, r)| r)
                        };
                        s.push('z');
                        s.push_str(&hw.to_string());
                    }
                    DeferredPart::SveP { op_idx } => {
                        let hw = if let Some(p) = o.and_then(|ol| fixed_preg_of(ol, op_idx)) {
                            preg(p).hw()
                        } else {
                            pred_assign
                                .iter()
                                .find(|&&(k, _)| k == op_idx)
                                .map_or(pred_pool[0], |&(_, r)| r)
                        };
                        s.push('p');
                        s.push_str(&hw.to_string());
                    }
                }
            }
            s
        })
        .collect();
    let refs: Vec<&str> = rendered.iter().map(String::as_str).collect();
    assemble_concrete(&def.mnemonic, &refs)
}

/// Validates register-width constraints (`vreg_low16` / `v0..=v15`, even/pair,
/// SVE predicate `p0..=p7`, etc.) across `VecIndexed`, `RawVec3`, and `Deferred` steps.
pub(super) fn validate_arm64_asm_step(step: &AsmStep, o: &OpList) -> Result<(), CodegenError> {
    match step {
        AsmStep::VecIndexed(_, VArr::H4 | VArr::H8, _, _, AsmFpr::Op(op_idx), _) => {
            if !is_fixed_low16_vec(o, *op_idx) {
                return Err(CodegenError::unsupported(
                    "inline asm halfword indexed operand requires `vreg_low16` or fixed `v0..=v15`",
                ));
            }
        }
        AsmStep::RawVec3 {
            rm: AsmFpr::Op(op_idx),
            rm_low16: true,
            ..
        } => {
            if !is_fixed_low16_vec(o, *op_idx) {
                return Err(CodegenError::unsupported(
                    "inline asm indexed `.h` operand requires `vreg_low16` or fixed `v0..=v15`",
                ));
            }
        }
        AsmStep::Deferred(def) => {
            // Every non-fixed AnyReg operand must assemble cleanly for BOTH low and high
            // odd/even non-consecutive registers, guaranteeing wz-regalloc can never assign
            // a register rejected by the hardware encoding.
            for mode in [
                ProbeMode::LowDistinct,
                ProbeMode::MidLow16Distinct,
                ProbeMode::HighOddDistinct,
                ProbeMode::HighEvenDistinct,
            ] {
                if dry_run_deferred(def, Some(o), mode).is_none() {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{}` register operand requires restricted/fixed register constraint",
                        def.mnemonic
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_fixed_low16_vec(o: &OpList, op_idx: u16) -> bool {
    matches!(
        fixed_preg_of(o, op_idx),
        Some(p) if is_vec(p) && vreg(p).hw() < 16
    )
}

/// Fail-closed emission for `AsmStep::RawVec3` (never silently masks `rm >= 16` in release).
pub(crate) fn emit_raw_vec3_checked(
    base_word: u32,
    rd: VReg,
    rn: VReg,
    rm: VReg,
    rm_low16: bool,
) -> Result<A64Inst, CodegenError> {
    let rm_hw = rm.hw();
    if rm_low16 && rm_hw >= 16 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm indexed .h operand requires v0..v15, got v{rm_hw}"
        )));
    }
    let rm_bits = if rm_low16 { rm_hw & 0xF } else { rm_hw };
    Ok(A64Inst::RawWord(
        base_word | (rm_bits << 16) | (rn.hw() << 5) | rd.hw(),
    ))
}

/// Post-regalloc emission for `AsmStep::Deferred`.
pub(crate) fn emit_deferred_step<F>(
    def: &AsmDeferred,
    mut reg_of: F,
) -> Result<A64Inst, CodegenError>
where
    F: FnMut(u16) -> PReg,
{
    let mut rendered: Vec<String> = Vec::with_capacity(def.operands.len());
    for parts in &def.operands {
        let mut s = String::new();
        for part in parts {
            match *part {
                DeferredPart::Lit(ref l) => s.push_str(l),
                DeferredPart::Gpr { op_idx, is_w } => {
                    let g: Gpr = gpr(reg_of(op_idx));
                    s.push(if is_w { 'w' } else { 'x' });
                    s.push_str(&g.hw().to_string());
                }
                DeferredPart::Vec { op_idx, prefix } => {
                    let v: VReg = vreg(reg_of(op_idx));
                    s.push(prefix);
                    s.push_str(&v.hw().to_string());
                }
                DeferredPart::SveZ { op_idx } => {
                    let z = zreg(reg_of(op_idx));
                    s.push('z');
                    s.push_str(&z.hw().to_string());
                }
                DeferredPart::SveP { op_idx } => {
                    let p = preg(reg_of(op_idx));
                    s.push('p');
                    s.push_str(&p.hw().to_string());
                }
            }
        }
        rendered.push(s);
    }
    let refs: Vec<&str> = rendered.iter().map(String::as_str).collect();
    let word = assemble_concrete(&def.mnemonic, &refs).ok_or_else(|| {
        CodegenError::unsupported(&format!(
            "inline asm deferred concrete assembly failed for `{} {}`",
            def.mnemonic,
            rendered.join(", ")
        ))
    })?;
    Ok(A64Inst::RawWord(word))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::SymRef;
    use crate::{ModuleCtx, compile_module};
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, GlobalRef, Module,
        Signature, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    fn compile_fn_asm(
        params: Vec<TypeId>,
        ret: Option<TypeId>,
        asm: AsmData,
        asm_ret_ty: TypeId,
    ) -> Result<Vec<u8>, CodegenError> {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            params.clone(),
            ret.into_iter().collect(),
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("test_fn", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let res = fb.inline_asm(asm, asm_ret_ty);
            if let Some(r) = res {
                fb.ret(&[r]);
            } else {
                fb.ret(&[]);
            }
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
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
        let compiled = compile_module(&m, &ctx)?;
        Ok(compiled.functions[0].bytes.clone())
    }

    #[test]
    fn raw_vec3_low16_rejects_unconstrained_vreg_and_accepts_vreg_low16() {
        // Indexed FP16 fmla .8h requires v0..v15 for Rm: `vreg` must be rejected, `vreg_low16` accepted.
        let make = |template: &str, rm_constraint: &str| {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::V128_I64, TypeId::V128_I64, TypeId::V128_I64],
                vec![TypeId::V128_I64],
                CallingConv::AppleAapcs64,
            );
            let fid = m.define_function("fp16_idx_test", sig, None);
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
                            template: template.into(),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "vreg".into(),
                                    in_value: p0,
                                    out_ty: TypeId::V128_I64,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg".into(),
                                    value: p1,
                                },
                                AsmOperandKind::In {
                                    constraint: rm_constraint.into(),
                                    value: p2,
                                },
                            ],
                            clobbers: vec![],
                            options: AsmOptions {
                                pure_asm: true,
                                nomem: true,
                                nostack: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V128_I64,
                    )
                    .unwrap();
                fb.ret(&[out]);
            }
            verify_module(&m).unwrap();
            let fsyms = [SymRef(0)];
            let ctx = ModuleCtx {
                func_syms: &fsyms,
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
            compile_module(&m, &ctx)
        };
        assert!(
            make("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[1]", "vreg").is_err(),
            "indexed FP16 fmla .8h must reject unconstrained vreg"
        );
        assert!(
            make("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[1]", "vreg_low16").is_ok(),
            "indexed FP16 fmla .8h must accept vreg_low16"
        );
        // Indexed fcmla .8h has a full 5-bit Rm (v0..v31), so both vreg and fixed v16 work!
        assert!(
            make("fcmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[1], #90", "vreg").is_ok(),
            "indexed fcmla .8h accepts full 5-bit vreg"
        );
        assert!(
            make("fcmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[1], #90", "v16").is_ok(),
            "indexed fcmla .8h accepts v16 (bit 20 is Rm[4])"
        );
    }

    #[test]
    fn deferred_concrete_assembles_i8mm_sha3_indexed_dot_and_ld1_with_placeholders() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![
                TypeId::V128_I64,
                TypeId::V128_I64,
                TypeId::V128_I64,
                TypeId::V128_I64,
                TypeId::PTR,
            ],
            vec![TypeId::V128_I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("deferred_ops", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let p2 = fb.param(2);
            let p3 = fb.param(3);
            let ptr = fb.param(4);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: concat!(
                            "usdot ${0:v}.4s, ${1:v}.16b, ${2:v}.16b\n",
                            "sdot ${0:v}.4s, ${1:v}.16b, ${2:v}.4b[2]\n",
                            "smmla ${0:v}.4s, ${1:v}.16b, ${2:v}.16b\n",
                            "eor3 ${0:v}.16b, ${1:v}.16b, ${2:v}.16b, ${3:v}.16b\n",
                            "sqrdmlah ${0:v}.4s, ${1:v}.4s, ${2:v}.4s\n",
                            "ld1 {${0:v}.16b}, [${4}]\n",
                        )
                        .into(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".into(),
                                in_value: p0,
                                out_ty: TypeId::V128_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".into(),
                                value: p1,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".into(),
                                value: p2,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".into(),
                                value: p3,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: ptr,
                            },
                        ],
                        clobbers: vec![],
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V128_I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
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
        let compiled = compile_module(&m, &ctx).expect("deferred ARM64 inline asm should compile");
        assert!(!compiled.functions[0].bytes.is_empty());
    }

    #[test]
    fn early_clobber_ampersand_prevents_input_collision_on_arm64() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_I64],
            vec![TypeId::V128_I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("ec_clobber", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            // `p0` arrives in `v0`, while `&v0` marks `out("v0") _` early-clobber.
            // `wz-regalloc` must move `p0` out of `v0` so `add` does not read clobbered `v0`.
            let out = fb
                .inline_asm(
                    AsmData {
                        template: "movi v0.16b, #0\nadd ${0:v}.16b, v0.16b, ${1:v}.16b".into(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".into(),
                                ty: TypeId::V128_I64,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".into(),
                                value: p0,
                            },
                        ],
                        clobbers: vec!["&v0".into()],
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::V128_I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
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
        let compiled = compile_module(&m, &ctx).unwrap();
        let words: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Find the `add vD.16b, v0.16b, vM.16b` (`0x4e20_8400` mask `0xffe0_fc00` with Rn=0)
        // and verify Rm != 0!
        let add_word = words
            .iter()
            .copied()
            .find(|&w| (w & 0xffe0_fce0) == 0x4e20_8400)
            .expect("expected vector add with Rn=v0");
        let rm = (add_word >> 16) & 31;
        assert_ne!(rm, 0, "input must not alias early-clobbered v0 (word={add_word:#x})");
    }

    #[test]
    fn scratch_x16_named_label_and_sym_data_compile() {
        // Test x16 input/output bridging, named local label `.Lskip:`, and `adrp`/`add :lo12:` on static data!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let data_id = m.add_data_object(
            "MY_TABLE",
            8,
            wz_ir::DataSection::Rodata,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        );
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::AppleAapcs64);
        let fid = m.define_function("sys_and_sym", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let out = fb
                .inline_asm(
                    AsmData {
                        template: concat!(
                            "cbz x16, .Lzero\n",
                            "adrp ${0}, ${2}@PAGE\n",
                            "add ${0}, ${0}, ${2}@PAGEOFF\n",
                            "b .Ldone\n",
                            ".Lzero:\n",
                            "mov ${0}, x16\n",
                            ".Ldone:\n",
                        )
                        .into(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".into(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::In {
                                constraint: "x16".into(),
                                value: p0,
                            },
                            AsmOperandKind::Sym(GlobalRef::Data(data_id)),
                        ],
                        clobbers: vec![],
                        options: AsmOptions {
                            nostack: true,
                            ..AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[out]);
        }
        verify_module(&m).unwrap();
        let fsyms = [SymRef(0)];
        let dsyms = [SymRef(1)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
            data_syms: &dsyms,
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("x16 + named labels + sym static must compile");
        assert!(compiled.functions[0].relocs.iter().any(|r| r.kind == wz_obj::RelocKind::Arm64Page21));
        assert!(compiled.functions[0].relocs.iter().any(|r| r.kind == wz_obj::RelocKind::Arm64PageOff12));
    }

    #[test]
    fn smoke_compile_fn_asm_helper() {
        let bytes = compile_fn_asm(
            vec![],
            None,
            AsmData {
                template: "nop".into(),
                operands: vec![],
                clobbers: vec![],
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        )
        .unwrap();
        assert!(!bytes.is_empty());
    }

    #[test]
    fn pmull_and_pmull2_vreg_allocatable_encode_without_fmov() {
        let opts = AsmOptions {
            pure_asm: true,
            nomem: true,
            nostack: true,
            preserves_flags: true,
            ..AsmOptions::default()
        };
        for (tpl, want_base) in [
            ("pmull ${0:v}.1q, ${1:v}.1d, ${2:v}.1d", 0x0ee0_e000u32),
            ("pmull2 ${0:v}.1q, ${1:v}.2d, ${2:v}.2d", 0x4ee0_e000u32),
        ] {
            let bytes = compile_fn_asm(
                vec![TypeId::V128_I64, TypeId::V128_I64],
                Some(TypeId::V128_I64),
                AsmData {
                    template: tpl.into(),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "vreg".into(), ty: TypeId::V128_I64 },
                        AsmOperandKind::In { constraint: "vreg".into(), value: wz_ir::ValueId::new(0) },
                        AsmOperandKind::In { constraint: "vreg".into(), value: wz_ir::ValueId::new(1) },
                    ],
                    clobbers: vec![],
                    options: opts,
                },
                TypeId::V128_I64,
            )
            .expect(tpl);
            let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
            assert!(
                words.iter().any(|&w| (w & 0xffe0_fc00) == want_base),
                "expected encoded opcode {want_base:#x} in {words:x?}"
            );
            assert!(
                !words.iter().any(|&w| (w & 0x7fff_fc00) == 0x1e66_0000 || (w & 0x7fff_fc00) == 0x1e67_0000),
                "unexpected GPR<->FP fmov in {words:x?}"
            );
        }
    }

    #[test]
    fn macho_reference_directive_emits_zero_code_and_retains_extern_sym() {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let void_sig = Signature::new(vec![], vec![], CallingConv::AppleAapcs64);
        let ext_id = m.declare_extern_func("__dtrace_typedefs$nextest$v2", void_sig.clone());
        let fid = m.define_function("fire_probe", void_sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            fb.inline_asm(
                AsmData {
                    template: ".reference ${0}".into(),
                    operands: vec![AsmOperandKind::Sym(wz_ir::GlobalRef::Func(ext_id))],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        verify_module(&m).unwrap();
        let func_syms = [SymRef(10), SymRef(11)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 12,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect(".reference directive must compile");
        assert!(compiled.functions[0].relocs.is_empty(), "expected 0 relocs for .reference");
        assert_eq!(compiled.inline_asm_retained, vec![SymRef(10)]);
    }

    #[test]
    fn p2align_directive_pads_with_nops_and_raises_function_alignment() {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let void_sig = Signature::new(vec![], vec![], CallingConv::AppleAapcs64);
        let fid = m.define_function("aligned_dispatch", void_sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            fb.inline_asm(
                AsmData {
                    template: "nop\n.p2align 6\n.balign 4\n.align 2".into(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        verify_module(&m).unwrap();
        let func_syms = [SymRef(10)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 11,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect(".p2align 6 must compile");
        assert_eq!(compiled.functions[0].align, 64);
        assert!(
            compiled.functions[0].bytes.len() >= 68,
            "expected >= 64B aligned pad + ret, got {} bytes",
            compiled.functions[0].bytes.len()
        );
    }

    #[test]
    fn inline_asm_bl_to_external_trampoline_symbol_emits_helper_extern() {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let void_sig = Signature::new(vec![], vec![], CallingConv::AppleAapcs64);
        let fid = m.define_function("call_trampoline", void_sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            fb.inline_asm(
                AsmData {
                    template: "bl _stack_call_trampoline\nnop".into(),
                    operands: vec![],
                    clobbers: vec!["C".into()],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
        }
        verify_module(&m).unwrap();
        let func_syms = [SymRef(10)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 11,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("external bl symbol must compile");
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
