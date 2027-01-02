//! Local label resolution (`0:`..`9:` multi-def forward/backward + `.Lfoo:` named labels),
//! control-flow instruction parsing (`jmp`/`jcc`/`call`/`ret`), `AsmOperandKind::Sym` support,
//! and full x86-64 memory addressing mode parsing (SIB, RIP-relative, `fs:`/`gs:` overrides).

use rustc_hash::FxHashMap;
use wz_regalloc::{Operand, PRegSet};

use crate::CodegenError;
use crate::enc::regs::{Cc, Gpr, GprSize, Scale, Segment, SymRef, SymReloc, VecWidth};
use crate::regs::preg_gpr;
use crate::vcode::{
    AsmBinOp, AsmCfInst, AsmCfTarget, AsmInst, AsmMem, AsmMemInst, AsmOpEx, AsmPrefixes,
    AsmRegRef, AsmRepPrefix, AsmUnOp, AsmVecBinImmOp, AsmVecBinOp, AsmVecRegRef,
    AsmVecTernImmOp,
};

use super::{
    ArgSlot, apply_modifier, apply_vec_modifier, parse_int_literal, parse_placeholder,
    parse_reg_token, parse_statement, parse_vec_bin_op, parse_vec_reg_token, parse_vec_tern_op,
    split_operands, strip_asm_comments, strip_att_size_suffix,
};

/// Label table collected during Pass 1 over a single inline-asm template.
pub(super) struct LabelTable<'a> {
    /// `(item_pos, numeric_value, dense_label_id)` in ascending `item_pos` order.
    numeric_defs: Vec<(usize, u32, u32)>,
    /// Named local labels (`".Lloop"`, `"done"`, etc.) -> `dense_label_id`.
    named_defs: FxHashMap<String, u32>,
    /// Optional module context for resolving literal `sym STATIC`/`sym FUNC` names.
    mi: Option<&'a crate::isel::ModuleInfo<'a>>,
}

impl<'a> LabelTable<'a> {
    pub(super) fn resolve_sym(&self, name: &str) -> Option<SymRef> {
        self.mi
            .and_then(|mi| super::asm_late::resolve_x86_module_sym(mi, name))
    }
    /// Resolves a numeric forward/backward reference (`1f`/`1b`, case-insensitive) or a named
    /// local label relative to statement index `cur_pos`.
    pub(super) fn resolve(&self, raw: &str, cur_pos: usize) -> Option<u32> {
        let tok = raw.trim();
        if tok.is_empty() {
            return None;
        }
        if let Some((num, is_fwd)) = parse_numeric_label_ref(tok) {
            return if is_fwd {
                self.numeric_defs
                    .iter()
                    .find(|&&(pos, n, _)| n == num && pos > cur_pos)
                    .map(|&(_, _, id)| id)
            } else {
                self.numeric_defs
                    .iter()
                    .rev()
                    .find(|&&(pos, n, _)| n == num && pos < cur_pos)
                    .map(|&(_, _, id)| id)
            };
        }
        self.named_defs.get(tok).copied()
    }
}

fn parse_numeric_label_ref(tok: &str) -> Option<(u32, bool)> {
    let bytes = tok.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let last = bytes[bytes.len() - 1];
    let is_fwd = match last {
        b'f' | b'F' => true,
        b'b' | b'B' => false,
        _ => return None,
    };
    let digits = &tok[..tok.len() - 1];
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num = digits.parse::<u32>().ok()?;
    Some((num, is_fwd))
}

/// Checks if `stmt` begins with `<label>:` (numeric `0:`..`99:` or named `.Lfoo:`/`foo:`),
/// returning `(label_name, remaining_after_colon)`.
fn split_leading_label(stmt: &str) -> Option<(&str, &str)> {
    let colon = stmt.find(':')?;
    let name = &stmt[..colon];
    if name.is_empty() {
        return None;
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
    {
        return None;
    }
    let all_digits = name.bytes().all(|b| b.is_ascii_digit());
    if !all_digits {
        if name.as_bytes()[0].is_ascii_digit() {
            return None;
        }
        let lower = name.to_ascii_lowercase();
        if matches!(lower.as_str(), "cs" | "ds" | "es" | "fs" | "gs" | "ss") {
            return None;
        }
    }
    Some((name, stmt[colon + 1..].trim_start()))
}

enum Pass1Item<'a> {
    Label(u32),
    Stmt {
        raw: &'a str,
        prefixes: AsmPrefixes,
        rep: Option<AsmRepPrefix>,
    },
}

fn strip_leading_prefixes_ex<'a>(
    mut stmt: &'a str,
    prefixes: &mut AsmPrefixes,
    rep: &mut Option<AsmRepPrefix>,
) -> Result<&'a str, CodegenError> {
    loop {
        let split_at = stmt.find(char::is_whitespace).unwrap_or(stmt.len());
        let lower = stmt[..split_at].to_ascii_lowercase();
        match lower.as_str() {
            "lock" => prefixes.lock = true,
            "xacquire" => prefixes.xacquire = true,
            "xrelease" => prefixes.xrelease = true,
            "rep" | "repe" | "repz" => {
                if *rep == Some(AsmRepPrefix::Repne) {
                    return Err(CodegenError::unsupported(
                        "conflicting inline asm `rep` and `repne` prefixes",
                    ));
                }
                *rep = Some(AsmRepPrefix::Rep);
            }
            "repne" | "repnz" => {
                if *rep == Some(AsmRepPrefix::Rep) {
                    return Err(CodegenError::unsupported(
                        "conflicting inline asm `rep` and `repne` prefixes",
                    ));
                }
                *rep = Some(AsmRepPrefix::Repne);
            }
            _ => return Ok(stmt),
        }
        stmt = stmt[split_at..].trim_start();
        if stmt.is_empty() {
            return Ok(stmt);
        }
    }
}

/// `lea r32, [r32 + disp]` keeps only the low half of the sum, so 64-bit address registers give
/// the same result without an address-size prefix.
fn widen_lea_addresses(template: &str) -> String {
    template
        .split_inclusive(['\n', ';'])
        .map(|statement| {
            let written = statement.trim_start();
            let is_lea = written
                .split(char::is_whitespace)
                .next()
                .is_some_and(|mnemonic| mnemonic.eq_ignore_ascii_case("lea"));
            match written.split_once(',') {
                Some((into, address)) if is_lea && into.trim_end().ends_with(":e}") => {
                    format!("{into},{}", address.replace(":e}", ":r}"))
                }
                _ => statement.to_owned(),
            }
        })
        .collect()
}

/// Two-pass inline-asm template parser supporting local labels, control flow, `Sym` operands,
/// full memory addressing modes, and Milestone 3B extended mnemonics.
pub(super) fn parse_template_with_labels<'a>(
    template: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    m_ops: &[Operand],
    allow_evex: bool,
    allow_evex_vl: bool,
    mi: Option<&'a crate::isel::ModuleInfo<'a>>,
) -> Result<Vec<AsmInst>, CodegenError> {
    let expanded = super::asm_late::expand_inline_asm_macros(template)?;
    let cleaned = widen_lea_addresses(&strip_asm_comments(&expanded)?);
    let mut items: Vec<Pass1Item<'_>> = Vec::new();
    let mut numeric_defs: Vec<(usize, u32, u32)> = Vec::new();
    let mut named_defs: FxHashMap<String, u32> = FxHashMap::default();
    let mut next_label_id = 0u32;

    let mut pending_prefixes = AsmPrefixes::default();
    let mut pending_rep: Option<AsmRepPrefix> = None;

    for raw_line in cleaned.split('\n') {
        for raw_stmt in raw_line.split(';') {
            let mut cur = raw_stmt.trim();
            if cur.is_empty() {
                continue;
            }
            // Extract zero or more leading label definitions (`1: 2: .Lfoo: ...`).
            while let Some((lbl_name, after)) = split_leading_label(cur) {
                if !pending_prefixes.is_empty() || pending_rep.is_some() {
                    return Err(CodegenError::unsupported(
                        "dangling inline asm prefix before label definition",
                    ));
                }
                let id = next_label_id;
                next_label_id = next_label_id.checked_add(1).ok_or_else(|| {
                    CodegenError::unsupported("too many local labels in inline asm block")
                })?;
                let pos = items.len();
                if lbl_name.bytes().all(|b| b.is_ascii_digit()) {
                    let num = lbl_name.parse::<u32>().map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm numeric label `{lbl_name}` out of range"
                        ))
                    })?;
                    numeric_defs.push((pos, num, id));
                } else if named_defs.insert(lbl_name.to_owned(), id).is_some() {
                    return Err(CodegenError::unsupported(&format!(
                        "duplicate inline asm local label `{lbl_name}`"
                    )));
                }
                items.push(Pass1Item::Label(id));
                cur = after;
                if cur.is_empty() {
                    break;
                }
            }
            if cur.is_empty() {
                continue;
            }
            let after_prefix =
                strip_leading_prefixes_ex(cur, &mut pending_prefixes, &mut pending_rep)?;
            if pending_prefixes.xacquire && pending_prefixes.xrelease {
                return Err(CodegenError::unsupported(
                    "conflicting inline asm prefixes `xacquire` and `xrelease`",
                ));
            }
            if pending_rep.is_some() && !pending_prefixes.is_empty() {
                return Err(CodegenError::unsupported(
                    "cannot combine `rep*` and `lock`/HLE prefixes in inline asm",
                ));
            }
            if after_prefix.is_empty() {
                continue;
            }
            let prefixes = std::mem::take(&mut pending_prefixes);
            let rep = pending_rep.take();
            items.push(Pass1Item::Stmt {
                raw: after_prefix,
                prefixes,
                rep,
            });
        }
    }
    if !pending_prefixes.is_empty() || pending_rep.is_some() {
        return Err(CodegenError::unsupported(
            "dangling inline asm prefix without following instruction",
        ));
    }

    let labels = LabelTable {
        numeric_defs,
        named_defs,
        mi,
    };
    let mut insts = Vec::with_capacity(items.len());
    for (pos, item) in items.into_iter().enumerate() {
        match item {
            Pass1Item::Label(id) => insts.push(AsmInst::Cf(AsmCfInst::Label(id))),
            Pass1Item::Stmt { raw, prefixes, rep } => {
                if prefixes.is_empty()
                    && rep.is_none()
                    && super::asm_late::is_ignored_inline_asm_cfi_directive(raw)
                {
                    continue;
                }
                if let Some(cf) =
                    try_parse_cf_statement(raw, prefixes, rep, att_syntax, slots, &labels, pos)?
                {
                    insts.push(AsmInst::Cf(cf));
                    continue;
                }
                if let Some(ext2) = super::asm_x86_ext2::try_parse_ext2_statement(
                    raw, prefixes, rep, att_syntax, slots, &labels, pos,
                )? {
                    insts.push(AsmInst::Ext2(ext2));
                    continue;
                }
                if rep.is_some() {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `rep*` prefix on non-string instruction `{raw}`"
                    )));
                }
                if let Some(mop) = try_parse_mem_op_statement(
                    raw, prefixes, att_syntax, slots, &labels, pos,
                )? {
                    insts.push(AsmInst::MemOp(mop));
                    continue;
                }
                let parsed = parse_statement(
                    raw,
                    prefixes,
                    att_syntax,
                    slots,
                    m_ops,
                    allow_evex,
                    allow_evex_vl,
                )
                .or_else(|e| {
                    crate::isel::asm_x86_sys::try_parse_table_fallback(raw, prefixes, att_syntax)
                        .or_else(|| {
                            super::asm_late::try_parse_deferred_table(
                                raw, prefixes, att_syntax, slots, m_ops,
                            )
                        })
                        .ok_or(e)
                })?;
                insts.push(parsed);
            }
        }
    }
    Ok(insts)
}

/// Returns `true` if any lowered inline-asm instruction performs a `call`.
pub(super) fn insts_contain_call(insts: &[AsmInst]) -> bool {
    insts
        .iter()
        .any(|ai| matches!(ai, AsmInst::Cf(AsmCfInst::Call(_))))
}

/// Parses a `jcc` mnemonic alias into a [`Cc`] condition code.
pub(super) fn parse_jcc_mnemonic(mnem: &str) -> Option<Cc> {
    match mnem {
        "jo" => Some(Cc::O),
        "jno" => Some(Cc::No),
        "jb" | "jnae" | "jc" => Some(Cc::B),
        "jae" | "jnb" | "jnc" => Some(Cc::Ae),
        "je" | "jz" => Some(Cc::E),
        "jne" | "jnz" => Some(Cc::Ne),
        "jbe" | "jna" => Some(Cc::Be),
        "ja" | "jnbe" => Some(Cc::A),
        "js" => Some(Cc::S),
        "jns" => Some(Cc::Ns),
        "jp" | "jpe" => Some(Cc::P),
        "jnp" | "jpo" => Some(Cc::Np),
        "jl" | "jnge" => Some(Cc::L),
        "jge" | "jnl" => Some(Cc::Ge),
        "jle" | "jng" => Some(Cc::Le),
        "jg" | "jnle" => Some(Cc::G),
        _ => None,
    }
}

/// Parses a `cmovcc` / `setcc` condition suffix into a [`Cc`] condition code.
pub(super) fn parse_cc_suffix(s: &str) -> Option<Cc> {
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

fn split_mnemonic_rest(stmt: &str) -> (String, &str) {
    let split_at = stmt.find(char::is_whitespace).unwrap_or(stmt.len());
    (stmt[..split_at].to_ascii_lowercase(), stmt[split_at..].trim())
}

fn strip_branch_hint(raw: &str) -> &str {
    let s = raw.trim();
    let lower = s.to_ascii_lowercase();
    for hint in ["near ptr", "short", "near"] {
        if lower.starts_with(hint) {
            let after = &s[hint.len()..];
            if after.starts_with(char::is_whitespace) {
                return after.trim_start();
            }
        }
    }
    s
}

fn try_parse_cf_statement(
    stmt: &str,
    prefixes: AsmPrefixes,
    rep: Option<AsmRepPrefix>,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
) -> Result<Option<AsmCfInst>, CodegenError> {
    let (lower_mnem, rest) = split_mnemonic_rest(stmt);
    let m = lower_mnem.as_str();

    // `ret` / `retq` / `ret imm16` / `rep ret`
    if matches!(m, "ret" | "retq") {
        if !prefixes.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on `ret` in `{stmt}`"
            )));
        }
        if rest.is_empty() {
            if rep == Some(AsmRepPrefix::Repne) {
                return Err(CodegenError::unsupported(&format!(
                    "invalid `repne` prefix on `ret` in `{stmt}`"
                )));
            }
            return Ok(Some(AsmCfInst::Ret {
                imm16: None,
                rep: rep.is_some(),
            }));
        }
        if rep.is_some() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `rep` prefix not allowed on `ret imm16` in `{stmt}`"
            )));
        }
        let ops = split_operands(rest);
        if ops.len() != 1 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `ret` expects 0 or 1 operand in `{stmt}`"
            )));
        }
        let op = parse_operand_ex(ops[0], att_syntax, slots, labels, cur_pos)?;
        let AsmOpEx::Imm(v) = op else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `ret` operand must be imm16 in `{stmt}`"
            )));
        };
        let imm16 = u16::try_from(v).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm `ret` immediate out of u16: `{stmt}`"))
        })?;
        return Ok(Some(AsmCfInst::Ret {
            imm16: Some(imm16),
            rep: false,
        }));
    }

    // Conditional jumps `jcc <label>`
    if let Some(cc) = parse_jcc_mnemonic(m) {
        if !prefixes.is_empty() || rep.is_some() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on conditional jump `{stmt}`"
            )));
        }
        let ops = split_operands(rest);
        if ops.len() != 1 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `{m}` expects 1 label operand in `{stmt}`"
            )));
        }
        let tgt = strip_branch_hint(ops[0]);
        let label_id = labels.resolve(tgt, cur_pos).ok_or_else(|| {
            CodegenError::unsupported(&format!(
                "inline asm unresolved branch target `{tgt}` in `{stmt}`"
            ))
        })?;
        return Ok(Some(AsmCfInst::Jcc { cc, label_id }));
    }

    // `jmp` / `jmpq` and `call` / `callq`
    let is_call = match m {
        "jmp" | "jmpq" => false,
        "call" | "callq" => true,
        _ => return Ok(None),
    };
    if !prefixes.is_empty() || rep.is_some() {
        return Err(CodegenError::unsupported(&format!(
            "inline asm prefix on `{m}` in `{stmt}`"
        )));
    }
    let ops = split_operands(rest);
    if ops.len() != 1 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{m}` expects 1 target operand in `{stmt}`"
        )));
    }
    let target = parse_cf_target(ops[0], att_syntax, slots, labels, cur_pos, stmt)?;
    Ok(Some(if is_call {
        AsmCfInst::Call(target)
    } else {
        AsmCfInst::Jmp(target)
    }))
}

fn parse_sym_placeholder(
    raw: &str,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
) -> Option<(SymRef, SymReloc)> {
    let s = raw.trim();
    let (base, reloc) = if let Some(b) = s
        .strip_suffix("@GOTPCREL")
        .or_else(|| s.strip_suffix("@gotpcrel"))
    {
        (b.trim(), SymReloc::GotPcRel)
    } else if let Some(b) = s.strip_suffix("@PLT").or_else(|| s.strip_suffix("@plt")) {
        (b.trim(), SymReloc::Call)
    } else {
        (s, SymReloc::PcRel)
    };
    if let Some((idx, modifier)) = parse_placeholder(base) {
        if modifier.is_some() {
            return None;
        }
        return match slots.get(idx).copied() {
            Some(ArgSlot::Sym(sym)) => Some((sym, reloc)),
            _ => None,
        };
    }
    labels.resolve_sym(base).map(|sym| (sym, reloc))
}

fn parse_cf_target(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
    stmt: &str,
) -> Result<AsmCfTarget, CodegenError> {
    let s = strip_branch_hint(raw);

    // AT&T indirect target `*reg` or `*mem`.
    if att_syntax && let Some(ind) = s.strip_prefix('*') {
        let ind = ind.trim();
        if let Some(mem) = parse_mem_ex(ind, true, slots, labels, cur_pos)? {
            return Ok(AsmCfTarget::Mem(mem));
        }
        let (reg, sz) = parse_reg_token(ind, true, slots)?;
        if sz != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm indirect branch requires 64-bit GPR in `{stmt}`"
            )));
        }
        return Ok(AsmCfTarget::Reg(reg));
    }

    // Local label (`1f`, `1b`, `.Lfoo`, `foo`) takes precedence over global symbols.
    if let Some(label_id) = labels.resolve(s, cur_pos) {
        return Ok(AsmCfTarget::Label(label_id));
    }

    // Direct symbol placeholder `{sym}`, `{sym}@PLT`, or literal module symbol name.
    if let Some((sym, reloc)) = parse_sym_placeholder(s, slots, labels) {
        if reloc == SymReloc::GotPcRel {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `@GOTPCREL` requires RIP-relative memory syntax in `{stmt}`"
            )));
        }
        return Ok(AsmCfTarget::Sym(sym));
    }

    // Indirect memory operand `[mem]` / `disp(%reg)`.
    if let Some(mem) = parse_mem_ex(s, att_syntax, slots, labels, cur_pos)? {
        if let Some(sz) = mem.size()
            && sz != GprSize::B64
        {
            return Err(CodegenError::unsupported(&format!(
                "inline asm indirect branch memory operand must be qword in `{stmt}`"
            )));
        }
        return Ok(AsmCfTarget::Mem(mem));
    }

    // Indirect register operand (`jmp rax`, `call {0}`).
    if let Ok((reg, sz)) = parse_reg_token(s, att_syntax, slots) {
        if sz != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm indirect branch requires 64-bit GPR in `{stmt}`"
            )));
        }
        return Ok(AsmCfTarget::Reg(reg));
    }

    Err(CodegenError::unsupported(&format!(
        "inline asm branch/call target `{raw}` in `{stmt}`"
    )))
}

// =============================================================================
// Extended Memory Addressing Parser (SIB, RIP-relative, `fs:`/`gs:`)
// =============================================================================

fn strip_intel_size_prefix(s: &str) -> (&str, Option<GprSize>, bool) {
    let lower = s.to_ascii_lowercase();
    for (prefix, sz) in [
        ("xmmword ptr", None),
        ("ymmword ptr", None),
        ("zmmword ptr", None),
        ("oword ptr", None),
        ("tbyte ptr", None),
        ("qword ptr", Some(GprSize::B64)),
        ("dword ptr", Some(GprSize::B32)),
        ("word ptr", Some(GprSize::B16)),
        ("byte ptr", Some(GprSize::B8)),
    ] {
        if lower.starts_with(prefix) {
            let after = &s[prefix.len()..];
            if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                return (after.trim(), sz, true);
            }
        }
    }
    (s, None, false)
}

fn strip_seg_prefix(s: &str, att_syntax: bool) -> (&str, Option<Segment>) {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    if att_syntax {
        for (pfx, seg) in [
            ("%%fs:", Segment::Fs),
            ("%fs:", Segment::Fs),
            ("fs:", Segment::Fs),
            ("%%gs:", Segment::Gs),
            ("%gs:", Segment::Gs),
            ("gs:", Segment::Gs),
        ] {
            if lower.starts_with(pfx) {
                return (t[pfx.len()..].trim_start(), Some(seg));
            }
        }
    } else {
        for (pfx, seg) in [("fs:", Segment::Fs), ("gs:", Segment::Gs)] {
            if lower.starts_with(pfx) {
                return (t[pfx.len()..].trim_start(), Some(seg));
            }
        }
    }
    (t, None)
}

fn parse_const_or_int(tok: &str, slots: &[ArgSlot]) -> Result<i64, CodegenError> {
    let t = tok.trim();
    if let Some((idx, modifier)) = parse_placeholder(t) {
        if modifier.is_some() {
            return Err(CodegenError::unsupported(&format!(
                "unexpected modifier on inline asm constant `{tok}`"
            )));
        }
        return match slots.get(idx) {
            Some(ArgSlot::Const(v)) => i64::try_from(*v).map_err(|_| {
                CodegenError::unsupported("inline asm constant operand out of i64 range")
            }),
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm expected constant operand `{tok}`"
            ))),
        };
    }
    parse_int_literal(t)
}

fn split_signed_terms(expr: &str) -> Vec<(i64, &str)> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut sign = 1i64;
    for (idx, ch) in expr.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '+' | '-' if depth == 0 => {
                let piece = expr[start..idx].trim();
                if !piece.is_empty() {
                    out.push((sign, piece));
                    sign = if ch == '+' { 1 } else { -1 };
                } else if ch == '-' {
                    sign = -sign;
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = expr[start..].trim();
    if !tail.is_empty() {
        out.push((sign, tail));
    }
    out
}

fn parse_scale_value(tok: &str, slots: &[ArgSlot]) -> Result<Scale, CodegenError> {
    let v = parse_const_or_int(tok, slots)?;
    let b = u8::try_from(v).ok().and_then(Scale::from_bytes);
    b.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm SIB scale `{tok}` must be 1, 2, 4, or 8"))
    })
}

fn normalize_sib(
    base: Option<AsmRegRef>,
    index: Option<(AsmRegRef, Scale)>,
    disp: i32,
    seg: Option<Segment>,
    addr32: bool,
    size: Option<GprSize>,
    raw: &str,
) -> Result<AsmMem, CodegenError> {
    match (base, index) {
        (Some(b), None) => Ok(AsmMem::Base {
            base: b,
            disp,
            seg,
            addr32,
            size,
        }),
        (Some(b), Some((idx, scale))) => {
            let (b, idx) = if idx == AsmRegRef::Fixed(Gpr::Rsp)
                && scale == Scale::S1
                && b != AsmRegRef::Fixed(Gpr::Rsp)
            {
                (idx, b)
            } else {
                (b, idx)
            };
            if idx == AsmRegRef::Fixed(Gpr::Rsp) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm SIB index cannot be `rsp` in `{raw}`"
                )));
            }
            Ok(AsmMem::BaseIndex {
                base: b,
                index: idx,
                scale,
                disp,
                seg,
                addr32,
                size,
            })
        }
        (None, Some((idx, scale))) => {
            if idx == AsmRegRef::Fixed(Gpr::Rsp) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm SIB index cannot be `rsp` in `{raw}`"
                )));
            }
            Ok(AsmMem::IndexDisp {
                index: idx,
                scale,
                disp,
                seg,
                addr32,
                size,
            })
        }
        (None, None) => {
            if let Some(seg) = seg {
                Ok(AsmMem::SegAbs { seg, disp, size })
            } else {
                Err(CodegenError::unsupported(&format!(
                    "inline asm memory operand requires base, index, RIP, or segment in `{raw}`"
                )))
            }
        }
    }
}

/// Parses an Intel or AT&T memory operand with full SIB, RIP-relative, and `fs:`/`gs:` support.
/// Returns `Ok(None)` when `raw` is not syntactically a memory operand.
pub(super) fn parse_mem_ex(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
) -> Result<Option<AsmMem>, CodegenError> {
    let s = raw.trim();
    if !att_syntax {
        let (after_sz, size_hint, has_ptr) = strip_intel_size_prefix(s);
        let (after_seg, outer_seg) = strip_seg_prefix(after_sz, false);
        if after_seg.ends_with(']')
            && let Some(lbracket) = after_seg.find('[')
        {
            let outer_disp = after_seg[..lbracket].trim();
            let inner = after_seg[lbracket + 1..after_seg.len() - 1].trim();
            let (inner, inner_seg) = strip_seg_prefix(inner, false);
            if outer_seg.is_some() && inner_seg.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "duplicate segment override in `{raw}`"
                )));
            }
            let seg = outer_seg.or(inner_seg);
            return parse_intel_mem_expr(
                (outer_disp, inner), seg, size_hint, slots, labels, cur_pos, raw,
            )
            .map(Some);
        }
        if let Some(seg) = outer_seg {
            let v = parse_const_or_int(after_seg, slots)?;
            let disp = i32::try_from(v).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
            return Ok(Some(AsmMem::SegAbs {
                seg,
                disp,
                size: size_hint,
            }));
        }
        if has_ptr {
            return Err(CodegenError::unsupported(&format!(
                "inline asm expected `[...]` after size qualifier in `{raw}`"
            )));
        }
        return Ok(None);
    }

    // AT&T syntax
    let (after_seg, seg) = strip_seg_prefix(s, true);
    if after_seg.ends_with(')')
        && let Some(lparen) = after_seg.find('(')
    {
        let disp_part = after_seg[..lparen].trim();
        let paren_inner = after_seg[lparen + 1..after_seg.len() - 1].trim();
        let parts = split_paren_parts(paren_inner);
        if parts.is_empty() || parts.len() > 3 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm invalid AT&T memory operand `{raw}`"
            )));
        }
        // RIP-relative: `sym(%rip)`, `sym+16(%rip)`, `sym@GOTPCREL(%rip)`, `1f(%rip)`.
        if parts.len() == 1 {
            let p0 = parts[0]
                .strip_prefix("%%")
                .or_else(|| parts[0].strip_prefix('%'))
                .unwrap_or(parts[0]);
            if p0.eq_ignore_ascii_case("rip") {
                if seg.is_some() {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm segment override invalid with `(%rip)` in `{raw}`"
                    )));
                }
                return parse_rip_expr("", disp_part, None, slots, labels, cur_pos, raw).map(Some);
            }
        }

        let disp = if disp_part.is_empty() {
            0i32
        } else {
            let v = parse_const_or_int(disp_part, slots)?;
            i32::try_from(v).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?
        };
        let mut addr_sz: Option<GprSize> = None;
        let base_opt = if parts[0].is_empty() {
            None
        } else {
            let (b, sz) = parse_reg_token(parts[0], true, slots)?;
            if !matches!(sz, GprSize::B64 | GprSize::B32) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm invalid memory base register width `{raw}`"
                )));
            }
            addr_sz = Some(sz);
            Some(b)
        };
        let index_opt = if parts.len() >= 2 && !parts[1].is_empty() {
            let (idx, sz) = parse_reg_token(parts[1], true, slots)?;
            if !matches!(sz, GprSize::B64 | GprSize::B32) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm invalid SIB index register width `{raw}`"
                )));
            }
            if let Some(prev) = addr_sz
                && prev != sz
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm mixed 32/64-bit memory address registers `{raw}`"
                )));
            }
            addr_sz = Some(sz);
            let scale = if parts.len() == 3 && !parts[2].is_empty() {
                parse_scale_value(parts[2], slots)?
            } else {
                Scale::S1
            };
            Some((idx, scale))
        } else {
            if parts.len() == 3 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm SIB scale without index register in `{raw}`"
                )));
            }
            None
        };
        return normalize_sib(
            base_opt,
            index_opt,
            disp,
            seg,
            addr_sz == Some(GprSize::B32),
            None,
            raw,
        )
        .map(Some);
    }

    // AT&T segment-absolute without parens: `%fs:0x28`, `%gs:0x30`, `%%gs:0x60`.
    if let Some(seg) = seg {
        let v = parse_const_or_int(after_seg, slots)?;
        let disp = i32::try_from(v).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
        })?;
        return Ok(Some(AsmMem::SegAbs {
            seg,
            disp,
            size: None,
        }));
    }

    Ok(None)
}

fn split_paren_parts(inner: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(inner[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    parts
}

fn parse_rip_expr(
    outer_disp: &str,
    expr: &str,
    size: Option<GprSize>,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
    raw: &str,
) -> Result<AsmMem, CodegenError> {
    let mut terms = split_signed_terms(outer_disp);
    if !outer_disp.is_empty() && terms.is_empty() {
        return Err(CodegenError::unsupported(&format!(
            "invalid inline asm memory prefix in `{raw}`"
        )));
    }
    terms.extend(split_signed_terms(expr));
    let mut sym_ref: Option<(SymRef, SymReloc)> = None;
    let mut lbl_ref: Option<u32> = None;
    let mut addend = 0i64;
    for (sign, term) in terms {
        if term.eq_ignore_ascii_case("rip") {
            continue;
        }
        if let Some(lid) = labels.resolve(term, cur_pos) {
            if sign != 1 || sym_ref.is_some() || lbl_ref.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "invalid RIP-relative label expression `{raw}`"
                )));
            }
            lbl_ref = Some(lid);
        } else if let Some((sym, reloc)) = parse_sym_placeholder(term, slots, labels) {
            if sign != 1 || sym_ref.is_some() || lbl_ref.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "invalid RIP-relative symbol expression `{raw}`"
                )));
            }
            let eff_reloc = if reloc == SymReloc::GotPcRel {
                SymReloc::GotPcRel
            } else {
                SymReloc::PcRel
            };
            sym_ref = Some((sym, eff_reloc));
        } else {
            let v = parse_const_or_int(term, slots)?;
            let delta = v.checked_mul(sign).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm RIP addend overflow `{raw}`"))
            })?;
            addend = addend.checked_add(delta).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm RIP addend overflow `{raw}`"))
            })?;
        }
    }
    if let Some((sym, reloc)) = sym_ref {
        if reloc == SymReloc::GotPcRel && addend != 0 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm `@GOTPCREL` cannot take non-zero addend in `{raw}`"
            )));
        }
        return Ok(AsmMem::RipSym {
            sym,
            reloc,
            addend,
            size,
        });
    }
    if let Some(label_id) = lbl_ref {
        let add32 = i32::try_from(addend).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm RIP label addend overflow `{raw}`"))
        })?;
        return Ok(AsmMem::RipLabel {
            label_id,
            addend: add32,
            size,
        });
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm RIP-relative expression requires symbol or local label in `{raw}`"
    )))
}

fn parse_intel_mem_expr(
    (outer_disp, inner): (&str, &str),
    seg: Option<Segment>,
    size: Option<GprSize>,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
    raw: &str,
) -> Result<AsmMem, CodegenError> {
    let terms = split_signed_terms(inner);
    if terms.is_empty() {
        return Err(CodegenError::unsupported(&format!(
            "empty inline asm memory operand `{raw}`"
        )));
    }
    if terms
        .iter()
        .any(|&(sign, t)| sign == 1 && t.eq_ignore_ascii_case("rip"))
    {
        if seg.is_some() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm segment override invalid with RIP-relative operand `{raw}`"
            )));
        }
        return parse_rip_expr(outer_disp, inner, size, slots, labels, cur_pos, raw);
    }

    let mut base: Option<AsmRegRef> = None;
    let mut index: Option<(AsmRegRef, Scale)> = None;
    let mut addr_sz: Option<GprSize> = None;
    let mut disp = 0i64;
    if !outer_disp.is_empty() {
        let outer_terms = split_signed_terms(outer_disp);
        if outer_terms.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "invalid inline asm memory displacement prefix in `{raw}`"
            )));
        }
        for (sign, term) in outer_terms {
            let v = parse_const_or_int(term, slots)?;
            let delta = v.checked_mul(sign).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
            disp = disp.checked_add(delta).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
        }
    }
    for (sign, term) in terms {
        if let Some((lhs, rhs)) = split_mul_outside_braces(term) {
            if sign != 1 || index.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "invalid SIB scaled index in `{raw}`"
                )));
            }
            let (reg, sz, scale) = if let Ok((r, sz)) = parse_reg_token(lhs, false, slots) {
                (r, sz, parse_scale_value(rhs, slots)?)
            } else {
                let sc = parse_scale_value(lhs, slots)?;
                let (r, sz) = parse_reg_token(rhs, false, slots)?;
                (r, sz, sc)
            };
            if !matches!(sz, GprSize::B64 | GprSize::B32) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm invalid SIB index register width `{raw}`"
                )));
            }
            if let Some(prev) = addr_sz
                && prev != sz
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm mixed 32/64-bit memory address registers `{raw}`"
                )));
            }
            addr_sz = Some(sz);
            index = Some((reg, scale));
        } else if let Ok((r, sz)) = parse_reg_token(term, false, slots) {
            if sign != 1 || !matches!(sz, GprSize::B64 | GprSize::B32) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm invalid memory register term `{term}` in `{raw}`"
                )));
            }
            if let Some(prev) = addr_sz
                && prev != sz
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm mixed 32/64-bit memory address registers `{raw}`"
                )));
            }
            addr_sz = Some(sz);
            if base.is_none() {
                base = Some(r);
            } else if index.is_none() {
                index = Some((r, Scale::S1));
            } else {
                return Err(CodegenError::unsupported(&format!(
                    "too many registers in memory operand `{raw}`"
                )));
            }
        } else {
            let v = parse_const_or_int(term, slots)?;
            let delta = v.checked_mul(sign).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
            disp = disp.checked_add(delta).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
        }
    }
    let disp32 = i32::try_from(disp).map_err(|_| {
        CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
    })?;
    normalize_sib(
        base,
        index,
        disp32,
        seg,
        addr_sz == Some(GprSize::B32),
        size,
        raw,
    )
}

/// Parses a base+disp Intel memory operand (`[base]`, `[base + disp]`, `disp[base]`,
/// or `disp[base + disp2]`) for the core `asm.rs` operand parser.
pub(super) fn parse_intel_mem_base_disp(
    raw: &str,
    slots: &[ArgSlot],
) -> Result<(AsmRegRef, i32), CodegenError> {
    let Some(body) = raw.strip_suffix(']') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm operand `{raw}`"
        )));
    };
    let Some(lbracket) = body.find('[') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm operand `{raw}`"
        )));
    };
    let outer_disp = body[..lbracket].trim();
    let inner = body[lbracket + 1..].trim();
    let terms = split_signed_terms(inner);
    if terms.is_empty() {
        return Err(CodegenError::unsupported(&format!(
            "empty inline asm memory operand `{raw}`"
        )));
    }
    let mut disp = 0i64;
    if !outer_disp.is_empty() {
        let outer_terms = split_signed_terms(outer_disp);
        if outer_terms.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "invalid inline asm memory displacement prefix in `{raw}`"
            )));
        }
        for (sign, term) in outer_terms {
            let v = parse_const_or_int(term, slots)?;
            let delta = v.checked_mul(sign).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
            disp = disp.checked_add(delta).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
        }
    }
    let mut base: Option<AsmRegRef> = None;
    for (sign, term) in terms {
        if let Ok((r, sz)) = parse_reg_token(term, false, slots) {
            if sign != 1 || sz != GprSize::B64 || base.is_some() {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm non-64-bit or multi-register memory operand `{raw}`"
                )));
            }
            base = Some(r);
        } else {
            let v = parse_const_or_int(term, slots)?;
            let delta = v.checked_mul(sign).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
            disp = disp.checked_add(delta).ok_or_else(|| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?;
        }
    }
    let base = base.ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm memory operand `{raw}`"))
    })?;
    let disp32 = i32::try_from(disp).map_err(|_| {
        CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
    })?;
    Ok((base, disp32))
}

fn split_mul_outside_braces(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '*' if depth == 0 => return Some((s[..idx].trim(), s[idx + 1..].trim())),
            _ => {}
        }
    }
    None
}

/// Parses an operand with full [`AsmMem`] support (SIB, RIP-relative, `fs:`/`gs:` overrides).
pub(super) fn parse_operand_ex(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
) -> Result<AsmOpEx, CodegenError> {
    let s = raw.trim();
    if let Some(mem) = parse_mem_ex(s, att_syntax, slots, labels, cur_pos)? {
        return Ok(AsmOpEx::Mem(mem));
    }
    if let Some(after_dollar) = s.strip_prefix("$$").or_else(|| s.strip_prefix('$'))
        && !after_dollar.starts_with('{')
    {
        return Ok(AsmOpEx::Imm(parse_int_literal(after_dollar)?));
    }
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
            } => Ok(AsmOpEx::Reg {
                reg: AsmRegRef::Op(op_idx),
                size: apply_modifier(default_size, modifier)?,
            }),
            ArgSlot::Const(v) => {
                let v64 = i64::try_from(v).map_err(|_| {
                    CodegenError::unsupported("inline asm constant operand out of i64 range")
                })?;
                Ok(AsmOpEx::Imm(v64))
            }
            ArgSlot::Vec {
                op_idx,
                default_width,
            } => Ok(AsmOpEx::VecReg {
                reg: AsmVecRegRef::Op(op_idx),
                width: apply_vec_modifier(default_width, modifier)?,
            }),
            ArgSlot::Sym(_) | ArgSlot::FixedKReg(_) => Err(CodegenError::unsupported(
                "inline asm symbol/opmask operand requires specialized instruction form",
            )),
        };
    }
    if let Ok((reg, size)) = parse_reg_token(s, att_syntax, slots) {
        return Ok(AsmOpEx::Reg { reg, size });
    }
    if let Some((reg, width)) = parse_vec_reg_token(s, att_syntax) {
        return Ok(AsmOpEx::VecReg { reg, width });
    }
    if !att_syntax
        && let Ok(v) = parse_int_literal(s)
    {
        return Ok(AsmOpEx::Imm(v));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm operand `{raw}`"
    )))
}

// =============================================================================
// Core Scalar/Vector Instruction Extended-Memory Dispatch (`AsmInst::MemOp`)
// =============================================================================

fn try_parse_mem_op_statement(
    stmt: &str,
    prefixes: AsmPrefixes,
    att_syntax: bool,
    slots: &[ArgSlot],
    labels: &LabelTable<'_>,
    cur_pos: usize,
) -> Result<Option<AsmMemInst>, CodegenError> {
    let (lower_mnem, rest) = split_mnemonic_rest(stmt);
    if rest.is_empty() || matches!(lower_mnem.as_str(), "{evex}" | "{vex}") {
        return Ok(None);
    }
    let (mnem, att_size) = if att_syntax {
        strip_att_size_suffix(&lower_mnem)
    } else {
        (lower_mnem.as_str(), None)
    };
    let raw_ops = split_operands(rest);

    match raw_ops.len() {
        1 => {
            let un_op = match mnem {
                "inc" => AsmUnOp::Inc,
                "dec" => AsmUnOp::Dec,
                "neg" => AsmUnOp::Neg,
                "not" => AsmUnOp::Not,
                "push" => AsmUnOp::Push,
                "pop" => AsmUnOp::Pop,
                "div" => AsmUnOp::Div,
                "idiv" => AsmUnOp::Idiv,
                "mul" => AsmUnOp::Mul,
                "imul" => AsmUnOp::Imul,
                _ => return Ok(None),
            };
            let Some(mem) = parse_mem_ex(raw_ops[0], att_syntax, slots, labels, cur_pos)? else {
                return Ok(None);
            };
            // Only intercept if extended memory OR `push`/`pop` with memory operand.
            if !mem.is_extended() && !matches!(un_op, AsmUnOp::Push | AsmUnOp::Pop) {
                return Ok(None);
            }
            let size = att_size.or(mem.size()).unwrap_or(GprSize::B64);
            if matches!(un_op, AsmUnOp::Push | AsmUnOp::Pop) && size != GprSize::B64 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm non-64-bit `{mnem}` memory operand in `{stmt}`"
                )));
            }
            if !prefixes.is_empty() {
                let lockable =
                    matches!(un_op, AsmUnOp::Inc | AsmUnOp::Dec | AsmUnOp::Neg | AsmUnOp::Not);
                if !lockable || !prefixes.lock {
                    return Err(CodegenError::unsupported(&format!(
                        "invalid inline asm prefix on unary instruction `{stmt}`"
                    )));
                }
            }
            Ok(Some(AsmMemInst::Unary {
                op: un_op,
                prefixes,
                size,
                dst: mem,
            }))
        }
        2 => {
            let (dst_s, src_s) = if att_syntax {
                (raw_ops[1], raw_ops[0])
            } else {
                (raw_ops[0], raw_ops[1])
            };
            let Ok(dst) = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos) else {
                return Ok(None);
            };
            let Ok(src) = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos) else {
                return Ok(None);
            };
            let has_ext_mem = matches!(dst, AsmOpEx::Mem(m) if m.is_extended())
                || matches!(src, AsmOpEx::Mem(m) if m.is_extended());

            if let Some(vop) = parse_vec_bin_op(mnem) {
                if !has_ext_mem {
                    return Ok(None);
                }
                if !prefixes.is_empty() {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm prefix on vector instruction `{stmt}`"
                    )));
                }
                let is_move = matches!(
                    vop,
                    AsmVecBinOp::Movdqa
                        | AsmVecBinOp::Movdqu
                        | AsmVecBinOp::Movaps
                        | AsmVecBinOp::Movups
                        | AsmVecBinOp::Movsd
                        | AsmVecBinOp::Movss
                        | AsmVecBinOp::Vmovdqa
                        | AsmVecBinOp::Vmovdqu
                        | AsmVecBinOp::Vmovaps
                        | AsmVecBinOp::Vmovups
                );
                let is_vex = matches!(
                    vop,
                    AsmVecBinOp::Vmovdqa
                        | AsmVecBinOp::Vmovdqu
                        | AsmVecBinOp::Vmovaps
                        | AsmVecBinOp::Vmovups
                        | AsmVecBinOp::Vcvtps2dq
                );
                let width = match (dst, src) {
                    (AsmOpEx::VecReg { width: w, .. }, AsmOpEx::Mem(_)) => w,
                    (AsmOpEx::Mem(_), AsmOpEx::VecReg { width: w, .. }) if is_move => w,
                    _ => return Ok(None),
                };
                if width == VecWidth::V512 || (!is_vex && width != VecWidth::V128) {
                    return Ok(None);
                }
                return Ok(Some(AsmMemInst::VecBinary {
                    op: vop,
                    width,
                    dst,
                    src,
                }));
            }

            let Some(bin_op) = (match mnem {
                "mov" => Some(AsmBinOp::Mov),
                "xor" => Some(AsmBinOp::Xor),
                "add" => Some(AsmBinOp::Add),
                "sub" => Some(AsmBinOp::Sub),
                "and" => Some(AsmBinOp::And),
                "or" => Some(AsmBinOp::Or),
                "shl" | "sal" => Some(AsmBinOp::Shl),
                "shr" => Some(AsmBinOp::Shr),
                "sar" => Some(AsmBinOp::Sar),
                "rol" => Some(AsmBinOp::Rol),
                "ror" => Some(AsmBinOp::Ror),
                "popcnt" => Some(AsmBinOp::Popcnt),
                "lzcnt" => Some(AsmBinOp::Lzcnt),
                "tzcnt" => Some(AsmBinOp::Tzcnt),
                "bsf" => Some(AsmBinOp::Bsf),
                "bsr" => Some(AsmBinOp::Bsr),
                "bts" => Some(AsmBinOp::Bts),
                "btr" => Some(AsmBinOp::Btr),
                "btc" => Some(AsmBinOp::Btc),
                "xchg" => Some(AsmBinOp::Xchg),
                "xadd" => Some(AsmBinOp::Xadd),
                "cmpxchg" => Some(AsmBinOp::Cmpxchg),
                "cmp" => Some(AsmBinOp::Cmp),
                "test" => Some(AsmBinOp::Test),
                "imul" => Some(AsmBinOp::Imul),
                "lea" => Some(AsmBinOp::Lea),
                _ => None,
            }) else {
                return Ok(None);
            };
            let is_shift = matches!(
                bin_op,
                AsmBinOp::Shl
                    | AsmBinOp::Shr
                    | AsmBinOp::Sar
                    | AsmBinOp::Rol
                    | AsmBinOp::Ror
            );
            let is_new_mem_form = (is_shift || bin_op == AsmBinOp::Test) && dst.is_mem();
            if !has_ext_mem && !is_new_mem_form {
                return Ok(None);
            }
            validate_memop_binary_prefixes(bin_op, dst, src, prefixes, stmt)?;
            let size = att_size
                .or_else(|| dst.gpr_size())
                .or_else(|| if is_shift { None } else { src.gpr_size() })
                .unwrap_or(GprSize::B64);
            Ok(Some(AsmMemInst::Binary {
                op: bin_op,
                prefixes,
                size,
                dst,
                src,
            }))
        }
        3 => {
            if !prefixes.is_empty() {
                return Ok(None);
            }
            if mnem == "imul" {
                let (dst_s, src_s, imm_s) = if att_syntax {
                    (raw_ops[2], raw_ops[1], raw_ops[0])
                } else {
                    (raw_ops[0], raw_ops[1], raw_ops[2])
                };
                let dst = parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos)?;
                let src = parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos)?;
                let imm = parse_operand_ex(imm_s, att_syntax, slots, labels, cur_pos)?;
                if let (
                    AsmOpEx::Reg {
                        reg: d,
                        size: d_sz,
                    },
                    AsmOpEx::Mem(m),
                    AsmOpEx::Imm(v),
                ) = (dst, src, imm)
                {
                    let imm32 = i32::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm imul immediate out of i32: `{stmt}`"
                        ))
                    })?;
                    return Ok(Some(AsmMemInst::Imul3 {
                        size: att_size.unwrap_or(d_sz),
                        dst: d,
                        src: m,
                        imm: imm32,
                    }));
                }
                return Ok(None);
            }
            if let Some(imm_op) = match mnem {
                "pclmulqdq" => Some(AsmVecBinImmOp::Pclmulqdq),
                "sha1rnds4" => Some(AsmVecBinImmOp::Sha1rnds4),
                "cmpps" => Some(AsmVecBinImmOp::Cmpps),
                _ => None,
            } {
                let (dst_s, src_s, imm_s) = if att_syntax {
                    (raw_ops[2], raw_ops[1], raw_ops[0])
                } else {
                    (raw_ops[0], raw_ops[1], raw_ops[2])
                };
                if let (
                    Ok(AsmOpEx::VecReg {
                        reg: dst_r,
                        width: VecWidth::V128,
                    }),
                    Ok(AsmOpEx::Mem(m)),
                    Ok(AsmOpEx::Imm(v)),
                ) = (
                    parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos),
                    parse_operand_ex(src_s, att_syntax, slots, labels, cur_pos),
                    parse_operand_ex(imm_s, att_syntax, slots, labels, cur_pos),
                ) && m.is_extended()
                {
                    let imm8 = u8::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm `{mnem}` imm8 out of range in `{stmt}`"
                        ))
                    })?;
                    return Ok(Some(AsmMemInst::VecBinaryImm {
                        op: imm_op,
                        width: VecWidth::V128,
                        dst: dst_r,
                        src: m,
                        imm: imm8,
                    }));
                }
                return Ok(None);
            }
            if let Some(vop) = parse_vec_tern_op(mnem) {
                let (dst_s, src1_s, src2_s) = if att_syntax {
                    (raw_ops[2], raw_ops[1], raw_ops[0])
                } else {
                    (raw_ops[0], raw_ops[1], raw_ops[2])
                };
                if let (
                    Ok(AsmOpEx::VecReg {
                        reg: d,
                        width: dw,
                    }),
                    Ok(AsmOpEx::VecReg {
                        reg: s1,
                        width: s1w,
                    }),
                    Ok(AsmOpEx::Mem(m)),
                ) = (
                    parse_operand_ex(dst_s, att_syntax, slots, labels, cur_pos),
                    parse_operand_ex(src1_s, att_syntax, slots, labels, cur_pos),
                    parse_operand_ex(src2_s, att_syntax, slots, labels, cur_pos),
                ) && m.is_extended()
                    && dw == s1w
                {
                    return Ok(Some(AsmMemInst::VecTernary {
                        op: vop,
                        width: dw,
                        dst: d,
                        src1: s1,
                        src2: m,
                    }));
                }
            }
            Ok(None)
        }
        4 => {
            if !prefixes.is_empty() || mnem != "vpclmulqdq" {
                return Ok(None);
            }
            let (d_s, s1_s, s2_s, imm_s) = if att_syntax {
                (raw_ops[3], raw_ops[2], raw_ops[1], raw_ops[0])
            } else {
                (raw_ops[0], raw_ops[1], raw_ops[2], raw_ops[3])
            };
            if let (
                Ok(AsmOpEx::VecReg {
                    reg: d,
                    width: dw,
                }),
                Ok(AsmOpEx::VecReg {
                    reg: s1,
                    width: s1w,
                }),
                Ok(AsmOpEx::Mem(m)),
                Ok(AsmOpEx::Imm(v)),
            ) = (
                parse_operand_ex(d_s, att_syntax, slots, labels, cur_pos),
                parse_operand_ex(s1_s, att_syntax, slots, labels, cur_pos),
                parse_operand_ex(s2_s, att_syntax, slots, labels, cur_pos),
                parse_operand_ex(imm_s, att_syntax, slots, labels, cur_pos),
            ) && m.is_extended()
                && dw == s1w
            {
                let imm8 = u8::try_from(v).map_err(|_| {
                    CodegenError::unsupported(&format!(
                        "inline asm `vpclmulqdq` imm8 out of range in `{stmt}`"
                    ))
                })?;
                return Ok(Some(AsmMemInst::VecTernaryImm {
                    op: AsmVecTernImmOp::Vpclmulqdq,
                    width: dw,
                    dst: d,
                    src1: s1,
                    src2: m,
                    imm: imm8,
                }));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn validate_memop_binary_prefixes(
    op: AsmBinOp,
    dst: AsmOpEx,
    src: AsmOpEx,
    prefixes: AsmPrefixes,
    stmt: &str,
) -> Result<(), CodegenError> {
    if prefixes.is_empty() {
        return Ok(());
    }
    if op == AsmBinOp::Xchg {
        if dst.is_mem() || src.is_mem() {
            return Ok(());
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm `lock`/HLE prefix on `xchg` requires a memory operand in `{stmt}`"
        )));
    }
    if !dst.is_mem() {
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

// =============================================================================
// Literal Physical Register Collection
// =============================================================================

pub(super) fn record_mem_literal_gprs(mem: AsmMem, out_gprs: &mut PRegSet) {
    match mem {
        AsmMem::Base { base, .. } => {
            if let AsmRegRef::Fixed(g) = base {
                out_gprs.insert(preg_gpr(g));
            }
        }
        AsmMem::BaseIndex { base, index, .. } => {
            if let AsmRegRef::Fixed(g) = base {
                out_gprs.insert(preg_gpr(g));
            }
            if let AsmRegRef::Fixed(g) = index {
                out_gprs.insert(preg_gpr(g));
            }
        }
        AsmMem::IndexDisp { index, .. } => {
            if let AsmRegRef::Fixed(g) = index {
                out_gprs.insert(preg_gpr(g));
            }
        }
        AsmMem::SegAbs { .. } | AsmMem::RipSym { .. } | AsmMem::RipLabel { .. } => {}
    }
}

pub(super) fn record_opex_literal_regs(
    op: AsmOpEx,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match op {
        AsmOpEx::Reg { reg, .. } => {
            if let AsmRegRef::Fixed(g) = reg {
                out_gprs.insert(preg_gpr(g));
            }
        }
        AsmOpEx::VecReg { reg, width } => {
            if let AsmVecRegRef::Fixed(v) = reg
                && v.enc() < 32
            {
                *out_vec_banks |= 1u32 << v.enc();
            }
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
        }
        AsmOpEx::Mem(m) => record_mem_literal_gprs(m, out_gprs),
        AsmOpEx::Imm(_) => {}
    }
}

pub(super) fn collect_cf_literal_fixed_regs(cf: &AsmCfInst, out_gprs: &mut PRegSet) {
    match *cf {
        AsmCfInst::Label(_) | AsmCfInst::Jcc { .. } | AsmCfInst::Ret { .. } => {}
        AsmCfInst::Jmp(tgt) | AsmCfInst::Call(tgt) => match tgt {
            AsmCfTarget::Reg(AsmRegRef::Fixed(g)) => {
                out_gprs.insert(preg_gpr(g));
            }
            AsmCfTarget::Mem(m) => record_mem_literal_gprs(m, out_gprs),
            _ => {}
        },
    }
}

pub(super) fn collect_memop_literal_fixed_regs(
    mop: &AsmMemInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match *mop {
        AsmMemInst::Unary { op, size, dst, .. } => {
            record_mem_literal_gprs(dst, out_gprs);
            if matches!(op, AsmUnOp::Div | AsmUnOp::Idiv | AsmUnOp::Mul | AsmUnOp::Imul) {
                out_gprs.insert(preg_gpr(Gpr::Rax));
                if size != GprSize::B8 {
                    out_gprs.insert(preg_gpr(Gpr::Rdx));
                }
            }
        }
        AsmMemInst::Binary { op, dst, src, .. } => {
            record_opex_literal_regs(dst, out_gprs, out_vec_banks, uses_wide_avx);
            record_opex_literal_regs(src, out_gprs, out_vec_banks, uses_wide_avx);
            if op == AsmBinOp::Cmpxchg {
                out_gprs.insert(preg_gpr(Gpr::Rax));
            }
        }
        AsmMemInst::Imul3 { dst, src, .. } => {
            if let AsmRegRef::Fixed(g) = dst {
                out_gprs.insert(preg_gpr(g));
            }
            record_mem_literal_gprs(src, out_gprs);
        }
        AsmMemInst::VecBinary {
            op,
            width,
            dst,
            src,
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            if op == AsmVecBinOp::Sha256rnds2 {
                *out_vec_banks |= 1u32 << 0;
            }
            record_opex_literal_regs(dst, out_gprs, out_vec_banks, uses_wide_avx);
            record_opex_literal_regs(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmMemInst::VecTernary {
            width,
            dst,
            src1,
            src2,
            ..
        }
        | AsmMemInst::VecTernaryImm {
            width,
            dst,
            src1,
            src2,
            ..
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            if let AsmVecRegRef::Fixed(v) = dst
                && v.enc() < 32
            {
                *out_vec_banks |= 1u32 << v.enc();
            }
            if let AsmVecRegRef::Fixed(v) = src1
                && v.enc() < 32
            {
                *out_vec_banks |= 1u32 << v.enc();
            }
            record_mem_literal_gprs(src2, out_gprs);
        }
        AsmMemInst::VecBinaryImm {
            width, dst, src, ..
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            if let AsmVecRegRef::Fixed(v) = dst
                && v.enc() < 32
            {
                *out_vec_banks |= 1u32 << v.enc();
            }
            record_mem_literal_gprs(src, out_gprs);
        }
    }
}

#[cfg(test)]
mod lea_tests {
    use super::widen_lea_addresses;

    #[test]
    fn only_a_32_bit_lea_reads_its_address_as_64_bit() {
        assert_eq!(
            widen_lea_addresses("shl ${4:e}, 1\nlea ${5:e}, [${4:e} + 1]\n"),
            "shl ${4:e}, 1\nlea ${5:e}, [${4:r} + 1]\n"
        );
        let wide = "lea ${5:r}, [${4:e} + 1]; mov ${1:e}, [${2:e}]";
        assert_eq!(widen_lea_addresses(wide), wide);
    }
}
