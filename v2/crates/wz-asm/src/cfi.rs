//! DWARF Call Frame Information (`.cfi_*`) parser and state machine emitting
//! `wz_obj::CfiOp` records and `wz_obj::UnwindRecord::DwarfCfi`.

use wz_obj::{CfiOp, ObjSymbolId, UnwindRecord};
use wz_target::Arch;

use crate::AsmError;
use crate::expr::{ExprEnv, eval_expr};
use crate::lexer::split_csv_respecting_quotes;

/// Parsed `.cfi_*` directive carried alongside function events until post-relaxation offsets
/// are known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfiDirective {
    StartProc { simple: bool },
    EndProc,
    DefCfa { reg: u16, offset: u64 },
    DefCfaRegister(u16),
    DefCfaOffset(u64),
    AdjustCfaOffset(i64),
    Offset { reg: u16, offset: i64 },
    RelOffset { reg: u16, rel_offset: i64 },
    Restore(u16),
    RememberState,
    RestoreState,
    SameValue(u16),
    Undefined(u16),
    Register { reg: u16, target_reg: u16 },
    Escape(Vec<u8>),
    NegateRaState,
    SignalFrame,
    Personality { encoding: u8, sym: String },
    Lsda { encoding: u8, sym: String },
    Sections(String),
}

/// Parses a `.cfi_*` directive line (`dir` is lowercased, e.g. `".cfi_def_cfa_offset"`).
pub fn parse_cfi_directive(
    dir: &str,
    arg: &str,
    arch: Arch,
    env: &ExprEnv,
) -> Result<CfiDirective, AsmError> {
    let parts: Vec<&str> = split_csv_respecting_quotes(arg)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    match dir {
        ".cfi_startproc" => {
            let simple = parts
                .first()
                .is_some_and(|s| s.eq_ignore_ascii_case("simple"));
            Ok(CfiDirective::StartProc { simple })
        }
        ".cfi_endproc" => Ok(CfiDirective::EndProc),
        ".cfi_def_cfa" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_def_cfa` expects `reg, offset`"));
            }
            let reg = parse_dwarf_reg(parts[0], arch)?;
            let offset = eval_u64(parts[1], env, dir)?;
            Ok(CfiDirective::DefCfa { reg, offset })
        }
        ".cfi_def_cfa_register" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_def_cfa_register` expects `reg`"));
            }
            Ok(CfiDirective::DefCfaRegister(parse_dwarf_reg(parts[0], arch)?))
        }
        ".cfi_def_cfa_offset" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_def_cfa_offset` expects `offset`"));
            }
            Ok(CfiDirective::DefCfaOffset(eval_u64(parts[0], env, dir)?))
        }
        ".cfi_adjust_cfa_offset" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_adjust_cfa_offset` expects `delta`"));
            }
            Ok(CfiDirective::AdjustCfaOffset(eval_i64(parts[0], env, dir)?))
        }
        ".cfi_offset" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_offset` expects `reg, offset`"));
            }
            let reg = parse_dwarf_reg(parts[0], arch)?;
            let offset = eval_i64(parts[1], env, dir)?;
            Ok(CfiDirective::Offset { reg, offset })
        }
        ".cfi_rel_offset" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_rel_offset` expects `reg, offset`"));
            }
            let reg = parse_dwarf_reg(parts[0], arch)?;
            let rel_offset = eval_i64(parts[1], env, dir)?;
            Ok(CfiDirective::RelOffset { reg, rel_offset })
        }
        ".cfi_restore" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_restore` expects `reg`"));
            }
            Ok(CfiDirective::Restore(parse_dwarf_reg(parts[0], arch)?))
        }
        ".cfi_remember_state" => Ok(CfiDirective::RememberState),
        ".cfi_restore_state" => Ok(CfiDirective::RestoreState),
        ".cfi_same_value" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_same_value` expects `reg`"));
            }
            Ok(CfiDirective::SameValue(parse_dwarf_reg(parts[0], arch)?))
        }
        ".cfi_undefined" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.cfi_undefined` expects `reg`"));
            }
            Ok(CfiDirective::Undefined(parse_dwarf_reg(parts[0], arch)?))
        }
        ".cfi_register" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_register` expects `reg1, reg2`"));
            }
            let reg = parse_dwarf_reg(parts[0], arch)?;
            let target_reg = parse_dwarf_reg(parts[1], arch)?;
            Ok(CfiDirective::Register { reg, target_reg })
        }
        ".cfi_escape" => {
            if parts.is_empty() {
                return Err(AsmError::new("`.cfi_escape` requires at least one byte"));
            }
            let mut bytes = Vec::with_capacity(parts.len());
            for p in parts {
                let v = eval_i64(p, env, dir)?;
                bytes.push((v & 0xff) as u8);
            }
            Ok(CfiDirective::Escape(bytes))
        }
        ".cfi_negate_ra_state" => Ok(CfiDirective::NegateRaState),
        ".cfi_signal_frame" => Ok(CfiDirective::SignalFrame),
        ".cfi_personality" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_personality` expects `encoding, sym`"));
            }
            let enc = eval_u64(parts[0], env, dir)? as u8;
            Ok(CfiDirective::Personality {
                encoding: enc,
                sym: parts[1].to_owned(),
            })
        }
        ".cfi_lsda" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.cfi_lsda` expects `encoding, sym`"));
            }
            let enc = eval_u64(parts[0], env, dir)? as u8;
            Ok(CfiDirective::Lsda {
                encoding: enc,
                sym: parts[1].to_owned(),
            })
        }
        ".cfi_sections" => Ok(CfiDirective::Sections(arg.trim().to_owned())),
        _ => Err(AsmError::unsupported(format!("CFI directive `{dir}`"))),
    }
}

/// Stateful DWARF CFI builder replaying [`CfiDirective`]s at exact post-relaxation code offsets.
#[derive(Clone, Debug)]
pub struct CfiBuilder {
    arch: Arch,
    active: bool,
    saw_proc: bool,
    last_pc: u32,
    cfa_offset: u64,
    state_stack: Vec<u64>,
    ops: Vec<CfiOp>,
    personality: Option<String>,
}

impl CfiBuilder {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            active: false,
            saw_proc: false,
            last_pc: 0,
            cfa_offset: 0,
            state_stack: Vec::new(),
            ops: Vec::new(),
            personality: None,
        }
    }

    /// Applies one [`CfiDirective`] located at function-relative byte offset `pc`.
    pub fn apply(&mut self, pc: u32, dir: &CfiDirective) -> Result<(), AsmError> {
        match dir {
            CfiDirective::StartProc { simple } => {
                if self.active {
                    return Err(AsmError::new("nested `.cfi_startproc` without `.cfi_endproc`"));
                }
                self.active = true;
                self.saw_proc = true;
                self.last_pc = pc;
                self.cfa_offset = if *simple {
                    0
                } else {
                    match self.arch {
                        Arch::X86_64 => 8,
                        _ => 0,
                    }
                };
                self.state_stack.clear();
                self.ops.clear();
                self.personality = None;
                Ok(())
            }
            CfiDirective::EndProc => {
                if !self.active {
                    return Err(AsmError::new("`.cfi_endproc` without matching `.cfi_startproc`"));
                }
                self.active = false;
                Ok(())
            }
            CfiDirective::Sections(_) => Ok(()),
            other => {
                if !self.active {
                    return Err(AsmError::new(
                        "CFI directive outside `.cfi_startproc`..`.cfi_endproc`",
                    ));
                }
                if pc > self.last_pc {
                    self.ops.push(CfiOp::AdvanceLoc(pc - self.last_pc));
                    self.last_pc = pc;
                }
                match other {
                    CfiDirective::DefCfa { reg, offset } => {
                        self.cfa_offset = *offset;
                        self.ops.push(CfiOp::DefCfa {
                            reg: *reg,
                            offset: *offset,
                        });
                    }
                    CfiDirective::DefCfaRegister(reg) => {
                        self.ops.push(CfiOp::DefCfaRegister(*reg));
                    }
                    CfiDirective::DefCfaOffset(offset) => {
                        self.cfa_offset = *offset;
                        self.ops.push(CfiOp::DefCfaOffset(*offset));
                    }
                    CfiDirective::AdjustCfaOffset(delta) => {
                        let new_off = (self.cfa_offset as i128) + i128::from(*delta);
                        let new_u64 = u64::try_from(new_off).map_err(|_| {
                            AsmError::new(format!(
                                "`.cfi_adjust_cfa_offset` produced negative CFA offset {new_off}"
                            ))
                        })?;
                        self.cfa_offset = new_u64;
                        self.ops.push(CfiOp::DefCfaOffset(new_u64));
                    }
                    CfiDirective::Offset { reg, offset } => {
                        self.ops.push(CfiOp::Offset {
                            reg: *reg,
                            offset: *offset,
                        });
                    }
                    CfiDirective::RelOffset { reg, rel_offset } => {
                        let cfa_rel = rel_offset
                            .checked_sub(self.cfa_offset as i64)
                            .ok_or_else(|| {
                                AsmError::new("`.cfi_rel_offset` arithmetic overflow")
                            })?;
                        self.ops.push(CfiOp::Offset {
                            reg: *reg,
                            offset: cfa_rel,
                        });
                    }
                    CfiDirective::Restore(reg) => self.ops.push(CfiOp::Restore(*reg)),
                    CfiDirective::RememberState => {
                        self.state_stack.push(self.cfa_offset);
                        self.ops.push(CfiOp::RememberState);
                    }
                    CfiDirective::RestoreState => {
                        if let Some(saved) = self.state_stack.pop() {
                            self.cfa_offset = saved;
                        }
                        self.ops.push(CfiOp::RestoreState);
                    }
                    CfiDirective::SameValue(reg) => self.ops.push(CfiOp::SameValue(*reg)),
                    CfiDirective::Undefined(reg) => self.ops.push(CfiOp::Undefined(*reg)),
                    CfiDirective::Register { reg, target_reg } => {
                        self.ops.push(CfiOp::Register {
                            reg: *reg,
                            target_reg: *target_reg,
                        });
                    }
                    CfiDirective::Escape(bytes) => self.ops.push(CfiOp::Escape(bytes.clone())),
                    CfiDirective::NegateRaState => self.ops.push(CfiOp::NegateRaState),
                    CfiDirective::SignalFrame => self.ops.push(CfiOp::SignalFrame),
                    CfiDirective::Personality { sym, .. } => {
                        self.personality = Some(sym.clone());
                    }
                    CfiDirective::Lsda { .. } => {}
                    CfiDirective::StartProc { .. }
                    | CfiDirective::EndProc
                    | CfiDirective::Sections(_) => unreachable!(),
                }
                Ok(())
            }
        }
    }

    /// Returns the accumulated `CfiOp` slice.
    #[inline]
    pub fn ops(&self) -> &[CfiOp] {
        &self.ops
    }

    /// Finalizes into `Option<UnwindRecord::DwarfCfi>`, resolving any personality symbol if present.
    pub fn finish(
        self,
        resolve_sym: &mut dyn FnMut(&str) -> ObjSymbolId,
    ) -> Result<Option<UnwindRecord>, AsmError> {
        if self.active {
            return Err(AsmError::new("unterminated `.cfi_startproc` (missing `.cfi_endproc`)"));
        }
        if !self.saw_proc {
            return Ok(None);
        }
        let personality = self.personality.as_deref().map(resolve_sym);
        Ok(Some(UnwindRecord::DwarfCfi {
            cfi_ops: self.ops,
            lsda: None,
            personality,
        }))
    }
}

/// Parses a DWARF register name (with optional `%` prefix) or raw numeric DWARF register ID.
pub fn parse_dwarf_reg(raw: &str, arch: Arch) -> Result<u16, AsmError> {
    let t = raw.trim().trim_start_matches('%').to_ascii_lowercase();
    if let Ok(num) = t.parse::<u16>() {
        return Ok(num);
    }
    match arch {
        Arch::X86_64 => parse_dwarf_reg_x86_64(&t),
        Arch::AArch64 => parse_dwarf_reg_arm64(&t),
        _ => None,
    }
    .ok_or_else(|| AsmError::new(format!("unknown DWARF register `{raw}` for {arch:?}")))
}

fn parse_dwarf_reg_x86_64(s: &str) -> Option<u16> {
    match s {
        "rax" | "eax" | "ax" | "al" => Some(0),
        "rdx" | "edx" | "dx" | "dl" => Some(1),
        "rcx" | "ecx" | "cx" | "cl" => Some(2),
        "rbx" | "ebx" | "bx" | "bl" => Some(3),
        "rsi" | "esi" | "si" | "sil" => Some(4),
        "rdi" | "edi" | "di" | "dil" => Some(5),
        "rbp" | "ebp" | "bp" | "bpl" => Some(6),
        "rsp" | "esp" | "sp" | "spl" => Some(7),
        "r8" | "r8d" | "r8w" | "r8b" => Some(8),
        "r9" | "r9d" | "r9w" | "r9b" => Some(9),
        "r10" | "r10d" | "r10w" | "r10b" => Some(10),
        "r11" | "r11d" | "r11w" | "r11b" => Some(11),
        "r12" | "r12d" | "r12w" | "r12b" => Some(12),
        "r13" | "r13d" | "r13w" | "r13b" => Some(13),
        "r14" | "r14d" | "r14w" | "r14b" => Some(14),
        "r15" | "r15d" | "r15w" | "r15b" => Some(15),
        "rip" => Some(16),
        _ => {
            if let Some(rest) = s
                .strip_prefix("xmm")
                .or_else(|| s.strip_prefix("ymm"))
                .or_else(|| s.strip_prefix("zmm"))
                && let Ok(n) = rest.parse::<u16>()
            {
                if n < 16 {
                    return Some(17 + n);
                } else if n < 32 {
                    return Some(67 + (n - 16));
                }
            }
            None
        }
    }
}

fn parse_dwarf_reg_arm64(s: &str) -> Option<u16> {
    match s {
        "fp" => Some(29),
        "lr" => Some(30),
        "sp" | "wsp" => Some(31),
        _ => {
            if let Some(rest) = s.strip_prefix('x').or_else(|| s.strip_prefix('w'))
                && let Ok(n) = rest.parse::<u16>()
                && n <= 30
            {
                return Some(n);
            }
            if let Some(rest) = s
                .strip_prefix('v')
                .or_else(|| s.strip_prefix('d'))
                .or_else(|| s.strip_prefix('q'))
                .or_else(|| s.strip_prefix('s'))
                && let Ok(n) = rest.parse::<u16>()
                && n < 32
            {
                return Some(64 + n);
            }
            None
        }
    }
}

fn eval_u64(tok: &str, env: &ExprEnv, dir: &str) -> Result<u64, AsmError> {
    let v = eval_expr(tok, env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`{dir}` operand `{tok}` must be constant")))?;
    u64::try_from(v)
        .map_err(|_| AsmError::new(format!("`{dir}` operand `{v}` out of u64 range")))
}

fn eval_i64(tok: &str, env: &ExprEnv, dir: &str) -> Result<i64, AsmError> {
    let v = eval_expr(tok, env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`{dir}` operand `{tok}` must be constant")))?;
    i64::try_from(v)
        .map_err(|_| AsmError::new(format!("`{dir}` operand `{v}` out of i64 range")))
}
