//! Windows x64 & ARM64 SEH unwind directives (`.seh_*`) parser and state machine
//! emitting `wz_obj::UnwindRecord::Win64Unwind` and `wz_obj::UnwindRecord::WinArm64Unwind`.

use wz_obj::{ObjSymbolId, UnwindRecord, Win64UnwindCode, WinArm64UnwindData};
use wz_target::Arch;

use crate::AsmError;
use crate::expr::{ExprEnv, eval_expr};
use crate::lexer::split_csv_respecting_quotes;

/// Parsed `.seh_*` directive carried alongside function events until post-relaxation offsets
/// are known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SehDirective {
    Proc(String),
    EndProc,
    EndPrologue,
    PushReg(u8),
    StackAlloc(u32),
    SetFrame { reg: u8, offset: u32 },
    SaveReg { reg: u8, offset: u32 },
    SaveXmm { reg: u8, offset: u32 },
    PushFrame { error_code: bool },
    Handler {
        sym: String,
        except: bool,
        unwind: bool,
    },
    HandlerData,
    // Windows ARM64 SEH directives
    Arm64SaveR19R20X(u32),
    Arm64SaveFpLr(u32),
    Arm64SaveFpLrX(u32),
    Arm64SaveReg { reg: u8, offset: u32, pre_idx: bool },
    Arm64SaveRegP { reg: u8, offset: u32, pre_idx: bool },
    Arm64SaveFReg { reg: u8, offset: u32, pre_idx: bool },
    Arm64SaveFRegP { reg: u8, offset: u32, pre_idx: bool },
    Arm64SetFp,
    Arm64AddFp(u32),
    Arm64Nop,
}

/// Parses a `.seh_*` directive line (`dir` is lowercased, e.g. `".seh_pushreg"`).
pub fn parse_seh_directive(
    dir: &str,
    arg: &str,
    arch: Arch,
    env: &ExprEnv,
) -> Result<SehDirective, AsmError> {
    let parts: Vec<&str> = split_csv_respecting_quotes(arg)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    match dir {
        ".seh_proc" => Ok(SehDirective::Proc(
            parts.first().copied().unwrap_or("").to_owned(),
        )),
        ".seh_endproc" => Ok(SehDirective::EndProc),
        ".seh_endprologue" => Ok(SehDirective::EndPrologue),
        ".seh_handlerdata" => Ok(SehDirective::HandlerData),
        ".seh_handler" => {
            if parts.is_empty() {
                return Err(AsmError::new("`.seh_handler` requires handler symbol"));
            }
            let sym = parts[0].to_owned();
            let mut except = false;
            let mut unwind = false;
            for flag in &parts[1..] {
                let f = flag.trim_start_matches('@').to_ascii_lowercase();
                if f == "except" {
                    except = true;
                } else if f == "unwind" {
                    unwind = true;
                }
            }
            Ok(SehDirective::Handler {
                sym,
                except,
                unwind,
            })
        }
        ".seh_stackalloc" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_stackalloc` expects `size`"));
            }
            Ok(SehDirective::StackAlloc(eval_u32(parts[0], env, dir)?))
        }
        ".seh_pushreg" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_pushreg` expects `reg`"));
            }
            Ok(SehDirective::PushReg(parse_win64_gpr(parts[0])?))
        }
        ".seh_setframe" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.seh_setframe` expects `reg, offset`"));
            }
            let reg = parse_win64_gpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::SetFrame { reg, offset })
        }
        ".seh_savereg" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.seh_savereg` expects `reg, offset`"));
            }
            let reg = parse_win64_gpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::SaveReg { reg, offset })
        }
        ".seh_savexmm" => {
            if parts.len() != 2 {
                return Err(AsmError::new("`.seh_savexmm` expects `xmm, offset`"));
            }
            let reg = parse_win64_xmm(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::SaveXmm { reg, offset })
        }
        ".seh_pushframe" => {
            let error_code = parts
                .first()
                .is_some_and(|s| s.trim_start_matches('@').eq_ignore_ascii_case("code"));
            Ok(SehDirective::PushFrame { error_code })
        }
        ".seh_save_r19r20_x" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_save_r19r20_x` expects `offset`"));
            }
            Ok(SehDirective::Arm64SaveR19R20X(eval_u32(parts[0], env, dir)?))
        }
        ".seh_save_fplr" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_save_fplr` expects `offset`"));
            }
            Ok(SehDirective::Arm64SaveFpLr(eval_u32(parts[0], env, dir)?))
        }
        ".seh_save_fplr_x" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_save_fplr_x` expects `offset`"));
            }
            Ok(SehDirective::Arm64SaveFpLrX(eval_u32(parts[0], env, dir)?))
        }
        ".seh_save_reg" | ".seh_save_reg_x" => {
            if parts.len() != 2 {
                return Err(AsmError::new(format!("`{dir}` expects `reg, offset`")));
            }
            let reg = parse_arm64_gpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::Arm64SaveReg {
                reg,
                offset,
                pre_idx: dir.ends_with("_x"),
            })
        }
        ".seh_save_regp" | ".seh_save_regp_x" => {
            if parts.len() != 2 {
                return Err(AsmError::new(format!("`{dir}` expects `reg, offset`")));
            }
            let reg = parse_arm64_gpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::Arm64SaveRegP {
                reg,
                offset,
                pre_idx: dir.ends_with("_x"),
            })
        }
        ".seh_save_freg" | ".seh_save_freg_x" => {
            if parts.len() != 2 {
                return Err(AsmError::new(format!("`{dir}` expects `reg, offset`")));
            }
            let reg = parse_arm64_fpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::Arm64SaveFReg {
                reg,
                offset,
                pre_idx: dir.ends_with("_x"),
            })
        }
        ".seh_save_fregp" | ".seh_save_fregp_x" => {
            if parts.len() != 2 {
                return Err(AsmError::new(format!("`{dir}` expects `reg, offset`")));
            }
            let reg = parse_arm64_fpr(parts[0])?;
            let offset = eval_u32(parts[1], env, dir)?;
            Ok(SehDirective::Arm64SaveFRegP {
                reg,
                offset,
                pre_idx: dir.ends_with("_x"),
            })
        }
        ".seh_set_fp" => Ok(SehDirective::Arm64SetFp),
        ".seh_add_fp" => {
            if parts.len() != 1 {
                return Err(AsmError::new("`.seh_add_fp` expects `offset`"));
            }
            Ok(SehDirective::Arm64AddFp(eval_u32(parts[0], env, dir)?))
        }
        ".seh_nop" => Ok(SehDirective::Arm64Nop),
        _ => {
            let _ = arch;
            Err(AsmError::unsupported(format!("SEH directive `{dir}`")))
        }
    }
}

/// Stateful Windows SEH unwind builder producing [`UnwindRecord::Win64Unwind`] (x86-64) or
/// [`UnwindRecord::WinArm64Unwind`] (AArch64).
#[derive(Clone, Debug)]
pub struct SehBuilder {
    arch: Arch,
    active: bool,
    saw_proc: bool,
    prolog_size: Option<u8>,
    max_code_off: u8,
    frame_reg: u8,
    frame_offset: u8,
    win64_codes: Vec<Win64UnwindCode>,
    arm64_prolog_ops: Vec<Vec<u8>>,
    handler: Option<String>,
    eh_handler: bool,
    unwind_handler: bool,
}

impl SehBuilder {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            active: false,
            saw_proc: false,
            prolog_size: None,
            max_code_off: 0,
            frame_reg: 0,
            frame_offset: 0,
            win64_codes: Vec::new(),
            arm64_prolog_ops: Vec::new(),
            handler: None,
            eh_handler: false,
            unwind_handler: false,
        }
    }

    /// Applies one [`SehDirective`] at function-relative byte offset `pc`.
    pub fn apply(&mut self, pc: u32, dir: &SehDirective) -> Result<(), AsmError> {
        match dir {
            SehDirective::Proc(_) => {
                self.active = true;
                self.saw_proc = true;
                self.prolog_size = None;
                self.max_code_off = 0;
                self.frame_reg = 0;
                self.frame_offset = 0;
                self.win64_codes.clear();
                self.arm64_prolog_ops.clear();
                self.handler = None;
                self.eh_handler = false;
                self.unwind_handler = false;
                Ok(())
            }
            SehDirective::EndProc => {
                self.active = false;
                Ok(())
            }
            SehDirective::EndPrologue => {
                let off = u8::try_from(pc).unwrap_or(u8::MAX);
                self.prolog_size = Some(off);
                Ok(())
            }
            SehDirective::Handler {
                sym,
                except,
                unwind,
            } => {
                self.handler = Some(sym.clone());
                self.eh_handler = *except;
                self.unwind_handler = *unwind;
                Ok(())
            }
            SehDirective::HandlerData => Ok(()),
            _ if self.arch == Arch::X86_64 => self.apply_x64(pc, dir),
            _ if self.arch == Arch::AArch64 => self.apply_arm64(dir),
            _ => Err(AsmError::unsupported("SEH directives on target architecture")),
        }
    }

    fn apply_x64(&mut self, pc: u32, dir: &SehDirective) -> Result<(), AsmError> {
        let prolog_offset = u8::try_from(pc)
            .map_err(|_| AsmError::new(format!("Win64 SEH prolog offset {pc} exceeds u8::MAX")))?;
        self.max_code_off = self.max_code_off.max(prolog_offset);

        match *dir {
            SehDirective::PushReg(reg) => {
                self.win64_codes.push(Win64UnwindCode::PushNonVol { prolog_offset, reg });
            }
            SehDirective::StackAlloc(size) => {
                if size == 0 || !size.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "`.seh_stackalloc` size {size} must be a non-zero multiple of 8"
                    )));
                }
                if size <= 128 {
                    self.win64_codes.push(Win64UnwindCode::AllocSmall { prolog_offset, size });
                } else {
                    self.win64_codes.push(Win64UnwindCode::AllocLarge { prolog_offset, size });
                }
            }
            SehDirective::SetFrame { reg, offset } => {
                if !offset.is_multiple_of(16) || offset / 16 > 15 {
                    return Err(AsmError::new(format!(
                        "`.seh_setframe` offset {offset} must be a multiple of 16 in 0..=240"
                    )));
                }
                self.frame_reg = reg;
                self.frame_offset = (offset / 16) as u8;
                self.win64_codes.push(Win64UnwindCode::SetFpReg { prolog_offset });
            }
            SehDirective::SaveReg { reg, offset } => {
                if !offset.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "`.seh_savereg` offset {offset} must be a multiple of 8"
                    )));
                }
                if offset / 8 <= u32::from(u16::MAX) {
                    self.win64_codes.push(Win64UnwindCode::SaveNonVol {
                        prolog_offset,
                        reg,
                        stack_offset: offset,
                    });
                } else {
                    self.win64_codes.push(Win64UnwindCode::SaveNonVolFar {
                        prolog_offset,
                        reg,
                        stack_offset: offset,
                    });
                }
            }
            SehDirective::SaveXmm { reg, offset } => {
                if !offset.is_multiple_of(16) {
                    return Err(AsmError::new(format!(
                        "`.seh_savexmm` offset {offset} must be a multiple of 16"
                    )));
                }
                if offset / 16 <= u32::from(u16::MAX) {
                    self.win64_codes.push(Win64UnwindCode::SaveXmm128 {
                        prolog_offset,
                        reg,
                        stack_offset: offset,
                    });
                } else {
                    self.win64_codes.push(Win64UnwindCode::SaveXmm128Far {
                        prolog_offset,
                        reg,
                        stack_offset: offset,
                    });
                }
            }
            SehDirective::PushFrame { error_code } => {
                self.win64_codes.push(Win64UnwindCode::PushMachFrame {
                    prolog_offset,
                    error_code,
                });
            }
            _ => {
                return Err(AsmError::unsupported("ARM64 SEH directive on x86-64"));
            }
        }
        Ok(())
    }

    fn apply_arm64(&mut self, dir: &SehDirective) -> Result<(), AsmError> {
        match *dir {
            SehDirective::StackAlloc(size) => {
                if !size.is_multiple_of(16) || size == 0 {
                    return Err(AsmError::new(format!(
                        "ARM64 `.seh_stackalloc` size {size} must be a non-zero multiple of 16"
                    )));
                }
                let mut code = Vec::new();
                push_win_arm64_alloc(&mut code, u64::from(size));
                self.arm64_prolog_ops.push(code);
            }
            SehDirective::Arm64SaveR19R20X(off) => {
                if !off.is_multiple_of(8) || off == 0 || off / 8 > 31 {
                    return Err(AsmError::new(format!(
                        "`.seh_save_r19r20_x` offset {off} out of range (8..=248 step 8)"
                    )));
                }
                let z = (off / 8) as u8;
                self.arm64_prolog_ops.push(vec![0x20 | (z & 0x1f)]);
            }
            SehDirective::Arm64SaveFpLr(off) => {
                if !off.is_multiple_of(8) || off / 8 > 63 {
                    return Err(AsmError::new(format!(
                        "`.seh_save_fplr` offset {off} out of range (0..=504 step 8)"
                    )));
                }
                self.arm64_prolog_ops.push(vec![0x40 | ((off / 8) as u8)]);
            }
            SehDirective::Arm64SaveFpLrX(off) => {
                if !off.is_multiple_of(8) || off == 0 || (off / 8) - 1 > 63 {
                    return Err(AsmError::new(format!(
                        "`.seh_save_fplr_x` offset {off} out of range (8..=512 step 8)"
                    )));
                }
                self.arm64_prolog_ops
                    .push(vec![0x80 | (((off / 8) - 1) as u8)]);
            }
            SehDirective::Arm64SaveReg {
                reg,
                offset,
                pre_idx,
            } => {
                if !(19..=30).contains(&reg) || !offset.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "ARM64 `.seh_save_reg` invalid reg x{reg} or offset {offset}"
                    )));
                }
                let x = reg - 19;
                if pre_idx {
                    let z = ((offset / 8).saturating_sub(1)) as u8;
                    if z > 31 {
                        return Err(AsmError::new("`.seh_save_reg_x` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xD4 | ((x >> 3) & 0x01), ((x & 0x07) << 5) | z]);
                } else {
                    let z = (offset / 8) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_reg` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xD0 | ((x >> 2) & 0x03), ((x & 0x03) << 6) | z]);
                }
            }
            SehDirective::Arm64SaveRegP {
                reg,
                offset,
                pre_idx,
            } => {
                if !(19..=28).contains(&reg) || !offset.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "ARM64 `.seh_save_regp` invalid reg x{reg} or offset {offset}"
                    )));
                }
                let x = reg - 19;
                if pre_idx {
                    let z = ((offset / 8).saturating_sub(1)) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_regp_x` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xCC | ((x >> 2) & 0x03), ((x & 0x03) << 6) | z]);
                } else {
                    let z = (offset / 8) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_regp` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xC8 | ((x >> 2) & 0x03), ((x & 0x03) << 6) | z]);
                }
            }
            SehDirective::Arm64SaveFReg {
                reg,
                offset,
                pre_idx,
            } => {
                if !(8..=15).contains(&reg) || !offset.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "ARM64 `.seh_save_freg` invalid reg d{reg} or offset {offset}"
                    )));
                }
                let x = reg - 8;
                if pre_idx {
                    let z = ((offset / 8).saturating_sub(1)) as u8;
                    if z > 31 {
                        return Err(AsmError::new("`.seh_save_freg_x` offset out of range"));
                    }
                    self.arm64_prolog_ops.push(vec![0xDE, (x << 5) | z]);
                } else {
                    let z = (offset / 8) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_freg` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xDC | ((x >> 2) & 0x01), ((x & 0x03) << 6) | z]);
                }
            }
            SehDirective::Arm64SaveFRegP {
                reg,
                offset,
                pre_idx,
            } => {
                if !(8..=14).contains(&reg) || !offset.is_multiple_of(8) {
                    return Err(AsmError::new(format!(
                        "ARM64 `.seh_save_fregp` invalid reg d{reg} or offset {offset}"
                    )));
                }
                let x = reg - 8;
                if pre_idx {
                    let z = ((offset / 8).saturating_sub(1)) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_fregp_x` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xDA | ((x >> 2) & 0x01), ((x & 0x03) << 6) | z]);
                } else {
                    let z = (offset / 8) as u8;
                    if z > 63 {
                        return Err(AsmError::new("`.seh_save_fregp` offset out of range"));
                    }
                    self.arm64_prolog_ops
                        .push(vec![0xD8 | ((x >> 2) & 0x01), ((x & 0x03) << 6) | z]);
                }
            }
            SehDirective::Arm64SetFp => self.arm64_prolog_ops.push(vec![0xE1]),
            SehDirective::Arm64AddFp(off) => {
                if !off.is_multiple_of(8) || off / 8 > 255 {
                    return Err(AsmError::new(format!(
                        "`.seh_add_fp` offset {off} out of range"
                    )));
                }
                self.arm64_prolog_ops.push(vec![0xE2, (off / 8) as u8]);
            }
            SehDirective::Arm64Nop => self.arm64_prolog_ops.push(vec![0xE3]),
            _ => {
                return Err(AsmError::unsupported("x86-64 SEH directive on ARM64"));
            }
        }
        Ok(())
    }

    /// Finalizes into `Option<UnwindRecord>` (`Win64Unwind` or `WinArm64Unwind`).
    pub fn finish(
        mut self,
        resolve_sym: &mut dyn FnMut(&str) -> ObjSymbolId,
    ) -> Result<Option<UnwindRecord>, AsmError> {
        if !self.saw_proc {
            return Ok(None);
        }
        let handler = self.handler.as_deref().map(resolve_sym);
        match self.arch {
            Arch::X86_64 => {
                self.win64_codes
                    .sort_by_key(|c| std::cmp::Reverse(c.prolog_offset()));
                let prolog_size = self
                    .prolog_size
                    .unwrap_or(self.max_code_off)
                    .max(self.max_code_off);
                Ok(Some(UnwindRecord::Win64Unwind {
                    begin_offset: 0,
                    prolog_size,
                    frame_reg: self.frame_reg,
                    frame_offset: self.frame_offset,
                    codes: self.win64_codes,
                    handler,
                    eh_handler: self.eh_handler,
                    unwind_handler: self.unwind_handler,
                    seh_func_info: None,
                    chained_parent: None,
                }))
            }
            Arch::AArch64 => {
                let mut unwind_codes = Vec::new();
                for op in self.arm64_prolog_ops.into_iter().rev() {
                    unwind_codes.extend_from_slice(&op);
                }
                unwind_codes.push(0xE4); // END
                Ok(Some(UnwindRecord::WinArm64Unwind {
                    packed_or_xdata: WinArm64UnwindData::Extended {
                        epilog_in_header: false,
                        epilog_scopes: Vec::new(),
                        unwind_codes,
                    },
                    handler,
                    seh_func_info: None,
                }))
            }
            _ => Ok(None),
        }
    }
}

fn push_win_arm64_alloc(out: &mut Vec<u8>, bytes: u64) {
    let units = bytes / 16;
    if units < 32 {
        out.push(units as u8);
    } else if units < 2048 {
        out.push(0xC0 | ((units >> 8) as u8 & 0x07));
        out.push((units & 0xff) as u8);
    } else {
        out.push(0xE0);
        out.push(((units >> 16) & 0xff) as u8);
        out.push(((units >> 8) & 0xff) as u8);
        out.push((units & 0xff) as u8);
    }
}

/// Parses a Win64 x86-64 register name into Intel SDM encoding (`0..=15`).
pub fn parse_win64_gpr(raw: &str) -> Result<u8, AsmError> {
    let t = raw.trim().trim_start_matches('%').to_ascii_lowercase();
    match t.as_str() {
        "rax" | "eax" | "0" => Ok(0),
        "rcx" | "ecx" | "1" => Ok(1),
        "rdx" | "edx" | "2" => Ok(2),
        "rbx" | "ebx" | "3" => Ok(3),
        "rsp" | "esp" | "4" => Ok(4),
        "rbp" | "ebp" | "5" => Ok(5),
        "rsi" | "esi" | "6" => Ok(6),
        "rdi" | "edi" | "7" => Ok(7),
        "r8" | "r8d" | "8" => Ok(8),
        "r9" | "r9d" | "9" => Ok(9),
        "r10" | "r10d" | "10" => Ok(10),
        "r11" | "r11d" | "11" => Ok(11),
        "r12" | "r12d" | "12" => Ok(12),
        "r13" | "r13d" | "13" => Ok(13),
        "r14" | "r14d" | "14" => Ok(14),
        "r15" | "r15d" | "15" => Ok(15),
        _ => Err(AsmError::new(format!("unknown Win64 GPR `{raw}`"))),
    }
}

fn parse_win64_xmm(raw: &str) -> Result<u8, AsmError> {
    let t = raw.trim().trim_start_matches('%').to_ascii_lowercase();
    if let Some(rest) = t.strip_prefix("xmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 16
    {
        return Ok(n);
    }
    if let Ok(n) = t.parse::<u8>()
        && n < 16
    {
        return Ok(n);
    }
    Err(AsmError::new(format!("unknown Win64 XMM register `{raw}`")))
}

fn parse_arm64_gpr(raw: &str) -> Result<u8, AsmError> {
    let t = raw.trim().to_ascii_lowercase();
    if t == "fp" {
        return Ok(29);
    }
    if t == "lr" {
        return Ok(30);
    }
    if let Some(rest) = t.strip_prefix('x')
        && let Ok(n) = rest.parse::<u8>()
        && n <= 30
    {
        return Ok(n);
    }
    if let Ok(n) = t.parse::<u8>()
        && n <= 30
    {
        return Ok(n);
    }
    Err(AsmError::new(format!("unknown ARM64 GPR `{raw}`")))
}

fn parse_arm64_fpr(raw: &str) -> Result<u8, AsmError> {
    let t = raw.trim().to_ascii_lowercase();
    if let Some(rest) = t.strip_prefix('d').or_else(|| t.strip_prefix('v'))
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Ok(n);
    }
    if let Ok(n) = t.parse::<u8>()
        && n < 32
    {
        return Ok(n);
    }
    Err(AsmError::new(format!("unknown ARM64 FPR `{raw}`")))
}

fn eval_u32(tok: &str, env: &ExprEnv, dir: &str) -> Result<u32, AsmError> {
    let v = eval_expr(tok, env)?
        .as_abs()
        .ok_or_else(|| AsmError::new(format!("`{dir}` operand `{tok}` must be constant")))?;
    u32::try_from(v)
        .map_err(|_| AsmError::new(format!("`{dir}` operand `{v}` out of u32 range")))
}
