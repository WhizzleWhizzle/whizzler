//! Clean-room pure-Rust AArch64 module-level `global_asm!` assembler.
//!
//! Assembles standard AArch64 `.text` assembly blocks (Mach-O, ELF, COFF) directly into
//! [`GlobalAsmFunction`] units via [`crate::enc::Assembler`] and the instruction parser in
//! [`crate::isel::asm`], without invoking LLVM or an external assembler. Any unsupported
//! directive, section, or instruction fails closed with [`CodegenError::unsupported`].

use wz_ir::{FuncEntry, Module};
use wz_obj::{Linkage as ObjLinkage, Relocation, Visibility as ObjVisibility};
use wz_target::ObjectFormat;

use crate::enc::{
    A64Inst, AddrMode, Assembler, CcmpRhs, Cond, Gpr, Label, LogicImmOp, RelocKind, Size, SymRef,
    VReg as PhysVReg, materialize_imm64,
};
use crate::isel::asm::{
    parse_cond_code, parse_fixed_asm_statement, parse_fixed_gpr, split_asm_operands,
};
use crate::vcode::{AsmDataReg, AsmFpr, AsmGpr, AsmMemOff, AsmRhs, AsmStep, AsmUnOp, MemOp};
use crate::{CodegenError, FxHashMap, FxHashSet};

/// One function symbol assembled from a module-level `global_asm!` block.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    /// Symbol id: either the existing `extern_funcs` [`SymRef`] when the assembly defines
    /// a symbol already declared via `extern "C"` in the same module, or a fresh id
    /// allocated from `next_sym`.
    pub sym: SymRef,
    /// Exact linker symbol name as written in the assembly (e.g. `_swap_registers` on
    /// Mach-O, `swap_registers` on ELF/COFF). Always emitted with `verbatim_name: true`.
    pub name: String,
    /// Object linkage (`.globl`/`.global` -> `Global`, `.weak` -> `Weak`, else `Local`).
    pub linkage: ObjLinkage,
    /// Object visibility (`.private_extern`/`.hidden` -> `Hidden`, else `Default`).
    pub visibility: ObjVisibility,
    /// Encoded AArch64 machine code.
    pub bytes: Vec<u8>,
    /// Required byte alignment (power of two, `>= 4`).
    pub align: u32,
    /// Relocations against module or external symbols.
    pub relocs: Vec<Relocation>,
}

/// An external symbol referenced solely by `global_asm!` (not already declared by IR).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmExtern {
    pub sym: SymRef,
    /// Exact linker symbol name as written in the assembly (`verbatim_name: true`).
    pub name: String,
}

#[derive(Clone, Debug)]
enum FuncStmt {
    NumericLabel(u32),
    LocalLabel(String),
    Branch {
        cond: Option<Cond>,
        target: BranchTarget,
    },
    Bl {
        target: BranchTarget,
    },
    Cbz {
        size: Size,
        nonzero: bool,
        rt: Gpr,
        target: BranchTarget,
    },
    Adr {
        rd: Gpr,
        target: BranchTarget,
    },
    Step(AsmStep),
    Align(u32),
}

#[derive(Clone, Debug)]
enum BranchTarget {
    Numeric { num: u32, forward: bool },
    Symbol(String),
}

#[derive(Clone, Debug)]
struct RawFunc {
    name: String,
    align: u32,
    stmts: Vec<FuncStmt>,
}

/// Strips `/* ... */` block comments and `// ...` line comments while preserving string
/// literals (`"..."`) and newlines (so statement boundaries remain intact).
fn strip_asm_comments(src: &str) -> Result<String, CodegenError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        if in_string {
            let b = bytes[i];
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b as char);
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err(CodegenError::unsupported(
                    "global_asm unterminated block comment",
                ));
            }
            out.push(' ');
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Splits a single comment-stripped line on `;` outside quotes.
fn split_semicolons(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut start = 0usize;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b';' => {
                out.push(&line[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&line[start..]);
    out
}

fn is_valid_symbol_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}

fn is_local_label_name(name: &str, obj_fmt: ObjectFormat) -> bool {
    name.starts_with(".L")
        || (obj_fmt == ObjectFormat::MachO && (name.starts_with("LBB") || name.starts_with("Ltmp")))
}

fn parse_numeric_label_ref(tok: &str) -> Option<(u32, bool)> {
    let t = tok.trim();
    if let Some(num) = t.strip_suffix('f').or_else(|| t.strip_suffix('F'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, true));
    }
    if let Some(num) = t.strip_suffix('b').or_else(|| t.strip_suffix('B'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, false));
    }
    None
}

fn parse_branch_target(tok: &str) -> Result<BranchTarget, CodegenError> {
    let t = tok.trim();
    if let Some((num, forward)) = parse_numeric_label_ref(t) {
        return Ok(BranchTarget::Numeric { num, forward });
    }
    if is_valid_symbol_name(t) {
        return Ok(BranchTarget::Symbol(t.to_owned()));
    }
    Err(CodegenError::unsupported(&format!(
        "global_asm branch target `{tok}`"
    )))
}

fn parse_u32_imm(tok: &str) -> Option<u32> {
    let t = tok.trim().trim_start_matches('#');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn linker_name_for_ir(name: &str, obj_fmt: ObjectFormat) -> String {
    if let Some(stripped) = name.strip_prefix('\x01') {
        stripped.to_owned()
    } else if obj_fmt == ObjectFormat::MachO {
        let mut s = String::with_capacity(name.len() + 1);
        s.push('_');
        s.push_str(name);
        s
    } else {
        name.to_owned()
    }
}

fn parse_inst_stmt(stmt: &str) -> Result<FuncStmt, CodegenError> {
    let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnemonic = split.next().unwrap_or("").to_ascii_lowercase();
    let rest = split.next().unwrap_or("").trim();
    let ops = if rest.is_empty() {
        Vec::new()
    } else {
        split_asm_operands(rest)
    };

    if mnemonic == "b" && ops.len() == 1 {
        return Ok(FuncStmt::Branch {
            cond: None,
            target: parse_branch_target(ops[0])?,
        });
    }
    if mnemonic == "bl" && ops.len() == 1 {
        return Ok(FuncStmt::Bl {
            target: parse_branch_target(ops[0])?,
        });
    }
    if ops.len() == 1
        && let Some(cond_s) = mnemonic.strip_prefix("b.").or_else(|| {
            (mnemonic.len() == 3 && mnemonic.starts_with('b')).then_some(&mnemonic[1..])
        })
        && let Some(cond) = parse_cond_code(cond_s)
    {
        return Ok(FuncStmt::Branch {
            cond: Some(cond),
            target: parse_branch_target(ops[0])?,
        });
    }
    if matches!(mnemonic.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        let (rt, size) = parse_fixed_gpr(ops[0])?;
        return Ok(FuncStmt::Cbz {
            size,
            nonzero: mnemonic == "cbnz",
            rt,
            target: parse_branch_target(ops[1])?,
        });
    }
    if mnemonic == "adr" && ops.len() == 2 {
        let (rd, size) = parse_fixed_gpr(ops[0])?;
        if size != Size::X {
            return Err(CodegenError::unsupported(
                "global_asm `adr` requires 64-bit destination register",
            ));
        }
        return Ok(FuncStmt::Adr {
            rd,
            target: parse_branch_target(ops[1])?,
        });
    }

    let step = parse_fixed_asm_statement(stmt)?;
    Ok(FuncStmt::Step(step))
}

fn fixed_gpr(r: AsmGpr) -> Result<Gpr, CodegenError> {
    match r {
        AsmGpr::Fixed(g) => Ok(g),
        AsmGpr::Op(_) => Err(CodegenError::unsupported(
            "global_asm placeholder GPR operand",
        )),
    }
}

fn fixed_fpr(r: AsmFpr) -> Result<PhysVReg, CodegenError> {
    match r {
        AsmFpr::Fixed(v) => Ok(v),
        AsmFpr::Op(_) => Err(CodegenError::unsupported(
            "global_asm placeholder vector operand",
        )),
    }
}

fn direct_addr_mode(bytes: i64, offset: i64) -> Result<AddrMode, CodegenError> {
    if offset >= 0 && offset % bytes == 0 && (offset / bytes) <= 4095 {
        Ok(AddrMode::Scaled(offset as u32))
    } else if (-256..=255).contains(&offset) {
        Ok(AddrMode::Unscaled(offset as i16))
    } else {
        Err(CodegenError::unsupported(&format!(
            "global_asm memory offset `{offset}` out of direct addressing range"
        )))
    }
}

fn emit_fixed_step(a: &mut Assembler, step: &AsmStep) -> Result<(), CodegenError> {
    match *step {
        AsmStep::Raw(inst) => a.emit(inst),
        AsmStep::RawVec3 {
            base_word,
            rd,
            rn,
            rm,
            rm_low16,
        } => {
            let rd = fixed_fpr(rd)?.hw();
            let rn = fixed_fpr(rn)?.hw();
            let rm = fixed_fpr(rm)?.hw();
            if rm_low16 && rm >= 16 {
                return Err(CodegenError::unsupported(
                    "global_asm indexed .h operand requires v0..v15",
                ));
            }
            a.emit(A64Inst::RawWord(base_word | (rm << 16) | (rn << 5) | rd));
        }
        AsmStep::Mrs { rt, reg } => a.emit(A64Inst::Mrs {
            rt: fixed_gpr(rt)?,
            reg,
        }),
        AsmStep::Msr { reg, rt } => a.emit(A64Inst::Msr {
            reg,
            rt: fixed_gpr(rt)?,
        }),
        AsmStep::Mov { size, rd, src } => {
            let rd = fixed_gpr(rd)?;
            match src {
                AsmRhs::Reg(rn) => a.emit(A64Inst::mov(size, rd, fixed_gpr(rn)?)),
                AsmRhs::Imm(v) => {
                    for inst in materialize_imm64(rd, v, size).iter() {
                        a.emit(*inst);
                    }
                }
            }
        }
        AsmStep::UnOp { op, size, rd, rn } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match op {
                AsmUnOp::Mvn => A64Inst::mvn(size, rd, rn),
                AsmUnOp::Neg => A64Inst::neg(size, rd, rn),
                AsmUnOp::Rbit => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rbit,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev16 => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev16,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev32 => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev32,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Clz => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Clz,
                    size,
                    rd,
                    rn,
                },
            };
            a.emit(inst);
        }
        AsmStep::DataProc2(op, size, rd, rn, rm) => a.emit(A64Inst::DataProc2 {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
        }),
        AsmStep::AddSub {
            op,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, rd, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm {
                        op,
                        size,
                        rd,
                        rn,
                        imm12,
                        lsl12,
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Logic {
            op,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::logic(op, size, rd, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let imm_op = match op {
                        crate::enc::LogicOp::And => LogicImmOp::And,
                        crate::enc::LogicOp::Orr => LogicImmOp::Orr,
                        crate::enc::LogicOp::Eor => LogicImmOp::Eor,
                        crate::enc::LogicOp::Ands => LogicImmOp::Ands,
                        _ => {
                            return Err(CodegenError::unsupported(
                                "global_asm inverted logic immediate",
                            ));
                        }
                    };
                    A64Inst::logic_imm(imm_op, size, rd, rn, v).ok_or_else(|| {
                        CodegenError::unsupported("global_asm non-encodable logic immediate")
                    })?
                }
            };
            a.emit(inst);
        }
        AsmStep::Shift {
            shift,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::DataProc2 {
                    op: match shift {
                        crate::enc::Shift::Lsl => crate::enc::DataProc2Op::Lslv,
                        crate::enc::Shift::Lsr => crate::enc::DataProc2Op::Lsrv,
                        crate::enc::Shift::Asr => crate::enc::DataProc2Op::Asrv,
                        crate::enc::Shift::Ror => crate::enc::DataProc2Op::Rorv,
                    },
                    size,
                    rd,
                    rn,
                    rm: fixed_gpr(rm)?,
                },
                AsmRhs::Imm(amt) => {
                    let bits = match size {
                        Size::W => 32u8,
                        Size::X => 64u8,
                    };
                    let n = (amt as u8) & (bits - 1);
                    match shift {
                        crate::enc::Shift::Lsl => A64Inst::lsl_imm(size, rd, rn, n),
                        crate::enc::Shift::Lsr => A64Inst::lsr_imm(size, rd, rn, n),
                        crate::enc::Shift::Asr => A64Inst::asr_imm(size, rd, rn, n),
                        crate::enc::Shift::Ror => A64Inst::Extr {
                            size,
                            rd,
                            rn,
                            rm: rn,
                            lsb: n,
                        },
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Cmp {
            is_cmn,
            size,
            rn,
            rhs,
        } => {
            let rn = fixed_gpr(rn)?;
            let op = if is_cmn {
                crate::enc::AddSubOp::Adds
            } else {
                crate::enc::AddSubOp::Subs
            };
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, Gpr::ZR, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm {
                        op,
                        size,
                        rd: Gpr::ZR,
                        rn,
                        imm12,
                        lsl12,
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Tst { size, rn, rhs } => {
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::tst(size, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, rn, v)
                    .ok_or_else(|| {
                        CodegenError::unsupported("global_asm non-encodable tst immediate")
                    })?,
            };
            a.emit(inst);
        }
        AsmStep::LdSt {
            load,
            op,
            rt,
            rn,
            off,
        } => {
            let rn = fixed_gpr(rn)?;
            let mode = match off {
                AsmMemOff::Imm(offset) => direct_addr_mode(i64::from(op.bytes()), offset)?,
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: fixed_gpr(rm)?,
                    extend,
                    shifted,
                },
            };
            match (op, rt) {
                (MemOp::Int(iop), AsmDataReg::Gpr(g)) => {
                    a.emit(A64Inst::ldst(iop, fixed_gpr(g)?, rn, mode));
                }
                (MemOp::Fp(fsz), AsmDataReg::Fpr(f)) => {
                    a.emit(A64Inst::LoadStoreFp {
                        load,
                        size: fsz,
                        rt: fixed_fpr(f)?,
                        rn,
                        mode,
                    });
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "global_asm load/store operand class mismatch",
                    ));
                }
            }
        }
        AsmStep::Prfm {
            prfop,
            rn,
            off,
            unscaled,
        } => {
            let rn = fixed_gpr(rn)?;
            let mode = match off {
                AsmMemOff::Imm(offset) if unscaled && (-256..=255).contains(&offset) => {
                    AddrMode::Unscaled(offset as i16)
                }
                AsmMemOff::Imm(offset) => direct_addr_mode(8, offset)?,
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: fixed_gpr(rm)?,
                    extend,
                    shifted,
                },
            };
            a.emit(A64Inst::Prfm { prfop, rn, mode });
        }
        AsmStep::VMov { rd, rn } => a.emit(A64Inst::vmov(fixed_fpr(rd)?, fixed_fpr(rn)?)),
        AsmStep::VecBin(op, arr, rd, rn, rm) => {
            a.emit(A64Inst::vec(
                op,
                arr,
                fixed_fpr(rd)?,
                fixed_fpr(rn)?,
                fixed_fpr(rm)?,
            ));
        }
        AsmStep::VecUn(op, arr, rd, rn) => {
            a.emit(A64Inst::vec_un(op, arr, fixed_fpr(rd)?, fixed_fpr(rn)?));
        }
        AsmStep::VecShiftImm(op, arr, rd, rn, shift) => a.emit(A64Inst::VecShiftImm {
            op,
            arr,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            shift,
        }),
        AsmStep::Crypto2(op, rd, rn) => a.emit(A64Inst::Crypto2 {
            op,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::Crypto3(op, rd, rn, rm) => a.emit(A64Inst::Crypto3 {
            op,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
        }),
        AsmStep::FpUnary { op, size, rd, rn } => a.emit(A64Inst::FpUnary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::FpBinary {
            op,
            size,
            rd,
            rn,
            rm,
        } => a.emit(A64Inst::FpBinary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
        }),
        AsmStep::FpTernary(op, size, rd, rn, rm, ra) => a.emit(A64Inst::FpTernary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
            ra: fixed_fpr(ra)?,
        }),
        AsmStep::FpCvt { from, to, rd, rn } => a.emit(A64Inst::FpCvt {
            from,
            to,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::CondSelect {
            op,
            size,
            rd,
            rn,
            rm,
            cond,
        } => a.emit(A64Inst::CondSelect {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
            cond,
        }),
        AsmStep::CondCompare(op, size, rn, rhs, nzcv, cond) => {
            let rhs = match rhs {
                AsmRhs::Reg(rm) => CcmpRhs::Reg(fixed_gpr(rm)?),
                AsmRhs::Imm(v) => CcmpRhs::Imm(v as u8),
            };
            a.emit(A64Inst::CondCompare {
                op,
                size,
                rn: fixed_gpr(rn)?,
                rhs,
                nzcv,
                cond,
            });
        }
        AsmStep::AddSubCarry {
            op,
            size,
            rd,
            rn,
            rm,
        } => a.emit(A64Inst::AddSubCarry {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
        }),
        AsmStep::LoadAcquire { size, rt, rn } => a.emit(A64Inst::LoadAcquire {
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreRelease { size, rt, rn } => a.emit(A64Inst::StoreRelease {
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadStorePair {
            op,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => a.emit(A64Inst::LoadStorePair {
            op,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
            mode,
            offset,
        }),
        AsmStep::LoadStorePairFp {
            load,
            size,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => a.emit(A64Inst::LoadStorePairFp {
            load,
            size,
            rt: fixed_fpr(rt)?,
            rt2: fixed_fpr(rt2)?,
            rn: fixed_gpr(rn)?,
            mode,
            offset,
        }),
        AsmStep::SysCache { base_word, rt } => {
            let rt = fixed_gpr(rt)?;
            let rt_bits = if rt.is_zr() { 31u32 } else { rt.hw() };
            a.emit(A64Inst::RawWord(base_word | rt_bits));
        }
        AsmStep::LoadExclusive {
            acquire,
            size,
            rt,
            rn,
        } => a.emit(A64Inst::LoadExclusive {
            acquire,
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreExclusive {
            release,
            size,
            rs,
            rt,
            rn,
        } => a.emit(A64Inst::StoreExclusive {
            release,
            size,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadExclusivePair {
            acquire,
            size,
            rt,
            rt2,
            rn,
        } => a.emit(A64Inst::LoadExclusivePair {
            acquire,
            size,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreExclusivePair {
            release,
            size,
            rs,
            rt,
            rt2,
            rn,
        } => a.emit(A64Inst::StoreExclusivePair {
            release,
            size,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::Cas(size, acquire, release, rs, rt, rn) => a.emit(A64Inst::Cas {
            size,
            acquire,
            release,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::Casp(size, acquire, release, rs, rt, rn) => a.emit(A64Inst::Casp {
            size,
            acquire,
            release,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadStorePairOrdered { load, rt, rt2, rn } => {
            a.emit(A64Inst::LoadStorePairOrdered {
                load,
                rt: fixed_gpr(rt)?,
                rt2: fixed_gpr(rt2)?,
                rn: fixed_gpr(rn)?,
            });
        }
        AsmStep::AtomicPair128(op, acquire, release, rt, rt2, rn) => {
            a.emit(A64Inst::AtomicPair128 {
                op,
                acquire,
                release,
                rt: fixed_gpr(rt)?,
                rt2: fixed_gpr(rt2)?,
                rn: fixed_gpr(rn)?,
            });
        }
        AsmStep::Ret(rn) => a.emit(A64Inst::Ret { rn: fixed_gpr(rn)? }),
        AsmStep::Br(rn) => a.emit(A64Inst::Br { rn: fixed_gpr(rn)? }),
        AsmStep::Blr(rn) => a.emit(A64Inst::Blr { rn: fixed_gpr(rn)? }),
        AsmStep::Label(_)
        | AsmStep::Branch { .. }
        | AsmStep::Bl { .. }
        | AsmStep::Cbz { .. }
        | AsmStep::Adr { .. } => {
            return Err(CodegenError::unsupported("global_asm internal control step"));
        }
    }
    Ok(())
}

/// Assembles all non-empty `module.global_asm` blocks into AArch64 functions and any
/// additional external symbols referenced solely by `global_asm!`.
pub(crate) fn assemble_global_asm(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<(Vec<GlobalAsmFunction>, Vec<GlobalAsmExtern>), CodegenError> {
    if module.global_asm.iter().all(|s| s.trim().is_empty()) {
        return Ok((Vec::new(), Vec::new()));
    }

    let obj_fmt = module.target.object_format();
    let mut globals: FxHashSet<String> = FxHashSet::default();
    let mut weaks: FxHashSet<String> = FxHashSet::default();
    let mut hiddens: FxHashSet<String> = FxHashSet::default();
    let mut raw_funcs: Vec<RawFunc> = Vec::new();
    let mut current: Option<RawFunc> = None;
    let mut in_text = true;
    let mut in_ignored_section = false;
    let mut pending_align: u32 = 4;

    let finish_current = |current: &mut Option<RawFunc>, out: &mut Vec<RawFunc>| {
        if let Some(f) = current.take() {
            out.push(f);
        }
    };

    for block in &module.global_asm {
        let stripped = strip_asm_comments(block)?;
        for raw_line in stripped.lines() {
            let trimmed_line = raw_line.trim();
            if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
                continue;
            }
            for raw_stmt in split_semicolons(trimmed_line) {
                let mut stmt = raw_stmt.trim();
                if stmt.is_empty() {
                    continue;
                }

                // Consume one or more leading labels on the same statement (`foo: ret`).
                loop {
                    let Some(colon) = stmt.find(':') else {
                        break;
                    };
                    let head = stmt[..colon].trim();
                    if head.is_empty()
                        || head.contains(char::is_whitespace)
                        || head.starts_with('"')
                    {
                        break;
                    }
                    // Numeric local label (`1:`)
                    if head.bytes().all(|b| b.is_ascii_digit()) {
                        let num: u32 = head.parse().map_err(|_| {
                            CodegenError::unsupported(&format!("global_asm numeric label `{head}`"))
                        })?;
                        if !in_text {
                            return Err(CodegenError::unsupported(
                                "global_asm label outside .text section",
                            ));
                        }
                        let Some(cur) = current.as_mut() else {
                            return Err(CodegenError::unsupported(
                                "global_asm numeric label before any function symbol",
                            ));
                        };
                        cur.stmts.push(FuncStmt::NumericLabel(num));
                        stmt = stmt[colon + 1..].trim();
                        continue;
                    }
                    if !is_valid_symbol_name(head) {
                        break;
                    }
                    if !in_text {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm label `{head}` outside .text section"
                        )));
                    }
                    if is_local_label_name(head, obj_fmt)
                        && !globals.contains(head)
                        && !weaks.contains(head)
                        && let Some(cur) = current.as_mut()
                    {
                        cur.stmts.push(FuncStmt::LocalLabel(head.to_owned()));
                    } else {
                        finish_current(&mut current, &mut raw_funcs);
                        current = Some(RawFunc {
                            name: head.to_owned(),
                            align: pending_align.max(4),
                            stmts: Vec::new(),
                        });
                        pending_align = 4;
                    }
                    stmt = stmt[colon + 1..].trim();
                    if stmt.is_empty() {
                        break;
                    }
                }
                if stmt.is_empty() {
                    continue;
                }

                // Directives (start with `.`, except `.inst` which is an encoded instruction).
                if stmt.starts_with('.') {
                    let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                    let dir = sp.next().unwrap_or("").to_ascii_lowercase();
                    let arg = sp.next().unwrap_or("").trim();
                    match dir.as_str() {
                        ".inst" => {
                            if !in_text {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.inst` outside .text section",
                                ));
                            }
                            let Some(cur) = current.as_mut() else {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.inst` before any function symbol",
                                ));
                            };
                            cur.stmts.push(parse_inst_stmt(stmt)?);
                        }
                        ".text" => {
                            finish_current(&mut current, &mut raw_funcs);
                            in_text = true;
                            in_ignored_section = false;
                        }
                        ".section" => {
                            finish_current(&mut current, &mut raw_funcs);
                            let sec_head = arg.split(',').next().unwrap_or("").trim();
                            let sec_second = arg.split(',').nth(1).unwrap_or("").trim();
                            if sec_head == ".text"
                                || sec_head.starts_with(".text.")
                                || (sec_head == "__TEXT" && sec_second.starts_with("__text"))
                            {
                                in_text = true;
                                in_ignored_section = false;
                            } else if sec_head == ".note.GNU-stack" {
                                in_text = false;
                                in_ignored_section = true;
                            } else {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm section `{arg}`"
                                )));
                            }
                        }
                        ".globl" | ".global" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.globl` symbol `{sym}`"
                                    )));
                                }
                                globals.insert(sym.to_owned());
                            }
                        }
                        ".weak" | ".weak_definition" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.weak` symbol `{sym}`"
                                    )));
                                }
                                weaks.insert(sym.to_owned());
                            }
                        }
                        ".private_extern" | ".hidden" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm visibility symbol `{sym}`"
                                    )));
                                }
                                hiddens.insert(sym.to_owned());
                            }
                        }
                        ".local" => {}
                        ".align" | ".p2align" => {
                            let first = arg.split(',').next().unwrap_or("").trim();
                            let pow = parse_u32_imm(first).ok_or_else(|| {
                                CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` argument `{arg}`"
                                ))
                            })?;
                            if pow > 12 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir} {pow}` exceeds 4096-byte alignment"
                                )));
                            }
                            let bytes = (1u32 << pow).max(4);
                            if let Some(cur) = current.as_mut() {
                                if cur.stmts.is_empty() {
                                    cur.align = cur.align.max(bytes);
                                } else {
                                    cur.stmts.push(FuncStmt::Align(bytes));
                                }
                            } else {
                                pending_align = pending_align.max(bytes);
                            }
                        }
                        ".balign" => {
                            let first = arg.split(',').next().unwrap_or("").trim();
                            let bytes = parse_u32_imm(first).ok_or_else(|| {
                                CodegenError::unsupported(&format!(
                                    "global_asm `.balign` argument `{arg}`"
                                ))
                            })?;
                            if !bytes.is_power_of_two() || bytes > 4096 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `.balign {bytes}` must be a power of two <= 4096"
                                )));
                            }
                            let bytes = bytes.max(4);
                            if let Some(cur) = current.as_mut() {
                                if cur.stmts.is_empty() {
                                    cur.align = cur.align.max(bytes);
                                } else {
                                    cur.stmts.push(FuncStmt::Align(bytes));
                                }
                            } else {
                                pending_align = pending_align.max(bytes);
                            }
                        }
                        ".type"
                        | ".size"
                        | ".subsections_via_symbols"
                        | ".ident"
                        | ".file"
                        | ".loc"
                        | ".arch"
                        | ".cpu"
                        | ".fpu"
                        | ".cfi_startproc"
                        | ".cfi_endproc"
                        | ".cfi_def_cfa"
                        | ".cfi_def_cfa_offset"
                        | ".cfi_def_cfa_register"
                        | ".cfi_offset"
                        | ".cfi_restore"
                        | ".cfi_rel_offset"
                        | ".cfi_adjust_cfa_offset"
                        | ".cfi_remember_state"
                        | ".cfi_restore_state"
                        | ".cfi_undefined"
                        | ".cfi_same_value"
                        | ".seh_proc"
                        | ".seh_endproc"
                        | ".seh_endprologue"
                        | ".seh_save_reg"
                        | ".seh_save_reg_x"
                        | ".seh_save_regp"
                        | ".seh_save_regp_x"
                        | ".seh_save_freg"
                        | ".seh_save_fregp"
                        | ".seh_save_fplr"
                        | ".seh_save_fplr_x"
                        | ".seh_set_fp"
                        | ".seh_stackalloc"
                        | ".seh_add_fp"
                        | ".seh_nop" => {}
                        _ => {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm directive `{dir}`"
                            )));
                        }
                    }
                    continue;
                }

                if in_ignored_section || !in_text {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm instruction outside .text section: `{stmt}`"
                    )));
                }
                let Some(cur) = current.as_mut() else {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm instruction before any function symbol: `{stmt}`"
                    )));
                };
                cur.stmts.push(parse_inst_stmt(stmt)?);
            }
        }
    }
    finish_current(&mut current, &mut raw_funcs);

    if raw_funcs.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    // Build lookup map of existing IR linker symbol names -> SymRef so global_asm
    // definitions reuse any matching `extern_funcs` SymRef and branch targets resolve cleanly.
    let mut existing_extern_fn_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    let mut all_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    for (idx, entry) in module.func_index.iter().enumerate() {
        let sym = func_syms[idx];
        match *entry {
            FuncEntry::Extern(ei) => {
                let lname = linker_name_for_ir(&module.extern_funcs[ei as usize].name, obj_fmt);
                existing_extern_fn_syms.entry(lname.clone()).or_insert(sym);
                all_syms.entry(lname).or_insert(sym);
            }
            FuncEntry::Defined(fi) => {
                let lname = linker_name_for_ir(&module.functions[fi as usize].name, obj_fmt);
                all_syms.entry(lname).or_insert(sym);
            }
        }
    }
    for (idx, d) in module.data_objects.iter().enumerate() {
        let lname = linker_name_for_ir(&d.name, obj_fmt);
        all_syms.entry(lname).or_insert(data_syms[idx]);
    }

    // Assign SymRefs to every top-level global_asm function before assembling bodies so
    // inter-function branches inside the same global_asm block resolve to the right SymRef.
    let mut seen_defined: FxHashSet<String> = FxHashSet::default();
    let mut assigned_syms: Vec<SymRef> = Vec::with_capacity(raw_funcs.len());
    for rf in &raw_funcs {
        if !seen_defined.insert(rf.name.clone()) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm duplicate symbol `{}`",
                rf.name
            )));
        }
        let sym = if let Some(&ext_sym) = existing_extern_fn_syms.get(&rf.name) {
            ext_sym
        } else {
            let id = SymRef(*next_sym);
            *next_sym += 1;
            id
        };
        all_syms.insert(rf.name.clone(), sym);
        assigned_syms.push(sym);
    }

    let mut extra_externs: Vec<GlobalAsmExtern> = Vec::new();
    let resolve_symbol = |sym_name: &str,
                              all_syms: &mut FxHashMap<String, SymRef>,
                              next_sym: &mut u32,
                              extra_externs: &mut Vec<GlobalAsmExtern>|
     -> SymRef {
        if let Some(&sym) = all_syms.get(sym_name) {
            return sym;
        }
        let sym = SymRef(*next_sym);
        *next_sym += 1;
        all_syms.insert(sym_name.to_owned(), sym);
        extra_externs.push(GlobalAsmExtern {
            sym,
            name: sym_name.to_owned(),
        });
        sym
    };

    let mut out_funcs = Vec::with_capacity(raw_funcs.len());
    for (rf, sym) in raw_funcs.into_iter().zip(assigned_syms) {
        if !rf.stmts.iter().any(|s| {
            matches!(
                s,
                FuncStmt::Step(_)
                    | FuncStmt::Branch { .. }
                    | FuncStmt::Bl { .. }
                    | FuncStmt::Cbz { .. }
                    | FuncStmt::Adr { .. }
            )
        }) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm empty function symbol `{}`",
                rf.name
            )));
        }

        let mut a = Assembler::new();
        // Pre-allocate Assembler labels for all numeric and local labels in this function.
        let mut numeric_defs: Vec<(u32, usize, Label)> = Vec::new();
        let mut local_defs: FxHashMap<String, Label> = FxHashMap::default();
        for (idx, st) in rf.stmts.iter().enumerate() {
            match st {
                FuncStmt::NumericLabel(num) => {
                    numeric_defs.push((*num, idx, a.new_label()));
                }
                FuncStmt::LocalLabel(name) => {
                    if local_defs.contains_key(name) {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm duplicate local label `{name}` in `{}`",
                            rf.name
                        )));
                    }
                    local_defs.insert(name.clone(), a.new_label());
                }
                _ => {}
            }
        }

        let find_numeric = |num: u32, forward: bool, pos: usize| -> Result<Label, CodegenError> {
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
                    "global_asm undefined numeric label `{num}{dir}` in `{}`",
                    rf.name
                ))
            })
        };

        let mut num_cursor = 0usize;
        for (idx, st) in rf.stmts.iter().enumerate() {
            match st {
                FuncStmt::NumericLabel(_) => {
                    let (_, _, lbl) = numeric_defs[num_cursor];
                    num_cursor += 1;
                    a.bind(lbl);
                }
                FuncStmt::LocalLabel(name) => {
                    a.bind(local_defs[name]);
                }
                FuncStmt::Align(align) => {
                    a.align(*align);
                }
                FuncStmt::Branch { cond, target } => match target {
                    BranchTarget::Numeric { num, forward } => {
                        let lbl = find_numeric(*num, *forward, idx)?;
                        match cond {
                            Some(c) => a.b_cond(*c, lbl),
                            None => a.b(lbl),
                        }
                    }
                    BranchTarget::Symbol(name) => {
                        if let Some(&lbl) = local_defs.get(name) {
                            match cond {
                                Some(c) => a.b_cond(*c, lbl),
                                None => a.b(lbl),
                            }
                        } else if cond.is_none() {
                            let target_sym =
                                resolve_symbol(name, &mut all_syms, next_sym, &mut extra_externs);
                            a.emit_reloc(
                                A64Inst::B { offset: 0 },
                                RelocKind::Branch26,
                                target_sym,
                                0,
                            );
                        } else {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm conditional branch to external symbol `{name}`"
                            )));
                        }
                    }
                },
                FuncStmt::Bl { target } => match target {
                    BranchTarget::Numeric { num, forward } => {
                        let lbl = find_numeric(*num, *forward, idx)?;
                        a.bl(lbl);
                    }
                    BranchTarget::Symbol(name) => {
                        if let Some(&lbl) = local_defs.get(name) {
                            a.bl(lbl);
                        } else {
                            let target_sym =
                                resolve_symbol(name, &mut all_syms, next_sym, &mut extra_externs);
                            a.emit_reloc(
                                A64Inst::Bl { offset: 0 },
                                RelocKind::Call26,
                                target_sym,
                                0,
                            );
                        }
                    }
                },
                FuncStmt::Cbz {
                    size,
                    nonzero,
                    rt,
                    target,
                } => {
                    let lbl = match target {
                        BranchTarget::Numeric { num, forward } => {
                            find_numeric(*num, *forward, idx)?
                        }
                        BranchTarget::Symbol(name) => *local_defs.get(name).ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "global_asm cbz/cbnz to non-local symbol `{name}`"
                            ))
                        })?,
                    };
                    if *nonzero {
                        a.cbnz(*size, *rt, lbl);
                    } else {
                        a.cbz(*size, *rt, lbl);
                    }
                }
                FuncStmt::Adr { rd, target } => {
                    let lbl = match target {
                        BranchTarget::Numeric { num, forward } => {
                            find_numeric(*num, *forward, idx)?
                        }
                        BranchTarget::Symbol(name) => *local_defs.get(name).ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "global_asm `adr` to non-local symbol `{name}`"
                            ))
                        })?,
                    };
                    a.adr(*rd, lbl);
                }
                FuncStmt::Step(step) => {
                    emit_fixed_step(&mut a, step)?;
                }
            }
        }

        let assembled = a.finish().map_err(|e| {
            CodegenError::new(format!("wz-arm64: global_asm `{}` failed: {e}", rf.name))
        })?;
        let linkage = if weaks.contains(&rf.name) {
            ObjLinkage::Weak
        } else if globals.contains(&rf.name) {
            ObjLinkage::Global
        } else {
            ObjLinkage::Local
        };
        let visibility = if linkage == ObjLinkage::Local {
            ObjVisibility::Default
        } else if hiddens.contains(&rf.name) {
            ObjVisibility::Hidden
        } else {
            ObjVisibility::Default
        };
        let relocs = assembled.obj_relocs_for(obj_fmt);
        let align = rf.align.max(assembled.align);
        out_funcs.push(GlobalAsmFunction {
            sym,
            name: rf.name,
            linkage,
            visibility,
            bytes: assembled.code,
            align,
            relocs,
        });
    }

    Ok((out_funcs, extra_externs))
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, Module, Signature, TypeId};
    use wz_obj::{Linkage as ObjLinkage, Visibility as ObjVisibility};
    use wz_target::TargetSpec;

    use crate::{ModuleCtx, compile_module};

    const GENERATOR_MACHO_ASM: &str = r#"
.text
.globl _prefetch
.align 2
_prefetch:
    prfm pldl1keep, [x0]
    ret

.text
.globl _bootstrap_green_task
.align 2
_bootstrap_green_task:
    mov x0, x19  // arg0
    mov x1, x20  // arg1
    mov x30, #0  // clear LR
    ret x21

.text
.globl _swap_registers
.align 2
_swap_registers:
    stp x19, x29, [x0, #0]
    mov x2, sp
    stp x30, x2, [x0, #16]
    stp x20, x21, [x0, #32]
    stp x22, x23, [x0, #48]
    stp x24, x25, [x0, #64]
    stp x26, x27, [x0, #80]
    str x28, [x0, #96]
    stp d8,  d9,  [x0, #112]
    stp d10, d11, [x0, #128]
    stp d12, d13, [x0, #144]
    stp d14, d15, [x0, #160]
    ldp x19, x29, [x1, #0]
    ldp x20, x21, [x1, #32]
    ldp x22, x23, [x1, #48]
    ldp x24, x25, [x1, #64]
    ldp x26, x27, [x1, #80]
    ldr x28, [x1, #96]
    ldr x2, [x1, #24]
    ldr x30, [x1, #16]
    mov sp, x2
    ldp d8,  d9,  [x1, #112]
    ldp d10, d11, [x1, #128]
    ldp d12, d13, [x1, #144]
    ldp d14, d15, [x1, #160]
    br x30
"#;

    const GENERATOR_ELF_ASM: &str = r#"
.text
.globl prefetch
.type prefetch,@function
.align 2
prefetch:
    prfm pldl1keep, [x0]
    ret
.size prefetch,.-prefetch

/* Mark that we don't need executable stack. */
.section .note.GNU-stack,"",%progbits
"#;

    #[test]
    fn assembles_generator_macho_global_asm_and_reuses_extern_sym() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::AppleAapcs64,
        );
        let swap_ext = m.declare_extern_func("swap_registers", sig);
        m.global_asm.push(GENERATOR_MACHO_ASM.to_owned());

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
        let compiled = compile_module(&m, &ctx).expect("global_asm must assemble cleanly");
        assert_eq!(compiled.global_asm_functions.len(), 3);

        let prefetch = &compiled.global_asm_functions[0];
        assert_eq!(prefetch.name, "_prefetch");
        assert_eq!(prefetch.linkage, ObjLinkage::Global);
        assert_eq!(prefetch.visibility, ObjVisibility::Default);
        let pf_words: Vec<u32> = prefetch
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pf_words, vec![0xf980_0000, 0xd65f_03c0]);

        let bootstrap = &compiled.global_asm_functions[1];
        assert_eq!(bootstrap.name, "_bootstrap_green_task");
        let bs_words: Vec<u32> = bootstrap
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(bs_words.len(), 4);
        assert_eq!(bs_words[3], 0xd65f_02a0); // ret x21

        let swap = &compiled.global_asm_functions[2];
        assert_eq!(swap.name, "_swap_registers");
        assert_eq!(
            swap.sym,
            func_syms[swap_ext.index()],
            "matching extern_func declaration must reuse its exact SymRef"
        );
        let sw_words: Vec<u32> = swap
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(sw_words.len(), 26);
        assert!(sw_words.contains(&0x6d07_2408)); // stp d8, d9, [x0, #112]
        assert!(sw_words.contains(&0x6d4a_3c2e)); // ldp d14, d15, [x1, #160]
        assert_eq!(*sw_words.last().unwrap(), 0xd61f_03c0); // br x30
    }

    #[test]
    fn assembles_generator_elf_global_asm_with_gnu_stack_note() {
        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        m.global_asm.push(GENERATOR_ELF_ASM.to_owned());
        let ctx = ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("ELF global_asm must assemble cleanly");
        assert_eq!(compiled.global_asm_functions.len(), 1);
        assert_eq!(compiled.global_asm_functions[0].name, "prefetch");
    }

    #[test]
    fn global_asm_fails_closed_on_unsupported_data_directive() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        m.global_asm.push(".data\n.quad 42\n".to_owned());
        let ctx = ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        assert!(compile_module(&m, &ctx).is_err());
    }
}
