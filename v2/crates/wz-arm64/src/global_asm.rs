//! Clean-room pure-Rust AArch64 module-level `global_asm!` assembler.
//!
//! Powered by the shared [`wz_asm`] GAS frontend (lexer, expression evaluator,
//! macros/repeats/conditionals, directives, DWARF `.cfi_*`, Windows `.seh_*`) and
//! [`crate::enc::Assembler`] + [`crate::isel::asm`] for AArch64 instruction encoding.

use wz_asm::directives::SyntaxMode;
use wz_asm::driver::{
    ArchAsmEmitter, AssembledFunctionBody, ExistingSymbols, FnEvent, FunctionAsmInput,
    GlobalAsmFunctionAlias, SymbolResolver, assemble_global_asm as driver_assemble_global_asm,
    linker_name_for_ir,
};
use wz_asm::lexer::{is_valid_symbol_name, parse_numeric_label_ref};
use wz_asm::AsmError;
use wz_ir::{FuncEntry, Module};
use wz_obj::{
    Linkage as ObjLinkage, ObjSymbolId, Relocation, SectionKind as ObjSectionKind, UnwindRecord,
    Visibility as ObjVisibility,
};
use wz_target::Arch;

use crate::enc::{
    A64Inst, AddrMode, Assembler, CcmpRhs, Cond, Gpr, Label, LogicImmOp, RelocKind, Size, SymRef,
    VReg as PhysVReg, materialize_imm64,
};
use crate::isel::asm::{
    parse_cond_code, parse_fixed_asm_statement, parse_fixed_gpr, split_asm_operands,
};
use crate::vcode::{AsmDataReg, AsmFpr, AsmGpr, AsmMemOff, AsmRhs, AsmStep, AsmUnOp, MemOp};
use crate::{CodegenError, FxHashMap};

/// One function symbol assembled from a module-level `global_asm!` block.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section_override: Option<String>,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub unwind: Option<UnwindRecord>,
}

/// One static data object (or zero-byte section anchor) assembled from a module-level
/// `global_asm!` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmData {
    pub sym: SymRef,
    pub name: String,
    pub linkage: ObjLinkage,
    pub visibility: ObjVisibility,
    pub section: ObjSectionKind,
    pub section_override: Option<String>,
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

/// Complete assembled output of all `module.global_asm` blocks.
#[derive(Clone, Debug, Default)]
pub struct GlobalAsmOutput {
    pub functions: Vec<GlobalAsmFunction>,
    pub function_aliases: Vec<GlobalAsmFunctionAlias>,
    pub data: Vec<GlobalAsmData>,
    pub externs: Vec<GlobalAsmExtern>,
    pub weak_extern_syms: Vec<SymRef>,
}

#[derive(Clone, Debug)]
enum FuncStmt {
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
    TestBit {
        rt: Gpr,
        bit: u8,
        nonzero: bool,
        target: BranchTarget,
    },
    Literal(u32, BranchTarget),
    Page(Gpr, String),
    RelocInst { inst: A64Inst, kind: RelocKind, sym: String },
    Step(AsmStep),
}

#[derive(Clone, Debug)]
enum BranchTarget {
    Numeric { num: u32, forward: bool },
    Symbol(String),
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

#[path = "global_asm_coff.rs"]
mod coff;
mod instruction;
use instruction::parse_inst_stmt;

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
        AsmStep::DataProc3(op, size, rd, rn, rm, ra) => a.emit(A64Inst::DataProc3 {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
            ra: fixed_gpr(ra)?,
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
        AsmStep::VecIndexed(op, arr, rd, rn, rm, index) => {
            a.emit(A64Inst::VecIndexed {
                op,
                arr,
                rd: fixed_fpr(rd)?,
                rn: fixed_fpr(rn)?,
                rm: fixed_fpr(rm)?,
                index,
            });
        }
        AsmStep::VecDupElem(arr, rd, rn, index) => {
            a.emit(A64Inst::VecDupElement {
                arr,
                rd: fixed_fpr(rd)?,
                rn: fixed_fpr(rn)?,
                index,
            });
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
            a.emit(A64Inst::RawWord(base_word | fixed_gpr(rt)?.hw()))
        }
        AsmStep::RawGpr { base_word, rn, rd } => {
            let rd = rd.map(fixed_gpr).transpose()?.map_or(0, |g| g.hw());
            a.emit(A64Inst::RawWord(base_word | (fixed_gpr(rn)?.hw() << 5) | rd));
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
        AsmStep::Label(_) | AsmStep::BranchSym(_) | AsmStep::CallSym(_)
        | AsmStep::AdrpSym { .. } | AsmStep::AddPageOffSym { .. } | AsmStep::ReferenceSym(_) | AsmStep::Align(_) | AsmStep::Deferred(_)
        | AsmStep::Branch { .. }
        | AsmStep::Bl { .. }
        | AsmStep::Cbz { .. }
        | AsmStep::Adr { .. } => {
            return Err(CodegenError::unsupported("global_asm internal control step"));
        }
    }
    Ok(())
}

struct Arm64AsmEmitter;

impl ArchAsmEmitter for Arm64AsmEmitter {
    fn arch(&self) -> Arch {
        Arch::AArch64
    }

    fn default_syntax(&self) -> SyntaxMode {
        SyntaxMode::Intel
    }

    fn default_text_align(&self) -> u32 {
        4
    }

    fn assemble_function(
        &mut self,
        input: &FunctionAsmInput<'_>,
        resolver: &mut dyn SymbolResolver,
    ) -> Result<AssembledFunctionBody, AsmError> {
        let mut a = Assembler::new();
        let mut numeric_defs: Vec<(u32, usize, Label)> = Vec::new();
        let mut local_defs: FxHashMap<String, Label> = FxHashMap::default();

        for (idx, ev) in input.events.iter().enumerate() {
            match ev {
                FnEvent::NumericLabel(num) => {
                    numeric_defs.push((*num, idx, a.new_label()));
                }
                FnEvent::LocalLabel(name) => {
                    if local_defs.contains_key(name) {
                        return Err(AsmError::new(format!(
                            "duplicate local label `{name}` in `{}`",
                            input.name
                        )));
                    }
                    local_defs.insert(name.clone(), a.new_label());
                }
                _ => {}
            }
        }

        let find_numeric = |num: u32, forward: bool, pos: usize| -> Result<Label, AsmError> {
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
                AsmError::new(format!(
                    "undefined numeric label `{num}{dir}` in `{}`",
                    input.name
                ))
            })
        };

        let mut num_cursor = 0usize;
        for (idx, ev) in input.events.iter().enumerate() {
            a.mark_debug_inst(idx as u32);
            match ev {
                FnEvent::NumericLabel(_) => {
                    let (_, _, lbl) = numeric_defs[num_cursor];
                    num_cursor += 1;
                    a.bind(lbl);
                }
                FnEvent::LocalLabel(name) => {
                    a.bind(local_defs[name]);
                }
                FnEvent::Align { align, .. } => {
                    a.align((*align).max(4));
                }
                FnEvent::RawBytes(bytes) => {
                    if bytes.len() % 4 != 0 {
                        return Err(AsmError::unsupported(
                            "AArch64 .text raw bytes must be 4-byte aligned",
                        ));
                    }
                    for chunk in bytes.as_chunks::<4>().0 {
                        let word = u32::from_le_bytes(*chunk);
                        a.emit(A64Inst::RawWord(word));
                    }
                }
                FnEvent::Cfi(_) | FnEvent::Seh(_) => {}
                FnEvent::Instruction { raw_stmt, .. } => {
                    let parsed = parse_inst_stmt(raw_stmt)
                        .map_err(|e| AsmError::new(e.to_string()))?;
                    match parsed {
                        FuncStmt::Branch { cond, target } => match target {
                            BranchTarget::Numeric { num, forward } => {
                                let lbl = find_numeric(num, forward, idx)?;
                                match cond {
                                    Some(c) => a.b_cond(c, lbl),
                                    None => a.b(lbl),
                                }
                            }
                            BranchTarget::Symbol(name) => {
                                if let Some(&lbl) = local_defs.get(&name) {
                                    match cond {
                                        Some(c) => a.b_cond(c, lbl),
                                        None => a.b(lbl),
                                    }
                                } else if cond.is_none() {
                                    let target_sym = SymRef(resolver.resolve(&name).0);
                                    a.emit_reloc(
                                        A64Inst::B { offset: 0 },
                                        RelocKind::Branch26,
                                        target_sym,
                                        0,
                                    );
                                } else {
                                    return Err(AsmError::unsupported(format!(
                                        "conditional branch to external symbol `{name}`"
                                    )));
                                }
                            }
                        },
                        FuncStmt::Bl { target } => match target {
                            BranchTarget::Numeric { num, forward } => {
                                let lbl = find_numeric(num, forward, idx)?;
                                a.bl(lbl);
                            }
                            BranchTarget::Symbol(name) => {
                                if let Some(&lbl) = local_defs.get(&name) {
                                    a.bl(lbl);
                                } else {
                                    let target_sym = SymRef(resolver.resolve(&name).0);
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
                                    find_numeric(num, forward, idx)?
                                }
                                BranchTarget::Symbol(name) => {
                                    *local_defs.get(&name).ok_or_else(|| {
                                        AsmError::unsupported(format!(
                                            "cbz/cbnz to non-local symbol `{name}`"
                                        ))
                                    })?
                                }
                            };
                            if nonzero {
                                a.cbnz(size, rt, lbl);
                            } else {
                                a.cbz(size, rt, lbl);
                            }
                        }
                        FuncStmt::RelocInst { inst, kind, sym } => {
                            if local_defs.contains_key(&sym) {
                                return Err(AsmError::unsupported("expected a relocatable symbol"));
                            }
                            let target = SymRef(resolver.resolve(&sym).0);
                            a.emit_reloc(inst, kind, target, 0);
                        }
                        FuncStmt::Page(rd, name) => {
                            if local_defs.contains_key(&name) {
                                return Err(AsmError::unsupported(
                                    "adrp requires a relocatable symbol",
                                ));
                            }
                            let sym = SymRef(resolver.resolve(&name).0);
                            a.adrp_sym(rd, sym, 0);
                        }
                        FuncStmt::Adr { rd, target } => {
                            let lbl = resolve_local_target(&target, idx, &local_defs, &find_numeric)?;
                            a.adr(rd, lbl);
                        }
                        FuncStmt::Literal(word, target) => {
                            let lbl = resolve_local_target(&target, idx, &local_defs, &find_numeric)?;
                            a.literal_label(word, lbl);
                        }
                        FuncStmt::TestBit {
                            rt,
                            bit,
                            nonzero,
                            target,
                        } => {
                            let lbl = resolve_local_target(&target, idx, &local_defs, &find_numeric)?;
                            if nonzero {
                                a.tbnz(rt, bit, lbl);
                            } else {
                                a.tbz(rt, bit, lbl);
                            }
                        }
                        FuncStmt::Step(step) => {
                            emit_fixed_step(&mut a, &step)
                                .map_err(|e| AsmError::new(e.to_string()))?;
                        }
                    }
                }
            }
        }

        let assembled = a.finish().map_err(|e| {
            AsmError::new(format!("wz-arm64: global_asm `{}` failed: {e}", input.name))
        })?;
        let mut event_offsets = vec![assembled.code.len() as u32; input.events.len()];
        let mut has_off = vec![false; input.events.len()];
        for (ev_id, off) in &assembled.debug_offsets {
            if let Some(slot) = event_offsets.get_mut(*ev_id as usize) {
                *slot = *off;
                has_off[*ev_id as usize] = true;
            }
        }
        // `debug_offsets` keeps the last event id at each byte offset; propagate backwards
        // so zero-width events (labels, `.cfi_*`) share the offset of the next emitted byte.
        let mut next_off = assembled.code.len() as u32;
        for idx in (0..input.events.len()).rev() {
            if has_off[idx] {
                next_off = event_offsets[idx];
            } else {
                event_offsets[idx] = next_off;
            }
        }
        let relocs = assembled.obj_relocs_for(input.target.object_format());
        let align = input.align.max(assembled.align);

        Ok(AssembledFunctionBody {
            bytes: assembled.code,
            align,
            relocs,
            event_offsets,
        })
    }
}

fn resolve_local_target(
    target: &BranchTarget,
    idx: usize,
    local_defs: &FxHashMap<String, Label>,
    find_numeric: &dyn Fn(u32, bool, usize) -> Result<Label, AsmError>,
) -> Result<Label, AsmError> {
    match target {
        BranchTarget::Numeric { num, forward } => find_numeric(*num, *forward, idx),
        BranchTarget::Symbol(name) => local_defs.get(name).copied().ok_or_else(|| {
            AsmError::unsupported(format!("PC-relative reference to non-local symbol `{name}`"))
        }),
    }
}

/// Assembles all non-empty `module.global_asm` blocks into AArch64 functions and any
/// additional external symbols referenced solely by `global_asm!`.
pub(crate) fn assemble_global_asm(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<(Vec<GlobalAsmFunction>, Vec<GlobalAsmExtern>), CodegenError> {
    let out = assemble_global_asm_full(module, func_syms, data_syms, next_sym)?;
    Ok((out.functions, out.externs))
}

/// Assembles all non-empty `module.global_asm` blocks into AArch64 functions, static data
/// objects, external symbols, and weak-extern markers via the shared [`wz_asm`] driver.
pub fn assemble_global_asm_full(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<GlobalAsmOutput, CodegenError> {
    assemble_global_asm_with_extern_data(module, func_syms, data_syms, &[], next_sym)
}

pub(crate) fn assemble_global_asm_with_extern_data(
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

    let mut emitter = Arm64AsmEmitter;
    let out = driver_assemble_global_asm(
        &module.global_asm,
        module.target,
        &existing,
        next_sym,
        &mut emitter,
    )
    .map_err(|e| CodegenError::new(format!("wz-arm64: global_asm failed: {e}")))?;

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
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(pf_words, vec![0xf980_0000, 0xd65f_03c0]);

        let bootstrap = &compiled.global_asm_functions[1];
        assert_eq!(bootstrap.name, "_bootstrap_green_task");
        let bs_words: Vec<u32> = bootstrap
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(bs_words.len(), 4);
        assert_eq!(bs_words[3], 0xd65f_02a0);

        let swap = &compiled.global_asm_functions[2];
        assert_eq!(swap.name, "_swap_registers");
        assert_eq!(swap.sym, func_syms[swap_ext.index()]);
        let sw_words: Vec<u32> = swap
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(sw_words.len(), 26);
        assert!(sw_words.contains(&0x6d07_2408));
        assert!(sw_words.contains(&0x6d4a_3c2e));
        assert_eq!(*sw_words.last().unwrap(), 0xd61f_03c0);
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
    fn assembles_ctor_macho_pushsection_and_roundtrips_through_wz_obj() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags};
        use wz_ir::DataSection;
        use wz_obj::{
            DataObject as ObjDataObject, ObjSymbolId, ObjectModule, ObjectOptions,
            RelocKind as ObjRelocKind, SectionKind as ObjSectionKind, SymbolDecl, SymbolKind,
            write_object,
        };

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let anchor_id = m.add_data_object("ctor_ap_1_0_15", 8, DataSection::Data, Vec::new());
        let ctor_block = concat!(
            ".pushsection __DATA,__ctor_force,regular,no_dead_strip\n",
            ".p2align 3\n",
            ".quad _ctor_ap_1_0_15\n",
            ".popsection\n",
        );
        m.global_asm.push(ctor_block.to_owned());
        m.global_asm.push(ctor_block.to_owned());

        let data_syms = [crate::enc::SymRef(1)];
        let mut next_sym = 2u32;
        let out = super::assemble_global_asm_full(&m, &[], &data_syms, &mut next_sym)
            .expect("ctor Mach-O .pushsection global_asm must assemble cleanly");

        assert!(out.functions.is_empty());
        assert!(out.externs.is_empty());
        assert!(out.weak_extern_syms.is_empty());
        assert_eq!(out.data.len(), 2);

        for (i, d) in out.data.iter().enumerate() {
            assert_eq!(d.name, format!("l__wz_gasm_data_{i}"));
            assert_eq!(d.linkage, ObjLinkage::Local);
            assert_eq!(d.section, ObjSectionKind::Data);
            assert_eq!(
                d.section_override.as_deref(),
                Some("__DATA,__ctor_force,regular,no_dead_strip")
            );
            assert_eq!(d.align, 8);
            assert_eq!(d.bytes, vec![0u8; 8]);
            assert!(d.retained);
            assert_eq!(d.relocs.len(), 1);
            assert_eq!(d.relocs[0].offset, 0);
            assert_eq!(d.relocs[0].symbol, ObjSymbolId(data_syms[anchor_id.index()].0));
            assert_eq!(d.relocs[0].kind, ObjRelocKind::Abs64);
            assert_eq!(d.relocs[0].addend, 0);
        }

        let mut obj = ObjectModule::new(target);
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(data_syms[0].0),
            name: "ctor_ap_1_0_15".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: false,
        });
        for gd in out.data {
            if gd.retained {
                obj.retained_symbols.push(ObjSymbolId(gd.sym.0));
            }
            obj.data.push(ObjDataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(gd.sym.0),
                    name: gd.name,
                    linkage: gd.linkage,
                    visibility: gd.visibility,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: true,
                },
                section: gd.section,
                bytes: gd.bytes,
                zero_fill_len: gd.zero_fill_len,
                align: gd.align,
                relocs: gd.relocs,
                address_significant: true,
                comdat: None,
                section_override: gd.section_override,
            });
        }
        let bytes = write_object(&target, &obj, &ObjectOptions::default())
            .expect("Mach-O wz-obj emission must succeed");
        let parsed = object::File::parse(&*bytes).expect("Mach-O must parse");
        let sec = parsed
            .sections()
            .find(|s| s.name() == Ok("__ctor_force") && s.segment_name() == Ok(Some("__DATA")))
            .expect("__DATA,__ctor_force section must exist");
        assert_eq!(sec.size(), 16);
        assert_eq!(sec.align(), 8);
        if let SectionFlags::MachO { flags } = sec.flags() {
            assert_ne!(flags & object::macho::S_ATTR_NO_DEAD_STRIP, 0);
        } else {
            panic!("expected Mach-O section flags");
        }
        let relocs: Vec<_> = sec.relocations().collect();
        assert_eq!(relocs.len(), 2);
        for (_, r) in relocs {
            let object::RelocationTarget::Symbol(sym_idx) = r.target() else {
                panic!("expected symbol relocation target");
            };
            let sym = parsed.symbol_by_index(sym_idx).unwrap();
            assert_eq!(sym.name(), Ok("_ctor_ap_1_0_15"));
        }
    }

    #[test]
    fn assembles_link_section_elf_weak_anchor_and_roundtrips_through_wz_obj() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags};
        use wz_ir::DataSection;
        use wz_obj::{
            DataObject as ObjDataObject, ObjSymbolId, ObjectModule, ObjectOptions,
            SectionKind as ObjSectionKind, SymbolDecl, SymbolKind, write_object,
        };

        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let start_id = m.add_data_object(
            "__start__data_link_section_ctor",
            1,
            DataSection::Rodata,
            Vec::new(),
        );
        m.global_asm.push(
            concat!(
                ".weak __start__data_link_section_ctor\n",
                ".weak __stop__data_link_section_ctor\n",
                ".pushsection _data_link_section_ctor,\"aR\",%progbits,unique,4026531840\n",
                ".popsection\n",
            )
            .to_owned(),
        );

        let data_syms = [crate::enc::SymRef(1)];
        let mut next_sym = 2u32;
        let out = super::assemble_global_asm_full(&m, &[], &data_syms, &mut next_sym)
            .expect("link-section ELF .pushsection must assemble cleanly");

        assert!(out.functions.is_empty());
        assert_eq!(out.weak_extern_syms, vec![data_syms[start_id.index()]]);
        assert_eq!(out.externs.len(), 1);
        assert_eq!(out.externs[0].name, "__stop__data_link_section_ctor");
        assert!(out.externs[0].weak_import);
        assert_eq!(out.data.len(), 1);
        let anchor = &out.data[0];
        assert_eq!(anchor.section, ObjSectionKind::Rodata);
        assert_eq!(
            anchor.section_override.as_deref(),
            Some("_data_link_section_ctor")
        );
        assert!(anchor.bytes.is_empty());
        assert!(anchor.retained);

        let mut obj = ObjectModule::new(target);
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(data_syms[0].0),
            name: "__start__data_link_section_ctor".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: true,
            verbatim_name: true,
        });
        for ext in out.externs {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(ext.sym.0),
                name: ext.name,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: ext.weak_import,
                verbatim_name: true,
            });
        }
        for gd in out.data {
            if gd.retained {
                obj.retained_symbols.push(ObjSymbolId(gd.sym.0));
            }
            obj.data.push(ObjDataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(gd.sym.0),
                    name: gd.name,
                    linkage: gd.linkage,
                    visibility: gd.visibility,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: true,
                },
                section: gd.section,
                bytes: gd.bytes,
                zero_fill_len: gd.zero_fill_len,
                align: gd.align,
                relocs: gd.relocs,
                address_significant: false,
                comdat: None,
                section_override: gd.section_override,
            });
        }
        let bytes = write_object(&target, &obj, &ObjectOptions::default())
            .expect("ELF wz-obj emission must succeed");
        let parsed = object::File::parse(&*bytes).expect("ELF must parse");
        let sec = parsed
            .sections()
            .find(|s| s.name() == Ok("_data_link_section_ctor"))
            .expect("anchor section must exist in ELF");
        assert_eq!(sec.size(), 0);
        if let SectionFlags::Elf { sh_flags } = sec.flags() {
            assert_ne!(sh_flags & u64::from(object::elf::SHF_ALLOC), 0);
            assert_ne!(sh_flags & u64::from(object::elf::SHF_GNU_RETAIN), 0);
            assert_eq!(sh_flags & u64::from(object::elf::SHF_WRITE), 0);
        } else {
            panic!("expected ELF section flags");
        }
        assert!(parsed.symbols().find(|s| s.name() == Ok("__start__data_link_section_ctor")).unwrap().is_weak());
        assert!(parsed.symbols().find(|s| s.name() == Ok("__stop__data_link_section_ctor")).unwrap().is_weak());
    }

    #[test]
    fn assembles_nested_pushsection_popsection_previous_and_data_directives() {
        use wz_obj::{RelocKind as ObjRelocKind, SectionKind as ObjSectionKind};

        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        m.global_asm.push(
            r#"
.pushsection .text.__rust_probestack,"ax",%progbits
.globl __rust_probestack
.hidden __rust_probestack
__rust_probestack:
    ret
.pushsection .rodata
.p2align 3
.globl my_blob
my_blob:
    .byte 0x11, 0x22
    .2byte 0x4433
    .4byte ext_target + 4
    .8byte ext_target - 8
    .asciz "hi\n"
    .p2align 3, 0xff
    .zero 4, 0xaa
.popsection
.globl __rust_probestack_2
__rust_probestack_2:
    nop
    ret
.popsection

.bss
.p2align 4
zero_buf:
    .zero 32
.previous
after_prev_fn:
    ret
"#
            .to_owned(),
        );

        let mut next_sym = 0u32;
        let out = super::assemble_global_asm_full(&m, &[], &[], &mut next_sym)
            .expect("nested pushsection/popsection/previous/data must assemble cleanly");

        assert_eq!(out.functions.len(), 3);
        assert_eq!(out.functions[0].name, "__rust_probestack");
        assert_eq!(
            out.functions[0].section_override.as_deref(),
            Some(".text.__rust_probestack")
        );
        assert_eq!(out.functions[0].linkage, ObjLinkage::Global);
        assert_eq!(out.functions[0].visibility, ObjVisibility::Hidden);
        assert_eq!(out.functions[1].name, "__rust_probestack_2");
        assert_eq!(out.functions[2].name, "after_prev_fn");
        assert_eq!(out.functions[2].section_override, None);

        assert_eq!(out.data.len(), 2);
        let blob = &out.data[0];
        assert_eq!(blob.name, "my_blob");
        assert_eq!(blob.section, ObjSectionKind::Rodata);
        assert_eq!(blob.align, 8);
        assert_eq!(
            blob.bytes,
            vec![
                0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'h', b'i', b'\n', 0,
                0xff, 0xff, 0xff, 0xff, 0xaa, 0xaa, 0xaa, 0xaa
            ]
        );
        assert_eq!(blob.relocs.len(), 2);
        assert_eq!(blob.relocs[0].offset, 4);
        assert_eq!(blob.relocs[0].kind, ObjRelocKind::Abs32);
        assert_eq!(blob.relocs[0].addend, 4);
        assert_eq!(blob.relocs[1].offset, 8);
        assert_eq!(blob.relocs[1].kind, ObjRelocKind::Abs64);
        assert_eq!(blob.relocs[1].addend, -8);

        let bss = &out.data[1];
        assert_eq!(bss.name, "zero_buf");
        assert_eq!(bss.section, ObjSectionKind::Bss);
        assert!(bss.bytes.is_empty());
        assert_eq!(bss.zero_fill_len, 32);
        assert_eq!(bss.align, 16);
    }

    #[test]
    fn corosensei_macho_alt_entry_and_cfi_interior_symbol() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![], vec![], CallingConv::AppleAapcs64);
        let entry_ext = m.declare_extern_func("stack_init_trampoline", sig);
        let ret_data = m.add_data_object(
            "stack_init_trampoline_return",
            1,
            wz_ir::DataSection::Rodata,
            Vec::new(),
        );
        m.global_asm.push(
            r#"
.balign 4
.globl _stack_init_trampoline
.private_extern _stack_init_trampoline
_stack_init_trampoline:
    .cfi_startproc
    stp x29, lr, [sp, #-32]!
    adr lr, 0f
    br x3
0:
.alt_entry _stack_init_trampoline_return
.globl _stack_init_trampoline_return
.private_extern _stack_init_trampoline_return
_stack_init_trampoline_return:
    brk #0
    .cfi_endproc
"#
            .to_owned(),
        );
        let func_syms = [crate::enc::SymRef(0)];
        let data_syms = [crate::enc::SymRef(1)];
        let extern_data = [true];
        let mut next_sym = 2u32;
        let out = super::assemble_global_asm_with_extern_data(
            &m,
            &func_syms,
            &data_syms,
            &extern_data,
            &mut next_sym,
        )
        .expect("corosensei Mach-O .alt_entry trampoline must assemble cleanly");
        assert_eq!(out.functions.len(), 1);
        assert_eq!(out.functions[0].sym, func_syms[entry_ext.index()]);
        assert_eq!(out.functions[0].bytes.len(), 16);
        assert_eq!(out.function_aliases.len(), 1);
        let alias = &out.function_aliases[0];
        assert_eq!(alias.name, "_stack_init_trampoline_return");
        assert_eq!(alias.sym, wz_obj::ObjSymbolId(data_syms[ret_data.index()].0));
        assert_eq!(
            alias.target,
            wz_obj::ObjSymbolId(func_syms[entry_ext.index()].0)
        );
        assert_eq!(alias.offset, 12);
        assert!(alias.alt_entry);
        assert_eq!(alias.visibility, ObjVisibility::Hidden);
    }
}

#[cfg(test)]
#[path = "global_asm_tests_ext.rs"]
mod global_asm_tests_ext;
