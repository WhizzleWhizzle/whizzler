//! Virtual-register x86-64 machine code (`VCode`), instruction descriptors
//! (`MInst`, `MKind`), and `wz_regalloc::MachineFunc` implementation
//! (`07-wz-x86_64.md` §2–§3).
//!
//! # `wz-regalloc` Structural Invariants
//! - Blocks are stored in reverse post-order (`0` is entry, no preds/phis).
//! - Critical edges are split prior to lowering into `VCode`.
//! - No terminator instruction may `Def` or `EarlyClobber` any register
//!   (call/invoke outputs are defined via [`MKind::FixedDefs`] at the head of
//!   the normal continuation block).
//! - All single-successor and zero-operand terminators (`Jmp`, `Ret`,
//!   `TailCallDirect`, `TailCallIndirect`, `Trap`, `Ud2`) carry **zero operands**
//!   (return / tail-call argument registers are pinned by an immediately
//!   preceding [`MKind::FixedUses`] pseudo).

use wz_ir::{AtomicOrder, AtomicRmwOp, FCmpPred, ICmpPred, LaneType, TrapCode};
use wz_regalloc::{
    AllocOutput, Block, Constraint, Edit, Inst, InstRange, MachineFunc, Operand, PReg, RegClass,
    RematKind, VReg,
};
use wz_target::CallingConv;

use crate::enc::regs::{Cc, Gpr, GprSize, LabelId, Scale, Segment, SymRef, SymReloc, VecReg, VecWidth};
use crate::simd::ShufflePlan;

#[path = "vcode_asm.rs"]
mod vcode_asm;
pub use vcode_asm::*;

/// Machine basic block index (dense RPO index matching `wz_regalloc::Block`).
pub type MBlock = u32;

/// First-class `EFLAGS.CF` producer/consumer token for zero-roundtrip multi-limb
/// `add`/`adc` and `sub`/`sbb` carry chains (`07-wz-x86_64.md` §3.3).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FlagToken(pub u32);

/// Virtual addressing mode for memory operands and `lea`.
///
/// Register fields index into the enclosing [`MInst`]'s operand slice.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VAddr {
    /// `[ops[base_op] + disp]`.
    BaseDisp {
        base_op: u8,
        disp: i32,
        seg: Option<Segment>,
    },
    /// `[ops[base_op] + ops[index_op] * scale + disp]`.
    BaseIndexDisp {
        base_op: u8,
        index_op: u8,
        scale: Scale,
        disp: i32,
        seg: Option<Segment>,
    },
    /// Frame stack slot `slot` + `disp` (`rbp`- or `rsp`-relative resolved during frame emission).
    FrameSlot { slot: u32, disp: i32 },
    /// Outgoing call stack-argument area `[rsp + disp]`.
    OutArg { disp: i32 },
    /// Incoming caller stack-argument area (`disp` relative to caller outgoing `[rsp + disp]`).
    InArg { disp: i32 },
    /// PC-relative function-local label `[rip + label + addend]`.
    RipLabel { label: LabelId, addend: i32 },
    /// PC-relative external/object symbol `[rip + sym + addend]`.
    RipSym {
        sym: SymRef,
        reloc: SymReloc,
        addend: i64,
    },
}

/// Binary scalar integer ALU operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Imul,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

/// Unary scalar integer operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum UnaryOp {
    Neg,
    Not,
    Bswap,
    Bsf,
    Bsr,
    Popcnt,
    Lzcnt,
    Tzcnt,
}

/// BMI1 bit-manipulation operations (`07-wz-x86_64.md` §3.1).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Bmi1Op {
    Andn,
    Blsi,
    Blsr,
    Blsmsk,
    Tzcnt,
    Bextr,
}

/// BMI2 flag-preserving bit-manipulation and wide-multiply operations (`07-wz-x86_64.md` §3.1).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Bmi2Op {
    Mulx,
    Shlx,
    Shrx,
    Sarx,
    Bzhi,
    Pdep,
    Pext,
    Rorx { imm: u8 },
}

/// Single-bit read-modify-write memory operation (`bts`/`btr`/`btc`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BitMemOp {
    Set,
    Reset,
    Complement,
}

/// Scalar SSE/AVX floating-point arithmetic operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ScalarFpOp {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Min,
    Max,
    /// Raw hardware `(v)minss`/`(v)minsd` (`(lhs < rhs) ? lhs : rhs`, returning `rhs` on NaN/`±0.0`).
    HwMin,
    /// Raw hardware `(v)maxss`/`(v)maxsd` (`(lhs > rhs) ? lhs : rhs`, returning `rhs` on NaN/`±0.0`).
    HwMax,
    Fma,
    Neg,
    Abs,
    Ceil,
    Floor,
    Trunc,
    Nearest,
}

/// Scalar floating-point / integer / bitwise register conversions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ScalarCvtKind {
    F32ToF64,
    F64ToF32,
    I32ToF32,
    I64ToF32,
    I32ToF64,
    I64ToF64,
    F32ToI32,
    F32ToI64,
    F64ToI32,
    F64ToI64,
    GprToXmm32,
    GprToXmm64,
    XmmToGpr32,
    XmmToGpr64,
    F16ToF32,
    F32ToF16,
}

/// Packed SIMD vector arithmetic & bitwise operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VecArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    UMin,
    UMax,
    AddSatS,
    AddSatU,
    SubSatS,
    SubSatU,
    And,
    Or,
    Xor,
    AndNot,
    Shl,
    LShr,
    AShr,
    Sqrt,
    Fma,
    Neg,
    Not,
    Abs,
    Swizzle,
    SwizzleInLane16,
    SwizzleVpermd,
    MulLow32To64,
    MulLowS32To64,
    Floor,
    Ceil,
    Trunc,
    Round,
    ConcatHalves,
    ExtractLo128,
    ExtractHi128,
}

/// Vector lane comparison predicate (integer or IEEE-754 floating-point).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VecCmpPred {
    Int(ICmpPred),
    Float(FCmpPred),
}

/// Horizontal vector reduction operations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VecReduceOp {
    Add,
    Min,
    Max,
    UMin,
    UMax,
    And,
    Or,
    Xor,
}

/// Compact PIC jump-table payload with `0..=3` peeled outlier branches (`07-wz-x86_64.md` §3.4).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SwitchJumpTableData {
    /// Inclusive lower bound of the dense core cluster.
    pub core_lo: i64,
    /// Inclusive upper bound of the dense core cluster.
    pub core_hi: i64,
    /// `0..=3` distant sparse outliers peeled into upfront `cmp; je` branches.
    pub outliers: Vec<(i64, MBlock)>,
    /// Dense core targets indexed by `(key - core_lo) as usize` (length `core_hi - core_lo + 1`).
    pub targets: Vec<MBlock>,
    /// Fallback target when `key` matches neither any outlier nor `[core_lo, core_hi]`.
    pub default: MBlock,
}

/// 128-bit integer switch terminator payload (`ops[0]` = `lo`, `ops[1]` = `hi`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Switch128Data {
    pub cases: Vec<(u128, MBlock)>,
    pub default: MBlock,
}

/// Thread-local storage lowering model for [`MKind::TlsAddr`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TlsModel {
    /// ELF64 General-Dynamic (PIC/shared-library safe; linker-relaxable to LE/IE):
    /// `data16 lea rdi, [rip + sym@TLSGD]; data16 data16 rex.W call __tls_get_addr@PLT` (result in `rax`).
    ElfGd { tls_get_addr: SymRef },
    /// ELF64 Local-Exec: `mov dst, fs:[0]; lea dst, [dst + sym@TPOFF]`.
    ElfLe,
    /// ELF64 Initial-Exec: `mov dst, fs:[0]; add dst, [rip + sym@GOTTPOFF]`.
    ElfIe,
    /// Intel macOS Mach-O TLV: `mov rdi, [rip + sym@TLVP]; call [rdi]` (result in `rax`).
    MachoTlv,
    /// Win64 PE/COFF TLS: `mov r10d, [rip + _tls_index]; mov dst, gs:[0x58]; mov dst, [dst + r10*8]; lea dst, [dst + sym@SECREL32]`.
    CoffWin64 { tls_index: SymRef },
}

/// Variadic function prologue / `va_start` metadata stored on [`VCode`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VariadicPrologueInfo {
    /// SysV64: 176B reg-save area (`6*8` GP + `8*16` XMM) and 24B `__va_list_tag`.
    SysV64 {
        fixed_gp: u8,
        fixed_xmm: u8,
        fixed_stack_offset: u32,
    },
    /// Win64: home `rcx/rdx/r8/r9` into caller shadow space; `va_list` is a `char*`.
    Win64 {
        fixed_slots: u8,
        fixed_stack_offset: u32,
    },
}

/// Reference to a physical GPR in a parsed inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmRegRef {
    /// Allocated GPR at operand index `op_idx` of the enclosing [`MInst`].
    Op(u16),
    /// Literal physical GPR written directly in the assembly template.
    Fixed(Gpr),
}

/// Reference to a physical vector register (`xmm`/`ymm`/`zmm`) in a parsed inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmVecRegRef {
    /// Allocated vector register at operand index `op_idx` of the enclosing [`MInst`].
    Op(u16),
    /// Literal physical vector register written directly in the assembly template.
    Fixed(VecReg),
}

/// Parsed operand of an x86-64 inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmOperand {
    Reg {
        reg: AsmRegRef,
        size: GprSize,
    },
    VecReg {
        reg: AsmVecRegRef,
        width: VecWidth,
    },
    Imm(i64),
    MemBaseDisp {
        base: AsmRegRef,
        disp: i32,
        size: Option<GprSize>,
    },
}

/// Zero-operand x86-64 inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmZeroOp {
    Nop,
    Pause,
    Mfence,
    Lfence,
    Sfence,
    Ud2,
    Int3,
    Cpuid,
    Rdtsc,
    Rdtscp,
    Xgetbv,
    Cld,
    Std,
    Vzeroupper,
}

/// One-operand x86-64 inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmUnOp {
    Inc,
    Dec,
    Neg,
    Not,
    Bswap,
    Push,
    Pop,
    Div,
    Idiv,
    Mul,
    Imul,
}

/// Legacy Group 1 prefixes attached to an x86-64 inline assembly instruction.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct AsmPrefixes {
    pub lock: bool,
    pub xacquire: bool,
    pub xrelease: bool,
}

impl AsmPrefixes {
    pub const fn is_empty(self) -> bool {
        !self.lock && !self.xacquire && !self.xrelease
    }

    pub const fn hle_byte(self) -> Option<u8> {
        if self.xacquire {
            Some(0xF2)
        } else if self.xrelease {
            Some(0xF3)
        } else {
            None
        }
    }
}

/// Two-operand x86-64 inline assembly instruction (normalized to Intel `dst, src` order).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmBinOp {
    Mov,
    Xor,
    Add,
    Sub,
    And,
    Or,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
    Popcnt,
    Lzcnt,
    Tzcnt,
    Bsf,
    Bsr,
    Bts,
    Btr,
    Btc,
    Xchg,
    Xadd,
    Cmpxchg,
    Cmp,
    Test,
    Imul,
    Lea,
}

/// Two-operand x86-64 SSE2/AVX vector inline assembly instruction (normalized to Intel `dst, src` order).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmVecBinOp {
    Pcmpeqb,
    Pcmpeqw,
    Pcmpeqd,
    Pcmpeqq,
    Pxor,
    Por,
    Pand,
    Pandn,
    Paddb,
    Paddw,
    Paddd,
    Paddq,
    Psubb,
    Psubw,
    Psubd,
    Psubq,
    Pmulhuw,
    Pmulhw,
    Pmaddwd,
    Pmaddubsw,
    Psadbw,
    Packsswb,
    Packuswb,
    Packssdw,
    Packusdw,
    Pshufb,
    Sha1nexte,
    Sha1msg1,
    Sha1msg2,
    Sha256msg1,
    Sha256msg2,
    Sha256rnds2,
    Movdqa,
    Movdqu,
    Movaps,
    Movups,
    Movsd,
    Movss,
    Addss,
    Addsd,
    Subss,
    Subsd,
    Mulss,
    Mulsd,
    Divss,
    Divsd,
    Sqrtss,
    Sqrtsd,
    Minss,
    Minsd,
    Maxss,
    Maxsd,
    Ucomiss,
    Ucomisd,
    Minps,
    Maxps,
    Cvtps2dq,
    Phminposuw,
    Pmulhrsw,
    Vcvtps2dq,
    Pmovmskb,
    Vmovdqa,
    Vmovdqu,
    Vmovaps,
    Vmovups,
    Vpmovmskb,
}

/// Three-operand x86-64 VEX/FMA3 vector inline assembly instruction (normalized to Intel `dst, src1, src2` order).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmVecTernOp {
    Vpcmpeqb,
    Vpcmpeqw,
    Vpcmpeqd,
    Vpcmpeqq,
    Vpxor,
    Vpor,
    Vpand,
    Vpandn,
    Vpaddb,
    Vpaddw,
    Vpaddd,
    Vpaddq,
    Vpsubb,
    Vpsubw,
    Vpsubd,
    Vpsubq,
    Vpsadbw,
    Vpshufb,
    Vpmulh { unsigned: bool },
    Vpmadd { ub_sw: bool },
    Vpack { signed: bool, to_byte: bool },
    Vperm { float: bool },
    Vminps,
    Vmaxps,
    Vpmulhrsw,
    Vpermi2 { word: bool },
    Fma3 { opcode: u8, double: bool, scalar: bool },
}

/// Two-operand SSE/SHA/PCLMUL vector instruction with trailing `imm8` (`op dst, src, imm8`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmVecBinImmOp {
    Pclmulqdq,
    Sha1rnds4,
    Cmpps,
}

/// Three-operand VEX/EVEX vector instruction with trailing `imm8` (`op dst, src1, src2, imm8`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmVecTernImmOp {
    Vpclmulqdq,
}

/// One parsed x86-64 inline assembly instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AsmInst {
    Zero(AsmZeroOp),
    Int(u8),
    PushImm(i32),
    Unary {
        op: AsmUnOp,
        prefixes: AsmPrefixes,
        dst: AsmOperand,
        size: GprSize,
    },
    Binary {
        op: AsmBinOp,
        prefixes: AsmPrefixes,
        size: GprSize,
        dst: AsmOperand,
        src: AsmOperand,
    },
    Imul3 {
        size: GprSize,
        dst: AsmRegRef,
        src: AsmRegRef,
        imm: i32,
    },
    VecBinary {
        op: AsmVecBinOp,
        width: VecWidth,
        dst: AsmOperand,
        src: AsmOperand,
    },
    VecTernary {
        op: AsmVecTernOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        src2: AsmOperand,
    },
    VecBinaryImm {
        op: AsmVecBinImmOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src: AsmOperand,
        imm: u8,
    },
    VecTernaryImm {
        op: AsmVecTernImmOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        src2: AsmOperand,
        imm: u8,
    },
    /// 4-operand AMD FMA4 vector/scalar instruction (`vfmaddss`/`vfmaddsd`/`vfmaddps`/`vfmaddpd`, etc.).
    VecQuaternary {
        opcode: u8,
        width: VecWidth,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        src2: AsmVecRegRef,
        src3: AsmVecRegRef,
    },
    /// Table-driven extended SSE–AVX2, crypto, and scalar/system inline assembly instruction.
    Ext(crate::isel::asm_x86_ext::ExtAsmInst),
    /// Local label binding and control flow (`jmp`/`jcc`/`call`/`ret`).
    Cf(AsmCfInst),
    /// Extended x86-64 string, atomic, system, bit, BMI/ADX, and opmask-ALU instructions.
    Ext2(AsmExt2Inst),
    /// Core scalar/vector instruction using extended memory addressing (SIB, RIP-rel, `fs:`/`gs:`).
    MemOp(AsmMemInst),
}

/// Lowered x86-64 inline assembly payload attached to [`MKind::InlineAsm`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InlineAsmData {
    pub insts: Vec<AsmInst>,
    pub noreturn: bool,
}

/// Lowered x86-64 `asm_goto` / `asm_goto_with_outputs` payload attached to [`MKind::InlineAsmBr`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InlineAsmBrData {
    pub steps: Vec<crate::isel::asm::asm_br::AsmBrStep>,
    pub fallthrough: Option<MBlock>,
    pub label_targets: Vec<MBlock>,
    pub noreturn: bool,
    /// When `true`, all label jumps redirect to a post-asm local exit label so a trailing
    /// `MKind::Jmp` handles `EdgeOut` moves (used when a single-successor block has operands).
    pub local_exit: bool,
}

/// Lowered Itanium `LandingPad` clause.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ItaniumLpClause {
    /// `None` for `CatchAll`, `Some(sym)` for `Catch(sym)`.
    Catch(Option<SymRef>),
    /// Exception-specification filter list (`[]` for `UnwindAction::Terminate` / `nounwind`).
    Filter(Vec<SymRef>),
}

/// Lowered Itanium `LandingPad` descriptor for one IR landing-pad block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ItaniumLpDesc {
    pub is_cleanup: bool,
    pub clauses: Vec<ItaniumLpClause>,
}

/// x86-64 virtual machine instruction opcode and static metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MKind {
    // --- Scalar ALU, Immediates, BMI1/BMI2 & Carry Chains ---
    /// Register-register ALU op (2-address tied or 3-address).
    AluRR { op: AluOp, size: GprSize },
    /// Register-immediate ALU op (`imm32` sign-extended to 64-bit when `size == B64`).
    AluRI { op: AluOp, size: GprSize, imm: i32 },
    /// Unary scalar integer op (`neg`, `not`, `bswap`, `bsf`, `bsr`, `popcnt`, `lzcnt`, `tzcnt`).
    UnaryR { op: UnaryOp, size: GprSize },
    /// Double-precision variable shift by `cl` (`shld`/`shrd dst, src, cl`).
    /// Operands: `[use_any(dst_in), use_any(src), use_fixed(count, rcx), def_tied(dst_out, 0)]`.
    DoubleShiftCl { left: bool, size: GprSize },
    /// Widening multiply (`mul`/`imul` 1-operand using fixed `rax`/`rdx`).
    ImulWide { signed: bool, size: GprSize },
    /// Integer division/remainder (`div`/`idiv` using fixed `rax`/`rdx`).
    DivRem { signed: bool, size: GprSize },
    /// Inline 128-bit integer division/remainder (zero external symbol calls).
    /// Operands: fixed uses `(n_lo=rax, n_hi=rdx, d_lo=r8, d_hi=r9)`, fixed defs
    /// `(out_lo=rax, out_hi=rdx)`, and `CallClobberSet({rax, rdx, rcx, r8, r9})`.
    DivRem128 { signed: bool, want_rem: bool },
    /// Materialize 64-bit integer immediate into `ops[0]`.
    MovImm { size: GprSize, imm: u64 },
    /// Zero- or sign-extending move (`movzx`, `movsx`, `movsxd`).
    MovExtend {
        src_size: GprSize,
        dst_size: GprSize,
        signed: bool,
    },
    /// BMI1 instruction (`andn`, `blsi`, `blsr`, `blsmsk`, `tzcnt`).
    Bmi1 { op: Bmi1Op, size: GprSize },
    /// BMI2 flag-preserving instruction (`mulx`, `shlx`, `shrx`, `sarx`, `bzhi`, `pdep`, `pext`).
    Bmi2 { op: Bmi2Op, size: GprSize },
    /// Unsigned add-with-carry (`add` if `carry_in.is_none()`, `adc` if `Some(tok)`).
    AddCarry {
        size: GprSize,
        carry_in: Option<FlagToken>,
        carry_out: Option<FlagToken>,
    },
    /// Unsigned sub-with-borrow (`sub` if `borrow_in.is_none()`, `sbb` if `Some(tok)`).
    SubBorrow {
        size: GprSize,
        borrow_in: Option<FlagToken>,
        borrow_out: Option<FlagToken>,
    },
    /// Fallback `setc` materializing `EFLAGS.CF` token into a GPR when interrupted by a clobber.
    MaterializeCarry { token: FlagToken },
    /// Fallback `bt`/`add -1` restoring `EFLAGS.CF` from a materialized GPR.
    RestoreCarry { token: FlagToken },

    // --- Comparisons, Flags, Conditional Set / Move ---
    /// Integer compare (`cmp r, r` or `cmp r, imm32`) setting `EFLAGS`.
    Cmp { size: GprSize, imm: Option<i32> },
    /// Memory-immediate integer compare (`cmp [mem], imm32`) setting `EFLAGS`.
    CmpMemImm { size: GprSize, addr: VAddr, imm: i32 },
    /// Memory-register integer compare (`cmp reg, [mem]` if `reg_lhs`, else `cmp [mem], reg`).
    CmpMemReg { size: GprSize, addr: VAddr, reg_lhs: bool },
    /// Bitwise test (`test r, r` or `test r, imm32`) setting `EFLAGS`.
    Test { size: GprSize, imm: Option<i32> },
    /// Bit test (`bt r, r` or `bt r, imm8`) setting `EFLAGS.CF`.
    Bt { size: GprSize, imm: Option<u8> },
    /// Scalar SSE floating-point compare (`ucomiss`/`ucomisd`) setting `(ZF, PF, CF)`.
    Ucomi { double: bool },
    /// Conditional byte set (`setcc r8` + zero-extend).
    SetCc { cc: Cc },
    /// Byte-only conditional set (`setcc r8`, upper bits undefined; for 8-bit `i1` consumers).
    SetCc8 { cc: Cc },
    /// Conditional move (`cmovcc dst, src`; `dst` tied to false-value input).
    CmovCc { cc: Cc, size: GprSize },

    // --- Scalar Floating-Point & Conversions ---
    /// Scalar SSE/AVX FP op (`addss`/`addsd`, `fma`, etc.).
    ScalarFp { op: ScalarFpOp, double: bool },
    /// Scalar FP/int/bitcast conversion.
    ScalarCvt { kind: ScalarCvtKind },
    /// Exact inline `frem(x, ±2^exp_k)` via SSE4.1 `roundss`/`roundsd`, preserving
    /// IEEE-754 inf/NaN/overflow/subnormal/`±0` sign parity without calling `fmod`/`fmodf`.
    /// Operands: `[use_any(x), early_clobber(dst), early_clobber(tmp1), early_clobber(tmp2)]`.
    FRemPow2 { double: bool, exp_k: i32 },
    /// Inline IEEE-754 float (`f32`/`f64`) -> 128-bit integer (`i128`/`u128`) conversion
    /// with full NaN/saturation handling (zero external symbol calls).
    /// Operands: fixed use `(raw_bits=r8)`, fixed defs `(out_lo=rax, out_hi=rdx)`,
    /// and `CallClobberSet({rax, rdx, rcx, r8, r9})`.
    FpToInt128 { double: bool, signed: bool },
    /// Inline exact round-to-nearest-even 128-bit integer (`i128`/`u128`) -> IEEE-754 float
    /// (`f32`/`f64`) conversion (zero external symbol calls).
    /// Operands: fixed uses `(lo=rax, hi=rdx)`, fixed def `(raw_bits=rax)`,
    /// and `CallClobberSet({rax, rdx, rcx, r8, r9})`.
    Int128ToFp { double: bool, signed: bool },

    // --- Memory, Effective Addresses & Atomics ---
    /// Scalar integer load (`mov`/`movzx`/`movsx`/`movsxd`).
    Load {
        size: GprSize,
        signed: bool,
        addr: VAddr,
    },
    /// Scalar integer store (`mov [addr], r`).
    Store { size: GprSize, addr: VAddr },
    /// Scalar immediate store (`mov [addr], imm32`, sign-extended for `B64`).
    StoreImm { size: GprSize, addr: VAddr, imm: i32 },
    /// Ordinary (unlocked) load, wrapping increment and store at one address.
    IncMem { size: GprSize, addr: VAddr },
    /// Ordinary (unlocked) full-width single-bit memory update (`bts`/`btr`/`btc [addr], imm`).
    BitMem {
        op: BitMemOp,
        size: GprSize,
        addr: VAddr,
        bit_imm: u8,
    },
    /// Ordinary (unlocked) read-modify-write ALU memory update (`add`/`sub`/`and`/`or`/`xor [addr], reg|imm`).
    AluMem { op: AluOp, size: GprSize, addr: VAddr, imm: Option<i32>, lock: bool },
    /// Atomic `lock` read-modify-write (`xchg`, `lock xadd`, or `lock cmpxchg` loop).
    LockRmw {
        op: AtomicRmwOp,
        size: GprSize,
        order: AtomicOrder,
        addr: VAddr,
    },
    /// Atomic `lock cmpxchg` (fixed `rax` expected/old value).
    LockCmpXchg {
        size: GprSize,
        success: AtomicOrder,
        failure: AtomicOrder,
        weak: bool,
        addr: VAddr,
    },
    /// Atomic 128-bit `lock cmpxchg16b [addr]` (`rdx:rax` expected/old, `rcx:rbx` desired).
    LockCmpXchg16B { addr: VAddr },
    /// Atomic 128-bit store via `lock cmpxchg16b [addr]` retry loop (`rcx:rbx` desired; clobbers `rax`/`rdx`).
    LockStore16B { addr: VAddr },
    /// Atomic 128-bit RMW via `lock cmpxchg16b [addr]` CAS retry loop (returns old value in `rdx:rax`).
    LockRmw128 { op: AtomicRmwOp, addr: VAddr },
    /// Non-`cx16` baseline Linux 128-bit atomic `Min`/`Max`/`UMin`/`UMax` CAS loop calling
    /// `__atomic_load_16` and `__atomic_compare_exchange_16` via `[rsp+0..48]` outgoing scratch.
    Atomic128MinMaxLibcall {
        op: AtomicRmwOp,
        order: AtomicOrder,
        load_sym: SymRef,
        cas_sym: SymRef,
    },
    /// Memory barrier (`mfence` for `SeqCst`; compiler barrier for weaker x86-64 TSO orderings).
    Fence { order: AtomicOrder },
    /// Non-trapping hardware cache prefetch (`rw_loc = rw | (locality << 1)`).
    /// Operand: `[use ptr]`.
    Prefetch { rw_loc: u8 },
    /// Compute stack-slot address (`lea dst, [rbp/rsp + slot_off + addend]`).
    LeaSlot { slot: u32, addend: i32 },
    /// Compute external/object symbol address (`lea dst, [rip + sym]` or GOT load).
    LeaSym {
        sym: SymRef,
        reloc: SymReloc,
        addend: i64,
    },
    /// Compute function-local label address (`lea dst, [rip + label + addend]`).
    LeaRip { label: LabelId, addend: i32 },
    /// Flag-preserving effective address computation (`lea dst, [addr]`).
    LeaMem { addr: VAddr },
    /// Thread-local storage address computation (ELF64 GD/LE/IE, Mach-O TLV, or Win64 COFF).
    TlsAddr { sym: SymRef, model: TlsModel },
    /// Initializes a `va_list` at `ops[0]` (`ptr` GPR64) using `vcode.variadic`.
    VaStart,

    // --- Calls & Control-Flow Terminators ---
    /// Direct function call (`call sym`); operands carry fixed arg uses, fixed result defs, and `CallClobberSet`.
    CallDirect { sym: SymRef, cc: CallingConv },
    /// Indirect function call (`call r`); operands carry callee use, fixed arg uses, fixed result defs, and `CallClobberSet`.
    CallIndirect { cc: CallingConv },
    /// Unwinding direct call terminator (no Defs; results defined by `FixedDefs` at head of `normal`).
    InvokeDirect {
        sym: SymRef,
        cc: CallingConv,
        normal: MBlock,
        unwind: MBlock,
    },
    /// Unwinding indirect call terminator (no Defs; results defined by `FixedDefs` at head of `normal`).
    InvokeIndirect {
        cc: CallingConv,
        normal: MBlock,
        unwind: MBlock,
    },
    /// Guaranteed direct tail call terminator (`jmp sym`, 0 operands; args pinned by preceding `FixedUses`).
    TailCallDirect {
        sym: SymRef,
        cc: CallingConv,
        passes_wide_avx: bool,
    },
    /// Guaranteed indirect tail call terminator (`jmp target_reg`, 0 operands; target & args pinned by preceding `FixedUses`).
    TailCallIndirect {
        cc: CallingConv,
        target_reg: Gpr,
        passes_wide_avx: bool,
    },
    /// Unconditional branch terminator (`jmp target`, 0 operands).
    Jmp { target: MBlock },
    /// Conditional branch terminator (`jcc taken; jmp not_taken`, 0 operands; uses prior `EFLAGS`).
    Jcc { cc: Cc, taken: MBlock, not_taken: MBlock },
    /// Two-condition branch terminator for `ucomi` `Oeq`/`One`/`Ueq`/`Une` (0 operands; uses `EFLAGS`).
    JccPair { cc1: Cc, cc2: Cc, is_and: bool, taken: MBlock, not_taken: MBlock },
    /// Peeled-outlier PIC relative jump-table terminator (`ops[0]` = scrutinee GPR).
    SwitchJumpTable(Box<SwitchJumpTableData>),
    /// 128-bit integer switch terminator (`ops[0]` = `lo` GPR, `ops[1]` = `hi` GPR).
    Switch128(Box<Switch128Data>),
    /// Function return terminator (0 operands; return regs pinned by preceding `FixedUses`).
    Ret,
    /// Win64 MSVC SEH `catchret` terminator: loads `&parent_sym + target_offset` into `rax`
    /// and executes the funclet epilogue (0 operands).
    SehCatchRet {
        parent_sym: SymRef,
        target_offset: i64,
    },
    /// Deterministic runtime trap terminator (`ud2` / `int3`, 0 operands).
    Trap { code: TrapCode },
    /// Unconditional `ud2` undefined-instruction trap terminator (0 operands).
    Ud2,

    // --- Wide SIMD (`V128` / `V256` / `V512`) ---
    /// Packed SIMD arithmetic/bitwise op.
    VecArith {
        op: VecArithOp,
        width: VecWidth,
        lane: LaneType,
    },
    /// Packed SIMD lane comparison (produces vector mask or AVX-512 `Predicate` `k` reg).
    VecCmp {
        width: VecWidth,
        lane: LaneType,
        pred: VecCmpPred,
    },
    /// Planned constant vector shuffle (`07-wz-x86_64.md` §2.3).
    VecShuffle {
        width: VecWidth,
        plan: Box<ShufflePlan>,
    },
    /// Extract lane MSBs into scalar integer bitmask (`pmovmskb`/`movmskps`/`movmskpd`/`vpmov*2m`).
    VecMovemask { width: VecWidth, lane: LaneType },
    /// Test `(a & b) == 0` across all vector bits into EFLAGS `ZF` (`ptest`/`vptest`).
    VecTestZero { width: VecWidth },
    /// Extract scalar lane `index` into GPR or low scalar XMM.
    VecExtractLane {
        width: VecWidth,
        lane: LaneType,
        index: u8,
    },
    /// Insert scalar value into lane `index`.
    VecInsertLane {
        width: VecWidth,
        lane: LaneType,
        index: u8,
    },
    /// Broadcast scalar to all vector lanes (`vpbroadcast*`/`vbroadcast*`).
    VecSplat { width: VecWidth, lane: LaneType },
    /// Horizontal reduction across all vector lanes.
    VecReduce {
        op: VecReduceOp,
        width: VecWidth,
        lane: LaneType,
    },
    /// Per-lane population count (`vpopcnt{d,q}` on AVX-512VPOPCNTDQ or `pshufb` nibble-LUT).
    VecPopcnt { width: VecWidth, lane: LaneType },
    /// Unsigned 4-way `u8*u8 -> i32` dot product.
    VecUDot { width: VecWidth, accumulate: bool },
    /// Signed 4-way `i8*i8 -> i32` dot product.
    VecSDot { width: VecWidth, accumulate: bool },
    /// Signed 2-way `i16*i16 -> i32` multiply-add dot product (`pmaddwd`/`vpmaddwd` + optional `paddd`/`vpaddd`).
    VecMaddWD { width: VecWidth, accumulate: bool },
    /// Horizontal unsigned 8-byte-group sum of `u8` lanes into `u64` lanes
    /// (`psadbw(x, 0)` + optional `paddq`).
    VecSadZero { width: VecWidth, accumulate: bool },
    /// Generalized horizontal sum of absolute differences `|a - b|` of unsigned 8-bit lanes
    /// into 64-bit lanes (`psadbw`/`vpsadbw`/`evex_vpsadbw`, supporting `V128`/`V256`/`V512`).
    VecSadAbsDiff { width: VecWidth, accumulate: bool },
    /// Packed unsigned rounding average `(a + b + 1) >> 1` (`pavgb`/`pavgw`/`vpavgb`/`vpavgw`/`evex_vpavgb`/`evex_vpavgw`).
    VecAvg { width: VecWidth, lane: LaneType },
    /// Packed signed `i32` -> `f64` widening conversion (`cvtdq2pd`/`vcvtdq2pd`/`evex_vcvtdq2pd`).
    VecCvtI32ToF64 { width: VecWidth },
    /// Native AVX2 `vpgatherdd dst, [base + vidx*scale + disp], mask`.
    /// Operands: `[use_any(base_gpr), use_any(vidx_vec), use_any(mask_in_vec), early_clobber(dst_vec), early_clobber(mask_clobber_vec)]`.
    VecGatherD32 {
        width: VecWidth,
        scale: Scale,
        disp: i32,
    },
    /// AVX-512CD per-lane leading zero count (`vplzcntd`/`vplzcntq`).
    VecLzcnt { width: VecWidth, lane: LaneType },
    /// AVX-512F masked compress store (`vpcompressd`/`vpcompressq [ptr]{k}, src`).
    /// Operands: `[use_any(ptr_gpr), use_any(mask_k), use_any(src_vec)]`.
    VecCompressStore { width: VecWidth, lane: LaneType },
    /// Saturating `f32` -> `u8` vector pack (`maxps(0) + minps(255) + cvtps2dq + packusdw + packuswb`).
    VecF32ToU8Sat { width: VecWidth },
    /// AVX-512 BF16 dot product (`vdpbf16ps dst, src1, src2`).
    VecBf16Dot { width: VecWidth },
    /// Vector lane/bit select (per-bit `vpand`/`vpandn`/`vpor`, MSB lane sign broadcast, or EVEX `{k}` blend).
    VecSelect {
        width: VecWidth,
        lane: LaneType,
        msb_select: bool,
    },
    /// Vector memory load (`vmovdqu`/`vmovdqa`/`vmovups`/`vmovaps`).
    VecLoad {
        width: VecWidth, aligned: bool, fp: bool,
        addr: VAddr,
    },
    /// Zero-extending vector memory load (`(v)pmovzxbd`/`vpmovzxbw`/`vpmovzxwd`).
    VecLoadZext {
        width: VecWidth,
        src_lane: LaneType,
        dst_lane: LaneType,
        addr: VAddr,
    },
    /// Constant-count per-lane vector shift (`(v)psllw/d/q`, `(v)psrlw/d/q`, `(v)psraw/d imm8`).
    VecShiftImm {
        op: VecArithOp,
        width: VecWidth,
        lane: LaneType,
        imm: u8,
    },
    /// Scalar FP comparison producing an XMM lane mask (`(v)cmpss`/`(v)cmpsd`).
    /// Operands: `[use_any(lhs), use_any(rhs), def_any(dst)]` (or `[use_any(lhs), def_any(dst)]` when `rhs_bits.is_some()`).
    ScalarFpCmpMask { imm: u8, double: bool, rhs_bits: Option<u64> },
    /// Pure-XMM scalar FP blend from mask (`zero_arm`: `0` = `[mask, tv, fv, dst]`,
    /// `1` = `fv == +0.0` `[mask, tv, dst]`, `2` = `tv == +0.0` `[mask, fv, dst]`).
    ScalarFpBlend { double: bool, zero_arm: u8 },
    /// Vector memory store (`vmovdqu`/`vmovdqa`/`vmovups`/`vmovaps`).
    VecStore {
        width: VecWidth, aligned: bool, fp: bool,
        addr: VAddr,
    },
    /// Fault-suppressing AVX-512 masked vector load (`[ptr, mask, passthru, dst]`).
    VecMaskedLoad { width: VecWidth, lane: LaneType },
    /// Fault-suppressing AVX-512 masked vector store (`[ptr, mask, val]`).
    VecMaskedStore { width: VecWidth, lane: LaneType },
    /// Materialize 128/256/512-bit vector constant from `.rodata` pool (or `vpxor`/`vxorps` if zero).
    VecConst { width: VecWidth, fp: bool, bytes: Box<[u8; 64]> },
    /// Binary vector op with RIP-relative aligned constant RHS (`(v)add/sub/mul/div/and/or/xor .LCPI(%rip)`).
    VecArithConst { op: VecArithOp, width: VecWidth, lane: LaneType, bytes: Box<[u8; 64]> },
    /// VEX binary vector FP op with memory RHS (`vadd/vsub/vmul/vdiv{ps,pd} [mem], %xmm/%ymm`).
    VecArithMem { op: VecArithOp, width: VecWidth, lane: LaneType, addr: VAddr },
    /// Materialize scalar `f32`/`f64` constant directly into an XMM register (`xorps` or RIP-relative `movss`/`movsd`).
    ScalarFpConst { double: bool, bits: u64 },
    /// Scalar FP binary op with RIP-relative constant RHS (`(v)add/sub/mul/div/min/max{ss,sd} .LCPI(%rip), %xmm`).
    ScalarFpImm { op: ScalarFpOp, double: bool, bits: u64 },
    /// Scalar FP binary op with memory RHS (`(v)add/sub/mul/div/min/max{ss,sd} mem, %xmm`).
    ScalarFpMem { op: ScalarFpOp, double: bool, addr: VAddr },
    /// Scalar FP comparison with RIP-relative constant RHS (`(v)ucomi{ss,sd} .LCPI(%rip), %xmm`).
    UcomiImm { double: bool, bits: u64 },
    /// Scalar FP comparison with memory RHS (`(v)ucomi{ss,sd} mem, %xmm`).
    UcomiMem { double: bool, addr: VAddr },

    // --- Runtime Feature Probe, AVX Hygiene & Allocator Pseudos ---
    /// Dynamic `cpuid` (and optional `xgetbv` for `XCR0`) feature verification probe (`07-wz-x86_64.md` §2.2).
    CpuidXgetbvProbe {
        leaf: u32,
        subleaf: u32,
        read_xcr0: bool,
    },
    /// Inline constant-length byte fill (`1 <= len <= 64`) using SSE2/GPR stores without clobbering
    /// caller-saved registers.
    /// Operands: `[use_any(dst), (optional use_any(byte)), (optional early_clobber(vec))]`.
    InlineFill { len: u32, byte: Option<u8> },
    /// Inline dynamic-length byte fill (64-byte unrolled SSE2 `movdqu` loop + overlapping tail)
    /// without clobbering caller-saved registers.
    /// Operands: `[use_any(dst), use_any(len), early_clobber(cur), early_clobber(rem), early_clobber(vec), (optional use_any(byte))]`.
    InlineFillDyn { byte: Option<u8> },
    /// Inline constant-length byte copy (`1 <= len <= 128` for `Memcpy`, `1 <= len <= 64` for
    /// overlap-safe `Memmove`) without clobbering caller-saved registers.
    /// When `overlap_safe` is true, all source chunks are loaded before any destination store.
    /// Operands: `[use_any(dst), use_any(src), early_clobber(scratch_regs...)]`.
    InlineCopy { len: u32, overlap_safe: bool },
    /// Inline dynamic-length `memcpy` fast path for small runtime lengths (`<= 64` bytes),
    /// falling back to `call memcpy` for larger lengths.
    /// Operands: `[use_fixed(dst, arg0), use_fixed(src, arg1), use_fixed(len, arg2), CallClobberSet]`.
    InlineCopyDyn { sym: SymRef },
    /// `vzeroupper` transition hygiene before non-AVX external calls or returns (`07-wz-x86_64.md` §2.1).
    Vzeroupper,
    /// Lowered x86-64 inline assembly block.
    InlineAsm(Box<InlineAsmData>),
    /// Lowered x86-64 `asm_goto` / `asm_goto_with_outputs` branching inline assembly terminator.
    InlineAsmBr(Box<InlineAsmBrData>),
    /// Zero-code pseudo defining fixed-register values (entry args, `Invoke` results, landing-pad values).
    FixedDefs,
    /// Zero-code pseudo pinning fixed-register inputs immediately before `Ret` or `TailCall*`.
    FixedUses,
    /// Register-to-register move (`mov`/`vmovdqa`/`kmovq`); provides coalescing hint via `MachineFunc::is_move`.
    Copy,
    /// Zero-code no-op.
    Nop,
}

impl MKind {
    /// Returns `true` if this instruction terminates its machine basic block.
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::InvokeDirect { .. }
                | Self::InvokeIndirect { .. }
                | Self::TailCallDirect { .. }
                | Self::TailCallIndirect { .. }
                | Self::Jmp { .. }
                | Self::Jcc { .. }
                | Self::JccPair { .. }
                | Self::SwitchJumpTable(_)
                | Self::Switch128(_)
                | Self::InlineAsmBr(_)
                | Self::Ret
                | Self::SehCatchRet { .. }
                | Self::Trap { .. }
                | Self::Ud2
        )
    }

    /// Visits every successor [`MBlock`] referenced directly by this terminator.
    pub fn for_each_target(&self, mut f: impl FnMut(MBlock)) {
        match self {
            Self::InvokeDirect { normal, unwind, .. }
            | Self::InvokeIndirect { normal, unwind, .. } => {
                f(*normal);
                f(*unwind);
            }
            Self::Jmp { target } => f(*target),
            Self::Jcc { taken, not_taken, .. } | Self::JccPair { taken, not_taken, .. } => {
                f(*taken);
                f(*not_taken);
            }
            Self::SwitchJumpTable(data) => {
                for &(_, tgt) in &data.outliers {
                    f(tgt);
                }
                for &tgt in &data.targets {
                    f(tgt);
                }
                f(data.default);
            }
            Self::Switch128(data) => {
                for &(_, tgt) in &data.cases {
                    f(tgt);
                }
                f(data.default);
            }
            Self::InlineAsmBr(data) => {
                if let Some(ft) = data.fallthrough {
                    f(ft);
                }
                for &tgt in &data.label_targets {
                    f(tgt);
                }
            }
            _ => {}
        }
    }

    /// Returns `true` if this terminator MUST have zero operands under `wz-regalloc` rules.
    pub const fn requires_zero_operands(&self) -> bool {
        matches!(
            self,
            Self::Jmp { .. }
                | Self::Ret
                | Self::SehCatchRet { .. }
                | Self::TailCallDirect { .. }
                | Self::TailCallIndirect { .. }
                | Self::Trap { .. }
                | Self::Ud2
        )
    }

    /// Returns `true` if this instruction is a call or invoke.
    pub const fn is_call(&self) -> bool {
        matches!(
            self,
            Self::CallDirect { .. }
                | Self::CallIndirect { .. }
                | Self::InvokeDirect { .. }
                | Self::InvokeIndirect { .. }
                | Self::InlineCopyDyn { .. }
                | Self::Atomic128MinMaxLibcall { .. }
                | Self::TlsAddr {
                    model: TlsModel::MachoTlv | TlsModel::ElfGd { .. },
                    ..
                }
        )
    }
}

/// One virtual-register machine instruction in [`VCode`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MInst {
    pub kind: MKind,
    pub ops_start: u32,
    pub ops_len: u16,
    pub is_call: bool,
    pub is_move: Option<(VReg, VReg)>,
    /// Originating `wz_ir::InstId::raw()` for debug line-table mapping, if any.
    pub ir_inst: Option<u32>,
}

/// One machine basic block in [`VCode`] (numbered in RPO).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VBlock {
    pub start: u32,
    pub end: u32,
    pub succs: Vec<Block>,
    pub preds: Vec<Block>,
    pub phis: Vec<VReg>,
    /// `phi_inputs[pred_index]`, parallel to `phis`.
    pub phi_inputs: Vec<Vec<VReg>>,
    pub loop_depth: u32,
    /// Cold blocks report loop depth 0 to `wz-regalloc` so cold paths never evict hot loop registers.
    pub cold: bool,
}

/// Rematerialization side tables indexed by [`RematKind`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RematTables {
    /// `RematKind::StackSlotAddr(i)` -> `(slot, addend)`.
    pub slots: Vec<(u32, i32)>,
    /// `RematKind::GlobalAddr(i)` -> `(sym, reloc, addend)`.
    pub syms: Vec<(SymRef, SymReloc, i64)>,
}

/// Post-allocation `lea` rematerialization descriptor for an index-shift or
/// base+scaled-index address (`dst = [base? + index * scale + disp]`).
///
/// Used safely during emission to replace `Reload` edits with a 1-cycle `lea`
/// whenever the source `index` (and optional `base`) remain live and unclobbered
/// in physical GPRs, while keeping `wz-regalloc`'s `AllocOutput` 100% verifiable.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct LeaRematDesc {
    pub base: Option<VReg>,
    pub index: VReg,
    pub scale: Scale,
    pub disp: i32,
}

impl MKind {
    /// Returns the memory addressing mode carried by this machine instruction, if any.
    #[inline]
    pub fn mem_vaddr(&self) -> Option<&VAddr> {
        match self {
            MKind::CmpMemImm { addr, .. }
            | MKind::CmpMemReg { addr, .. }
            | MKind::Load { addr, .. }
            | MKind::Store { addr, .. }
            | MKind::StoreImm { addr, .. }
            | MKind::IncMem { addr, .. }
            | MKind::BitMem { addr, .. }
            | MKind::AluMem { addr, .. }
            | MKind::LockRmw { addr, .. }
            | MKind::LockCmpXchg { addr, .. }
            | MKind::LockCmpXchg16B { addr }
            | MKind::LockStore16B { addr }
            | MKind::LockRmw128 { addr, .. }
            | MKind::LeaMem { addr }
            | MKind::VecLoad { addr, .. }
            | MKind::VecLoadZext { addr, .. }
            | MKind::VecStore { addr, .. }
            | MKind::VecArithMem { addr, .. }
            | MKind::ScalarFpMem { addr, .. } | MKind::UcomiMem { addr, .. } => Some(addr),
            _ => None,
        }
    }

    /// Returns the IR stack slot index directly referenced by this instruction, if any.
    #[inline]
    pub fn referenced_ir_slot(&self) -> Option<u32> {
        match self {
            MKind::LeaSlot { slot, .. } => Some(*slot),
            _ => match self.mem_vaddr() {
                Some(VAddr::FrameSlot { slot, .. }) => Some(*slot),
                _ => None,
            },
        }
    }
}

/// Complete virtual-register x86-64 machine function implementing [`wz_regalloc::MachineFunc`].
#[derive(Clone, Debug, Default)]
pub struct VCode {
    pub insts: Vec<MInst>,
    pub ops: Vec<Operand>,
    pub blocks: Vec<VBlock>,
    pub classes: Vec<RegClass>,
    pub remat: Vec<Option<RematKind>>,
    pub remat_tables: RematTables,
    /// Per-vreg optional index-shift `lea` post-alloc rematerialization metadata.
    pub lea_remat: Vec<Option<LeaRematDesc>>,
    /// Whether any instruction in this function touches 256-bit `ymm` or 512-bit `zmm` state
    /// (controls `vzeroupper` transition hygiene).
    pub uses_wide_avx: bool,
    /// For Win64 MSVC SEH parent functions: maps each lowered IR `Invoke` call instruction
    /// (`CallDirect`/`CallIndirect`/`InvokeDirect`/`InvokeIndirect`) to its MSVC EH state.
    pub seh_invoke_states: Vec<(Inst, i32)>,
    /// For SysV64 Itanium EH functions: personality function symbol.
    pub itanium_personality: Option<SymRef>,
    /// For SysV64 Itanium EH functions: `(invoke_inst, unwind_ir_bb, unwind_mblock)` tuples.
    pub itanium_invokes: Vec<(Inst, wz_ir::BlockId, MBlock)>,
    /// For SysV64 Itanium EH functions: `(lp_ir_bb, descriptor)` for each lowered `LandingPad`.
    pub itanium_landing_pads: Vec<(wz_ir::BlockId, ItaniumLpDesc)>,
    /// Variadic prologue / `va_start` layout when lowering a C-variadic function.
    pub variadic: Option<VariadicPrologueInfo>,
    cur_ir_inst: Option<u32>,
    next_flag_token: u32,
    pub sink_spills: bool, // allow regalloc cold spill sinking
}

impl VCode {
    /// Creates an empty `VCode` container.
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a fresh virtual register in `class`.
    pub fn new_vreg(&mut self, class: RegClass) -> VReg {
        if matches!(class, RegClass::Vec256 | RegClass::Vec512) {
            self.uses_wide_avx = true;
        }
        let id = self.classes.len() as u32;
        self.classes.push(class);
        self.remat.push(None);
        self.lea_remat.push(None);
        VReg(id)
    }

    /// Marks `vreg` as rematerializable via `kind`.
    pub fn set_remat(&mut self, vreg: VReg, kind: RematKind) {
        self.remat[vreg.index()] = Some(kind);
    }

    /// Records post-alloc index-shift `lea` rematerialization metadata for `vreg`.
    pub fn set_lea_remat(&mut self, vreg: VReg, desc: LeaRematDesc) {
        self.lea_remat[vreg.index()] = Some(desc);
    }

    /// Allocates a fresh `EFLAGS.CF` flag token for multi-limb carry chains.
    pub fn new_flag_token(&mut self) -> FlagToken {
        let tok = FlagToken(self.next_flag_token);
        self.next_flag_token += 1;
        tok
    }

    /// Sets the originating `wz_ir::InstId::raw()` recorded on subsequently pushed instructions.
    #[inline]
    pub fn set_cur_ir_inst(&mut self, ir_inst: Option<u32>) {
        self.cur_ir_inst = ir_inst;
    }

    /// Starts a new RPO machine basic block at the current instruction cursor.
    pub fn begin_block(&mut self, loop_depth: u32) -> MBlock {
        let id = self.blocks.len() as MBlock;
        let start = self.insts.len() as u32;
        self.blocks.push(VBlock {
            start,
            end: start,
            succs: Vec::new(),
            preds: Vec::new(),
            phis: Vec::new(),
            phi_inputs: Vec::new(),
            loop_depth,
            cold: false,
        });
        id
    }

    /// Appends one machine instruction with `ops` to the active block.
    ///
    /// Enforces `wz-regalloc` terminator operand invariants via `debug_assert!`.
    pub fn push_inst(&mut self, kind: MKind, ops: &[Operand]) -> Inst {
        debug_assert!(
            !kind.requires_zero_operands() || ops.is_empty(),
            "terminator {kind:?} must have 0 operands (use preceding FixedUses)"
        );
        debug_assert!(
            !kind.is_terminator()
                || matches!(kind, MKind::InlineAsmBr(_))
                || ops.iter().all(|o| !o.is_def()),
            "terminator {kind:?} must not Def or EarlyClobber any register"
        );
        let is_call = kind.is_call();
        let is_move = if matches!(kind, MKind::Copy) {
            let mut def_v = None;
            let mut use_v = None;
            for op in ops {
                match *op {
                    Operand::Def(v, _) => def_v = Some(v),
                    Operand::Use(v, _) => use_v = Some(v),
                    _ => {}
                }
            }
            def_v.zip(use_v)
        } else {
            None
        };

        let ops_start =
            u32::try_from(self.ops.len()).expect("VCode operand pool exceeds u32::MAX");
        let ops_len =
            u16::try_from(ops.len()).expect("MInst operand count exceeds u16::MAX");
        self.ops.extend_from_slice(ops);
        let inst_id = Inst(self.insts.len() as u32);
        self.insts.push(MInst {
            kind,
            ops_start,
            ops_len,
            is_call,
            is_move,
            ir_inst: self.cur_ir_inst,
        });
        inst_id
    }

    /// Closes `block` at the current instruction cursor and records its successors.
    pub fn end_block(&mut self, block: MBlock, succs: &[MBlock]) {
        let end = self.insts.len() as u32;
        let blk = &mut self.blocks[block as usize];
        blk.end = end;
        blk.succs = succs.iter().map(|&s| Block(s)).collect();
    }

    /// Sets phi destinations and per-predecessor incoming vregs on `block`.
    pub fn set_phis(&mut self, block: MBlock, phis: Vec<VReg>, phi_inputs: Vec<Vec<VReg>>) {
        let blk = &mut self.blocks[block as usize];
        blk.phis = phis;
        blk.phi_inputs = phi_inputs;
    }

    /// Recomputes every block's `preds` list cleanly from all blocks' `succs` lists.
    pub fn finalize_preds(&mut self) {
        for blk in &mut self.blocks {
            blk.preds.clear();
        }
        let nb = self.blocks.len();
        for bi in 0..nb {
            let succs = self.blocks[bi].succs.clone();
            for s in succs {
                self.blocks[s.index()].preds.push(Block(bi as u32));
            }
        }
    }

    /// Returns the operand slice of instruction `inst`.
    #[inline]
    pub fn inst_ops(&self, inst: Inst) -> &[Operand] {
        let mi = &self.insts[inst.index()];
        let s = mi.ops_start as usize;
        &self.ops[s..s + mi.ops_len as usize]
    }

    /// Marks every IR stack slot (`0..num_slots`) referenced by any live machine instruction
    /// in `self` or any `Edit::Remat { kind: RematKind::StackSlotAddr(_), .. }` in `alloc`.
    pub fn collect_used_ir_slots(&self, alloc: &AllocOutput, num_slots: usize) -> Vec<bool> {
        let mut used = vec![false; num_slots];
        if num_slots == 0 {
            return used;
        }
        for mi in &self.insts {
            if let Some(slot) = mi.kind.referenced_ir_slot()
                && let Some(u) = used.get_mut(slot as usize)
            {
                *u = true;
            }
        }
        for pe in &alloc.edits {
            if let Edit::Remat {
                kind: RematKind::StackSlotAddr(idx),
                ..
            } = pe.edit
                && let Some(&(slot, _)) = self.remat_tables.slots.get(idx as usize)
                && let Some(u) = used.get_mut(slot as usize)
            {
                *u = true;
            }
        }
        used
    }

    /// Eliminates pure dead `MInst`s whose defined `VReg`s have zero uses (across all
    /// remaining instructions and block `phi_inputs`) to fixpoint while preserving
    /// `EFLAGS` liveness, then compacts `insts`/`ops` and remaps `seh_invoke_states`
    /// and `itanium_invokes`.
    pub fn eliminate_dead_insts(&mut self, slots: &[wz_ir::StackSlot]) {
        let n_insts = self.insts.len();
        let n_vregs = self.classes.len();
        if n_insts == 0 || n_vregs == 0 {
            return;
        }

        let mut uses = vec![0u32; n_vregs];
        for blk in &self.blocks {
            for inputs in &blk.phi_inputs {
                for &v in inputs {
                    uses[v.index()] += 1;
                }
            }
        }
        for i in 0..n_insts {
            for op in self.inst_ops(Inst(i as u32)) {
                if let Operand::Use(v, _) = *op {
                    uses[v.index()] += 1;
                }
            }
        }

        let mut dead = vec![false; n_insts];
        let mut any_dead = false;
        loop {
            let mut changed = false;
            for bi in (0..self.blocks.len()).rev() {
                let start = self.blocks[bi].start as usize;
                let end = self.blocks[bi].end as usize;
                // EFLAGS are never live across machine block boundaries.
                let mut flags_needed = false;
                for i in (start..end).rev() {
                    if dead[i] {
                        continue;
                    }
                    let mi = &self.insts[i];
                    let safe = !mi.is_call
                        && !mi.kind.is_terminator()
                        && is_dce_safe_x86(&mi.kind, slots, flags_needed);
                    if safe {
                        let ops = self.inst_ops(Inst(i as u32));
                        let mut def_count = 0usize;
                        let mut can_drop = true;
                        for op in ops {
                            match *op {
                                Operand::Def(v, Constraint::AnyReg | Constraint::Tied(_))
                                | Operand::EarlyClobber(v, Constraint::AnyReg) => {
                                    def_count += 1;
                                    if uses[v.index()] != 0 {
                                        can_drop = false;
                                        break;
                                    }
                                }
                                Operand::Def(_, Constraint::Fixed(_))
                                | Operand::EarlyClobber(_, Constraint::Fixed(_) | Constraint::Tied(_))
                                | Operand::CallClobberSet(_) => {
                                    can_drop = false;
                                    break;
                                }
                                Operand::Use(..) => {}
                            }
                        }
                        if def_count > 0 && can_drop {
                            dead[i] = true;
                            any_dead = true;
                            changed = true;
                            let ops_start = mi.ops_start as usize;
                            let ops_end = ops_start + mi.ops_len as usize;
                            for k in ops_start..ops_end {
                                match self.ops[k] {
                                    Operand::Use(v, _) => {
                                        uses[v.index()] = uses[v.index()].saturating_sub(1);
                                    }
                                    Operand::Def(v, _) | Operand::EarlyClobber(v, _) => {
                                        self.remat[v.index()] = None;
                                        self.lea_remat[v.index()] = None;
                                    }
                                    _ => {}
                                }
                            }
                            continue;
                        }
                    }

                    // Instruction is kept: update backward EFLAGS liveness.
                    if reads_eflags(&mi.kind) {
                        flags_needed = true;
                    } else if overwrites_eflags_without_reading(&mi.kind) {
                        flags_needed = false;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        if !any_dead {
            return;
        }

        let mut new_insts = Vec::with_capacity(n_insts);
        let mut new_ops = Vec::with_capacity(self.ops.len());
        let mut old_to_new = vec![u32::MAX; n_insts];
        for blk in &mut self.blocks {
            let new_start = new_insts.len() as u32;
            let old_start = blk.start as usize;
            let old_end = blk.end as usize;
            for i in old_start..old_end {
                if dead[i] {
                    continue;
                }
                let new_idx = new_insts.len() as u32;
                old_to_new[i] = new_idx;
                let mut mi = self.insts[i].clone();
                let os = mi.ops_start as usize;
                let oe = os + mi.ops_len as usize;
                mi.ops_start = new_ops.len() as u32;
                new_ops.extend_from_slice(&self.ops[os..oe]);
                new_insts.push(mi);
            }
            blk.start = new_start;
            blk.end = new_insts.len() as u32;
            debug_assert!(
                blk.start < blk.end,
                "VCode DCE must never leave a block empty"
            );
        }
        self.insts = new_insts;
        self.ops = new_ops;

        for (inst, _) in &mut self.seh_invoke_states {
            let mapped = old_to_new[inst.index()];
            debug_assert_ne!(mapped, u32::MAX, "SEH invoke instruction must not be eliminated");
            *inst = Inst(mapped);
        }
        for (inst, _, _) in &mut self.itanium_invokes {
            let mapped = old_to_new[inst.index()];
            debug_assert_ne!(mapped, u32::MAX, "Itanium invoke instruction must not be eliminated");
            *inst = Inst(mapped);
        }
    }
}

fn is_dce_safe_x86(kind: &MKind, slots: &[wz_ir::StackSlot], flags_needed: bool) -> bool {
    if is_flag_preserving_pure_x86(kind, slots) {
        return true;
    }
    if flags_needed {
        return false;
    }
    matches!(
        kind,
        MKind::LeaSlot { .. }
            | MKind::AluRR { .. }
            | MKind::AluRI { .. }
            | MKind::UnaryR { .. }
            | MKind::Bmi1 { .. }
            | MKind::VecExtractLane { .. }
            | MKind::VecInsertLane { .. }
    )
}

fn is_flag_preserving_pure_x86(kind: &MKind, slots: &[wz_ir::StackSlot]) -> bool {
    if let MKind::LeaSlot { slot, .. } = kind {
        return slots.get(*slot as usize).is_none_or(|s| s.align <= 16);
    }
    if matches!(
        kind,
        MKind::LeaMem { .. } | MKind::LeaSym { .. } | MKind::LeaRip { .. }
    ) {
        return true;
    }
    if matches!(
        kind,
        MKind::MovImm { .. } | MKind::MovExtend { .. } | MKind::Copy | MKind::SetCc { .. } | MKind::SetCc8 { .. }
            | MKind::Load { addr: VAddr::InArg { .. }, .. } | MKind::VecLoad { addr: VAddr::InArg { .. }, .. }
    ) {
        return true;
    }
    matches!(
        kind,
        MKind::Bmi2 { op, .. } if !matches!(op, Bmi2Op::Bzhi)
    ) || matches!(
        kind,
        MKind::VecArith { op, .. } if !matches!(op, VecArithOp::Swizzle)
    ) || matches!(
        kind,
        MKind::ScalarCvt { .. }
            | MKind::ScalarFp {
                op: ScalarFpOp::HwMin | ScalarFpOp::HwMax,
                ..
            }
            | MKind::ScalarFpCmpMask { .. }
            | MKind::ScalarFpBlend { .. }
            | MKind::VecConst { .. } | MKind::VecArithConst { .. } | MKind::VecSplat { .. }
            | MKind::ScalarFpConst { .. } | MKind::ScalarFpImm { .. }
            | MKind::VecShiftImm { .. }
            | MKind::VecCmp { .. }
            | MKind::VecSelect { .. }
            | MKind::UnaryR {
                op: UnaryOp::Not,
                ..
            }
            | MKind::UnaryR {
                op: UnaryOp::Bswap,
                size: GprSize::B32 | GprSize::B64,
            }
    )
}

fn reads_eflags(kind: &MKind) -> bool {
    matches!(
        kind,
        MKind::Jcc { .. } | MKind::JccPair { .. }
            | MKind::SetCc { .. } | MKind::SetCc8 { .. }
            | MKind::CmovCc { .. }
            | MKind::MaterializeCarry { .. }
            | MKind::InlineAsm(_)
            | MKind::InlineAsmBr(_)
            | MKind::AddCarry {
                carry_in: Some(_),
                ..
            }
            | MKind::SubBorrow {
                borrow_in: Some(_),
                ..
            }
    )
}

fn overwrites_eflags_without_reading(kind: &MKind) -> bool {
    match kind {
        MKind::Cmp { .. }
        | MKind::CmpMemImm { .. } | MKind::CmpMemReg { .. }
        | MKind::Test { .. } | MKind::Bt { .. } | MKind::VecTestZero { .. }
        | MKind::Ucomi { .. } | MKind::UcomiImm { .. } | MKind::UcomiMem { .. }
        | MKind::InlineFillDyn { .. }
        | MKind::InlineCopyDyn { .. }
        | MKind::RestoreCarry { .. }
        | MKind::UnaryR { op: UnaryOp::Neg, .. } => true,
        MKind::AddCarry { carry_in, .. } => carry_in.is_none(),
        MKind::SubBorrow { borrow_in, .. } => borrow_in.is_none(),
        MKind::AluRR { op, .. } => matches!(op, AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor),
        MKind::AluRI { op, size, imm } => matches!(op, AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor)
            || (matches!(op, AluOp::Shl | AluOp::Shr | AluOp::Sar) && ((*imm as u32) & if *size == GprSize::B64 { 63 } else { 31 }) != 0),
        _ => false,
    }
}

impl MachineFunc for VCode {
    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn num_insts(&self) -> usize {
        self.insts.len()
    }

    fn num_vregs(&self) -> usize {
        self.classes.len()
    }

    fn block_insts(&self, block: Block) -> InstRange {
        let b = &self.blocks[block.index()];
        InstRange::new(b.start, b.end)
    }

    fn succs(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].succs
    }

    fn preds(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].preds
    }

    fn phis(&self, block: Block) -> &[VReg] {
        &self.blocks[block.index()].phis
    }

    fn phi_inputs(&self, block: Block, pred_index: usize) -> &[VReg] {
        self.blocks[block.index()]
            .phi_inputs
            .get(pred_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn operands(&self, inst: Inst) -> &[Operand] {
        self.inst_ops(inst)
    }

    fn is_call(&self, inst: Inst) -> bool {
        self.insts[inst.index()].is_call
    }

    fn is_move(&self, inst: Inst) -> Option<(VReg, VReg)> {
        self.insts[inst.index()].is_move
    }

    fn is_zext_move(&self, inst: Inst) -> Option<(VReg, VReg)> {
        let mi = &self.insts[inst.index()];
        if let MKind::MovExtend { signed: false, .. } = mi.kind {
            let ops = self.inst_ops(inst);
            if let [Operand::Use(src, _), Operand::Def(dst, _)] = ops {
                return Some((*dst, *src));
            }
        }
        None
    }

    fn loop_depth(&self, block: Block) -> u32 {
        let b = &self.blocks[block.index()];
        if b.cold { 0 } else { b.loop_depth }
    }

    fn is_cold(&self, block: Block) -> bool { self.blocks[block.index()].cold }
    fn may_sink_spills(&self) -> bool { self.sink_spills }

    fn vreg_class(&self, vreg: VReg) -> RegClass {
        self.classes[vreg.index()]
    }

    fn remat(&self, vreg: VReg) -> Option<RematKind> {
        self.remat[vreg.index()]
    }

    fn is_cheap_recompute(&self, vreg: VReg) -> bool {
        self.lea_remat.get(vreg.index()).is_some_and(Option::is_some)
    }
}

/// Convenience constructor for a fixed-register `Use` operand.
#[inline]
pub const fn use_fixed(v: VReg, p: PReg) -> Operand {
    Operand::Use(v, Constraint::Fixed(p))
}

/// Convenience constructor for a fixed-register `Def` operand.
#[inline]
pub const fn def_fixed(v: VReg, p: PReg) -> Operand {
    Operand::Def(v, Constraint::Fixed(p))
}

/// Convenience constructor for an unconstrained `Use` operand.
#[inline]
pub const fn use_any(v: VReg) -> Operand {
    Operand::Use(v, Constraint::AnyReg)
}

/// Convenience constructor for an unconstrained `Def` operand.
#[inline]
pub const fn def_any(v: VReg) -> Operand {
    Operand::Def(v, Constraint::AnyReg)
}

/// Convenience constructor for a 2-address tied `Def` operand bound to input `idx`.
#[inline]
pub const fn def_tied(v: VReg, idx: usize) -> Operand {
    Operand::Def(v, Constraint::Tied(idx))
}

/// Convenience constructor for an unconstrained `EarlyClobber` operand (disjoint from all uses).
#[inline]
pub const fn early_clobber_any(v: VReg) -> Operand {
    Operand::EarlyClobber(v, Constraint::AnyReg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::{
        call_clobbers, preg_gpr, preg_xmm, preg_ymm, preg_zmm, sysv64_env, vec_reg_of, win64_env,
    };
    use wz_target::X86_64Features;

    /// Builds a diamond CFG with conditional branch, call + clobbers, 2-address tied
    /// ALU op, SSA phi merge, and `FixedUses` + `Ret`, parameterized by ABI argument regs.
    fn build_branch_phi_call_vcode(
        arg0: PReg,
        arg1: PReg,
        cc: CallingConv,
        features: X86_64Features,
    ) -> VCode {
        let mut vc = VCode::new();
        let v_a = vc.new_vreg(RegClass::Gpr64);
        let v_b = vc.new_vreg(RegClass::Gpr64);
        let v_call_res = vc.new_vreg(RegClass::Gpr64);
        let v_else_res = vc.new_vreg(RegClass::Gpr64);
        let v_phi = vc.new_vreg(RegClass::Gpr64);
        let v_sum = vc.new_vreg(RegClass::Gpr64);

        let b0 = vc.begin_block(0);
        vc.push_inst(
            MKind::FixedDefs,
            &[def_fixed(v_a, arg0), def_fixed(v_b, arg1)],
        );
        vc.push_inst(
            MKind::Cmp {
                size: GprSize::B64,
                imm: None,
            },
            &[use_any(v_a), use_any(v_b)],
        );
        vc.push_inst(
            MKind::Jcc {
                cc: Cc::G,
                taken: 1,
                not_taken: 2,
            },
            &[],
        );
        vc.end_block(b0, &[1, 2]);

        // B1: calls helper(v_a) while v_b remains live across the call.
        let b1 = vc.begin_block(0);
        vc.push_inst(
            MKind::CallDirect {
                sym: SymRef(0),
                cc,
            },
            &[
                use_fixed(v_a, arg0),
                def_fixed(v_call_res, preg_gpr(Gpr::Rax)),
                Operand::CallClobberSet(call_clobbers(cc, features)),
            ],
        );
        vc.push_inst(MKind::Jmp { target: 3 }, &[]);
        vc.end_block(b1, &[3]);

        // B2: 2-address tied add `v_else_res = v_a + 42`.
        let b2 = vc.begin_block(0);
        vc.push_inst(
            MKind::AluRI {
                op: AluOp::Add,
                size: GprSize::B64,
                imm: 42,
            },
            &[use_any(v_a), def_tied(v_else_res, 0)],
        );
        vc.push_inst(MKind::Jmp { target: 3 }, &[]);
        vc.end_block(b2, &[3]);

        // B3: phi(v_call_res, v_else_res) + v_b -> return in rax.
        let b3 = vc.begin_block(0);
        vc.set_phis(b3, vec![v_phi], vec![vec![v_call_res], vec![v_else_res]]);
        vc.push_inst(
            MKind::AluRR {
                op: AluOp::Add,
                size: GprSize::B64,
            },
            &[use_any(v_phi), use_any(v_b), def_tied(v_sum, 0)],
        );
        vc.push_inst(MKind::FixedUses, &[use_fixed(v_sum, preg_gpr(Gpr::Rax))]);
        vc.push_inst(MKind::Ret, &[]);
        vc.end_block(b3, &[]);

        vc.finalize_preds();
        vc
    }

    #[test]
    fn regalloc_verify_branch_phi_and_call_sysv64() {
        let features = X86_64Features::x86_64_v3();
        let env = sysv64_env(features, true);
        let vc = build_branch_phi_call_vcode(
            preg_gpr(Gpr::Rdi),
            preg_gpr(Gpr::Rsi),
            CallingConv::SysV64,
            features,
        );

        let out = wz_regalloc::allocate(&vc, &env).expect("sysv64 regalloc failed");
        wz_regalloc::verify(&vc, &env, &out).expect("sysv64 regalloc verify failed");
    }

    #[test]
    fn regalloc_verify_branch_phi_and_call_win64() {
        let features = X86_64Features::baseline();
        let env = win64_env(features, true);
        let vc = build_branch_phi_call_vcode(
            preg_gpr(Gpr::Rcx),
            preg_gpr(Gpr::Rdx),
            CallingConv::Win64,
            features,
        );

        let out = wz_regalloc::allocate(&vc, &env).expect("win64 regalloc failed");
        wz_regalloc::verify(&vc, &env, &out).expect("win64 regalloc verify failed");
    }

    #[test]
    fn regalloc_verify_wide_simd_aliasing_and_predicates() {
        let features = X86_64Features::x86_64_v4();
        let env = sysv64_env(features, true);

        let mut vc = VCode::new();
        let vx = vc.new_vreg(RegClass::Vec128);
        let vy = vc.new_vreg(RegClass::Vec256);
        let vz = vc.new_vreg(RegClass::Vec512);
        let vk = vc.new_vreg(RegClass::Predicate);
        let vz2 = vc.new_vreg(RegClass::Vec512);
        let vy2 = vc.new_vreg(RegClass::Vec256);
        let vx2 = vc.new_vreg(RegClass::Vec128);

        let b0 = vc.begin_block(0);
        let i_def = vc.push_inst(
            MKind::FixedDefs,
            &[
                def_fixed(vx, preg_xmm(0)),
                def_fixed(vy, preg_ymm(1)),
                def_fixed(vz, preg_zmm(2)),
            ],
        );
        vc.push_inst(
            MKind::VecCmp {
                width: VecWidth::V512,
                lane: LaneType::I32,
                pred: VecCmpPred::Int(ICmpPred::Eq),
            },
            &[use_any(vz), use_any(vz), def_any(vk)],
        );
        let i_sel = vc.push_inst(
            MKind::VecSelect {
                width: VecWidth::V512,
                lane: LaneType::I32,
                msb_select: false,
            },
            &[use_any(vk), use_any(vz), def_any(vz2)],
        );
        let i_y = vc.push_inst(
            MKind::VecArith {
                op: VecArithOp::Add,
                width: VecWidth::V256,
                lane: LaneType::F32,
            },
            &[use_any(vy), use_any(vy), def_any(vy2)],
        );
        let i_x = vc.push_inst(
            MKind::VecArith {
                op: VecArithOp::Add,
                width: VecWidth::V128,
                lane: LaneType::F32,
            },
            &[use_any(vx), use_any(vx), def_any(vx2)],
        );
        vc.push_inst(
            MKind::FixedUses,
            &[
                use_fixed(vx2, preg_xmm(0)),
                use_fixed(vy2, preg_ymm(1)),
                use_fixed(vz2, preg_zmm(2)),
            ],
        );
        vc.push_inst(MKind::Ret, &[]);
        vc.end_block(b0, &[]);
        vc.finalize_preds();

        assert!(vc.uses_wide_avx);
        let out = wz_regalloc::allocate(&vc, &env).expect("avx512 regalloc failed");
        wz_regalloc::verify(&vc, &env, &out).expect("avx512 regalloc verify failed");

        // All three simultaneously live entry vectors must occupy distinct banks.
        let def_allocs = out.inst_allocs(i_def);
        let bank_x = vec_reg_of(def_allocs[0]).unwrap().0;
        let bank_y = vec_reg_of(def_allocs[1]).unwrap().0;
        let bank_z = vec_reg_of(def_allocs[2]).unwrap().0;
        assert_ne!(bank_x, bank_y);
        assert_ne!(bank_y, bank_z);
        assert_ne!(bank_x, bank_z);
        assert!(vec_reg_of(out.inst_allocs(i_sel)[2]).is_some());
        assert!(vec_reg_of(out.inst_allocs(i_y)[2]).is_some());
        assert!(vec_reg_of(out.inst_allocs(i_x)[2]).is_some());
    }
}
