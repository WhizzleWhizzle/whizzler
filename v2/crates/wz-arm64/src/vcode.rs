//! Machine code over virtual registers (`VCode`), the [`MachineFunc`] view handed to
//! `wz-regalloc`.
//!
//! Every machine instruction carries an operand list. For [`MKind::Real`]
//! instructions the register fields of the [`A64Inst`] template are *placeholders*:
//! general register `Gpr::new(k)` / vector register `VReg::new(k)` stands for the
//! register allocated to operand `k` (`SP` and `ZR` keep their meaning). Pseudo
//! instructions document their operand layout on each variant.

use wz_regalloc::{
    Block, Constraint, Inst, InstRange, MachineFunc, Operand, PReg, PRegSet, RegClass, RematKind,
    VReg,
};

use crate::enc::{A64Inst, Gpr, Size, SymRef, SysReg, VReg as PhysVReg};
use crate::enc::{AddSubOp, AddrMode, CarryOp, CcmpRhs, Cond, CondCmpOp, CondSelOp};
use crate::enc::{
    AtomicPairOp, DataProc2Op, DataProc3Op, LdStOp, LogicOp, MemSize, PairMode, PairOp, RegExtend,
    Shift,
};
use crate::enc::{Crypto2Op, Crypto3Op, FpBinOp, FpMemSize, FpSize, FpTernOp, FpUnaryOp};
use crate::enc::{VArr, VecBinOp, VecIndexedOp, VecShiftOp, VecUnOp};

/// Machine block index (equals the `wz-regalloc` block id).
pub type MBlock = u32;

/// Base of a memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MBase {
    /// The register of operand 1.
    Reg,
    /// Frame object (IR stack slot or backend temporary) `idx`, `sp`-relative.
    Frame(u32),
    /// The outgoing stack-argument area at `sp`.
    OutArg,
    /// The incoming stack-argument area at `x29 + 16`.
    InArg,
}

/// Width/kind of a memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemOp {
    Int(LdStOp),
    Fp(FpMemSize),
}

impl MemOp {
    /// Access size in bytes.
    pub fn bytes(self) -> u32 {
        match self {
            MemOp::Int(op) => 1 << op.log2(),
            MemOp::Fp(s) => s.bytes(),
        }
    }
}

/// Call target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallTgt {
    /// `bl sym`.
    Sym(SymRef),
    /// Windows ARM64 `dllimport` IAT call: `adrp x16, __imp_sym; ldr x16, [x16, #:lo12:__imp_sym]; blr/br x16`.
    CoffIat(SymRef),
    /// `blr` through the register of operand 0.
    Reg,
}

/// A GPR operand inside an inline-assembly step (either a `VInst` operand index or a fixed hardware register).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmGpr {
    Op(u16),
    Fixed(Gpr),
}

/// A SIMD/FP register operand inside an inline-assembly step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmFpr {
    Op(u16),
    Fixed(PhysVReg),
}

/// Data register for inline-assembly loads/stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmDataReg {
    Gpr(AsmGpr),
    Fpr(AsmFpr),
}

/// Right-hand operand (register or integer immediate) for inline-assembly ALU/shift/compare steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmRhs {
    Reg(AsmGpr),
    Imm(u64),
}

/// Memory offset form for inline-assembly loads and stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmMemOff {
    Imm(i64),
    Reg {
        rm: AsmGpr,
        extend: RegExtend,
        shifted: bool,
    },
}

/// Unary integer operations supported in AArch64 inline assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmUnOp {
    Mvn,
    Neg,
    Rbit,
    Rev,
    Rev16,
    Rev32,
    Clz,
}

/// One parsed AArch64 inline-assembly instruction.
#[derive(Clone, Debug, PartialEq)]
pub enum AsmStep {
    Raw(A64Inst),
    Mrs { rt: AsmGpr, reg: SysReg },
    Msr { reg: SysReg, rt: AsmGpr },
    Mov { size: Size, rd: AsmGpr, src: AsmRhs },
    DataProc2(DataProc2Op, Size, AsmGpr, AsmGpr, AsmGpr),
    DataProc3(DataProc3Op, Size, AsmGpr, AsmGpr, AsmGpr, AsmGpr),
    UnOp { op: AsmUnOp, size: Size, rd: AsmGpr, rn: AsmGpr },
    AddSub { op: AddSubOp, size: Size, rd: AsmGpr, rn: AsmGpr, rhs: AsmRhs },
    Logic { op: LogicOp, size: Size, rd: AsmGpr, rn: AsmGpr, rhs: AsmRhs },
    VecBin(VecBinOp, VArr, AsmFpr, AsmFpr, AsmFpr),
    VecIndexed(VecIndexedOp, VArr, AsmFpr, AsmFpr, AsmFpr, u8),
    VecDupElem(VArr, AsmFpr, AsmFpr, u8),
    Shift { shift: Shift, size: Size, rd: AsmGpr, rn: AsmGpr, rhs: AsmRhs },
    Cmp { is_cmn: bool, size: Size, rn: AsmGpr, rhs: AsmRhs },
    Tst { size: Size, rn: AsmGpr, rhs: AsmRhs },
    VecUn(VecUnOp, VArr, AsmFpr, AsmFpr),
    LdSt { load: bool, op: MemOp, rt: AsmDataReg, rn: AsmGpr, off: AsmMemOff },
    Prfm { prfop: u8, rn: AsmGpr, off: AsmMemOff, unscaled: bool },
    VMov { rd: AsmFpr, rn: AsmFpr },
    FpUnary { op: FpUnaryOp, size: FpSize, rd: AsmFpr, rn: AsmFpr },
    VecShiftImm(VecShiftOp, VArr, AsmFpr, AsmFpr, u8),
    FpBinary { op: FpBinOp, size: FpSize, rd: AsmFpr, rn: AsmFpr, rm: AsmFpr },
    FpTernary(FpTernOp, FpSize, AsmFpr, AsmFpr, AsmFpr, AsmFpr),
    FpCvt { from: FpSize, to: FpSize, rd: AsmFpr, rn: AsmFpr },
    Crypto2(Crypto2Op, AsmFpr, AsmFpr),
    CondSelect { op: CondSelOp, size: Size, rd: AsmGpr, rn: AsmGpr, rm: AsmGpr, cond: Cond },
    CondCompare(CondCmpOp, Size, AsmGpr, AsmRhs, u8, Cond),
    AddSubCarry { op: CarryOp, size: Size, rd: AsmGpr, rn: AsmGpr, rm: AsmGpr },
    Crypto3(Crypto3Op, AsmFpr, AsmFpr, AsmFpr),
    LoadAcquire { size: MemSize, rt: AsmGpr, rn: AsmGpr },
    StoreRelease { size: MemSize, rt: AsmGpr, rn: AsmGpr },
    LoadStorePair { op: PairOp, rt: AsmGpr, rt2: AsmGpr, rn: AsmGpr, mode: PairMode, offset: i16 },
    LoadStorePairFp { load: bool, size: FpMemSize, rt: AsmFpr, rt2: AsmFpr, rn: AsmGpr, mode: PairMode, offset: i16 },
    SysCache { base_word: u32, rt: AsmGpr },
    /// Encoded instruction with Rn (bits 9:5) and optional Rd (4:0) supplied at emission.
    RawGpr { base_word: u32, rn: AsmGpr, rd: Option<AsmGpr> },
    /// Raw AArch64 vector instruction with 3 register slots (`Rd` bits 4:0, `Rn` bits 9:5, `Rm` bits 20:16).
    /// When `rm_low16` is true, `Rm` is a 4-bit `v0..v15` register (bits 19:16) so bit 20 (`M`) is preserved.
    RawVec3 { base_word: u32, rd: AsmFpr, rn: AsmFpr, rm: AsmFpr, rm_low16: bool },
    Label(u32),
    LoadExclusive { acquire: bool, size: MemSize, rt: AsmGpr, rn: AsmGpr },
    StoreExclusive { release: bool, size: MemSize, rs: AsmGpr, rt: AsmGpr, rn: AsmGpr },
    Branch { cond: Option<Cond>, label_slot: u32 },
    BranchSym(SymRef),
    CallSym(SymRef),
    Adr { rd: AsmGpr, label_slot: u32 },
    Ret(AsmGpr),
    Br(AsmGpr),
    Blr(AsmGpr),
    LoadExclusivePair { acquire: bool, size: Size, rt: AsmGpr, rt2: AsmGpr, rn: AsmGpr },
    StoreExclusivePair { release: bool, size: Size, rs: AsmGpr, rt: AsmGpr, rt2: AsmGpr, rn: AsmGpr },
    Bl { label_slot: u32 },
    Cas(MemSize, bool, bool, AsmGpr, AsmGpr, AsmGpr),
    Casp(Size, bool, bool, AsmGpr, AsmGpr, AsmGpr),
    Cbz { size: Size, nonzero: bool, rt: AsmGpr, label_slot: u32 },
    LoadStorePairOrdered { load: bool, rt: AsmGpr, rt2: AsmGpr, rn: AsmGpr },
    AtomicPair128(AtomicPairOp, bool, bool, AsmGpr, AsmGpr, AsmGpr),
    /// `adrp rd, sym@PAGE` (`RelocKind::Page21`) for inline-asm `sym` operands.
    AdrpSym { rd: AsmGpr, sym: SymRef },
    /// `add rd, rn, sym@PAGEOFF` (`RelocKind::PageOff12`) for inline-asm `sym` operands.
    AddPageOffSym { rd: AsmGpr, rn: AsmGpr, sym: SymRef },
    /// Mach-O `.reference sym` / `.lazy_reference sym`: emits no code, keeps `sym` (`N_NO_DEAD_STRIP`).
    ReferenceSym(SymRef),
    /// Code alignment directive (`.p2align` / `.balign` / `.align`), in power-of-two bytes.
    Align(u32),
    /// Post-regalloc concrete assembly step targeting `asm_neon_ext` / `asm_forms` / `isa_tables`.
    Deferred(Box<AsmDeferred>),
}

/// One piece of a deferred concrete AArch64 inline-assembly operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeferredPart {
    Lit(String),
    Gpr { op_idx: u16, is_w: bool },
    Vec { op_idx: u16, prefix: char },
    SveZ { op_idx: u16 },
    SveP { op_idx: u16 },
}

/// Post-regalloc concrete AArch64 instruction assembled once `wz-regalloc` assigns `PReg`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsmDeferred {
    pub mnemonic: String,
    pub operands: Vec<Vec<DeferredPart>>,
}

/// Payload for [`MKind::InlineAsm`].
#[derive(Clone, Debug, PartialEq)]
pub struct InlineAsmData {
    pub steps: Vec<AsmStep>,
    pub label_count: u32,
    pub pure_asm: bool,
    pub nomem: bool,
    pub may_unwind: bool,
    pub noreturn: bool,
}

/// Payload for [`MKind::InlineAsmBr`].
#[derive(Clone, Debug, PartialEq)]
pub struct InlineAsmBrData {
    pub steps: Vec<crate::isel::asm::asm_br::AsmBrStep>,
    pub fallthrough: Option<MBlock>,
    pub label_targets: Vec<MBlock>,
    pub noreturn: bool,
    /// When `true`, all label jumps redirect to a post-asm local exit label so `DefPt` edits
    /// execute on both taken and fallthrough paths before the trailing `MKind::Jump`/`Trap`.
    pub local_exit: bool,
}

impl InlineAsmBrData {
    /// Iterates over all machine successor blocks (`fallthrough` if present, then `label_targets`).
    pub fn targets(&self) -> impl Iterator<Item = MBlock> + '_ {
        self.fallthrough
            .into_iter()
            .chain(self.label_targets.iter().copied())
    }
}

/// Payload for [`MKind::JumpTable`].
#[derive(Clone, Debug, PartialEq)]
pub struct JumpTableData {
    pub bits: u8,
    pub outliers: Vec<(u64, MBlock)>,
    pub default: MBlock,
    pub targets: Vec<MBlock>,
}

/// Payload for [`MKind::SwitchChain`].
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchChainData {
    pub bits: u8,
    pub cases: Vec<(u128, MBlock)>,
    pub default: MBlock,
}

/// Instruction kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum MKind {
    /// A real instruction with placeholder registers.
    Real(A64Inst),
    /// `ops[0]` (def, GPR) = 64-bit constant.
    Const { bits: u64 },
    /// `ops[0]` (def, FP) = floating constant.
    FConst { size: FpSize, bits: u64 },
    /// `ops[0]` (def, Vec128) = 128-bit vector constant (indexed into [`VCode::vconsts`];
    /// emitted via `movi` or 16B literal pool).
    VConst { idx: u32 },
    /// 2-register `tbl vd.16b, {vn.16b, vn+1.16b}, vm.16b`:
    /// `ops[0]` (def, Vec128) = dst, `ops[1]` (fixed `v28`) = table lo,
    /// `ops[2]` (fixed `v29`) = table hi, `ops[3]` (use, Vec128) = byte indices.
    VecTbl2,
    /// Interleaving NEON structure load `ld{n} {v24.<arr>, ...}, [xAddr]`:
    /// `ops[0..n]` (fixed defs `v24..v24+n`), `ops[n]` (use, GPR) = base address.
    VecLdStruct { arr: VArr, n: u8 },
    /// Interleaving NEON structure store `st{n} {v24.<arr>, ...}, [xAddr]`:
    /// `ops[0..n]` (fixed uses `v24..v24+n`), `ops[n]` (use, GPR) = base address.
    VecStStruct { arr: VArr, n: u8 },
    /// `ops[0]` (def) = address of frame object `obj` + `addend`.
    FrameAddr { obj: u32, addend: i64 },
    /// `ops[0]` (def) = address of `sym` + `addend` (`got`: load it from the GOT).
    SymAddr { sym: SymRef, addend: i64, got: bool },
    /// `ops[0]` (def, fixed `x0`) = address of Darwin TLV `sym` (clobbers only `tlv_clobbers()`).
    Tlv { sym: SymRef },
    /// `ops[0]` (def, GPR) = address of Linux ELF64 Local-Exec TLS `sym`.
    TlsElfLe { sym: SymRef },
    /// `ops[0]` (def, GPR) = address of Linux ELF64 Initial-Exec TLS `sym`.
    TlsElfIe { sym: SymRef },
    /// `ops[0]` (def, GPR) = address of Linux ELF64 General-Dynamic (`TLSDESC`) TLS `sym`
    /// (clobbers only `tlsdesc_clobbers()`, plus `x30`/`lr` and `NZCV`).
    TlsElfGd { sym: SymRef },
    /// `ops[0]` (def, GPR) = address of Windows ARM64 PE/COFF TLS `sym` via `x18 + 0x58` and `_tls_index`.
    TlsWinArm64 { sym: SymRef, tls_index: SymRef },
    /// `ops[0]` (use, GPR) = pointer to `va_list` storage initialized per `VCode::variadic`.
    VaStart,
    /// Load (`ops[0]` def) or store (`ops[0]` use); `ops[1]` is the base register for
    /// [`MBase::Reg`]. When `volatile` is true, emitted as `Item::PinnedWord` so neither
    /// `compute_ldp_stp_pairing` nor `peephole_pair_ldst` merges it into `ldp`/`stp`.
    /// When `zero` is `true` (`!load` and integer `op`), stores `wzr`/`xzr` with no data
    /// operand (`ops[0]` is the base register for [`MBase::Reg`]).
    Mem { load: bool, op: MemOp, base: MBase, off: i64, volatile: bool, zero: bool },
    /// Function entry: defines the incoming register arguments (fixed defs).
    Args,
    /// Call; operands: `[callee?] + fixed arg uses + fixed result defs + clobbers`.
    Call { tgt: CallTgt },
    /// Sibling tail call; operands: `[callee (fixed x9)?] + fixed arg uses`.
    /// Tears down the current frame and branches directly to `tgt` without pushing a new frame.
    TailCall { tgt: CallTgt },
    /// Itanium `invoke`: a call that *terminates* its block (operands: `[callee?] +
    /// fixed arg uses + clobbers`, no defs). Falls through / jumps to `normal`;
    /// the unwinder enters `unwind` (a landing-pad entry block for `unwind_ir`).
    Invoke { tgt: CallTgt, normal: MBlock, unwind: MBlock, unwind_ir: wz_ir::BlockId },
    /// No code: defines its operands in fixed registers at a block head (results
    /// of an `Invoke`, or `x0`/`x1` = exception pointer / selector at a landing pad).
    FixedDefs,
    /// Return (fixed uses of the return registers); expands to the epilogue.
    Ret,
    /// Unconditional jump.
    Jump { target: MBlock },
    /// `b.cond taken` on flags set by the previous instruction, else `not_taken`.
    BrFlags { cond: Cond, taken: MBlock, not_taken: MBlock },
    /// `cbz`/`cbnz` on `ops[0]` (GPR).
    BrZero { size: Size, nonzero: bool, taken: MBlock, not_taken: MBlock },
    /// Branch on bit `bit` (`0..=63`) of `ops[0]` (`tbnz` when `nonzero`, `tbz` when `!nonzero`).
    BrBit { bit: u8, nonzero: bool, taken: MBlock, not_taken: MBlock },
    /// Bounds-checked jump table on `ops[1]` (64-bit index), with `0..=3` peeled
    /// sparse outlier comparisons against raw scrutinee `ops[0]` (width `bits`):
    /// `index >= targets.len()` goes to `default`.
    JumpTable(Box<JumpTableData>),
    /// Compare chain on the scrutinee (`ops[0]`, plus `ops[1]` = high half for i128).
    SwitchChain(Box<SwitchChainData>),
    /// `brk #imm` (traps; never returns).
    Trap { imm: u16 },
    /// Unreachable marker lowered as `brk #imm`; unlike [`MKind::Trap`], may be elided
    /// when immediately preceded by a noreturn `bl` and strictly before `code_end`.
    Unreachable { imm: u16 },
    /// Inline copy of `len` bytes from `ops[1]` to `ops[0]` (`overlap`: memmove).
    /// When `overlap && len > 16`, trailing early-clobber FP `Q` registers (`ops[2..]`)
    /// buffer all source bytes before any store executes.
    InlineCopy { len: u32, overlap: bool },
    /// Runtime-length inline small `memcpy` (`<= 32` bytes fast path with NEON `16..=32`
    /// and branchless `1..=3` overlapping loads/stores, `> 32` falls back to `bl sym`).
    /// When `inline_fast` is `true` (e.g. inside a loop), emits the fast path inline to avoid
    /// call overhead; otherwise delegates to the shared frameless `__wz_copy_dyn_32` stub.
    /// Operands: fixed uses `ops[0]` = `dst` (`x0`), `ops[1]` = `src` (`x1`), `ops[2]` = `len` (`x2`),
    /// plus `CallClobberSet` (clobbers caller-saved GPR/FP regs and `x30` on slow path).
    InlineCopyDyn { sym: SymRef, inline_fast: bool },
    /// Leaf runtime-length inline `memcpy` (`len <= max_len <= 64`) from a bounded local
    /// `StackSlot` (no `bl _memcpy`, no `CallClobberSet`, arbitrary GPRs).
    /// Operands: `ops[0..3]` = uses `(dst, src, len)`, `ops[3]` = early-clobber GPR `t0`,
    /// `ops[4..6]` = early-clobber FP `Q` temps `(q0, q1)`.
    InlineCopySmall { max_len: u8 },
    /// Inline fill of `len` bytes at `ops[0]` with the byte in `ops[1]` (or `byte`).
    InlineFill { len: u32, byte: Option<u8> },
    /// Runtime-length inline NEON fill of `ops[1]` bytes at `ops[0]` using scratch
    /// early-clobbers `ops[2]` (cur GPR), `ops[3]` (rem GPR), `ops[4]` (splat V128),
    /// and optional dynamic byte `ops[5]` when `byte.is_none()`.
    InlineFillDyn { byte: Option<u8> },
    /// Atomic RMW via an exclusive-monitor LL/SC loop:
    /// `ops[0]` (early-clobber def) = old value, `ops[1]` = pointer, `ops[2]` = operand.
    AtomicRmwLlsc {
        op: wz_ir::AtomicRmwOp,
        size: MemSize,
        acquire: bool,
        release: bool,
    },
    /// Atomic compare-exchange (8/16/32/64-bit) via LL/SC retry loop with `clrex` on mismatch:
    /// `ops[0]` (early-clobber def) = old value, `ops[1]` = pointer, `ops[2]` = expected, `ops[3]` = desired.
    AtomicCasLlsc {
        size: MemSize,
        acquire: bool,
        release: bool,
    },
    /// 128-bit LSE `casp{,a,l,al}`:
    /// fixed uses `(x0, x1)` = expected, `(x2, x3)` = desired, `x4` = ptr; fixed defs `(x0, x1)` = old.
    AtomicCas128Lse {
        acquire: bool,
        release: bool,
    },
    /// 128-bit LL/SC compare-exchange via `ld{a}xp`/`st{l}xp` + `clrex`:
    /// `ops[0]` (early-clobber) = old_lo, `ops[1]` (early-clobber) = old_hi,
    /// `ops[2]` = ptr, `ops[3]` = exp_lo, `ops[4]` = exp_hi, `ops[5]` = des_lo, `ops[6]` = des_hi.
    AtomicCas128Llsc {
        acquire: bool,
        release: bool,
    },
    /// 128-bit atomic load via single-copy atomic `ldp` (FEAT_LSE2) + barriers:
    /// `ops[0]` (early-clobber) = lo, `ops[1]` (early-clobber) = hi, `ops[2]` = ptr.
    AtomicLoad128Lse2 {
        order: wz_ir::AtomicOrder,
    },
    /// 128-bit atomic load via `ld{a}xp`/`st{l}xp` retry loop:
    /// `ops[0]` (early-clobber) = lo, `ops[1]` (early-clobber) = hi, `ops[2]` = ptr.
    AtomicLoad128Llsc {
        acquire: bool,
        release: bool,
    },
    /// 128-bit atomic store via `ld{a}xp`/`st{l}xp` retry loop:
    /// `ops[0]` = ptr, `ops[1]` = val_lo, `ops[2]` = val_hi.
    AtomicStore128Llsc {
        acquire: bool,
        release: bool,
    },
    /// 128-bit atomic RMW via `ld{a}xp`/`st{l}xp` retry loop:
    /// `ops[0]` (early-clobber) = old_lo, `ops[1]` (early-clobber) = old_hi,
    /// `ops[2]` (early-clobber) = tmp_lo, `ops[3]` (early-clobber) = tmp_hi,
    /// `ops[4]` = ptr, `ops[5]` = val_lo, `ops[6]` = val_hi.
    AtomicRmw128Llsc {
        op: wz_ir::AtomicRmwOp,
        acquire: bool,
        release: bool,
    },
    /// Target inline assembly sequence.
    InlineAsm(Box<InlineAsmData>),
    /// Target branching inline assembly terminator (`asm_goto` / `asm_goto_with_outputs`).
    InlineAsmBr(Box<InlineAsmBrData>),
    /// AArch64 SVE / SVE2 pseudo-instruction.
    Sve(Box<crate::isel::sve::SveVInst>),
    /// No code.
    Nop,
}

impl MKind {
    pub fn is_terminator(&self) -> bool {
        use MKind::*;
        matches!(
            self,
            Ret | TailCall { .. }
                | Invoke { .. }
                | Jump { .. }
                | BrFlags { .. }
                | BrZero { .. }
                | BrBit { .. }
                | JumpTable(_)
                | SwitchChain(_)
                | Trap { .. }
                | Unreachable { .. }
        ) || matches!(self, InlineAsmBr(data) if !data.local_exit)
    }
}

/// One machine instruction (compact 48-byte layout).
#[derive(Clone, Debug)]
pub struct VInst {
    pub kind: MKind,
    pub ops_start: u32,
    pub ops_len: u16,
    pub is_call: bool,
    /// Move destination vreg when this instruction is a coalescable copy, or [`VInst::NO_MOVE`].
    pub move_dst: VReg,
    /// Move source vreg when `move_dst != VInst::NO_MOVE`.
    pub move_src: VReg,
    /// Source `wz_ir::InstId::raw()` for debug line-table mapping, if any.
    pub ir_inst: Option<u32>,
}

impl VInst {
    /// Sentinel value for `move_dst`/`move_src` indicating a non-move instruction.
    pub const NO_MOVE: VReg = VReg(u32::MAX);

    #[inline]
    pub fn is_move(&self) -> Option<(VReg, VReg)> {
        if self.move_dst == Self::NO_MOVE {
            None
        } else {
            Some((self.move_dst, self.move_src))
        }
    }

    #[inline]
    pub fn set_move(&mut self, dst: VReg, src: VReg) {
        self.move_dst = dst;
        self.move_src = src;
    }
}

/// One machine block.
#[derive(Clone, Debug, Default)]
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

/// Rematerialization side tables (indices used by [`RematKind`]).
#[derive(Clone, Debug, Default)]
pub struct RematTables {
    /// `StackSlotAddr(i)` -> (frame object, addend).
    pub frame: Vec<(u32, i64)>,
    /// `GlobalAddr(i)` -> (symbol, addend, via GOT).
    pub sym: Vec<(SymRef, i64, bool)>,
}

/// A function in machine form.
/// Variadic function prologue / `va_start` metadata carried on [`VCode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariadicInfo {
    /// Linux AAPCS64: 32-byte `struct __va_list`, register-save `FrameObj` holding VR + GP areas.
    LinuxAapcs64 {
        fixed_ngrn: u8,
        fixed_nsrn: u8,
        fixed_stack_off: u32,
        save_obj: u32,
        vr_bytes: u32,
        gr_bytes: u32,
    },
    /// Apple Darwin AAPCS64: `char*` pointing directly to `x29 + 16 + fixed_stack_off`.
    DarwinAapcs64 { fixed_stack_off: u32 },
    /// Windows ARM64: 64-byte register home area contiguous below caller stack args (`x29 + 16..80`).
    WindowsArm64 { fixed_ngrn: u8, fixed_stack_off: u32 },
}

#[derive(Clone, Debug, Default)]
pub struct VCode {
    pub insts: Vec<VInst>,
    pub ops: Vec<Operand>,
    pub blocks: Vec<VBlock>,
    pub classes: Vec<RegClass>,
    pub remat: Vec<Option<RematKind>>,
    pub remat_tables: RematTables,
    /// Side table of 128-bit vector constants referenced by [`MKind::VConst`].
    pub vconsts: Vec<[u8; 16]>,
    /// Variadic prologue / `va_start` layout when compiling a C-variadic function.
    pub variadic: Option<VariadicInfo>,
    /// `(vinst_index, seh_state)` entries for MSVC Windows ARM64 SEH `Invoke` calls.
    pub seh_invoke_states: Vec<(u32, i32)>,
    /// Machine blocks whose labels must never be forwarded/elided (e.g. SEH `CatchRet` targets).
    pub pinned_mblocks: Vec<MBlock>,
    /// When `true`, `emit` populates per-machine-block byte offsets for SEH `CatchRet`.
    pub record_block_offsets: bool,
    /// Whether a spill may be stored at several rarely run places instead of at the definition.
    pub sink_spills: bool,
}

impl VCode {
    /// Drop the dead normal edge of an invoke that can only unwind. The call
    /// and its exception edge still emit normally, including both LSDA labels.
    /// Leave a real instruction after the call so LR stays inside the function.
    pub(crate) fn skip_unreachable_returns(&self, skip: &mut [bool], target: &mut [usize]) {
        let last = self.blocks.iter().rposition(|b| {
            b.start < b.end && matches!(
                self.insts[b.end as usize - 1].kind,
                MKind::Ret | MKind::TailCall { .. } | MKind::Invoke { .. }
            )
        });
        let Some(last) = last else { return };
        for (p, pred) in self.blocks[..last].iter().enumerate() {
            if skip[p] || pred.start == pred.end {
                continue;
            }
            let MKind::Invoke { normal, unwind, .. } = self.insts[pred.end as usize - 1].kind
            else { continue };
            let n = normal as usize;
            let block = &self.blocks[n];
            // Never redirect a shared exit, an explicit trap, or a handler.
            if n <= p || normal == unwind || skip[n] || block.preds.as_slice() != [Block(p as u32)]
                || block.end != block.start + 1
                || !matches!(self.insts[block.start as usize].kind, MKind::Unreachable { .. })
            {
                continue;
            }
            // The next live block is just an address for the unused normal label.
            // Each scan stops no later than the next invoke (which cannot be skipped).
            skip[n] = true;
            target[n] = (p + 1..=last).find(|&i| !skip[i]).expect("live return PC");
        }
    }

    pub fn new_vreg(&mut self, class: RegClass) -> VReg {
        self.classes.push(class);
        self.remat.push(None);
        VReg(self.classes.len() as u32 - 1)
    }

    #[inline]
    pub fn push_vconst(&mut self, bytes: [u8; 16]) -> u32 {
        let idx = self.vconsts.len() as u32;
        self.vconsts.push(bytes);
        idx
    }

    pub fn inst_ops(&self, i: usize) -> &[Operand] {
        let s = self.insts[i].ops_start as usize;
        &self.ops[s..s + self.insts[i].ops_len as usize]
    }

    /// Eliminates pure, non-flag-setting dead `VInst`s whose defined `VReg`s have
    /// zero uses (across all remaining instructions and block `phi_inputs`) to fixpoint,
    /// then compacts `insts`/`ops` and updates `VBlock::{start, end}` ranges.
    pub fn eliminate_dead_insts(&mut self) {
        self.eliminate_dead_insts_with_limit(false);
    }

    /// Eliminates dead `VInst`s and dead `VBlock::phis`; when `single_pass` is true (`-O0`),
    /// performs one fast reverse refcount pass instead of full mark-and-sweep.
    pub fn eliminate_dead_insts_with_limit(&mut self, single_pass: bool) {
        let n_insts = self.insts.len();
        let n_vregs = self.classes.len();
        if n_insts == 0 || n_vregs == 0 {
            return;
        }

        if !single_pass {
            self.eliminate_dead_mark_sweep();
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
            for op in self.inst_ops(i) {
                if let Operand::Use(v, _) = *op {
                    uses[v.index()] += 1;
                }
            }
        }

        let mut dead = vec![false; n_insts];
        let mut any_dead = false;
        for bi in (0..self.blocks.len()).rev() {
            let start = self.blocks[bi].start as usize;
            let end = self.blocks[bi].end as usize;
            for i in (start..end).rev() {
                if dead[i] {
                    continue;
                }
                let vi = &self.insts[i];
                if vi.is_call || vi.kind.is_terminator() || !is_dce_safe_kind(&vi.kind) {
                    continue;
                }
                let ops = self.inst_ops(i);
                let mut def_count = 0usize;
                let mut can_drop = true;
                for op in ops {
                    match *op {
                        Operand::Def(v, Constraint::AnyReg | Constraint::Tied(_)) => {
                            def_count += 1;
                            if uses[v.index()] != 0 {
                                can_drop = false;
                                break;
                            }
                        }
                        Operand::Def(_, Constraint::Fixed(_))
                        | Operand::EarlyClobber(..)
                        | Operand::CallClobberSet(_) => {
                            can_drop = false;
                            break;
                        }
                        Operand::Use(..) => {}
                    }
                }
                if def_count == 0 || !can_drop {
                    continue;
                }
                dead[i] = true;
                any_dead = true;
                let ops_start = vi.ops_start as usize;
                let ops_end = ops_start + vi.ops_len as usize;
                for k in ops_start..ops_end {
                    match self.ops[k] {
                        Operand::Use(v, _) => {
                            uses[v.index()] = uses[v.index()].saturating_sub(1);
                        }
                        Operand::Def(v, _) => {
                            self.remat[v.index()] = None;
                        }
                        _ => {}
                    }
                }
            }
        }

        if any_dead {
            self.compact_dead_insts(&dead);
        }
    }

    /// Full mark-and-sweep DCE over pure side-effect-free `VInst`s and `VBlock::phis`.
    /// Never removes calls, loads, stores, atomics, branches, flag-setters, fixed/early-clobber
    /// defs, or inline asm; reclaims dead `Const`/`SymAddr`/ALU chains and dead phi cycles.
    // Test an extracted bit directly in its source register. Run this
    // before marking liveness so the shift disappears if no one else uses
    // it. A mask/truncation can still be present until the sweep.
    fn fold_bit_branches(&mut self) {
        use crate::enc::BitfieldOp;
        for block in &self.blocks {
            let end = block.end as usize;
            if end <= block.start as usize + 1 {
                continue;
            }
            let branch = end - 1;
            let MKind::BrBit { bit, .. } = self.insts[branch].kind else {
                continue;
            };
            let &[Operand::Use(v, Constraint::AnyReg)] = self.inst_ops(branch) else {
                continue;
            };
            for idx in ((block.start as usize).max(branch.saturating_sub(3))..branch).rev() {
                let &[
                    Operand::Def(dst, Constraint::AnyReg),
                    Operand::Use(src, Constraint::AnyReg),
                ] = self.inst_ops(idx)
                else {
                    break;
                };
                if dst != v {
                    continue;
                }
                let MKind::Real(A64Inst::Bitfield {
                    op: BitfieldOp::Ubfm | BitfieldOp::Sbfm,
                    rd,
                    rn,
                    immr,
                    imms,
                    ..
                }) = self.insts[idx].kind
                else {
                    break;
                };
                if rd != Gpr::new(0)
                    || rn != Gpr::new(1)
                    || dst == src
                    || immr > imms
                    || bit > imms - immr
                {
                    break;
                }
                // VCode may have multiple definitions. Do not read a
                // different instance of the source value at the branch.
                if (idx + 1..branch)
                    .any(|j| matches!(self.inst_ops(j)[0],Operand::Def(x,_) if x==src))
                {
                    break;
                }
                let pos = self.insts[branch].ops_start as usize;
                self.ops[pos] = Operand::Use(src, Constraint::AnyReg);
                if let MKind::BrBit { bit, .. } = &mut self.insts[branch].kind {
                    *bit += immr;
                }
                break;
            }
        }
    }

    fn eliminate_dead_mark_sweep(&mut self) {
        self.fold_bit_branches();
        let n_insts = self.insts.len();
        let n_vregs = self.classes.len();

        let mut live_vreg = vec![false; n_vregs];
        let mut live_inst = vec![false; n_insts];
        let mut work: Vec<VReg> = Vec::new();

        // Singly-linked def lists per vreg (handles both SSA single-def and rare multi-def).
        let mut def_inst_head = vec![u32::MAX; n_vregs];
        let mut def_inst_nodes: Vec<(u32, u32)> = Vec::new();
        let mut def_phi_head = vec![u32::MAX; n_vregs];
        let mut def_phi_nodes: Vec<(u32, u32, u32)> = Vec::new();

        for (bi, blk) in self.blocks.iter().enumerate() {
            for (ki, &v) in blk.phis.iter().enumerate() {
                let idx = v.index();
                let next = def_phi_head[idx];
                def_phi_head[idx] = def_phi_nodes.len() as u32;
                def_phi_nodes.push((bi as u32, ki as u32, next));
            }
        }

        for (i, live) in live_inst.iter_mut().enumerate().take(n_insts) {
            let vi = &self.insts[i];
            let ops = self.inst_ops(i);
            let mut root = vi.is_call || vi.kind.is_terminator() || !is_dce_safe_kind(&vi.kind);
            let mut def_count = 0usize;
            if !root {
                for op in ops {
                    match *op {
                        Operand::Def(_, Constraint::AnyReg | Constraint::Tied(_)) => {
                            def_count += 1;
                        }
                        Operand::Def(_, Constraint::Fixed(_))
                        | Operand::EarlyClobber(..)
                        | Operand::CallClobberSet(_) => {
                            root = true;
                            break;
                        }
                        Operand::Use(..) => {}
                    }
                }
                if def_count == 0 {
                    root = true;
                }
            }
            if root {
                *live = true;
                for op in ops {
                    if let Operand::Use(v, _) = *op
                        && !live_vreg[v.index()]
                    {
                        live_vreg[v.index()] = true;
                        work.push(v);
                    }
                }
            } else {
                for op in ops {
                    if let Operand::Def(v, Constraint::AnyReg | Constraint::Tied(_)) = *op {
                        let idx = v.index();
                        let next = def_inst_head[idx];
                        def_inst_head[idx] = def_inst_nodes.len() as u32;
                        def_inst_nodes.push((i as u32, next));
                    }
                }
            }
        }

        while let Some(v) = work.pop() {
            let mut cur_i = def_inst_head[v.index()];
            while cur_i != u32::MAX {
                let (inst_idx, next) = def_inst_nodes[cur_i as usize];
                cur_i = next;
                let ii = inst_idx as usize;
                if !live_inst[ii] {
                    live_inst[ii] = true;
                    for op in self.inst_ops(ii) {
                        if let Operand::Use(u, _) = *op
                            && !live_vreg[u.index()]
                        {
                            live_vreg[u.index()] = true;
                            work.push(u);
                        }
                    }
                }
            }
            let mut cur_p = def_phi_head[v.index()];
            while cur_p != u32::MAX {
                let (bi, ki, next) = def_phi_nodes[cur_p as usize];
                cur_p = next;
                let blk = &self.blocks[bi as usize];
                for inputs in &blk.phi_inputs {
                    if let Some(&u) = inputs.get(ki as usize)
                        && !live_vreg[u.index()]
                    {
                        live_vreg[u.index()] = true;
                        work.push(u);
                    }
                }
            }
        }

        let mut dead = vec![false; n_insts];
        let mut any_dead = false;
        for i in 0..n_insts {
            if !live_inst[i] {
                dead[i] = true;
                any_dead = true;
                let vi = &self.insts[i];
                let os = vi.ops_start as usize;
                let oe = os + vi.ops_len as usize;
                for k in os..oe {
                    if let Operand::Def(v, _) = self.ops[k] {
                        self.remat[v.index()] = None;
                    }
                }
            }
        }

        for blk in &mut self.blocks {
            if blk.phis.is_empty() {
                continue;
            }
            let keep: Vec<bool> = blk.phis.iter().map(|v| live_vreg[v.index()]).collect();
            if keep.iter().all(|&k| k) {
                continue;
            }
            let mut idx = 0usize;
            blk.phis.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
            for inputs in &mut blk.phi_inputs {
                let mut p_idx = 0usize;
                inputs.retain(|_| {
                    let k = keep[p_idx];
                    p_idx += 1;
                    k
                });
            }
        }

        if any_dead {
            self.compact_dead_insts(&dead);
        }
    }

    fn compact_dead_insts(&mut self, dead: &[bool]) {
        let track_seh = !self.seh_invoke_states.is_empty();
        let mut old_to_new = if track_seh {
            vec![u32::MAX; self.insts.len()]
        } else {
            Vec::new()
        };
        let mut new_insts = Vec::with_capacity(self.insts.len());
        let mut new_ops = Vec::with_capacity(self.ops.len());
        for blk in &mut self.blocks {
            let new_start = new_insts.len() as u32;
            let old_start = blk.start as usize;
            let old_end = blk.end as usize;
            for (i, &is_dead) in dead.iter().enumerate().take(old_end).skip(old_start) {
                if is_dead {
                    continue;
                }
                if track_seh {
                    old_to_new[i] = new_insts.len() as u32;
                }
                let mut vi = self.insts[i].clone();
                let os = vi.ops_start as usize;
                let oe = os + vi.ops_len as usize;
                vi.ops_start = new_ops.len() as u32;
                new_ops.extend_from_slice(&self.ops[os..oe]);
                new_insts.push(vi);
            }
            blk.start = new_start;
            blk.end = new_insts.len() as u32;
            debug_assert!(
                blk.start < blk.end,
                "VCode DCE must never leave a block empty"
            );
        }
        if track_seh {
            for (idx, _) in &mut self.seh_invoke_states {
                *idx = old_to_new[*idx as usize];
            }
            self.seh_invoke_states.retain(|&(idx, _)| idx != u32::MAX);
        }
        self.insts = new_insts;
        self.ops = new_ops;
    }
}

fn is_dce_safe_kind(kind: &MKind) -> bool {
    match kind {
        MKind::Const { .. }
        | MKind::FConst { .. }
        | MKind::VConst { .. }
        | MKind::FrameAddr { .. }
        | MKind::SymAddr { .. } => true,
        MKind::Real(inst) => {
            is_dce_safe_a64_int(inst) || is_dce_safe_a64_fp(inst) || is_dce_safe_a64_vec(inst)
        }
        _ => false,
    }
}

fn is_dce_safe_a64_int(inst: &A64Inst) -> bool {
    match *inst {
        A64Inst::AddSubImm { op, .. }
        | A64Inst::AddSubShifted { op, .. }
        | A64Inst::AddSubExtended { op, .. } => !op.sets_flags(),
        A64Inst::AddSubCarry { op, .. } => !matches!(op, CarryOp::Adcs | CarryOp::Sbcs),
        A64Inst::LogicalShifted { op, .. } => !matches!(op, LogicOp::Ands | LogicOp::Bics),
        A64Inst::LogicalImm { op, .. } => op != crate::enc::LogicImmOp::Ands,
        A64Inst::MovWide { .. } | A64Inst::Adr { .. } | A64Inst::Adrp { .. } => true,
        A64Inst::DataProc1 { .. } | A64Inst::DataProc2 { .. } | A64Inst::DataProc3 { .. } => true,
        A64Inst::Bitfield { .. } | A64Inst::Extr { .. } | A64Inst::CondSelect { .. } => true,
        _ => false,
    }
}

fn is_dce_safe_a64_fp(inst: &A64Inst) -> bool {
    if matches!(
        *inst,
        A64Inst::FpUnary { .. }
            | A64Inst::FpCvt { .. }
            | A64Inst::FpBinary { .. }
            | A64Inst::FpTernary { .. }
            | A64Inst::FpCsel { .. }
            | A64Inst::FpMovImm { .. }
    ) {
        return true;
    }
    matches!(
        *inst,
        A64Inst::FmovToGpr { .. }
            | A64Inst::FmovFromGpr { .. }
            | A64Inst::FmovToGprHigh { .. }
            | A64Inst::FmovFromGprHigh { .. }
            | A64Inst::FpToInt { .. }
            | A64Inst::IntToFp { .. }
    )
}

fn is_dce_safe_a64_vec(inst: &A64Inst) -> bool {
    if matches!(
        *inst,
        A64Inst::VecBinary { .. }
            | A64Inst::VecIndexed { .. }
            | A64Inst::VecUnary { .. }
            | A64Inst::VecAcross { .. }
            | A64Inst::VecShiftImm { .. }
            | A64Inst::VecMovi { .. }
            | A64Inst::VecOrrImm { .. }
            | A64Inst::VecBicImm { .. }
            | A64Inst::VecFmovImm { .. }
            | A64Inst::VecExt { .. }
    ) {
        return true;
    }
    matches!(
        *inst,
        A64Inst::VecTbl { .. }
            | A64Inst::VecDupElement { .. }
            | A64Inst::VecDupGpr { .. }
            | A64Inst::VecInsElement { .. }
            | A64Inst::VecInsGpr { .. }
            | A64Inst::VecUmov { .. }
            | A64Inst::VecSmov { .. }
    )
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
        &self.blocks[block.index()].phi_inputs[pred_index]
    }
    fn operands(&self, inst: Inst) -> &[Operand] {
        self.inst_ops(inst.index())
    }
    fn is_call(&self, inst: Inst) -> bool {
        self.insts[inst.index()].is_call
    }
    fn is_move(&self, inst: Inst) -> Option<(VReg, VReg)> {
        self.insts[inst.index()].is_move()
    }
    fn loop_depth(&self, block: Block) -> u32 {
        let b = &self.blocks[block.index()];
        if b.cold { 0 } else { b.loop_depth }
    }
    fn is_cold(&self, block: Block) -> bool {
        self.blocks[block.index()].cold
    }
    fn may_sink_spills(&self) -> bool {
        self.sink_spills
    }
    fn vreg_class(&self, vreg: VReg) -> RegClass {
        self.classes[vreg.index()]
    }
    fn remat(&self, vreg: VReg) -> Option<RematKind> {
        self.remat[vreg.index()]
    }
}

/// Stack-buffered builder for one instruction's operand list; avoids heap allocation
/// for instructions with `<= 8` register operands (99.9% of AArch64 instructions).
pub struct OpList {
    inline: [Operand; 8],
    inline_len: u8,
    overflow: Vec<Operand>,
    pub clobbers: Option<PRegSet>,
}

const DUMMY_OP: Operand = Operand::Use(VReg(0), Constraint::AnyReg);

impl Default for OpList {
    #[inline]
    fn default() -> Self {
        Self {
            inline: [DUMMY_OP; 8],
            inline_len: 0,
            overflow: Vec::new(),
            clobbers: None,
        }
    }
}

impl OpList {
    #[inline]
    fn len(&self) -> usize {
        self.inline_len as usize + self.overflow.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0 && self.clobbers.is_none()
    }

    #[inline]
    pub(crate) fn has_def(&self) -> bool {
        self.inline[..self.inline_len as usize]
            .iter()
            .chain(self.overflow.iter())
            .any(Operand::is_def)
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<Operand> {
        if idx < self.inline_len as usize {
            Some(self.inline[idx])
        } else {
            self.overflow.get(idx - self.inline_len as usize).copied()
        }
    }

    #[inline]
    fn push_raw(&mut self, op: Operand) {
        if (self.inline_len as usize) < 8 && self.overflow.is_empty() {
            self.inline[self.inline_len as usize] = op;
            self.inline_len += 1;
        } else {
            self.overflow.push(op);
        }
    }

    fn push(&mut self, op: Operand) -> u8 {
        let k = self.len();
        assert!(k <= 30, "too many register operands on one instruction");
        self.push_raw(op);
        k as u8
    }
    /// Appends all operands (and any call clobber set) directly into `dst`.
    #[inline]
    pub fn extend_into(self, dst: &mut Vec<Operand>) {
        dst.extend_from_slice(&self.inline[..self.inline_len as usize]);
        if !self.overflow.is_empty() {
            dst.extend_from_slice(&self.overflow);
        }
        if let Some(c) = self.clobbers {
            dst.push(Operand::CallClobberSet(c));
        }
    }
    /// Placeholder GPR for a use of `v`.
    pub fn ug(&mut self, v: VReg) -> Gpr {
        Gpr::new(self.use_idx(v))
    }
    /// Placeholder GPR for a def of `v`.
    pub fn dg(&mut self, v: VReg) -> Gpr {
        Gpr::new(self.push(Operand::Def(v, Constraint::AnyReg)))
    }
    /// Placeholder vector register for a use of `v`.
    pub fn uv(&mut self, v: VReg) -> PhysVReg {
        PhysVReg::new(self.use_idx(v))
    }
    /// Placeholder vector register for a def of `v`.
    pub fn dv(&mut self, v: VReg) -> PhysVReg {
        PhysVReg::new(self.push(Operand::Def(v, Constraint::AnyReg)))
    }
    /// Use operand, deduplicated for repeated plain uses of the same vreg.
    fn use_idx(&mut self, v: VReg) -> u8 {
        for (k, o) in self.inline[..self.inline_len as usize].iter().enumerate() {
            if matches!(o, Operand::Use(u, Constraint::AnyReg) if *u == v) {
                return k as u8;
            }
        }
        for (k, o) in self.overflow.iter().enumerate() {
            if matches!(o, Operand::Use(u, Constraint::AnyReg) if *u == v) {
                return (self.inline_len as usize + k) as u8;
            }
        }
        self.push(Operand::Use(v, Constraint::AnyReg))
    }
    pub fn raw(&mut self, op: Operand) -> u8 {
        self.push(op)
    }
    /// Appends an operand without the 31-placeholder limit (for `InlineAsm` / calls).
    pub fn push_unbounded(&mut self, op: Operand) -> u16 {
        let k = self.len();
        assert!(k < usize::from(u16::MAX), "too many operands on one instruction");
        self.push_raw(op);
        k as u16
    }
}

/// Rewrites every register field of `inst` through `g` (general registers other
/// than `SP`/`ZR`) and `v` (vector registers).
pub fn map_regs(inst: &A64Inst, g: &dyn Fn(Gpr) -> Gpr, v: &dyn Fn(PhysVReg) -> PhysVReg) -> A64Inst {
    let gm = |r: Gpr| if r.is_sp() || r.is_zr() { r } else { g(r) };
    let mode = |m: AddrMode| match m {
        AddrMode::Reg { rm, extend, shifted } => AddrMode::Reg {
            rm: gm(rm),
            extend,
            shifted,
        },
        other => other,
    };
    let mut i = *inst;
    use A64Inst as I;
    match &mut i {
        I::AddSubImm { rd, rn, .. }
        | I::LogicalImm { rd, rn, .. }
        | I::DataProc1 { rd, rn, .. }
        | I::Bitfield { rd, rn, .. } => {
            *rd = gm(*rd);
            *rn = gm(*rn);
        }
        I::AddSubShifted { rd, rn, rm, .. }
        | I::AddSubExtended { rd, rn, rm, .. }
        | I::AddSubCarry { rd, rn, rm, .. }
        | I::LogicalShifted { rd, rn, rm, .. }
        | I::DataProc2 { rd, rn, rm, .. }
        | I::Extr { rd, rn, rm, .. }
        | I::CondSelect { rd, rn, rm, .. } => {
            *rd = gm(*rd);
            *rn = gm(*rn);
            *rm = gm(*rm);
        }
        I::DataProc3 { rd, rn, rm, ra, .. } => {
            *rd = gm(*rd);
            *rn = gm(*rn);
            *rm = gm(*rm);
            *ra = gm(*ra);
        }
        I::MovWide { rd, .. } | I::Adr { rd, .. } | I::Adrp { rd, .. } => *rd = gm(*rd),
        I::CondCompare { rn, rhs, .. } => {
            *rn = gm(*rn);
            if let CcmpRhs::Reg(r) = rhs {
                *r = gm(*r);
            }
        }
        I::LoadStore { rt, rn, mode: m, .. } => {
            *rt = gm(*rt);
            *rn = gm(*rn);
            *m = mode(*m);
        }
        I::LoadStoreFp { rt, rn, mode: m, .. } => {
            *rt = v(*rt);
            *rn = gm(*rn);
            *m = mode(*m);
        }
        I::Prfm { rn, mode: m, .. } => {
            *rn = gm(*rn);
            *m = mode(*m);
        }
        I::LoadStorePair { rt, rt2, rn, .. } => {
            *rt = gm(*rt);
            *rt2 = gm(*rt2);
            *rn = gm(*rn);
        }
        I::LoadStorePairFp { rt, rt2, rn, .. } => {
            *rt = v(*rt);
            *rt2 = v(*rt2);
            *rn = gm(*rn);
        }
        I::LoadLiteral { rt, .. } => *rt = gm(*rt),
        I::LoadLiteralFp { rt, .. } => *rt = v(*rt),
        I::LoadExclusive { rt, rn, .. }
        | I::LoadAcquire { rt, rn, .. }
        | I::LoadAcquireRcpc { rt, rn, .. }
        | I::StoreRelease { rt, rn, .. } => {
            *rt = gm(*rt);
            *rn = gm(*rn);
        }
        I::StoreExclusive { rs, rt, rn, .. }
        | I::Cas { rs, rt, rn, .. }
        | I::Casp { rs, rt, rn, .. }
        | I::AtomicRmw { rs, rt, rn, .. } => {
            *rs = gm(*rs);
            *rt = gm(*rt);
            *rn = gm(*rn);
        }
        I::LoadExclusivePair { rt, rt2, rn, .. }
        | I::LoadStorePairOrdered { rt, rt2, rn, .. }
        | I::AtomicPair128 { rt, rt2, rn, .. } => {
            *rt = gm(*rt);
            *rt2 = gm(*rt2);
            *rn = gm(*rn);
        }
        I::StoreExclusivePair { rs, rt, rt2, rn, .. } => {
            *rs = gm(*rs);
            *rt = gm(*rt);
            *rt2 = gm(*rt2);
            *rn = gm(*rn);
        }
        I::Br { rn } | I::Blr { rn } | I::Ret { rn } => *rn = gm(*rn),
        I::Cbz { rt, .. } | I::Tbz { rt, .. } => *rt = gm(*rt),
        I::FpUnary { rd, rn, .. } | I::FpCvt { rd, rn, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
        }
        I::FpBinary { rd, rn, rm, .. } | I::FpCsel { rd, rn, rm, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
            *rm = v(*rm);
        }
        I::FpTernary { rd, rn, rm, ra, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
            *rm = v(*rm);
            *ra = v(*ra);
        }
        I::FpCmp { rn, rm, .. } => {
            *rn = v(*rn);
            if let Some(r) = rm {
                *r = v(*r);
            }
        }
        I::FpMovImm { rd, .. }
        | I::VecMovi { rd, .. }
        | I::VecOrrImm { rd, .. }
        | I::VecBicImm { rd, .. }
        | I::VecFmovImm { rd, .. } => *rd = v(*rd),
        I::FmovToGpr { rd, rn, .. } | I::FmovToGprHigh { rd, rn } | I::FpToInt { rd, rn, .. } => {
            *rd = gm(*rd);
            *rn = v(*rn);
        }
        I::FmovFromGpr { rd, rn, .. } | I::FmovFromGprHigh { rd, rn } | I::IntToFp { rd, rn, .. } => {
            *rd = v(*rd);
            *rn = gm(*rn);
        }
        I::VecBinary { rd, rn, rm, .. }
        | I::VecIndexed { rd, rn, rm, .. }
        | I::VecExt { rd, rn, rm, .. }
        | I::VecTbl { rd, rn, rm, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
            *rm = v(*rm);
        }
        I::Crypto3 { rd, rn, rm, .. } => {
            for r in [rd, rn, rm] {
                *r = v(*r);
            }
        }
        I::Crypto2 { rd, rn, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
        }
        I::VecUnary { rd, rn, .. }
        | I::VecAcross { rd, rn, .. }
        | I::VecShiftImm { rd, rn, .. }
        | I::VecDupElement { rd, rn, .. }
        | I::VecInsElement { rd, rn, .. } => {
            *rd = v(*rd);
            *rn = v(*rn);
        }
        I::VecDupGpr { rd, rn, .. } | I::VecInsGpr { rd, rn, .. } => {
            *rd = v(*rd);
            *rn = gm(*rn);
        }
        I::VecUmov { rd, rn, .. } | I::VecSmov { rd, rn, .. } => {
            *rd = gm(*rd);
            *rn = v(*rn);
        }
        I::VecLdSt1 { rt, rn, post, .. }
        | I::VecLd1r { rt, rn, post, .. }
        | I::VecLdStStruct { rt, rn, post, .. } => {
            *rt = v(*rt);
            *rn = gm(*rn);
            if let Some(crate::enc::PostInc::Reg(r)) = post {
                *r = gm(*r);
            }
        }
        I::Mrs { rt, .. } | I::Msr { rt, .. } => *rt = gm(*rt),
        I::B { .. }
        | I::Bl { .. }
        | I::BCond { .. }
        | I::Clrex
        | I::Barrier { .. }
        | I::Isb
        | I::Sb
        | I::Nop
        | I::Hint { .. }
        | I::Brk { .. }
        | I::Udf { .. }
        | I::Svc { .. }
        | I::MsrImm { .. }
        | I::RawWord(_) => {}
    }
    i
}

/// Convenience: a fixed-register `Use`.
pub fn use_fixed(v: VReg, p: PReg) -> Operand {
    Operand::Use(v, Constraint::Fixed(p))
}

/// Convenience: a fixed-register `Def`.
pub fn def_fixed(v: VReg, p: PReg) -> Operand {
    Operand::Def(v, Constraint::Fixed(p))
}

#[cfg(test)]
mod dce_tests {
    use super::*;

    #[test]
    fn vinst_size_is_compact() {
        const { assert!(core::mem::size_of::<MKind>() <= 24) };
        const { assert!(core::mem::size_of::<VInst>() <= 48) };
    }

    #[test]
    fn invoke_keeps_shared_and_terminal_return_addresses() {
        let mut vc = VCode::default();
        let invoke = MKind::Invoke {
            tgt: CallTgt::Sym(SymRef(1)),
            normal: 1,
            unwind: 2,
            unwind_ir: wz_ir::BlockId::new(2),
        };
        for kind in [invoke, MKind::Unreachable { imm: 1 }, MKind::Ret] {
            let start = vc.insts.len() as u32;
            vc.insts.push(VInst {
                is_call: start == 0,
                kind,
                ops_start: 0,
                ops_len: 0,
                move_dst: VInst::NO_MOVE,
                move_src: VInst::NO_MOVE,
                ir_inst: None,
            });
            vc.blocks.push(VBlock { start, end: start + 1, ..VBlock::default() });
        }
        vc.blocks[1].preds = vec![Block(0), Block(2)];
        let mut skip = [false; 3];
        let mut targets = [0, 1, 2];
        vc.skip_unreachable_returns(&mut skip, &mut targets);
        assert_eq!(skip, [false; 3]);
        vc.blocks[1].preds.pop();
        vc.insts[2].kind = MKind::Unreachable { imm: 1 };
        vc.skip_unreachable_returns(&mut skip, &mut targets);
        assert_eq!(skip, [false; 3]);
        vc.insts[2].kind = MKind::Ret;
        vc.skip_unreachable_returns(&mut skip, &mut targets);
        assert_eq!(skip, [false, true, false]);
        assert_eq!(targets[1], 2);
    }

    #[test]
    fn mark_sweep_drops_dead_const_symaddr_adrp_and_phi_cycles_but_keeps_roots() {
        let mut vc = VCode::default();
        let v_dead_const = vc.new_vreg(RegClass::Gpr64);
        let v_dead_sym = vc.new_vreg(RegClass::Gpr64);
        let v_dead_adrp = vc.new_vreg(RegClass::Gpr64);
        let v_dead_mov = vc.new_vreg(RegClass::Gpr64);
        let v_phi = vc.new_vreg(RegClass::Gpr64);
        let v_phi_next = vc.new_vreg(RegClass::Gpr64);
        let v_live_arg = vc.new_vreg(RegClass::Gpr64);
        let v_cmp_lhs = vc.new_vreg(RegClass::Gpr64);

        fn push_inst(vc: &mut VCode, kind: MKind, ops: &[Operand]) {
            let start = vc.ops.len() as u32;
            vc.ops.extend_from_slice(ops);
            vc.insts.push(VInst {
                kind,
                ops_start: start,
                ops_len: ops.len() as u16,
                is_call: false,
                move_dst: VInst::NO_MOVE,
                move_src: VInst::NO_MOVE,
                ir_inst: None,
            });
        }

        // Block 0: entry with dead const, dead symaddr, dead adrp, dead movz, live arg, jump to 1.
        let b0_start = vc.insts.len() as u32;
        push_inst(&mut vc, MKind::Const { bits: 9 }, &[Operand::Def(v_dead_const, Constraint::AnyReg)]);
        push_inst(
            &mut vc,
            MKind::SymAddr {
                sym: SymRef(0),
                addend: 0,
                got: false,
            },
            &[Operand::Def(v_dead_sym, Constraint::AnyReg)],
        );
        push_inst(
            &mut vc,
            MKind::Real(A64Inst::Adrp {
                rd: Gpr::new(0),
                pages: 0,
            }),
            &[Operand::Def(v_dead_adrp, Constraint::AnyReg)],
        );
        push_inst(
            &mut vc,
            MKind::Real(A64Inst::MovWide {
                op: crate::enc::MovWideOp::Movz,
                size: Size::X,
                rd: Gpr::new(0),
                imm16: 0x22,
                shift: 0,
            }),
            &[Operand::Def(v_dead_mov, Constraint::AnyReg)],
        );
        push_inst(&mut vc, MKind::Const { bits: 42 }, &[Operand::Def(v_live_arg, Constraint::AnyReg)]);
        // Flag-setter root: must survive and keep `v_cmp_lhs` alive.
        push_inst(&mut vc, MKind::Const { bits: 7 }, &[Operand::Def(v_cmp_lhs, Constraint::AnyReg)]);
        push_inst(
            &mut vc,
            MKind::Real(A64Inst::cmp_imm(Size::X, Gpr::new(0), 7)),
            &[Operand::Use(v_cmp_lhs, Constraint::AnyReg)],
        );
        push_inst(&mut vc, MKind::Jump { target: 1 }, &[]);
        let b0_end = vc.insts.len() as u32;

        // Block 1: dead self-referential phi cycle fed by `v_dead_const`, plus `ret`.
        let b1_start = vc.insts.len() as u32;
        push_inst(
            &mut vc,
            MKind::Real(A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::new(0), Gpr::new(1), 1)),
            &[
                Operand::Def(v_phi_next, Constraint::AnyReg),
                Operand::Use(v_phi, Constraint::AnyReg),
            ],
        );
        push_inst(&mut vc, MKind::Ret, &[use_fixed(v_live_arg, crate::regs::px(0))]);
        let b1_end = vc.insts.len() as u32;

        vc.blocks = vec![
            VBlock {
                start: b0_start,
                end: b0_end,
                succs: vec![Block(1)],
                ..VBlock::default()
            },
            VBlock {
                start: b1_start,
                end: b1_end,
                preds: vec![Block(0), Block(1)],
                phis: vec![v_phi],
                phi_inputs: vec![vec![v_dead_const], vec![v_phi_next]],
                ..VBlock::default()
            },
        ];
        vc.remat[v_dead_const.index()] = Some(RematKind::ConstInt(9));

        vc.eliminate_dead_insts();

        assert!(vc.blocks[1].phis.is_empty(), "dead phi cycle must be removed");
        assert!(vc.remat[v_dead_const.index()].is_none());
        // Remaining: live const 42, cmp_lhs const 7, cmp, jump, ret = 5 instructions.
        assert_eq!(vc.insts.len(), 5, "expected only live insts left: {:?}", vc.insts);
        assert!(matches!(vc.insts[0].kind, MKind::Const { bits: 42 }));
        assert!(matches!(vc.insts[1].kind, MKind::Const { bits: 7 }));
        assert!(matches!(
            vc.insts[2].kind,
            MKind::Real(A64Inst::AddSubImm {
                op: AddSubOp::Subs,
                ..
            })
        ));
        assert!(matches!(vc.insts[3].kind, MKind::Jump { target: 1 }));
        assert!(matches!(vc.insts[4].kind, MKind::Ret));
    }
}

#[cfg(test)]
#[test]
fn branch_on_extracted_bits_obeys_source_liveness_and_width() {
    use crate::enc::BitfieldOp;
    for (op, lo, hi, bit, redefine, expect) in [
        (BitfieldOp::Ubfm, 5, 17, 2, false, true),
        (BitfieldOp::Sbfm, 19, 27, 8, false, true),
        (BitfieldOp::Sbfm, 19, 27, 9, false, false),
        (BitfieldOp::Ubfm, 19, 27, 9, false, false),
        (BitfieldOp::Ubfm, 35, 18, 1, false, false),
        (BitfieldOp::Ubfm, 1, 63, 0, true, false),
    ] {
        let mut vc = VCode::default();
        let src = vc.new_vreg(RegClass::Gpr64);
        let dst = vc.new_vreg(RegClass::Gpr64);
        let tmp = vc.new_vreg(RegClass::Gpr64);
        let mut push = |kind, ops: &[Operand]| {
            let start = vc.ops.len() as u32;
            vc.ops.extend_from_slice(ops);
            vc.insts.push(VInst {
                kind,
                ops_start: start,
                ops_len: ops.len() as u16,
                is_call: false,
                move_dst: VInst::NO_MOVE,
                move_src: VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        let field = |immr, imms| {
            MKind::Real(A64Inst::Bitfield {
                op,
                size: Size::X,
                rd: Gpr::new(0),
                rn: Gpr::new(1),
                immr,
                imms,
            })
        };
        let read = |r| Operand::Use(r, Constraint::AnyReg);
        let write = |r| Operand::Def(r, Constraint::AnyReg);
        push(field(lo, hi), &[write(dst), read(src)]);
        push(
            field(0, 1),
            &[write(if redefine { src } else { tmp }), read(dst)],
        );
        push(
            MKind::BrBit {
                bit,
                nonzero: false,
                taken: 1,
                not_taken: 2,
            },
            &[read(dst)],
        );
        vc.blocks.push(VBlock {
            start: 0,
            end: 3,
            ..VBlock::default()
        });
        vc.fold_bit_branches();
        let MKind::BrBit {
            bit: actual,
            nonzero,
            ..
        } = vc.insts[2].kind
        else {
            panic!()
        };
        assert!(!nonzero);
        assert_eq!(actual, if expect { bit + lo } else { bit });
        assert_eq!(vc.inst_ops(2), &[read(if expect { src } else { dst })]);
    }
}
