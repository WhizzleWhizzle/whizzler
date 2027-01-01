//! Extended x86-64 inline assembly IR types (local labels, control flow, full memory
//! addressing modes, string/system/atomic/bit/BMI/ADX/opmask instructions).
//!
//! Separated from `vcode.rs` so `vcode.rs` stays well below the 2,000-line file cap.

use crate::enc::regs::{Cc, GprSize, Scale, Segment, SymRef, SymReloc, VecWidth};

use super::{
    AsmBinOp, AsmPrefixes, AsmRegRef, AsmUnOp, AsmVecBinImmOp, AsmVecBinOp, AsmVecRegRef,
    AsmVecTernImmOp, AsmVecTernOp,
};

/// Full x86-64 inline assembly memory addressing mode (SIB, RIP-relative, `fs:`/`gs:` overrides).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmMem {
    /// `[base + disp]` with optional `fs:`/`gs:` segment override and optional 32-bit addressing (`0x67`).
    Base {
        base: AsmRegRef,
        disp: i32,
        seg: Option<Segment>,
        addr32: bool,
        size: Option<GprSize>,
    },
    /// `[base + index*scale + disp]` with optional `fs:`/`gs:` segment override and optional 32-bit addressing (`0x67`).
    BaseIndex {
        base: AsmRegRef,
        index: AsmRegRef,
        scale: Scale,
        disp: i32,
        seg: Option<Segment>,
        addr32: bool,
        size: Option<GprSize>,
    },
    /// `[index*scale + disp32]` (no base register) with optional `fs:`/`gs:` segment override and optional 32-bit addressing (`0x67`).
    IndexDisp {
        index: AsmRegRef,
        scale: Scale,
        disp: i32,
        seg: Option<Segment>,
        addr32: bool,
        size: Option<GprSize>,
    },
    /// Segment-relative absolute disp32 (`fs:[0x28]`, `gs:[0x30]`, `%fs:0x28`, `%gs:0x30`).
    SegAbs {
        seg: Segment,
        disp: i32,
        size: Option<GprSize>,
    },
    /// `[rip + sym + addend]` (direct `PcRel` or `GotPcRel` for `@GOTPCREL`).
    RipSym {
        sym: SymRef,
        reloc: SymReloc,
        addend: i64,
        size: Option<GprSize>,
    },
    /// `[rip + local_label + addend]` referencing a label bound inside the same inline asm block.
    RipLabel {
        label_id: u32,
        addend: i32,
        size: Option<GprSize>,
    },
}

impl AsmMem {
    /// Returns the explicit Intel size hint (`byte ptr`..`qword ptr`), if present.
    #[inline]
    pub const fn size(self) -> Option<GprSize> {
        match self {
            Self::Base { size, .. }
            | Self::BaseIndex { size, .. }
            | Self::IndexDisp { size, .. }
            | Self::SegAbs { size, .. }
            | Self::RipSym { size, .. }
            | Self::RipLabel { size, .. } => size,
        }
    }

    /// Returns `true` when this memory operand requires extended addressing beyond plain
    /// unsegmented `[base + disp]`.
    #[inline]
    pub const fn is_extended(self) -> bool {
        !matches!(
            self,
            Self::Base {
                seg: None,
                addr32: false,
                ..
            }
        )
    }
}

/// Extended inline assembly operand supporting full [`AsmMem`] addressing.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmOpEx {
    Reg {
        reg: AsmRegRef,
        size: GprSize,
    },
    VecReg {
        reg: AsmVecRegRef,
        width: VecWidth,
    },
    Imm(i64),
    Mem(AsmMem),
}

impl AsmOpEx {
    /// Returns the explicit GPR size of a register or sized memory operand, if any.
    #[inline]
    pub const fn gpr_size(self) -> Option<GprSize> {
        match self {
            Self::Reg { size, .. } => Some(size),
            Self::Mem(m) => m.size(),
            Self::VecReg { .. } | Self::Imm(_) => None,
        }
    }

    /// Returns `true` if this operand is a memory operand.
    #[inline]
    pub const fn is_mem(self) -> bool {
        matches!(self, Self::Mem(_))
    }
}

/// Branch or call target in x86-64 inline assembly.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmCfTarget {
    /// Dense local label ID within the enclosing inline assembly block.
    Label(u32),
    /// External / module symbol (`AsmOperandKind::Sym`).
    Sym(SymRef),
    /// Indirect 64-bit register target (`jmp rax`, `call *%rax`).
    Reg(AsmRegRef),
    /// Indirect 64-bit memory target (`jmp [rax + 8]`, `call [rip + sym@GOTPCREL]`).
    Mem(AsmMem),
}

/// Local label definition or control-flow instruction in x86-64 inline assembly.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmCfInst {
    /// Binds local label `label_id` at the current machine-code offset.
    Label(u32),
    /// Unconditional jump (`jmp <label|sym|reg|mem>`).
    Jmp(AsmCfTarget),
    /// Conditional jump (`jcc <local_label>`).
    Jcc { cc: Cc, label_id: u32 },
    /// Call (`call <sym|label|reg|mem>`).
    Call(AsmCfTarget),
    /// Return (`ret`, `ret imm16`, or `rep ret`).
    Ret { imm16: Option<u16>, rep: bool },
}

/// Repeat prefix attached to a string instruction (or `rep ret`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum AsmRepPrefix {
    /// `rep` / `repe` / `repz` (`0xF3`).
    Rep = 0xF3,
    /// `repne` / `repnz` (`0xF2`).
    Repne = 0xF2,
}

/// x86-64 string operation mnemonic family.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmStringOp {
    Movs,
    Stos,
    Lods,
    Cmps,
    Scas,
}

/// Extended zero-operand system, security, sign-extension, and flag instructions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmZeroExt2Op {
    Syscall,
    Sysenter,
    Endbr64,
    Endbr32,
    Cbw,
    Cwde,
    Cdqe,
    Cwd,
    Cdq,
    Cqo,
    Pushfq,
    Popfq,
    Pushfw,
    Popfw,
    Sahf,
    Lahf,
    Stc,
    Clc,
    Cmc,
}

/// FSGSBASE register read/write operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmFsGsBaseOp {
    Rdfsbase,
    Rdgsbase,
    Wrfsbase,
    Wrgsbase,
}

/// Cache/prefetch/state memory operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmCacheOp {
    PrefetchNta,
    PrefetchT0,
    PrefetchT1,
    PrefetchT2,
    PrefetchW,
    Clflush,
    Clflushopt,
    Clwb,
    Xsave,
    Xsave64,
    Xrstor,
    Xrstor64,
}

/// Double-precision shift count (`cl` or `imm8`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmShiftCount {
    Cl(AsmRegRef),
    Imm(u8),
}

/// 3-operand VEX BMI1/BMI2 GPR operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmBmiOp {
    Mulx,
    Shlx,
    Shrx,
    Sarx,
    Andn,
    Bzhi,
    Pdep,
    Pext,
    Bextr,
}

/// 2-operand VEX BMI1 GPR operation (`blsi`, `blsmsk`, `blsr`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmBmi1UnOp {
    Blsi,
    Blsmsk,
    Blsr,
}

/// AVX-512 opmask element width (`b`/`w`/`d`/`q`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmKWidth {
    B,
    W,
    D,
    Q,
}

/// 3-operand AVX-512 opmask binary ALU op (`kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`kadd*`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmKBinOp {
    Kand,
    Kandn,
    Kor,
    Kxor,
    Kxnor,
    Kadd,
}

/// 2-operand AVX-512 opmask unary/test op (`knot*`/`kortest*`/`ktest*`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmKUnOp {
    Knot,
    Kortest,
    Ktest,
}

/// AVX-512 opmask unpack variant (`kunpckbw`/`kunpckwd`/`kunpckdq`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmKUnpckKind {
    Bw,
    Wd,
    Dq,
}

/// Extended Milestone 3B x86-64 inline assembly instruction.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmExt2Inst {
    /// Zero-operand system/CET/sign-ext/flags op.
    Zero(AsmZeroExt2Op),
    /// String operation with optional `rep`/`repe`/`repz`/`repne`/`repnz` prefix.
    String {
        rep: Option<AsmRepPrefix>,
        op: AsmStringOp,
        size: GprSize,
    },
    /// `[hle] [lock] cmpxchg16b [mem]`.
    Cmpxchg16b { mem: AsmMem, prefixes: AsmPrefixes },
    /// `[hle] [lock] cmpxchg8b [mem]`.
    Cmpxchg8b { mem: AsmMem, prefixes: AsmPrefixes },
    /// `rdpid r64`.
    Rdpid { dst: AsmRegRef },
    /// `rdfsbase`/`rdgsbase`/`wrfsbase`/`wrgsbase r32/r64`.
    FsGsBase {
        op: AsmFsGsBaseOp,
        size: GprSize,
        reg: AsmRegRef,
    },
    /// `movbe r, [mem]` (`is_store = false`) or `movbe [mem], r` (`is_store = true`).
    Movbe {
        size: GprSize,
        reg: AsmRegRef,
        mem: AsmMem,
        is_store: bool,
    },
    /// Prefetch, cache flush/writeback, or XSAVE/XRSTOR with full [`AsmMem`].
    Cache { op: AsmCacheOp, mem: AsmMem },
    /// Sign- or zero-extending move (`movsx`/`movsxd`/`movzx` and AT&T `movs*`/`movz*`).
    MovExtend {
        signed: bool,
        dst: AsmRegRef,
        dst_size: GprSize,
        src: AsmOpEx,
        src_size: GprSize,
    },
    /// `movabs r64, imm64` / AT&T `movabsq $imm64, %r64`.
    MovAbs { dst: AsmRegRef, imm: u64 },
    /// Bit test `bt base, bit` (reg or imm8).
    Bt {
        size: GprSize,
        base: AsmOpEx,
        bit: AsmOpEx,
    },
    /// Double-precision shift `shld`/`shrd dst, src, imm8|cl`.
    DoubleShift {
        left: bool,
        size: GprSize,
        dst: AsmOpEx,
        src: AsmRegRef,
        count: AsmShiftCount,
    },
    /// ADX `adcx` (`is_adox = false`) or `adox` (`is_adox = true`).
    Adx {
        is_adox: bool,
        size: GprSize,
        dst: AsmRegRef,
        src: AsmOpEx,
    },
    /// `adc` / `sbb` supporting reg/imm/mem, AT&T size suffixes, and `lock`/HLE on memory dst.
    AdcSbb {
        is_sbb: bool,
        prefixes: AsmPrefixes,
        size: GprSize,
        dst: AsmOpEx,
        src: AsmOpEx,
    },
    /// 3-operand VEX BMI1/BMI2 GPR instruction (`reg`, `vvvv`, `rm`).
    BmiVex3 {
        op: AsmBmiOp,
        size: GprSize,
        reg: AsmRegRef,
        vvvv: AsmRegRef,
        rm: AsmOpEx,
    },
    /// BMI2 `rorx dst, src, imm8`.
    Rorx {
        size: GprSize,
        dst: AsmRegRef,
        src: AsmOpEx,
        imm: u8,
    },
    /// 2-operand VEX BMI1 GPR instruction (`blsi`/`blsmsk`/`blsr`).
    Bmi1Un {
        op: AsmBmi1UnOp,
        size: GprSize,
        dst: AsmRegRef,
        src: AsmOpEx,
    },
    /// Conditional move with full [`AsmMem`] source.
    CmovCc {
        cc: Cc,
        size: GprSize,
        dst: AsmRegRef,
        src: AsmOpEx,
    },
    /// Conditional byte set with full [`AsmMem`] destination.
    SetCc { cc: Cc, dst: AsmOpEx },
    /// AVX-512 opmask load/store (`kmov{b,w,d,q} kN, [mem]` / `[mem], kN`).
    KMovMem {
        width: AsmKWidth,
        k: u8,
        mem: AsmMem,
        is_store: bool,
    },
    /// 3-operand AVX-512 opmask ALU op (`kand*`/`kandn*`/`kor*`/`kxor*`/`kxnor*`/`kadd*`).
    KBin {
        op: AsmKBinOp,
        width: AsmKWidth,
        dst: u8,
        src1: u8,
        src2: u8,
    },
    /// 2-operand AVX-512 opmask op (`knot*`/`kortest*`/`ktest*`).
    KUn {
        op: AsmKUnOp,
        width: AsmKWidth,
        dst: u8,
        src: u8,
    },
    /// AVX-512 opmask shift by immediate (`kshiftl*`/`kshiftr*`).
    KShift {
        left: bool,
        width: AsmKWidth,
        dst: u8,
        src: u8,
        imm: u8,
    },
    /// AVX-512 opmask unpack (`kunpckbw`/`kunpckwd`/`kunpckdq`).
    KUnpck {
        kind: AsmKUnpckKind,
        dst: u8,
        src1: u8,
        src2: u8,
    },
}

/// Core scalar/vector inline assembly instruction carrying extended [`AsmMem`] addressing
/// (SIB, RIP-relative, `fs:`/`gs:` overrides, or memory forms of `test`/`shift`/`push`/`pop`/`imul3`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmMemInst {
    Unary {
        op: AsmUnOp,
        prefixes: AsmPrefixes,
        size: GprSize,
        dst: AsmMem,
    },
    Binary {
        op: AsmBinOp,
        prefixes: AsmPrefixes,
        size: GprSize,
        dst: AsmOpEx,
        src: AsmOpEx,
    },
    Imul3 {
        size: GprSize,
        dst: AsmRegRef,
        src: AsmMem,
        imm: i32,
    },
    VecBinary {
        op: AsmVecBinOp,
        width: VecWidth,
        dst: AsmOpEx,
        src: AsmOpEx,
    },
    VecTernary {
        op: AsmVecTernOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        src2: AsmMem,
    },
    VecBinaryImm {
        op: AsmVecBinImmOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src: AsmMem,
        imm: u8,
    },
    VecTernaryImm {
        op: AsmVecTernImmOp,
        width: VecWidth,
        dst: AsmVecRegRef,
        src1: AsmVecRegRef,
        src2: AsmMem,
        imm: u8,
    },
}
