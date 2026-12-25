//! The typed AArch64 instruction model ([`A64Inst`]) and alias constructors.
//!
//! Each variant corresponds to one A64 encoding class; aliases such as `mov`,
//! `cmp`, `lsl #imm`, `cset`, `mul` or `sxtw` are provided as constructor
//! functions on [`A64Inst`] that build the underlying canonical instruction.
//!
//! Offsets carried by PC-relative variants (`B`, `BCond`, `Cbz`, `Tbz`,
//! `Adr`, `LoadLiteral*`) are signed **byte** offsets from the instruction's
//! own address; `Adrp` carries a signed **page** delta.

use super::bitmask::BitmaskImm;
use super::regs::{
    Cond, ElemSize, Extend, FpMemSize, FpSize, Gpr, MemSize, Shift, Size, VArr, VReg,
};

/// `add`/`adds`/`sub`/`subs`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddSubOp {
    Add,
    Adds,
    Sub,
    Subs,
}

impl AddSubOp {
    pub(crate) const fn op_s(self) -> (u32, u32) {
        match self {
            AddSubOp::Add => (0, 0),
            AddSubOp::Adds => (0, 1),
            AddSubOp::Sub => (1, 0),
            AddSubOp::Subs => (1, 1),
        }
    }

    /// Whether the instruction sets NZCV.
    pub const fn sets_flags(self) -> bool {
        matches!(self, AddSubOp::Adds | AddSubOp::Subs)
    }
}

/// `adc`/`adcs`/`sbc`/`sbcs`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CarryOp {
    Adc,
    Adcs,
    Sbc,
    Sbcs,
}

/// Logical (shifted register) operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LogicOp {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Eon,
    Ands,
    Bics,
}

impl LogicOp {
    pub(crate) const fn opc_n(self) -> (u32, u32) {
        match self {
            LogicOp::And => (0b00, 0),
            LogicOp::Bic => (0b00, 1),
            LogicOp::Orr => (0b01, 0),
            LogicOp::Orn => (0b01, 1),
            LogicOp::Eor => (0b10, 0),
            LogicOp::Eon => (0b10, 1),
            LogicOp::Ands => (0b11, 0),
            LogicOp::Bics => (0b11, 1),
        }
    }
}

/// Logical (bitmask immediate) operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LogicImmOp {
    And,
    Orr,
    Eor,
    Ands,
}

/// Move-wide operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MovWideOp {
    Movn,
    Movz,
    Movk,
}

/// Three-source data-processing operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DataProc3Op {
    Madd,
    Msub,
    /// 64-bit only; `rn`/`rm` are `w` registers.
    Smaddl,
    /// 64-bit only; `rn`/`rm` are `w` registers.
    Smsubl,
    /// 64-bit only; `rn`/`rm` are `w` registers.
    Umaddl,
    /// 64-bit only; `rn`/`rm` are `w` registers.
    Umsubl,
    /// 64-bit only; `ra` must be `ZR`.
    Smulh,
    /// 64-bit only; `ra` must be `ZR`.
    Umulh,
}

/// Two-source data-processing operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DataProc2Op {
    Udiv,
    Sdiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
    /// CRC32 (FEAT_CRC32); `W` size only.
    Crc32b,
    Crc32h,
    Crc32w,
    /// `X` size only (`crc32x wd, wn, xm`).
    Crc32x,
    Crc32cb,
    Crc32ch,
    Crc32cw,
    /// `X` size only.
    Crc32cx,
}

/// One-source data-processing operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DataProc1Op {
    Rbit,
    Rev16,
    /// `X` size only.
    Rev32,
    /// Full byte reverse (`rev wd` / `rev xd`).
    Rev,
    Clz,
    Cls,
}

/// Bitfield-move operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BitfieldOp {
    Sbfm,
    Bfm,
    Ubfm,
}

/// Conditional-select operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CondSelOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

/// Conditional-compare operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CondCmpOp {
    Ccmn,
    Ccmp,
}

/// Second operand of a conditional compare.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CcmpRhs {
    Reg(Gpr),
    /// Unsigned 5-bit immediate.
    Imm(u8),
}

/// Integer load/store operation (selects `size`/`opc`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LdStOp {
    Strb,
    Strh,
    StrW,
    StrX,
    Ldrb,
    Ldrh,
    LdrW,
    LdrX,
    /// Sign-extending byte load into a `w` register.
    LdrsbW,
    /// Sign-extending byte load into an `x` register.
    LdrsbX,
    LdrshW,
    LdrshX,
    Ldrsw,
}

impl LdStOp {
    /// `(size, opc)` fields.
    pub(crate) const fn size_opc(self) -> (u32, u32) {
        match self {
            LdStOp::Strb => (0, 0),
            LdStOp::Ldrb => (0, 1),
            LdStOp::LdrsbX => (0, 2),
            LdStOp::LdrsbW => (0, 3),
            LdStOp::Strh => (1, 0),
            LdStOp::Ldrh => (1, 1),
            LdStOp::LdrshX => (1, 2),
            LdStOp::LdrshW => (1, 3),
            LdStOp::StrW => (2, 0),
            LdStOp::LdrW => (2, 1),
            LdStOp::Ldrsw => (2, 2),
            LdStOp::StrX => (3, 0),
            LdStOp::LdrX => (3, 1),
        }
    }

    /// log2 of the access size in bytes.
    pub const fn log2(self) -> u32 {
        self.size_opc().0
    }
}

/// Index register extension for register-offset addressing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RegExtend {
    /// 64-bit index (`lsl`).
    Lsl,
    /// 32-bit index, zero-extended.
    Uxtw,
    /// 32-bit index, sign-extended.
    Sxtw,
    /// 64-bit index (`sxtx`).
    Sxtx,
}

impl RegExtend {
    pub(crate) const fn option(self) -> u32 {
        match self {
            RegExtend::Uxtw => 0b010,
            RegExtend::Lsl => 0b011,
            RegExtend::Sxtw => 0b110,
            RegExtend::Sxtx => 0b111,
        }
    }
}

/// Single-register load/store addressing mode. Immediates are in **bytes**.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddrMode {
    /// `[rn, #imm]` with unsigned offset; must be a multiple of the access
    /// size and `offset / size <= 4095`.
    Scaled(u32),
    /// `[rn, #simm9]` (`ldur`/`stur`), `-256..=255`.
    Unscaled(i16),
    /// `[rn, #simm9]!`, `-256..=255`.
    PreIndex(i16),
    /// `[rn], #simm9`, `-256..=255`.
    PostIndex(i16),
    /// `[rn, rm{, extend {#log2(size)}}]`; `shifted` scales the index by the
    /// access size.
    Reg {
        rm: Gpr,
        extend: RegExtend,
        shifted: bool,
    },
}

/// Integer load/store-pair operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PairOp {
    StpW,
    LdpW,
    StpX,
    LdpX,
    Ldpsw,
}

/// Load/store-pair addressing (offset in bytes, scaled simm7).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PairMode {
    Offset,
    PreIndex,
    PostIndex,
}

/// Integer `ldr (literal)` forms.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LitOp {
    W,
    X,
    Sw,
}

/// LSE atomic memory operations (`ld<op>`/`swp`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

/// FEAT_LSE128 128-bit pair atomic memory operations (`swpp`/`ldclrp`/`ldsetp`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AtomicPairOp {
    Swpp,
    Ldclrp,
    Ldsetp,
}

/// Barrier instruction kind.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BarrierKind {
    Dmb,
    Dsb,
}

/// Barrier domain/type option (`CRm`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BarrierOpt {
    Sy,
    St,
    Ld,
    Ish,
    IshSt,
    IshLd,
    Nsh,
    Osh,
}

impl BarrierOpt {
    pub(crate) const fn crm(self) -> u32 {
        match self {
            BarrierOpt::Sy => 0b1111,
            BarrierOpt::St => 0b1110,
            BarrierOpt::Ld => 0b1101,
            BarrierOpt::Ish => 0b1011,
            BarrierOpt::IshSt => 0b1010,
            BarrierOpt::IshLd => 0b1001,
            BarrierOpt::Nsh => 0b0111,
            BarrierOpt::Osh => 0b0011,
        }
    }
}

/// System registers reachable via `mrs`/`msr`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SysReg {
    TpidrEl0,
    TpidrroEl0,
    Nzcv,
    Dit,
    Fpcr,
    Fpsr,
    CntvctEl0,
    CntfrqEl0,
    /// Architectural/implementation-defined system register encoded directly via
    /// `(op0, op1, CRn, CRm, op2)` (`S<op0>_<op1>_C<CRn>_C<CRm>_<op2>`, `op0 in 2..=3`).
    Raw {
        op0: u8,
        op1: u8,
        crn: u8,
        crm: u8,
        op2: u8,
    },
}

impl SysReg {
    /// `(op0, op1, CRn, CRm, op2)`.
    pub(crate) const fn fields(self) -> (u32, u32, u32, u32, u32) {
        match self {
            SysReg::TpidrEl0 => (3, 3, 13, 0, 2),
            SysReg::TpidrroEl0 => (3, 3, 13, 0, 3),
            SysReg::Nzcv => (3, 3, 4, 2, 0),
            SysReg::Dit => (3, 3, 4, 2, 5),
            SysReg::Fpcr => (3, 3, 4, 4, 0),
            SysReg::Fpsr => (3, 3, 4, 4, 1),
            SysReg::CntvctEl0 => (3, 3, 14, 0, 2),
            SysReg::CntfrqEl0 => (3, 3, 14, 0, 0),
            SysReg::Raw {
                op0,
                op1,
                crn,
                crm,
                op2,
            } => (
                op0 as u32,
                op1 as u32,
                crn as u32,
                crm as u32,
                op2 as u32,
            ),
        }
    }
}

/// PSTATE fields reachable via `msr <pstatefield>, #imm4`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PstateField {
    /// ARMv8.4-A Data Independent Timing (`op1 = 3, op2 = 2`).
    Dit,
}

impl PstateField {
    /// `(op1, op2)` for `MSR (immediate)`.
    pub(crate) const fn op1_op2(self) -> (u32, u32) {
        match self {
            PstateField::Dit => (3, 2),
        }
    }
}

/// Scalar FP one-source operations (plus scalar Advanced SIMD unary FP/convert ops).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpUnaryOp {
    Fmov,
    Fabs,
    Fneg,
    Fsqrt,
    Frintn,
    Frintp,
    Frintm,
    Frintz,
    Frinta,
    Frintx,
    Frinti,
    /// Scalar Advanced SIMD two-register miscellaneous ops (`s`/`d` -> `s`/`d`).
    Frecpe,
    Frsqrte,
    Fcvtns,
    Fcvtnu,
    Fcvtas,
    Fcvtau,
    Fcvtms,
    Fcvtmu,
    Fcvtps,
    Fcvtpu,
    Fcvtzs,
    Fcvtzu,
}

/// Scalar FP two-source operations (plus scalar Advanced SIMD step ops).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpBinOp {
    Fmul,
    Fdiv,
    Fadd,
    Fsub,
    Fmax,
    Fmin,
    Fmaxnm,
    Fminnm,
    Fnmul,
    /// Scalar Advanced SIMD three-same step ops (`s`/`d`).
    Frecps,
    Frsqrts,
}

/// Scalar FP three-source operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpTernOp {
    Fmadd,
    Fmsub,
    Fnmadd,
    Fnmsub,
}

/// FP to integer conversions (rounding mode / signedness).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpToIntOp {
    Fcvtzs,
    Fcvtzu,
    Fcvtns,
    Fcvtnu,
    Fcvtps,
    Fcvtpu,
    Fcvtms,
    Fcvtmu,
    Fcvtas,
    Fcvtau,
}

/// Advanced SIMD three-register operations (same arrangement for all
/// operands unless noted).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecBinOp {
    Add,
    Sub,
    /// No `D` arrangements.
    Mul,
    /// Signed saturating doubling multiply returning high half (`sqdmulh`; `4h`/`8h`/`2s`/`4s`).
    Sqdmulh,
    /// Signed saturating rounding doubling multiply returning high half (`sqrdmulh`; `4h`/`8h`/`2s`/`4s`).
    Sqrdmulh,
    Mla,
    Mls,
    /// Widening multiply-accumulate (`smlal`/`smlal2`/`umlal`/`umlal2`/`smlsl`/`smlsl2`).
    /// `arr` specifies the narrow source element size (`B8`/`B16`, `H4`/`H8`, `S2`/`S4`).
    Smlal,
    Smlal2,
    Umlal,
    Umlal2,
    Smlsl,
    Smlsl2,
    Cmeq,
    Cmgt,
    Cmge,
    Cmhi,
    Cmhs,
    Cmtst,
    Sqadd,
    Uqadd,
    Sqsub,
    Uqsub,
    Sshl,
    Ushl,
    Smax,
    Smin,
    Umax,
    Umin,
    /// Pairwise signed/unsigned max/min (`8b`/`16b`/`4h`/`8h`/`2s`/`4s`).
    Smaxp,
    Sminp,
    Umaxp,
    Uminp,
    Addp,
    /// Bitwise ops: arrangement must be `B8` or `B16`.
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
    /// Floating point: arrangement `H4/H8` (FEAT_FP16), `S2/S4`, or `D2`.
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmax,
    Fmin,
    Fmaxnm,
    Fminnm,
    Fmaxp,
    Fminp,
    Fmaxnmp,
    Fminnmp,
    Fmla,
    Fmls,
    Faddp,
    Frecps,
    Frsqrts,
    Fcmeq,
    Fcmge,
    Fcmgt,
    /// Permutes.
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
    Trn1,
    Trn2,
    /// Dot product (FEAT_DotProd): arrangement is the destination (`S2`/`S4`);
    /// sources are `8b`/`16b`.
    Sdot,
    Udot,
}

/// Advanced SIMD vector-by-indexed-element operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecIndexedOp {
    /// `mul vD.{4h,8h,2s,4s}, vN.{4h,8h,2s,4s}, vM.{h,s}[idx]`.
    Mul,
    /// `mla vD.{4h,8h,2s,4s}, vN.{4h,8h,2s,4s}, vM.{h,s}[idx]`.
    Mla,
    /// `mls vD.{4h,8h,2s,4s}, vN.{4h,8h,2s,4s}, vM.{h,s}[idx]`.
    Mls,
    /// `sqdmulh vD.{4h,8h,2s,4s}, vN.{4h,8h,2s,4s}, vM.{h,s}[idx]`.
    Sqdmulh,
    /// `sqrdmulh vD.{4h,8h,2s,4s}, vN.{4h,8h,2s,4s}, vM.{h,s}[idx]`.
    Sqrdmulh,
    /// `fmul vD.{2s,4s,2d}, vN.{2s,4s,2d}, vM.{s,d}[idx]`.
    Fmul,
    /// `fmla vD.{2s,4s,2d}, vN.{2s,4s,2d}, vM.{s,d}[idx]`.
    Fmla,
    /// `fmls vD.{2s,4s,2d}, vN.{2s,4s,2d}, vM.{s,d}[idx]`.
    Fmls,
}

/// Advanced SIMD two-register miscellaneous operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecUnOp {
    /// Population count per byte; `B8`/`B16`.
    Cnt,
    /// Bitwise not (`mvn`); `B8`/`B16`.
    Not,
    Abs,
    Neg,
    Clz,
    Cls,
    Rev16,
    Rev32,
    Rev64,
    /// Compare against zero.
    CmeqZero,
    CmgeZero,
    CmgtZero,
    CmleZero,
    CmltZero,
    /// Narrow: arrangement is the **destination** (`B8/H4/S2` for `xtn`,
    /// `B16/H8/S4` for `xtn2`).
    Xtn,
    Sqxtn,
    Uqxtn,
    /// Floating-point widen (`fcvtl`/`fcvtl2`): arrangement is destination (`S4`/`D2`).
    Fcvtl,
    Fcvtl2,
    /// Floating-point narrow (`fcvtn`/`fcvtn2`): arrangement is destination (`H4`/`H8`/`S2`/`S4`).
    Fcvtn,
    Fcvtn2,
    /// Floating point (`S2/S4/D2`).
    Fabs,
    Fneg,
    Fsqrt,
    Frintn,
    Frintm,
    Frintp,
    Frintz,
    Frinta,
    Frintx,
    Frinti,
    Fcvtzs,
    Fcvtzu,
    Fcvtns,
    Fcvtnu,
    Fcvtas,
    Fcvtau,
    Fcvtms,
    Fcvtmu,
    Fcvtps,
    Fcvtpu,
    Scvtf,
    Ucvtf,
    Frecpe,
    Frsqrte,
}

/// Advanced SIMD across-lanes reductions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecAcrossOp {
    Addv,
    Smaxv,
    Sminv,
    Umaxv,
    Uminv,
}

/// Advanced SIMD shift-by-immediate operations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecShiftOp {
    /// Shift left, `0 <= shift < esize`.
    Shl,
    /// Signed shift right, `1 <= shift <= esize`.
    Sshr,
    /// Unsigned shift right, `1 <= shift <= esize`.
    Ushr,
    /// Signed widening shift left (`sxtl` when `shift == 0`). The arrangement
    /// is the **source** (`B8/H4/S2`, or `B16/H8/S4` for the `2` form).
    Sshll,
    /// Unsigned widening shift left (`uxtl` when `shift == 0`).
    Ushll,
    /// Narrowing shift right; arrangement is the **destination**.
    Shrn,
}

/// ARMv8 Cryptography two-register instructions (`rd` and `rn` are SIMD/FP regs).
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Crypto2Op {
    Aese = 0x4E28_4800,
    Aesd = 0x4E28_5800,
    Aesmc = 0x4E28_6800,
    Aesimc = 0x4E28_7800,
    Sha1h = 0x5E28_0800,
    Sha1su1 = 0x5E28_1800,
    Sha256su0 = 0x5E28_2800,
    Sha512su0 = 0xCEC0_8000,
}

/// ARMv8 Cryptography three-register instructions (`rd`, `rn`, `rm` are SIMD/FP regs).
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Crypto3Op {
    Sha1c = 0x5E00_0000,
    Sha1p = 0x5E00_1000,
    Sha1m = 0x5E00_2000,
    Sha1su0 = 0x5E00_3000,
    Sha256h = 0x5E00_4000,
    Sha256h2 = 0x5E00_5000,
    Sha256su1 = 0x5E00_6000,
    Sha512h = 0xCE60_8000,
    Sha512h2 = 0xCE60_8400,
    Sha512su1 = 0xCE60_8800,
}

/// Post-increment for `ld1`/`st1` (multiple structures).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PostInc {
    /// Immediate post-increment by the total transfer size.
    Imm,
    /// Register post-increment.
    Reg(Gpr),
}

/// A typed AArch64 instruction over physical registers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum A64Inst {
    // ------------------------------------------------------------ integer
    /// `add/sub{s} rd, rn, #imm12{, lsl #12}`. `rd` may be `SP` unless the
    /// op sets flags (then `ZR`); `rn` may be `SP`.
    AddSubImm {
        op: AddSubOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        imm12: u16,
        lsl12: bool,
    },
    /// `add/sub{s} rd, rn, rm{, shift #amount}` (no `ror`).
    AddSubShifted {
        op: AddSubOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        shift: Shift,
        amount: u8,
    },
    /// `add/sub{s} rd, rn, rm, extend {#amount}` (`amount <= 4`). `rd`
    /// (non-flag-setting) and `rn` may be `SP`.
    AddSubExtended {
        op: AddSubOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        extend: Extend,
        amount: u8,
    },
    /// `adc/adcs/sbc/sbcs`.
    AddSubCarry {
        op: CarryOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
    },
    /// `and/bic/orr/orn/eor/eon/ands/bics rd, rn, rm{, shift #amount}`.
    LogicalShifted {
        op: LogicOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        shift: Shift,
        amount: u8,
    },
    /// `and/orr/eor/ands rd, rn, #bitmask`. `rd` may be `SP` (not for `ands`).
    LogicalImm {
        op: LogicImmOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        imm: BitmaskImm,
    },
    /// `movz/movn/movk rd, #imm16, lsl #shift` (`shift` in `{0,16,32,48}`).
    MovWide {
        op: MovWideOp,
        size: Size,
        rd: Gpr,
        imm16: u16,
        shift: u8,
    },
    /// `madd/msub/smaddl/.../umulh`.
    DataProc3 {
        op: DataProc3Op,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        ra: Gpr,
    },
    /// `udiv/sdiv/lslv/lsrv/asrv/rorv/crc32*`.
    DataProc2 {
        op: DataProc2Op,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
    },
    /// `rbit/rev16/rev32/rev/clz/cls`.
    DataProc1 {
        op: DataProc1Op,
        size: Size,
        rd: Gpr,
        rn: Gpr,
    },
    /// `sbfm/bfm/ubfm rd, rn, #immr, #imms`.
    Bitfield {
        op: BitfieldOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        immr: u8,
        imms: u8,
    },
    /// `extr rd, rn, rm, #lsb`.
    Extr {
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        lsb: u8,
    },
    /// `csel/csinc/csinv/csneg rd, rn, rm, cond`.
    CondSelect {
        op: CondSelOp,
        size: Size,
        rd: Gpr,
        rn: Gpr,
        rm: Gpr,
        cond: Cond,
    },
    /// `ccmp/ccmn rn, rm|#imm5, #nzcv, cond`.
    CondCompare {
        op: CondCmpOp,
        size: Size,
        rn: Gpr,
        rhs: CcmpRhs,
        nzcv: u8,
        cond: Cond,
    },
    /// `adr rd, .+offset` (`±1 MiB`).
    Adr { rd: Gpr, offset: i32 },
    /// `adrp rd, page(.)+pages*4096` (`±4 GiB`).
    Adrp { rd: Gpr, pages: i32 },

    // ------------------------------------------------------------- memory
    /// Integer load/store of one register. `rn` may be `SP`; `rt` may be `ZR`.
    LoadStore {
        op: LdStOp,
        rt: Gpr,
        rn: Gpr,
        mode: AddrMode,
    },
    /// SIMD&FP load/store of one `b/h/s/d/q` register.
    LoadStoreFp {
        load: bool,
        size: FpMemSize,
        rt: VReg,
        rn: Gpr,
        mode: AddrMode,
    },
    /// Prefetch memory (`prfm` / `prfum`). `prfop` is a 5-bit hint (`0..=31`);
    /// `rn` may be `SP`. Pre/post-indexed addressing modes are not valid.
    Prfm {
        prfop: u8,
        rn: Gpr,
        mode: AddrMode,
    },
    /// Integer `ldp/stp/ldpsw`. `offset` in bytes (multiple of access size,
    /// scaled `-64..=63`).
    LoadStorePair {
        op: PairOp,
        rt: Gpr,
        rt2: Gpr,
        rn: Gpr,
        mode: PairMode,
        offset: i16,
    },
    /// SIMD&FP `ldp/stp` of `s/d/q` registers.
    LoadStorePairFp {
        load: bool,
        size: FpMemSize,
        rt: VReg,
        rt2: VReg,
        rn: Gpr,
        mode: PairMode,
        offset: i16,
    },
    /// Integer `ldr/ldrsw rt, .+offset` (`±1 MiB`, multiple of 4).
    LoadLiteral { op: LitOp, rt: Gpr, offset: i32 },
    /// SIMD&FP `ldr s/d/q, .+offset`.
    LoadLiteralFp {
        size: FpMemSize,
        rt: VReg,
        offset: i32,
    },

    // ------------------------------------------------------------ atomics
    /// `ldxr/ldaxr rt, [rn]`.
    LoadExclusive {
        acquire: bool,
        size: MemSize,
        rt: Gpr,
        rn: Gpr,
    },
    /// `stxr/stlxr ws, rt, [rn]`.
    StoreExclusive {
        release: bool,
        size: MemSize,
        rs: Gpr,
        rt: Gpr,
        rn: Gpr,
    },
    /// `ldxp/ldaxp rt, rt2, [rn]` (`W` or `X`).
    LoadExclusivePair {
        acquire: bool,
        size: Size,
        rt: Gpr,
        rt2: Gpr,
        rn: Gpr,
    },
    /// `stxp/stlxp ws, rt, rt2, [rn]`.
    StoreExclusivePair {
        release: bool,
        size: Size,
        rs: Gpr,
        rt: Gpr,
        rt2: Gpr,
        rn: Gpr,
    },
    /// `ldar{b,h} rt, [rn]`.
    LoadAcquire { size: MemSize, rt: Gpr, rn: Gpr },
    /// `ldapr{b,h} rt, [rn]` (ARMv8.3-A FEAT_LRCPC release-consistent load-acquire).
    LoadAcquireRcpc { size: MemSize, rt: Gpr, rn: Gpr },
    /// `stlr{b,h} rt, [rn]`.
    StoreRelease { size: MemSize, rt: Gpr, rn: Gpr },
    /// `cas{a}{l}{b,h} rs, rt, [rn]` (FEAT_LSE).
    Cas {
        size: MemSize,
        acquire: bool,
        release: bool,
        rs: Gpr,
        rt: Gpr,
        rn: Gpr,
    },
    /// `casp{a}{l} rs, rs+1, rt, rt+1, [rn]`; `rs`/`rt` even.
    Casp {
        size: Size,
        acquire: bool,
        release: bool,
        rs: Gpr,
        rt: Gpr,
        rn: Gpr,
    },
    /// `ld<op>{a}{l}{b,h} rs, rt, [rn]` / `swp{a}{l}{b,h} rs, rt, [rn]`.
    AtomicRmw {
        op: AtomicOp,
        size: MemSize,
        acquire: bool,
        release: bool,
        rs: Gpr,
        rt: Gpr,
        rn: Gpr,
    },
    /// FEAT_LRCPC3 `ldiapp`/`stilp rt, rt2, [rn]`.
    LoadStorePairOrdered {
        load: bool,
        rt: Gpr,
        rt2: Gpr,
        rn: Gpr,
    },
    /// FEAT_LSE128 `swpp`/`ldclrp`/`ldsetp` `{,a,l,al} rt, rt2, [rn]`.
    AtomicPair128 {
        op: AtomicPairOp,
        acquire: bool,
        release: bool,
        rt: Gpr,
        rt2: Gpr,
        rn: Gpr,
    },
    /// `clrex`.
    Clrex,
    /// `dmb/dsb <option>`.
    Barrier { kind: BarrierKind, opt: BarrierOpt },
    /// `isb`.
    Isb,
    /// `sb` (ARMv8.5-A speculation barrier).
    Sb,

    // ----------------------------------------------------------- branches
    /// `b .+offset` (`±128 MiB`).
    B { offset: i32 },
    /// `bl .+offset`.
    Bl { offset: i32 },
    /// `br rn`.
    Br { rn: Gpr },
    /// `blr rn`.
    Blr { rn: Gpr },
    /// `ret rn` (normally `x30`).
    Ret { rn: Gpr },
    /// `b.cond .+offset` (`±1 MiB`).
    BCond { cond: Cond, offset: i32 },
    /// `cbz/cbnz rt, .+offset` (`±1 MiB`).
    Cbz {
        nonzero: bool,
        size: Size,
        rt: Gpr,
        offset: i32,
    },
    /// `tbz/tbnz rt, #bit, .+offset` (`±32 KiB`).
    Tbz {
        nonzero: bool,
        rt: Gpr,
        bit: u8,
        offset: i32,
    },

    // ---------------------------------------------------------- FP scalar
    /// `fmov/fabs/fneg/fsqrt/frint* rd, rn`.
    FpUnary {
        op: FpUnaryOp,
        size: FpSize,
        rd: VReg,
        rn: VReg,
    },
    /// `fcvt` between precisions (`from != to`).
    FpCvt {
        from: FpSize,
        to: FpSize,
        rd: VReg,
        rn: VReg,
    },
    /// `fadd/fsub/fmul/fdiv/fmax/fmin/fmaxnm/fminnm/fnmul rd, rn, rm`.
    FpBinary {
        op: FpBinOp,
        size: FpSize,
        rd: VReg,
        rn: VReg,
        rm: VReg,
    },
    /// `fmadd/fmsub/fnmadd/fnmsub rd, rn, rm, ra`.
    FpTernary {
        op: FpTernOp,
        size: FpSize,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        ra: VReg,
    },
    /// `fcmp/fcmpe rn, rm|#0.0`.
    FpCmp {
        size: FpSize,
        signaling: bool,
        rn: VReg,
        rm: Option<VReg>,
    },
    /// `fcsel rd, rn, rm, cond`.
    FpCsel {
        size: FpSize,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        cond: Cond,
    },
    /// `fmov rd, #imm` with the 8-bit FP immediate (see
    /// [`super::imm::fp_imm8_from_f64`]).
    FpMovImm { size: FpSize, rd: VReg, imm8: u8 },
    /// `fmov wd|xd, sn|dn|hn` (`S`↔`W`, `D`↔`X`, `H`↔`W|X`).
    FmovToGpr {
        size: FpSize,
        int_size: Size,
        rd: Gpr,
        rn: VReg,
    },
    /// `fmov sd|dd|hd, wn|xn`.
    FmovFromGpr {
        size: FpSize,
        int_size: Size,
        rd: VReg,
        rn: Gpr,
    },
    /// `fmov xd, vn.d[1]`.
    FmovToGprHigh { rd: Gpr, rn: VReg },
    /// `fmov vd.d[1], xn`.
    FmovFromGprHigh { rd: VReg, rn: Gpr },
    /// `fcvt{z,n,p,m,a}{s,u} wd|xd, hn|sn|dn`.
    FpToInt {
        op: FpToIntOp,
        size: FpSize,
        int_size: Size,
        rd: Gpr,
        rn: VReg,
    },
    /// `scvtf/ucvtf hd|sd|dd, wn|xn`.
    IntToFp {
        signed: bool,
        int_size: Size,
        size: FpSize,
        rd: VReg,
        rn: Gpr,
    },

    // ---------------------------------------------------------------- NEON
    /// Three-register vector op.
    VecBinary {
        op: VecBinOp,
        arr: VArr,
        rd: VReg,
        rn: VReg,
        rm: VReg,
    },
    /// Vector by indexed element (`vD.<arr>, vN.<arr>, vM.<e>[index]`).
    /// Note: `.4h`/`.8h` integer forms restrict `rm` to `v0..=v15`.
    VecIndexed {
        op: VecIndexedOp,
        arr: VArr,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        index: u8,
    },
    /// Two-register vector op.
    VecUnary {
        op: VecUnOp,
        arr: VArr,
        rd: VReg,
        rn: VReg,
    },
    /// Across-lanes reduction into a scalar `b/h/s` register.
    VecAcross {
        op: VecAcrossOp,
        arr: VArr,
        rd: VReg,
        rn: VReg,
    },
    /// Shift by immediate.
    VecShiftImm {
        op: VecShiftOp,
        arr: VArr,
        rd: VReg,
        rn: VReg,
        shift: u8,
    },
    /// `dup vd.<arr>, vn.<e>[index]`.
    VecDupElement {
        arr: VArr,
        rd: VReg,
        rn: VReg,
        index: u8,
    },
    /// `dup vd.<arr>, wn|xn`.
    VecDupGpr { arr: VArr, rd: VReg, rn: Gpr },
    /// `ins vd.<e>[index], wn|xn` (alias `mov`).
    VecInsGpr {
        elem: ElemSize,
        rd: VReg,
        index: u8,
        rn: Gpr,
    },
    /// `ins vd.<e>[dst_index], vn.<e>[src_index]` (alias `mov`).
    VecInsElement {
        elem: ElemSize,
        rd: VReg,
        dst_index: u8,
        rn: VReg,
        src_index: u8,
    },
    /// `umov wd|xd, vn.<e>[index]` (`D` uses `xd`).
    VecUmov {
        elem: ElemSize,
        rd: Gpr,
        rn: VReg,
        index: u8,
    },
    /// `smov wd|xd, vn.<b|h|s>[index]` (`S` requires `X`).
    VecSmov {
        elem: ElemSize,
        size: Size,
        rd: Gpr,
        rn: VReg,
        index: u8,
    },
    /// `ext vd.<8b|16b>, vn, vm, #index`.
    VecExt {
        q: bool,
        rd: VReg,
        rn: VReg,
        rm: VReg,
        index: u8,
    },
    /// `tbl/tbx vd.<8b|16b>, {vn.16b .. vn+regs-1.16b}, vm`.
    VecTbl {
        q: bool,
        tbx: bool,
        rd: VReg,
        rn: VReg,
        regs: u8,
        rm: VReg,
    },
    /// `movi/mvni` (modified immediate). `B*`: `shift == 0`, `!invert`;
    /// `H*`: `shift in {0, 8}`; `S*`: `shift in {0, 8, 16, 24}`; `D1`/`D2`:
    /// `imm8` is a byte mask (each bit expands to `0x00`/`0xff`), `!invert`.
    VecMovi {
        arr: VArr,
        rd: VReg,
        imm8: u8,
        shift: u8,
        invert: bool,
    },
    /// `fmov vd.<2s|4s|2d>, #imm`.
    VecFmovImm { arr: VArr, rd: VReg, imm8: u8 },
    /// `ld1/st1 {vt.<arr> .. }, [rn]{, #imm|xm}` (multiple structures,
    /// `regs` in `1..=4`).
    VecLdSt1 {
        load: bool,
        arr: VArr,
        rt: VReg,
        regs: u8,
        rn: Gpr,
        post: Option<PostInc>,
    },
    /// Two-register ARMv8 Crypto instruction (`aese/aesd/aesmc/aesimc/sha1h/sha1su1/sha256su0/sha512su0`).
    Crypto2 { op: Crypto2Op, rd: VReg, rn: VReg },
    /// Three-register ARMv8 Crypto instruction (`sha1{c,p,m,su0}/sha256{h,h2,su1}/sha512{h,h2,su1}`).
    Crypto3 { op: Crypto3Op, rd: VReg, rn: VReg, rm: VReg },

    // -------------------------------------------------------------- system
    /// `nop`.
    Nop,
    /// `hint #imm` (`imm <= 127`; e.g. `bti` = 32/34/36/38).
    Hint { imm: u8 },
    /// `brk #imm16`.
    Brk { imm: u16 },
    /// `udf #imm16`.
    Udf { imm: u16 },
    /// `svc #imm16`.
    Svc { imm: u16 },
    /// `mrs xt, <sysreg>`.
    Mrs { rt: Gpr, reg: SysReg },
    /// `msr <sysreg>, xt`.
    Msr { reg: SysReg, rt: Gpr },
    /// `msr <pstatefield>, #imm4`.
    MsrImm { field: PstateField, imm: u8 },
    /// Raw pre-encoded 32-bit AArch64 instruction word (`.inst`).
    RawWord(u32),
}

// ------------------------------------------------------------------ aliases

const fn ss(rd: Gpr, rn: Gpr, rm: Gpr, size: Size, op: AddSubOp, shift: Shift, amount: u8) -> A64Inst {
    A64Inst::AddSubShifted {
        op,
        size,
        rd,
        rn,
        rm,
        shift,
        amount,
    }
}

const fn bf(op: BitfieldOp, size: Size, rd: Gpr, rn: Gpr, immr: u32, imms: u32) -> A64Inst {
    A64Inst::Bitfield {
        op,
        size,
        rd,
        rn,
        immr: immr as u8,
        imms: imms as u8,
    }
}

impl A64Inst {
    /// `mov rd, rn` — `add rd, rn, #0` when either side is `SP`, else
    /// `orr rd, zr, rn`.
    pub const fn mov(size: Size, rd: Gpr, rn: Gpr) -> A64Inst {
        if rd.is_sp() || rn.is_sp() {
            A64Inst::AddSubImm {
                op: AddSubOp::Add,
                size,
                rd,
                rn,
                imm12: 0,
                lsl12: false,
            }
        } else {
            A64Inst::LogicalShifted {
                op: LogicOp::Orr,
                size,
                rd,
                rn: Gpr::ZR,
                rm: rn,
                shift: Shift::Lsl,
                amount: 0,
            }
        }
    }

    /// `add/sub{s} rd, rn, #imm12`.
    pub const fn add_imm(op: AddSubOp, size: Size, rd: Gpr, rn: Gpr, imm12: u16) -> A64Inst {
        A64Inst::AddSubImm {
            op,
            size,
            rd,
            rn,
            imm12,
            lsl12: false,
        }
    }

    /// `add/sub{s} rd, rn, rm`.
    pub const fn add_reg(op: AddSubOp, size: Size, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        ss(rd, rn, rm, size, op, Shift::Lsl, 0)
    }

    /// `cmp rn, #imm12` (`subs zr, rn, #imm`).
    pub const fn cmp_imm(size: Size, rn: Gpr, imm12: u16) -> A64Inst {
        A64Inst::add_imm(AddSubOp::Subs, size, Gpr::ZR, rn, imm12)
    }

    /// `cmn rn, #imm12` (`adds zr, rn, #imm`).
    pub const fn cmn_imm(size: Size, rn: Gpr, imm12: u16) -> A64Inst {
        A64Inst::add_imm(AddSubOp::Adds, size, Gpr::ZR, rn, imm12)
    }

    /// `cmp rn, rm`.
    pub const fn cmp(size: Size, rn: Gpr, rm: Gpr) -> A64Inst {
        ss(Gpr::ZR, rn, rm, size, AddSubOp::Subs, Shift::Lsl, 0)
    }

    /// `cmn rn, rm`.
    pub const fn cmn(size: Size, rn: Gpr, rm: Gpr) -> A64Inst {
        ss(Gpr::ZR, rn, rm, size, AddSubOp::Adds, Shift::Lsl, 0)
    }

    /// `neg rd, rm` (`sub rd, zr, rm`).
    pub const fn neg(size: Size, rd: Gpr, rm: Gpr) -> A64Inst {
        ss(rd, Gpr::ZR, rm, size, AddSubOp::Sub, Shift::Lsl, 0)
    }

    /// `negs rd, rm`.
    pub const fn negs(size: Size, rd: Gpr, rm: Gpr) -> A64Inst {
        ss(rd, Gpr::ZR, rm, size, AddSubOp::Subs, Shift::Lsl, 0)
    }

    /// Logical shifted-register op with no shift.
    pub const fn logic(op: LogicOp, size: Size, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::LogicalShifted {
            op,
            size,
            rd,
            rn,
            rm,
            shift: Shift::Lsl,
            amount: 0,
        }
    }

    /// `mvn rd, rm` (`orn rd, zr, rm`).
    pub const fn mvn(size: Size, rd: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::logic(LogicOp::Orn, size, rd, Gpr::ZR, rm)
    }

    /// `tst rn, rm` (`ands zr, rn, rm`).
    pub const fn tst(size: Size, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::logic(LogicOp::Ands, size, Gpr::ZR, rn, rm)
    }

    /// Logical immediate; returns `None` if `value` is not a valid bitmask
    /// immediate for `size`.
    pub fn logic_imm(op: LogicImmOp, size: Size, rd: Gpr, rn: Gpr, value: u64) -> Option<A64Inst> {
        let imm = BitmaskImm::new(value, size)?;
        Some(A64Inst::LogicalImm {
            op,
            size,
            rd,
            rn,
            imm,
        })
    }

    /// `mul rd, rn, rm` (`madd rd, rn, rm, zr`).
    pub const fn mul(size: Size, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::DataProc3 {
            op: DataProc3Op::Madd,
            size,
            rd,
            rn,
            rm,
            ra: Gpr::ZR,
        }
    }

    /// `mneg rd, rn, rm` (`msub rd, rn, rm, zr`).
    pub const fn mneg(size: Size, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::DataProc3 {
            op: DataProc3Op::Msub,
            size,
            rd,
            rn,
            rm,
            ra: Gpr::ZR,
        }
    }

    /// `smull/umull xd, wn, wm`.
    pub const fn mull(signed: bool, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::DataProc3 {
            op: if signed {
                DataProc3Op::Smaddl
            } else {
                DataProc3Op::Umaddl
            },
            size: Size::X,
            rd,
            rn,
            rm,
            ra: Gpr::ZR,
        }
    }

    /// `smulh/umulh xd, xn, xm`.
    pub const fn mulh(signed: bool, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::DataProc3 {
            op: if signed {
                DataProc3Op::Smulh
            } else {
                DataProc3Op::Umulh
            },
            size: Size::X,
            rd,
            rn,
            rm,
            ra: Gpr::ZR,
        }
    }

    /// `lsl rd, rn, #shift` (`ubfm`).
    pub const fn lsl_imm(size: Size, rd: Gpr, rn: Gpr, shift: u8) -> A64Inst {
        let w = size.bits();
        let s = shift as u32 % w;
        bf(BitfieldOp::Ubfm, size, rd, rn, (w - s) % w, w - 1 - s)
    }

    /// `lsr rd, rn, #shift` (`ubfm`).
    pub const fn lsr_imm(size: Size, rd: Gpr, rn: Gpr, shift: u8) -> A64Inst {
        bf(BitfieldOp::Ubfm, size, rd, rn, shift as u32, size.bits() - 1)
    }

    /// `asr rd, rn, #shift` (`sbfm`).
    pub const fn asr_imm(size: Size, rd: Gpr, rn: Gpr, shift: u8) -> A64Inst {
        bf(BitfieldOp::Sbfm, size, rd, rn, shift as u32, size.bits() - 1)
    }

    /// `ror rd, rn, #shift` (`extr rd, rn, rn, #shift`).
    pub const fn ror_imm(size: Size, rd: Gpr, rn: Gpr, shift: u8) -> A64Inst {
        A64Inst::Extr {
            size,
            rd,
            rn,
            rm: rn,
            lsb: shift,
        }
    }

    /// Variable shift `lslv/lsrv/asrv/rorv rd, rn, rm`.
    pub const fn shift_reg(shift: Shift, size: Size, rd: Gpr, rn: Gpr, rm: Gpr) -> A64Inst {
        A64Inst::DataProc2 {
            op: match shift {
                Shift::Lsl => DataProc2Op::Lslv,
                Shift::Lsr => DataProc2Op::Lsrv,
                Shift::Asr => DataProc2Op::Asrv,
                Shift::Ror => DataProc2Op::Rorv,
            },
            size,
            rd,
            rn,
            rm,
        }
    }

    /// `ubfx rd, rn, #lsb, #width`.
    pub const fn ubfx(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        bf(BitfieldOp::Ubfm, size, rd, rn, lsb as u32, lsb as u32 + width as u32 - 1)
    }

    /// `sbfx rd, rn, #lsb, #width`.
    pub const fn sbfx(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        bf(BitfieldOp::Sbfm, size, rd, rn, lsb as u32, lsb as u32 + width as u32 - 1)
    }

    /// `ubfiz rd, rn, #lsb, #width`.
    pub const fn ubfiz(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        let w = size.bits();
        bf(BitfieldOp::Ubfm, size, rd, rn, (w - lsb as u32) % w, width as u32 - 1)
    }

    /// `sbfiz rd, rn, #lsb, #width`.
    pub const fn sbfiz(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        let w = size.bits();
        bf(BitfieldOp::Sbfm, size, rd, rn, (w - lsb as u32) % w, width as u32 - 1)
    }

    /// `bfi rd, rn, #lsb, #width`.
    pub const fn bfi(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        let w = size.bits();
        bf(BitfieldOp::Bfm, size, rd, rn, (w - lsb as u32) % w, width as u32 - 1)
    }

    /// `bfxil rd, rn, #lsb, #width`.
    pub const fn bfxil(size: Size, rd: Gpr, rn: Gpr, lsb: u8, width: u8) -> A64Inst {
        bf(BitfieldOp::Bfm, size, rd, rn, lsb as u32, lsb as u32 + width as u32 - 1)
    }

    /// `sxtb/sxth/sxtw rd, wn` for `from_bits` in `{8, 16, 32}`.
    pub const fn sext(size: Size, rd: Gpr, rn: Gpr, from_bits: u8) -> A64Inst {
        bf(BitfieldOp::Sbfm, size, rd, rn, 0, from_bits as u32 - 1)
    }

    /// `uxtb/uxth wd, wn` for `from_bits` in `{8, 16}` (32-bit result,
    /// implicitly zero-extended to 64 bits).
    pub const fn zext(rd: Gpr, rn: Gpr, from_bits: u8) -> A64Inst {
        bf(BitfieldOp::Ubfm, Size::W, rd, rn, 0, from_bits as u32 - 1)
    }

    /// Conditional select.
    pub const fn csel(op: CondSelOp, size: Size, rd: Gpr, rn: Gpr, rm: Gpr, cond: Cond) -> A64Inst {
        A64Inst::CondSelect {
            op,
            size,
            rd,
            rn,
            rm,
            cond,
        }
    }

    /// `cset rd, cond` (`csinc rd, zr, zr, !cond`). `cond` must not be `Al`/`Nv`.
    pub const fn cset(size: Size, rd: Gpr, cond: Cond) -> A64Inst {
        A64Inst::csel(CondSelOp::Csinc, size, rd, Gpr::ZR, Gpr::ZR, cond.invert())
    }

    /// `csetm rd, cond` (`csinv rd, zr, zr, !cond`).
    pub const fn csetm(size: Size, rd: Gpr, cond: Cond) -> A64Inst {
        A64Inst::csel(CondSelOp::Csinv, size, rd, Gpr::ZR, Gpr::ZR, cond.invert())
    }

    /// `cinc rd, rn, cond` (`csinc rd, rn, rn, !cond`).
    pub const fn cinc(size: Size, rd: Gpr, rn: Gpr, cond: Cond) -> A64Inst {
        A64Inst::csel(CondSelOp::Csinc, size, rd, rn, rn, cond.invert())
    }

    /// `cneg rd, rn, cond` (`csneg rd, rn, rn, !cond`).
    pub const fn cneg(size: Size, rd: Gpr, rn: Gpr, cond: Cond) -> A64Inst {
        A64Inst::csel(CondSelOp::Csneg, size, rd, rn, rn, cond.invert())
    }

    /// `ret` (`ret x30`).
    pub const fn ret() -> A64Inst {
        A64Inst::Ret { rn: Gpr::LR }
    }

    /// Integer load/store.
    pub const fn ldst(op: LdStOp, rt: Gpr, rn: Gpr, mode: AddrMode) -> A64Inst {
        A64Inst::LoadStore { op, rt, rn, mode }
    }

    /// `dmb ish`.
    pub const fn dmb(opt: BarrierOpt) -> A64Inst {
        A64Inst::Barrier {
            kind: BarrierKind::Dmb,
            opt,
        }
    }

    /// Three-register vector op.
    pub const fn vec(op: VecBinOp, arr: VArr, rd: VReg, rn: VReg, rm: VReg) -> A64Inst {
        A64Inst::VecBinary {
            op,
            arr,
            rd,
            rn,
            rm,
        }
    }

    /// Two-register vector op.
    pub const fn vec_un(op: VecUnOp, arr: VArr, rd: VReg, rn: VReg) -> A64Inst {
        A64Inst::VecUnary { op, arr, rd, rn }
    }

    /// `mov vd.16b, vn.16b` (`orr vd.16b, vn.16b, vn.16b`).
    pub const fn vmov(rd: VReg, rn: VReg) -> A64Inst {
        A64Inst::vec(VecBinOp::Orr, VArr::B16, rd, rn, rn)
    }

    /// Returns `true` if control never falls through to the next instruction
    /// (`b`, `br`, `ret`, `brk`, `udf`).
    pub const fn is_unconditional_terminator(&self) -> bool {
        matches!(
            self,
            A64Inst::B { .. }
                | A64Inst::Br { .. }
                | A64Inst::Ret { .. }
                | A64Inst::Brk { .. }
                | A64Inst::Udf { .. }
        )
    }
}
