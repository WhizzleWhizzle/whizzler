//! Physical registers, operand widths, condition codes and vector arrangements.

use core::fmt;

/// A general-purpose register operand.
///
/// AArch64 register number 31 means either the stack pointer or the zero
/// register depending on the operand position. `Gpr` keeps the two apart:
/// [`Gpr::SP`] and [`Gpr::ZR`] are distinct values, and the encoder rejects
/// (via `debug_assert!` / [`super::try_encode`]) an `SP` in a position that
/// would read it as `ZR`, and vice versa.
///
/// The operand width (`w` vs `x` view) is carried by the instruction (see
/// [`Size`]), not by the register.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Gpr(u8);

impl Gpr {
    /// Stack pointer (`sp` / `wsp`).
    pub const SP: Gpr = Gpr(31);
    /// Zero register (`xzr` / `wzr`).
    pub const ZR: Gpr = Gpr(32);
    /// Frame pointer `x29`.
    pub const FP: Gpr = Gpr(29);
    /// Link register `x30`.
    pub const LR: Gpr = Gpr(30);
    /// Intra-procedure-call scratch register `x16`.
    pub const IP0: Gpr = Gpr(16);
    /// Intra-procedure-call scratch register `x17`.
    pub const IP1: Gpr = Gpr(17);

    /// Returns general register `x<n>` / `w<n>` for `n` in `0..=30`.
    ///
    /// # Panics
    /// Panics if `n > 30` (use [`Gpr::SP`] / [`Gpr::ZR`] for register 31).
    pub const fn new(n: u8) -> Gpr {
        assert!(n <= 30, "general register number must be in 0..=30");
        Gpr(n)
    }

    /// Returns `true` for [`Gpr::SP`].
    pub const fn is_sp(self) -> bool {
        self.0 == 31
    }

    /// Returns `true` for [`Gpr::ZR`].
    pub const fn is_zr(self) -> bool {
        self.0 == 32
    }

    /// Returns the 5-bit hardware register field value (`31` for `SP` and `ZR`).
    pub const fn hw(self) -> u32 {
        if self.0 >= 31 { 31 } else { self.0 as u32 }
    }

    /// Returns the logical index: `0..=30`, `31` for `SP`, `32` for `ZR`.
    pub const fn index(self) -> u8 {
        self.0
    }
}

impl fmt::Debug for Gpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            31 => f.write_str("sp"),
            32 => f.write_str("zr"),
            n => write!(f, "r{n}"),
        }
    }
}

/// Shorthand for [`Gpr::new`].
pub const fn x(n: u8) -> Gpr {
    Gpr::new(n)
}

/// A SIMD & floating-point register `v0..=v31` (viewed as `b/h/s/d/q` or a
/// vector arrangement depending on the instruction).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(u8);

impl VReg {
    /// Returns `v<n>` for `n` in `0..=31`.
    ///
    /// # Panics
    /// Panics if `n > 31`.
    pub const fn new(n: u8) -> VReg {
        assert!(n <= 31, "vector register number must be in 0..=31");
        VReg(n)
    }

    /// Returns the 5-bit register field value.
    pub const fn hw(self) -> u32 {
        self.0 as u32
    }

    /// Returns the register `n` positions after this one, wrapping modulo 32
    /// (used by multi-register lists such as `ld1 {v30, v31, v0}`).
    pub const fn offset(self, n: u8) -> VReg {
        VReg((self.0 + n) % 32)
    }
}

impl fmt::Debug for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Shorthand for [`VReg::new`].
pub const fn v(n: u8) -> VReg {
    VReg::new(n)
}

/// Integer operand width (`sf` bit).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Size {
    /// 32-bit (`w` registers).
    W,
    /// 64-bit (`x` registers).
    X,
}

impl Size {
    /// The `sf` bit.
    pub const fn sf(self) -> u32 {
        match self {
            Size::W => 0,
            Size::X => 1,
        }
    }

    /// Width in bits.
    pub const fn bits(self) -> u32 {
        match self {
            Size::W => 32,
            Size::X => 64,
        }
    }
}

/// Memory access size for integer loads/stores and atomics.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemSize {
    B,
    H,
    W,
    X,
}

impl MemSize {
    /// The 2-bit `size` field.
    pub const fn enc(self) -> u32 {
        match self {
            MemSize::B => 0,
            MemSize::H => 1,
            MemSize::W => 2,
            MemSize::X => 3,
        }
    }

    /// Access size in bytes.
    pub const fn bytes(self) -> u32 {
        1 << self.enc()
    }
}

/// Scalar floating-point precision.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpSize {
    /// Half precision (`h` registers, FEAT_FP16 for arithmetic).
    H,
    /// Single precision (`s` registers).
    S,
    /// Double precision (`d` registers).
    D,
}

impl FpSize {
    /// The 2-bit `ftype` field.
    pub const fn ftype(self) -> u32 {
        match self {
            FpSize::S => 0b00,
            FpSize::D => 0b01,
            FpSize::H => 0b11,
        }
    }
}

/// SIMD&FP register access size for loads/stores.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpMemSize {
    B,
    H,
    S,
    D,
    Q,
}

impl FpMemSize {
    /// log2 of the access size in bytes.
    pub const fn log2(self) -> u32 {
        match self {
            FpMemSize::B => 0,
            FpMemSize::H => 1,
            FpMemSize::S => 2,
            FpMemSize::D => 3,
            FpMemSize::Q => 4,
        }
    }

    /// Access size in bytes.
    pub const fn bytes(self) -> u32 {
        1 << self.log2()
    }
}

/// Vector element size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ElemSize {
    B,
    H,
    S,
    D,
}

impl ElemSize {
    /// log2 of the element size in bytes (also the 2-bit `size` field).
    pub const fn log2(self) -> u32 {
        match self {
            ElemSize::B => 0,
            ElemSize::H => 1,
            ElemSize::S => 2,
            ElemSize::D => 3,
        }
    }

    /// Element size in bits.
    pub const fn bits(self) -> u32 {
        8 << self.log2()
    }

    /// Number of lanes of this size in a 128-bit register.
    pub const fn lanes128(self) -> u32 {
        16 >> self.log2()
    }
}

/// Advanced SIMD vector arrangement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VArr {
    B8,
    B16,
    H4,
    H8,
    S2,
    S4,
    D1,
    D2,
}

impl VArr {
    /// The `Q` bit (128-bit register).
    pub const fn q(self) -> u32 {
        match self {
            VArr::B16 | VArr::H8 | VArr::S4 | VArr::D2 => 1,
            _ => 0,
        }
    }

    /// Element size.
    pub const fn elem(self) -> ElemSize {
        match self {
            VArr::B8 | VArr::B16 => ElemSize::B,
            VArr::H4 | VArr::H8 => ElemSize::H,
            VArr::S2 | VArr::S4 => ElemSize::S,
            VArr::D1 | VArr::D2 => ElemSize::D,
        }
    }

    /// The 2-bit `size` field.
    pub const fn size(self) -> u32 {
        self.elem().log2()
    }

    /// Arrangement from element size and `Q`.
    pub const fn from_parts(elem: ElemSize, q: bool) -> VArr {
        match (elem, q) {
            (ElemSize::B, false) => VArr::B8,
            (ElemSize::B, true) => VArr::B16,
            (ElemSize::H, false) => VArr::H4,
            (ElemSize::H, true) => VArr::H8,
            (ElemSize::S, false) => VArr::S2,
            (ElemSize::S, true) => VArr::S4,
            (ElemSize::D, false) => VArr::D1,
            (ElemSize::D, true) => VArr::D2,
        }
    }
}

/// Condition codes (`cond` field values).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    /// Carry set / unsigned higher-or-same (`cs`).
    Hs = 2,
    /// Carry clear / unsigned lower (`cc`).
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
    Nv = 15,
}

impl Cond {
    /// The 4-bit `cond` field.
    pub const fn enc(self) -> u32 {
        self as u32
    }

    /// Logical inverse (flips the low bit). Note `Al` and `Nv` both mean
    /// "always", so inverting them does not yield "never"; callers must not
    /// rely on the inverse of `Al`/`Nv`.
    pub const fn invert(self) -> Cond {
        Cond::from_bits((self as u8) ^ 1)
    }

    /// Condition from its 4-bit encoding.
    pub const fn from_bits(bits: u8) -> Cond {
        match bits & 0xF {
            0 => Cond::Eq,
            1 => Cond::Ne,
            2 => Cond::Hs,
            3 => Cond::Lo,
            4 => Cond::Mi,
            5 => Cond::Pl,
            6 => Cond::Vs,
            7 => Cond::Vc,
            8 => Cond::Hi,
            9 => Cond::Ls,
            10 => Cond::Ge,
            11 => Cond::Lt,
            12 => Cond::Gt,
            13 => Cond::Le,
            14 => Cond::Al,
            _ => Cond::Nv,
        }
    }
}

/// Shift type for shifted-register operands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    /// Only valid for logical (shifted register) instructions.
    Ror,
}

impl Shift {
    /// The 2-bit `shift` field.
    pub const fn enc(self) -> u32 {
        match self {
            Shift::Lsl => 0,
            Shift::Lsr => 1,
            Shift::Asr => 2,
            Shift::Ror => 3,
        }
    }
}

/// Extend type for extended-register operands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Extend {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

impl Extend {
    /// The 3-bit `option` field.
    pub const fn enc(self) -> u32 {
        match self {
            Extend::Uxtb => 0,
            Extend::Uxth => 1,
            Extend::Uxtw => 2,
            Extend::Uxtx => 3,
            Extend::Sxtb => 4,
            Extend::Sxth => 5,
            Extend::Sxtw => 6,
            Extend::Sxtx => 7,
        }
    }
}
