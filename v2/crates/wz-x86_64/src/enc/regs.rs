//! x86-64 architectural register, addressing-mode, condition-code, and EVEX
//! descriptor types (`07-wz-x86_64.md` §1–§2).

use core::fmt;

/// General-purpose register (`0..=15` matching Intel SDM encoding order).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    pub const ALL: [Self; 16] = [
        Self::Rax,
        Self::Rcx,
        Self::Rdx,
        Self::Rbx,
        Self::Rsp,
        Self::Rbp,
        Self::Rsi,
        Self::Rdi,
        Self::R8,
        Self::R9,
        Self::R10,
        Self::R11,
        Self::R12,
        Self::R13,
        Self::R14,
        Self::R15,
    ];

    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn high_bit(self) -> bool {
        (self as u8) >= 8
    }

    /// Returns `true` for 8-bit registers `spl`/`bpl`/`sil`/`dil` (`4..=7`), which
    /// require at least a neutral `0x40` REX prefix so they don't decode as `ah..bh`.
    #[inline]
    pub const fn needs_rex_for_byte(self) -> bool {
        let e = self as u8;
        e >= 4 && e <= 7
    }

    #[inline]
    pub const fn from_enc(enc: u8) -> Option<Self> {
        if enc < 16 {
            Some(Self::ALL[enc as usize])
        } else {
            None
        }
    }
}

/// Legacy high-byte 8-bit register (`ah`, `ch`, `dh`, `bh`, never combined with REX).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum HighByteGpr {
    Ah = 4,
    Ch = 5,
    Dh = 6,
    Bh = 7,
}

impl HighByteGpr {
    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }
}

/// General-purpose operand width.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum GprSize {
    B8 = 1,
    B16 = 2,
    B32 = 4,
    B64 = 8,
}

impl GprSize {
    #[inline]
    pub const fn bytes(self) -> u8 {
        self as u8
    }
}

/// SIMD vector register index (`0..=31`; `16..=31` require EVEX).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct VecReg(pub u8);

impl VecReg {
    pub const XMM0: Self = Self(0);
    pub const XMM1: Self = Self(1);
    pub const XMM2: Self = Self(2);
    pub const XMM3: Self = Self(3);
    pub const XMM4: Self = Self(4);
    pub const XMM5: Self = Self(5);
    pub const XMM6: Self = Self(6);
    pub const XMM7: Self = Self(7);
    pub const XMM8: Self = Self(8);
    pub const XMM9: Self = Self(9);
    pub const XMM10: Self = Self(10);
    pub const XMM11: Self = Self(11);
    pub const XMM12: Self = Self(12);
    pub const XMM13: Self = Self(13);
    pub const XMM14: Self = Self(14);
    pub const XMM15: Self = Self(15);

    #[inline]
    pub const fn new(enc: u8) -> Self {
        debug_assert!(enc < 32);
        Self(enc)
    }

    #[inline]
    pub const fn enc(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        self.0 & 7
    }

    #[inline]
    pub const fn bit3(self) -> bool {
        (self.0 & 8) != 0
    }

    #[inline]
    pub const fn bit4(self) -> bool {
        (self.0 & 16) != 0
    }
}

/// Vector operand width (`128`, `256`, or `512` bits).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum VecWidth {
    V128 = 0,
    V256 = 1,
    V512 = 2,
}

impl VecWidth {
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::V128 => 16,
            Self::V256 => 32,
            Self::V512 => 64,
        }
    }

    #[inline]
    pub const fn evex_ll(self) -> u8 {
        self as u8
    }
}

/// AVX-512 opmask register (`k0..=k7`; `k0` encodes unmasked in EVEX `aaa`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum KReg {
    K0 = 0,
    K1 = 1,
    K2 = 2,
    K3 = 3,
    K4 = 4,
    K5 = 5,
    K6 = 6,
    K7 = 7,
}

impl KReg {
    pub const ALL: [Self; 8] = [
        Self::K0,
        Self::K1,
        Self::K2,
        Self::K3,
        Self::K4,
        Self::K5,
        Self::K6,
        Self::K7,
    ];

    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_enc(enc: u8) -> Option<Self> {
        if enc < 8 {
            Some(Self::ALL[enc as usize])
        } else {
            None
        }
    }
}

/// EVEX masking configuration (`{kN}` merging or `{kN}{z}` zeroing).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct EvexMask {
    pub k: KReg,
    /// `true` for zeroing-masking `{z}`; illegal when `k == KReg::K0`.
    pub zeroing: bool,
}

impl EvexMask {
    pub const NONE: Self = Self {
        k: KReg::K0,
        zeroing: false,
    };

    #[inline]
    pub const fn merge(k: KReg) -> Self {
        Self { k, zeroing: false }
    }

    #[inline]
    pub const fn zero(k: KReg) -> Self {
        Self { k, zeroing: true }
    }
}

/// EVEX static rounding mode (`{rn/rd/ru/rz-sae}` on reg-reg FP instructions).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum EvexRounding {
    /// Round to nearest even (`L'L = 00`).
    RnSae = 0,
    /// Round down toward `-inf` (`L'L = 01`).
    RdSae = 1,
    /// Round up toward `+inf` (`L'L = 10`).
    RuSae = 2,
    /// Round toward zero (`L'L = 11`).
    RzSae = 3,
}

/// Intel SDM Vol. 2A Table 2-34 EVEX compressed `disp8*N` tuple types.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TupleType {
    /// Full vector (`N = VL` unless broadcast `b=1`, in which case `N = elem_bytes`).
    Full { elem_bytes: u8 },
    /// Half vector (`N = VL/2` unless broadcast `b=1`, in which case `N = elem_bytes`).
    Half { elem_bytes: u8 },
    /// Full memory (`N = VL`, no broadcast).
    FullMem,
    /// Half memory (`N = VL/2`, no broadcast).
    HalfMem,
    /// Quarter memory (`N = VL/4`, no broadcast).
    QuarterMem,
    /// Eighth memory (`N = VL/8`, no broadcast).
    EighthMem,
    /// Single scalar element (`N = elem_bytes`).
    Tuple1Scalar { elem_bytes: u8 },
    /// Fixed scalar (`N = 4` or `8`).
    Tuple1Fixed { bytes: u8 },
    /// 2 elements (`N = 2 * elem_bytes`, e.g. 8B for 32-bit, 16B for 64-bit).
    Tuple2 { elem_bytes: u8 },
    /// 4 elements (`N = 4 * elem_bytes`).
    Tuple4 { elem_bytes: u8 },
    /// 8 elements (`N = 8 * elem_bytes`, 32B for 32-bit).
    Tuple8 { elem_bytes: u8 },
    /// Fixed 128-bit memory operand (`N = 16`).
    Mem128,
    /// `VMOVDDUP` (`N = 8` for 128-bit, `32` for 256-bit, `64` for 512-bit).
    Movddup,
}

impl TupleType {
    /// Computes the exact Intel SDM Table 2-34 `disp8*N` scaling factor `N`.
    #[inline]
    pub const fn disp8_scale(self, width: VecWidth, broadcast: bool) -> i32 {
        let vl = width.bytes() as i32;
        match self {
            Self::Full { elem_bytes } => {
                if broadcast {
                    elem_bytes as i32
                } else {
                    vl
                }
            }
            Self::Half { elem_bytes } => {
                if broadcast {
                    elem_bytes as i32
                } else {
                    vl / 2
                }
            }
            Self::FullMem => vl,
            Self::HalfMem => vl / 2,
            Self::QuarterMem => vl / 4,
            Self::EighthMem => vl / 8,
            Self::Tuple1Scalar { elem_bytes } => elem_bytes as i32,
            Self::Tuple1Fixed { bytes } => bytes as i32,
            Self::Tuple2 { elem_bytes } => (elem_bytes as i32) * 2,
            Self::Tuple4 { elem_bytes } => (elem_bytes as i32) * 4,
            Self::Tuple8 { elem_bytes } => (elem_bytes as i32) * 8,
            Self::Mem128 => 16,
            Self::Movddup => match width {
                VecWidth::V128 => 8,
                VecWidth::V256 => 32,
                VecWidth::V512 => 64,
            },
        }
    }
}

/// SIB index scale factor (`1`, `2`, `4`, or `8`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum Scale {
    S1 = 0,
    S2 = 1,
    S4 = 2,
    S8 = 3,
}

impl Scale {
    #[inline]
    pub const fn from_bytes(bytes: u8) -> Option<Self> {
        match bytes {
            1 => Some(Self::S1),
            2 => Some(Self::S2),
            4 => Some(Self::S4),
            8 => Some(Self::S8),
            _ => None,
        }
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }
}

/// Optional x86-64 segment override prefix (`FS:` for Linux TLS, `GS:` for Win64 TEB).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Segment {
    Fs = 0x64,
    Gs = 0x65,
}

/// Function-local label identifier for branches, jump tables, and constant pools.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct LabelId(pub u32);

/// External / object symbol handle mirroring `wz_obj::ObjSymbolId(u32)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SymRef(pub u32);

/// Relocation intent for a symbol-addressed memory or call operand.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SymReloc {
    /// Direct PC-relative reference (`[rip + sym + addend]`).
    PcRel,
    /// GOT slot load (`[rip + sym@GOTPCREL]`).
    GotPcRel,
    /// Direct function call / tail-jump target.
    Call,
    /// TLS General-Dynamic / Initial-Exec / Local-Exec / Darwin TLV.
    TlsIe,
    TlsLe,
    TlsTlv,
    /// Win64 PE/COFF section-relative 32-bit offset (`IMAGE_REL_AMD64_SECREL`).
    CoffSecRel,
}

/// x86-64 effective memory operand.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Mem {
    /// `[base + disp]` (optional segment override).
    Base {
        base: Gpr,
        disp: i32,
        seg: Option<Segment>,
    },
    /// `[base + index * scale + disp]` (`index` MUST NOT be `Gpr::Rsp`).
    BaseIndex {
        base: Gpr,
        index: Gpr,
        scale: Scale,
        disp: i32,
        seg: Option<Segment>,
    },
    /// `[index * scale + disp32]` (no base register).
    IndexDisp {
        index: Gpr,
        scale: Scale,
        disp: i32,
        seg: Option<Segment>,
    },
    /// `[rip + label]` (function-local constant pool / jump table / continuation).
    RipLabel {
        label: LabelId,
        addend: i32,
    },
    /// `[rip + sym + addend]` (emits an object relocation adjusted for trailing immediates).
    RipSym {
        sym: SymRef,
        reloc: SymReloc,
        addend: i64,
    },
}

impl Mem {
    #[inline]
    pub const fn base(base: Gpr, disp: i32) -> Self {
        Self::Base {
            base,
            disp,
            seg: None,
        }
    }

    #[inline]
    pub const fn base_index(base: Gpr, index: Gpr, scale: Scale, disp: i32) -> Self {
        Self::BaseIndex {
            base,
            index,
            scale,
            disp,
            seg: None,
        }
    }

    #[inline]
    pub const fn rip_label(label: LabelId) -> Self {
        Self::RipLabel { label, addend: 0 }
    }

    #[inline]
    pub const fn rip_sym(sym: SymRef, reloc: SymReloc, addend: i64) -> Self {
        Self::RipSym { sym, reloc, addend }
    }
}

/// Register-or-memory operand for general-purpose instructions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum GprRm {
    Reg(Gpr),
    Mem(Mem),
}

/// Register-or-memory operand for vector instructions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VecRm {
    Reg(VecReg),
    Mem(Mem),
}

/// x86-64 condition codes (`0x0..=0xF` matching `Jcc`/`CMOVcc`/`SETcc` low nibble).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Cc {
    /// Overflow (`OF == 1`).
    O = 0x0,
    /// Not overflow (`OF == 0`).
    No = 0x1,
    /// Below / Carry (`CF == 1`).
    B = 0x2,
    /// Above or equal / Not carry (`CF == 0`).
    Ae = 0x3,
    /// Equal / Zero (`ZF == 1`).
    E = 0x4,
    /// Not equal / Not zero (`ZF == 0`).
    Ne = 0x5,
    /// Below or equal (`CF == 1 || ZF == 1`).
    Be = 0x6,
    /// Above (`CF == 0 && ZF == 0`).
    A = 0x7,
    /// Sign (`SF == 1`).
    S = 0x8,
    /// Not sign (`SF == 0`).
    Ns = 0x9,
    /// Parity / Parity even (`PF == 1`, unordered FP).
    P = 0xA,
    /// Not parity (`PF == 0`, ordered FP).
    Np = 0xB,
    /// Signed less (`SF != OF`).
    L = 0xC,
    /// Signed greater or equal (`SF == OF`).
    Ge = 0xD,
    /// Signed less or equal (`ZF == 1 || SF != OF`).
    Le = 0xE,
    /// Signed greater (`ZF == 0 && SF == OF`).
    G = 0xF,
}

impl Cc {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::O => Self::No,
            Self::No => Self::O,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::P => Self::Np,
            Self::Np => Self::P,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }
}

impl fmt::Display for Gpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        f.write_str(NAMES[self.enc() as usize])
    }
}
