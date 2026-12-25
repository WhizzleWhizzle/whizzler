//! Compact 16-bit SSA type system (`TypeId`) supporting scalars, pointers,
//! EH tokens, fixed-width SIMD vectors (`V128`/`V256`/`V512`), and value pairs.

use core::fmt;

/// Fixed SIMD vector width tiers supported natively by `wz-ir`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum VecWidth {
    /// 128-bit vector (16 bytes: NEON / SSE2).
    V128 = 1,
    /// 256-bit vector (32 bytes: AVX2).
    V256 = 2,
    /// 512-bit vector (64 bytes: AVX-512).
    V512 = 3,
}

impl VecWidth {
    /// Returns the vector width in bytes (`16`, `32`, or `64`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::V128 => 16,
            Self::V256 => 32,
            Self::V512 => 64,
        }
    }

    /// Returns the vector width in bits (`128`, `256`, or `512`).
    #[inline]
    pub const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    /// Returns the lowercase textual prefix (`v128`, `v256`, `v512`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V128 => "v128",
            Self::V256 => "v256",
            Self::V512 => "v512",
        }
    }

    /// Decodes a `VecWidth` from its compact tag.
    #[inline]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::V128),
            2 => Some(Self::V256),
            3 => Some(Self::V512),
            _ => None,
        }
    }
}

impl fmt::Display for VecWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed lane element for fixed-width SIMD vectors.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum LaneType {
    /// 8-bit integer lane.
    I8 = 0,
    /// 16-bit integer lane.
    I16 = 1,
    /// 32-bit integer lane.
    I32 = 2,
    /// 64-bit integer lane.
    I64 = 3,
    /// IEEE-754 binary16 floating-point lane.
    F16 = 4,
    /// IEEE-754 binary32 floating-point lane.
    F32 = 5,
    /// IEEE-754 binary64 floating-point lane.
    F64 = 6,
}

impl LaneType {
    /// All 7 supported SIMD lane types in canonical order.
    pub const ALL: [Self; 7] = [
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F16,
        Self::F32,
        Self::F64,
    ];

    /// Returns the lane size in bytes (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::I8 => 1,
            Self::I16 | Self::F16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }

    /// Returns the lane size in bits (`8`, `16`, `32`, or `64`).
    #[inline]
    pub const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    /// Returns `true` if this lane is an integer lane.
    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` if this lane is a floating-point lane.
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// Converts this lane type to the matching scalar [`TypeId`].
    #[inline]
    pub const fn scalar_type(self) -> TypeId {
        match self {
            Self::I8 => TypeId::I8,
            Self::I16 => TypeId::I16,
            Self::I32 => TypeId::I32,
            Self::I64 => TypeId::I64,
            Self::F16 => TypeId::F16,
            Self::F32 => TypeId::F32,
            Self::F64 => TypeId::F64,
        }
    }

    /// Returns the integer lane type having the exact same bit width as `self`
    /// (used for vector comparison masks).
    #[inline]
    pub const fn mask_lane(self) -> Self {
        match self {
            Self::I8 => Self::I8,
            Self::I16 | Self::F16 => Self::I16,
            Self::I32 | Self::F32 => Self::I32,
            Self::I64 | Self::F64 => Self::I64,
        }
    }

    /// Returns the canonical lowercase type name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Decodes a `LaneType` from its 0..=6 tag.
    #[inline]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::I8),
            1 => Some(Self::I16),
            2 => Some(Self::I32),
            3 => Some(Self::I64),
            4 => Some(Self::F16),
            5 => Some(Self::F32),
            6 => Some(Self::F64),
            _ => None,
        }
    }
}

impl fmt::Display for LaneType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact 16-bit SSA type descriptor stored directly inside 8-byte [`crate::ValueMeta`].
///
/// Encoding layout:
/// - `0..=12`: scalar, void, pointer, and EH token primitives.
/// - `16..=22`: `V128(LaneType)`
/// - `24..=30`: `V256(LaneType)`
/// - `32..=38`: `V512(LaneType)`
/// - `0x4000 | (count << 8) | elem`: homogeneous 3- or 4-element tuple `(elem, ...)` for
///   AAPCS64 HFA/HVA direct multi-value call results (`count` in `3..=4`).
/// - `0x8000 | (first << 6) | second`: 2-element value pair `(first, second)` for
///   overflow/carry/cmpxchg/landingpad/pair-call results.
/// - `0xFFFF`: [`TypeId::INVALID`].
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TypeId(pub u16);

const MULTI_FLAG: u16 = 0x4000;
const PAIR_FLAG: u16 = 0x8000;

impl TypeId {
    /// Sentinel value representing an invalid or missing type.
    pub const INVALID: Self = Self(u16::MAX);

    /// Void (zero-value result).
    pub const VOID: Self = Self(0);
    /// 1-bit boolean integer.
    pub const I1: Self = Self(1);
    /// 8-bit two's-complement integer.
    pub const I8: Self = Self(2);
    /// 16-bit two's-complement integer.
    pub const I16: Self = Self(3);
    /// 32-bit two's-complement integer.
    pub const I32: Self = Self(4);
    /// 64-bit two's-complement integer.
    pub const I64: Self = Self(5);
    /// 128-bit two's-complement integer.
    pub const I128: Self = Self(6);
    /// IEEE-754 binary16 float.
    pub const F16: Self = Self(7);
    /// IEEE-754 binary32 float.
    pub const F32: Self = Self(8);
    /// IEEE-754 binary64 float.
    pub const F64: Self = Self(9);
    /// IEEE-754 binary128 float.
    pub const F128: Self = Self(10);
    /// Opaque target pointer (`64`-bit on AArch64 and x86-64).
    pub const PTR: Self = Self(11);
    /// Structured exception-handling funclet / catch-switch token.
    pub const TOKEN: Self = Self(12);

    /// `v128<i8>` (16 × i8).
    pub const V128_I8: Self = Self::vec(VecWidth::V128, LaneType::I8);
    /// `v128<i16>` (8 × i16).
    pub const V128_I16: Self = Self::vec(VecWidth::V128, LaneType::I16);
    /// `v128<i32>` (4 × i32).
    pub const V128_I32: Self = Self::vec(VecWidth::V128, LaneType::I32);
    /// `v128<i64>` (2 × i64).
    pub const V128_I64: Self = Self::vec(VecWidth::V128, LaneType::I64);
    /// `v128<f16>` (8 × f16).
    pub const V128_F16: Self = Self::vec(VecWidth::V128, LaneType::F16);
    /// `v128<f32>` (4 × f32).
    pub const V128_F32: Self = Self::vec(VecWidth::V128, LaneType::F32);
    /// `v128<f64>` (2 × f64).
    pub const V128_F64: Self = Self::vec(VecWidth::V128, LaneType::F64);

    /// `v256<i8>` (32 × i8).
    pub const V256_I8: Self = Self::vec(VecWidth::V256, LaneType::I8);
    /// `v256<i16>` (16 × i16).
    pub const V256_I16: Self = Self::vec(VecWidth::V256, LaneType::I16);
    /// `v256<i32>` (8 × i32).
    pub const V256_I32: Self = Self::vec(VecWidth::V256, LaneType::I32);
    /// `v256<i64>` (4 × i64).
    pub const V256_I64: Self = Self::vec(VecWidth::V256, LaneType::I64);
    /// `v256<f16>` (16 × f16).
    pub const V256_F16: Self = Self::vec(VecWidth::V256, LaneType::F16);
    /// `v256<f32>` (8 × f32).
    pub const V256_F32: Self = Self::vec(VecWidth::V256, LaneType::F32);
    /// `v256<f64>` (4 × f64).
    pub const V256_F64: Self = Self::vec(VecWidth::V256, LaneType::F64);

    /// `v512<i8>` (64 × i8).
    pub const V512_I8: Self = Self::vec(VecWidth::V512, LaneType::I8);
    /// `v512<i16>` (32 × i16).
    pub const V512_I16: Self = Self::vec(VecWidth::V512, LaneType::I16);
    /// `v512<i32>` (16 × i32).
    pub const V512_I32: Self = Self::vec(VecWidth::V512, LaneType::I32);
    /// `v512<i64>` (8 × i64).
    pub const V512_I64: Self = Self::vec(VecWidth::V512, LaneType::I64);
    /// `v512<f16>` (32 × f16).
    pub const V512_F16: Self = Self::vec(VecWidth::V512, LaneType::F16);
    /// `v512<f32>` (16 × f32).
    pub const V512_F32: Self = Self::vec(VecWidth::V512, LaneType::F32);
    /// `v512<f64>` (8 × f64).
    pub const V512_F64: Self = Self::vec(VecWidth::V512, LaneType::F64);

    /// Constructs a fixed-width SIMD vector `TypeId`.
    #[inline]
    pub const fn vec(width: VecWidth, lane: LaneType) -> Self {
        let base = match width {
            VecWidth::V128 => 16u16,
            VecWidth::V256 => 24u16,
            VecWidth::V512 => 32u16,
        };
        Self(base + lane as u16)
    }

    /// Constructs a 2-element pair type `(first, second)` if both elements are valid
    /// non-void, non-token, non-pair types.
    #[inline]
    pub const fn pair(first: Self, second: Self) -> Option<Self> {
        if first.is_pair_element_valid() && second.is_pair_element_valid() {
            Some(Self(
                PAIR_FLAG | ((first.0 & 0x3F) << 6) | (second.0 & 0x3F),
            ))
        } else {
            None
        }
    }

    /// Constructs a homogeneous 3- or 4-element tuple type `(elem, ...)` for
    /// multi-register direct returns (e.g. ARM64 AAPCS64 HFA/HVA `CGRect` / `[f64; 4]`).
    #[inline]
    pub const fn multi(elem: Self, count: u8) -> Option<Self> {
        if (count == 3 || count == 4) && elem.is_pair_element_valid() {
            Some(Self(MULTI_FLAG | ((count as u16) << 8) | (elem.0 & 0x3F)))
        } else {
            None
        }
    }

    /// Returns the raw `u16` encoding.
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Decodes a `TypeId` from a raw `u16`, returning `None` if invalid.
    #[inline]
    pub const fn from_raw(raw: u16) -> Option<Self> {
        let ty = Self(raw);
        if ty.is_valid() { Some(ty) } else { None }
    }

    #[inline]
    const fn is_single_non_void_non_token(self) -> bool {
        (self.0 >= 1 && self.0 <= 11)
            || (self.0 >= 16 && self.0 <= 22)
            || (self.0 >= 24 && self.0 <= 30)
            || (self.0 >= 32 && self.0 <= 38)
    }

    #[inline]
    const fn is_pair_element_valid(self) -> bool {
        self.is_single_non_void_non_token()
    }

    /// Returns `true` if this `TypeId` has a well-defined encoding (not `INVALID` or reserved).
    #[inline]
    pub const fn is_valid(self) -> bool {
        if self.0 == u16::MAX {
            return false;
        }
        if (self.0 & PAIR_FLAG) != 0 {
            if (self.0 & 0x7000) != 0 {
                return false;
            }
            let first = Self((self.0 >> 6) & 0x3F);
            let second = Self(self.0 & 0x3F);
            first.is_pair_element_valid() && second.is_pair_element_valid()
        } else if (self.0 & MULTI_FLAG) != 0 {
            if (self.0 & 0x30C0) != 0 {
                return false;
            }
            let count = (self.0 >> 8) & 0xF;
            let elem = Self(self.0 & 0x3F);
            (count == 3 || count == 4) && elem.is_pair_element_valid()
        } else {
            self.0 <= 12 || self.is_single_non_void_non_token()
        }
    }

    /// Returns `true` for [`Self::VOID`].
    #[inline]
    pub const fn is_void(self) -> bool {
        self.0 == Self::VOID.0
    }

    /// Returns `true` for scalar integers `I1`..`I128`.
    #[inline]
    pub const fn is_int(self) -> bool {
        self.0 >= Self::I1.0 && self.0 <= Self::I128.0
    }

    /// Returns `true` for scalar IEEE-754 floats `F16`..`F128`.
    #[inline]
    pub const fn is_float(self) -> bool {
        self.0 >= Self::F16.0 && self.0 <= Self::F128.0
    }

    /// Returns `true` for [`Self::PTR`].
    #[inline]
    pub const fn is_ptr(self) -> bool {
        self.0 == Self::PTR.0
    }

    /// Returns `true` for [`Self::TOKEN`].
    #[inline]
    pub const fn is_token(self) -> bool {
        self.0 == Self::TOKEN.0
    }

    /// Returns `true` for fixed SIMD vector types (`V128`/`V256`/`V512`).
    #[inline]
    pub const fn is_vec(self) -> bool {
        self.vec_info().is_some()
    }

    /// Returns `true` for integer SIMD vector types (`V*(I8|I16|I32|I64)`).
    #[inline]
    pub const fn is_int_vec(self) -> bool {
        match self.vec_info() {
            Some((_, lane, _)) => lane.is_int(),
            None => false,
        }
    }

    /// Returns `true` for floating-point SIMD vector types (`V*(F16|F32|F64)`).
    #[inline]
    pub const fn is_float_vec(self) -> bool {
        match self.vec_info() {
            Some((_, lane, _)) => lane.is_float(),
            None => false,
        }
    }

    /// Returns `true` for scalar integer OR integer vector types.
    #[inline]
    pub const fn is_int_or_int_vec(self) -> bool {
        self.is_int() || self.is_int_vec()
    }

    /// Returns `true` for scalar float OR float vector types.
    #[inline]
    pub const fn is_float_or_float_vec(self) -> bool {
        self.is_float() || self.is_float_vec()
    }

    /// Returns `true` for 2-element pair types.
    #[inline]
    pub const fn is_pair(self) -> bool {
        (self.0 & PAIR_FLAG) != 0 && self.is_valid()
    }

    /// Returns `true` for 3- or 4-element homogeneous multi-return tuple types.
    #[inline]
    pub const fn is_multi(self) -> bool {
        (self.0 & (PAIR_FLAG | MULTI_FLAG)) == MULTI_FLAG && self.is_valid()
    }

    /// Returns `true` for a valid value-carrying non-void, non-token, non-pair loadable/storable type.
    #[inline]
    pub const fn is_memory_type(self) -> bool {
        self.is_single_non_void_non_token()
    }

    /// Returns `true` if this type is eligible for atomic operations (`I8`..`I128`, `Ptr`).
    #[inline]
    pub const fn is_atomic_type(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128 | Self::PTR
        )
    }

    /// Extracts `(width, lane, lane_count)` if this is a vector type.
    #[inline]
    pub const fn vec_info(self) -> Option<(VecWidth, LaneType, u8)> {
        if self.0 >= 16 && self.0 <= 22 {
            let Some(lane) = LaneType::from_tag((self.0 - 16) as u8) else {
                return None;
            };
            let lanes = (VecWidth::V128.bytes() / lane.bytes()) as u8;
            Some((VecWidth::V128, lane, lanes))
        } else if self.0 >= 24 && self.0 <= 30 {
            let Some(lane) = LaneType::from_tag((self.0 - 24) as u8) else {
                return None;
            };
            let lanes = (VecWidth::V256.bytes() / lane.bytes()) as u8;
            Some((VecWidth::V256, lane, lanes))
        } else if self.0 >= 32 && self.0 <= 38 {
            let Some(lane) = LaneType::from_tag((self.0 - 32) as u8) else {
                return None;
            };
            let lanes = (VecWidth::V512.bytes() / lane.bytes()) as u8;
            Some((VecWidth::V512, lane, lanes))
        } else {
            None
        }
    }

    /// Extracts `(first, second)` if this is a pair type.
    #[inline]
    pub const fn pair_elements(self) -> Option<(Self, Self)> {
        if self.is_pair() {
            let first = Self((self.0 >> 6) & 0x3F);
            let second = Self(self.0 & 0x3F);
            Some((first, second))
        } else {
            None
        }
    }

    /// Extracts `(elem, count)` (`count` in `3..=4`) if this is a homogeneous multi-return type.
    #[inline]
    pub const fn multi_elements(self) -> Option<(Self, u8)> {
        if self.is_multi() {
            let count = ((self.0 >> 8) & 0xF) as u8;
            let elem = Self(self.0 & 0x3F);
            Some((elem, count))
        } else {
            None
        }
    }

    /// Returns the vector mask type for vector comparisons (same vector width, integer lane of equal bit width).
    #[inline]
    pub const fn vec_mask_type(self) -> Option<Self> {
        match self.vec_info() {
            Some((width, lane, _)) => Some(Self::vec(width, lane.mask_lane())),
            None => None,
        }
    }

    /// Returns the bit width of a scalar integer (`1`, `8`, `16`, `32`, `64`, or `128`).
    #[inline]
    pub const fn int_bits(self) -> Option<u8> {
        match self {
            Self::I1 => Some(1),
            Self::I8 => Some(8),
            Self::I16 => Some(16),
            Self::I32 => Some(32),
            Self::I64 => Some(64),
            Self::I128 => Some(128),
            _ => None,
        }
    }

    /// Returns the bit width of a scalar float (`16`, `32`, `64`, or `128`).
    #[inline]
    pub const fn float_bits(self) -> Option<u8> {
        match self {
            Self::F16 => Some(16),
            Self::F32 => Some(32),
            Self::F64 => Some(64),
            Self::F128 => Some(128),
            _ => None,
        }
    }

    /// Returns the exact bit width for single-value types (using `ptr_bits` for `Ptr`).
    #[inline]
    pub const fn bit_width(self, ptr_bits: u32) -> Option<u32> {
        match self {
            Self::I1 => Some(1),
            Self::I8 => Some(8),
            Self::I16 | Self::F16 => Some(16),
            Self::I32 | Self::F32 => Some(32),
            Self::I64 | Self::F64 => Some(64),
            Self::I128 | Self::F128 => Some(128),
            Self::PTR => Some(ptr_bits),
            _ => match self.vec_info() {
                Some((w, _, _)) => Some(w.bits()),
                None => None,
            },
        }
    }

    /// Returns the byte storage size in memory (`I1` occupies 1 byte).
    #[inline]
    pub const fn byte_size(self, ptr_bytes: u32) -> Option<u32> {
        match self {
            Self::I1 | Self::I8 => Some(1),
            Self::I16 | Self::F16 => Some(2),
            Self::I32 | Self::F32 => Some(4),
            Self::I64 | Self::F64 => Some(8),
            Self::I128 | Self::F128 => Some(16),
            Self::PTR => Some(ptr_bytes),
            _ => match self.vec_info() {
                Some((w, _, _)) => Some(w.bytes()),
                None => None,
            },
        }
    }
}

impl Default for TypeId {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl fmt::Debug for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TypeId({self})")
    }
}

impl fmt::Display for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::VOID => f.write_str("void"),
            Self::I1 => f.write_str("i1"),
            Self::I8 => f.write_str("i8"),
            Self::I16 => f.write_str("i16"),
            Self::I32 => f.write_str("i32"),
            Self::I64 => f.write_str("i64"),
            Self::I128 => f.write_str("i128"),
            Self::F16 => f.write_str("f16"),
            Self::F32 => f.write_str("f32"),
            Self::F64 => f.write_str("f64"),
            Self::F128 => f.write_str("f128"),
            Self::PTR => f.write_str("ptr"),
            Self::TOKEN => f.write_str("token"),
            other => {
                if let Some((w, lane, _)) = other.vec_info() {
                    write!(f, "{w}<{lane}>")
                } else if let Some((a, b)) = other.pair_elements() {
                    write!(f, "({a}, {b})")
                } else if let Some((elem, count)) = other.multi_elements() {
                    f.write_str("(")?;
                    for i in 0..count {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "{elem}")?;
                    }
                    f.write_str(")")
                } else {
                    write!(f, "<invalid-ty:{:#x}>", other.0)
                }
            }
        }
    }
}

const _: () = assert!(core::mem::size_of::<TypeId>() == 2);
