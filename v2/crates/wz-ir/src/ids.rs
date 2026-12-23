//! Dense `#[repr(transparent)]` arena handle types and alignment descriptors.

use core::fmt;

macro_rules! define_u32_handle {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
        pub struct $name(pub u32);

        impl $name {
            /// Sentinel value representing an invalid or absent handle.
            pub const INVALID: Self = Self(u32::MAX);

            /// Constructs a handle from a raw `u32` index.
            #[inline]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            /// Constructs a handle from a `usize` index.
            ///
            /// Panics in debug builds if `idx >= u32::MAX as usize`.
            #[inline]
            pub const fn from_usize(idx: usize) -> Self {
                debug_assert!(idx < u32::MAX as usize);
                Self(idx as u32)
            }

            /// Returns the raw `u32` representation.
            #[inline]
            pub const fn raw(self) -> u32 {
                self.0
            }

            /// Returns the handle as a `usize` slice index.
            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }

            /// Returns `true` if this handle is not [`Self::INVALID`].
            #[inline]
            pub const fn is_valid(self) -> bool {
                self.0 != u32::MAX
            }

            /// Returns `true` if this handle is [`Self::INVALID`].
            #[inline]
            pub const fn is_invalid(self) -> bool {
                self.0 == u32::MAX
            }
        }

        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                if self.is_invalid() {
                    write!(f, concat!($prefix, "<invalid>"))
                } else {
                    write!(f, concat!($prefix, "{}"), self.0)
                }
            }
        }
    };
}

define_u32_handle!(
    /// Dense handle referencing a basic block within a [`crate::Function`].
    BlockId,
    "bb"
);

define_u32_handle!(
    /// Dense handle referencing an instruction within a [`crate::Function`].
    InstId,
    "i"
);

define_u32_handle!(
    /// Dense handle referencing an SSA value (parameter or instruction result) within a [`crate::Function`].
    ValueId,
    "%v"
);

define_u32_handle!(
    /// Dense handle referencing a stack allocation slot within a [`crate::Function`].
    SlotId,
    "%s"
);

define_u32_handle!(
    /// Dense handle referencing a defined or external function within a [`crate::Module`].
    FuncId,
    "f"
);

define_u32_handle!(
    /// Dense handle referencing a static data object / global within a [`crate::Module`].
    DataId,
    "d"
);

define_u32_handle!(
    /// Dense handle referencing an optional loop / cold / EH region within a [`crate::Function`].
    RegionId,
    "r"
);

/// Validated non-zero power-of-two byte alignment descriptor.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Align(u32);

impl Align {
    /// 1-byte alignment.
    pub const ONE: Self = Self(1);
    /// 2-byte alignment.
    pub const TWO: Self = Self(2);
    /// 4-byte alignment.
    pub const FOUR: Self = Self(4);
    /// 8-byte alignment.
    pub const EIGHT: Self = Self(8);
    /// 16-byte alignment.
    pub const SIXTEEN: Self = Self(16);

    /// Creates a validated alignment if `bytes` is a non-zero power of two.
    #[inline]
    pub const fn new(bytes: u32) -> Option<Self> {
        if bytes != 0 && bytes.is_power_of_two() {
            Some(Self(bytes))
        } else {
            None
        }
    }

    /// Creates an alignment from `1 << log2` if `log2 < 32`.
    #[inline]
    pub const fn from_log2(log2: u8) -> Option<Self> {
        if log2 < 32 {
            Some(Self(1u32 << log2))
        } else {
            None
        }
    }

    /// Returns the alignment implied by a byte offset (`0` yields `1 << 31`).
    #[inline]
    pub const fn from_offset(offset: u64) -> Self {
        if offset == 0 {
            Self(1u32 << 31)
        } else {
            let tz = offset.trailing_zeros();
            if tz >= 31 {
                Self(1u32 << 31)
            } else {
                Self(1u32 << tz)
            }
        }
    }

    /// Returns the alignment in bytes.
    #[inline]
    pub const fn bytes(self) -> u32 {
        self.0
    }

    /// Returns `log2(self.bytes())`.
    #[inline]
    pub const fn log2(self) -> u8 {
        self.0.trailing_zeros() as u8
    }

    /// Returns the smaller of two alignments.
    #[inline]
    pub const fn min(self, other: Self) -> Self {
        if self.0 <= other.0 { self } else { other }
    }

    /// Returns the larger of two alignments.
    #[inline]
    pub const fn max(self, other: Self) -> Self {
        if self.0 >= other.0 { self } else { other }
    }
}

impl Default for Align {
    #[inline]
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for Align {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

const _: () = {
    assert!(core::mem::size_of::<BlockId>() == 4);
    assert!(core::mem::size_of::<InstId>() == 4);
    assert!(core::mem::size_of::<ValueId>() == 4);
    assert!(core::mem::size_of::<SlotId>() == 4);
    assert!(core::mem::size_of::<FuncId>() == 4);
    assert!(core::mem::size_of::<DataId>() == 4);
    assert!(core::mem::size_of::<RegionId>() == 4);
    assert!(core::mem::size_of::<Align>() == 4);
};
