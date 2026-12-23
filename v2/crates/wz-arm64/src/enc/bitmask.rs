//! Logical (bitmask) immediates: the `N:immr:imms` encoding.
//!
//! A value is encodable iff it is a replication of an element of width
//! `e ∈ {2, 4, 8, 16, 32, 64}` whose bits are a single (cyclically)
//! contiguous run of ones, and it is neither all-zeros nor all-ones.

use super::regs::Size;

/// A validated `N:immr:imms` logical immediate.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BitmaskImm {
    n: u8,
    immr: u8,
    imms: u8,
}

impl BitmaskImm {
    /// Encodes `value` for an operation of width `size`; `None` if not
    /// representable. For [`Size::W`] the upper 32 bits of `value` must be
    /// zero.
    pub fn new(value: u64, size: Size) -> Option<BitmaskImm> {
        let (n, immr, imms) = encode_bitmask(value, size)?;
        Some(BitmaskImm { n, immr, imms })
    }

    /// Builds from raw fields, validating that they decode for `size`.
    pub fn from_fields(n: u8, immr: u8, imms: u8, size: Size) -> Option<BitmaskImm> {
        decode_bitmask(n, immr, imms, size)?;
        Some(BitmaskImm { n, immr, imms })
    }

    /// The `N` bit.
    pub const fn n(self) -> u8 {
        self.n
    }

    /// The `immr` field.
    pub const fn immr(self) -> u8 {
        self.immr
    }

    /// The `imms` field.
    pub const fn imms(self) -> u8 {
        self.imms
    }

    /// The immediate value for an operation of width `size`.
    pub fn value(self, size: Size) -> u64 {
        decode_bitmask(self.n, self.immr, self.imms, size).unwrap_or(0)
    }
}

const fn ones(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// Encodes a bitmask immediate, returning `(N, immr, imms)`.
pub fn encode_bitmask(value: u64, size: Size) -> Option<(u8, u8, u8)> {
    let value = match size {
        Size::X => value,
        Size::W => {
            if value >> 32 != 0 {
                return None;
            }
            value | (value << 32)
        }
    };
    if value == 0 || value == u64::MAX {
        return None;
    }
    // Smallest period.
    let mut e: u32 = 64;
    while e > 2 {
        let half = e / 2;
        let mask = ones(half);
        if (value & mask) != ((value >> half) & mask) {
            break;
        }
        e = half;
    }
    let mask = ones(e);
    let elt = value & mask;
    // Locate the start `p` of the ones run within the element.
    let p = if elt & 1 == 0 {
        let tz = elt.trailing_zeros();
        let run = elt >> tz;
        if run & (run + 1) != 0 {
            return None;
        }
        tz
    } else {
        let inv = !elt & mask;
        let tz = inv.trailing_zeros();
        let run = inv >> tz;
        if run & (run + 1) != 0 {
            return None;
        }
        tz + inv.count_ones()
    };
    let s = elt.count_ones();
    let immr = (e - p) % e;
    let n = u8::from(e == 64);
    let imms = ((!(2 * e - 1)) & 0x3f) | (s - 1);
    Some((n, immr as u8, imms as u8))
}

/// Decodes `(N, immr, imms)` into the immediate for an operation of width
/// `size` (`DecodeBitMasks` with `immediate = TRUE`). Returns `None` for
/// reserved encodings.
pub fn decode_bitmask(n: u8, immr: u8, imms: u8, size: Size) -> Option<u64> {
    if n > 1 || immr > 63 || imms > 63 {
        return None;
    }
    if size == Size::W && n != 0 {
        return None;
    }
    let combined = (u32::from(n) << 6) | (u32::from(!imms) & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = u32::from(imms) & levels;
    if s == levels {
        return None;
    }
    let r = u32::from(immr) & levels;
    let esize = 1u32 << len;
    let welem = ones(s + 1);
    let emask = ones(esize);
    let elem = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut out = 0u64;
    let mut i = 0;
    while i < 64 {
        out |= elem << i;
        i += esize;
    }
    Some(match size {
        Size::X => out,
        Size::W => out & 0xffff_ffff,
    })
}
