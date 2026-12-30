//! Membership tests of small constant sets that a range and one more value describe.
//!
//! `matches!(x, 12..=16 | 18)` reaches selection as a bit table: load the table, shift it, mask
//! the bit, check the bounds. Two compares need no table.
use super::int::OrBitmaskMatch;
use super::*;
use crate::enc::{CcmpRhs, CondCmpOp};

/// The set `first..=last` and the value `single`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RangeAndSingle {
    first: u16,
    last: u16,
    single: u64,
}

impl RangeAndSingle {
    /// The register field of `ccmp` holds values up to 31, taken from `x` or from `x - first`.
    const MAX_COMPARED: u64 = 31;

    /// Splits the set of `offset + position` for every set bit of `table`.
    fn new(offset: u64, table: u64) -> Option<Self> {
        let low = table.trailing_zeros();
        let low_len = (table.checked_shr(low)?).trailing_ones();
        let rest = table & !(run_of(low_len) << low);
        let high = rest.trailing_zeros();
        let high_len = rest.checked_shr(high)?.trailing_ones();
        if rest != run_of(high_len) << high {
            return None;
        }
        let ((start, len), single) = if high_len == 1 {
            ((low, low_len), high)
        } else if low_len == 1 {
            ((high, high_len), low)
        } else {
            return None;
        };
        let first = offset.checked_add(u64::from(start))?;
        let single = offset.checked_add(u64::from(single))?;
        let last = first.checked_add(u64::from(len) - 1)?;
        let is_encodable = last < 4096
            && (single <= Self::MAX_COMPARED
                || single > last && single - first <= Self::MAX_COMPARED);
        is_encodable.then_some(Self { first: first as u16, last: last as u16, single })
    }
}

const fn run_of(len: u32) -> u64 {
    if len == 0 { 0 } else { u64::MAX >> (64 - len) }
}

impl OrBitmaskMatch {
    /// Whether every value within the bounds is in the set, which leaves only the bounds check.
    pub(crate) fn is_full_span(&self) -> bool {
        self.mask_reg.is_none() && self.mask == self.bounds()
    }

    /// The table that [`Lower::emit_or_bitmask_flags`] needs in a register.
    pub(crate) fn table_constant(&self) -> Option<u64> {
        let needs_table =
            self.mask_reg.is_none() && !self.is_full_span() && self.range_and_single().is_none();
        needs_table.then(|| Lower::normalize_or_bitmask(self).2)
    }

    /// The set as one range and one value, when it has that form.
    pub(crate) fn range_and_single(&self) -> Option<RangeAndSingle> {
        if self.mask_reg.is_some() {
            return None;
        }
        RangeAndSingle::new(self.min_k, self.mask & self.bounds())
    }

    fn bounds(&self) -> u64 {
        u64::MAX >> (if self.exclusive_span { 64 } else { 63 } - self.span)
    }
}

impl Lower<'_> {
    /// Returns `(min_k, span, mask)` for a non-contiguous constant [`OrBitmaskMatch`],
    /// shifting `mask << min_k` so `min_k == 0` whenever the shifted span stays within
    /// `0..=63` without overflowing `u64` (eliminating `sub diff, x, #min_k`).
    pub(crate) fn normalize_or_bitmask(bm: &OrBitmaskMatch) -> (u64, u64, u64) {
        if bm.mask_reg.is_none()
            && bm.min_k > 0
            && bm.min_k < 64
            && bm.span < 64
            && let Some(shifted_span) = bm.min_k.checked_add(bm.span)
            && shifted_span <= 63
            && (bm.mask >> (64 - bm.min_k)) == 0
        {
            (0, shifted_span, bm.mask << bm.min_k)
        } else {
            (bm.min_k, bm.span, bm.mask)
        }
    }

    /// `t = x - first; cmp t, #last - first; ccmp x, #single, #0b0100 (Z=1), hi` -> `Cond::Eq`.
    pub(crate) fn emit_range_and_single(&mut self, x: VReg, size: Size, set: RangeAndSingle) -> Cond {
        let RangeAndSingle { first, last, single } = set;
        let from_first = if first == 0 {
            x
        } else {
            self.rr(
                |rd, rn| A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size,
                    rd,
                    rn,
                    imm12: first,
                    lsl12: false,
                },
                x,
            )
        };
        let (compared, value) = if single <= RangeAndSingle::MAX_COMPARED {
            (x, single)
        } else {
            (from_first, single - u64::from(first))
        };
        self.real(|o| A64Inst::cmp_imm(size, o.ug(from_first), last - first));
        self.real(|o| A64Inst::CondCompare {
            op: CondCmpOp::Ccmp,
            size,
            rn: o.ug(compared),
            rhs: CcmpRhs::Imm(value as u8),
            nzcv: 0b0100,
            cond: Cond::Hi,
        });
        Cond::Eq
    }
}

#[cfg(test)]
mod tests {
    use super::RangeAndSingle;

    fn split(offset: u64, values: &[u64]) -> Option<(u16, u16, u64)> {
        let table = values.iter().fold(0, |table, value| table | 1 << (value - offset));
        let set = RangeAndSingle::new(offset, table)?;
        Some((set.first, set.last, set.single))
    }

    #[test]
    fn a_range_with_a_value_on_either_side_splits() {
        assert_eq!(split(0, &[12, 13, 14, 15, 16, 18]), Some((12, 16, 18)));
        assert_eq!(split(3, &[3, 40, 41, 42]), Some((40, 42, 3)));
        assert_eq!(split(97, &[97, 98, 122]), Some((97, 98, 122)));
        assert_eq!(split(0, &[0, 63]), None);
        assert_eq!(split(4000, &[4000, 4001, 4003]), Some((4000, 4001, 4003)));
    }

    #[test]
    fn sets_of_other_shapes_do_not_split() {
        assert_eq!(split(0, &[1, 2, 5, 6]), None);
        assert_eq!(split(0, &[1, 3, 5]), None);
        assert_eq!(split(0, &[4, 5, 6]), None);
        assert_eq!(split(0, &(0..64).collect::<Vec<_>>()), None);
    }

    #[test]
    fn values_that_no_immediate_holds_do_not_split() {
        assert_eq!(split(97, &[97, 98, 129]), None);
        assert_eq!(split(90, &[90, 97, 98]), None);
        assert_eq!(split(4090, &[4094, 4095, 4096, 4099]), None);
    }
}
