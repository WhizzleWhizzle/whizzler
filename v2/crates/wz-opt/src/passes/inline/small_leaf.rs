//! Leaves whose instruction count overstates the code they become.

use wz_ir::Function;

const MAX_INSTS: usize = 64;
const MAX_WORK: usize = 36;

/// The inline threshold that admits any small leaf.
pub(super) const THRESHOLD: u32 = 4 * MAX_WORK as u32;

/// Whether a leaf of `insts` instructions does little work besides naming constants, which fold
/// into the instructions using them.
pub(super) fn is_small(leaf: &Function, insts: usize) -> bool {
    insts <= MAX_INSTS && super::count_cost_insts(leaf, false, None).0 <= MAX_WORK
}

#[cfg(test)]
#[path = "small_leaf_tests.rs"]
mod tests;
