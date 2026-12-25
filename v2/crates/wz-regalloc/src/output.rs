//! Allocation result (`AllocOutput`, spec 05 §1.4).

use core::fmt;

use crate::types::{Block, Inst, InstPoint, Loc, PReg, PRegSet, RegClass, RematKind, SpillSlot, VReg};

/// An inserted data-movement edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Edit {
    /// Register-to-register copy.
    Move {
        /// Source register.
        from: PReg,
        /// Destination register.
        to: PReg,
        /// Width/class of the copy.
        class: RegClass,
    },
    /// Store a register to a spill slot.
    Spill {
        /// Source register.
        src: PReg,
        /// Destination slot.
        slot: SpillSlot,
        /// Width/class of the store.
        class: RegClass,
    },
    /// Load a spill slot into a register.
    Reload {
        /// Source slot.
        slot: SpillSlot,
        /// Destination register.
        dst: PReg,
        /// Width/class of the load.
        class: RegClass,
    },
    /// Recompute `vreg`'s value into `dst`.
    Remat {
        /// How to recompute it.
        kind: RematKind,
        /// Destination register.
        dst: PReg,
        /// Width/class of the value.
        class: RegClass,
        /// The value being rematerialized.
        vreg: VReg,
    },
}

impl Edit {
    /// The register written by this edit, if any.
    pub const fn written_reg(&self) -> Option<PReg> {
        match *self {
            Edit::Move { to, .. } => Some(to),
            Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => Some(dst),
            Edit::Spill { .. } => None,
        }
    }
}

impl fmt::Display for Edit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Edit::Move { from, to, .. } => write!(f, "move {to} <- {from}"),
            Edit::Spill { src, slot, .. } => write!(f, "spill {slot} <- {src}"),
            Edit::Reload { slot, dst, .. } => write!(f, "reload {dst} <- {slot}"),
            Edit::Remat { kind, dst, vreg, .. } => write!(f, "remat {dst} <- {kind:?} ({vreg})"),
        }
    }
}

/// Phase of an edit within one program point. Edits are executed in ascending
/// `(point, order)`; the phase occupies the high byte of `order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EditPhase {
    /// Edge moves into a single-predecessor block (at `UsePt` of its first instruction).
    EdgeIn = 0,
    /// Stores of phi destinations to their spill slots at the block head.
    PhiSpill = 1,
    /// Intra-block live-range transitions (moves / reloads / remats between fragments).
    Transition = 2,
    /// Copies into `Fixed` / tied input registers of the instruction.
    OperandCopy = 3,
    /// Edge moves out of a single-successor block (right before its jump).
    EdgeOut = 4,
    /// Copies out of `Fixed` def registers (at `DefPt`).
    DefCopy = 5,
    /// Stores of freshly defined values to their spill slots (at `DefPt`).
    DefSpill = 6,
}

/// An edit placed at a program point. Execution order is ascending `(point, order)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlacedEdit {
    /// `UsePt(i)` = before instruction `i`; `DefPt(i)` = after instruction `i`.
    pub point: InstPoint,
    /// Ordering key within the point: `(phase as u32) << 24 | sequence`.
    pub order: u32,
    /// The edit.
    pub edit: Edit,
}

impl PlacedEdit {
    /// Builds an order key.
    pub const fn order_key(phase: EditPhase, seq: u32) -> u32 {
        ((phase as u32) << 24) | (seq & 0x00FF_FFFF)
    }

    /// The phase encoded in `order`.
    pub fn phase(&self) -> EditPhase {
        match self.order >> 24 {
            0 => EditPhase::EdgeIn,
            1 => EditPhase::PhiSpill,
            2 => EditPhase::Transition,
            3 => EditPhase::OperandCopy,
            4 => EditPhase::EdgeOut,
            5 => EditPhase::DefCopy,
            _ => EditPhase::DefSpill,
        }
    }
}

/// One spill slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpillSlotDesc {
    /// Byte offset from the base of the spill area (non-negative, `align`-aligned).
    pub offset: i32,
    /// Size in bytes.
    pub size: u32,
    /// Alignment in bytes.
    pub align: u32,
    /// Class of the values stored here.
    pub class: RegClass,
}

/// Spill area layout.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpillSlotTable {
    /// Slots, indexed by [`SpillSlot`]. Distinct slots may share bytes when their
    /// lifetimes are disjoint.
    pub slots: Vec<SpillSlotDesc>,
    /// Total spill-area size, rounded up to the target stack alignment.
    pub frame_size: u32,
    /// Maximum alignment of any slot (1 if there are none).
    pub max_align: u32,
}

/// Allocation statistics (informational).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AllocStats {
    /// The zero-heap leaf fast path produced this result.
    pub fast_path: bool,
    /// Number of bundles after coalescing.
    pub bundles: u32,
    /// Number of evictions performed.
    pub evictions: u32,
    /// Number of live-range splits performed.
    pub splits: u32,
    /// Number of bundles spilled.
    pub spills: u32,
}

/// Result of register allocation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AllocOutput {
    /// `inst_op_start[i]..inst_op_start[i + 1]` indexes `allocs` for instruction `i`.
    pub inst_op_start: Vec<u32>,
    /// Physical register of every operand, in operand order ([`PReg::INVALID`] for
    /// `CallClobberSet`).
    pub allocs: Vec<PReg>,
    /// Inserted edits, sorted by `(point, order)`.
    pub edits: Vec<PlacedEdit>,
    /// Spill-slot layout.
    pub spill_slots: SpillSlotTable,
    /// Callee-saved registers written anywhere in the function.
    pub clobbered_callee_saved: PRegSet,
    /// `block_entry_start[b]..block_entry_start[b + 1]` indexes `block_entry_locs`.
    pub block_entry_start: Vec<u32>,
    /// Locations of every live-in value (including live phi destinations) at each
    /// block's entry, sorted by `(vreg, loc)`. A value may be listed twice: its primary
    /// location plus its spill slot, when the slot already holds the value (it was
    /// stored at the value's dominating definition).
    pub block_entry_locs: Vec<(VReg, Loc)>,
    /// Statistics.
    pub stats: AllocStats,
}

impl AllocOutput {
    /// Clears all tables while keeping their capacity (used by the zero-heap fast path).
    pub fn clear(&mut self) {
        self.inst_op_start.clear();
        self.allocs.clear();
        self.edits.clear();
        self.spill_slots.slots.clear();
        self.spill_slots.frame_size = 0;
        self.spill_slots.max_align = 1;
        self.clobbered_callee_saved = PRegSet::empty();
        self.block_entry_start.clear();
        self.block_entry_locs.clear();
        self.stats = AllocStats::default();
    }

    /// Operand registers of `inst`.
    pub fn inst_allocs(&self, inst: Inst) -> &[PReg] {
        let s = self.inst_op_start[inst.index()] as usize;
        let e = self.inst_op_start[inst.index() + 1] as usize;
        &self.allocs[s..e]
    }

    /// Edits placed at `point`, in execution order.
    #[inline]
    pub fn edits_at(&self, point: InstPoint) -> &[PlacedEdit] {
        if self.edits.is_empty() {
            return &[];
        }
        let s = self.edits.partition_point(|e| e.point < point);
        let e = s + self.edits[s..].partition_point(|e| e.point <= point);
        &self.edits[s..e]
    }

    /// Returns the starting cursor index for monotonically scanning edits from `point`.
    #[inline]
    pub fn edit_cursor_at(&self, point: InstPoint) -> usize {
        if self.edits.is_empty() {
            return 0;
        }
        self.edits.partition_point(|e| e.point < point)
    }

    /// Returns edits placed at `point` using a monotonically advancing `cursor`,
    /// advancing `*cursor` past the returned slice.
    #[inline]
    pub fn edits_from(&self, cursor: &mut usize, point: InstPoint) -> &[PlacedEdit] {
        let edits = &self.edits;
        let len = edits.len();
        let mut i = *cursor;
        while i < len && edits[i].point < point {
            i += 1;
        }
        let start = i;
        while i < len && edits[i].point == point {
            i += 1;
        }
        *cursor = i;
        &edits[start..i]
    }

    /// Returns edits placed at `point` using a monotonically advancing `cursor`,
    /// leaving `*cursor` positioned at the start of `point` so repeated queries at
    /// the same `point` are idempotent.
    #[inline]
    pub fn peek_edits_from(&self, cursor: &mut usize, point: InstPoint) -> &[PlacedEdit] {
        let edits = &self.edits;
        let len = edits.len();
        let mut i = *cursor;
        while i < len && edits[i].point < point {
            i += 1;
        }
        let start = i;
        while i < len && edits[i].point == point {
            i += 1;
        }
        *cursor = start;
        &edits[start..i]
    }

    /// Declared entry locations of `block`.
    pub fn entry_locs(&self, block: Block) -> &[(VReg, Loc)] {
        let s = self.block_entry_start[block.index()] as usize;
        let e = self.block_entry_start[block.index() + 1] as usize;
        &self.block_entry_locs[s..e]
    }
}
