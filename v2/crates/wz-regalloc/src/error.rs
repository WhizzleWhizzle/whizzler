//! Allocation and verification errors.

use core::fmt;

use crate::types::{Block, Inst, InstPoint, Loc, RegClass, VReg};

/// Error returned by [`crate::allocate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegallocError {
    /// The `MachineEnv` is inconsistent.
    InvalidEnv(String),
    /// The `MachineFunc` violates an input precondition (RPO order, critical edges,
    /// SSA form, operand shape, ...).
    InvalidInput {
        /// Offending block, if known.
        block: Option<Block>,
        /// Offending instruction, if known.
        inst: Option<Inst>,
        /// Human-readable description.
        message: String,
    },
    /// An instruction needs more simultaneously-live registers of `class` than exist.
    OutOfRegisters {
        /// The instruction.
        inst: Inst,
        /// The exhausted class.
        class: RegClass,
    },
    /// The post-allocation verifier rejected the result (allocator bug).
    Verify(Box<RegallocVerifyError>),
    /// An internal invariant failed (allocator bug).
    Internal(String),
}

impl RegallocError {
    pub(crate) fn invalid_env(msg: String) -> Self {
        RegallocError::InvalidEnv(msg)
    }

    pub(crate) fn input(block: Option<Block>, inst: Option<Inst>, message: impl Into<String>) -> Self {
        RegallocError::InvalidInput {
            block,
            inst,
            message: message.into(),
        }
    }
}

impl fmt::Display for RegallocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegallocError::InvalidEnv(m) => write!(f, "invalid machine env: {m}"),
            RegallocError::InvalidInput { block, inst, message } => {
                write!(f, "invalid regalloc input")?;
                if let Some(b) = block {
                    write!(f, " at block {}", b.0)?;
                }
                if let Some(i) = inst {
                    write!(f, " at inst {}", i.0)?;
                }
                write!(f, ": {message}")
            }
            RegallocError::OutOfRegisters { inst, class } => {
                write!(f, "instruction {} needs more {class:?} registers than available", inst.0)
            }
            RegallocError::Verify(e) => write!(f, "{e}"),
            RegallocError::Internal(m) => write!(f, "internal regalloc error: {m}"),
        }
    }
}

impl std::error::Error for RegallocError {}

impl From<RegallocVerifyError> for RegallocError {
    fn from(e: RegallocVerifyError) -> Self {
        RegallocError::Verify(Box::new(e))
    }
}

/// Category of a verifier failure (spec 05 §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyErrorKind {
    /// Output tables have the wrong shape (operand count, unsorted edits, bad slot index).
    MalformedOutput,
    /// A spill slot descriptor is misaligned, mis-sized, or exceeds the frame.
    BadSpillSlot,
    /// A `Use` read a location that does not hold the expected value (§4.1).
    UseMismatch,
    /// A `Use` read a register clobbered by a `CallClobberSet` (§4.2).
    CallClobbered,
    /// A `Use` read a spill slot whose bytes were overwritten by an overlapping slot (§4.5).
    SpillSlotOverlap,
    /// An `EarlyClobber` def shares (or aliases) a register with a `Use` (§4.2).
    EarlyClobber,
    /// A `Fixed(p)` operand was not assigned `p` (§4.3).
    FixedConstraint,
    /// A `Tied(k)` def was not assigned the same register as input `k` (§4.3).
    TiedConstraint,
    /// An operand was assigned a register outside its class's allocatable set, or two
    /// defs of one instruction overlap.
    BadRegister,
    /// A live-in value is not in its declared entry location along some edge (§4.4).
    BlockBoundary,
    /// The declared block-entry locations do not match the block's live-in set (§4.4).
    EntryDeclMismatch,
    /// A `Remat` edit does not match the value's `RematKind`.
    RematMismatch,
    /// A callee-saved register is written but missing from `clobbered_callee_saved`.
    CalleeSavedNotReported,
}

/// Structured verifier failure: offending block, program point, expected vs actual value,
/// physical location, and a textual trace of the offending block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegallocVerifyError {
    /// Failure category.
    pub kind: VerifyErrorKind,
    /// Offending block.
    pub block: Option<Block>,
    /// Offending program point.
    pub point: Option<InstPoint>,
    /// Value expected in `location`.
    pub expected: Option<VReg>,
    /// Value actually found in `location` (`None` = undefined / clobbered).
    pub found: Option<VReg>,
    /// Physical location involved.
    pub location: Option<Loc>,
    /// Short description.
    pub message: String,
    /// Dump of the offending block (instructions, allocations, edits).
    pub trace: String,
}

impl fmt::Display for RegallocVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "regalloc verifier: {:?}: {}", self.kind, self.message)?;
        if let Some(b) = self.block {
            write!(f, " [block {}]", b.0)?;
        }
        if let Some(p) = self.point {
            write!(f, " [{p}]")?;
        }
        if let Some(l) = self.location {
            write!(f, " [loc {l}]")?;
        }
        if self.expected.is_some() || self.found.is_some() {
            let show = |v: Option<VReg>| v.map_or_else(|| "undef".to_string(), |v| v.to_string());
            write!(f, " expected {} found {}", show(self.expected), show(self.found))?;
        }
        if !self.trace.is_empty() {
            write!(f, "\n{}", self.trace)?;
        }
        Ok(())
    }
}

impl std::error::Error for RegallocVerifyError {}
