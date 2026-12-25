//! Target register environment (`MachineEnv`, spec 05 §1.2).

use crate::error::RegallocError;
use crate::types::{PReg, PRegSet, RegClass};

/// Per-class register pools.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassRegs {
    /// Allocatable caller-saved registers, in preference order (probed first).
    pub preferred_caller_saved: Vec<PReg>,
    /// Allocatable callee-saved registers, in preference order (a newly dirtied one
    /// costs a prologue/epilogue save, reported via `clobbered_callee_saved`).
    pub non_preferred_callee_saved: Vec<PReg>,
    /// Non-allocatable scratch registers usable by the allocator for parallel-move
    /// cycle breaking and memory-to-memory moves (e.g. ARM64 `x16`/`x17`). The allocator
    /// only uses them transiently inside one edit group; they never hold a value across
    /// an instruction.
    pub scratch: Vec<PReg>,
}

/// Target register environment supplied by each backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineEnv {
    /// Register pools, indexed by [`RegClass::index`].
    pub classes: [ClassRegs; RegClass::COUNT],
    /// Unallocatable registers (e.g. `sp`, `x18`, `x29`, `rsp`). Informational: any
    /// register not listed in a pool is never allocated.
    pub reserved: PRegSet,
    /// Physical register aliasing: each entry `(p, set)` declares that `p` overlaps every
    /// register in `set` (the relation is made symmetric internally). Registers not
    /// mentioned alias only themselves. ARM64 leaves this empty.
    pub aliases: Vec<(PReg, PRegSet)>,
    /// Spill size in bytes per class.
    pub spill_size: [u32; RegClass::COUNT],
    /// Spill alignment in bytes per class.
    pub spill_align: [u32; RegClass::COUNT],
    /// Final spill-area size is rounded up to this alignment.
    pub stack_align: u32,
}

impl MachineEnv {
    /// Default spill sizes (`Gpr64` 8, `Vec128` 16, `Vec256` 32, `Vec512` 64, `Predicate` 8).
    pub const DEFAULT_SPILL_SIZE: [u32; RegClass::COUNT] = [8, 16, 32, 64, 8];
    /// Default spill alignments (equal to sizes).
    pub const DEFAULT_SPILL_ALIGN: [u32; RegClass::COUNT] = [8, 16, 32, 64, 8];

    /// Creates an environment with empty pools and the default spill layout, taking
    /// the stack alignment from `target`.
    pub fn new(target: &wz_target::TargetSpec) -> Self {
        let mut env = Self::empty();
        env.stack_align = target.stack_alignment() as u32;
        env
    }

    /// Creates an environment with empty pools, default spill layout and 16-byte stack alignment.
    pub fn empty() -> Self {
        Self {
            classes: Default::default(),
            reserved: PRegSet::empty(),
            aliases: Vec::new(),
            spill_size: Self::DEFAULT_SPILL_SIZE,
            spill_align: Self::DEFAULT_SPILL_ALIGN,
            stack_align: 16,
        }
    }

    /// Pools of `class`.
    pub fn class(&self, class: RegClass) -> &ClassRegs {
        &self.classes[class.index()]
    }

    /// `alias_mask(p)`: every register overlapping `p` (always includes `p`).
    pub fn alias_mask(&self, p: PReg) -> PRegSet {
        let mut s = PRegSet::empty().with(p);
        for (a, set) in &self.aliases {
            if *a == p {
                s = s.union(*set);
            } else if set.contains(p) {
                s.insert(*a);
            }
        }
        s
    }

    /// The set of allocatable registers of `class`.
    pub fn allocatable(&self, class: RegClass) -> PRegSet {
        let c = self.class(class);
        PRegSet::from_slice(&c.preferred_caller_saved)
            .union(PRegSet::from_slice(&c.non_preferred_callee_saved))
    }

    /// The set of all allocatable callee-saved registers (all classes).
    pub fn callee_saved(&self) -> PRegSet {
        self.classes
            .iter()
            .fold(PRegSet::empty(), |acc, c| acc.union(PRegSet::from_slice(&c.non_preferred_callee_saved)))
    }

    /// Checks internal consistency: valid IDs, disjoint pools, scratch/reserved registers
    /// not allocatable, power-of-two spill alignments.
    pub fn validate(&self) -> Result<(), RegallocError> {
        let mut seen = PRegSet::empty();
        for class in RegClass::ALL {
            let c = self.class(class);
            for &r in c
                .preferred_caller_saved
                .iter()
                .chain(&c.non_preferred_callee_saved)
                .chain(&c.scratch)
            {
                if !r.is_valid() {
                    return Err(RegallocError::invalid_env(format!("invalid register id {r} in {class:?}")));
                }
                if seen.contains(r) {
                    return Err(RegallocError::invalid_env(format!("register {r} listed twice")));
                }
                if self.reserved.contains(r) {
                    return Err(RegallocError::invalid_env(format!("reserved register {r} listed in a pool")));
                }
                seen.insert(r);
            }
            let size = self.spill_size[class.index()];
            let align = self.spill_align[class.index()];
            if size == 0 || !align.is_power_of_two() {
                return Err(RegallocError::invalid_env(format!("bad spill layout for {class:?}")));
            }
        }
        if !self.stack_align.is_power_of_two() {
            return Err(RegallocError::invalid_env("stack alignment must be a power of two".into()));
        }
        Ok(())
    }
}

/// Precomputed per-register facts for the full allocator.
#[derive(Clone, Debug)]
pub(crate) struct EnvInfo {
    pub class_of: Vec<Option<RegClass>>,
    pub callee_saved: PRegSet,
    pub allocatable: [PRegSet; RegClass::COUNT],
    pub scratch: [Vec<PReg>; RegClass::COUNT],
    /// Alias lists (including the register itself), indexed by `PReg`.
    pub aliases: Vec<Vec<PReg>>,
    pub alias_masks: Vec<PRegSet>,
    /// `true` iff any register aliases another register (false on ARM64, true on x86-64).
    pub has_aliases: bool,
    pub caller: [Vec<PReg>; RegClass::COUNT],
    pub callee: [Vec<PReg>; RegClass::COUNT],
}

impl EnvInfo {
    pub fn new(env: &MachineEnv) -> Self {
        let mut class_of = vec![None; PReg::NUM];
        let mut allocatable = [PRegSet::empty(); RegClass::COUNT];
        let mut scratch: [Vec<PReg>; RegClass::COUNT] = Default::default();
        let mut caller: [Vec<PReg>; RegClass::COUNT] = Default::default();
        let mut callee: [Vec<PReg>; RegClass::COUNT] = Default::default();
        for class in RegClass::ALL {
            let c = env.class(class);
            for &r in c.preferred_caller_saved.iter().chain(&c.non_preferred_callee_saved) {
                class_of[r.index()] = Some(class);
            }
            allocatable[class.index()] = env.allocatable(class);
            scratch[class.index()] = c.scratch.clone();
            caller[class.index()] = c.preferred_caller_saved.clone();
            callee[class.index()] = c.non_preferred_callee_saved.clone();
        }
        let mut alias_masks = Vec::with_capacity(PReg::NUM);
        let mut aliases = Vec::with_capacity(PReg::NUM);
        let mut has_aliases = false;
        for i in 0..PReg::NUM {
            let p = PReg(i as u8);
            let m = env.alias_mask(p);
            if m != PRegSet::empty().with(p) {
                has_aliases = true;
            }
            aliases.push(m.iter().collect());
            alias_masks.push(m);
        }
        Self {
            class_of,
            callee_saved: env.callee_saved(),
            allocatable,
            scratch,
            aliases,
            alias_masks,
            has_aliases,
            caller,
            callee,
        }
    }
}
