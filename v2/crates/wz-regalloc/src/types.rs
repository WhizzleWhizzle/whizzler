//! Core register, class, operand and program-point types (spec 05 §1.1, §1.3).

use core::fmt;

/// A virtual (SSA) register. Each `VReg` has exactly one static definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

impl VReg {
    /// Returns the dense index of this virtual register.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Target-defined compact physical register ID (`0..=127`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PReg(pub u8);

impl PReg {
    /// Number of addressable physical register IDs.
    pub const NUM: usize = 128;
    /// Highest valid physical register ID.
    pub const MAX_INDEX: u8 = 127;
    /// Sentinel used in [`crate::AllocOutput`] for operands that carry no register
    /// (`Operand::CallClobberSet`).
    pub const INVALID: PReg = PReg(u8::MAX);

    /// Returns the dense index of this physical register.
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns `true` if this is an addressable register (not [`PReg::INVALID`]).
    pub const fn is_valid(self) -> bool {
        self.0 <= Self::MAX_INDEX
    }
}

impl fmt::Display for PReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "p{}", self.0)
        } else {
            f.write_str("p<none>")
        }
    }
}

/// Register class of a virtual register / physical register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum RegClass {
    /// 64-bit integer GPR (sub-widths `w0`/`eax` share the 64-bit register).
    Gpr64 = 0,
    /// 128-bit SIMD/FP (ARM64 `v0..v31`; x86-64 `xmm0..xmm31`).
    Vec128 = 1,
    /// 256-bit SIMD (x86-64 `ymm0..ymm31`).
    Vec256 = 2,
    /// 512-bit SIMD (x86-64 `zmm0..zmm31`).
    Vec512 = 3,
    /// Opmask / predicate register (x86-64 `k0..k7`; future SVE `p0..p15`).
    Predicate = 4,
}

impl RegClass {
    /// Number of register classes.
    pub const COUNT: usize = 5;
    /// All register classes in index order.
    pub const ALL: [RegClass; RegClass::COUNT] = [
        RegClass::Gpr64,
        RegClass::Vec128,
        RegClass::Vec256,
        RegClass::Vec512,
        RegClass::Predicate,
    ];

    /// Returns the dense index of this class.
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// A spill slot index into [`crate::SpillSlotTable::slots`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpillSlot(pub u32);

impl SpillSlot {
    /// Returns the dense index of this slot.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for SpillSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ss{}", self.0)
    }
}

/// A machine basic block ID. Blocks are numbered in reverse post-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block(pub u32);

impl Block {
    /// Returns the dense index of this block.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A machine instruction ID. Instructions are numbered densely across the whole
/// function in block (RPO) order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Inst(pub u32);

impl Inst {
    /// Returns the dense index of this instruction.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Contiguous half-open range of instructions `[start, end)` belonging to one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstRange {
    /// First instruction of the block.
    pub start: Inst,
    /// One past the last instruction of the block.
    pub end: Inst,
}

impl InstRange {
    /// Creates `[start, end)`.
    pub const fn new(start: u32, end: u32) -> Self {
        Self {
            start: Inst(start),
            end: Inst(end),
        }
    }

    /// Number of instructions in the range.
    pub const fn len(self) -> usize {
        (self.end.0 - self.start.0) as usize
    }

    /// Returns `true` if the range is empty.
    pub const fn is_empty(self) -> bool {
        self.end.0 <= self.start.0
    }

    /// Returns the last instruction (the block terminator). Must not be called on an empty range.
    pub const fn last(self) -> Inst {
        Inst(self.end.0 - 1)
    }

    /// Iterates the instructions in order.
    pub fn iter(self) -> impl DoubleEndedIterator<Item = Inst> + ExactSizeIterator {
        (self.start.0..self.end.0).map(Inst)
    }
}

/// A program point. Instruction `i` occupies `UsePt(i) = 2i` and `DefPt(i) = 2i + 1`.
///
/// For edits, a point at `UsePt(i)` means "immediately before instruction `i`" and a
/// point at `DefPt(i)` means "immediately after instruction `i`".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstPoint(pub u32);

impl InstPoint {
    /// `UsePt(i) = 2i`: normal inputs are read; `EarlyClobber` outputs begin interfering.
    pub const fn use_pt(inst: Inst) -> Self {
        InstPoint(inst.0 * 2)
    }

    /// `DefPt(i) = 2i + 1`: normal outputs are defined; call clobbers take effect.
    pub const fn def_pt(inst: Inst) -> Self {
        InstPoint(inst.0 * 2 + 1)
    }

    /// The instruction this point belongs to.
    pub const fn inst(self) -> Inst {
        Inst(self.0 / 2)
    }

    /// Returns `true` for a `UsePt`.
    pub const fn is_use(self) -> bool {
        self.0 & 1 == 0
    }

    /// Returns `true` for a `DefPt`.
    pub const fn is_def(self) -> bool {
        self.0 & 1 == 1
    }
}

impl fmt::Display for InstPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.is_use() { "use" } else { "def" };
        write!(f, "i{}.{}", self.0 / 2, kind)
    }
}

/// A set of physical registers (`0..=127`), stored inline (no heap).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PRegSet {
    bits: [u64; 2],
}

impl PRegSet {
    /// The empty set.
    pub const fn empty() -> Self {
        Self { bits: [0; 2] }
    }

    /// Builds a set from a slice of registers.
    pub const fn from_slice(regs: &[PReg]) -> Self {
        let mut s = Self::empty();
        let mut i = 0;
        while i < regs.len() {
            s = s.with(regs[i]);
            i += 1;
        }
        s
    }

    /// Returns a copy with `reg` added.
    pub const fn with(mut self, reg: PReg) -> Self {
        if reg.is_valid() {
            self.bits[(reg.0 >> 6) as usize] |= 1u64 << (reg.0 & 63);
        }
        self
    }

    /// Adds `reg`.
    pub fn insert(&mut self, reg: PReg) {
        *self = self.with(reg);
    }

    /// Removes `reg`.
    pub fn remove(&mut self, reg: PReg) {
        if reg.is_valid() {
            self.bits[(reg.0 >> 6) as usize] &= !(1u64 << (reg.0 & 63));
        }
    }

    /// Returns `true` if `reg` is in the set.
    pub const fn contains(&self, reg: PReg) -> bool {
        reg.is_valid() && (self.bits[(reg.0 >> 6) as usize] >> (reg.0 & 63)) & 1 == 1
    }

    /// Set union.
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: [self.bits[0] | other.bits[0], self.bits[1] | other.bits[1]],
        }
    }

    /// Set intersection.
    pub const fn intersection(self, other: Self) -> Self {
        Self {
            bits: [self.bits[0] & other.bits[0], self.bits[1] & other.bits[1]],
        }
    }

    /// Set difference `self \ other`.
    pub const fn difference(self, other: Self) -> Self {
        Self {
            bits: [self.bits[0] & !other.bits[0], self.bits[1] & !other.bits[1]],
        }
    }

    /// Returns `true` if the sets share any register.
    pub const fn intersects(&self, other: &Self) -> bool {
        (self.bits[0] & other.bits[0]) | (self.bits[1] & other.bits[1]) != 0
    }

    /// Returns `true` if the set is empty.
    pub const fn is_empty(&self) -> bool {
        self.bits[0] | self.bits[1] == 0
    }

    /// Number of registers in the set.
    pub const fn len(&self) -> usize {
        (self.bits[0].count_ones() + self.bits[1].count_ones()) as usize
    }

    /// Iterates registers in ascending order.
    #[inline(always)]
    pub fn iter(&self) -> PRegSetIter {
        PRegSetIter { bits: self.bits }
    }
}

impl FromIterator<PReg> for PRegSet {
    fn from_iter<T: IntoIterator<Item = PReg>>(iter: T) -> Self {
        let mut s = PRegSet::empty();
        for r in iter {
            s.insert(r);
        }
        s
    }
}

/// Ascending iterator over a [`PRegSet`].
#[derive(Clone, Debug)]
pub struct PRegSetIter {
    bits: [u64; 2],
}

impl Iterator for PRegSetIter {
    type Item = PReg;

    #[inline(always)]
    fn next(&mut self) -> Option<PReg> {
        if self.bits[0] != 0 {
            let b = self.bits[0].trailing_zeros();
            self.bits[0] &= self.bits[0] - 1;
            Some(PReg(b as u8))
        } else if self.bits[1] != 0 {
            let b = self.bits[1].trailing_zeros();
            self.bits[1] &= self.bits[1] - 1;
            Some(PReg((64 + b) as u8))
        } else {
            None
        }
    }
}

/// Operand register constraint (spec 05 §1.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// Any allocatable `PReg` in the `VReg`'s `RegClass`.
    AnyReg,
    /// Must be assigned this exact physical register.
    Fixed(PReg),
    /// Output operand MUST receive the identical `PReg` as input operand `idx`.
    Tied(usize),
}

/// A machine instruction operand (spec 05 §1.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    /// Read at `UsePt(i)`.
    Use(VReg, Constraint),
    /// Written at `DefPt(i)`.
    Def(VReg, Constraint),
    /// Def whose live range starts at `UsePt(i)`, forbidding sharing a `PReg` with
    /// ANY `Use` operand of instruction `i`.
    EarlyClobber(VReg, Constraint),
    /// Explicit set of physical registers clobbered across instruction `i`
    /// (calls, inline asm with `clobber_abi`, target-specific implicit kills).
    CallClobberSet(PRegSet),
}

impl Operand {
    /// The virtual register of a `Use`/`Def`/`EarlyClobber` operand.
    pub const fn vreg(&self) -> Option<VReg> {
        match *self {
            Operand::Use(v, _) | Operand::Def(v, _) | Operand::EarlyClobber(v, _) => Some(v),
            Operand::CallClobberSet(_) => None,
        }
    }

    /// The constraint of a `Use`/`Def`/`EarlyClobber` operand.
    pub const fn constraint(&self) -> Option<Constraint> {
        match *self {
            Operand::Use(_, c) | Operand::Def(_, c) | Operand::EarlyClobber(_, c) => Some(c),
            Operand::CallClobberSet(_) => None,
        }
    }

    /// Returns `true` for `Def` and `EarlyClobber`.
    pub const fn is_def(&self) -> bool {
        matches!(self, Operand::Def(..) | Operand::EarlyClobber(..))
    }

    /// Returns `true` for `Use`.
    pub const fn is_use(&self) -> bool {
        matches!(self, Operand::Use(..))
    }
}

/// How a value can be recomputed instead of reloaded (spec 05 §1.4).
///
/// The "no rematerialization" case of the spec is expressed as `Option::<RematKind>::None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RematKind {
    /// Integer constant.
    ConstInt(u64),
    /// `f32` constant (bit pattern).
    ConstF32(u32),
    /// `f64` constant (bit pattern).
    ConstF64(u64),
    /// 128-bit vector constant with every byte equal to the payload byte (`movi.16b` / `movi.2d #0`).
    ConstVecByte(u8),
    /// Address of a frame stack slot (target-defined index).
    StackSlotAddr(u32),
    /// Address of a global symbol (target-defined index).
    GlobalAddr(u32),
}

/// The location of a value at some program point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Loc {
    /// In a physical register.
    Reg(PReg),
    /// In a spill slot.
    Stack(SpillSlot),
    /// Not materialized; re-created with a `Remat` edit before its next register use.
    Remat,
}

impl fmt::Display for Loc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Loc::Reg(r) => write!(f, "{r}"),
            Loc::Stack(s) => write!(f, "{s}"),
            Loc::Remat => f.write_str("remat"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preg_set_basic_ops() {
        let mut s = PRegSet::empty();
        assert!(s.is_empty());
        s.insert(PReg(0));
        s.insert(PReg(63));
        s.insert(PReg(64));
        s.insert(PReg(127));
        s.insert(PReg::INVALID);
        assert_eq!(s.len(), 4);
        assert!(s.contains(PReg(64)) && !s.contains(PReg(65)) && !s.contains(PReg::INVALID));
        let v: Vec<_> = s.iter().collect();
        assert_eq!(v, vec![PReg(0), PReg(63), PReg(64), PReg(127)]);
        s.remove(PReg(63));
        assert!(!s.contains(PReg(63)));
        let t = PRegSet::from_slice(&[PReg(0), PReg(5)]);
        assert!(s.intersects(&t));
        assert_eq!(s.intersection(t).len(), 1);
        assert_eq!(t.difference(s).iter().collect::<Vec<_>>(), vec![PReg(5)]);
    }

    #[test]
    fn program_points() {
        assert_eq!(InstPoint::use_pt(Inst(3)), InstPoint(6));
        assert_eq!(InstPoint::def_pt(Inst(3)), InstPoint(7));
        assert_eq!(InstPoint(7).inst(), Inst(3));
        assert!(InstPoint(6).is_use() && InstPoint(7).is_def());
    }
}
