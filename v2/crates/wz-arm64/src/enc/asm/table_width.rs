//! Jump tables with entries no wider than their targets need.
//!
//! [`Assembler::jump_table`] writes a dispatch that reads 32-bit byte offsets. Most tables reach only a
//! few hundred instructions, so their entries fit one or two bytes when they count instructions.
//! The dispatch has the same length either way: the shift moves from the load to the addition.

use super::{Assembler, Item, Label};

/// How a table stores the distance from itself to each target. Later variants reach further.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TableWidth {
    /// Instructions, forwards only, in one byte.
    ForwardByte,
    /// Instructions in one signed byte.
    Byte,
    /// Instructions in two signed bytes.
    Half,
    /// Bytes in four signed bytes.
    #[default]
    Word,
}

/// `ldrsw t2, [t1, index, lsl #2]`, `add t1, t1, t2` and `br t1` without their registers.
const LOAD_WORD: u32 = 0xb8a0_7800;
const ADD: u32 = 0x8b00_0000;
const BR: u32 = 0xd61f_0000;
const ADD_INSTS: u32 = ADD | 2 << 10;

impl TableWidth {
    const fn bytes(self) -> usize {
        match self {
            Self::ForwardByte | Self::Byte => 1,
            Self::Half => 2,
            Self::Word => 4,
        }
    }

    /// The bytes that `entries` take, up to the next instruction.
    pub(super) const fn table_len(self, entries: usize) -> usize {
        (self.bytes() * entries).next_multiple_of(4)
    }

    const fn load(self) -> u32 {
        match self {
            Self::ForwardByte => 0x3860_6800,
            Self::Byte => 0x38a0_6800,
            Self::Half => 0x78a0_7800,
            Self::Word => LOAD_WORD,
        }
    }

    fn fits(self, distance: i64) -> bool {
        let insts = distance / 4;
        match self {
            Self::ForwardByte => u8::try_from(insts).is_ok(),
            Self::Byte => i8::try_from(insts).is_ok(),
            Self::Half => i16::try_from(insts).is_ok(),
            Self::Word => true,
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::ForwardByte => Self::Byte,
            Self::Byte => Self::Half,
            Self::Half | Self::Word => Self::Word,
        }
    }

    /// Makes the dispatch at the end of `code` read entries of this width.
    pub(super) fn patch_dispatch(self, code: &mut [u8]) {
        if self == Self::Word {
            return;
        }
        let start = code.len() - 12;
        for (at, from, to) in [(start, LOAD_WORD, self.load()), (start + 4, ADD, ADD_INSTS)] {
            let word = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
            code[at..at + 4].copy_from_slice(&(word ^ from ^ to).to_le_bytes());
        }
    }

    /// Appends the entries for targets at `distances` from the table.
    pub(super) fn write(self, code: &mut Vec<u8>, distances: impl Iterator<Item = i64>) {
        let start = code.len();
        for distance in distances {
            match self {
                Self::ForwardByte | Self::Byte => code.push((distance / 4) as u8),
                Self::Half => code.extend_from_slice(&((distance / 4) as i16).to_le_bytes()),
                Self::Word => code.extend_from_slice(&(distance as i32).to_le_bytes()),
            }
        }
        code.resize(start + (code.len() - start).next_multiple_of(4), 0);
    }
}

/// Whether `items` end with the dispatch that [`Assembler::jump_table`] writes before a table.
///
/// A label inside it means that another table's dispatch jumps here, so its loads must stay as they are.
fn ends_with_dispatch(items: &[Item], base: Label) -> bool {
    let [
        ..,
        Item::PcRel { target, .. },
        Item::Word(load),
        Item::Word(add),
        Item::Word(br),
        Item::Bind(table),
    ] = items
    else {
        return false;
    };
    let (table_reg, offset) = (load >> 5 & 31, load & 31);
    *target == base
        && *table == base
        && load & 0xffe0_fc00 == LOAD_WORD
        && *add == ADD | offset << 16 | table_reg << 5 | table_reg
        && *br == BR | table_reg << 5
}

impl Assembler {
    /// Gives every table the narrowest entries, for [`Self::widen_tables`] to correct.
    pub(super) fn narrow_tables(&mut self) {
        for at in 0..self.items.len() {
            if let Item::JumpTable { base, .. } = self.items[at]
                && ends_with_dispatch(&self.items[..at], base)
                && let Item::JumpTable { width, .. } = &mut self.items[at]
            {
                *width = TableWidth::ForwardByte;
            }
        }
    }

    /// Widens tables whose entries don't reach their targets. Returns whether any did not.
    pub(super) fn widen_tables(&mut self, label_offs: &[Option<u32>]) -> bool {
        let mut widened = false;
        for item in &mut self.items {
            let Item::JumpTable { base, targets, width } = item else { continue };
            let offset = |label: &Label| i64::from(label_offs[label.index() as usize].unwrap());
            let start = offset(base);
            while !targets.iter().all(|target| width.fits(offset(target) - start)) {
                *width = width.next();
                widened = true;
            }
        }
        widened
    }
}

#[cfg(test)]
#[path = "table_width_tests.rs"]
mod tests;
