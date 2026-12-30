use super::super::*;

const MAX_OFFSETS: usize = 64;

/// The stack slots each block writes to or hands to a call, which is all it takes to tell most
/// slots apart from a `Vec` that a loop fills.
pub(super) struct SlotTouches {
    stored: Vec<Vec<SlotId>>,
    passed: Vec<Vec<SlotId>>,
}

impl SlotTouches {
    pub(super) fn of(func: &Function) -> Self {
        let mut touches = Self {
            stored: vec![Vec::new(); func.blocks.len()],
            passed: vec![Vec::new(); func.blocks.len()],
        };
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let (list, pointer) = match inst.op {
                    Opcode::Store => (&mut touches.stored[bi], func.inst_raw_operands(&inst).first()),
                    Opcode::Call | Opcode::Invoke => {
                        (&mut touches.passed[bi], call_arg_slice(func, &inst).first())
                    }
                    _ => continue,
                };
                if let Some(slot) = pointer.and_then(|&raw| slot_behind(func, ValueId::new(raw))) {
                    list.push(slot);
                }
            }
        }
        touches
    }

    /// The slots of a `Vec`'s size that a store in one of `blocks` writes to, ascending.
    pub(super) fn vecs_stored_in(&self, func: &Function, blocks: &[BlockId]) -> Vec<SlotId> {
        vec_slots(func, &self.stored, blocks)
    }

    /// The slots of a `Vec`'s size that a call in one of `blocks` takes first, ascending.
    pub(super) fn vecs_passed_in(&self, func: &Function, blocks: &[BlockId]) -> Vec<SlotId> {
        vec_slots(func, &self.passed, blocks)
    }
}

fn vec_slots(func: &Function, lists: &[Vec<SlotId>], blocks: &[BlockId]) -> Vec<SlotId> {
    let mut slots: Vec<SlotId> = blocks
        .iter()
        .flat_map(|block| &lists[block.index()])
        .copied()
        .filter(|slot| {
            let shape = &func.slots[slot.index()];
            !shape.scalable && shape.size == 24 && shape.align >= 8
        })
        .collect();
    slots.sort_unstable_by_key(|slot| slot.raw());
    slots.dedup();
    slots
}

/// The slot `pointer` was offset from, if it comes straight from one.
fn slot_behind(func: &Function, mut pointer: ValueId) -> Option<SlotId> {
    for _ in 0..MAX_OFFSETS {
        let meta = func.value_meta(pointer)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let base = *func.inst_raw_operands(inst).first()?;
        match inst.op {
            Opcode::AddrOfSlot => return Some(SlotId::new(base)),
            Opcode::PtrOffset => pointer = ValueId::new(base),
            _ => return None,
        }
    }
    None
}
