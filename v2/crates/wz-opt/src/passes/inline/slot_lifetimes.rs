//! Bounds the stack slots of an inlined body to the call they came from.

use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, Opcode, ParamKind, SlotId, StackSlot, TypeId,
    ValueFlags, ValueId,
};

use super::insert_at_block_top;

/// Slots of an inlined callee that no marker of its own bounds. In the callee they lived for one
/// call, so in the caller they live from the entry of the inlined body to its exits.
pub(super) struct CallScopedSlots(Vec<SlotId>);

impl CallScopedSlots {
    /// The unmarked, accessed slots of `callee` as `slot_map` names them in the caller.
    pub(super) fn of(callee: &Function, slot_map: &[SlotId]) -> Self {
        let mut accessed = vec![false; callee.slots.len()];
        let mut marked = vec![false; callee.slots.len()];
        for bb in 0..callee.blocks.len() {
            for iid in callee.block_insts(BlockId::from_usize(bb)) {
                let inst = &callee.insts[iid.index()];
                let seen = match inst.op {
                    Opcode::AddrOfSlot => &mut accessed,
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => &mut marked,
                    _ => continue,
                };
                if let Some(&slot) = callee.inst_raw_operands(inst).first() {
                    seen[slot as usize] = true;
                }
            }
        }
        let bounded = slot_map.iter().enumerate().filter(|&(slot, _)| {
            accessed[slot] && !marked[slot] && !callee.slots[slot].scalable
        });
        Self(bounded.map(|(_, &mapped)| mapped).collect())
    }

    /// Makes a slot for every by-value parameter of `callee`, which receives a private copy.
    pub(super) fn add_by_value_params(
        &mut self,
        caller: &mut Function,
        callee: &Function,
    ) -> Vec<Option<SlotId>> {
        let mut slot_of = |idx: usize| {
            let ParamKind::ByVal { size, align } = callee.sig.param_attrs.get(idx)?.kind else {
                return None;
            };
            let slot = StackSlot { size, align, addr_taken: true, name: None, scalable: false };
            let slot = caller.create_slot(slot);
            self.0.push(slot);
            Some(slot)
        };
        (0..callee.params.len()).map(&mut slot_of).collect()
    }

    /// Starts every slot at the end of `bb`.
    pub(super) fn start(&self, caller: &mut Function, bb: BlockId) {
        for &slot in &self.0 {
            let inst = marker(caller, Opcode::LifetimeStart, slot);
            caller.append_inst(bb, inst);
        }
    }

    /// Ends every slot at the end of `bb`, which has no terminator yet.
    pub(super) fn end(&self, caller: &mut Function, bb: BlockId) {
        for &slot in &self.0 {
            let inst = marker(caller, Opcode::LifetimeEnd, slot);
            caller.append_inst(bb, inst);
        }
    }

    /// Ends every slot at the head of `bb`.
    pub(super) fn end_at_top(&self, caller: &mut Function, bb: BlockId) {
        for &slot in &self.0 {
            let inst = marker(caller, Opcode::LifetimeEnd, slot);
            insert_at_block_top(caller, bb, inst);
        }
    }
}

fn marker(caller: &mut Function, op: Opcode, slot: SlotId) -> Inst {
    let (ops_start, ops_len) = caller.push_operands(&[slot.raw()]);
    Inst { op, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux: 0 }
}

/// Copies a by-value argument into a slot of its own at the end of `bb` and returns its address.
/// The slot must have started.
pub(super) fn copy_by_value(
    caller: &mut Function,
    bb: BlockId,
    slot: SlotId,
    source: ValueId,
    len_ty: TypeId,
) -> ValueId {
    let (size, align) = (caller.slots[slot.index()].size, caller.slots[slot.index()].align);
    let (ops_start, ops_len) = caller.push_operands(&[slot.raw()]);
    let addr = append_value(caller, bb, Opcode::AddrOfSlot, TypeId::PTR, ops_start, ops_len);
    let constant = caller.aux_consts.len() as u32;
    caller.aux_consts.push(ConstData::Int(u128::from(size)));
    let len = append_value(caller, bb, Opcode::ConstInt, len_ty, constant, 0);
    let (ops_start, ops_len) =
        caller.push_operands(&[addr.raw(), source.raw(), len.raw(), align]);
    caller.append_inst(
        bb,
        Inst {
            op: Opcode::Memcpy,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    addr
}

fn append_value(
    caller: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    ops_start: u32,
    ops_len: u16,
) -> ValueId {
    let result = caller.alloc_value(caller.insts.len() as u32, ty, ValueFlags::NONE);
    let inst = Inst { op, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0 };
    caller.values[result.index()].def = caller.append_inst(bb, inst).raw();
    result
}
