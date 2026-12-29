//! Slots that begin a new lifetime in a block and have not shared their address since.

use rustc_hash::FxHashMap;
use wz_ir::{Function, InstId, Opcode, SlotId, ValueId};

use crate::analysis::alias::{BaseObj, EscapeAndOrigins};

/// The stretches of one block in which only addresses computed in the function itself reach a
/// slot. A slot whose address escapes in one round of a loop starts the next round as a new
/// object, so a pointer read back from memory cannot point into it before it escapes again.
pub(super) struct FreshSlots {
    unshared: Vec<(SlotId, u32, u32)>,
    position: FxHashMap<InstId, u32>,
}

impl FreshSlots {
    pub(super) fn in_block(
        func: &Function,
        insts: &[InstId],
        origins: &EscapeAndOrigins,
    ) -> Self {
        let mut unshared: Vec<(SlotId, u32, u32)> = Vec::new();
        for (at, &iid) in insts.iter().enumerate() {
            let at = at as u32;
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            let sharing = match inst.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let slot = SlotId::new(ops[0]);
                    close(&mut unshared, at, |s| s == slot);
                    if inst.op == Opcode::LifetimeStart {
                        unshared.push((slot, at, u32::MAX));
                    }
                    continue;
                }
                Opcode::Load | Opcode::PtrOffset => &ops[1..],
                Opcode::Store => &ops[1..2],
                _ => ops,
            };
            if unshared.iter().any(|&(_, _, end)| end == u32::MAX) {
                for &raw in sharing {
                    let shared = ValueId::new(raw).index();
                    close(&mut unshared, at, |s| origins.val_slots.contains(shared, s));
                }
            }
        }
        let position = if unshared.is_empty() {
            FxHashMap::default()
        } else {
            insts.iter().enumerate().map(|(at, &iid)| (iid, at as u32)).collect()
        };
        Self { unshared, position }
    }

    /// Whether a read at `read` through a pointer based on `from` cannot touch the slot `of`.
    pub(super) fn is_unreachable_from(
        &self,
        func: &Function,
        read: InstId,
        from: BaseObj,
        of: BaseObj,
    ) -> bool {
        let (BaseObj::Value(pointer), BaseObj::Slot(slot)) = (from, of) else {
            return false;
        };
        let Some(&at) = self.position.get(&read) else {
            return false;
        };
        let from_memory = func
            .value_meta(pointer)
            .filter(|meta| !meta.flags.contains(wz_ir::ValueFlags::IS_PARAM))
            .and_then(|meta| func.insts.get(meta.def as usize))
            .is_some_and(|def| def.op == Opcode::Load);
        from_memory
            && self.unshared.iter().any(|&(s, start, end)| s == slot && start < at && at < end)
    }
}

fn close(unshared: &mut [(SlotId, u32, u32)], at: u32, shares: impl Fn(SlotId) -> bool) {
    for (slot, _, end) in unshared {
        if *end == u32::MAX && shares(*slot) {
            *end = at;
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, FunctionBuilder, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        SlotId, TargetSpec, TypeId, ValueId,
    };
    use wz_target::OptLevel;

    use crate::fuzz::diff_check_pass;
    use crate::passes::DseAdcePass;
    use crate::pipeline::OptPipelineConfig;

    /// Stores twice to a slot whose address reached memory before, with a read through a loaded
    /// pointer in between, and returns how many stores to the slot remain in that block.
    fn stores_left(
        begin: impl Fn(&mut FunctionBuilder<'_>, SlotId, ValueId, ValueId) -> ValueId,
    ) -> usize {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let callee = mb.declare_function("keep", vec![TypeId::PTR], vec![], CallingConv::Rust);
        let mut b = mb.build_function(callee);
        let block = b.create_block();
        b.switch_to_block(block);
        b.ret(&[]);
        b.finish();
        let fid = mb.declare_function("f", vec![], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let slot = b.create_slot(8, 8);
        let cell = b.create_slot(8, 8);
        let other = b.create_slot(8, 8);
        let entry = b.create_block();
        let body = b.create_block();
        b.switch_to_block(entry);
        let slot_ptr = b.addr_of_slot(slot);
        let cell_ptr = b.addr_of_slot(cell);
        let other_ptr = b.addr_of_slot(other);
        let one = b.const_int(TypeId::I64, 1);
        let two = b.const_int(TypeId::I64, 2);
        b.lifetime_start(slot);
        b.store(other_ptr, two, 8);
        b.call(callee, &[slot_ptr], TypeId::VOID, None, None);
        b.call(callee, &[cell_ptr], TypeId::VOID, None, None);
        b.store(cell_ptr, other_ptr, 8);
        b.jump(body);
        b.switch_to_block(body);
        let pointer = begin(&mut b, slot, slot_ptr, cell_ptr);
        b.store(slot_ptr, one, 8);
        let read = b.load(pointer, TypeId::I64, 8);
        b.store(slot_ptr, two, 8);
        b.call(callee, &[slot_ptr], TypeId::VOID, None, None);
        let last = b.load(slot_ptr, TypeId::I64, 8);
        let sum = b.add(read, last);
        b.ret(&[sum]);
        b.finish();
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let args: [InterpValue; 0] = [];
        let after =
            diff_check_pass(&module, &DseAdcePass, fid, &args, cfg, InterpConfig::default())
                .unwrap();
        let func = after.defined_func(fid).unwrap();
        func.block_insts(BlockId::new(1))
            .filter(|iid| {
                let inst = func.insts[iid.index()];
                inst.op == Opcode::Store && func.inst_raw_operands(&inst)[0] == slot_ptr.raw()
            })
            .count()
    }

    #[test]
    fn a_loaded_pointer_cannot_read_a_slot_that_just_came_alive() {
        let left = stores_left(|b, slot, _, cell| {
            b.lifetime_start(slot);
            b.load(cell, TypeId::PTR, 8)
        });
        assert_eq!(left, 1);
    }

    #[test]
    fn a_slot_that_was_alive_before_can_be_read() {
        assert_eq!(stores_left(|b, _, _, cell| b.load(cell, TypeId::PTR, 8)), 2);
    }

    #[test]
    fn a_slot_shared_since_it_came_alive_can_be_read() {
        let left = stores_left(|b, slot, address, cell| {
            b.lifetime_start(slot);
            b.store(cell, address, 8);
            b.load(cell, TypeId::PTR, 8)
        });
        assert_eq!(left, 2);
    }

    #[test]
    fn a_slot_shared_through_an_offset_pointer_can_be_read() {
        let left = stores_left(|b, slot, address, cell| {
            b.lifetime_start(slot);
            let zero = b.const_int(TypeId::I64, 0);
            let same = b.ptr_offset(address, zero);
            b.store(cell, same, 8);
            b.load(cell, TypeId::PTR, 8)
        });
        assert_eq!(left, 2);
    }
}
