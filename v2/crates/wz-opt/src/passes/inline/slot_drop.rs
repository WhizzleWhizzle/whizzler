//! Decides when drop glue called on a local stack slot is worth inlining despite its size.

use wz_ir::{BlockId, CallTarget, Function, Inst, Module, Opcode, SlotId, ValueId};

use super::{CalleeSummary, call_arg_operands, has_call_free_path, is_drop_glue_name};
use crate::analysis::{Tier, ptr_base_slot};

/// Drop glue on a slot nothing else takes the address of. The slot becomes registers once the glue
/// is part of the caller, and fields the caller just wrote decide most of the glue's branches.
const MAX_SOLE_TAKER_INSTS: usize = 160;
/// Drop glue on any local slot in a loop, such as a `Vec` that a call in the loop returned.
const MAX_HOT_SLOT_INSTS: usize = 64;

/// Whether `call_inst` drops a local slot with glue that can return without a call and is small
/// enough for what inlining it saves.
pub(super) fn is_worth_inlining(
    module: &Module,
    caller: &Function,
    callee: &Function,
    summary: &CalleeSummary,
    call_inst: &Inst,
    tier: Option<Tier>,
) -> bool {
    if !summary.is_drop_glue
        || summary.live_insts > MAX_SOLE_TAKER_INSTS
        || tier == Some(Tier::Cold)
        || !has_call_free_path(callee)
    {
        return false;
    }
    let Some(slot) = call_arg_operands(caller, call_inst)
        .first()
        .and_then(|&arg| ptr_base_slot(caller, ValueId::new(arg)))
    else {
        return false;
    };
    (tier == Some(Tier::Hot) && summary.live_insts <= MAX_HOT_SLOT_INSTS)
        || only_drop_glue_takes(module, caller, slot)
}

/// Whether the address of `slot` reaches nothing but memory accesses and drop glue.
fn only_drop_glue_takes(module: &Module, caller: &Function, slot: SlotId) -> bool {
    let in_slot = |raw: u32| ptr_base_slot(caller, ValueId::new(raw)) == Some(slot);
    (0..caller.blocks.len()).all(|bb| {
        caller.block_insts(BlockId::from_usize(bb)).all(|iid| {
            let inst = caller.insts[iid.index()];
            let ops = caller.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Load
                | Opcode::Memcpy
                | Opcode::Memset => true,
                Opcode::Store => !ops.get(1).copied().is_some_and(in_slot),
                Opcode::Call | Opcode::Invoke => {
                    !call_arg_operands(caller, &inst).iter().copied().any(in_slot)
                        || caller.aux_calls.get(inst.aux as usize).is_some_and(|call| {
                            matches!(call.target, CallTarget::Direct(target)
                                if module.func_name(target).is_some_and(is_drop_glue_name))
                        })
                }
                Opcode::Phi | Opcode::Select | Opcode::PtrToInt | Opcode::Return
                | Opcode::IndirectCall | Opcode::TailCall => !ops.iter().copied().any(in_slot),
                _ => true,
            }
        })
    })
}
