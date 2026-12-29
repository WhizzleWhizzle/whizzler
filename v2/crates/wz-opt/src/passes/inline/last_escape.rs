//! Calls that are the only reason a local variable has to live in memory.

use wz_ir::{BlockId, CallTarget, FuncId, Function, Inst, Opcode, SlotId, ValueId};

use crate::analysis::ptr_base_slot;

const MAX_CALLEE_INSTS: usize = 128;
const MAX_ADDRESS_STEPS: usize = 8;

/// Whether inlining `callee` turns a local that `call` passes the address of into plain values.
///
/// That holds when `callee` only reads and writes fields through the address and the caller
/// hands the address to nothing but `callee`. The saved stores before the call and loads after
/// it then pay for the larger caller.
pub(in crate::passes) fn frees_local_slot(
    caller: &Function,
    callee: &Function,
    callee_id: FuncId,
    args: &[u32],
    callee_inst_count: usize,
) -> bool {
    callee_inst_count <= MAX_CALLEE_INSTS
        && args.iter().zip(&callee.params).any(|(&arg, &param)| {
            ptr_base_slot(caller, ValueId::new(arg)).is_some_and(|slot| {
                only_accesses_fields(callee, param) && only_escapes_to(caller, slot, callee_id)
            })
        })
}

fn insts_of(func: &Function) -> impl Iterator<Item = &Inst> {
    (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
        .map(|iid| &func.insts[iid.index()])
}

/// Whether every use of the parameter `param` is a load, a store to it or a constant offset
/// that is used the same way.
fn only_accesses_fields(callee: &Function, param: ValueId) -> bool {
    insts_of(callee).all(|inst| {
        let operands = value_operands(callee, inst);
        operands.iter().enumerate().all(|(index, &operand)| {
            !is_based_on(callee, operand, param) || is_field_access(inst, index)
        })
    })
}

fn is_based_on(func: &Function, mut value: ValueId, base: ValueId) -> bool {
    for _ in 0..MAX_ADDRESS_STEPS {
        if value == base {
            return true;
        }
        let Some(meta) = func.value_meta(value) else {
            return false;
        };
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || inst.op != Opcode::PtrOffset {
            return false;
        }
        value = ValueId::new(func.inst_raw_operands(inst)[0]);
    }
    true
}

fn is_field_access(inst: &Inst, operand: usize) -> bool {
    matches!(inst.op, Opcode::Load | Opcode::Store | Opcode::PtrOffset) && operand == 0
}

fn value_operands(func: &Function, inst: &Inst) -> Vec<ValueId> {
    let mut operands = Vec::new();
    crate::passes::util::for_each_inst_value_use(func, inst, |value| operands.push(value));
    operands
}

/// Whether the address of `slot` goes nowhere but to `callee`.
fn only_escapes_to(caller: &Function, slot: SlotId, callee: FuncId) -> bool {
    insts_of(caller).all(|inst| {
        let is_allowed_call = matches!(inst.op, Opcode::Call | Opcode::Invoke)
            && caller
                .aux_calls
                .get(inst.aux as usize)
                .is_some_and(|call| call.target == CallTarget::Direct(callee));
        is_allowed_call
            || matches!(
                inst.op,
                Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::Memset | Opcode::Memcpy
            )
            || value_operands(caller, inst).iter().enumerate().all(|(index, &operand)| {
                ptr_base_slot(caller, operand) != Some(slot) || is_field_access(inst, index)
            })
    })
}

#[cfg(test)]
#[path = "last_escape_tests.rs"]
mod tests;
