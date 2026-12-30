use super::*;

/// Returns `true` if `inst` touches `slot` beyond pure pointer derivation or lifetime markers.
#[inline]
pub(super) fn inst_uses_slot_real(func: &Function, inst: &wz_ir::Inst, origins: &EscapeAndOrigins, slot: SlotId) -> bool {
    if matches!(
        inst.op,
        Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    ) {
        return false;
    }
    let mut hit = false;
    for_each_inst_value_use(func, inst, |v| {
        if !hit && v.is_valid() && origins.val_slots.contains(v.index(), slot) {
            hit = true;
        }
    });
    hit
}
