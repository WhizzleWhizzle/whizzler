//! What the drop glue of a plain buffer may do.

use super::*;

/// Whether `live` holds only accesses to the parameter's fields and local slots, and calls that
/// free the buffer.
///
/// Without `buf_ptrs`, any freed pointer and any nested glue passes. That check takes one look
/// at each instruction and spares large functions the search for the buffer's pointers.
pub(super) fn frees_only_the_buffer(
    module: &Module,
    callee: &Function,
    live: &[InstId],
    param_offs: &FxHashMap<ValueId, u64>,
    buf_ptrs: Option<&FxHashSet<ValueId>>,
    allow_nested: bool,
) -> bool {
    let mut saw_dealloc = false;
    for &iid in live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        match inst.op {
            Opcode::InlineAsm | Opcode::InlineAsmBr
            | Opcode::IndirectCall
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence => return false,
            Opcode::Load if !ops.is_empty() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let p = ValueId::new(ops[0]);
                let ok_param = matches!(param_offs.get(&p), Some(0 | 8 | 16 | 24));
                let ok_slot = slot_of_ptr_const_offset(callee, p).is_some();
                if !ok_param && !ok_slot {
                    return false;
                }
            }
            Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if ops
                    .first()
                    .and_then(|&w| slot_of_ptr_const_offset(callee, ValueId::new(w)))
                    .is_none()
                {
                    return false;
                }
                if matches!(inst.op, Opcode::Memcpy | Opcode::Memmove)
                    && let Some(&src_raw) = ops.get(1)
                {
                    let src = ValueId::new(src_raw);
                    if !param_offs.contains_key(&src)
                        && slot_of_ptr_const_offset(callee, src).is_none()
                    {
                        return false;
                    }
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(sub) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(callee, &inst);
                if classify_callee_allocator(module, sub) == Some(AllocatorKind::Dealloc) {
                    let is_buffer =
                        |v: u32| buf_ptrs.is_none_or(|ptrs| ptrs.contains(&ValueId::new(v)));
                    if args.len() != 3 || !is_buffer(args[0]) {
                        return false;
                    }
                    saw_dealloc = true;
                } else if allow_nested
                    && args.len() == 1
                    && param_offs.get(&ValueId::new(args[0])) == Some(&0)
                    && (buf_ptrs.is_none() || is_buffer_only_drop_glue_inner(module, sub, false))
                {
                    saw_dealloc = true;
                } else {
                    return false;
                }
            }
            _ => {}
        }
    }
    saw_dealloc
}
