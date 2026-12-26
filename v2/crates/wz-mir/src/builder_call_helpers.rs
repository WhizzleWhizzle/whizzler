//! Call-target resolution and scalar type helpers split out of `builder.rs`.

use wz_ir::{FuncId, GlobalRef, InstFlags, Module, Opcode, TypeId, ValueFlags};

use crate::repr::{ConstDef, WzValue};

/// Resolve a direct callee `FuncId` from either a constant global function address
/// or a same-function SSA `AddrOfGlobal` instruction defining a function pointer.
pub(super) fn resolve_direct_call_func(
    fn_val: WzValue,
    cur_func: FuncId,
    consts: &[ConstDef],
    module: &Module,
) -> Option<FuncId> {
    match fn_val {
        WzValue::Const(cid) => match consts[cid.0 as usize] {
            ConstDef::GlobalAddr {
                gref: GlobalRef::Func(fid),
                offset: 0,
            } => Some(fid),
            _ => None,
        },
        WzValue::Ssa { func, val, .. } if func == cur_func => {
            module.defined_func(cur_func).and_then(|f| {
                let meta = f.value_meta(val)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let def_inst = f.insts.get(meta.def as usize)?;
                if def_inst.op == Opcode::AddrOfGlobal
                    && def_inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                {
                    f.inst_raw_operands(def_inst)
                        .first()
                        .copied()
                        .map(FuncId)
                } else {
                    None
                }
            })
        }
        _ => None,
    }
}

#[inline]
pub(super) const fn int_ty_for_bits(bits: u32) -> Option<TypeId> {
    match bits {
        1 => Some(TypeId::I1),
        8 => Some(TypeId::I8),
        16 => Some(TypeId::I16),
        32 => Some(TypeId::I32),
        64 => Some(TypeId::I64),
        128 => Some(TypeId::I128),
        _ => None,
    }
}
