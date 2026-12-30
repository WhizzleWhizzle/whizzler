//! Ordinary stores. Atomic stores use a separate lowering path.

use super::{CodegenError, Inst, InstFlags, LowerCtx, MKind, Opcode, TypeId, ValueId};
use super::{int_gpr_size, offset_vaddr};

pub(super) fn lower_store(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let ptr = ValueId::new(ops[0]);
    let val_v = ValueId::new(ops[1]);
    let ty = ctx.val_ty(val_v);
    let (addr, addr_ops) = ctx.lower_addr(ptr)?;
    if ty == TypeId::I128 {
        let (vlo, vhi) = ctx.val_pair(val_v)?;
        ctx.emit_store_typed(vlo, TypeId::I64, addr, &addr_ops)?;
        ctx.emit_store_typed(vhi, TypeId::I64, offset_vaddr(addr, 8), &addr_ops)?;
        return Ok(());
    }
    if super::super::rmw_mem::try_lower_folded_rmw_store(ctx, val_v, ty, addr, &addr_ops)? {
        return Ok(());
    }
    if ctx.folded_trunc_stores.contains(&val_v)
        && let Some(trunc_def) = ctx.same_block_def(val_v)
        && trunc_def.op == Opcode::Trunc
    {
        let orig_v = ValueId::new(ctx.func.inst_raw_operands(&trunc_def)[0]);
        let val = ctx.val_reg(orig_v)?;
        return ctx.emit_store_typed(val, ty, addr, &addr_ops);
    }
    // A single use lets machine DCE drop the register definition. For
    // shared values, repeating an imm32 at every store may cost more.
    if ctx.func.meta.opt_level == wz_ir::OptLevel::Aggressive
        && inst.flags == InstFlags::NONE
        && ctx.total_uses[val_v.index()] == 1
        && let Some(imm) = ctx.const_imm32(val_v, ty)
    {
        let size = int_gpr_size(ty)?;
        ctx.vcode
            .push_inst(MKind::StoreImm { size, addr, imm }, &addr_ops);
        return Ok(());
    }
    let val = ctx.val_reg(val_v)?;
    ctx.emit_store_typed(val, ty, addr, &addr_ops)
}
