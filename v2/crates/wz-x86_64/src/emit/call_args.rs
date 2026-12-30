//! The last register moves before a call: `CallingConv::PreserveNone` passes its 11th and 12th
//! integers in `r11` and `rax`, which are held in [`arg_vreg_home`] everywhere else.

use wz_regalloc::{Constraint, Inst, Operand, PReg};
use wz_target::CallingConv;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::regs::{Gpr, GprSize, VecWidth};
use crate::regs::{PRESERVE_NONE_ARG_GPRS, arg_vreg_home, preg_gpr, vec_reg_of};

use super::EmitCtx;

/// Returns how many of `r11` and `rax`, in that order, are among the registers `arg_homes`.
pub(crate) fn late_arg_count(cc: CallingConv, arg_homes: impl Iterator<Item = PReg>) -> u8 {
    let [.., first, second] = PRESERVE_NONE_ARG_GPRS;
    if cc != CallingConv::PreserveNone {
        return 0;
    }
    arg_homes
        .map(|p| {
            if p == arg_vreg_home(cc, preg_gpr(second)) {
                2
            } else {
                u8::from(p == arg_vreg_home(cc, preg_gpr(first)))
            }
        })
        .max()
        .unwrap_or(0)
}

/// Moves `count` late parameters out of `r11` and `rax`, before the prologue uses those.
pub(super) fn emit_save_late_params(asm: &mut Assembler, count: u8) -> Result<(), CodegenError> {
    if count > 0 {
        asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::R11)?;
    }
    if count > 1 {
        asm.mov_rr(GprSize::B64, Gpr::Rbx, Gpr::Rax)?;
    }
    Ok(())
}

/// Moves `count` late arguments into `r11` and `rax`, and a `callee` in `rax` out of the way.
/// Returns the register that then holds the callee.
pub(super) fn emit_place_late_args(
    asm: &mut Assembler,
    count: u8,
    callee: Option<Gpr>,
) -> Result<Option<Gpr>, CodegenError> {
    if count > 0 {
        asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::R10)?;
    }
    if count < 2 {
        return Ok(callee);
    }
    let callee = match callee {
        Some(Gpr::Rax) => {
            asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?;
            Some(Gpr::R10)
        }
        other => other,
    };
    asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::Rbx)?;
    Ok(callee)
}

/// Emits what a call instruction needs right before its `call`. Returns the register to call
/// through, if `callee` is one.
pub(super) fn emit_before_call(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    cc: CallingConv,
    callee: Option<Gpr>,
) -> Result<Option<Gpr>, CodegenError> {
    emit_call_vzeroupper_if_needed(asm, ctx, inst);
    let homes = ctx.vcode.inst_ops(inst).iter().filter_map(|op| match *op {
        Operand::Use(_, Constraint::Fixed(p)) => Some(p),
        _ => None,
    });
    emit_place_late_args(asm, late_arg_count(cc, homes), callee)
}

pub(super) fn emit_call_vzeroupper_if_needed(asm: &mut Assembler, ctx: &EmitCtx<'_>, inst: Inst) {
    if !ctx.vcode.uses_wide_avx || !ctx.cfg.features.supports_avx() {
        return;
    }
    // Skip `vzeroupper` if this call passes a 256/512-bit vector argument in `ymm`/`zmm`.
    let allocs = ctx.alloc.inst_allocs(inst);
    let passes_wide_vec = ctx
        .vcode
        .inst_ops(inst)
        .iter()
        .enumerate()
        .any(|(idx, op)| {
            op.is_use()
                && allocs
                    .get(idx)
                    .and_then(|&p| vec_reg_of(p))
                    .is_some_and(|(_, w)| matches!(w, VecWidth::V256 | VecWidth::V512))
        });
    if !passes_wide_vec {
        asm.vzeroupper();
    }
}
