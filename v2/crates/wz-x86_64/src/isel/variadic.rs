//! C-variadic function lowering (`VaStart` & prologue layout) for `wz-x86_64`.

use wz_ir::{Function, Inst, ParamKind, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, RegClass, VReg};

use crate::CodegenError;
use crate::abi::{AbiKind, ArgLoc, FuncAbiLayout, RetLoc};
use crate::emit::call_args::late_arg_count;
use crate::enc::regs::Gpr;
use crate::regs::arg_vreg_home;
use crate::vcode::{MKind, VAddr, VariadicPrologueInfo, def_any, def_fixed, use_any};

use super::{LowerCtx, ValRep};

/// Lowers incoming function parameters (including Win64 reg-byval, SysV stack-byval,
/// and Win64 indirect / implicit `sret` `f128` parameters).
pub(super) fn lower_entry_params(ctx: &mut LowerCtx<'_>) -> Result<(), CodegenError> {
    let cc = ctx.func_abi.calling_conv;
    let mut fixed_defs = Vec::new();
    let mut stack_loads: Vec<(VReg, TypeId, i32, bool)> = Vec::new();
    let mut win64_reg_byvals: Vec<(VReg, VReg, u32, i32)> = Vec::new();
    let mut indirect_f128_loads: Vec<(VReg, VReg)> = Vec::new();

    if let (
        RetLoc::Indirect {
            sret_param_index: usize::MAX,
            sret_in_reg,
            ..
        },
        Some(sv),
    ) = (ctx.func_abi.ret.clone(), ctx.sret_vreg)
    {
        fixed_defs.push(def_fixed(sv, sret_in_reg));
    }

    for (i, slot) in ctx.func_abi.params.clone().iter().enumerate() {
        let pid = ctx.func.params[i];
        let pty = ctx.func.sig.params[i];
        let rep = ctx.val_reps[pid.index()];
        let vregs: Vec<(VReg, TypeId)> = match rep {
            ValRep::None => Vec::new(),
            ValRep::Single(v) => vec![(v, pty)],
            ValRep::Pair(v0, v1) => {
                if pty == TypeId::I128 {
                    vec![(v0, TypeId::I64), (v1, TypeId::I64)]
                } else if let Some((t0, t1)) = pty.pair_elements() {
                    vec![(v0, t0), (v1, t1)]
                } else {
                    vec![(v0, TypeId::I64), (v1, TypeId::I64)]
                }
            }
            ValRep::Triple(v0, v1, v2) => match pty.multi_elements() {
                Some((elem, _)) => vec![(v0, elem), (v1, elem), (v2, elem)],
                None => {
                    let t1 = pty.pair_elements().map_or(TypeId::I64, |(_, b)| b);
                    vec![(v0, TypeId::I64), (v1, TypeId::I64), (v2, t1)]
                }
            },
        };

        for (&loc, (vreg, part_ty)) in slot.locs.iter().zip(vregs) {
            match loc {
                ArgLoc::Reg(p) => {
                    if let ParamKind::ByVal { size, .. } = slot.kind {
                        let home_disp = match crate::regs::gpr_of(p) {
                            Some(Gpr::Rcx) => 0,
                            Some(Gpr::Rdx) => 8,
                            Some(Gpr::R8) => 16,
                            Some(Gpr::R9) => 24,
                            _ => {
                                return Err(CodegenError::unsupported(
                                    "non-Win64-arg-reg small byval parameter",
                                ));
                            }
                        };
                        let val_tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
                        fixed_defs.push(def_fixed(val_tmp, p));
                        win64_reg_byvals.push((val_tmp, vreg, size, home_disp));
                    } else {
                        fixed_defs.push(def_fixed(vreg, arg_vreg_home(cc, p)));
                    }
                }
                ArgLoc::Indirect(p) if part_ty == TypeId::F128 => {
                    let ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
                    fixed_defs.push(def_fixed(ptr, p));
                    indirect_f128_loads.push((vreg, ptr));
                }
                ArgLoc::Indirect(p) => {
                    fixed_defs.push(def_fixed(vreg, arg_vreg_home(cc, p)));
                }
                ArgLoc::Stack(disp) => {
                    let is_byval = matches!(slot.kind, ParamKind::ByVal { .. });
                    stack_loads.push((vreg, part_ty, disp, is_byval));
                }
                ArgLoc::IndirectStack(disp) => {
                    if part_ty == TypeId::F128 {
                        let ptr = ctx.vcode.new_vreg(RegClass::Gpr64);
                        stack_loads.push((ptr, TypeId::PTR, disp, false));
                        indirect_f128_loads.push((vreg, ptr));
                    } else {
                        stack_loads.push((vreg, TypeId::PTR, disp, false));
                    }
                }
            }
        }
    }

    let homes = fixed_defs.iter().filter_map(|op| match *op {
        Operand::Def(_, Constraint::Fixed(p)) => Some(p),
        _ => None,
    });
    ctx.vcode.late_params = late_arg_count(cc, homes);
    if !fixed_defs.is_empty() {
        ctx.vcode.push_inst(MKind::FixedDefs, &fixed_defs);
    }

    for (val_tmp, dst_ptr, size, home_disp) in win64_reg_byvals {
        let store_ty = match size {
            1 => TypeId::I8,
            2 => TypeId::I16,
            4 => TypeId::I32,
            _ => TypeId::I64,
        };
        let addr = VAddr::InArg { disp: home_disp };
        ctx.emit_store_typed(val_tmp, store_ty, addr, &[])?;
        ctx.vcode
            .push_inst(MKind::LeaMem { addr }, &[def_any(dst_ptr)]);
    }

    for (vreg, part_ty, disp, is_byval) in stack_loads {
        let addr = VAddr::InArg { disp };
        if is_byval {
            ctx.vcode
                .push_inst(MKind::LeaMem { addr }, &[def_any(vreg)]);
        } else {
            ctx.emit_load_typed(vreg, part_ty, addr, &[])?;
        }
    }

    for (vreg, ptr) in indirect_f128_loads {
        ctx.emit_load_typed(
            vreg,
            TypeId::F128,
            VAddr::BaseDisp {
                base_op: 0,
                disp: 0,
                seg: None,
            },
            &[use_any(ptr)],
        )?;
    }
    Ok(())
}

/// Computes the variadic prologue metadata for `func` from its ABI layout.
pub(super) fn variadic_info_from_abi(
    func: &Function,
    func_abi: &FuncAbiLayout,
) -> Option<VariadicPrologueInfo> {
    if !func.sig.variadic {
        return None;
    }
    match func_abi.abi {
        AbiKind::SysV64 => Some(VariadicPrologueInfo::SysV64 {
            fixed_gp: func_abi.fixed_gp_count,
            fixed_xmm: func_abi.fixed_xmm_count,
            fixed_stack_offset: func_abi.fixed_stack_offset,
        }),
        AbiKind::Win64 => Some(VariadicPrologueInfo::Win64 {
            fixed_slots: func_abi.fixed_gp_count,
            fixed_stack_offset: func_abi.fixed_stack_offset,
        }),
    }
}

/// Lowers `Opcode::VaStart(va_list_ptr)` to `MKind::VaStart`.
pub(super) fn lower_va_start(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    if ctx.vcode.variadic.is_none() {
        return Err(CodegenError::new(
            "wz-x86_64: VaStart used inside non-variadic function".to_owned(),
        ));
    }
    let ptr_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ptr = ctx.val_reg(ptr_v)?;
    ctx.vcode.push_inst(MKind::VaStart, &[use_any(ptr)]);
    Ok(())
}
