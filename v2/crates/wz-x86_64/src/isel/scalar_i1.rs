//! Exact 1-bit (`TypeId::I1`) integer lowering helpers for x86-64.
//!
//! `wz-ir` defines `TypeId::I1` as a true 1-bit integer (unsigned values `0`/`1`,
//! signed two's-complement values `0`/`-1`), whereas x86-64's narrowest GPR operand
//! is 8-bit (`GprSize::B8`). Keeping all `TypeId::I1` producers canonical (`0` or `1`
//! in bits `0..7`) prevents `not al` (`0x00 -> 0xFF`, `0x01 -> 0xFE`), `neg al`,
//! `add`/`sub`, and signed `cmp` from corrupting boolean comparisons or stores.

use wz_ir::{FCmpPred, ICmpPred, Inst, Opcode, TypeId, ValueFlags, ValueId};
use wz_regalloc::{RegClass, VReg};

use crate::CodegenError;
use crate::enc::regs::{Cc, Gpr, GprSize};
use crate::regs::preg_gpr;
use crate::vcode::{AluOp, Bmi2Op, MKind, UnaryOp, def_any, def_fixed, def_tied, use_any, use_fixed};

use super::super::LowerCtx;
use super::int_gpr_size;

/// Lowers scalar `Opcode::Neg` and `Opcode::Not`, handling `TypeId::I128` and
/// exact 1-bit `TypeId::I1` semantics (`(!x) & 1`, `(-x) & 1 = x & 1`).
pub(super) fn lower_int_unop(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let src_v = ValueId::new(ctx.func.inst_raw_operands(&inst)[0]);
    let ty = ctx.result_ty(inst);
    if ty == TypeId::I128 {
        let (lo, hi) = ctx.val_pair(src_v)?;
        let (dlo, dhi) = ctx.val_pair(inst.result)?;
        if inst.op == Opcode::Not {
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B64,
                },
                &[use_any(hi), def_tied(dhi, 0)],
            );
        } else {
            let z0 = ctx.materialize_const(GprSize::B64, 0);
            let z1 = ctx.materialize_const(GprSize::B64, 0);
            let tok = ctx.vcode.new_flag_token();
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: None,
                    borrow_out: Some(tok),
                },
                &[use_any(z0), use_any(lo), def_tied(dlo, 0)],
            );
            ctx.vcode.push_inst(
                MKind::SubBorrow {
                    size: GprSize::B64,
                    borrow_in: Some(tok),
                    borrow_out: None,
                },
                &[use_any(z1), use_any(hi), def_tied(dhi, 0)],
            );
        }
        return Ok(());
    }
    let src = ctx.val_reg(src_v)?;
    let dst = ctx.val_reg(inst.result)?;
    if ty == TypeId::I1 {
        if inst.op == Opcode::Not {
            let inv = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B32,
                },
                &[use_any(src), def_tied(inv, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(inv), def_tied(dst, 0)],
            );
        } else {
            // 1-bit two's-complement negation: `(-0) & 1 == 0`, `(-1) & 1 == 1`.
            ctx.vcode.push_inst(
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1,
                },
                &[use_any(src), def_tied(dst, 0)],
            );
        }
        return Ok(());
    }
    let size = int_gpr_size(ty)?;
    let op = if inst.op == Opcode::Neg {
        UnaryOp::Neg
    } else {
        UnaryOp::Not
    };
    ctx.vcode
        .push_inst(MKind::UnaryR { op, size }, &[use_any(src), def_tied(dst, 0)]);
    Ok(())
}

/// Maps binary arithmetic/bitwise opcodes to exact 1-bit (`GF(2)`) `AluOp`s.
pub(super) fn i1_binop_alu(op: Opcode) -> AluOp {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Xor => AluOp::Xor,
        Opcode::Mul | Opcode::And => AluOp::And,
        Opcode::Or => AluOp::Or,
        _ => unreachable!("non-binop opcode passed to i1_binop_alu"),
    }
}

/// Canonicalizes `ICmpPred` for `TypeId::I1`: in 1-bit two's complement, `0` is `0`
/// and `1` is `-1`, so signed ordering is the reverse of unsigned ordering on `{0, 1}`.
pub(super) fn canonicalize_icmp_pred(ty: TypeId, pred: ICmpPred) -> ICmpPred {
    if ty != TypeId::I1 {
        return pred;
    }
    match pred {
        ICmpPred::Slt => ICmpPred::Ugt,
        ICmpPred::Sle => ICmpPred::Uge,
        ICmpPred::Sgt => ICmpPred::Ult,
        ICmpPred::Sge => ICmpPred::Ule,
        other => other,
    }
}

/// Lowers 1-bit shifts/rotates (the only non-poison count is 0, so result is `lhs & 1`).
pub(super) fn lower_i1_shift_rotate(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    res_v: ValueId,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let lhs = ctx.val_reg(lhs_v)?;
    let dst = ctx.val_reg(res_v)?;
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(lhs), def_tied(dst, 0)],
    );
    Ok(())
}

/// Masks a raw integer conversion result into canonical `{0, 1}` for `TypeId::I1`.
pub(super) fn mask_i1_result(ctx: &mut LowerCtx<'_>, raw: wz_regalloc::VReg, dst: wz_regalloc::VReg) {
    ctx.flush_carry_before_clobber();
    ctx.vcode.push_inst(
        MKind::AluRI {
            op: AluOp::And,
            size: GprSize::B32,
            imm: 1,
        },
        &[use_any(raw), def_tied(dst, 0)],
    );
}

/// Returns `true` when `v` (of `TypeId::I1`) is guaranteed to hold canonical `0x00` or `0x01`
/// in its low 8 bits (bits `1..7` provably zero), so 8-bit `or`/`test`/`cmp` sets `ZF`
/// identically to `(v & 1) == 0`.
pub(super) fn is_canonical_i1_byte(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    if depth == 0 || ctx.val_ty(v) != TypeId::I1 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ICmp | Opcode::FCmp | Opcode::ConstZero | Opcode::Not => true,
        Opcode::ConstInt => ctx.const_int_val(v).is_some_and(|c| c <= 1),
        Opcode::Or | Opcode::And | Opcode::Xor => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 2
                && is_canonical_i1_byte(ctx, ValueId::new(ops[0]), depth - 1)
                && is_canonical_i1_byte(ctx, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::Select => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 3
                && is_canonical_i1_byte(ctx, ValueId::new(ops[1]), depth - 1)
                && is_canonical_i1_byte(ctx, ValueId::new(ops[2]), depth - 1)
        }
        _ => false,
    }
}

/// Emits `SetCc8` (omitting redundant `movzx r32, r8`) when `inst` is a single-use `ICmp`
/// whose sole consumer in the current block is an 8-bit `TypeId::I1` `Or`/`And`/`Xor`;
/// otherwise emits zero-extending `SetCc`.
pub(super) fn emit_icmp_setcc(ctx: &mut LowerCtx<'_>, inst: Inst, cc: Cc, dst: VReg) {
    let byte_only = inst.result.is_valid()
        && ctx.total_uses.get(inst.result.index()).copied().unwrap_or(0) == 1
        && ctx.func.value_meta(inst.result).is_some_and(|meta| {
            let mut cur = ctx.func.inst_links[meta.def as usize].next;
            for _ in 0..16 {
                if cur.is_invalid() {
                    break;
                }
                let u = ctx.func.insts[cur.index()];
                if matches!(u.op, Opcode::Or | Opcode::And | Opcode::Xor)
                    && u.result.is_valid()
                    && ctx.val_ty(u.result) == TypeId::I1
                {
                    let uops = ctx.func.inst_raw_operands(&u);
                    if uops.len() >= 2
                        && (uops[0] == inst.result.raw() || uops[1] == inst.result.raw())
                    {
                        return true;
                    }
                }
                cur = ctx.func.inst_links[cur.index()].next;
            }
            false
        });
    let kind = if byte_only {
        MKind::SetCc8 { cc }
    } else {
        MKind::SetCc { cc }
    };
    ctx.vcode.push_inst(kind, &[def_any(dst)]);
}

/// Fuses `Branch(Or | And | Xor (canonical_i1, canonical_i1))` directly onto `EFLAGS` (`ZF`),
/// eliminating the redundant `test r8, 1` before `jcc`.
pub(in super::super) fn try_emit_fused_i1_binop_branch_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<Cc>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return Ok(None);
    }
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    if !is_canonical_i1_byte(ctx, lhs_v, 3) || !is_canonical_i1_byte(ctx, rhs_v, 3) {
        return Ok(None);
    }
    ctx.flush_carry_before_clobber();
    let lhs = ctx.val_reg(lhs_v)?;
    let rhs = ctx.val_reg(rhs_v)?;
    match inst.op {
        Opcode::And => {
            ctx.vcode.push_inst(
                MKind::Test { size: GprSize::B8, imm: None },
                &[use_any(lhs), use_any(rhs)],
            );
            Ok(Some(Cc::Ne))
        }
        Opcode::Xor => {
            ctx.vcode.push_inst(
                MKind::Cmp { size: GprSize::B8, imm: None },
                &[use_any(lhs), use_any(rhs)],
            );
            Ok(Some(Cc::Ne))
        }
        Opcode::Or => {
            let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Or, size: GprSize::B8 },
                &[use_any(lhs), use_any(rhs), def_tied(tmp, 0)],
            );
            Ok(Some(Cc::Ne))
        }
        _ => Ok(None),
    }
}

/// Fuses `Branch(FCmp(Oeq | One | Ueq | Une))` on `F32`/`F64` into `ucomi + 2×SetCc8 + test/or`,
/// omitting both `movzx` extensions and the trailing `test r8, 1`.
pub(in super::super) fn try_emit_scalar_fcmp_two_cc_branch_flags(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<Cc>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return Ok(None);
    }
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let double = match ctx.val_ty(lhs_v) {
        TypeId::F32 => false,
        TypeId::F64 => true,
        _ => return Ok(None),
    };
    let Some(pred) = FCmpPred::from_u16(inst.aux) else {
        return Ok(None);
    };
    let (cc1, cc2, is_and) = match pred {
        FCmpPred::Oeq => (Cc::E, Cc::Np, true),
        FCmpPred::One => (Cc::Ne, Cc::Np, true),
        FCmpPred::Ueq => (Cc::E, Cc::P, false),
        FCmpPred::Une => (Cc::Ne, Cc::P, false),
        _ => return Ok(None),
    };
    ctx.flush_carry_before_clobber();
    let (first_v, second_v) = if super::fp_select::nonzero_fp_const_bits(ctx, rhs_v, double).is_none()
        && super::fp_select::nonzero_fp_const_bits(ctx, lhs_v, double).is_some()
    {
        (rhs_v, lhs_v)
    } else {
        (lhs_v, rhs_v)
    };
    super::fp_select::emit_ucomi_vals(ctx, double, first_v, second_v)?;
    let t1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let t2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(MKind::SetCc8 { cc: cc1 }, &[def_any(t1)]);
    ctx.vcode.push_inst(MKind::SetCc8 { cc: cc2 }, &[def_any(t2)]);
    if is_and {
        ctx.vcode.push_inst(
            MKind::Test { size: GprSize::B8, imm: None },
            &[use_any(t1), use_any(t2)],
        );
    } else {
        let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::AluRR { op: AluOp::Or, size: GprSize::B8 },
            &[use_any(t1), use_any(t2), def_tied(tmp, 0)],
        );
    }
    Ok(Some(Cc::Ne))
}

/// Returns `true` when `t_val` is a `Phi` defined in `ctx.cur_ir_bb` while `f_val` is not,
/// signaling `CmovCc` to invert `cc` and tie `dst` to `t_val` for zero-copy loop Phi updates.
pub(super) fn should_tie_select_to_true_phi(
    ctx: &LowerCtx<'_>,
    t_val: ValueId,
    f_val: ValueId,
) -> bool {
    let is_cur_phi = |v: ValueId| -> bool {
        ctx.func.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && ctx.func.inst_links[m.def as usize].block == ctx.cur_ir_bb
                && ctx.func.insts[m.def as usize].op == Opcode::Phi
        })
    };
    is_cur_phi(t_val) && !is_cur_phi(f_val)
}

/// Returns `true` when the upper 64 bits of an `I128` SSA value are provably zero
/// (e.g. zero-extended from `<= 64` bits, small `ConstInt`, `ConstZero`, `LShr >= 64`,
/// or `And` with a value whose upper 64 bits are zero).
fn is_i128_hi_zero(ctx: &LowerCtx<'_>, v: ValueId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(meta) = ctx.func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = ctx.func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstInt => ctx.const_int_val(v).is_some_and(|c| (c >> 64) == 0),
        Opcode::ZExt => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.first().is_some_and(|&s| {
                matches!(
                    ctx.val_ty(ValueId::new(s)),
                    TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64
                )
            })
        }
        Opcode::LShr => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.get(1)
                .and_then(|&s| ctx.const_int_val(ValueId::new(s)))
                .is_some_and(|sh| sh >= 64)
        }
        Opcode::And => {
            let ops = ctx.func.inst_raw_operands(inst);
            ops.len() >= 2
                && (is_i128_hi_zero(ctx, ValueId::new(ops[0]), depth - 1)
                    || is_i128_hi_zero(ctx, ValueId::new(ops[1]), depth - 1))
        }
        _ => false,
    }
}

/// Lowers 128-bit `Opcode::Mul`, omitting dead cross-term `imulq`/`addq` work whenever
/// either operand's high 64-bit half is provably zero (common in widening `(a as u128) * (b as u128)`).
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_i128_mul(
    ctx: &mut LowerCtx<'_>,
    lhs_v: ValueId,
    rhs_v: ValueId,
    alo: VReg,
    ahi: VReg,
    blo: VReg,
    bhi: VReg,
    dlo: VReg,
    dhi: VReg,
) {
    let a_hi_zero = is_i128_hi_zero(ctx, lhs_v, 3);
    let b_hi_zero = is_i128_hi_zero(ctx, rhs_v, 3);
    let wide_hi = if a_hi_zero && b_hi_zero {
        dhi
    } else {
        ctx.vcode.new_vreg(RegClass::Gpr64)
    };
    if ctx.features.bmi2 {
        ctx.vcode.push_inst(
            MKind::Bmi2 { op: Bmi2Op::Mulx, size: GprSize::B64 },
            &[
                use_fixed(alo, preg_gpr(Gpr::Rdx)),
                use_any(blo),
                def_any(wide_hi),
                def_any(dlo),
            ],
        );
    } else {
        let lo_tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        let hi_tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::ImulWide { signed: false, size: GprSize::B64 },
            &[
                use_fixed(alo, preg_gpr(Gpr::Rax)),
                use_any(blo),
                def_fixed(lo_tmp, preg_gpr(Gpr::Rax)),
                def_fixed(hi_tmp, preg_gpr(Gpr::Rdx)),
            ],
        );
        ctx.vcode.push_inst(MKind::Copy, &[use_any(lo_tmp), def_any(dlo)]);
        ctx.vcode.push_inst(MKind::Copy, &[use_any(hi_tmp), def_any(wide_hi)]);
    }
    match (a_hi_zero, b_hi_zero) {
        (true, true) => {}
        (true, false) => {
            let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(alo), use_any(bhi), def_tied(c1, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c1), def_tied(dhi, 0)],
            );
        }
        (false, true) => {
            let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(ahi), use_any(blo), def_tied(c2, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c2), def_tied(dhi, 0)],
            );
        }
        (false, false) => {
            let c1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(alo), use_any(bhi), def_tied(c1, 0)],
            );
            let c2 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Imul, size: GprSize::B64 },
                &[use_any(ahi), use_any(blo), def_tied(c2, 0)],
            );
            let sum1 = ctx.vcode.new_vreg(RegClass::Gpr64);
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(wide_hi), use_any(c1), def_tied(sum1, 0)],
            );
            ctx.vcode.push_inst(
                MKind::AluRR { op: AluOp::Add, size: GprSize::B64 },
                &[use_any(sum1), use_any(c2), def_tied(dhi, 0)],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    use crate::SymRef;
    use crate::enc::regs::{Cc, GprSize};
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{AluOp, MKind, UnaryOp};

    fn lower_single_func(
        build: impl FnOnce(&mut wz_ir::FunctionBuilder<'_>, &[wz_ir::ValueId]),
        params: Vec<TypeId>,
        rets: Vec<TypeId>,
    ) -> crate::vcode::VCode {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let n_params = params.len();
        let fid = mb.declare_function("test_i1", params, rets, CallingConv::Win64);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let ps: Vec<_> = (0..n_params).map(|i| fb.param(i)).collect();
            build(&mut fb, &ps);
            fb.finish();
        }
        let module = mb.finish();
        let mi = ModuleInfo::new(&module, vec![SymRef(0)], Vec::new(), Vec::new(), 1).with_pic(true);
        let func = &module.functions[0];
        lower_function(&mi, func).expect("lower_function").vcode
    }

    #[test]
    fn i1_not_masks_to_single_bit() {
        let vc = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Not, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::UnaryR {
                    op: UnaryOp::Not,
                    size: GprSize::B8
                }
            )),
            "Opcode::Not on TypeId::I1 must never emit raw 8-bit `not`"
        );
        assert!(
            vc.insts.iter().any(|i| matches!(
                i.kind,
                MKind::AluRI {
                    op: AluOp::And,
                    size: GprSize::B32,
                    imm: 1
                }
            )),
            "Opcode::Not on TypeId::I1 must mask result to 1 bit"
        );
    }

    #[test]
    fn i1_neg_and_binops_stay_canonical() {
        let vc_neg = lower_single_func(
            |fb, ps| {
                let n = fb.unop(Opcode::Neg, InstFlags::NONE, ps[0]);
                fb.ret(&[n]);
            },
            vec![TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            !vc_neg
                .insts
                .iter()
                .any(|i| matches!(i.kind, MKind::UnaryR { op: UnaryOp::Neg, .. })),
            "Opcode::Neg on TypeId::I1 must not emit raw `neg`"
        );

        let vc_add = lower_single_func(
            |fb, ps| {
                let s = fb.binop(Opcode::Add, InstFlags::NONE, ps[0], ps[1]);
                fb.ret(&[s]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(vc_add.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluRR {
                op: AluOp::Xor,
                size: GprSize::B8
            }
        )));
    }

    #[test]
    fn i1_signed_icmp_inverts_unsigned_ordering() {
        let vc = lower_single_func(
            |fb, ps| {
                let c = fb.icmp(ICmpPred::Slt, ps[0], ps[1]);
                fb.ret(&[c]);
            },
            vec![TypeId::I1, TypeId::I1],
            vec![TypeId::I1],
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::SetCc { cc: Cc::A })),
            "i1 Slt (-1 < 0 iff 1 > 0) must emit SetCc(Cc::A)"
        );
    }

    #[test]
    fn i128_widening_mul_elides_zero_high_half_imuls() {
        let vc = lower_single_func(
            |fb, ps| {
                let a = fb.cast(Opcode::ZExt, ps[0], TypeId::I128);
                let b = fb.cast(Opcode::ZExt, ps[1], TypeId::I128);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);
                fb.ret(&[prod]);
            },
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I128],
        );
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::AluRR { op: AluOp::Imul, .. })),
            "widening u64->u128 multiply must not emit dead cross-term imulq"
        );
    }

    #[test]
    fn i1_or_branch_fuses_flags_and_uses_byte_only_setcc() {
        let vc = lower_single_func(
            |fb, ps| {
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let c4 = fb.const_int(TypeId::I64, 4);
                let a = fb.icmp(ICmpPred::Ugt, ps[0], c4);
                let b = fb.icmp(ICmpPred::Ugt, ps[1], c4);
                let oob = fb.binop(Opcode::Or, InstFlags::NONE, a, b);
                fb.branch(oob, then_bb, else_bb);
                fb.switch_to_block(then_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
                fb.switch_to_block(else_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
            },
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
        );
        let setcc8_cnt = vc
            .insts
            .iter()
            .filter(|i| matches!(i.kind, MKind::SetCc8 { .. }))
            .count();
        assert_eq!(setcc8_cnt, 2, "expected 2 byte-only SetCc8 ops without movzx");
        assert!(
            !vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::Test { size: GprSize::B8, imm: Some(1) })),
            "Branch(Or(i1, i1)) should branch directly on ZF without `test r8, 1`"
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::AluRR { op: AluOp::Or, size: GprSize::B8 })),
            "expected 8-bit `or` feeding Jcc directly"
        );
    }

    #[test]
    fn fcmp_oeq_branch_fuses_with_setcc8_and_test() {
        let vc = lower_single_func(
            |fb, ps| {
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();
                let eq = fb.fcmp(wz_ir::FCmpPred::Oeq, ps[0], ps[1]);
                fb.branch(eq, then_bb, else_bb);
                fb.switch_to_block(then_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
                fb.switch_to_block(else_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
            },
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::I64],
        );
        assert_eq!(
            vc.insts.iter().filter(|i| matches!(i.kind, MKind::SetCc8 { .. })).count(),
            2,
            "expected 2 byte-only SetCc8 ops for fused FCmp(Oeq) branch"
        );
        assert!(
            !vc.insts.iter().any(|i| matches!(i.kind, MKind::SetCc { .. })),
            "fused FCmp(Oeq) branch must not emit zero-extending SetCc"
        );
        assert!(
            vc.insts
                .iter()
                .any(|i| matches!(i.kind, MKind::Test { size: GprSize::B8, imm: None })),
            "expected 8-bit reg-reg `test` feeding Jcc directly"
        );
    }
}
