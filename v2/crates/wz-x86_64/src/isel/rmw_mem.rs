//! Same-block scalar read-modify-write (`load; alu; store`) memory folding for `wz-x86_64`.
//!
//! Recognizes single-use `Load` + single-use scalar integer ALU + matching non-volatile
//! `Store` to the same pointer SSA value within a basic block (with only pure constant ops
//! allowed in between) and folds them into one x86-64 memory-destination instruction:
//! - `IncMem`: `inc [addr]` (`add [addr], 1` on `i32`/`i64`)
//! - `BitMem`: `bts`/`btr`/`btc [addr], k` (single-bit `or`/`and`/`xor` on `i16`/`i32`/`i64`)
//! - `AluMem`: `add`/`sub`/`and`/`or`/`xor [addr], reg|imm32` on `i8`/`i16`/`i32`/`i64`

use wz_ir::{Inst, InstId, Opcode, TypeId, ValueId};
use wz_regalloc::Operand;

use crate::CodegenError;
use crate::enc::regs::GprSize;
use crate::vcode::{AluOp, BitMemOp, MKind, VAddr, use_any};

use super::LowerCtx;

/// Folded read-modify-write memory update recorded on the ALU result `ValueId`
/// and emitted when lowering its single-use `Store`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum FoldedRmwMem {
    Inc,
    Bit(BitMemOp, u8),
    AluImm(AluOp, i32),
    AluReg(AluOp, ValueId),
}

#[inline]
fn is_pure_const_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison
    )
}

#[inline]
fn int_gpr_size(ty: TypeId) -> Option<GprSize> {
    match ty {
        TypeId::I8 => Some(GprSize::B8),
        TypeId::I16 => Some(GprSize::B16),
        TypeId::I32 => Some(GprSize::B32),
        TypeId::I64 => Some(GprSize::B64),
        _ => None,
    }
}

#[inline]
fn fit_alu_mem_imm(ty: TypeId, raw: u128) -> Option<i32> {
    match ty {
        TypeId::I8 => Some(i32::from(raw as u8 as i8)),
        TypeId::I16 => Some(i32::from(raw as u16 as i16)),
        TypeId::I32 => Some(raw as u32 as i32),
        TypeId::I64 => i32::try_from(raw as u64 as i64).ok(),
        _ => None,
    }
}

/// Attempts to fold a single-use non-volatile scalar `Load` (`inst`) paired with the
/// next non-constant instruction (`next_inst` at `next_pos`) and a matching `Store`
/// into a single `IncMem` / `BitMem` / `AluMem` instruction.
/// Returns `true` if folded (recording the load in `ctx.folded_rmw_loads` and the ALU
/// result in `ctx.folded_rmw_mems`).
pub(super) fn try_fold_rmw_mem(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    inst_ids: &[InstId],
    next_pos: usize,
    term_idx: usize,
) -> bool {
    let next_inst = ctx.func.insts[inst_ids[next_pos].index()];
    let ty = ctx.result_ty(inst);
    if int_gpr_size(ty).is_none() || !next_inst.result.is_valid() {
        return false;
    }
    if ctx.total_uses[next_inst.result.index()] != 1 {
        return false;
    }
    let alu_op = match next_inst.op {
        Opcode::Add => AluOp::Add,
        Opcode::Sub => AluOp::Sub,
        Opcode::And => AluOp::And,
        Opcode::Or => AluOp::Or,
        Opcode::Xor => AluOp::Xor,
        _ => return false,
    };

    let mut store_pos = next_pos + 1;
    while store_pos < term_idx && is_pure_const_op(ctx.func.insts[inst_ids[store_pos].index()].op) {
        store_pos += 1;
    }
    if store_pos >= term_idx {
        return false;
    }
    let store = ctx.func.insts[inst_ids[store_pos].index()];
    if store.op != Opcode::Store || store.flags.contains(wz_ir::InstFlags::VOLATILE) {
        return false;
    }
    let load_ptr = ctx.func.inst_raw_operands(&inst)[0];
    let store_ops = ctx.func.inst_raw_operands(&store);
    if store_ops.len() < 2 || store_ops[0] != load_ptr || store_ops[1] != next_inst.result.raw() {
        return false;
    }

    let bops = ctx.func.inst_raw_operands(&next_inst);
    if bops.len() < 2 {
        return false;
    }
    let rhs_v = if bops[0] == inst.result.raw() {
        ValueId::new(bops[1])
    } else if bops[1] == inst.result.raw() && next_inst.op != Opcode::Sub {
        ValueId::new(bops[0])
    } else {
        return false;
    };
    if rhs_v == inst.result {
        return false;
    }

    let const_rhs = ctx.const_int_val(rhs_v);

    // 1. `inc [addr]` (`add [addr], 1` on i32/i64).
    if next_inst.op == Opcode::Add
        && next_inst.flags == wz_ir::InstFlags::NONE
        && matches!(ty, TypeId::I32 | TypeId::I64)
        && store_pos == next_pos + 1
        && const_rhs == Some(1)
    {
        ctx.folded_rmw_loads.insert(inst.result);
        ctx.folded_rmw_mems.insert(next_inst.result, FoldedRmwMem::Inc);
        return true;
    }

    // 2. Single-bit `bts`/`btr`/`btc [addr], k` on i16/i32/i64.
    if matches!(next_inst.op, Opcode::Or | Opcode::And | Opcode::Xor)
        && matches!(ty, TypeId::I16 | TypeId::I32 | TypeId::I64)
        && let Some(raw_imm) = const_rhs
    {
        let bit_width = match ty {
            TypeId::I16 => 16u32,
            TypeId::I32 => 32u32,
            _ => 64u32,
        };
        let width_mask = if bit_width == 64 {
            u64::MAX
        } else {
            (1u64 << bit_width) - 1
        };
        let imm_m = (raw_imm as u64) & width_mask;
        let bit_match = match next_inst.op {
            Opcode::Or if imm_m.is_power_of_two() => {
                Some((BitMemOp::Set, imm_m.trailing_zeros() as u8))
            }
            Opcode::Xor if imm_m.is_power_of_two() => {
                Some((BitMemOp::Complement, imm_m.trailing_zeros() as u8))
            }
            Opcode::And => {
                let inv = (!imm_m) & width_mask;
                if inv.is_power_of_two() {
                    Some((BitMemOp::Reset, inv.trailing_zeros() as u8))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((bop, bit_idx)) = bit_match
            && u32::from(bit_idx) < bit_width
        {
            ctx.folded_rmw_loads.insert(inst.result);
            ctx.folded_rmw_mems
                .insert(next_inst.result, FoldedRmwMem::Bit(bop, bit_idx));
            return true;
        }
    }

    // 3. General RMW `add`/`sub`/`and`/`or`/`xor [addr], imm32|reg`.
    let folded = if let Some(raw_imm) = const_rhs
        && let Some(imm32) = fit_alu_mem_imm(ty, raw_imm)
    {
        FoldedRmwMem::AluImm(alu_op, imm32)
    } else {
        FoldedRmwMem::AluReg(alu_op, rhs_v)
    };
    ctx.folded_rmw_loads.insert(inst.result);
    ctx.folded_rmw_mems.insert(next_inst.result, folded);
    true
}

/// Lowers a `Store` whose value operand was folded into a read-modify-write memory op.
/// Returns `Ok(true)` if emitted, `Ok(false)` if `val_v` is not a folded RMW op.
pub(super) fn try_lower_folded_rmw_store(
    ctx: &mut LowerCtx<'_>,
    val_v: ValueId,
    ty: TypeId,
    addr: VAddr,
    addr_ops: &[Operand],
) -> Result<bool, CodegenError> {
    let Some(&folded) = ctx.folded_rmw_mems.get(&val_v) else {
        return Ok(false);
    };
    let size = int_gpr_size(ty).ok_or_else(|| {
        CodegenError::new(format!("wz-x86_64: unsupported RMW memory type {ty:?}"))
    })?;
    match folded {
        FoldedRmwMem::Inc => {
            ctx.vcode.push_inst(MKind::IncMem { size, addr }, addr_ops);
        }
        FoldedRmwMem::Bit(op, bit_imm) => {
            ctx.vcode.push_inst(
                MKind::BitMem {
                    op,
                    size,
                    addr,
                    bit_imm,
                },
                addr_ops,
            );
        }
        FoldedRmwMem::AluImm(op, imm) => {
            ctx.vcode.push_inst(
                MKind::AluMem {
                    op,
                    size,
                    addr,
                    imm: Some(imm),
                },
                addr_ops,
            );
        }
        FoldedRmwMem::AluReg(op, rhs_v) => {
            let rhs = ctx.val_reg(rhs_v)?;
            let mut ops = Vec::with_capacity(addr_ops.len() + 1);
            ops.extend_from_slice(addr_ops);
            ops.push(use_any(rhs));
            ctx.vcode.push_inst(
                MKind::AluMem {
                    op,
                    size,
                    addr,
                    imm: None,
                },
                &ops,
            );
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use wz_ir::{FunctionBuilder, FunctionMeta, Module, Signature, TypeId, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    use crate::enc::regs::SymRef;
    use crate::isel::{ModuleInfo, lower_function};
    use crate::vcode::{AluOp, MKind, VCode};
    use crate::{ModuleCtx, compile_module};

    fn compile_vcode(build_fn: impl FnOnce(&mut FunctionBuilder<'_>, wz_ir::ValueId, wz_ir::ValueId)) -> (VCode, Vec<u8>) {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Win64);
        let meta = FunctionMeta::new(target.features);
        let fid = m.define_function("f", sig, Some(meta));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p, x) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        build_fn(&mut b, p, x);
        verify_module(&m).expect("IR verifies");
        let func_syms = vec![SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let mi = ModuleInfo::new(&m, func_syms.clone(), Vec::new(), Vec::new(), 1).with_pic(true);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
        let compiled = compile_module(&m, &ctx).expect("compile_module");
        (lowered.vcode, compiled.functions[0].bytes.clone())
    }

    #[test]
    fn folds_or_mem_reg_and_add_mem_imm_but_skips_reversed_sub() {
        use wz_ir::{InstFlags, Opcode};
        // `[ptr] |= mask` -> single `AluMem { op: Or, imm: None }`, zero `Load`/`Store`.
        let (vc_or, _) = compile_vcode(|b, p, mask| {
            let ld = b.load(p, TypeId::I64, 8);
            let res = b.binop(Opcode::Or, InstFlags::NONE, ld, mask);
            b.store(p, res, 8);
            b.ret(&[]);
        });
        assert!(vc_or.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluMem { op: AluOp::Or, imm: None, .. }
        )));
        assert!(!vc_or.insts.iter().any(|i| matches!(i.kind, MKind::Load { .. } | MKind::Store { .. })));

        // `[ptr] += 7` -> `AluMem { op: Add, imm: Some(7) }`.
        let (vc_add, _) = compile_vcode(|b, p, _| {
            let ld = b.load(p, TypeId::I64, 8);
            let c7 = b.const_int(TypeId::I64, 7);
            let res = b.add(ld, c7);
            b.store(p, res, 8);
            b.ret(&[]);
        });
        assert!(vc_add.insts.iter().any(|i| matches!(
            i.kind,
            MKind::AluMem { op: AluOp::Add, imm: Some(7), .. }
        )));

        // `[ptr] = x - [ptr]` is NOT commutative and MUST NOT fold into `sub [ptr], x`.
        let (vc_sub_rev, _) = compile_vcode(|b, p, x| {
            let ld = b.load(p, TypeId::I64, 8);
            let res = b.sub(x, ld);
            b.store(p, res, 8);
            b.ret(&[]);
        });
        assert!(!vc_sub_rev.insts.iter().any(|i| matches!(i.kind, MKind::AluMem { .. })));
    }

    #[test]
    fn dead_eflags_zero_uses_short_xor_idiom() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::Win64);
        let fid = m.define_function("ret_zero", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let z = b.const_int(TypeId::I64, 0);
        b.ret(&[z]);
        verify_module(&m).unwrap();
        let func_syms = vec![SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&m, &ctx).expect("compile_module");
        // `xor eax, eax; ret` = `31 C0 C3` (3 bytes vs 6 bytes for `mov eax, 0; ret`).
        assert_eq!(compiled.functions[0].bytes, &[0x31, 0xC0, 0xC3]);
    }
}
