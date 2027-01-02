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
use crate::enc::encode::ShiftOp;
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
    ShiftImm(ShiftOp, u8),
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
        TypeId::I64 | TypeId::PTR => Some(GprSize::B64),
        _ => None,
    }
}

#[inline]
fn fit_alu_mem_imm(ty: TypeId, raw: u128) -> Option<i32> {
    match ty {
        TypeId::I8 => Some(i32::from(raw as u8 as i8)),
        TypeId::I16 => Some(i32::from(raw as u16 as i16)),
        TypeId::I32 => Some(raw as u32 as i32),
        TypeId::I64 | TypeId::PTR => i32::try_from(raw as u64 as i64).ok(),
        _ => None,
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum PtrBase {
    Slot(u32),
    Val(ValueId),
}

/// Peels constant `PtrOffset` displacements down to a canonical `(PtrBase, disp)` for
/// sound intra-block non-aliasing checks between a folded RMW load and an intervening store.
fn peel_const_ptr_base(ctx: &LowerCtx<'_>, mut ptr: ValueId) -> (PtrBase, i64) {
    let mut disp = 0i64;
    for _ in 0..4 {
        let def_idx = ctx.func.values[ptr.index()].def;
        if def_idx == u32::MAX {
            return (PtrBase::Val(ptr), disp);
        }
        let def = ctx.func.insts[def_idx as usize];
        match def.op {
            Opcode::AddrOfSlot => return (PtrBase::Slot(u32::from(def.aux)), disp),
            Opcode::PtrOffset => {
                let ops = ctx.func.inst_raw_operands(&def);
                let off_v = ValueId::new(ops[1]);
                let Some(d) = ctx.const_imm32(off_v, ctx.val_ty(off_v)) else {
                    return (PtrBase::Val(ptr), disp);
                };
                let Some(next) = disp.checked_add(i64::from(d)) else {
                    return (PtrBase::Val(ptr), disp);
                };
                disp = next;
                ptr = ValueId::new(ops[0]);
            }
            _ => return (PtrBase::Val(ptr), disp),
        }
    }
    (PtrBase::Val(ptr), disp)
}

/// Returns `true` when `store_inst` provably cannot alias `[load_ptr .. load_ptr + load_bytes)`.
fn store_disjoint_from_load(
    ctx: &LowerCtx<'_>,
    load_ptr: ValueId,
    load_bytes: i64,
    store_inst: Inst,
) -> bool {
    if store_inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
        return false;
    }
    let sops = ctx.func.inst_raw_operands(&store_inst);
    if sops.len() < 2 {
        return false;
    }
    let Some(store_bytes) = ctx.val_ty(ValueId::new(sops[1])).byte_size(8) else {
        return false;
    };
    let (lb, ld) = peel_const_ptr_base(ctx, load_ptr);
    let (sb, sd) = peel_const_ptr_base(ctx, ValueId::new(sops[0]));
    match (lb, sb) {
        (PtrBase::Slot(a), PtrBase::Slot(b)) if a != b => true,
        (a, b) if a == b => {
            let Some(l_end) = ld.checked_add(load_bytes) else {
                return false;
            };
            let Some(s_end) = sd.checked_add(i64::from(store_bytes)) else {
                return false;
            };
            l_end <= sd || s_end <= ld
        }
        _ => false,
    }
}

/// Returns `true` when `mid` can safely execute before a sunk non-volatile `Load(load_ptr)`.
fn can_sink_load_past(
    ctx: &LowerCtx<'_>,
    mid: Inst,
    load_ptr: ValueId,
    load_bytes: i64,
) -> bool {
    if is_pure_const_op(mid.op) || super::scalar::scalar_w3a::is_pure_non_mem_mid_op(ctx, mid) {
        return true;
    }
    match mid.op {
        Opcode::Load => !mid.flags.contains(wz_ir::InstFlags::VOLATILE),
        Opcode::Store => store_disjoint_from_load(ctx, load_ptr, load_bytes, mid),
        _ => false,
    }
}

/// Attempts to fold a single-use non-volatile scalar `Load` (`inst` at `load_pos`) paired
/// with a single-use scalar integer ALU or `PtrOffset` and a matching non-volatile `Store`
/// in the same block (allowing bounded intervening pure ops, non-volatile loads, and
/// provably-disjoint stores) into one `IncMem` / `BitMem` / `AluMem` instruction.
/// Returns `true` if folded (recording the load in `ctx.folded_rmw_loads` and the ALU
/// result in `ctx.folded_rmw_mems`).
pub(super) fn try_fold_rmw_mem(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    inst_ids: &[InstId],
    load_pos: usize,
    term_idx: usize,
) -> bool {
    const MAX_SCAN: usize = 12;
    let ty = ctx.result_ty(inst);
    let Some(gpr_sz) = int_gpr_size(ty) else {
        return false;
    };
    let load_bytes = i64::from(gpr_sz.bytes());
    let load_ptr_raw = ctx.func.inst_raw_operands(&inst)[0];
    let load_ptr = ValueId::new(load_ptr_raw);

    // 1. Scan forward from `load_pos + 1` to locate the sole ALU/`PtrOffset` consumer of `inst`.
    let alu_limit = (load_pos + 1 + MAX_SCAN).min(term_idx);
    let mut alu_pos = None;
    for (p, &iid) in inst_ids.iter().enumerate().take(alu_limit).skip(load_pos + 1) {
        let cand = ctx.func.insts[iid.index()];
        let cops = ctx.func.inst_raw_operands(&cand);
        if cops.contains(&inst.result.raw()) {
            alu_pos = Some(p);
            break;
        }
        if !can_sink_load_past(ctx, cand, load_ptr, load_bytes) {
            return false;
        }
    }
    let Some(alu_pos) = alu_pos else {
        return false;
    };
    let next_inst = ctx.func.insts[inst_ids[alu_pos].index()];
    if !next_inst.result.is_valid() || ctx.total_uses[next_inst.result.index()] != 1 {
        return false;
    }
    enum RmwOp { Alu(AluOp), Shift(ShiftOp) }
    let rmw_op = match next_inst.op {
        Opcode::Add => RmwOp::Alu(AluOp::Add),
        Opcode::Sub => RmwOp::Alu(AluOp::Sub),
        Opcode::And => RmwOp::Alu(AluOp::And),
        Opcode::Or => RmwOp::Alu(AluOp::Or),
        Opcode::Xor => RmwOp::Alu(AluOp::Xor),
        Opcode::PtrOffset if ty == TypeId::PTR => RmwOp::Alu(AluOp::Add),
        Opcode::Shl if ty != TypeId::PTR => RmwOp::Shift(ShiftOp::Shl),
        Opcode::LShr if ty != TypeId::PTR => RmwOp::Shift(ShiftOp::Shr),
        Opcode::AShr if ty != TypeId::PTR => RmwOp::Shift(ShiftOp::Sar),
        _ => return false,
    };

    let bops = ctx.func.inst_raw_operands(&next_inst);
    if bops.len() < 2 {
        return false;
    }
    let rhs_v = if bops[0] == inst.result.raw() {
        ValueId::new(bops[1])
    } else if bops[1] == inst.result.raw()
        && !matches!(
            next_inst.op,
            Opcode::Sub | Opcode::PtrOffset | Opcode::Shl | Opcode::LShr | Opcode::AShr
        )
    {
        ValueId::new(bops[0])
    } else {
        return false;
    };
    if rhs_v == inst.result {
        return false;
    }
    if next_inst.op == Opcode::PtrOffset
        && ctx.val_ty(rhs_v) != TypeId::I64
        && ctx.const_imm32(rhs_v, ctx.val_ty(rhs_v)).is_none()
    {
        return false;
    }

    // 2. Scan forward from `alu_pos + 1` to locate the sole matching non-volatile `Store`.
    let store_limit = (alu_pos + 1 + MAX_SCAN).min(term_idx);
    let mut store_pos = None;
    for (p, &iid) in inst_ids.iter().enumerate().take(store_limit).skip(alu_pos + 1) {
        let cand = ctx.func.insts[iid.index()];
        if cand.op == Opcode::Store {
            let sops = ctx.func.inst_raw_operands(&cand);
            if sops.len() >= 2 && sops[1] == next_inst.result.raw() {
                if !cand.flags.contains(wz_ir::InstFlags::VOLATILE) && sops[0] == load_ptr_raw {
                    store_pos = Some(p);
                }
                break;
            }
        }
        if !can_sink_load_past(ctx, cand, load_ptr, load_bytes) {
            return false;
        }
    }
    if store_pos.is_none() {
        return false;
    }

    let const_rhs = ctx.const_int_val(rhs_v);

    // 0. Shift-by-immediate RMW (`shl`/`shr`/`sar [addr], imm8`) on i8/i16/i32/i64.
    let alu_op = match rmw_op {
        RmwOp::Alu(op) => op,
        RmwOp::Shift(shift_op) => {
            let max_bits = u128::from(gpr_sz.bytes()) * 8;
            let Some(c) = const_rhs.filter(|&c| c >= 1 && c < max_bits) else {
                return false;
            };
            ctx.folded_rmw_loads.insert(inst.result);
            ctx.folded_rmw_mems
                .insert(next_inst.result, FoldedRmwMem::ShiftImm(shift_op, c as u8));
            return true;
        }
    };

    // 1. `inc [addr]` (`add [addr], 1` on i32/i64/ptr).
    if matches!(next_inst.op, Opcode::Add | Opcode::PtrOffset)
        && next_inst.flags == wz_ir::InstFlags::NONE
        && matches!(ty, TypeId::I32 | TypeId::I64 | TypeId::PTR)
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
    ctx.flush_carry_before_clobber();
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
                    lock: false,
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
                    lock: false,
                },
                &ops,
            );
        }
        FoldedRmwMem::ShiftImm(op, imm) => {
            ctx.vcode.push_inst(MKind::ShiftMem { op, size, addr, imm }, addr_ops);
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

    #[test]
    fn folds_shift_mem_imm_for_byte_shr1_and_skips_variable_shift() {
        use crate::enc::encode::ShiftOp;
        use crate::enc::regs::GprSize;
        use wz_ir::{InstFlags, Opcode};
        // `*[ptr: *mut u8] >>= 1` -> single `shr byte ptr [rcx], 1` (`D0 29 C3`), zero Load/Store.
        let (vc_shr1, bytes_shr1) = compile_vcode(|b, p, _| {
            let ld = b.load(p, TypeId::I8, 1);
            let c1 = b.const_int(TypeId::I8, 1);
            let res = b.binop(Opcode::LShr, InstFlags::NONE, ld, c1);
            b.store(p, res, 1);
            b.ret(&[]);
        });
        assert!(vc_shr1.insts.iter().any(|i| matches!(
            i.kind,
            MKind::ShiftMem { op: ShiftOp::Shr, size: GprSize::B8, imm: 1, .. }
        )));
        assert!(!vc_shr1.insts.iter().any(|i| matches!(i.kind, MKind::Load { .. } | MKind::Store { .. })));
        assert_eq!(bytes_shr1, &[0xD0, 0x29, 0xC3]);

        // Variable shift `*[ptr] <<= x` must NOT fold into ShiftMem.
        let (vc_var, _) = compile_vcode(|b, p, x| {
            let ld = b.load(p, TypeId::I64, 8);
            let res = b.binop(Opcode::Shl, InstFlags::NONE, ld, x);
            b.store(p, res, 8);
            b.ret(&[]);
        });
        assert!(!vc_var.insts.iter().any(|i| matches!(i.kind, MKind::ShiftMem { .. })));
    }
}
