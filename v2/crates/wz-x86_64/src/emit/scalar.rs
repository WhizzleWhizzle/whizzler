//! Scalar integer, floating-point, atomic, and control-flow machine-code
//! emission (`07-wz-x86_64.md` §3–§5).
//!
//! Handles every non-SIMD [`MKind`] variant in [`crate::vcode`]:
//! - Integer ALU (`AluRR`/`AluRI`/`UnaryR`/`ImulWide`/`DivRem`/`MovImm`/`MovExtend`)
//! - BMI1 / BMI2 flag-preserving bit-manipulation (`Bmi1`/`Bmi2`)
//! - Zero-roundtrip `EFLAGS.CF` carry/borrow chains (`AddCarry`/`SubBorrow`/`MaterializeCarry`/`RestoreCarry`)
//! - Comparisons, flags, conditional set & move (`Cmp`/`Test`/`Ucomi`/`SetCc`/`CmovCc`)
//! - Scalar IEEE-754 SSE/AVX FP & conversions (`ScalarFp`/`ScalarCvt`)
//! - Memory, effective addresses, and `LOCK` atomics (`Load`/`Store`/`LockRmw`/`LockCmpXchg`/`Fence`/`Lea*`)
//! - Calls, tail calls, fallthrough-eliding branches, peeled-outlier PIC jump tables,
//!   returns, traps, `CPUID`/`XGETBV` probes, `vzeroupper`, and allocator pseudos.

use wz_ir::{AtomicOrder, AtomicRmwOp, BlockId};
use wz_regalloc::{Inst, PReg};

use crate::CodegenError;
use crate::abi::AbiKind;
use crate::enc::Assembler;
use crate::enc::EvexConfig;
use crate::enc::encode::{AluOp as EncAluOp, ShiftOp};
use crate::enc::regs::{
    Cc, Gpr, GprRm, GprSize, HighByteGpr, LabelId, Mem, Scale, SymRef, SymReloc, VecReg, VecRm,
    VecWidth,
};
use crate::regs::{SCRATCH_GPR_EMIT, SCRATCH_VEC_IDX, gpr_of, preg_class, vec_reg_of};
use crate::vcode::{
    AluOp, AsmBinOp, AsmInst, AsmOperand, AsmPrefixes, AsmRegRef, AsmUnOp, AsmVecBinImmOp,
    AsmVecBinOp, AsmVecRegRef, AsmVecTernImmOp, AsmVecTernOp, AsmZeroOp, Bmi1Op, Bmi2Op,
    InlineAsmData, MBlock, MKind, ScalarCvtKind, ScalarFpOp, Switch128Data, SwitchJumpTableData,
    TlsModel, UnaryOp, VAddr, VCode,
};

use super::{
    EmitConfig, EmitCtx, PendingSwCfiEvent, emit_epilogue, emit_epilogue_teardown, emit_lea_sym,
    emit_mov_imm_gpr, emit_reg_move, emit_slot_addr_into, emit_vec_load_unaligned, emit_vec_move,
    emit_vec_zero,
    emit_vec_store_unaligned, gpr_op, reg_of, resolve_vaddr, vec_op,
};

/// Emits one non-SIMD machine instruction into `asm`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_scalar_inst(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    kind: &MKind,
    next_block: Option<MBlock>,
    invoke_state: Option<i32>,
    invoke_spans: &mut Vec<(LabelId, LabelId, i32)>,
    itanium_invoke: Option<(BlockId, MBlock)>,
    itanium_sites: &mut Vec<(LabelId, LabelId, BlockId, MBlock)>,
    is_fast_ret_block: bool,
    emit_sw_epilogue_cfi: bool,
    pending_sw_cfi: &mut Vec<PendingSwCfiEvent>,
) -> Result<(), CodegenError> {
    match kind {
        // --- Zero-code pseudos & register moves ---
        MKind::Nop | MKind::FixedDefs | MKind::FixedUses => Ok(()),
        MKind::Copy => emit_copy(asm, ctx, inst),

        // --- Scalar ALU, Immediates, Extensions, BMI1/BMI2 & Carry Chains ---
        MKind::AluRR { op, size } => emit_alu_rr(asm, ctx, inst, *op, *size),
        MKind::AluRI { op, size, imm } => emit_alu_ri(asm, ctx, inst, *op, *size, *imm),
        MKind::UnaryR { op, size } => emit_unary(asm, ctx, inst, *op, *size),
        MKind::DoubleShiftCl { left, size } => emit_double_shift_cl(asm, ctx, inst, *left, *size),
        MKind::ImulWide { signed, size } => emit_imul_wide(asm, ctx, inst, *signed, *size),
        MKind::DivRem { signed, size } => emit_div_rem(asm, ctx, inst, *signed, *size),
        MKind::DivRem128 { signed, want_rem } => emit_div_rem_128(asm, *signed, *want_rem),
        MKind::InlineFill { len, byte } => emit_inline_fill(asm, ctx, inst, *len, *byte),
        MKind::InlineFillDyn { byte } => emit_inline_fill_dyn(asm, ctx, inst, *byte),
        MKind::InlineCopy { len, overlap_safe } => {
            emit_inline_copy(asm, ctx, inst, *len, *overlap_safe)
        }
        MKind::InlineCopyDyn { sym } => emit_inline_copy_dyn(asm, ctx, inst, *sym),
        MKind::MovImm { size, imm } => {
            let dst = def_gpr(ctx, inst, 0)?;
            emit_mov_imm_gpr(asm, *size, dst, *imm);
            Ok(())
        }
        MKind::MovExtend {
            src_size,
            dst_size,
            signed,
        } => {
            let src = use_gpr(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            emit_mov_extend_rr(asm, *src_size, *dst_size, *signed, dst, src)
        }
        MKind::Bmi1 { op, size } => emit_bmi1(asm, ctx, inst, *op, *size),
        MKind::Bmi2 { op, size } => emit_bmi2(asm, ctx, inst, *op, *size),
        MKind::AddCarry {
            size,
            carry_in,
            carry_out: _,
        } => emit_add_carry(asm, ctx, inst, *size, carry_in.is_some()),
        MKind::SubBorrow {
            size,
            borrow_in,
            borrow_out: _,
        } => emit_sub_borrow(asm, ctx, inst, *size, borrow_in.is_some()),
        MKind::MaterializeCarry { token: _ } => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.setcc(Cc::B, GprRm::Reg(dst))?;
            asm.movzx(GprSize::B32, dst, GprSize::B8, GprRm::Reg(dst))?;
            Ok(())
        }
        MKind::RestoreCarry { token: _ } => {
            let src = use_gpr(ctx, inst, 0)?;
            asm.bt_ri(GprSize::B32, GprRm::Reg(src), 0)?;
            Ok(())
        }

        // --- Comparisons, Flags, Conditional Set / Move ---
        MKind::Cmp { size, imm } => match *imm {
            Some(0) => {
                let lhs = use_gpr(ctx, inst, 0)?;
                asm.test_rr(*size, lhs, lhs)?;
                Ok(())
            }
            Some(v) => {
                let lhs = use_gpr(ctx, inst, 0)?;
                asm.alu_ri(EncAluOp::Cmp, *size, GprRm::Reg(lhs), v)?;
                Ok(())
            }
            None => {
                let lhs = use_gpr(ctx, inst, 0)?;
                let rhs = use_gpr(ctx, inst, 1)?;
                asm.alu_rr(EncAluOp::Cmp, *size, lhs, rhs)?;
                Ok(())
            }
        },
        MKind::CmpMemImm { size, addr, imm } => {
            let mem = resolve_vaddr(*addr, ctx.alloc, inst, ctx.frame)?;
            asm.alu_ri(EncAluOp::Cmp, *size, GprRm::Mem(mem), *imm)?;
            Ok(())
        }
        MKind::Test { size, imm } => match *imm {
            Some(v) => {
                let lhs = use_gpr(ctx, inst, 0)?;
                asm.test_ri(*size, GprRm::Reg(lhs), v)?;
                Ok(())
            }
            None => {
                let lhs = use_gpr(ctx, inst, 0)?;
                let rhs = use_gpr(ctx, inst, 1)?;
                asm.test_rr(*size, lhs, rhs)?;
                Ok(())
            }
        },
        MKind::Ucomi { double } => {
            let (lhs, _) = use_vec(ctx, inst, 0)?;
            let (rhs, _) = use_vec(ctx, inst, 1)?;
            if *double {
                asm.ucomisd(lhs, VecRm::Reg(rhs))?;
            } else {
                asm.ucomiss(lhs, VecRm::Reg(rhs))?;
            }
            Ok(())
        }
        MKind::SetCc { cc } => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.setcc(*cc, GprRm::Reg(dst))?;
            asm.movzx(GprSize::B32, dst, GprSize::B8, GprRm::Reg(dst))?;
            Ok(())
        }
        MKind::CmovCc { cc, size } => emit_cmov(asm, ctx, inst, *cc, *size),

        // --- Scalar Floating-Point & Conversions ---
        MKind::ScalarFp { op, double } => emit_scalar_fp(asm, ctx, inst, *op, *double),
        MKind::ScalarCvt { kind } => emit_scalar_cvt(asm, ctx, inst, *kind),
        MKind::FpToInt128 { double, signed } => emit_fp_to_int_128(asm, *double, *signed),
        MKind::Int128ToFp { double, signed } => emit_int_128_to_fp(asm, *double, *signed),

        // --- Memory, Effective Addresses & Atomics ---
        MKind::Load { size, signed, addr } => emit_load(asm, ctx, inst, *size, *signed, *addr),
        MKind::Store { size, addr } => emit_store(asm, ctx, inst, *size, *addr),
        MKind::IncMem { size, addr } => {
            let mem = resolve_vaddr(*addr, ctx.alloc, inst, ctx.frame)?;
            asm.inc_rm(*size, GprRm::Mem(mem))?;
            Ok(())
        }
        MKind::LockRmw {
            op,
            size,
            order: _,
            addr,
        } => emit_lock_rmw(asm, ctx, inst, *op, *size, *addr),
        MKind::LockCmpXchg {
            size,
            success: _,
            failure: _,
            weak: _,
            addr,
        } => emit_lock_cmpxchg(asm, ctx, inst, *size, *addr),
        MKind::LockCmpXchg16B { addr } => emit_lock_cmpxchg16b(asm, ctx, inst, *addr),
        MKind::LockStore16B { addr } => emit_lock_store16b(asm, ctx, inst, *addr),
        MKind::Fence { order } => {
            if *order == AtomicOrder::SeqCst {
                asm.mfence();
            }
            Ok(())
        }
        MKind::LeaSlot { slot, addend } => {
            let dst = def_gpr(ctx, inst, 0)?;
            emit_slot_addr_into(asm, dst, ctx.frame, *slot, *addend)
        }
        MKind::LeaSym { sym, reloc, addend } => {
            let dst = def_gpr(ctx, inst, 0)?;
            emit_lea_sym(asm, dst, *sym, *reloc, *addend)
        }
        MKind::LeaRip { label, addend } => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.lea(
                GprSize::B64,
                dst,
                Mem::RipLabel {
                    label: *label,
                    addend: *addend,
                },
            )?;
            Ok(())
        }
        MKind::LeaMem { addr } => {
            let dst = def_gpr(ctx, inst, 0)?;
            let mem = resolve_vaddr(*addr, ctx.alloc, inst, ctx.frame)?;
            asm.lea(GprSize::B64, dst, mem)?;
            Ok(())
        }
        MKind::TlsAddr { sym, model } => emit_tls_addr(asm, ctx, inst, *sym, *model),

        // --- Calls & Control-Flow Terminators ---
        MKind::CallDirect { sym, cc: _ } => {
            emit_call_vzeroupper_if_needed(asm, ctx, inst);
            if let Some(eh_state) = invoke_state {
                let start_lbl = asm.create_label();
                asm.bind_label(start_lbl);
                asm.call_sym(*sym);
                // Trailing 1-byte NOP guarantees the saved return address lies strictly inside
                // `[start_lbl, end_lbl)` for MSVC `__CxxFrameHandler3::StateFromIp`.
                asm.nop_len(1);
                let end_lbl = asm.create_label();
                asm.bind_label(end_lbl);
                invoke_spans.push((start_lbl, end_lbl, eh_state));
            } else {
                asm.call_sym(*sym);
            }
            Ok(())
        }
        MKind::CallIndirect { cc: _ } => {
            let callee = use_gpr(ctx, inst, 0)?;
            emit_call_vzeroupper_if_needed(asm, ctx, inst);
            if let Some(eh_state) = invoke_state {
                let start_lbl = asm.create_label();
                asm.bind_label(start_lbl);
                asm.call_reg(callee);
                asm.nop_len(1);
                let end_lbl = asm.create_label();
                asm.bind_label(end_lbl);
                invoke_spans.push((start_lbl, end_lbl, eh_state));
            } else {
                asm.call_reg(callee);
            }
            Ok(())
        }
        MKind::InvokeDirect {
            sym,
            cc: _,
            normal,
            unwind: _,
        } => {
            emit_call_vzeroupper_if_needed(asm, ctx, inst);
            let start_lbl = asm.create_marker_label();
            asm.bind_label(start_lbl);
            asm.call_sym(*sym);
            if invoke_state.is_some() {
                asm.nop_len(1);
            }
            let end_lbl = asm.create_marker_label();
            asm.bind_label(end_lbl);
            if let Some(eh_state) = invoke_state {
                invoke_spans.push((start_lbl, end_lbl, eh_state));
            }
            if let Some((uw_ir, uw_m)) = itanium_invoke {
                itanium_sites.push((start_lbl, end_lbl, uw_ir, uw_m));
            }
            if Some(*normal) != next_block {
                let lbl = block_label(ctx.block_labels, *normal)?;
                asm.jmp_label(lbl);
            }
            Ok(())
        }
        MKind::InvokeIndirect {
            cc: _,
            normal,
            unwind: _,
        } => {
            let callee = use_gpr(ctx, inst, 0)?;
            emit_call_vzeroupper_if_needed(asm, ctx, inst);
            let start_lbl = asm.create_marker_label();
            asm.bind_label(start_lbl);
            asm.call_reg(callee);
            if invoke_state.is_some() {
                asm.nop_len(1);
            }
            let end_lbl = asm.create_marker_label();
            asm.bind_label(end_lbl);
            if let Some(eh_state) = invoke_state {
                invoke_spans.push((start_lbl, end_lbl, eh_state));
            }
            if let Some((uw_ir, uw_m)) = itanium_invoke {
                itanium_sites.push((start_lbl, end_lbl, uw_ir, uw_m));
            }
            if Some(*normal) != next_block {
                let lbl = block_label(ctx.block_labels, *normal)?;
                asm.jmp_label(lbl);
            }
            Ok(())
        }
        MKind::TailCallDirect {
            sym,
            cc: _,
            passes_wide_avx,
        } => {
            emit_epilogue_teardown(asm, ctx.vcode, ctx.frame, ctx.cfg, *passes_wide_avx)?;
            if emit_sw_epilogue_cfi {
                let enter_lbl = asm.create_marker_label();
                asm.bind_label(enter_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::EnterEntryState { label: enter_lbl });
                asm.jmp_sym(*sym);
                let leave_lbl = asm.create_marker_label();
                asm.bind_label(leave_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::LeaveEntryState { label: leave_lbl });
            } else {
                asm.jmp_sym(*sym);
            }
            Ok(())
        }
        MKind::TailCallIndirect {
            cc: _,
            target_reg,
            passes_wide_avx,
        } => {
            emit_epilogue_teardown(asm, ctx.vcode, ctx.frame, ctx.cfg, *passes_wide_avx)?;
            if emit_sw_epilogue_cfi {
                let enter_lbl = asm.create_marker_label();
                asm.bind_label(enter_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::EnterEntryState { label: enter_lbl });
                asm.jmp_reg(*target_reg);
                let leave_lbl = asm.create_marker_label();
                asm.bind_label(leave_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::LeaveEntryState { label: leave_lbl });
            } else {
                asm.jmp_reg(*target_reg);
            }
            Ok(())
        }
        MKind::Jmp { target } => {
            if Some(*target) != next_block {
                let lbl = block_label(ctx.block_labels, *target)?;
                asm.jmp_label(lbl);
            }
            Ok(())
        }
        MKind::Jcc {
            cc,
            taken,
            not_taken,
        } => {
            if Some(*not_taken) == next_block {
                asm.jcc_label(*cc, block_label(ctx.block_labels, *taken)?);
            } else if Some(*taken) == next_block {
                asm.jcc_label(cc.invert(), block_label(ctx.block_labels, *not_taken)?);
            } else {
                asm.jcc_label(*cc, block_label(ctx.block_labels, *taken)?);
                asm.jmp_label(block_label(ctx.block_labels, *not_taken)?);
            }
            Ok(())
        }
        MKind::SwitchJumpTable(data) => emit_switch_jump_table(asm, ctx, inst, data, next_block),
        MKind::Switch128(data) => emit_switch_128(asm, ctx, inst, data, next_block),
        MKind::Ret => {
            if is_fast_ret_block {
                if ctx.vcode.uses_wide_avx
                    && !ctx.cfg.returns_wide_avx
                    && ctx.cfg.features.supports_avx()
                {
                    asm.vzeroupper();
                }
                asm.ret();
                Ok(())
            } else if emit_sw_epilogue_cfi {
                emit_epilogue_teardown(asm, ctx.vcode, ctx.frame, ctx.cfg, false)?;
                let enter_lbl = asm.create_marker_label();
                asm.bind_label(enter_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::EnterEntryState { label: enter_lbl });
                asm.ret();
                let leave_lbl = asm.create_marker_label();
                asm.bind_label(leave_lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::LeaveEntryState { label: leave_lbl });
                Ok(())
            } else {
                emit_epilogue(asm, ctx.vcode, ctx.frame, ctx.cfg)
            }
        }
        MKind::SehCatchRet {
            parent_sym,
            target_offset,
        } => {
            asm.lea(
                GprSize::B64,
                Gpr::Rax,
                Mem::rip_sym(*parent_sym, SymReloc::PcRel, *target_offset),
            )?;
            emit_epilogue(asm, ctx.vcode, ctx.frame, ctx.cfg)
        }
        MKind::Trap { code: _ } | MKind::Ud2 => {
            asm.ud2();
            Ok(())
        }

        // --- Runtime Feature Probe & AVX Hygiene ---
        MKind::CpuidXgetbvProbe {
            leaf,
            subleaf,
            read_xcr0,
        } => emit_cpuid_xgetbv_probe(asm, *leaf, *subleaf, *read_xcr0),
        MKind::Vzeroupper => {
            if ctx.cfg.features.supports_avx() {
                asm.vzeroupper();
            }
            Ok(())
        }
        MKind::InlineAsm(data) => emit_inline_asm(asm, ctx, inst, data),

        // --- SIMD variants must have been handled by `emit::simd` ---
        MKind::VecArith { .. }
        | MKind::VecCmp { .. }
        | MKind::VecShuffle { .. }
        | MKind::VecMovemask { .. }
        | MKind::VecExtractLane { .. }
        | MKind::VecInsertLane { .. }
        | MKind::VecSplat { .. }
        | MKind::VecReduce { .. }
        | MKind::VecPopcnt { .. }
        | MKind::VecUDot { .. }
        | MKind::VecSDot { .. }
        | MKind::VecMaddWD { .. }
        | MKind::VecSadZero { .. }
        | MKind::VecSelect { .. }
        | MKind::VecLoad { .. }
        | MKind::VecStore { .. }
        | MKind::VecMaskedLoad { .. }
        | MKind::VecMaskedStore { .. }
        | MKind::VecConst { .. } => Err(CodegenError::new(format!(
            "wz-x86_64: SIMD instruction {kind:?} was not handled by emit::simd"
        ))),
    }
}

// =============================================================================
// Operand lookup helpers (order-independent over `[Use.., Def..]` vs `[Def.., Use..]`)
// =============================================================================

fn nth_def_idx(vcode: &VCode, inst: Inst, n: usize) -> Result<usize, CodegenError> {
    let mut seen = 0usize;
    for (idx, op) in vcode.inst_ops(inst).iter().enumerate() {
        if op.is_def() {
            if seen == n {
                return Ok(idx);
            }
            seen += 1;
        }
    }
    Err(CodegenError::new(format!(
        "wz-x86_64: inst {} missing def operand #{n}",
        inst.0
    )))
}

fn nth_use_idx(vcode: &VCode, inst: Inst, n: usize) -> Result<usize, CodegenError> {
    let mut seen = 0usize;
    for (idx, op) in vcode.inst_ops(inst).iter().enumerate() {
        if op.is_use() {
            if seen == n {
                return Ok(idx);
            }
            seen += 1;
        }
    }
    Err(CodegenError::new(format!(
        "wz-x86_64: inst {} missing use operand #{n}",
        inst.0
    )))
}

fn def_preg(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<PReg, CodegenError> {
    let idx = nth_def_idx(ctx.vcode, inst, n)?;
    reg_of(ctx.alloc, inst, idx)
}

fn use_preg(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<PReg, CodegenError> {
    let idx = nth_use_idx(ctx.vcode, inst, n)?;
    reg_of(ctx.alloc, inst, idx)
}

fn def_gpr(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<Gpr, CodegenError> {
    let idx = nth_def_idx(ctx.vcode, inst, n)?;
    gpr_op(ctx.alloc, inst, idx)
}

fn use_gpr(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<Gpr, CodegenError> {
    let idx = nth_use_idx(ctx.vcode, inst, n)?;
    gpr_op(ctx.alloc, inst, idx)
}

fn def_vec(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<(VecReg, VecWidth), CodegenError> {
    let idx = nth_def_idx(ctx.vcode, inst, n)?;
    vec_op(ctx.alloc, inst, idx)
}

fn use_vec(ctx: &EmitCtx<'_>, inst: Inst, n: usize) -> Result<(VecReg, VecWidth), CodegenError> {
    let idx = nth_use_idx(ctx.vcode, inst, n)?;
    vec_op(ctx.alloc, inst, idx)
}

fn all_use_gprs(ctx: &EmitCtx<'_>, inst: Inst) -> Result<Vec<Gpr>, CodegenError> {
    let mut out = Vec::new();
    for (idx, op) in ctx.vcode.inst_ops(inst).iter().enumerate() {
        if op.is_use() {
            out.push(gpr_op(ctx.alloc, inst, idx)?);
        }
    }
    Ok(out)
}

fn all_def_gprs(ctx: &EmitCtx<'_>, inst: Inst) -> Result<Vec<Gpr>, CodegenError> {
    let mut out = Vec::new();
    for (idx, op) in ctx.vcode.inst_ops(inst).iter().enumerate() {
        if op.is_def() {
            out.push(gpr_op(ctx.alloc, inst, idx)?);
        }
    }
    Ok(out)
}

fn is_vaddr_op(addr: VAddr, op_idx: usize) -> bool {
    match addr {
        VAddr::BaseDisp { base_op, .. } => op_idx == usize::from(base_op),
        VAddr::BaseIndexDisp {
            base_op, index_op, ..
        } => op_idx == usize::from(base_op) || op_idx == usize::from(index_op),
        VAddr::FrameSlot { .. }
        | VAddr::OutArg { .. }
        | VAddr::InArg { .. }
        | VAddr::RipLabel { .. }
        | VAddr::RipSym { .. } => false,
    }
}

fn non_addr_use_pregs(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    addr: VAddr,
) -> Result<Vec<PReg>, CodegenError> {
    let mut out = Vec::new();
    for (idx, op) in ctx.vcode.inst_ops(inst).iter().enumerate() {
        if op.is_use() && !is_vaddr_op(addr, idx) {
            out.push(reg_of(ctx.alloc, inst, idx)?);
        }
    }
    Ok(out)
}

fn block_label(labels: &[LabelId], target: MBlock) -> Result<LabelId, CodegenError> {
    labels.get(target as usize).copied().ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: branch target block {target} out of bounds (len {})",
            labels.len()
        ))
    })
}

fn mem_uses_reg(mem: &Mem, reg: Gpr) -> bool {
    match *mem {
        Mem::Base { base, .. } => base == reg,
        Mem::BaseIndex { base, index, .. } => base == reg || index == reg,
        Mem::IndexDisp { index, .. } => index == reg,
        Mem::RipLabel { .. } | Mem::RipSym { .. } => false,
    }
}

fn adjust_rsp_mem(mem: Mem, delta: i32) -> Result<Mem, CodegenError> {
    match mem {
        Mem::Base {
            base: Gpr::Rsp,
            disp,
            seg,
        } => Ok(Mem::Base {
            base: Gpr::Rsp,
            disp: disp.checked_add(delta).ok_or_else(|| {
                CodegenError::new("wz-x86_64: rsp-relative memory displacement overflow".to_owned())
            })?,
            seg,
        }),
        Mem::BaseIndex {
            base: Gpr::Rsp,
            index,
            scale,
            disp,
            seg,
        } => Ok(Mem::BaseIndex {
            base: Gpr::Rsp,
            index,
            scale,
            disp: disp.checked_add(delta).ok_or_else(|| {
                CodegenError::new("wz-x86_64: rsp-relative memory displacement overflow".to_owned())
            })?,
            seg,
        }),
        other => Ok(other),
    }
}

// =============================================================================
// Copy, ALU, Shifts, Unary, Multiply/Divide, BMI1/BMI2 & Carry Chains
// =============================================================================

fn emit_copy(asm: &mut Assembler, ctx: &EmitCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let src = use_preg(ctx, inst, 0)?;
    let dst = def_preg(ctx, inst, 0)?;
    let class = preg_class(dst)
        .ok_or_else(|| CodegenError::new(format!("wz-x86_64: invalid copy dst {dst}")))?;
    emit_reg_move(asm, ctx.cfg, src, dst, class)
}

fn map_enc_alu(op: AluOp) -> Option<EncAluOp> {
    match op {
        AluOp::Add => Some(EncAluOp::Add),
        AluOp::Sub => Some(EncAluOp::Sub),
        AluOp::And => Some(EncAluOp::And),
        AluOp::Or => Some(EncAluOp::Or),
        AluOp::Xor => Some(EncAluOp::Xor),
        _ => None,
    }
}

fn map_shift_op(op: AluOp) -> Option<ShiftOp> {
    match op {
        AluOp::Shl => Some(ShiftOp::Shl),
        AluOp::Shr => Some(ShiftOp::Shr),
        AluOp::Sar => Some(ShiftOp::Sar),
        AluOp::Rol => Some(ShiftOp::Rol),
        AluOp::Ror => Some(ShiftOp::Ror),
        _ => None,
    }
}

fn emit_two_addr_alu(
    asm: &mut Assembler,
    enc_op: EncAluOp,
    size: GprSize,
    dst: Gpr,
    lhs: Gpr,
    rhs: Gpr,
    commutative: bool,
) -> Result<(), CodegenError> {
    if dst == lhs {
        asm.alu_rr(enc_op, size, dst, rhs)?;
    } else if dst != rhs {
        asm.mov_rr(GprSize::B64, dst, lhs)?;
        asm.alu_rr(enc_op, size, dst, rhs)?;
    } else if commutative {
        asm.alu_rr(enc_op, size, dst, lhs)?;
    } else {
        asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, rhs)?;
        asm.mov_rr(GprSize::B64, dst, lhs)?;
        asm.alu_rr(enc_op, size, dst, SCRATCH_GPR_EMIT)?;
    }
    Ok(())
}

fn emit_alu_rr(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AluOp,
    size: GprSize,
) -> Result<(), CodegenError> {
    let lhs = use_gpr(ctx, inst, 0)?;
    let rhs = use_gpr(ctx, inst, 1)?;
    let dst = def_gpr(ctx, inst, 0)?;

    if let Some(enc_op) = map_enc_alu(op) {
        let commutative = !matches!(op, AluOp::Sub);
        return emit_two_addr_alu(asm, enc_op, size, dst, lhs, rhs, commutative);
    }

    if op == AluOp::Imul {
        let imul_size = if size == GprSize::B8 {
            GprSize::B32
        } else {
            size
        };
        if dst == lhs {
            asm.imul_rr(imul_size, dst, GprRm::Reg(rhs))?;
        } else if dst == rhs {
            asm.imul_rr(imul_size, dst, GprRm::Reg(lhs))?;
        } else {
            asm.mov_rr(GprSize::B64, dst, lhs)?;
            asm.imul_rr(imul_size, dst, GprRm::Reg(rhs))?;
        }
        return Ok(());
    }

    if let Some(shift_op) = map_shift_op(op) {
        if rhs == Gpr::Rcx {
            if dst == lhs {
                asm.shift_cl(shift_op, size, GprRm::Reg(dst))?;
            } else if dst == Gpr::Rcx {
                asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, lhs)?;
                asm.shift_cl(shift_op, size, GprRm::Reg(SCRATCH_GPR_EMIT))?;
                asm.mov_rr(GprSize::B64, dst, SCRATCH_GPR_EMIT)?;
            } else {
                asm.mov_rr(GprSize::B64, dst, lhs)?;
                asm.shift_cl(shift_op, size, GprRm::Reg(dst))?;
            }
            return Ok(());
        }
        // Fallback to BMI2 flag-preserving 3-operand shifts if enabled and rhs != rcx.
        if ctx.cfg.features.bmi2 && matches!(size, GprSize::B32 | GprSize::B64) {
            match op {
                AluOp::Shl => {
                    asm.shlx(size, dst, GprRm::Reg(lhs), rhs)?;
                    return Ok(());
                }
                AluOp::Shr => {
                    asm.shrx(size, dst, GprRm::Reg(lhs), rhs)?;
                    return Ok(());
                }
                AluOp::Sar => {
                    asm.sarx(size, dst, GprRm::Reg(lhs), rhs)?;
                    return Ok(());
                }
                _ => {}
            }
        }
        return Err(CodegenError::new(format!(
            "wz-x86_64: variable shift {op:?} requires shift count in rcx (got {rhs})"
        )));
    }

    Err(CodegenError::new(format!(
        "wz-x86_64: unhandled AluRR op {op:?}"
    )))
}

fn emit_alu_ri(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AluOp,
    size: GprSize,
    imm: i32,
) -> Result<(), CodegenError> {
    let src = use_gpr(ctx, inst, 0)?;
    let dst = def_gpr(ctx, inst, 0)?;

    if let Some(enc_op) = map_enc_alu(op) {
        if dst != src {
            asm.mov_rr(GprSize::B64, dst, src)?;
        }
        asm.alu_ri(enc_op, size, GprRm::Reg(dst), imm)?;
        return Ok(());
    }

    if op == AluOp::Imul {
        let imul_size = if size == GprSize::B8 {
            GprSize::B32
        } else {
            size
        };
        asm.imul_rri(imul_size, dst, GprRm::Reg(src), imm)?;
        return Ok(());
    }

    if let Some(shift_op) = map_shift_op(op) {
        if dst != src {
            asm.mov_rr(GprSize::B64, dst, src)?;
        }
        asm.shift_imm(shift_op, size, GprRm::Reg(dst), imm as u8)?;
        return Ok(());
    }

    Err(CodegenError::new(format!(
        "wz-x86_64: unhandled AluRI op {op:?}"
    )))
}

fn emit_unary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: UnaryOp,
    size: GprSize,
) -> Result<(), CodegenError> {
    let src = use_gpr(ctx, inst, 0)?;
    let dst = def_gpr(ctx, inst, 0)?;

    match op {
        UnaryOp::Neg => {
            if dst != src {
                asm.mov_rr(GprSize::B64, dst, src)?;
            }
            asm.neg(size, GprRm::Reg(dst))?;
        }
        UnaryOp::Not => {
            if dst != src {
                asm.mov_rr(GprSize::B64, dst, src)?;
            }
            asm.not(size, GprRm::Reg(dst))?;
        }
        UnaryOp::Bswap => {
            if dst != src {
                asm.mov_rr(GprSize::B64, dst, src)?;
            }
            match size {
                GprSize::B8 => {}
                GprSize::B16 => asm.shift_imm(ShiftOp::Rol, GprSize::B16, GprRm::Reg(dst), 8)?,
                GprSize::B32 | GprSize::B64 => asm.bswap(size, dst)?,
            }
        }
        UnaryOp::Bsf => emit_bit_scan(asm, size, dst, src, |a, s, d, r| a.bsf(s, d, r))?,
        UnaryOp::Bsr => emit_bit_scan(asm, size, dst, src, |a, s, d, r| a.bsr(s, d, r))?,
        UnaryOp::Popcnt => {
            if !ctx.cfg.features.popcnt {
                return Err(CodegenError::new(
                    "wz-x86_64: popcnt requires popcnt feature".to_owned(),
                ));
            }
            emit_bit_scan(asm, size, dst, src, |a, s, d, r| a.popcnt(s, d, r))?;
        }
        UnaryOp::Lzcnt => {
            if !ctx.cfg.features.lzcnt {
                return Err(CodegenError::new(
                    "wz-x86_64: lzcnt requires lzcnt feature".to_owned(),
                ));
            }
            emit_bit_scan(asm, size, dst, src, |a, s, d, r| a.lzcnt(s, d, r))?;
        }
        UnaryOp::Tzcnt => {
            if !ctx.cfg.features.bmi1 {
                return Err(CodegenError::new(
                    "wz-x86_64: tzcnt requires bmi1 feature".to_owned(),
                ));
            }
            emit_bit_scan(asm, size, dst, src, |a, s, d, r| a.tzcnt(s, d, r))?;
        }
    }
    Ok(())
}

fn emit_bit_scan<F>(
    asm: &mut Assembler,
    size: GprSize,
    dst: Gpr,
    src: Gpr,
    emit: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut Assembler, GprSize, Gpr, GprRm) -> Result<(), crate::enc::EncodeError>,
{
    if size == GprSize::B8 {
        asm.movzx(GprSize::B32, SCRATCH_GPR_EMIT, GprSize::B8, GprRm::Reg(src))?;
        emit(asm, GprSize::B32, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
    } else {
        emit(asm, size, dst, GprRm::Reg(src))?;
    }
    Ok(())
}

fn emit_double_shift_cl(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    left: bool,
    size: GprSize,
) -> Result<(), CodegenError> {
    let dst_in = use_gpr(ctx, inst, 0)?;
    let src = use_gpr(ctx, inst, 1)?;
    let cnt = use_gpr(ctx, inst, 2)?;
    let dst = def_gpr(ctx, inst, 0)?;
    if cnt != Gpr::Rcx {
        return Err(CodegenError::new(format!(
            "wz-x86_64: DoubleShiftCl requires shift count in rcx (got {cnt})"
        )));
    }
    let emit_op = |asm: &mut Assembler, target: Gpr, fill: Gpr| -> Result<(), CodegenError> {
        if left {
            asm.shld_cl(size, GprRm::Reg(target), fill)?;
        } else {
            asm.shrd_cl(size, GprRm::Reg(target), fill)?;
        }
        Ok(())
    };
    if dst == dst_in {
        emit_op(asm, dst, src)?;
    } else if dst != src && dst != Gpr::Rcx {
        asm.mov_rr(GprSize::B64, dst, dst_in)?;
        emit_op(asm, dst, src)?;
    } else {
        asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, dst_in)?;
        emit_op(asm, SCRATCH_GPR_EMIT, src)?;
        asm.mov_rr(GprSize::B64, dst, SCRATCH_GPR_EMIT)?;
    }
    Ok(())
}

fn emit_imul_wide(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    signed: bool,
    size: GprSize,
) -> Result<(), CodegenError> {
    let uses = all_use_gprs(ctx, inst)?;
    let rhs = match uses.as_slice() {
        [single] => *single,
        [a, b] => {
            if *a == Gpr::Rax {
                *b
            } else {
                *a
            }
        }
        _ => {
            return Err(CodegenError::new(format!(
                "wz-x86_64: ImulWide inst {} expects 1 or 2 uses, got {}",
                inst.0,
                uses.len()
            )));
        }
    };
    if signed {
        asm.imul_r(size, GprRm::Reg(rhs))?;
    } else {
        asm.mul_r(size, GprRm::Reg(rhs))?;
    }
    Ok(())
}

fn emit_div_rem(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    signed: bool,
    size: GprSize,
) -> Result<(), CodegenError> {
    let uses = all_use_gprs(ctx, inst)?;
    let defs = all_def_gprs(ctx, inst)?;

    // 3-use form supplies `(rax, rdx, divisor)` explicitly; 2-use form supplies `(rax, divisor)`
    // and expects us to sign/zero-extend `rax` into `rdx` (or `ah` for 8-bit).
    let (prepare_hi, mut div_reg) = match uses.as_slice() {
        [a, b, c] => {
            let d = if *a != Gpr::Rax && *a != Gpr::Rdx {
                *a
            } else if *b != Gpr::Rax && *b != Gpr::Rdx {
                *b
            } else {
                *c
            };
            (false, d)
        }
        [a, b] => {
            let d = if *a == Gpr::Rax { *b } else { *a };
            (true, d)
        }
        [single] => (true, *single),
        _ => {
            return Err(CodegenError::new(format!(
                "wz-x86_64: DivRem inst {} expects 1..=3 uses, got {}",
                inst.0,
                uses.len()
            )));
        }
    };

    if prepare_hi {
        // Guard against divisor being assigned to `rdx` before we overwrite `rdx` with sign/zero ext.
        if div_reg == Gpr::Rdx {
            asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, Gpr::Rdx)?;
            div_reg = SCRATCH_GPR_EMIT;
        }
        match size {
            GprSize::B64 => {
                if signed {
                    asm.cqo();
                } else {
                    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
                }
            }
            GprSize::B32 => {
                if signed {
                    asm.cdq();
                } else {
                    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
                }
            }
            GprSize::B16 => {
                if signed {
                    // `cwd` (`66 99`): sign-extend `AX` into `DX:AX`.
                    asm.emit_raw(&[0x66, 0x99]);
                } else {
                    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
                }
            }
            GprSize::B8 => {
                if signed {
                    asm.cbw();
                } else {
                    asm.movzx(GprSize::B32, Gpr::Rax, GprSize::B8, GprRm::Reg(Gpr::Rax))?;
                }
            }
        }
    }

    if signed {
        asm.idiv_r(size, GprRm::Reg(div_reg))?;
    } else {
        asm.div_r(size, GprRm::Reg(div_reg))?;
    }

    // For 8-bit `div`/`idiv`, hardware places the remainder in `AH`; mirror it into `DL`
    // whenever `rdx` is a declared result register.
    if size == GprSize::B8 && defs.contains(&Gpr::Rdx) {
        asm.mov_low_from_high(Gpr::Rdx, HighByteGpr::Ah)?;
        asm.movzx(GprSize::B32, Gpr::Rdx, GprSize::B8, GprRm::Reg(Gpr::Rdx))?;
    }
    Ok(())
}

/// Emits exact inline 128-bit integer division or remainder with zero external symbol calls.
///
/// Register contract (enforced by fixed operands & `CallClobberSet` in `isel::scalar`):
/// - Entry: `rax = n_lo`, `rdx = n_hi`, `r8 = d_lo`, `r9 = d_hi`.
/// - Exit:  `rax = out_lo`, `rdx = out_hi`.
/// - Clobbers: `rax`, `rdx`, `rcx`, `r8`, `r9`, `r10` (`SCRATCH_GPR_EMIT`), `r11` (`SCRATCH_GPR_ALLOC`), `EFLAGS`.
fn emit_div_rem_128(
    asm: &mut Assembler,
    signed: bool,
    want_rem: bool,
) -> Result<(), CodegenError> {
    let lbl_general = asm.create_label();
    let lbl_done_unsigned = asm.create_label();

    if signed {
        // Record whether the final 128-bit result must be negated in `rcx` bit 8 (`0x100` vs `0`),
        // keeping `cl == 0` so the 128-iteration loop counter in `cl` never disturbs bit 8.
        asm.mov_rr(GprSize::B64, Gpr::Rcx, Gpr::Rdx)?;
        if !want_rem {
            asm.alu_rr(EncAluOp::Xor, GprSize::B64, Gpr::Rcx, Gpr::R9)?;
        }
        asm.shift_imm(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::Rcx), 63)?;
        asm.shift_imm(ShiftOp::Shl, GprSize::B32, GprRm::Reg(Gpr::Rcx), 8)?;

        // `if n < 0 { n = -n }` via `not/not/add 1/adc 0` (exact for `i128::MIN`).
        let lbl_n_pos = asm.create_label();
        asm.test_rr(GprSize::B64, Gpr::Rdx, Gpr::Rdx)?;
        asm.jcc_label(Cc::Ns, lbl_n_pos);
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rax))?;
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rdx))?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rax), 1)?;
        asm.alu_ri(EncAluOp::Adc, GprSize::B64, GprRm::Reg(Gpr::Rdx), 0)?;
        asm.bind_label(lbl_n_pos);

        // `if d < 0 { d = -d }` via `not/not/add 1/adc 0` (exact for `i128::MIN`).
        let lbl_d_pos = asm.create_label();
        asm.test_rr(GprSize::B64, Gpr::R9, Gpr::R9)?;
        asm.jcc_label(Cc::Ns, lbl_d_pos);
        asm.not(GprSize::B64, GprRm::Reg(Gpr::R8))?;
        asm.not(GprSize::B64, GprRm::Reg(Gpr::R9))?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::R8), 1)?;
        asm.alu_ri(EncAluOp::Adc, GprSize::B64, GprRm::Reg(Gpr::R9), 0)?;
        asm.bind_label(lbl_d_pos);
    }

    // Fast path (`d_hi == 0`): exact 128÷64 in two `div` instructions (traps `#DE` if `d == 0`).
    asm.test_rr(GprSize::B64, Gpr::R9, Gpr::R9)?;
    asm.jcc_label(Cc::Ne, lbl_general);

    asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?; // r10 = n_lo
    asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::Rdx)?; // rax = n_hi
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?; // rdx = 0
    asm.div_r(GprSize::B64, GprRm::Reg(Gpr::R8))?; // rax = q_hi, rdx = rem1
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rax)?; // r11 = q_hi
    asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::R10)?; // rax = n_lo, rdx = rem1
    asm.div_r(GprSize::B64, GprRm::Reg(Gpr::R8))?; // rax = q_lo, rdx = r_lo
    if want_rem {
        asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::Rdx)?;
        asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
    } else {
        asm.mov_rr(GprSize::B64, Gpr::Rdx, Gpr::R11)?;
    }
    asm.jmp_label(lbl_done_unsigned);

    // General path (`d_hi != 0`): 128-iteration restoring binary long division.
    //   `q_lo = r10`, `q_hi = r11`, `r_lo = rax`, `r_hi = rdx`, `d_lo = r8`, `d_hi = r9`, `cnt = cl`.
    asm.bind_label(lbl_general);
    asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?;
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rdx)?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
    if signed {
        asm.alu_ri(EncAluOp::Or, GprSize::B32, GprRm::Reg(Gpr::Rcx), 128)?;
    } else {
        asm.mov_ri32(GprSize::B32, Gpr::Rcx, 128);
    }

    let lbl_loop = asm.create_label();
    let lbl_do_sub = asm.create_label();
    let lbl_skip_sub = asm.create_label();

    asm.bind_label(lbl_loop);
    // Shift 256-bit `(r_hi:r_lo:q_hi:q_lo)` left by 1 bit.
    asm.alu_rr(EncAluOp::Add, GprSize::B64, Gpr::R10, Gpr::R10)?;
    asm.alu_rr(EncAluOp::Adc, GprSize::B64, Gpr::R11, Gpr::R11)?;
    asm.alu_rr(EncAluOp::Adc, GprSize::B64, Gpr::Rax, Gpr::Rax)?;
    asm.alu_rr(EncAluOp::Adc, GprSize::B64, Gpr::Rdx, Gpr::Rdx)?;
    asm.jcc_label(Cc::B, lbl_do_sub);

    // Check `r >= d`:
    asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::Rdx, Gpr::R9)?;
    asm.jcc_label(Cc::B, lbl_skip_sub);
    asm.jcc_label(Cc::A, lbl_do_sub);
    asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::Rax, Gpr::R8)?;
    asm.jcc_label(Cc::B, lbl_skip_sub);

    asm.bind_label(lbl_do_sub);
    asm.alu_rr(EncAluOp::Sub, GprSize::B64, Gpr::Rax, Gpr::R8)?;
    asm.alu_rr(EncAluOp::Sbb, GprSize::B64, Gpr::Rdx, Gpr::R9)?;
    asm.alu_ri(EncAluOp::Or, GprSize::B64, GprRm::Reg(Gpr::R10), 1)?;

    asm.bind_label(lbl_skip_sub);
    asm.dec(GprSize::B8, Gpr::Rcx);
    asm.jcc_label(Cc::Ne, lbl_loop);

    if !want_rem {
        asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::R10)?;
        asm.mov_rr(GprSize::B64, Gpr::Rdx, Gpr::R11)?;
    }

    asm.bind_label(lbl_done_unsigned);
    if signed {
        let lbl_done = asm.create_label();
        asm.test_ri(GprSize::B32, GprRm::Reg(Gpr::Rcx), 0x100)?;
        asm.jcc_label(Cc::E, lbl_done);
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rax))?;
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rdx))?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rax), 1)?;
        asm.alu_ri(EncAluOp::Adc, GprSize::B64, GprRm::Reg(Gpr::Rdx), 0)?;
        asm.bind_label(lbl_done);
    }

    Ok(())
}

fn emit_mov_extend_rr(
    asm: &mut Assembler,
    src_size: GprSize,
    dst_size: GprSize,
    signed: bool,
    dst: Gpr,
    src: Gpr,
) -> Result<(), CodegenError> {
    if dst_size <= src_size {
        match dst_size {
            GprSize::B32 => asm.mov_rr(GprSize::B32, dst, src)?,
            GprSize::B64 => {
                if dst != src {
                    asm.mov_rr(GprSize::B64, dst, src)?;
                }
            }
            GprSize::B8 | GprSize::B16 => {
                if dst != src {
                    asm.mov_rr(GprSize::B32, dst, src)?;
                }
            }
        }
        return Ok(());
    }

    if !signed {
        match (src_size, dst_size) {
            (GprSize::B8, GprSize::B16 | GprSize::B32 | GprSize::B64) => {
                asm.movzx(GprSize::B32, dst, GprSize::B8, GprRm::Reg(src))?;
            }
            (GprSize::B16, GprSize::B32 | GprSize::B64) => {
                asm.movzx(GprSize::B32, dst, GprSize::B16, GprRm::Reg(src))?;
            }
            (GprSize::B32, GprSize::B64) => {
                // 32-bit `mov r32, r32` unconditionally zero-extends to 64 bits.
                asm.mov_rr(GprSize::B32, dst, src)?;
            }
            _ => unreachable!("dst_size > src_size handled all widening pairs"),
        }
    } else {
        asm.movsx(dst_size, dst, src_size, GprRm::Reg(src))?;
    }
    Ok(())
}

fn emit_bmi1(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: Bmi1Op,
    size: GprSize,
) -> Result<(), CodegenError> {
    if !ctx.cfg.features.bmi1 {
        return Err(CodegenError::new(format!(
            "wz-x86_64: BMI1 op {op:?} requires bmi1 feature"
        )));
    }
    let dst = def_gpr(ctx, inst, 0)?;
    match op {
        Bmi1Op::Andn => {
            let src1 = use_gpr(ctx, inst, 0)?;
            let src2 = use_gpr(ctx, inst, 1)?;
            asm.andn(size, dst, src1, GprRm::Reg(src2))?;
        }
        Bmi1Op::Blsi => {
            let src = use_gpr(ctx, inst, 0)?;
            asm.blsi(size, dst, GprRm::Reg(src))?;
        }
        Bmi1Op::Blsr => {
            let src = use_gpr(ctx, inst, 0)?;
            asm.blsr(size, dst, GprRm::Reg(src))?;
        }
        Bmi1Op::Blsmsk => {
            let src = use_gpr(ctx, inst, 0)?;
            asm.blsmsk(size, dst, GprRm::Reg(src))?;
        }
        Bmi1Op::Tzcnt => {
            let src = use_gpr(ctx, inst, 0)?;
            asm.tzcnt(size, dst, GprRm::Reg(src))?;
        }
    }
    Ok(())
}

fn emit_bmi2(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: Bmi2Op,
    size: GprSize,
) -> Result<(), CodegenError> {
    if !ctx.cfg.features.bmi2 {
        return Err(CodegenError::new(format!(
            "wz-x86_64: BMI2 op {op:?} requires bmi2 feature"
        )));
    }
    match op {
        Bmi2Op::Mulx => {
            // Intel SDM & Encoder::mulx order: `defs = [r_hi, r_lo]`, implicit `rdx` * `src`.
            let r_hi = def_gpr(ctx, inst, 0)?;
            let r_lo = def_gpr(ctx, inst, 1)?;
            let uses = all_use_gprs(ctx, inst)?;
            let src = match uses.as_slice() {
                [single] => *single,
                [a, b] => {
                    if *a == Gpr::Rdx {
                        *b
                    } else {
                        *a
                    }
                }
                _ => {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: Mulx inst {} expects 1 or 2 uses, got {}",
                        inst.0,
                        uses.len()
                    )));
                }
            };
            asm.mulx(size, r_hi, r_lo, GprRm::Reg(src))?;
        }
        Bmi2Op::Shlx => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let cnt = use_gpr(ctx, inst, 1)?;
            asm.shlx(size, dst, GprRm::Reg(src), cnt)?;
        }
        Bmi2Op::Shrx => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let cnt = use_gpr(ctx, inst, 1)?;
            asm.shrx(size, dst, GprRm::Reg(src), cnt)?;
        }
        Bmi2Op::Sarx => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let cnt = use_gpr(ctx, inst, 1)?;
            asm.sarx(size, dst, GprRm::Reg(src), cnt)?;
        }
        Bmi2Op::Bzhi => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let index = use_gpr(ctx, inst, 1)?;
            asm.bzhi(size, dst, GprRm::Reg(src), index)?;
        }
        Bmi2Op::Pdep => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let mask = use_gpr(ctx, inst, 1)?;
            asm.pdep(size, dst, src, GprRm::Reg(mask))?;
        }
        Bmi2Op::Pext => {
            let dst = def_gpr(ctx, inst, 0)?;
            let src = use_gpr(ctx, inst, 0)?;
            let mask = use_gpr(ctx, inst, 1)?;
            asm.pext(size, dst, src, GprRm::Reg(mask))?;
        }
    }
    Ok(())
}

fn emit_add_carry(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    size: GprSize,
    with_carry: bool,
) -> Result<(), CodegenError> {
    let lhs = use_gpr(ctx, inst, 0)?;
    let rhs = use_gpr(ctx, inst, 1)?;
    let dst = def_gpr(ctx, inst, 0)?;
    let enc_op = if with_carry {
        EncAluOp::Adc
    } else {
        EncAluOp::Add
    };
    // Any setup `mov` strictly preserves `EFLAGS.CF` for `adc`.
    emit_two_addr_alu(asm, enc_op, size, dst, lhs, rhs, true)
}

fn emit_sub_borrow(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    size: GprSize,
    with_borrow: bool,
) -> Result<(), CodegenError> {
    let lhs = use_gpr(ctx, inst, 0)?;
    let rhs = use_gpr(ctx, inst, 1)?;
    let dst = def_gpr(ctx, inst, 0)?;
    let enc_op = if with_borrow {
        EncAluOp::Sbb
    } else {
        EncAluOp::Sub
    };
    // Any setup `mov` strictly preserves `EFLAGS.CF` for `sbb`.
    emit_two_addr_alu(asm, enc_op, size, dst, lhs, rhs, false)
}

fn emit_cmov(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    cc: Cc,
    size: GprSize,
) -> Result<(), CodegenError> {
    let false_val = use_gpr(ctx, inst, 0)?;
    let true_val = use_gpr(ctx, inst, 1)?;
    let dst = def_gpr(ctx, inst, 0)?;
    let cmov_size = if size == GprSize::B8 {
        GprSize::B32
    } else {
        size
    };

    if dst == false_val {
        asm.cmovcc(cc, cmov_size, dst, GprRm::Reg(true_val))?;
    } else if dst == true_val {
        asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, true_val)?;
        asm.mov_rr(GprSize::B64, dst, false_val)?;
        asm.cmovcc(cc, cmov_size, dst, GprRm::Reg(SCRATCH_GPR_EMIT))?;
    } else {
        asm.mov_rr(GprSize::B64, dst, false_val)?;
        asm.cmovcc(cc, cmov_size, dst, GprRm::Reg(true_val))?;
    }
    Ok(())
}

// =============================================================================
// Scalar SSE/AVX Floating-Point & Conversions
// =============================================================================

fn scratch_xmm_available(ctx: &EmitCtx<'_>) -> bool {
    ctx.frame.abi == AbiKind::SysV64
        || ctx
            .frame
            .saved_xmms
            .iter()
            .any(|&(xmm, _)| xmm == SCRATCH_VEC_IDX)
}

fn emit_scalar_fp(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: ScalarFpOp,
    double: bool,
) -> Result<(), CodegenError> {
    let (dst, _) = def_vec(ctx, inst, 0)?;

    match op {
        ScalarFpOp::Add | ScalarFpOp::Sub | ScalarFpOp::Mul | ScalarFpOp::Div => {
            let (lhs, _) = use_vec(ctx, inst, 0)?;
            let (rhs, _) = use_vec(ctx, inst, 1)?;
            let commutative = matches!(op, ScalarFpOp::Add | ScalarFpOp::Mul);

            let src_rhs = if dst == lhs {
                rhs
            } else if dst != rhs {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, lhs)?;
                rhs
            } else if commutative {
                lhs
            } else {
                if !scratch_xmm_available(ctx) {
                    return Err(CodegenError::new(
                        "wz-x86_64: untied ScalarFp dst==rhs without scratch XMM".to_owned(),
                    ));
                }
                let scratch = VecReg::new(SCRATCH_VEC_IDX);
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, scratch, rhs)?;
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, lhs)?;
                scratch
            };

            let rm = VecRm::Reg(src_rhs);
            match (op, double) {
                (ScalarFpOp::Add, false) => asm.addss(dst, rm)?,
                (ScalarFpOp::Add, true) => asm.addsd(dst, rm)?,
                (ScalarFpOp::Sub, false) => asm.subss(dst, rm)?,
                (ScalarFpOp::Sub, true) => asm.subsd(dst, rm)?,
                (ScalarFpOp::Mul, false) => asm.mulss(dst, rm)?,
                (ScalarFpOp::Mul, true) => asm.mulsd(dst, rm)?,
                (ScalarFpOp::Div, false) => asm.divss(dst, rm)?,
                (ScalarFpOp::Div, true) => asm.divsd(dst, rm)?,
                _ => unreachable!(),
            }
        }
        ScalarFpOp::Min | ScalarFpOp::Max => {
            // Exact IEEE-754 `minNum` / `maxNum` (`wz-ir` FMin/FMax semantics):
            // - If one operand is NaN, return the other (non-NaN) operand.
            // - On `(-0.0, +0.0)` / `(+0.0, -0.0)`: FMin returns `-0.0` (`a | b`),
            //   FMax returns `+0.0` (`a & b`).
            // - Otherwise return `a < b ? a : b` (FMin) or `a > b ? a : b` (FMax).
            let (lhs, _) = use_vec(ctx, inst, 0)?;
            let (rhs, _) = use_vec(ctx, inst, 1)?;
            let is_min = op == ScalarFpOp::Min;
            let lbl_nan = asm.create_label();
            let lbl_ret_a = asm.create_label();
            let lbl_ret_b = asm.create_label();
            let lbl_done = asm.create_label();

            if double {
                asm.ucomisd(lhs, VecRm::Reg(rhs))?;
            } else {
                asm.ucomiss(lhs, VecRm::Reg(rhs))?;
            }
            asm.jcc_label(Cc::P, lbl_nan);
            if is_min {
                asm.jcc_label(Cc::A, lbl_ret_b);
                asm.jcc_label(Cc::B, lbl_ret_a);
            } else {
                asm.jcc_label(Cc::B, lbl_ret_b);
                asm.jcc_label(Cc::A, lbl_ret_a);
            }
            // Equal (including ±0.0): `or` yields `-0.0` for FMin, `and` yields `+0.0` for FMax.
            let other = if dst == rhs {
                lhs
            } else {
                if dst != lhs {
                    emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, lhs)?;
                }
                rhs
            };
            match (is_min, double) {
                (true, true) => asm.orpd(dst, VecRm::Reg(other))?,
                (true, false) => asm.orps(dst, VecRm::Reg(other))?,
                (false, true) => asm.andpd(dst, VecRm::Reg(other))?,
                (false, false) => asm.andps(dst, VecRm::Reg(other))?,
            }
            asm.jmp_label(lbl_done);

            asm.bind_label(lbl_nan);
            if double {
                asm.ucomisd(lhs, VecRm::Reg(lhs))?;
            } else {
                asm.ucomiss(lhs, VecRm::Reg(lhs))?;
            }
            asm.jcc_label(Cc::P, lbl_ret_b);

            asm.bind_label(lbl_ret_a);
            if dst != lhs {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, lhs)?;
            }
            asm.jmp_label(lbl_done);

            asm.bind_label(lbl_ret_b);
            if dst != rhs {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, rhs)?;
            }

            asm.bind_label(lbl_done);
        }
        ScalarFpOp::Sqrt => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            if double {
                asm.sqrtsd(dst, VecRm::Reg(src))?;
            } else {
                asm.sqrtss(dst, VecRm::Reg(src))?;
            }
        }
        ScalarFpOp::Neg => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            if dst != src {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, src)?;
            }
            let mut mask = vec![0u8; 16];
            if double {
                mask[..8].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());
                let lbl = asm.add_const_pool(16, mask);
                asm.xorpd(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
            } else {
                mask[..4].copy_from_slice(&0x8000_0000u32.to_le_bytes());
                let lbl = asm.add_const_pool(16, mask);
                asm.xorps(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
            }
        }
        ScalarFpOp::Abs => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            if dst != src {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, src)?;
            }
            let mut mask = vec![0u8; 16];
            if double {
                mask[..8].copy_from_slice(&0x7FFF_FFFF_FFFF_FFFFu64.to_le_bytes());
                let lbl = asm.add_const_pool(16, mask);
                asm.andpd(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
            } else {
                mask[..4].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
                let lbl = asm.add_const_pool(16, mask);
                asm.andps(dst, VecRm::Mem(Mem::rip_label(lbl)))?;
            }
        }
        ScalarFpOp::Nearest | ScalarFpOp::Floor | ScalarFpOp::Ceil | ScalarFpOp::Trunc => {
            if !ctx.cfg.features.sse41 {
                return Err(CodegenError::unsupported(
                    "scalar fp rounding without sse4.1",
                ));
            }
            let (src, _) = use_vec(ctx, inst, 0)?;
            let imm = match op {
                ScalarFpOp::Nearest => 0x08u8,
                ScalarFpOp::Floor => 0x09u8,
                ScalarFpOp::Ceil => 0x0Au8,
                ScalarFpOp::Trunc => 0x0Bu8,
                _ => unreachable!(),
            };
            if double {
                asm.roundsd(dst, VecRm::Reg(src), imm)?;
            } else {
                asm.roundss(dst, VecRm::Reg(src), imm)?;
            }
        }
        ScalarFpOp::Fma => {
            if !ctx.cfg.features.fma || !ctx.cfg.features.supports_avx() {
                return Err(CodegenError::unsupported("scalar fma without fma+avx"));
            }
            let (a, _) = use_vec(ctx, inst, 0)?;
            let (b, _) = use_vec(ctx, inst, 1)?;
            let (c, _) = use_vec(ctx, inst, 2)?;
            // `vfmadd213p{s,d} dst, src1, src2` computes `dst = dst * src1 + src2`.
            let (mul_other, add_c) = if dst == a {
                (b, c)
            } else if dst == b {
                (a, c)
            } else if dst == c {
                if !scratch_xmm_available(ctx) {
                    return Err(CodegenError::new(
                        "wz-x86_64: untied ScalarFp::Fma dst==c without scratch XMM".to_owned(),
                    ));
                }
                let scratch = VecReg::new(SCRATCH_VEC_IDX);
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, scratch, c)?;
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, a)?;
                (b, scratch)
            } else {
                emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, a)?;
                (b, c)
            };
            if double {
                asm.vfmadd213pd(VecWidth::V128, dst, mul_other, VecRm::Reg(add_c))?;
            } else {
                asm.vfmadd213ps(VecWidth::V128, dst, mul_other, VecRm::Reg(add_c))?;
            }
        }
    }
    Ok(())
}

fn emit_scalar_cvt(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    kind: ScalarCvtKind,
) -> Result<(), CodegenError> {
    match kind {
        ScalarCvtKind::F32ToF64 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtss2sd(dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::F64ToF32 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtsd2ss(dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::I32ToF32 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtsi2ss(GprSize::B32, dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::I64ToF32 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtsi2ss(GprSize::B64, dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::I32ToF64 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtsi2sd(GprSize::B32, dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::I64ToF64 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.cvtsi2sd(GprSize::B64, dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::F32ToI32 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.cvttss2si(GprSize::B32, dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::F32ToI64 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.cvttss2si(GprSize::B64, dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::F64ToI32 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.cvttsd2si(GprSize::B32, dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::F64ToI64 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.cvttsd2si(GprSize::B64, dst, VecRm::Reg(src))?;
        }
        ScalarCvtKind::GprToXmm32 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.movd_to_xmm(dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::GprToXmm64 => {
            let src = use_gpr(ctx, inst, 0)?;
            let (dst, _) = def_vec(ctx, inst, 0)?;
            asm.movq_to_xmm(dst, GprRm::Reg(src))?;
        }
        ScalarCvtKind::XmmToGpr32 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.movd_from_xmm(GprRm::Reg(dst), src)?;
        }
        ScalarCvtKind::XmmToGpr64 => {
            let (src, _) = use_vec(ctx, inst, 0)?;
            let dst = def_gpr(ctx, inst, 0)?;
            asm.movq_from_xmm(GprRm::Reg(dst), src)?;
        }
    }
    Ok(())
}

/// Emits exact inline IEEE-754 `f32`/`f64` -> `i128`/`u128` conversion (zero external symbol calls).
///
/// Register contract (enforced by fixed operands & `CallClobberSet` in `isel::scalar`):
/// - Entry: `r8` holds raw IEEE-754 bits (`f64` 64-bit, or zero-extended `f32` 32-bit).
/// - Exit:  `rax = out_lo`, `rdx = out_hi`.
/// - Clobbers: `rax`, `rdx`, `rcx`, `r8`, `r9`, `r10`, `r11`, `EFLAGS`.
fn emit_fp_to_int_128(
    asm: &mut Assembler,
    double: bool,
    signed: bool,
) -> Result<(), CodegenError> {
    let lbl_not_nan = asm.create_label();
    let lbl_ret_zero = asm.create_label();
    let lbl_overflow = asm.create_label();
    let lbl_shr = asm.create_label();
    let lbl_sh_ge64 = asm.create_label();
    let lbl_apply_sign = asm.create_label();
    let lbl_done = asm.create_label();

    // Unpack sign -> r9 (0 or 1), biased_exp -> ecx, frac -> r8.
    asm.mov_rr(GprSize::B64, Gpr::R9, Gpr::R8)?;
    asm.mov_rr(GprSize::B64, Gpr::Rcx, Gpr::R8)?;
    if double {
        asm.shift_imm(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::R9), 63)?;
        asm.shift_imm(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::Rcx), 52)?;
        asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(Gpr::Rcx), 0x7FF)?;
        asm.mov_ri64(Gpr::R10, 0x000F_FFFF_FFFF_FFFF);
        asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::R8, Gpr::R10)?;
    } else {
        asm.shift_imm(ShiftOp::Shr, GprSize::B32, GprRm::Reg(Gpr::R9), 31)?;
        asm.shift_imm(ShiftOp::Shr, GprSize::B32, GprRm::Reg(Gpr::Rcx), 23)?;
        asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(Gpr::Rcx), 0xFF)?;
        asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(Gpr::R8), 0x007F_FFFF)?;
    }

    let (max_exp, bias, frac_bits) = if double {
        (0x7FFi32, 1023i32, 52i32)
    } else {
        (0xFFi32, 127i32, 23i32)
    };

    // NaN (`biased_exp == max_exp && frac != 0`) -> 0.
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rcx), max_exp)?;
    asm.jcc_label(Cc::Ne, lbl_not_nan);
    asm.test_rr(GprSize::B64, Gpr::R8, Gpr::R8)?;
    asm.jcc_label(Cc::Ne, lbl_ret_zero);
    asm.bind_label(lbl_not_nan);

    // Unsigned negative (`sign != 0`) -> 0.
    if !signed {
        asm.test_rr(GprSize::B32, Gpr::R9, Gpr::R9)?;
        asm.jcc_label(Cc::Ne, lbl_ret_zero);
    }

    // Unbiased exponent `e = biased_exp - bias`; `e < 0` -> 0 (handles ±0, subnormals, |x| < 1).
    asm.alu_ri(EncAluOp::Sub, GprSize::B32, GprRm::Reg(Gpr::Rcx), bias)?;
    asm.jcc_label(Cc::L, lbl_ret_zero);

    // Saturation check: unsigned `e >= 128`, signed `e >= 127` (also handles ±inf).
    let ovf_exp = if signed { 127 } else { 128 };
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rcx), ovf_exp)?;
    asm.jcc_label(Cc::Ge, lbl_overflow);

    // Form normalized significand `m = hidden_bit | frac` in r8.
    if double {
        asm.mov_ri64(Gpr::R10, 1u64 << 52);
        asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::R8, Gpr::R10)?;
    } else {
        asm.alu_ri(EncAluOp::Or, GprSize::B32, GprRm::Reg(Gpr::R8), 1 << 23)?;
    }

    // If `e <= frac_bits`: `lo = m >> (frac_bits - e)`, `hi = 0`.
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rcx), frac_bits)?;
    asm.jcc_label(Cc::Le, lbl_shr);

    // `e > frac_bits`: `sh = e - frac_bits` (1..=75 for f64, 1..=104 for f32).
    asm.alu_ri(EncAluOp::Sub, GprSize::B32, GprRm::Reg(Gpr::Rcx), frac_bits)?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rcx), 64)?;
    asm.jcc_label(Cc::Ge, lbl_sh_ge64);

    // `1 <= sh <= 63`: `lo = m << sh`, `hi = shld(0, m, sh) = m >> (64 - sh)`.
    asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::R8)?;
    asm.shift_cl(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::Rax))?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
    asm.shld_cl(GprSize::B64, GprRm::Reg(Gpr::Rdx), Gpr::R8)?;
    asm.jmp_label(lbl_apply_sign);

    // `64 <= sh <= 104`: `lo = 0`, `hi = m << (sh - 64)`.
    asm.bind_label(lbl_sh_ge64);
    asm.alu_ri(EncAluOp::Sub, GprSize::B32, GprRm::Reg(Gpr::Rcx), 64)?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
    asm.mov_rr(GprSize::B64, Gpr::Rdx, Gpr::R8)?;
    asm.shift_cl(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::Rdx))?;
    asm.jmp_label(lbl_apply_sign);

    // `0 <= e <= frac_bits`: `lo = m >> (frac_bits - e)`, `hi = 0`.
    asm.bind_label(lbl_shr);
    asm.mov_ri32(GprSize::B32, Gpr::R10, frac_bits);
    asm.alu_rr(EncAluOp::Sub, GprSize::B32, Gpr::R10, Gpr::Rcx)?;
    asm.mov_rr(GprSize::B32, Gpr::Rcx, Gpr::R10)?;
    asm.mov_rr(GprSize::B64, Gpr::Rax, Gpr::R8)?;
    asm.shift_cl(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::Rax))?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;

    asm.bind_label(lbl_apply_sign);
    if signed {
        asm.test_rr(GprSize::B32, Gpr::R9, Gpr::R9)?;
        asm.jcc_label(Cc::E, lbl_done);
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rax))?;
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rdx))?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rax), 1)?;
        asm.alu_ri(EncAluOp::Adc, GprSize::B64, GprRm::Reg(Gpr::Rdx), 0)?;
    }
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_overflow);
    if signed {
        let lbl_neg_ovf = asm.create_label();
        asm.test_rr(GprSize::B32, Gpr::R9, Gpr::R9)?;
        asm.jcc_label(Cc::Ne, lbl_neg_ovf);
        // i128::MAX = (lo = !0, hi = i64::MAX).
        asm.mov_ri32(GprSize::B64, Gpr::Rax, -1);
        asm.mov_ri64(Gpr::Rdx, i64::MAX as u64);
        asm.jmp_label(lbl_done);
        asm.bind_label(lbl_neg_ovf);
        // i128::MIN = (lo = 0, hi = i64::MIN).
        asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
        asm.mov_ri64(Gpr::Rdx, i64::MIN as u64);
        asm.jmp_label(lbl_done);
    } else {
        // u128::MAX = (lo = !0, hi = !0).
        asm.mov_ri32(GprSize::B64, Gpr::Rax, -1);
        asm.mov_ri32(GprSize::B64, Gpr::Rdx, -1);
        asm.jmp_label(lbl_done);
    }

    asm.bind_label(lbl_ret_zero);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;

    asm.bind_label(lbl_done);
    Ok(())
}

/// Emits exact inline round-to-nearest-even `i128`/`u128` -> IEEE-754 `f32`/`f64` conversion.
///
/// Register contract (enforced by fixed operands & `CallClobberSet` in `isel::scalar`):
/// - Entry: `rax = lo`, `rdx = hi`.
/// - Exit:  `rax` holds raw IEEE-754 bits (`f64` 64-bit, or zero-extended `f32` 32-bit).
/// - Clobbers: `rax`, `rdx`, `rcx`, `r8`, `r9`, `r10`, `r11`, `EFLAGS`.
fn emit_int_128_to_fp(
    asm: &mut Assembler,
    double: bool,
    signed: bool,
) -> Result<(), CodegenError> {
    let lbl_done = asm.create_label();
    let lbl_msb_in_lo = asm.create_label();
    let lbl_have_exp = asm.create_label();
    let lbl_shift_left = asm.create_label();
    let lbl_shift_ge64 = asm.create_label();
    let lbl_k_zero = asm.create_label();
    let lbl_round = asm.create_label();
    let lbl_round_up = asm.create_label();
    let lbl_pack = asm.create_label();

    // Zero check: if `lo == 0 && hi == 0`, `rax` is already 0 (+0.0).
    asm.mov_rr(GprSize::B64, Gpr::R8, Gpr::Rax)?;
    asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::R8, Gpr::Rdx)?;
    asm.jcc_label(Cc::E, lbl_done);

    // Record sign bit in r9 (0 or 1); negate `(rdx:rax)` when negative (exact for `i128::MIN`).
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::R9, Gpr::R9)?;
    if signed {
        let lbl_pos = asm.create_label();
        asm.test_rr(GprSize::B64, Gpr::Rdx, Gpr::Rdx)?;
        asm.jcc_label(Cc::Ns, lbl_pos);
        asm.mov_ri32(GprSize::B32, Gpr::R9, 1);
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rax))?;
        asm.not(GprSize::B64, GprRm::Reg(Gpr::Rdx))?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rax), 1)?;
        asm.alu_ri(EncAluOp::Adc, GprSize::B64, GprRm::Reg(Gpr::Rdx), 0)?;
        asm.bind_label(lbl_pos);
    }

    // Find 0-based MSB index `exp` (0..=127) in r8 (`mag != 0` guaranteed).
    asm.test_rr(GprSize::B64, Gpr::Rdx, Gpr::Rdx)?;
    asm.jcc_label(Cc::E, lbl_msb_in_lo);
    asm.bsr(GprSize::B64, Gpr::R8, GprRm::Reg(Gpr::Rdx))?;
    asm.alu_ri(EncAluOp::Add, GprSize::B32, GprRm::Reg(Gpr::R8), 64)?;
    asm.jmp_label(lbl_have_exp);

    asm.bind_label(lbl_msb_in_lo);
    asm.bsr(GprSize::B64, Gpr::R8, GprRm::Reg(Gpr::Rax))?;

    asm.bind_label(lbl_have_exp);
    let frac_bits: i32 = if double { 52 } else { 23 };
    let bias: i32 = if double { 1023 } else { 127 };

    // If `exp <= frac_bits`: exact representation with left shift, no rounding.
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::R8), frac_bits)?;
    asm.jcc_label(Cc::Le, lbl_shift_left);

    // `shift = exp - frac_bits` in ecx (1..=75 for f64, 1..=104 for f32).
    asm.mov_rr(GprSize::B32, Gpr::Rcx, Gpr::R8)?;
    asm.alu_ri(EncAluOp::Sub, GprSize::B32, GprRm::Reg(Gpr::Rcx), frac_bits)?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rcx), 64)?;
    asm.jcc_label(Cc::Ge, lbl_shift_ge64);

    // `1 <= shift <= 63`:
    //   `sig` (r10) = `shrd(lo, hi, shift)` = `(hi:lo) >> shift`
    //   `round_sticky` (r11) = `lo << (64 - shift)` (bit 63 = round bit, bits 62..0 = sticky).
    asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?;
    asm.shrd_cl(GprSize::B64, GprRm::Reg(Gpr::R10), Gpr::Rdx)?;
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rax)?;
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 64);
    asm.alu_rr(EncAluOp::Sub, GprSize::B32, Gpr::Rax, Gpr::Rcx)?;
    asm.mov_rr(GprSize::B32, Gpr::Rcx, Gpr::Rax)?;
    asm.shift_cl(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::R11))?;
    asm.jmp_label(lbl_round);

    // `64 <= shift <= 104`: `k = shift - 64` in ecx (`0..=40`).
    asm.bind_label(lbl_shift_ge64);
    asm.alu_ri(EncAluOp::Sub, GprSize::B32, GprRm::Reg(Gpr::Rcx), 64)?;
    asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rdx)?;
    asm.shift_cl(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::R10))?;
    asm.test_rr(GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.jcc_label(Cc::E, lbl_k_zero);

    // `1 <= k <= 40`: `round_sticky` (r11) = `(hi << (64 - k)) | (lo != 0)`.
    // Since `64 - k >= 24`, bit 0 is always free for the `lo != 0` sticky bit.
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rdx)?;
    asm.mov_ri32(GprSize::B32, Gpr::Rdx, 64);
    asm.alu_rr(EncAluOp::Sub, GprSize::B32, Gpr::Rdx, Gpr::Rcx)?;
    asm.mov_rr(GprSize::B32, Gpr::Rcx, Gpr::Rdx)?;
    asm.shift_cl(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::R11))?;
    asm.test_rr(GprSize::B64, Gpr::Rax, Gpr::Rax)?;
    asm.setcc(Cc::Ne, GprRm::Reg(Gpr::Rax))?;
    asm.movzx(GprSize::B32, Gpr::Rax, GprSize::B8, GprRm::Reg(Gpr::Rax))?;
    asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::R11, Gpr::Rax)?;
    asm.jmp_label(lbl_round);

    // `k == 0` (`shift == 64`): discarded 64 bits are `lo` (`rax`).
    asm.bind_label(lbl_k_zero);
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rax)?;

    // IEEE-754 round-to-nearest-even using `r11`:
    //   `r11 < 0x8000_0000_0000_0000` => round down
    //   `r11 > 0x8000_0000_0000_0000` => round up
    //   `r11 == 0x8000_0000_0000_0000` => tie: round up iff `(sig & 1) != 0`.
    asm.bind_label(lbl_round);
    asm.mov_ri64(Gpr::Rax, 0x8000_0000_0000_0000);
    asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::R11, Gpr::Rax)?;
    asm.jcc_label(Cc::B, lbl_pack);
    asm.jcc_label(Cc::A, lbl_round_up);
    asm.test_ri(GprSize::B32, GprRm::Reg(Gpr::R10), 1)?;
    asm.jcc_label(Cc::E, lbl_pack);

    asm.bind_label(lbl_round_up);
    asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::R10), 1)?;
    if double {
        asm.mov_ri64(Gpr::Rax, 1u64 << 53);
        asm.test_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?;
    } else {
        asm.test_ri(GprSize::B32, GprRm::Reg(Gpr::R10), 1 << 24)?;
    }
    asm.jcc_label(Cc::E, lbl_pack);
    asm.shift_imm(ShiftOp::Shr, GprSize::B64, GprRm::Reg(Gpr::R10), 1)?;
    asm.alu_ri(EncAluOp::Add, GprSize::B32, GprRm::Reg(Gpr::R8), 1)?;
    asm.jmp_label(lbl_pack);

    // Exact path (`exp <= frac_bits`): `sig = lo << (frac_bits - exp)`.
    asm.bind_label(lbl_shift_left);
    asm.mov_ri32(GprSize::B32, Gpr::Rcx, frac_bits);
    asm.alu_rr(EncAluOp::Sub, GprSize::B32, Gpr::Rcx, Gpr::R8)?;
    asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rax)?;
    asm.shift_cl(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::R10))?;

    // Pack `(sign << sign_shift) | ((exp + bias) << frac_bits) | (sig & frac_mask)` into `rax`.
    asm.bind_label(lbl_pack);
    if double {
        asm.mov_ri64(Gpr::Rax, 0x000F_FFFF_FFFF_FFFF);
        asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::Rax, Gpr::R10)?;
        asm.alu_ri(EncAluOp::Add, GprSize::B32, GprRm::Reg(Gpr::R8), bias)?;
        asm.shift_imm(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::R8), 52)?;
        asm.shift_imm(ShiftOp::Shl, GprSize::B64, GprRm::Reg(Gpr::R9), 63)?;
        asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::Rax, Gpr::R8)?;
        asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::Rax, Gpr::R9)?;
    } else {
        asm.mov_rr(GprSize::B32, Gpr::Rax, Gpr::R10)?;
        asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(Gpr::Rax), 0x007F_FFFF)?;
        asm.alu_ri(EncAluOp::Add, GprSize::B32, GprRm::Reg(Gpr::R8), bias)?;
        asm.shift_imm(ShiftOp::Shl, GprSize::B32, GprRm::Reg(Gpr::R8), 23)?;
        asm.shift_imm(ShiftOp::Shl, GprSize::B32, GprRm::Reg(Gpr::R9), 31)?;
        asm.alu_rr(EncAluOp::Or, GprSize::B32, Gpr::Rax, Gpr::R8)?;
        asm.alu_rr(EncAluOp::Or, GprSize::B32, Gpr::Rax, Gpr::R9)?;
    }

    asm.bind_label(lbl_done);
    Ok(())
}

// =============================================================================
// Memory Loads, Stores & LOCK Atomics
// =============================================================================

fn emit_gpr_load(
    asm: &mut Assembler,
    size: GprSize,
    signed: bool,
    dst: Gpr,
    mem: Mem,
) -> Result<(), CodegenError> {
    match (size, signed) {
        (GprSize::B8, false) => asm.movzx(GprSize::B32, dst, GprSize::B8, GprRm::Mem(mem))?,
        (GprSize::B8, true) => asm.movsx(GprSize::B64, dst, GprSize::B8, GprRm::Mem(mem))?,
        (GprSize::B16, false) => asm.movzx(GprSize::B32, dst, GprSize::B16, GprRm::Mem(mem))?,
        (GprSize::B16, true) => asm.movsx(GprSize::B64, dst, GprSize::B16, GprRm::Mem(mem))?,
        (GprSize::B32, false) => asm.mov_rm(GprSize::B32, dst, mem)?,
        (GprSize::B32, true) => asm.movsxd(dst, GprRm::Mem(mem))?,
        (GprSize::B64, _) => asm.mov_rm(GprSize::B64, dst, mem)?,
    }
    Ok(())
}

fn emit_load(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    size: GprSize,
    signed: bool,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let dst_preg = def_preg(ctx, inst, 0)?;
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;

    if let Some(dst) = gpr_of(dst_preg) {
        emit_gpr_load(asm, size, signed, dst, mem)
    } else if let Some((dst, _)) = vec_reg_of(dst_preg) {
        if dst.enc() >= 16 {
            if !scratch_xmm_available(ctx) {
                return Err(CodegenError::new(
                    "wz-x86_64: AVX-512VL scalar FP load needs scratch XMM".to_owned(),
                ));
            }
            let scratch = VecReg::new(SCRATCH_VEC_IDX);
            match size {
                GprSize::B32 => asm.movss_rm(scratch, VecRm::Mem(mem))?,
                GprSize::B64 => asm.movsd_rm(scratch, VecRm::Mem(mem))?,
                _ => {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: unsupported scalar FP load size {size:?}"
                    )));
                }
            }
            emit_vec_move(asm, ctx.cfg, VecWidth::V128, dst, scratch)?;
        } else {
            match size {
                GprSize::B32 => asm.movss_rm(dst, VecRm::Mem(mem))?,
                GprSize::B64 => asm.movsd_rm(dst, VecRm::Mem(mem))?,
                _ => {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: unsupported scalar FP load size {size:?}"
                    )));
                }
            }
        }
        Ok(())
    } else {
        Err(CodegenError::new(format!(
            "wz-x86_64: invalid Load destination {dst_preg}"
        )))
    }
}

fn emit_store(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    size: GprSize,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let vals = non_addr_use_pregs(ctx, inst, addr)?;
    let val_preg = *vals.first().ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: Store inst {} missing value operand",
            inst.0
        ))
    })?;
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;

    if let Some(val) = gpr_of(val_preg) {
        asm.mov_mr(size, mem, val)?;
        Ok(())
    } else if let Some((val, _)) = vec_reg_of(val_preg) {
        if val.enc() >= 16 {
            if !scratch_xmm_available(ctx) {
                return Err(CodegenError::new(
                    "wz-x86_64: AVX-512VL scalar FP store needs scratch XMM".to_owned(),
                ));
            }
            let scratch = VecReg::new(SCRATCH_VEC_IDX);
            emit_vec_move(asm, ctx.cfg, VecWidth::V128, scratch, val)?;
            match size {
                GprSize::B32 => asm.movss_mr(mem, scratch)?,
                GprSize::B64 => asm.movsd_mr(mem, scratch)?,
                _ => {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: unsupported scalar FP store size {size:?}"
                    )));
                }
            }
        } else {
            match size {
                GprSize::B32 => asm.movss_mr(mem, val)?,
                GprSize::B64 => asm.movsd_mr(mem, val)?,
                _ => {
                    return Err(CodegenError::new(format!(
                        "wz-x86_64: unsupported scalar FP store size {size:?}"
                    )));
                }
            }
        }
        Ok(())
    } else {
        Err(CodegenError::new(format!(
            "wz-x86_64: invalid Store value {val_preg}"
        )))
    }
}

fn emit_alu_with_rm(
    asm: &mut Assembler,
    op: EncAluOp,
    size: GprSize,
    dst: Gpr,
    src: GprRm,
) -> Result<(), CodegenError> {
    match src {
        GprRm::Reg(r) => asm.alu_rr(op, size, dst, r)?,
        GprRm::Mem(m) => asm.alu_rm(op, size, dst, m)?,
    }
    Ok(())
}

fn emit_lock_rmw(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AtomicRmwOp,
    size: GprSize,
    addr: VAddr,
) -> Result<(), CodegenError> {
    if op == AtomicRmwOp::FAdd {
        return Err(CodegenError::unsupported("atomic fadd"));
    }

    let dst = def_gpr(ctx, inst, 0)?;
    let vals = non_addr_use_pregs(ctx, inst, addr)?;
    let val_preg = *vals.first().ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: LockRmw inst {} missing value operand",
            inst.0
        ))
    })?;
    let val = gpr_of(val_preg).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: LockRmw inst {} expected GPR value, got {val_preg}",
            inst.0
        ))
    })?;
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;

    match op {
        AtomicRmwOp::Xchg => {
            if mem_uses_reg(&mem, dst) {
                asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, val)?;
                asm.xchg_rm(size, SCRATCH_GPR_EMIT, GprRm::Mem(mem))?;
                emit_mov_extend_rr(asm, size, GprSize::B64, false, dst, SCRATCH_GPR_EMIT)?;
            } else {
                if dst != val {
                    asm.mov_rr(GprSize::B64, dst, val)?;
                }
                asm.xchg_rm(size, dst, GprRm::Mem(mem))?;
            }
        }
        AtomicRmwOp::Add => {
            if mem_uses_reg(&mem, dst) {
                asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, val)?;
                asm.lock_xadd(size, mem, SCRATCH_GPR_EMIT)?;
                emit_mov_extend_rr(asm, size, GprSize::B64, false, dst, SCRATCH_GPR_EMIT)?;
            } else {
                if dst != val {
                    asm.mov_rr(GprSize::B64, dst, val)?;
                }
                asm.lock_xadd(size, mem, dst)?;
            }
        }
        AtomicRmwOp::Sub => {
            asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, val)?;
            asm.neg(size, GprRm::Reg(SCRATCH_GPR_EMIT))?;
            asm.lock_xadd(size, mem, SCRATCH_GPR_EMIT)?;
            emit_mov_extend_rr(asm, size, GprSize::B64, false, dst, SCRATCH_GPR_EMIT)?;
        }
        AtomicRmwOp::And
        | AtomicRmwOp::Nand
        | AtomicRmwOp::Or
        | AtomicRmwOp::Xor
        | AtomicRmwOp::Max
        | AtomicRmwOp::Min
        | AtomicRmwOp::UMax
        | AtomicRmwOp::UMin => {
            if mem_uses_reg(&mem, Gpr::Rax) {
                return Err(CodegenError::new(
                    "wz-x86_64: LockRmw CAS loop memory address must not use rax".to_owned(),
                ));
            }
            let need_save_rax = dst != Gpr::Rax;
            let val_in_rax = val == Gpr::Rax;
            let pushed_rax = need_save_rax || val_in_rax;

            let cas_mem = if pushed_rax {
                asm.push(Gpr::Rax);
                adjust_rsp_mem(mem, 8)?
            } else {
                mem
            };
            let val_rm = if val_in_rax {
                GprRm::Mem(Mem::base(Gpr::Rsp, 0))
            } else {
                GprRm::Reg(val)
            };

            emit_gpr_load(asm, size, false, Gpr::Rax, cas_mem)?;
            let retry = asm.create_label();
            asm.bind_label(retry);
            asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, Gpr::Rax)?;

            match op {
                AtomicRmwOp::And => {
                    emit_alu_with_rm(asm, EncAluOp::And, size, SCRATCH_GPR_EMIT, val_rm)?;
                }
                AtomicRmwOp::Or => {
                    emit_alu_with_rm(asm, EncAluOp::Or, size, SCRATCH_GPR_EMIT, val_rm)?;
                }
                AtomicRmwOp::Xor => {
                    emit_alu_with_rm(asm, EncAluOp::Xor, size, SCRATCH_GPR_EMIT, val_rm)?;
                }
                AtomicRmwOp::Nand => {
                    emit_alu_with_rm(asm, EncAluOp::And, size, SCRATCH_GPR_EMIT, val_rm)?;
                    asm.not(size, GprRm::Reg(SCRATCH_GPR_EMIT))?;
                }
                AtomicRmwOp::Max | AtomicRmwOp::Min | AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
                    emit_alu_with_rm(asm, EncAluOp::Cmp, size, SCRATCH_GPR_EMIT, val_rm)?;
                    let cc = match op {
                        AtomicRmwOp::Max => Cc::L,
                        AtomicRmwOp::Min => Cc::G,
                        AtomicRmwOp::UMax => Cc::B,
                        _ => Cc::A,
                    };
                    let cmov_size = if size == GprSize::B8 {
                        GprSize::B32
                    } else {
                        size
                    };
                    asm.cmovcc(cc, cmov_size, SCRATCH_GPR_EMIT, val_rm)?;
                }
                _ => unreachable!(),
            }

            asm.cmpxchg(size, GprRm::Mem(cas_mem), SCRATCH_GPR_EMIT, true)?;
            asm.jcc_label(Cc::Ne, retry);

            if need_save_rax {
                emit_mov_extend_rr(asm, size, GprSize::B64, false, dst, Gpr::Rax)?;
                asm.pop(Gpr::Rax);
            } else if val_in_rax {
                asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rsp), 8)?;
            }
        }
        AtomicRmwOp::FAdd => unreachable!(),
    }
    Ok(())
}

fn emit_lock_cmpxchg(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    size: GprSize,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;
    let uses = non_addr_use_pregs(ctx, inst, addr)?;
    let mut gpr_uses = Vec::with_capacity(uses.len());
    for p in uses {
        gpr_uses.push(gpr_of(p).ok_or_else(|| {
            CodegenError::new(format!(
                "wz-x86_64: LockCmpXchg inst {} expected GPR use, got {p}",
                inst.0
            ))
        })?);
    }

    // `expected` is fixed in `rax`; `desired` is the other non-address use.
    let desired = match gpr_uses.as_slice() {
        [single] => *single,
        [a, b] => {
            if *a == Gpr::Rax {
                *b
            } else {
                *a
            }
        }
        _ => {
            return Err(CodegenError::new(format!(
                "wz-x86_64: LockCmpXchg inst {} expects 1 or 2 non-addr uses, got {}",
                inst.0,
                gpr_uses.len()
            )));
        }
    };

    asm.cmpxchg(size, GprRm::Mem(mem), desired, true)?;

    // If a second result def is present, materialize the `ZF` exchange-success boolean.
    let defs = all_def_gprs(ctx, inst)?;
    if defs.len() >= 2 {
        let ok_dst = if defs[0] == Gpr::Rax {
            defs[1]
        } else {
            defs[0]
        };
        asm.setcc(Cc::E, GprRm::Reg(ok_dst))?;
        asm.movzx(GprSize::B32, ok_dst, GprSize::B8, GprRm::Reg(ok_dst))?;
    }
    Ok(())
}

fn offset_mem(mem: Mem, delta: i32) -> Result<Mem, CodegenError> {
    let add = |d: i32| {
        d.checked_add(delta).ok_or_else(|| {
            CodegenError::new("wz-x86_64: memory displacement overflow in 128-bit atomic".to_owned())
        })
    };
    match mem {
        Mem::Base { base, disp, seg } => Ok(Mem::Base {
            base,
            disp: add(disp)?,
            seg,
        }),
        Mem::BaseIndex {
            base,
            index,
            scale,
            disp,
            seg,
        } => Ok(Mem::BaseIndex {
            base,
            index,
            scale,
            disp: add(disp)?,
            seg,
        }),
        Mem::IndexDisp {
            index,
            scale,
            disp,
            seg,
        } => Ok(Mem::IndexDisp {
            index,
            scale,
            disp: add(disp)?,
            seg,
        }),
        Mem::RipLabel { label, addend } => Ok(Mem::RipLabel {
            label,
            addend: add(addend)?,
        }),
        Mem::RipSym { sym, reloc, addend } => Ok(Mem::RipSym {
            sym,
            reloc,
            addend: addend.wrapping_add(i64::from(delta)),
        }),
    }
}

fn emit_lock_cmpxchg16b(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;
    asm.cmpxchg16b(mem, true)?;
    Ok(())
}

fn emit_lock_store16b(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;
    if mem_uses_reg(&mem, Gpr::Rax) || mem_uses_reg(&mem, Gpr::Rdx) {
        return Err(CodegenError::new(
            "wz-x86_64: LockStore16B memory address must not use rax or rdx".to_owned(),
        ));
    }
    let mem_hi = offset_mem(mem, 8)?;
    asm.mov_rm(GprSize::B64, Gpr::Rax, mem)?;
    asm.mov_rm(GprSize::B64, Gpr::Rdx, mem_hi)?;
    let retry = asm.create_label();
    asm.bind_label(retry);
    asm.cmpxchg16b(mem, true)?;
    asm.jcc_label(Cc::Ne, retry);
    Ok(())
}

fn emit_inline_fill_pattern(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    byte: Option<u8>,
    byte_reg: Option<Gpr>,
    vec_reg: Option<(VecReg, VecWidth)>,
    need_gpr: bool,
) -> Result<(), CodegenError> {
    let pat = SCRATCH_GPR_EMIT;
    let use_avx = cfg.features.supports_avx();
    match byte {
        Some(0) => {
            if need_gpr {
                asm.alu_rr(EncAluOp::Xor, GprSize::B32, pat, pat)?;
            }
            if let Some((v, vw)) = vec_reg {
                emit_vec_zero(asm, cfg, vw, v)?;
            }
        }
        Some(0xff) => {
            if need_gpr {
                asm.mov_ri32(GprSize::B64, pat, -1);
            }
            if let Some((v, vw)) = vec_reg {
                if v.enc() >= 16 || vw == VecWidth::V512 {
                    asm.evex_vpternlogd(EvexConfig::new(vw), v, v, VecRm::Reg(v), 0xFF)?;
                } else if use_avx && (vw == VecWidth::V128 || cfg.features.supports_avx2()) {
                    asm.vpcmpeqb(vw, v, v, VecRm::Reg(v))?;
                } else {
                    asm.pcmpeqb(v, VecRm::Reg(v))?;
                }
            }
        }
        Some(b) => {
            let pat64 = u64::from(b) * 0x0101_0101_0101_0101u64;
            if need_gpr || (!use_avx && vec_reg.is_some_and(|(v, _)| v.enc() < 16)) {
                asm.mov_ri64(pat, pat64);
            }
            if let Some((v, vw)) = vec_reg {
                if use_avx || v.enc() >= 16 {
                    let lbl = asm.add_const_pool(16, vec![b; vw.bytes() as usize]);
                    emit_vec_load_unaligned(asm, cfg, vw, v, Mem::rip_label(lbl))?;
                } else {
                    asm.movq_to_xmm(v, GprRm::Reg(pat))?;
                    asm.punpcklqdq(v, VecRm::Reg(v))?;
                }
            }
        }
        None => {
            let br = byte_reg.ok_or_else(|| {
                CodegenError::new("wz-x86_64: InlineFill missing dynamic byte operand".to_owned())
            })?;
            let (v, _) = vec_reg.ok_or_else(|| {
                CodegenError::new("wz-x86_64: InlineFill missing scratch xmm operand".to_owned())
            })?;
            asm.movzx(GprSize::B32, pat, GprSize::B8, GprRm::Reg(br))?;
            asm.movq_to_xmm(v, GprRm::Reg(pat))?;
            asm.punpcklbw(v, VecRm::Reg(v))?;
            asm.punpcklwd(v, VecRm::Reg(v))?;
            asm.pshufd(v, VecRm::Reg(v), 0)?;
            if need_gpr {
                asm.movq_from_xmm(GprRm::Reg(pat), v)?;
            }
        }
    }
    Ok(())
}

fn emit_inline_fill(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    len: u32,
    byte: Option<u8>,
) -> Result<(), CodegenError> {
    if len == 0 {
        return Ok(());
    }
    let dst = gpr_op(ctx.alloc, inst, 0)?;
    let byte_reg = if byte.is_none() {
        Some(gpr_op(ctx.alloc, inst, 1)?)
    } else {
        None
    };
    let use_avx = ctx.cfg.features.supports_avx();
    let use_avx2 = ctx.cfg.features.supports_avx2();

    // Avoid legacy SSE byte-splat transitions when AVX is active for small dynamic fills.
    if len < 16
        && use_avx
        && let Some(br) = byte_reg
    {
        for off in 0..len {
            asm.mov_mr(
                GprSize::B8,
                Mem::Base {
                    base: dst,
                    disp: off as i32,
                    seg: None,
                },
                br,
            )?;
        }
        return Ok(());
    }

    let raw_vec = if len >= 16 || byte.is_none() {
        let vidx = if byte.is_none() { 2 } else { 1 };
        Some(vec_op(ctx.alloc, inst, vidx)?.0)
    } else {
        None
    };

    if len >= 16 {
        let v = raw_vec.unwrap();
        let use_v256 = ctx.vcode.uses_wide_avx && use_avx2 && len >= 32 && v.enc() < 16;
        let vw = if use_v256 {
            VecWidth::V256
        } else {
            VecWidth::V128
        };
        let step = vw.bytes();
        let store_vec = if byte.is_none() && use_avx2 {
            let br = byte_reg.unwrap();
            let bv = if v.enc() < 16 {
                v
            } else {
                if !scratch_xmm_available(ctx) {
                    return Err(CodegenError::new(
                        "wz-x86_64: AVX-512VL InlineFill needs scratch XMM".to_owned(),
                    ));
                }
                VecReg::new(SCRATCH_VEC_IDX)
            };
            let mem0 = Mem::Base {
                base: dst,
                disp: 0,
                seg: None,
            };
            asm.mov_mr(GprSize::B8, mem0, br)?;
            asm.vpbroadcastb(vw, bv, VecRm::Mem(mem0))?;
            bv
        } else {
            emit_inline_fill_pattern(asm, ctx.cfg, byte, byte_reg, Some((v, vw)), false)?;
            v
        };
        let mut off = 0u32;
        while off + step <= len {
            emit_vec_store_unaligned(
                asm,
                ctx.cfg,
                vw,
                Mem::Base {
                    base: dst,
                    disp: off as i32,
                    seg: None,
                },
                store_vec,
            )?;
            off += step;
        }
        if off < len {
            emit_vec_store_unaligned(
                asm,
                ctx.cfg,
                vw,
                Mem::Base {
                    base: dst,
                    disp: (len - step) as i32,
                    seg: None,
                },
                store_vec,
            )?;
        }
        return Ok(());
    }

    let vec_reg = raw_vec.map(|v| (v, VecWidth::V128));
    emit_inline_fill_pattern(asm, ctx.cfg, byte, byte_reg, vec_reg, true)?;
    let pat = SCRATCH_GPR_EMIT;
    let mut emit_store_gpr = |size: GprSize, disp: i32| -> Result<(), CodegenError> {
        asm.mov_mr(
            size,
            Mem::Base {
                base: dst,
                disp,
                seg: None,
            },
            pat,
        )?;
        Ok(())
    };
    if len >= 8 {
        emit_store_gpr(GprSize::B64, 0)?;
        if len > 8 {
            emit_store_gpr(GprSize::B64, (len - 8) as i32)?;
        }
    } else if len >= 4 {
        emit_store_gpr(GprSize::B32, 0)?;
        if len > 4 {
            emit_store_gpr(GprSize::B32, (len - 4) as i32)?;
        }
    } else if len >= 2 {
        emit_store_gpr(GprSize::B16, 0)?;
        if len > 2 {
            emit_store_gpr(GprSize::B16, (len - 2) as i32)?;
        }
    } else {
        emit_store_gpr(GprSize::B8, 0)?;
    }
    Ok(())
}

fn emit_inline_fill_dyn(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    byte: Option<u8>,
) -> Result<(), CodegenError> {
    let dst = gpr_op(ctx.alloc, inst, 0)?;
    let len = gpr_op(ctx.alloc, inst, 1)?;
    let cur = gpr_op(ctx.alloc, inst, 2)?;
    let rem = gpr_op(ctx.alloc, inst, 3)?;
    let (raw_v, _) = vec_op(ctx.alloc, inst, 4)?;
    let byte_reg = if byte.is_none() {
        Some(gpr_op(ctx.alloc, inst, 5)?)
    } else {
        None
    };

    let dyn_avx2_byte = byte.is_none() && ctx.cfg.features.supports_avx2();
    let v = if dyn_avx2_byte && raw_v.enc() >= 16 {
        if !scratch_xmm_available(ctx) {
            return Err(CodegenError::new(
                "wz-x86_64: AVX-512VL InlineFillDyn needs scratch XMM".to_owned(),
            ));
        }
        VecReg::new(SCRATCH_VEC_IDX)
    } else {
        raw_v
    };

    if !dyn_avx2_byte {
        emit_inline_fill_pattern(
            asm,
            ctx.cfg,
            byte,
            byte_reg,
            Some((v, VecWidth::V128)),
            true,
        )?;
    }
    let pat = SCRATCH_GPR_EMIT;

    if cur != dst {
        asm.mov_rr(GprSize::B64, cur, dst)?;
    }
    if rem != len {
        asm.mov_rr(GprSize::B64, rem, len)?;
    }

    let lbl_loop128 = asm.create_label();
    let lbl_lt128 = asm.create_label();
    let lbl_lt64 = asm.create_label();
    let lbl_tail16 = asm.create_label();
    let lbl_lt16 = asm.create_label();
    let lbl_lt8 = asm.create_label();
    let lbl_lt4 = asm.create_label();
    let lbl_lt2 = asm.create_label();
    let lbl_done = asm.create_label();

    if dyn_avx2_byte {
        // Avoid dereferencing `[cur]` when `rem == 0` and avoid legacy SSE byte splat.
        asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 16)?;
        asm.jcc_label(Cc::B, lbl_lt16);
        let mem0 = Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        };
        asm.mov_mr(GprSize::B8, mem0, byte_reg.unwrap())?;
        asm.vpbroadcastb(VecWidth::V128, v, VecRm::Mem(mem0))?;
    }

    asm.alu_ri(EncAluOp::Sub, GprSize::B64, GprRm::Reg(rem), 128)?;
    asm.jcc_label(Cc::B, lbl_lt128);

    asm.bind_label(lbl_loop128);
    for disp in [0, 16, 32, 48, 64, 80, 96, 112] {
        emit_vec_store_unaligned(
            asm,
            ctx.cfg,
            VecWidth::V128,
            Mem::Base {
                base: cur,
                disp,
                seg: None,
            },
            v,
        )?;
    }
    asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(cur), 128)?;
    asm.alu_ri(EncAluOp::Sub, GprSize::B64, GprRm::Reg(rem), 128)?;
    asm.jcc_label(Cc::Ae, lbl_loop128);

    asm.bind_label(lbl_lt128);
    asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(rem), 128)?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 64)?;
    asm.jcc_label(Cc::B, lbl_lt64);
    for disp in [0, 16, 32, 48] {
        emit_vec_store_unaligned(
            asm,
            ctx.cfg,
            VecWidth::V128,
            Mem::Base {
                base: cur,
                disp,
                seg: None,
            },
            v,
        )?;
    }
    asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(cur), 64)?;
    asm.alu_ri(EncAluOp::Sub, GprSize::B64, GprRm::Reg(rem), 64)?;

    asm.bind_label(lbl_lt64);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 16)?;
    asm.jcc_label(Cc::B, lbl_lt16);
    emit_vec_store_unaligned(
        asm,
        ctx.cfg,
        VecWidth::V128,
        Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        },
        v,
    )?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 32)?;
    asm.jcc_label(Cc::Be, lbl_tail16);
    emit_vec_store_unaligned(
        asm,
        ctx.cfg,
        VecWidth::V128,
        Mem::Base {
            base: cur,
            disp: 16,
            seg: None,
        },
        v,
    )?;
    emit_vec_store_unaligned(
        asm,
        ctx.cfg,
        VecWidth::V128,
        Mem::BaseIndex {
            base: cur,
            index: rem,
            scale: Scale::S1,
            disp: -32,
            seg: None,
        },
        v,
    )?;
    asm.bind_label(lbl_tail16);
    emit_vec_store_unaligned(
        asm,
        ctx.cfg,
        VecWidth::V128,
        Mem::BaseIndex {
            base: cur,
            index: rem,
            scale: Scale::S1,
            disp: -16,
            seg: None,
        },
        v,
    )?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt16);
    if dyn_avx2_byte {
        let br = byte_reg.unwrap();
        let lbl_byte = asm.create_label();
        asm.test_rr(GprSize::B64, rem, rem)?;
        asm.jcc_label(Cc::E, lbl_done);
        asm.bind_label(lbl_byte);
        asm.mov_mr(
            GprSize::B8,
            Mem::Base {
                base: cur,
                disp: 0,
                seg: None,
            },
            br,
        )?;
        asm.alu_ri(EncAluOp::Add, GprSize::B64, GprRm::Reg(cur), 1)?;
        asm.alu_ri(EncAluOp::Sub, GprSize::B64, GprRm::Reg(rem), 1)?;
        asm.jcc_label(Cc::Ne, lbl_byte);
        asm.bind_label(lbl_done);
        return Ok(());
    }
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 8)?;
    asm.jcc_label(Cc::B, lbl_lt8);
    asm.mov_mr(
        GprSize::B64,
        Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        },
        pat,
    )?;
    asm.mov_mr(
        GprSize::B64,
        Mem::BaseIndex {
            base: cur,
            index: rem,
            scale: Scale::S1,
            disp: -8,
            seg: None,
        },
        pat,
    )?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt8);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 4)?;
    asm.jcc_label(Cc::B, lbl_lt4);
    asm.mov_mr(
        GprSize::B32,
        Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        },
        pat,
    )?;
    asm.mov_mr(
        GprSize::B32,
        Mem::BaseIndex {
            base: cur,
            index: rem,
            scale: Scale::S1,
            disp: -4,
            seg: None,
        },
        pat,
    )?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt4);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(rem), 2)?;
    asm.jcc_label(Cc::B, lbl_lt2);
    asm.mov_mr(
        GprSize::B16,
        Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        },
        pat,
    )?;
    asm.mov_mr(
        GprSize::B16,
        Mem::BaseIndex {
            base: cur,
            index: rem,
            scale: Scale::S1,
            disp: -2,
            seg: None,
        },
        pat,
    )?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt2);
    asm.test_rr(GprSize::B64, rem, rem)?;
    asm.jcc_label(Cc::E, lbl_done);
    asm.mov_mr(
        GprSize::B8,
        Mem::Base {
            base: cur,
            disp: 0,
            seg: None,
        },
        pat,
    )?;

    asm.bind_label(lbl_done);
    Ok(())
}

fn emit_inline_copy(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    len: u32,
    overlap_safe: bool,
) -> Result<(), CodegenError> {
    if len == 0 {
        return Ok(());
    }
    let dst = gpr_op(ctx.alloc, inst, 0)?;
    let src = gpr_op(ctx.alloc, inst, 1)?;
    let mem_off = |base: Gpr, disp: i32| Mem::Base {
        base,
        disp,
        seg: None,
    };

    if len < 16 {
        let t0 = SCRATCH_GPR_EMIT;
        match len {
            1 => {
                asm.movzx(GprSize::B32, t0, GprSize::B8, GprRm::Mem(mem_off(src, 0)))?;
                asm.mov_mr(GprSize::B8, mem_off(dst, 0), t0)?;
            }
            2 => {
                asm.movzx(GprSize::B32, t0, GprSize::B16, GprRm::Mem(mem_off(src, 0)))?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 0), t0)?;
            }
            3 => {
                let t1 = gpr_op(ctx.alloc, inst, 2)?;
                asm.movzx(GprSize::B32, t0, GprSize::B16, GprRm::Mem(mem_off(src, 0)))?;
                asm.movzx(GprSize::B32, t1, GprSize::B16, GprRm::Mem(mem_off(src, 1)))?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 1), t1)?;
            }
            4 => {
                asm.mov_rm(GprSize::B32, t0, mem_off(src, 0))?;
                asm.mov_mr(GprSize::B32, mem_off(dst, 0), t0)?;
            }
            5..=7 => {
                let t1 = gpr_op(ctx.alloc, inst, 2)?;
                let tail = (len - 4) as i32;
                asm.mov_rm(GprSize::B32, t0, mem_off(src, 0))?;
                asm.mov_rm(GprSize::B32, t1, mem_off(src, tail))?;
                asm.mov_mr(GprSize::B32, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B32, mem_off(dst, tail), t1)?;
            }
            8 => {
                asm.mov_rm(GprSize::B64, t0, mem_off(src, 0))?;
                asm.mov_mr(GprSize::B64, mem_off(dst, 0), t0)?;
            }
            9..=15 => {
                let t1 = gpr_op(ctx.alloc, inst, 2)?;
                let tail = (len - 8) as i32;
                asm.mov_rm(GprSize::B64, t0, mem_off(src, 0))?;
                asm.mov_rm(GprSize::B64, t1, mem_off(src, tail))?;
                asm.mov_mr(GprSize::B64, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B64, mem_off(dst, tail), t1)?;
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    // Collect minimal covering 16-byte chunk offsets (with overlapping tail chunk when len % 16 != 0).
    let mut offsets: Vec<i32> = Vec::with_capacity(len.div_ceil(16) as usize);
    let mut off = 0u32;
    while off + 16 <= len {
        offsets.push(off as i32);
        off += 16;
    }
    if off < len {
        offsets.push((len - 16) as i32);
    }

    if overlap_safe {
        // Memmove: load ALL source chunks into registers before storing ANY destination chunk.
        let mut regs: Vec<VecReg> = Vec::with_capacity(offsets.len());
        for i in 0..offsets.len() {
            regs.push(vec_op(ctx.alloc, inst, 2 + i)?.0);
        }
        for (&disp, &vr) in offsets.iter().zip(&regs) {
            emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, vr, mem_off(src, disp))?;
        }
        for (&disp, &vr) in offsets.iter().zip(&regs) {
            emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, disp), vr)?;
        }
    } else if len == 16 {
        let v0 = vec_op(ctx.alloc, inst, 2)?.0;
        emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, 0))?;
        emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, 0), v0)?;
    } else {
        // Memcpy (17..=128B): pair loads/stores across 2 XMM registers for ILP with low pressure.
        let v0 = vec_op(ctx.alloc, inst, 2)?.0;
        let v1 = vec_op(ctx.alloc, inst, 3)?.0;
        let mut i = 0usize;
        while i + 1 < offsets.len() {
            let d0 = offsets[i];
            let d1 = offsets[i + 1];
            emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, d0))?;
            emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v1, mem_off(src, d1))?;
            emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d0), v0)?;
            emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d1), v1)?;
            i += 2;
        }
        if i < offsets.len() {
            let d = offsets[i];
            emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, d))?;
            emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d), v0)?;
        }
    }
    Ok(())
}

fn emit_inline_copy_dyn(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    sym: SymRef,
) -> Result<(), CodegenError> {
    let dst = gpr_op(ctx.alloc, inst, 0)?;
    let src = gpr_op(ctx.alloc, inst, 1)?;
    let len = gpr_op(ctx.alloc, inst, 2)?;
    // `InlineCopyDyn` carries `CallClobberSet` (all volatile regs clobbered); `r11`, `r9`,
    // `xmm0`, and `xmm1` are always volatile and disjoint from arg regs on both Win64 and SysV64.
    let t0 = SCRATCH_GPR_EMIT;
    let t1 = Gpr::R9;
    let v0 = VecReg::XMM0;
    let v1 = VecReg::XMM1;

    let mem_off = |base: Gpr, disp: i32| Mem::Base {
        base,
        disp,
        seg: None,
    };
    let mem_end = |base: Gpr, disp: i32| Mem::BaseIndex {
        base,
        index: len,
        scale: Scale::S1,
        disp,
        seg: None,
    };

    let lbl_call = asm.create_label();
    let lbl_tail16 = asm.create_label();
    let lbl_lt16 = asm.create_label();
    let lbl_lt8 = asm.create_label();
    let lbl_lt4 = asm.create_label();
    let lbl_lt2 = asm.create_label();
    let lbl_done = asm.create_label();

    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 64)?;
    asm.jcc_label(Cc::A, lbl_call);

    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 16)?;
    asm.jcc_label(Cc::B, lbl_lt16);

    emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, 0))?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 32)?;
    asm.jcc_label(Cc::Be, lbl_tail16);

    // 33..=64 bytes: four overlapping 16B unaligned vector loads/stores.
    emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v1, mem_off(src, 16))?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, 0), v0)?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, 16), v1)?;
    emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_end(src, -32))?;
    emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v1, mem_end(src, -16))?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_end(dst, -32), v0)?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_end(dst, -16), v1)?;
    asm.jmp_label(lbl_done);

    // 16..=32 bytes: two overlapping 16B loads before stores.
    asm.bind_label(lbl_tail16);
    emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v1, mem_end(src, -16))?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, 0), v0)?;
    emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_end(dst, -16), v1)?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt16);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 8)?;
    asm.jcc_label(Cc::B, lbl_lt8);
    asm.mov_rm(GprSize::B64, t0, mem_off(src, 0))?;
    asm.mov_rm(GprSize::B64, t1, mem_end(src, -8))?;
    asm.mov_mr(GprSize::B64, mem_off(dst, 0), t0)?;
    asm.mov_mr(GprSize::B64, mem_end(dst, -8), t1)?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt8);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 4)?;
    asm.jcc_label(Cc::B, lbl_lt4);
    asm.mov_rm(GprSize::B32, t0, mem_off(src, 0))?;
    asm.mov_rm(GprSize::B32, t1, mem_end(src, -4))?;
    asm.mov_mr(GprSize::B32, mem_off(dst, 0), t0)?;
    asm.mov_mr(GprSize::B32, mem_end(dst, -4), t1)?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt4);
    asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(len), 2)?;
    asm.jcc_label(Cc::B, lbl_lt2);
    asm.movzx(GprSize::B32, t0, GprSize::B16, GprRm::Mem(mem_off(src, 0)))?;
    asm.movzx(GprSize::B32, t1, GprSize::B16, GprRm::Mem(mem_end(src, -2)))?;
    asm.mov_mr(GprSize::B16, mem_off(dst, 0), t0)?;
    asm.mov_mr(GprSize::B16, mem_end(dst, -2), t1)?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_lt2);
    asm.test_rr(GprSize::B64, len, len)?;
    asm.jcc_label(Cc::E, lbl_done);
    asm.movzx(GprSize::B32, t0, GprSize::B8, GprRm::Mem(mem_off(src, 0)))?;
    asm.mov_mr(GprSize::B8, mem_off(dst, 0), t0)?;
    asm.jmp_label(lbl_done);

    asm.bind_label(lbl_call);
    if ctx.vcode.uses_wide_avx && ctx.cfg.features.supports_avx() {
        asm.vzeroupper();
    }
    asm.call_sym(sym);

    asm.bind_label(lbl_done);
    Ok(())
}

// =============================================================================
// Calls, Peeled-Outlier PIC Jump Tables & CPUID/XGETBV Probe
// =============================================================================

fn emit_call_vzeroupper_if_needed(asm: &mut Assembler, ctx: &EmitCtx<'_>, inst: Inst) {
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

fn emit_switch_jump_table(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    data: &SwitchJumpTableData,
    next_block: Option<MBlock>,
) -> Result<(), CodegenError> {
    let key = use_gpr(ctx, inst, 0)?;
    let default_lbl = block_label(ctx.block_labels, data.default)?;

    // 1. If there is no jump table and >= 6 sorted sparse cases, emit a binary search tree
    //    (`O(log N)` comparisons instead of linear scan).
    if data.targets.is_empty() && data.outliers.len() >= 6 {
        emit_switch_bst(asm, ctx.block_labels, key, &data.outliers, default_lbl)?;
        return Ok(());
    }

    // 1b. Peel 0..=3 distant sparse outlier cases as upfront `cmp; je` branches.
    //    Never mutate `key` so it remains live-intact in all target blocks and `default`.
    let imm_scratch = Gpr::R11;
    for &(val, target) in &data.outliers {
        if let Ok(imm32) = i32::try_from(val) {
            asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(key), imm32)?;
        } else {
            emit_mov_imm_gpr(asm, GprSize::B64, imm_scratch, val as u64);
            asm.alu_rr(EncAluOp::Cmp, GprSize::B64, key, imm_scratch)?;
        }
        asm.jcc_label(Cc::E, block_label(ctx.block_labels, target)?);
    }

    if data.targets.is_empty() {
        if Some(data.default) != next_block {
            asm.jmp_label(default_lbl);
        }
        return Ok(());
    }

    // 2. Copy `key` into `r11` (`idx_reg`) so `key` is preserved, bias by `core_lo`,
    //    and unsigned-compare against `span - 1` (`ja default`).
    let idx_reg = Gpr::R11;
    let tbl_reg = Gpr::R10;
    if key != idx_reg {
        asm.mov_rr(GprSize::B64, idx_reg, key)?;
    }

    if data.core_lo != 0 {
        if let Ok(lo32) = i32::try_from(data.core_lo) {
            asm.alu_ri(EncAluOp::Sub, GprSize::B64, GprRm::Reg(idx_reg), lo32)?;
        } else {
            emit_mov_imm_gpr(asm, GprSize::B64, tbl_reg, data.core_lo as u64);
            asm.alu_rr(EncAluOp::Sub, GprSize::B64, idx_reg, tbl_reg)?;
        }
    }

    let max_idx = (data.targets.len() - 1) as u64;
    if let Ok(max32) = i32::try_from(max_idx) {
        asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(idx_reg), max32)?;
    } else {
        emit_mov_imm_gpr(asm, GprSize::B64, tbl_reg, max_idx);
        asm.alu_rr(EncAluOp::Cmp, GprSize::B64, idx_reg, tbl_reg)?;
    }
    asm.jcc_label(Cc::A, default_lbl);

    // 3. Emit 4-byte aligned PIC 32-bit relative jump table with zero text relocations:
    //      lea    r10, [rip + .Ljt]
    //      movsxd r11, dword ptr [r10 + r11*4]   ; reads idx from r11 before overwriting r11
    //      add    r10, r11
    //      jmp    r10
    let mut jt_targets = Vec::with_capacity(data.targets.len());
    for &t in &data.targets {
        jt_targets.push(block_label(ctx.block_labels, t)?);
    }
    let jt_lbl = asm.add_jump_table(jt_targets);

    asm.lea(GprSize::B64, tbl_reg, Mem::rip_label(jt_lbl))?;
    asm.movsxd(
        idx_reg,
        GprRm::Mem(Mem::base_index(tbl_reg, idx_reg, Scale::S4, 0)),
    )?;
    asm.alu_rr(EncAluOp::Add, GprSize::B64, tbl_reg, idx_reg)?;
    asm.jmp_reg(tbl_reg);
    Ok(())
}

fn emit_switch_bst(
    asm: &mut Assembler,
    block_labels: &[LabelId],
    key: Gpr,
    cases: &[(i64, MBlock)],
    default_lbl: LabelId,
) -> Result<(), CodegenError> {
    if cases.len() <= 3 {
        for &(val, target) in cases {
            if let Ok(imm32) = i32::try_from(val) {
                asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(key), imm32)?;
            } else {
                emit_mov_imm_gpr(asm, GprSize::B64, Gpr::R11, val as u64);
                asm.alu_rr(EncAluOp::Cmp, GprSize::B64, key, Gpr::R11)?;
            }
            asm.jcc_label(Cc::E, block_label(block_labels, target)?);
        }
        asm.jmp_label(default_lbl);
        return Ok(());
    }
    let mid = cases.len() / 2;
    let (mid_val, mid_target) = cases[mid];
    let right_lbl = asm.create_label();
    if let Ok(imm32) = i32::try_from(mid_val) {
        asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(key), imm32)?;
    } else {
        emit_mov_imm_gpr(asm, GprSize::B64, Gpr::R11, mid_val as u64);
        asm.alu_rr(EncAluOp::Cmp, GprSize::B64, key, Gpr::R11)?;
    }
    asm.jcc_label(Cc::E, block_label(block_labels, mid_target)?);
    asm.jcc_label(Cc::G, right_lbl);
    emit_switch_bst(asm, block_labels, key, &cases[..mid], default_lbl)?;
    asm.bind_label(right_lbl);
    emit_switch_bst(asm, block_labels, key, &cases[mid + 1..], default_lbl)?;
    Ok(())
}

fn emit_cmp_gpr_u64(asm: &mut Assembler, reg: Gpr, val: u64) -> Result<(), CodegenError> {
    if let Ok(imm32) = i32::try_from(val as i64) {
        asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(reg), imm32)?;
    } else {
        emit_mov_imm_gpr(asm, GprSize::B64, SCRATCH_GPR_EMIT, val);
        asm.alu_rr(EncAluOp::Cmp, GprSize::B64, reg, SCRATCH_GPR_EMIT)?;
    }
    Ok(())
}

fn emit_switch_128(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    data: &Switch128Data,
    next_block: Option<MBlock>,
) -> Result<(), CodegenError> {
    let lo = use_gpr(ctx, inst, 0)?;
    let hi = use_gpr(ctx, inst, 1)?;
    debug_assert_ne!(lo, SCRATCH_GPR_EMIT);
    debug_assert_ne!(hi, SCRATCH_GPR_EMIT);
    let default_lbl = block_label(ctx.block_labels, data.default)?;

    if data.cases.iter().all(|&(val, _)| (val >> 64) == 0) {
        // Fast path: all cases fit in low 64 bits -> single `cmp hi, 0; jne default`.
        asm.alu_ri(EncAluOp::Cmp, GprSize::B64, GprRm::Reg(hi), 0)?;
        asm.jcc_label(Cc::Ne, default_lbl);
        for &(val, target) in &data.cases {
            emit_cmp_gpr_u64(asm, lo, val as u64)?;
            asm.jcc_label(Cc::E, block_label(ctx.block_labels, target)?);
        }
    } else {
        for &(val, target) in &data.cases {
            let next_case = asm.create_label();
            emit_cmp_gpr_u64(asm, hi, (val >> 64) as u64)?;
            asm.jcc_label(Cc::Ne, next_case);
            emit_cmp_gpr_u64(asm, lo, val as u64)?;
            asm.jcc_label(Cc::E, block_label(ctx.block_labels, target)?);
            asm.bind_label(next_case);
        }
    }

    if Some(data.default) != next_block {
        asm.jmp_label(default_lbl);
    }
    Ok(())
}

fn emit_cpuid_xgetbv_probe(
    asm: &mut Assembler,
    leaf: u32,
    subleaf: u32,
    read_xcr0: bool,
) -> Result<(), CodegenError> {
    if !read_xcr0 {
        asm.mov_ri32(GprSize::B32, Gpr::Rax, leaf as i32);
        asm.mov_ri32(GprSize::B32, Gpr::Rcx, subleaf as i32);
        asm.cpuid();
        return Ok(());
    }

    // Strict OSXSAVE gate (`07-wz-x86_64.md` §2.2): verify `CPUID(1).ECX[27]` before
    // executing `xgetbv(ECX=0)` so non-OSXSAVE environments return `XCR0 = 0` without `#UD`.
    let _ = (leaf, subleaf);
    let no_xgetbv = asm.create_label();
    let done = asm.create_label();

    asm.mov_ri32(GprSize::B32, Gpr::Rax, 1);
    asm.mov_ri32(GprSize::B32, Gpr::Rcx, 0);
    asm.cpuid();
    asm.test_ri(GprSize::B32, GprRm::Reg(Gpr::Rcx), 1 << 27)?;
    asm.jcc_label(Cc::E, no_xgetbv);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.xgetbv();
    asm.jmp_label(done);

    asm.bind_label(no_xgetbv);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rdx, Gpr::Rdx)?;
    asm.bind_label(done);
    Ok(())
}

// =============================================================================
// Thread-Local Storage (`TlsAddr`) & Inline Assembly (`InlineAsm`)
// =============================================================================

fn emit_tls_addr(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    sym: SymRef,
    model: TlsModel,
) -> Result<(), CodegenError> {
    match model {
        TlsModel::ElfLe => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.mov_fs_zero(dst);
            asm.lea_tls_le(dst, sym, 0);
            Ok(())
        }
        TlsModel::ElfIe => {
            let dst = def_gpr(ctx, inst, 0)?;
            asm.mov_fs_zero(dst);
            asm.alu_rm(
                EncAluOp::Add,
                GprSize::B64,
                dst,
                Mem::rip_sym(sym, SymReloc::TlsIe, 0),
            )?;
            Ok(())
        }
        TlsModel::MachoTlv => {
            // Darwin x86-64 TLV protocol: load descriptor into `rdi`, call through `[rdi]`,
            // result returned in `rax` (which is the fixed def register of this instruction).
            asm.mov_rm(
                GprSize::B64,
                Gpr::Rdi,
                Mem::rip_sym(sym, SymReloc::TlsTlv, 0),
            )?;
            asm.call_mem(Mem::base(Gpr::Rdi, 0))?;
            Ok(())
        }
        TlsModel::CoffWin64 { tls_index } => {
            // Win64 PE/COFF TLS:
            //   mov r10d, dword ptr [rip + _tls_index]  (zero-extends to r10)
            //   mov dst, qword ptr gs:[0x58]            (TEB.ThreadLocalStoragePointer)
            //   mov dst, qword ptr [dst + r10*8]        (module TLS block base)
            //   lea dst, [dst + sym@SECREL32]           (offset within .tls)
            let dst = def_gpr(ctx, inst, 0)?;
            asm.mov_rm(
                GprSize::B32,
                SCRATCH_GPR_EMIT,
                Mem::rip_sym(tls_index, SymReloc::PcRel, 0),
            )?;
            asm.mov_gs_disp32(dst, 0x58);
            asm.mov_rm(
                GprSize::B64,
                dst,
                Mem::base_index(dst, SCRATCH_GPR_EMIT, Scale::S8, 0),
            )?;
            asm.lea_coff_secrel(dst, sym, 0);
            Ok(())
        }
    }
}

fn resolve_asm_reg(ctx: &EmitCtx<'_>, inst: Inst, r: AsmRegRef) -> Result<Gpr, CodegenError> {
    match r {
        AsmRegRef::Op(op_idx) => gpr_op(ctx.alloc, inst, usize::from(op_idx)),
        AsmRegRef::Fixed(g) => Ok(g),
    }
}

fn resolve_asm_vec_reg(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    r: AsmVecRegRef,
) -> Result<VecReg, CodegenError> {
    match r {
        AsmVecRegRef::Op(op_idx) => Ok(vec_op(ctx.alloc, inst, usize::from(op_idx))?.0),
        AsmVecRegRef::Fixed(v) => Ok(v),
    }
}

fn resolve_asm_gpr_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmOperand,
) -> Result<GprRm, CodegenError> {
    match op {
        AsmOperand::Reg { reg, .. } => Ok(GprRm::Reg(resolve_asm_reg(ctx, inst, reg)?)),
        AsmOperand::MemBaseDisp { base, disp, .. } => {
            Ok(GprRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)))
        }
        _ => Err(CodegenError::unsupported(
            "inline asm scalar instruction expected GPR or memory operand",
        )),
    }
}

fn resolve_asm_vec_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmOperand,
) -> Result<VecRm, CodegenError> {
    match op {
        AsmOperand::VecReg { reg, .. } => Ok(VecRm::Reg(resolve_asm_vec_reg(ctx, inst, reg)?)),
        AsmOperand::MemBaseDisp { base, disp, .. } => {
            Ok(VecRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)))
        }
        _ => Err(CodegenError::unsupported(
            "inline asm vector instruction expected vector register or memory operand",
        )),
    }
}

fn emit_inline_asm(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    data: &InlineAsmData,
) -> Result<(), CodegenError> {
    for ai in &data.insts {
        match ai {
            AsmInst::Zero(op) => match op {
                AsmZeroOp::Nop => asm.nop_len(1),
                AsmZeroOp::Pause => asm.pause(),
                AsmZeroOp::Mfence => asm.mfence(),
                AsmZeroOp::Lfence => asm.lfence(),
                AsmZeroOp::Sfence => asm.sfence(),
                AsmZeroOp::Ud2 => asm.ud2(),
                AsmZeroOp::Int3 => asm.int3(),
                AsmZeroOp::Cpuid => asm.cpuid(),
                AsmZeroOp::Rdtsc => asm.rdtsc(),
                AsmZeroOp::Rdtscp => asm.rdtscp(),
                AsmZeroOp::Xgetbv => asm.xgetbv(),
                AsmZeroOp::Cld => asm.cld(),
                AsmZeroOp::Std => asm.std_flag(),
                AsmZeroOp::Vzeroupper => asm.vzeroupper(),
            },
            AsmInst::Int(imm) => asm.int_imm(*imm),
            AsmInst::PushImm(imm) => asm.push_imm32(*imm),
            AsmInst::Unary {
                op,
                prefixes,
                dst,
                size,
            } => {
                let rm = resolve_asm_gpr_rm(ctx, inst, *dst)?;
                let lock = prefixes.lock;
                let hle = prefixes.hle_byte();
                match op {
                    AsmUnOp::Inc => asm.inc_rm_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Dec => asm.dec_rm_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Neg => asm.neg_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Not => asm.not_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Div | AsmUnOp::Idiv | AsmUnOp::Mul | AsmUnOp::Imul
                    | AsmUnOp::Bswap | AsmUnOp::Push | AsmUnOp::Pop => {
                        if !prefixes.is_empty() {
                            return Err(CodegenError::unsupported(
                                "inline asm prefix on non-lockable unary instruction",
                            ));
                        }
                        match op {
                            AsmUnOp::Div => asm.div_r(*size, rm)?,
                            AsmUnOp::Idiv => asm.idiv_r(*size, rm)?,
                            AsmUnOp::Mul => asm.mul_r(*size, rm)?,
                            AsmUnOp::Imul => asm.imul_r(*size, rm)?,
                            AsmUnOp::Bswap => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm bswap requires register operand",
                                    ));
                                };
                                asm.bswap(*size, d)?;
                            }
                            AsmUnOp::Push => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm push requires register operand",
                                    ));
                                };
                                asm.push(d);
                            }
                            AsmUnOp::Pop => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm pop requires register operand",
                                    ));
                                };
                                asm.pop(d);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            AsmInst::Imul3 {
                size,
                dst,
                src,
                imm,
            } => {
                let d = resolve_asm_reg(ctx, inst, *dst)?;
                let s = resolve_asm_reg(ctx, inst, *src)?;
                asm.imul_rri(*size, d, GprRm::Reg(s), *imm)?;
            }
            AsmInst::Binary {
                op,
                prefixes,
                size,
                dst,
                src,
            } => {
                emit_inline_asm_binary(asm, ctx, inst, *op, *prefixes, *size, *dst, *src)?;
            }
            AsmInst::VecBinary {
                op,
                width,
                dst,
                src,
            } => {
                emit_inline_asm_vec_binary(asm, ctx, inst, *op, *width, *dst, *src)?;
            }
            AsmInst::VecTernary {
                op,
                width,
                dst,
                src1,
                src2,
            } => {
                emit_inline_asm_vec_ternary(asm, ctx, inst, *op, *width, *dst, *src1, *src2)?;
            }
            AsmInst::VecBinaryImm {
                op,
                dst,
                src,
                imm,
                ..
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let rm = resolve_asm_vec_rm(ctx, inst, *src)?;
                match op {
                    AsmVecBinImmOp::Pclmulqdq => asm.pclmulqdq(d, rm, *imm)?,
                    AsmVecBinImmOp::Sha1rnds4 => asm.sha1rnds4(d, rm, *imm)?,
                    AsmVecBinImmOp::Cmpps => asm.cmpps(d, rm, *imm)?,
                }
            }
            AsmInst::VecTernaryImm {
                op,
                width,
                dst,
                src1,
                src2,
                imm,
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let s1 = resolve_asm_vec_reg(ctx, inst, *src1)?;
                let s2 = resolve_asm_vec_rm(ctx, inst, *src2)?;
                match op {
                    AsmVecTernImmOp::Vpclmulqdq => asm.vpclmulqdq(*width, d, s1, s2, *imm)?,
                }
            }
            AsmInst::VecQuaternary {
                opcode,
                width,
                dst,
                src1,
                src2,
                src3,
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let s1 = resolve_asm_vec_reg(ctx, inst, *src1)?;
                let s2 = resolve_asm_vec_reg(ctx, inst, *src2)?;
                let s3 = resolve_asm_vec_reg(ctx, inst, *src3)?;
                asm.vex_fma4_reg(*width, *opcode, d, s1, s2, s3)?;
            }
            AsmInst::Ext(ext) => {
                let mut rg = |r| resolve_asm_reg(ctx, inst, r);
                let mut rv = |v| resolve_asm_vec_reg(ctx, inst, v);
                crate::isel::asm_x86_ext::emit_ext_asm(asm, &mut rg, &mut rv, ext)?;
            }
        }
    }
    if data.noreturn {
        asm.ud2();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_asm_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmBinOp,
    prefixes: AsmPrefixes,
    size: GprSize,
    dst: AsmOperand,
    src: AsmOperand,
) -> Result<(), CodegenError> {
    let lock = prefixes.lock;
    let hle = prefixes.hle_byte();
    let to_i32 = |v: i64| -> Result<i32, CodegenError> {
        i32::try_from(v).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm immediate {v} out of i32 range"))
        })
    };

    match op {
        AsmBinOp::Mov => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.mov_rr(size, dg, sg)?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                match size {
                    GprSize::B64 => {
                        if let Ok(imm32) = i32::try_from(v) {
                            asm.mov_ri32(GprSize::B64, dg, imm32);
                        } else {
                            asm.mov_ri64(dg, v as u64);
                        }
                    }
                    GprSize::B32 => {
                        if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 32-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B32, dg, v as i32);
                    }
                    GprSize::B16 => {
                        if !(i64::from(i16::MIN)..=i64::from(u16::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 16-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B16, dg, v as i32);
                    }
                    GprSize::B8 => {
                        if !(i64::from(i8::MIN)..=i64::from(u8::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 8-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B8, dg, v as i32);
                    }
                }
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.mov_rm(size, dg, Mem::base(bg, disp))?;
            }
            (
                AsmOperand::MemBaseDisp { base, disp, .. },
                AsmOperand::Reg { reg: s, .. },
            ) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.mov_mr(size, Mem::base(bg, disp), sg)?;
            }
            (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::Imm(v)) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.mov_mi(size, Mem::base(bg, disp), to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm mov operand combination",
                ));
            }
        },
        AsmBinOp::Add
        | AsmBinOp::Sub
        | AsmBinOp::And
        | AsmBinOp::Or
        | AsmBinOp::Xor
        | AsmBinOp::Cmp => {
            let eop = match op {
                AsmBinOp::Add => EncAluOp::Add,
                AsmBinOp::Sub => EncAluOp::Sub,
                AsmBinOp::And => EncAluOp::And,
                AsmBinOp::Or => EncAluOp::Or,
                AsmBinOp::Xor => EncAluOp::Xor,
                AsmBinOp::Cmp => EncAluOp::Cmp,
                _ => unreachable!(),
            };
            match (dst, src) {
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_rr(eop, size, dg, sg)?;
                }
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    asm.alu_ri(eop, size, GprRm::Reg(dg), to_i32(v)?)?;
                }
                (
                    AsmOperand::Reg { reg: d, .. },
                    AsmOperand::MemBaseDisp { base, disp, .. },
                ) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    asm.alu_rm(eop, size, dg, Mem::base(bg, disp))?;
                }
                (
                    AsmOperand::MemBaseDisp { base, disp, .. },
                    AsmOperand::Reg { reg: s, .. },
                ) => {
                    if op == AsmBinOp::Cmp && !prefixes.is_empty() {
                        return Err(CodegenError::unsupported(
                            "inline asm prefix on `cmp` instruction",
                        ));
                    }
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_mr_prefixed(eop, size, Mem::base(bg, disp), sg, lock, hle)?;
                }
                (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::Imm(v)) => {
                    if op == AsmBinOp::Cmp && !prefixes.is_empty() {
                        return Err(CodegenError::unsupported(
                            "inline asm prefix on `cmp` instruction",
                        ));
                    }
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    asm.alu_ri_prefixed(
                        eop,
                        size,
                        GprRm::Mem(Mem::base(bg, disp)),
                        to_i32(v)?,
                        lock,
                        hle,
                    )?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm ALU operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Test => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.test_rr(size, dg, sg)?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                asm.test_ri(size, GprRm::Reg(dg), to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm test operand combination",
                ));
            }
        },
        AsmBinOp::Shl | AsmBinOp::Shr | AsmBinOp::Sar | AsmBinOp::Rol | AsmBinOp::Ror => {
            let sop = match op {
                AsmBinOp::Shl => ShiftOp::Shl,
                AsmBinOp::Shr => ShiftOp::Shr,
                AsmBinOp::Sar => ShiftOp::Sar,
                AsmBinOp::Rol => ShiftOp::Rol,
                AsmBinOp::Ror => ShiftOp::Ror,
                _ => unreachable!(),
            };
            match (dst, src) {
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let count = u8::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm shift immediate {v} out of u8 range"
                        ))
                    })?;
                    asm.shift_imm(sop, size, GprRm::Reg(dg), count)?;
                }
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    if sg != Gpr::Rcx {
                        return Err(CodegenError::unsupported(
                            "inline asm variable shift requires cl/rcx count",
                        ));
                    }
                    asm.shift_cl(sop, size, GprRm::Reg(dg))?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm shift operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Imul => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.imul_rr(size, dg, GprRm::Reg(sg))?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                asm.imul_rri(size, dg, GprRm::Reg(dg), to_i32(v)?)?;
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.imul_rr(size, dg, GprRm::Mem(Mem::base(bg, disp)))?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm imul operand combination",
                ));
            }
        },
        AsmBinOp::Bts | AsmBinOp::Btr | AsmBinOp::Btc => {
            let rm = resolve_asm_gpr_rm(ctx, inst, dst)?;
            match src {
                AsmOperand::Reg { reg: s, .. } => {
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    match op {
                        AsmBinOp::Bts => asm.bts_rr_prefixed(size, rm, sg, lock, hle)?,
                        AsmBinOp::Btr => asm.btr_rr_prefixed(size, rm, sg, lock, hle)?,
                        AsmBinOp::Btc => asm.btc_rr_prefixed(size, rm, sg, lock, hle)?,
                        _ => unreachable!(),
                    }
                }
                AsmOperand::Imm(v) => {
                    let imm = u8::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm bit-test immediate {v} out of u8 range"
                        ))
                    })?;
                    match op {
                        AsmBinOp::Bts => asm.bts_ri_prefixed(size, rm, imm, lock, hle)?,
                        AsmBinOp::Btr => asm.btr_ri_prefixed(size, rm, imm, lock, hle)?,
                        AsmBinOp::Btc => asm.btc_ri_prefixed(size, rm, imm, lock, hle)?,
                        _ => unreachable!(),
                    }
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm bts/btr/btc operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Xchg => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.xchg_rm_prefixed(size, dg, GprRm::Reg(sg), lock, hle)?;
            }
            (
                AsmOperand::MemBaseDisp { base, disp, .. },
                AsmOperand::Reg { reg: s, .. },
            ) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.xchg_rm_prefixed(size, sg, GprRm::Mem(Mem::base(bg, disp)), lock, hle)?;
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.xchg_rm_prefixed(size, dg, GprRm::Mem(Mem::base(bg, disp)), lock, hle)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm xchg operand combination",
                ));
            }
        },
        AsmBinOp::Xadd | AsmBinOp::Cmpxchg => {
            let AsmOperand::Reg { reg: s, .. } = src else {
                return Err(CodegenError::unsupported(
                    "inline asm xadd/cmpxchg source must be a register",
                ));
            };
            let rm = resolve_asm_gpr_rm(ctx, inst, dst)?;
            let sg = resolve_asm_reg(ctx, inst, s)?;
            if op == AsmBinOp::Xadd {
                asm.xadd_prefixed(size, rm, sg, lock, hle)?;
            } else {
                asm.cmpxchg_prefixed(size, rm, sg, lock, hle)?;
            }
        }
        AsmBinOp::Popcnt | AsmBinOp::Lzcnt | AsmBinOp::Tzcnt | AsmBinOp::Bsf | AsmBinOp::Bsr => {
            let (dg, rm) = match (dst, src) {
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    (resolve_asm_reg(ctx, inst, d)?, GprRm::Reg(resolve_asm_reg(ctx, inst, s)?))
                }
                (
                    AsmOperand::Reg { reg: d, .. },
                    AsmOperand::MemBaseDisp { base, disp, .. },
                ) => (
                    resolve_asm_reg(ctx, inst, d)?,
                    GprRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)),
                ),
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm bit-op operand combination",
                    ));
                }
            };
            match op {
                AsmBinOp::Popcnt => asm.popcnt(size, dg, rm)?,
                AsmBinOp::Lzcnt => asm.lzcnt(size, dg, rm)?,
                AsmBinOp::Tzcnt => asm.tzcnt(size, dg, rm)?,
                AsmBinOp::Bsf => asm.bsf(size, dg, rm)?,
                AsmBinOp::Bsr => asm.bsr(size, dg, rm)?,
                _ => unreachable!(),
            }
        }
        AsmBinOp::Lea => match (dst, src) {
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.lea(size, dg, Mem::base(bg, disp))?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm lea requires reg, [base + disp]",
                ));
            }
        },
    }
    Ok(())
}

fn emit_inline_asm_vec_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmVecBinOp,
    width: VecWidth,
    dst: AsmOperand,
    src: AsmOperand,
) -> Result<(), CodegenError> {
    match op {
        AsmVecBinOp::Pmovmskb => {
            let (AsmOperand::Reg { reg: dg, .. }, AsmOperand::VecReg { reg: sv, .. }) = (dst, src)
            else {
                return Err(CodegenError::unsupported(
                    "inline asm pmovmskb operand combination",
                ));
            };
            asm.pmovmskb(
                resolve_asm_reg(ctx, inst, dg)?,
                resolve_asm_vec_reg(ctx, inst, sv)?,
            )?;
        }
        AsmVecBinOp::Vpmovmskb => {
            let (AsmOperand::Reg { reg: dg, .. }, AsmOperand::VecReg { reg: sv, .. }) = (dst, src)
            else {
                return Err(CodegenError::unsupported(
                    "inline asm vpmovmskb operand combination",
                ));
            };
            asm.vpmovmskb(
                width,
                resolve_asm_reg(ctx, inst, dg)?,
                resolve_asm_vec_reg(ctx, inst, sv)?,
            )?;
        }
        AsmVecBinOp::Movdqa
        | AsmVecBinOp::Movdqu
        | AsmVecBinOp::Movaps
        | AsmVecBinOp::Movups
        | AsmVecBinOp::Movsd
        | AsmVecBinOp::Movss
        | AsmVecBinOp::Vmovdqa
        | AsmVecBinOp::Vmovdqu
        | AsmVecBinOp::Vmovaps
        | AsmVecBinOp::Vmovups => match (dst, src) {
            (AsmOperand::VecReg { reg: dv, .. }, src_op) => {
                let d = resolve_asm_vec_reg(ctx, inst, dv)?;
                let rm = resolve_asm_vec_rm(ctx, inst, src_op)?;
                match op {
                    AsmVecBinOp::Movdqa => asm.movdqa_rm(d, rm)?,
                    AsmVecBinOp::Movdqu => asm.movdqu_rm(d, rm)?,
                    AsmVecBinOp::Movaps => asm.movaps_rm(d, rm)?,
                    AsmVecBinOp::Movups => asm.movups_rm(d, rm)?,
                    AsmVecBinOp::Movsd => asm.movsd_rm(d, rm)?,
                    AsmVecBinOp::Movss => asm.movss_rm(d, rm)?,
                    AsmVecBinOp::Vmovdqa => asm.vmovdqa_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovdqu => asm.vmovdqu_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovaps => asm.vmovaps_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovups => asm.vmovups_rm(width, d, rm)?,
                    _ => unreachable!(),
                }
            }
            (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::VecReg { reg: sv, .. }) => {
                let mem = Mem::base(resolve_asm_reg(ctx, inst, base)?, disp);
                let s = resolve_asm_vec_reg(ctx, inst, sv)?;
                match op {
                    AsmVecBinOp::Movdqa => asm.movdqa_mr(mem, s)?,
                    AsmVecBinOp::Movdqu => asm.movdqu_mr(mem, s)?,
                    AsmVecBinOp::Movaps => asm.movaps_mr(mem, s)?,
                    AsmVecBinOp::Movups => asm.movups_mr(mem, s)?,
                    AsmVecBinOp::Movsd => asm.movsd_mr(mem, s)?,
                    AsmVecBinOp::Movss => asm.movss_mr(mem, s)?,
                    AsmVecBinOp::Vmovdqa => asm.vmovdqa_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovdqu => asm.vmovdqu_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovaps => asm.vmovaps_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovups => asm.vmovups_mr(width, mem, s)?,
                    _ => unreachable!(),
                }
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm vector move operand combination",
                ));
            }
        },
        _ => {
            let AsmOperand::VecReg { reg: dv, .. } = dst else {
                return Err(CodegenError::unsupported(
                    "inline asm SSE vector op requires xmm destination",
                ));
            };
            let d = resolve_asm_vec_reg(ctx, inst, dv)?;
            let rm = resolve_asm_vec_rm(ctx, inst, src)?;
            match op {
                AsmVecBinOp::Pcmpeqb => asm.pcmpeqb(d, rm)?,
                AsmVecBinOp::Pcmpeqw => asm.pcmpeqw(d, rm)?,
                AsmVecBinOp::Pcmpeqd => asm.pcmpeqd(d, rm)?,
                AsmVecBinOp::Pcmpeqq => asm.pcmpeqq(d, rm)?,
                AsmVecBinOp::Pxor => asm.pxor(d, rm)?,
                AsmVecBinOp::Por => asm.por(d, rm)?,
                AsmVecBinOp::Pand => asm.pand(d, rm)?,
                AsmVecBinOp::Pandn => asm.pandn(d, rm)?,
                AsmVecBinOp::Paddb => asm.paddb(d, rm)?,
                AsmVecBinOp::Paddw => asm.paddw(d, rm)?,
                AsmVecBinOp::Paddd => asm.paddd(d, rm)?,
                AsmVecBinOp::Paddq => asm.paddq(d, rm)?,
                AsmVecBinOp::Psubb => asm.psubb(d, rm)?,
                AsmVecBinOp::Psubw => asm.psubw(d, rm)?,
                AsmVecBinOp::Psubd => asm.psubd(d, rm)?,
                AsmVecBinOp::Psubq => asm.psubq(d, rm)?,
                AsmVecBinOp::Pmulhuw => asm.pmulhuw(d, rm)?,
                AsmVecBinOp::Pmulhw => asm.pmulhw(d, rm)?,
                AsmVecBinOp::Pmaddwd => asm.pmaddwd(d, rm)?,
                AsmVecBinOp::Pmaddubsw => asm.pmaddubsw(d, rm)?,
                AsmVecBinOp::Psadbw => asm.psadbw(d, rm)?,
                AsmVecBinOp::Packsswb => asm.packsswb(d, rm)?,
                AsmVecBinOp::Packuswb => asm.packuswb(d, rm)?,
                AsmVecBinOp::Packssdw => asm.packssdw(d, rm)?,
                AsmVecBinOp::Packusdw => asm.packusdw(d, rm)?,
                AsmVecBinOp::Pshufb => asm.pshufb(d, rm)?,
                AsmVecBinOp::Sha1nexte => asm.sha1nexte(d, rm)?,
                AsmVecBinOp::Sha1msg1 => asm.sha1msg1(d, rm)?,
                AsmVecBinOp::Sha1msg2 => asm.sha1msg2(d, rm)?,
                AsmVecBinOp::Sha256msg1 => asm.sha256msg1(d, rm)?,
                AsmVecBinOp::Sha256msg2 => asm.sha256msg2(d, rm)?,
                AsmVecBinOp::Sha256rnds2 => asm.sha256rnds2(d, rm)?,
                AsmVecBinOp::Addss => asm.addss(d, rm)?,
                AsmVecBinOp::Addsd => asm.addsd(d, rm)?,
                AsmVecBinOp::Subss => asm.subss(d, rm)?,
                AsmVecBinOp::Subsd => asm.subsd(d, rm)?,
                AsmVecBinOp::Mulss => asm.mulss(d, rm)?,
                AsmVecBinOp::Mulsd => asm.mulsd(d, rm)?,
                AsmVecBinOp::Divss => asm.divss(d, rm)?,
                AsmVecBinOp::Divsd => asm.divsd(d, rm)?,
                AsmVecBinOp::Sqrtss => asm.sqrtss(d, rm)?,
                AsmVecBinOp::Sqrtsd => asm.sqrtsd(d, rm)?,
                AsmVecBinOp::Minss => asm.minss(d, rm)?,
                AsmVecBinOp::Minsd => asm.minsd(d, rm)?,
                AsmVecBinOp::Maxss => asm.maxss(d, rm)?,
                AsmVecBinOp::Maxsd => asm.maxsd(d, rm)?,
                AsmVecBinOp::Ucomiss => asm.ucomiss(d, rm)?,
                AsmVecBinOp::Ucomisd => asm.ucomisd(d, rm)?,
                AsmVecBinOp::Minps => asm.minps(d, rm)?,
                AsmVecBinOp::Maxps => asm.maxps(d, rm)?,
                AsmVecBinOp::Cvtps2dq => asm.cvtps2dq(d, rm)?,
                AsmVecBinOp::Phminposuw => asm.phminposuw(d, rm)?,
                AsmVecBinOp::Pmulhrsw => asm.pmulhrsw(d, rm)?,
                AsmVecBinOp::Vcvtps2dq => asm.vcvtps2dq(width, d, rm)?,
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_asm_vec_ternary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmVecTernOp,
    width: VecWidth,
    dst: AsmVecRegRef,
    src1: AsmVecRegRef,
    src2: AsmOperand,
) -> Result<(), CodegenError> {
    let d = resolve_asm_vec_reg(ctx, inst, dst)?;
    let s1 = resolve_asm_vec_reg(ctx, inst, src1)?;
    let s2 = resolve_asm_vec_rm(ctx, inst, src2)?;
    match op {
        AsmVecTernOp::Vpcmpeqb => asm.vpcmpeqb(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqw => asm.vpcmpeqw(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqd => asm.vpcmpeqd(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqq => asm.vpcmpeqq(width, d, s1, s2)?,
        AsmVecTernOp::Vpxor => asm.vpxor(width, d, s1, s2)?,
        AsmVecTernOp::Vpor => asm.vpor(width, d, s1, s2)?,
        AsmVecTernOp::Vpand => asm.vpand(width, d, s1, s2)?,
        AsmVecTernOp::Vpandn => asm.vpandn(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddb => asm.vpaddb(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddw => asm.vpaddw(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddd => asm.vpaddd(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddq => asm.vpaddq(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubb => asm.vpsubb(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubw => asm.vpsubw(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubd => asm.vpsubd(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubq => asm.vpsubq(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulh { unsigned: true } => asm.vpmulhuw(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulh { unsigned: false } => asm.vpmulhw(width, d, s1, s2)?,
        AsmVecTernOp::Vpmadd { ub_sw: false } => asm.vpmaddwd(width, d, s1, s2)?,
        AsmVecTernOp::Vpmadd { ub_sw: true } => asm.vpmaddubsw(width, d, s1, s2)?,
        AsmVecTernOp::Vpsadbw => asm.vpsadbw(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: true, to_byte: true } => asm.vpacksswb(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: false, to_byte: true } => asm.vpackuswb(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: true, to_byte: false } => asm.vpackssdw(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: false, to_byte: false } => asm.vpackusdw(width, d, s1, s2)?,
        AsmVecTernOp::Vperm { float: false } => asm.vpermd(d, s1, s2)?,
        AsmVecTernOp::Vperm { float: true } => asm.vpermps(d, s1, s2)?,
        AsmVecTernOp::Vminps => asm.vminps(width, d, s1, s2)?,
        AsmVecTernOp::Vmaxps => asm.vmaxps(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulhrsw => asm.vpmulhrsw(width, d, s1, s2)?,
        AsmVecTernOp::Vpermi2 { word: false } => {
            asm.evex_vpermi2b(crate::enc::EvexConfig::new(width), d, s1, s2)?;
        }
        AsmVecTernOp::Vpermi2 { word: true } => {
            asm.evex_vpermi2w(crate::enc::EvexConfig::new(width), d, s1, s2)?;
        }
        AsmVecTernOp::Vpshufb => asm.vpshufb(width, d, s1, s2)?,
        AsmVecTernOp::Fma3 { opcode, double, scalar } => {
            let eff_w = if scalar { VecWidth::V128 } else { width };
            asm.vex_fma3(eff_w, opcode, double, d, s1, s2)?;
        }
    }
    Ok(())
}
