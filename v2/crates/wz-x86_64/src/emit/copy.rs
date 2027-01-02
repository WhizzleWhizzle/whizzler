//! Inline constant- and dynamic-length memory copy emission (`MKind::InlineCopy`,
//! `MKind::InlineCopyDyn`) with non-overlapping scalar tails to eliminate Intel/AMD
//! store-to-load forwarding (STLF) hazards on common Rust aggregate sizes (`6`, `12`,
//! `20`, `24`, `36`, `40`, `56` bytes — e.g. `String`, `Vec`, `Cow`, `chrono::Item`).

use wz_regalloc::Inst;

use super::remat::{emit_vec_load_unaligned, emit_vec_store_unaligned};
use super::scalar::gpr_op_pub;
use super::{EmitCtx, vec_op};
use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::AluOp as EncAluOp;
use crate::enc::regs::{Cc, Gpr, GprRm, GprSize, Mem, Scale, SymRef, VecReg, VecWidth};
use crate::regs::SCRATCH_GPR_EMIT;

fn mem_off(base: Gpr, disp: i32) -> Mem {
    Mem::Base {
        base,
        disp,
        seg: None,
    }
}

fn load_scalar_tail(
    asm: &mut Assembler,
    reg: Gpr,
    src: Gpr,
    disp: i32,
    rem: u32,
) -> Result<(), CodegenError> {
    match rem {
        1 => asm.movzx(GprSize::B32, reg, GprSize::B8, GprRm::Mem(mem_off(src, disp)))?,
        2 => asm.movzx(GprSize::B32, reg, GprSize::B16, GprRm::Mem(mem_off(src, disp)))?,
        4 => asm.mov_rm(GprSize::B32, reg, mem_off(src, disp))?,
        8 => asm.mov_rm(GprSize::B64, reg, mem_off(src, disp))?,
        _ => unreachable!("exact scalar tail must be 1, 2, 4, or 8 bytes"),
    }
    Ok(())
}

fn store_scalar_tail(
    asm: &mut Assembler,
    dst: Gpr,
    disp: i32,
    reg: Gpr,
    rem: u32,
) -> Result<(), CodegenError> {
    match rem {
        1 => asm.mov_mr(GprSize::B8, mem_off(dst, disp), reg)?,
        2 => asm.mov_mr(GprSize::B16, mem_off(dst, disp), reg)?,
        4 => asm.mov_mr(GprSize::B32, mem_off(dst, disp), reg)?,
        8 => asm.mov_mr(GprSize::B64, mem_off(dst, disp), reg)?,
        _ => unreachable!("exact scalar tail must be 1, 2, 4, or 8 bytes"),
    }
    Ok(())
}

pub(super) fn emit_inline_copy(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    len: u32,
    overlap_safe: bool,
) -> Result<(), CodegenError> {
    if len == 0 {
        return Ok(());
    }
    let dst = gpr_op_pub(ctx.alloc, inst, 0)?;
    let src = gpr_op_pub(ctx.alloc, inst, 1)?;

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
                let t1 = gpr_op_pub(ctx.alloc, inst, 2)?;
                asm.movzx(GprSize::B32, t0, GprSize::B16, GprRm::Mem(mem_off(src, 0)))?;
                asm.movzx(GprSize::B32, t1, GprSize::B16, GprRm::Mem(mem_off(src, 1)))?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 1), t1)?;
            }
            4 => {
                asm.mov_rm(GprSize::B32, t0, mem_off(src, 0))?;
                asm.mov_mr(GprSize::B32, mem_off(dst, 0), t0)?;
            }
            6 => {
                let t1 = gpr_op_pub(ctx.alloc, inst, 2)?;
                asm.mov_rm(GprSize::B32, t0, mem_off(src, 0))?;
                asm.movzx(GprSize::B32, t1, GprSize::B16, GprRm::Mem(mem_off(src, 4)))?;
                asm.mov_mr(GprSize::B32, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B16, mem_off(dst, 4), t1)?;
            }
            5 | 7 => {
                let t1 = gpr_op_pub(ctx.alloc, inst, 2)?;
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
            12 => {
                let t1 = gpr_op_pub(ctx.alloc, inst, 2)?;
                asm.mov_rm(GprSize::B64, t0, mem_off(src, 0))?;
                asm.mov_rm(GprSize::B32, t1, mem_off(src, 8))?;
                asm.mov_mr(GprSize::B64, mem_off(dst, 0), t0)?;
                asm.mov_mr(GprSize::B32, mem_off(dst, 8), t1)?;
            }
            9..=11 | 13..=15 => {
                let t1 = gpr_op_pub(ctx.alloc, inst, 2)?;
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

    let rem = len % 16;
    let exact_tail = matches!(rem, 1 | 2 | 4 | 8);
    let full_16 = (len / 16) as usize;

    // Non-overlapping 16B chunks + exact scalar tail (`1`, `2`, `4`, or `8` bytes):
    // avoids STLF stalls when copying 24B `String`/`Vec`/`Cow`/`Item`, 40B, 56B, 20B structs.
    if exact_tail {
        let tail_off = (full_16 * 16) as i32;
        let t0 = SCRATCH_GPR_EMIT;
        if overlap_safe {
            let mut regs: Vec<VecReg> = Vec::with_capacity(full_16);
            for i in 0..full_16 {
                regs.push(vec_op(ctx.alloc, inst, 2 + i)?.0);
            }
            for (i, &vr) in regs.iter().enumerate() {
                emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, vr, mem_off(src, (i * 16) as i32))?;
            }
            load_scalar_tail(asm, t0, src, tail_off, rem)?;
            for (i, &vr) in regs.iter().enumerate() {
                emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, (i * 16) as i32), vr)?;
            }
            store_scalar_tail(asm, dst, tail_off, t0, rem)?;
        } else if full_16 == 1 {
            let v0 = vec_op(ctx.alloc, inst, 2)?.0;
            emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, 0))?;
            load_scalar_tail(asm, t0, src, 16, rem)?;
            emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, 0), v0)?;
            store_scalar_tail(asm, dst, 16, t0, rem)?;
        } else {
            let v0 = vec_op(ctx.alloc, inst, 2)?.0;
            let v1 = vec_op(ctx.alloc, inst, 3)?.0;
            let mut i = 0usize;
            while i + 1 < full_16 {
                let d0 = (i * 16) as i32;
                let d1 = ((i + 1) * 16) as i32;
                emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, d0))?;
                emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v1, mem_off(src, d1))?;
                emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d0), v0)?;
                emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d1), v1)?;
                i += 2;
            }
            if i < full_16 {
                let d = (i * 16) as i32;
                emit_vec_load_unaligned(asm, ctx.cfg, VecWidth::V128, v0, mem_off(src, d))?;
                load_scalar_tail(asm, t0, src, tail_off, rem)?;
                emit_vec_store_unaligned(asm, ctx.cfg, VecWidth::V128, mem_off(dst, d), v0)?;
                store_scalar_tail(asm, dst, tail_off, t0, rem)?;
            } else {
                load_scalar_tail(asm, t0, src, tail_off, rem)?;
                store_scalar_tail(asm, dst, tail_off, t0, rem)?;
            }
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

pub(super) fn emit_inline_copy_dyn(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    sym: SymRef,
) -> Result<(), CodegenError> {
    let dst = gpr_op_pub(ctx.alloc, inst, 0)?;
    let src = gpr_op_pub(ctx.alloc, inst, 1)?;
    let len = gpr_op_pub(ctx.alloc, inst, 2)?;
    // `InlineCopyDyn` carries `CallClobberSet` (all volatile regs clobbered); `r11`, `r9`,
    // `xmm0`, and `xmm1` are always volatile and disjoint from arg regs on both Win64 and SysV64.
    let t0 = SCRATCH_GPR_EMIT;
    let t1 = Gpr::R9;
    let v0 = VecReg::XMM0;
    let v1 = VecReg::XMM1;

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
