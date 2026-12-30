//! 128-bit `LOCK CMPXCHG16B` atomic machine-code emission.
//!
//! Handles `MKind::LockCmpXchg16B`, `MKind::LockStore16B`, and `MKind::LockRmw128`
//! (all 11 integer `AtomicRmwOp` operations via a lock-free `lock cmpxchg16b` CAS loop).

use super::*;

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

pub(super) fn emit_lock_cmpxchg16b(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    addr: VAddr,
) -> Result<(), CodegenError> {
    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;
    asm.cmpxchg16b(mem, true)?;
    Ok(())
}

pub(super) fn emit_lock_store16b(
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

pub(super) fn emit_lock_rmw128(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AtomicRmwOp,
    addr: VAddr,
) -> Result<(), CodegenError> {
    if op == AtomicRmwOp::FAdd {
        return Err(CodegenError::unsupported("atomic fadd"));
    }

    let mem = resolve_vaddr(addr, ctx.alloc, inst, ctx.frame)?;
    let vals = non_addr_use_pregs(ctx, inst, addr)?;
    if vals.len() != 2 {
        return Err(CodegenError::new(format!(
            "wz-x86_64: LockRmw128 inst {} expects 2 non-addr value uses, got {}",
            inst.0,
            vals.len()
        )));
    }
    let vlo = gpr_of(vals[0]).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: LockRmw128 inst {} expected GPR low value, got {}",
            inst.0, vals[0]
        ))
    })?;
    let vhi = gpr_of(vals[1]).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: LockRmw128 inst {} expected GPR high value, got {}",
            inst.0, vals[1]
        ))
    })?;

    for reg in [Gpr::Rax, Gpr::Rdx, Gpr::Rbx, Gpr::Rcx, SCRATCH_GPR_EMIT] {
        if mem_uses_reg(&mem, reg) {
            return Err(CodegenError::new(format!(
                "wz-x86_64: LockRmw128 inst {} memory address must not use {reg:?}",
                inst.0
            )));
        }
        if vlo == reg || vhi == reg {
            return Err(CodegenError::new(format!(
                "wz-x86_64: LockRmw128 inst {} value operand must not use {reg:?}",
                inst.0
            )));
        }
    }

    let mem_hi = offset_mem(mem, 8)?;
    if op == AtomicRmwOp::Xchg {
        // Desired value in `rcx:rbx` is invariant across retries; failed `cmpxchg16b`
        // reloads the observed 128-bit memory value into `rdx:rax`.
        asm.mov_rr(GprSize::B64, Gpr::Rbx, vlo)?;
        asm.mov_rr(GprSize::B64, Gpr::Rcx, vhi)?;
        asm.mov_rm(GprSize::B64, Gpr::Rax, mem)?;
        asm.mov_rm(GprSize::B64, Gpr::Rdx, mem_hi)?;
        let retry = asm.create_label();
        asm.bind_label(retry);
        asm.cmpxchg16b(mem, true)?;
        asm.jcc_label(Cc::Ne, retry);
        return Ok(());
    }

    // Initial snapshot of `[mem]` into `rdx:rax`; failed `cmpxchg16b` reloads the
    // observed 128-bit memory value into `rdx:rax` before branching back to `retry`.
    asm.mov_rm(GprSize::B64, Gpr::Rax, mem)?;
    asm.mov_rm(GprSize::B64, Gpr::Rdx, mem_hi)?;
    let retry = asm.create_label();
    asm.bind_label(retry);

    // Compute desired `rcx:rbx` from `old = rdx:rax` and `val = vhi:vlo` without
    // modifying `rax`, `rdx`, `vlo`, `vhi`, or `mem`'s address registers.
    asm.mov_rr(GprSize::B64, Gpr::Rbx, Gpr::Rax)?;
    asm.mov_rr(GprSize::B64, Gpr::Rcx, Gpr::Rdx)?;

    match op {
        AtomicRmwOp::Add => {
            asm.alu_rr(EncAluOp::Add, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::Adc, GprSize::B64, Gpr::Rcx, vhi)?;
        }
        AtomicRmwOp::Sub => {
            asm.alu_rr(EncAluOp::Sub, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::Sbb, GprSize::B64, Gpr::Rcx, vhi)?;
        }
        AtomicRmwOp::And => {
            asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::Rcx, vhi)?;
        }
        AtomicRmwOp::Nand => {
            asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::And, GprSize::B64, Gpr::Rcx, vhi)?;
            asm.not(GprSize::B64, GprRm::Reg(Gpr::Rbx))?;
            asm.not(GprSize::B64, GprRm::Reg(Gpr::Rcx))?;
        }
        AtomicRmwOp::Or => {
            asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::Or, GprSize::B64, Gpr::Rcx, vhi)?;
        }
        AtomicRmwOp::Xor => {
            asm.alu_rr(EncAluOp::Xor, GprSize::B64, Gpr::Rbx, vlo)?;
            asm.alu_rr(EncAluOp::Xor, GprSize::B64, Gpr::Rcx, vhi)?;
        }
        AtomicRmwOp::Max | AtomicRmwOp::Min | AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
            // Exact 128-bit comparison `old - val` via `cmp rax, vlo; mov r11, rdx; sbb r11, vhi`:
            // - `mov` preserves `CF` from the low-word `cmp`.
            // - `sbb` sets exact 128-bit flags across all 2^256 pairs:
            //   * `CF == 1` (`Cc::B`)   iff `old <u val`
            //   * `CF == 0` (`Cc::Ae`)  iff `old >=u val`
            //   * `SF != OF` (`Cc::L`)  iff `old <s val`
            //   * `SF == OF` (`Cc::Ge`) iff `old >=s val`
            // `cmovcc` does not modify flags, so both halves observe the same `sbb` flags.
            asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::Rax, vlo)?;
            asm.mov_rr(GprSize::B64, SCRATCH_GPR_EMIT, Gpr::Rdx)?;
            asm.alu_rr(EncAluOp::Sbb, GprSize::B64, SCRATCH_GPR_EMIT, vhi)?;
            let cc = match op {
                AtomicRmwOp::Max => Cc::L,
                AtomicRmwOp::Min => Cc::Ge,
                AtomicRmwOp::UMax => Cc::B,
                AtomicRmwOp::UMin => Cc::Ae,
                _ => unreachable!(),
            };
            asm.cmovcc(cc, GprSize::B64, Gpr::Rbx, GprRm::Reg(vlo))?;
            asm.cmovcc(cc, GprSize::B64, Gpr::Rcx, GprRm::Reg(vhi))?;
        }
        AtomicRmwOp::Xchg | AtomicRmwOp::FAdd => unreachable!(),
    }

    asm.cmpxchg16b(mem, true)?;
    asm.jcc_label(Cc::Ne, retry);
    Ok(())
}

/// Maps `AtomicOrder` to GCC/C11 `__ATOMIC_*` memory-order constants.
#[inline]
const fn gcc_memorder(order: AtomicOrder) -> i32 {
    match order {
        AtomicOrder::Relaxed => 0,
        AtomicOrder::Acquire => 2,
        AtomicOrder::Release => 3,
        AtomicOrder::AcqRel => 4,
        AtomicOrder::SeqCst => 5,
    }
}

/// Emits a non-`cx16` baseline Linux 128-bit atomic `Min`/`Max`/`UMin`/`UMax` CAS loop
/// using `__atomic_load_16` + `__atomic_compare_exchange_16` and `[rsp + 0..48]` outgoing scratch:
/// - `[rsp + 0..16]`: `expected` buffer (updated in-place by `__atomic_compare_exchange_16`)
/// - `[rsp + 16..24]`: `ptr` (`rdi` on entry)
/// - `[rsp + 24..32]`: `vlo` (`rsi` on entry)
/// - `[rsp + 32..40]`: `vhi` (`rdx` on entry)
///
/// Returns the winning old 128-bit value in `rdx:rax`.
pub(super) fn emit_atomic128_minmax_libcall(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AtomicRmwOp,
    order: AtomicOrder,
    load_sym: SymRef,
    cas_sym: SymRef,
) -> Result<(), CodegenError> {
    super::super::call_args::emit_call_vzeroupper_if_needed(asm, ctx, inst);
    let cc = match op {
        AtomicRmwOp::Max => Cc::L,
        AtomicRmwOp::Min => Cc::Ge,
        AtomicRmwOp::UMax => Cc::B,
        AtomicRmwOp::UMin => Cc::Ae,
        _ => {
            return Err(CodegenError::unsupported(
                "non-minmax op in Atomic128MinMaxLibcall",
            ));
        }
    };
    let succ = gcc_memorder(order);
    let fail = gcc_memorder(match order {
        AtomicOrder::Release => AtomicOrder::Relaxed,
        AtomicOrder::AcqRel => AtomicOrder::Acquire,
        other => other,
    });

    // Save inputs across helper calls in `[rsp + 16..40]`.
    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 16), Gpr::Rdi)?;
    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 24), Gpr::Rsi)?;
    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 32), Gpr::Rdx)?;

    // Initial snapshot: `old = __atomic_load_16(ptr, __ATOMIC_RELAXED)`.
    asm.mov_ri32(GprSize::B32, Gpr::Rsi, 0);
    asm.call_sym(load_sym);
    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 0), Gpr::Rax)?;
    asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 8), Gpr::Rdx)?;

    let retry = asm.create_label();
    asm.bind_label(retry);
    asm.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::Rsp, 0))?;
    asm.mov_rm(GprSize::B64, Gpr::Rdx, Mem::base(Gpr::Rsp, 8))?;
    asm.mov_rm(GprSize::B64, Gpr::R10, Mem::base(Gpr::Rsp, 24))?;
    asm.mov_rm(GprSize::B64, Gpr::R11, Mem::base(Gpr::Rsp, 32))?;

    // Compare `old (rdx:rax) - val (r11:r10)` and pick desired into `(rcx:rdx)`.
    asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::Rax, Gpr::R10)?;
    asm.mov_rr(GprSize::B64, Gpr::Rcx, Gpr::Rdx)?;
    asm.alu_rr(EncAluOp::Sbb, GprSize::B64, Gpr::Rcx, Gpr::R11)?;
    asm.mov_rr(GprSize::B64, Gpr::Rcx, Gpr::Rdx)?;
    asm.mov_rr(GprSize::B64, Gpr::Rdx, Gpr::Rax)?;
    asm.cmovcc(cc, GprSize::B64, Gpr::Rdx, GprRm::Reg(Gpr::R10))?;
    asm.cmovcc(cc, GprSize::B64, Gpr::Rcx, GprRm::Reg(Gpr::R11))?;

    // `__atomic_compare_exchange_16(ptr, &expected, desired, succ, fail)`.
    asm.mov_rm(GprSize::B64, Gpr::Rdi, Mem::base(Gpr::Rsp, 16))?;
    asm.mov_rr(GprSize::B64, Gpr::Rsi, Gpr::Rsp)?;
    asm.mov_ri32(GprSize::B32, Gpr::R8, succ);
    asm.mov_ri32(GprSize::B32, Gpr::R9, fail);
    asm.call_sym(cas_sym);
    asm.test_rr(GprSize::B8, Gpr::Rax, Gpr::Rax)?;
    asm.jcc_label(Cc::E, retry);

    // Return the winning old 128-bit value from `[rsp + 0..16]` in `rdx:rax`.
    asm.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::Rsp, 0))?;
    asm.mov_rm(GprSize::B64, Gpr::Rdx, Mem::base(Gpr::Rsp, 8))?;
    Ok(())
}
