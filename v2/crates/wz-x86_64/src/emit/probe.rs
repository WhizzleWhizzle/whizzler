//! Inline x86-64 4096-byte page-touch stack probing for ELF64 / Mach-O
//! (and non-`__chkstk` frames `>= 4096` bytes).
//!
//! Clobbers only `r11` (always caller-saved and never an argument register across
//! `SysV64`, `Win64`, `Cold`, `PreserveMost`, and `PreserveAll`) and `EFLAGS`,
//! requires zero external runtime symbols (`__rust_probestack` / `__chkstk`),
//! and preserves leaf-function status (zero calls).

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::AluOp as EncAluOp;
use crate::enc::regs::{Cc, Gpr, GprRm, GprSize, Mem};
use crate::unwind::PrologEvent;

use super::{EmitConfig, emit_rsp_adjust};

/// Guard-page stride for x86-64 stack probing (4096 bytes).
const STACK_PROBE_PAGE_SIZE: u32 = 4096;
/// Maximum number of full 4096-byte pages unrolled inline before switching to a loop.
const MAX_UNROLLED_PROBE_PAGES: u32 = 4;
/// Largest 4096-byte-aligned positive signed 32-bit immediate (`2 GiB - 4 KiB`).
const MAX_SUB_IMM_CHUNK: u32 = 0x7FFF_F000;

/// Allocates `stack_alloc` bytes (`>= 4096`) on the stack while touching every
/// 4096-byte page downward from `rsp` so OS guard pages always trap cleanly.
///
/// When `events` is `Some`, records exact [`PrologEvent::AllocStack`] steps
/// (using non-relaxable short jumps so prologue offsets never shift).
pub(super) fn emit_inline_stack_probe(
    asm: &mut Assembler,
    stack_alloc: u32,
    cfg: &EmitConfig,
    mut events: Option<&mut Vec<PrologEvent>>,
) -> Result<(), CodegenError> {
    debug_assert!(stack_alloc >= STACK_PROBE_PAGE_SIZE);
    let full_pages = stack_alloc / STACK_PROBE_PAGE_SIZE;
    let rem = stack_alloc % STACK_PROBE_PAGE_SIZE;

    if full_pages <= MAX_UNROLLED_PROBE_PAGES {
        for _ in 0..full_pages {
            asm.alu_ri(
                EncAluOp::Sub,
                GprSize::B64,
                GprRm::Reg(Gpr::Rsp),
                STACK_PROBE_PAGE_SIZE as i32,
            )?;
            if let Some(ev) = events.as_mut() {
                ev.push(PrologEvent::AllocStack {
                    end_offset: asm.offset(),
                    size: STACK_PROBE_PAGE_SIZE,
                });
            }
            asm.mov_mi(GprSize::B64, Mem::base(Gpr::Rsp, 0), 0)?;
        }
        if rem > 0 {
            emit_rsp_adjust(asm, EncAluOp::Sub, rem)?;
            if let Some(ev) = events.as_mut() {
                ev.push(PrologEvent::AllocStack {
                    end_offset: asm.offset(),
                    size: rem,
                });
            }
            let probe_size = if rem >= 8 { GprSize::B64 } else { GprSize::B8 };
            asm.mov_mi(probe_size, Mem::base(Gpr::Rsp, 0), 0)?;
        }
        return Ok(());
    }

    // Loop path (`full_pages > 4`): compute `r11 = rsp - full_pages * 4096`, then
    // step `rsp` down 4096 bytes per iteration touching `[rsp]` until `rsp == r11`.
    let full_bytes = full_pages * STACK_PROBE_PAGE_SIZE;
    asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rsp)?;
    let mut to_sub = full_bytes;
    while to_sub > 0 {
        let chunk = to_sub.min(MAX_SUB_IMM_CHUNK);
        asm.alu_ri(
            EncAluOp::Sub,
            GprSize::B64,
            GprRm::Reg(Gpr::R11),
            chunk as i32,
        )?;
        to_sub -= chunk;
    }

    // Keep the internal loop target at or past `patchable_min_prefix` so
    // `Assembler::pad_patchable_prologue` never prepends NOPs before offset 0
    // and invalidates earlier `PrologEvent` offsets.
    if cfg.patchable_min_prefix > 0 {
        let cur = asm.offset() as usize;
        if cur < cfg.patchable_min_prefix {
            asm.nop_len(cfg.patchable_min_prefix - cur);
        }
    }

    let probe_lbl = asm.create_label();
    asm.bind_label(probe_lbl);
    asm.alu_ri(
        EncAluOp::Sub,
        GprSize::B64,
        GprRm::Reg(Gpr::Rsp),
        STACK_PROBE_PAGE_SIZE as i32,
    )?;
    asm.mov_mi(GprSize::B64, Mem::base(Gpr::Rsp, 0), 0)?;
    asm.alu_rr(EncAluOp::Cmp, GprSize::B64, Gpr::Rsp, Gpr::R11)?;
    // Fixed 2-byte `jne rel8` (-20 bytes): never shrunk by branch relaxation,
    // keeping all post-loop `PrologEvent` offsets exact.
    asm.jcc_label_short(Cc::Ne, probe_lbl);

    if rem > 0 {
        emit_rsp_adjust(asm, EncAluOp::Sub, rem)?;
        let probe_size = if rem >= 8 { GprSize::B64 } else { GprSize::B8 };
        asm.mov_mi(probe_size, Mem::base(Gpr::Rsp, 0), 0)?;
    }

    if let Some(ev) = events {
        ev.push(PrologEvent::AllocStack {
            end_offset: asm.offset(),
            size: stack_alloc,
        });
    }
    Ok(())
}
