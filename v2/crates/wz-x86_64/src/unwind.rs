//! Platform unwind table builders for x86-64:
//! - Windows PE/COFF `.pdata`/`.xdata` (`UnwindRecord::Win64Unwind`)
//! - Linux ELF64 & Intel macOS DWARF CFI (`UnwindRecord::DwarfCfi`)
//!
//! Spec reference: `07-wz-x86_64.md` §4.1–§4.3.

use wz_obj::{CfiOp, ItaniumLsda, MsvcSehFuncInfo, ObjSymbolId, UnwindRecord, Win64UnwindCode};

use crate::enc::regs::Gpr;
use crate::frame::FrameLayout;

/// Recorded prologue step with exact end-of-instruction byte offset from function start.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PrologEvent {
    /// `push reg` completed at byte offset `end_offset`.
    PushGpr { end_offset: u32, reg: Gpr },
    /// `mov rbp, rsp` completed at byte offset `end_offset`.
    SetFpReg { end_offset: u32 },
    /// `sub rsp, size` (or `__chkstk` + `sub rsp, rax`) completed at byte offset `end_offset`.
    AllocStack { end_offset: u32, size: u32 },
    /// `movaps [rsp + stack_offset], xmm{reg}` completed at byte offset `end_offset`.
    SaveXmm128 {
        end_offset: u32,
        xmm: u8,
        stack_offset: u32,
    },
}

/// Builds a PE/COFF `UnwindRecord::Win64Unwind` from the exact recorded prologue events.
///
/// `wz-obj` sorts `unwind_codes` in descending `prolog_offset` order and validates
/// every offset against `prolog_size`.
pub fn build_win64_unwind(frame: &FrameLayout, events: &[PrologEvent]) -> UnwindRecord {
    let mut codes = Vec::with_capacity(events.len());
    let mut max_prolog_off: u32 = 0;

    for &ev in events {
        match ev {
            PrologEvent::PushGpr { end_offset, reg } => {
                if let Ok(off) = u8::try_from(end_offset) {
                    max_prolog_off = max_prolog_off.max(end_offset);
                    codes.push(Win64UnwindCode::PushNonVol {
                        prolog_offset: off,
                        reg: reg.enc(),
                    });
                }
            }
            PrologEvent::SetFpReg { end_offset } => {
                if let Ok(off) = u8::try_from(end_offset) {
                    max_prolog_off = max_prolog_off.max(end_offset);
                    codes.push(Win64UnwindCode::SetFpReg { prolog_offset: off });
                }
            }
            PrologEvent::AllocStack { end_offset, size } => {
                if size > 0
                    && let Ok(off) = u8::try_from(end_offset)
                {
                    max_prolog_off = max_prolog_off.max(end_offset);
                    if size <= 128 && size.is_multiple_of(8) {
                        codes.push(Win64UnwindCode::AllocSmall {
                            prolog_offset: off,
                            size,
                        });
                    } else {
                        codes.push(Win64UnwindCode::AllocLarge {
                            prolog_offset: off,
                            size,
                        });
                    }
                }
            }
            PrologEvent::SaveXmm128 {
                end_offset,
                xmm,
                stack_offset,
            } => {
                if let Ok(off) = u8::try_from(end_offset) {
                    max_prolog_off = max_prolog_off.max(end_offset);
                    if stack_offset <= (u16::MAX as u32) * 16 && stack_offset.is_multiple_of(16) {
                        codes.push(Win64UnwindCode::SaveXmm128 {
                            prolog_offset: off,
                            reg: xmm,
                            stack_offset,
                        });
                    } else {
                        codes.push(Win64UnwindCode::SaveXmm128Far {
                            prolog_offset: off,
                            reg: xmm,
                            stack_offset,
                        });
                    }
                }
            }
        }
    }

    // Sort in descending prolog_offset order as mandated by Microsoft x64 UNWIND_INFO spec.
    codes.sort_by_key(|a| std::cmp::Reverse(a.prolog_offset()));

    let prolog_size = u8::try_from(max_prolog_off).unwrap_or(u8::MAX);
    let (frame_reg, frame_offset) = if frame.uses_fp
        && events
            .iter()
            .any(|e| matches!(e, PrologEvent::SetFpReg { .. }))
    {
        (Gpr::Rbp.enc(), 0u8)
    } else {
        (0u8, 0u8)
    };

    UnwindRecord::Win64Unwind {
        prolog_size,
        frame_reg,
        frame_offset,
        codes,
        handler: None,
        eh_handler: false,
        unwind_handler: false,
        seh_func_info: None,
        chained_parent: None,
    }
}

/// Attaches a finalized MSVC `__CxxFrameHandler3` [`MsvcSehFuncInfo`] table and handler symbol
/// to a Win64 parent function's [`UnwindRecord::Win64Unwind`].
pub fn attach_msvc_seh_func_info(
    record: &mut UnwindRecord,
    handler_sym: ObjSymbolId,
    func_info: MsvcSehFuncInfo,
) {
    if let UnwindRecord::Win64Unwind {
        handler,
        eh_handler,
        unwind_handler,
        seh_func_info,
        ..
    } = record
    {
        *handler = Some(handler_sym);
        *eh_handler = true;
        *unwind_handler = true;
        *seh_func_info = Some(func_info);
    }
}

/// DWARF x86-64 register numbers (System V AMD64 ABI Table 3.36).
pub const fn dwarf_reg_x86_64(reg: Gpr) -> u16 {
    match reg {
        Gpr::Rax => 0,
        Gpr::Rdx => 1,
        Gpr::Rcx => 2,
        Gpr::Rbx => 3,
        Gpr::Rsi => 4,
        Gpr::Rdi => 5,
        Gpr::Rbp => 6,
        Gpr::Rsp => 7,
        Gpr::R8 => 8,
        Gpr::R9 => 9,
        Gpr::R10 => 10,
        Gpr::R11 => 11,
        Gpr::R12 => 12,
        Gpr::R13 => 13,
        Gpr::R14 => 14,
        Gpr::R15 => 15,
    }
}

/// Builds a System V AMD64 DWARF CFI unwind record from recorded prologue events.
pub fn build_dwarf_cfi_unwind(events: &[PrologEvent]) -> UnwindRecord {
    let mut ops = Vec::new();
    let mut cur_pc: u32 = 0;
    let mut cfa_off: u64 = 8; // Return address already pushed on entry.
    let mut cfa_reg: u16 = dwarf_reg_x86_64(Gpr::Rsp);

    for &ev in events {
        let end_off = match ev {
            PrologEvent::PushGpr { end_offset, .. }
            | PrologEvent::SetFpReg { end_offset }
            | PrologEvent::AllocStack { end_offset, .. }
            | PrologEvent::SaveXmm128 { end_offset, .. } => end_offset,
        };
        if end_off > cur_pc {
            ops.push(CfiOp::AdvanceLoc(end_off - cur_pc));
            cur_pc = end_off;
        }
        match ev {
            PrologEvent::PushGpr { reg, .. } => {
                cfa_off += 8;
                if cfa_reg == dwarf_reg_x86_64(Gpr::Rsp) {
                    ops.push(CfiOp::DefCfaOffset(cfa_off));
                }
                ops.push(CfiOp::Offset {
                    reg: dwarf_reg_x86_64(reg),
                    offset: -(cfa_off as i64),
                });
            }
            PrologEvent::SetFpReg { .. } => {
                cfa_reg = dwarf_reg_x86_64(Gpr::Rbp);
                ops.push(CfiOp::DefCfaRegister(cfa_reg));
            }
            PrologEvent::AllocStack { size, .. } => {
                if size > 0 {
                    cfa_off += u64::from(size);
                    if cfa_reg == dwarf_reg_x86_64(Gpr::Rsp) {
                        ops.push(CfiOp::DefCfaOffset(cfa_off));
                    }
                }
            }
            PrologEvent::SaveXmm128 { .. } => {}
        }
    }

    UnwindRecord::DwarfCfi {
        cfi_ops: ops,
        lsda: None,
        personality: None,
    }
}

/// Resolved DWARF CFI timeline event for shrink-wrapped SysV64 functions.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ShrinkWrapCfiEvent {
    /// Slow-path prologue `push reg` completed at `offset`.
    PushGpr { offset: u32, reg: Gpr },
    /// Slow-path prologue `sub rsp, size` completed at `offset`.
    AllocStack { offset: u32, size: u32 },
    /// Enter an entry-state region (CFA=`rsp+8`, all callee-saved regs restored) while
    /// preserving the active full-frame state on the DWARF CFI stack (`RememberState`).
    EnterEntryState { offset: u32 },
    /// Resume the saved full-frame state (`RestoreState`) after an entry-state region.
    LeaveEntryState { offset: u32 },
}

/// Builds a System V AMD64 DWARF CFI unwind record for a shrink-wrapped function,
/// accurately tracking CFA & callee-saved registers across both fast and slow paths
/// using `AdvanceLoc`, `DefCfaOffset`, `Offset`, `Restore`, `RememberState`, and `RestoreState`.
pub fn build_dwarf_cfi_shrink_wrapped(
    saved_gprs: &[Gpr],
    events: &[ShrinkWrapCfiEvent],
) -> UnwindRecord {
    let mut ops = Vec::new();
    let mut cur_pc: u32 = 0;
    let mut cfa_off: u64 = 8;

    for &ev in events {
        let offset = match ev {
            ShrinkWrapCfiEvent::PushGpr { offset, .. }
            | ShrinkWrapCfiEvent::AllocStack { offset, .. }
            | ShrinkWrapCfiEvent::EnterEntryState { offset }
            | ShrinkWrapCfiEvent::LeaveEntryState { offset } => offset,
        };
        if offset > cur_pc {
            ops.push(CfiOp::AdvanceLoc(offset - cur_pc));
            cur_pc = offset;
        }
        match ev {
            ShrinkWrapCfiEvent::PushGpr { reg, .. } => {
                cfa_off += 8;
                ops.push(CfiOp::DefCfaOffset(cfa_off));
                ops.push(CfiOp::Offset {
                    reg: dwarf_reg_x86_64(reg),
                    offset: -(cfa_off as i64),
                });
            }
            ShrinkWrapCfiEvent::AllocStack { size, .. } => {
                if size > 0 {
                    cfa_off += u64::from(size);
                    ops.push(CfiOp::DefCfaOffset(cfa_off));
                }
            }
            ShrinkWrapCfiEvent::EnterEntryState { .. } => {
                ops.push(CfiOp::RememberState);
                ops.push(CfiOp::DefCfaOffset(8));
                for &g in saved_gprs {
                    ops.push(CfiOp::Restore(dwarf_reg_x86_64(g)));
                }
            }
            ShrinkWrapCfiEvent::LeaveEntryState { .. } => {
                ops.push(CfiOp::RestoreState);
            }
        }
    }

    UnwindRecord::DwarfCfi {
        cfi_ops: ops,
        lsda: None,
        personality: None,
    }
}

/// Attaches a finalized Itanium EH personality symbol and LSDA table to a
/// SysV64 [`UnwindRecord::DwarfCfi`] record.
pub fn attach_itanium_eh(
    record: &mut UnwindRecord,
    personality_sym: ObjSymbolId,
    itanium_lsda: ItaniumLsda,
) {
    if let UnwindRecord::DwarfCfi {
        lsda, personality, ..
    } = record
    {
        *personality = Some(personality_sym);
        *lsda = Some(itanium_lsda);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::AbiKind;
    use wz_regalloc::{PRegSet, SpillSlotTable};

    #[test]
    fn win64_unwind_orders_codes_descending_and_selects_small_vs_large_alloc() {
        let fl = FrameLayout::compute(
            AbiKind::Win64,
            &[],
            &SpillSlotTable::default(),
            PRegSet::default(),
            true,
            0,
            true,
            false,
        );
        let events = [
            PrologEvent::PushGpr {
                end_offset: 1,
                reg: Gpr::Rbp,
            },
            PrologEvent::SetFpReg { end_offset: 4 },
            PrologEvent::AllocStack {
                end_offset: 8,
                size: 32,
            },
        ];
        let u = build_win64_unwind(&fl, &events);
        match u {
            UnwindRecord::Win64Unwind {
                prolog_size,
                frame_reg,
                codes,
                ..
            } => {
                assert_eq!(prolog_size, 8);
                assert_eq!(frame_reg, Gpr::Rbp.enc());
                assert_eq!(codes.len(), 3);
                assert!(matches!(
                    codes[0],
                    Win64UnwindCode::AllocSmall {
                        prolog_offset: 8,
                        size: 32
                    }
                ));
                assert!(matches!(
                    codes[1],
                    Win64UnwindCode::SetFpReg { prolog_offset: 4 }
                ));
                assert!(matches!(
                    codes[2],
                    Win64UnwindCode::PushNonVol {
                        prolog_offset: 1,
                        reg: 5
                    }
                ));
            }
            other => panic!("unexpected unwind record: {other:?}"),
        }
    }
}
