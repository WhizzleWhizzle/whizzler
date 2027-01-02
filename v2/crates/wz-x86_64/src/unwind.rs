//! Platform unwind table builders for x86-64:
//! - Windows PE/COFF `.pdata`/`.xdata` (`UnwindRecord::Win64Unwind`)
//! - Linux ELF64 & Intel macOS DWARF CFI (`UnwindRecord::DwarfCfi`)
//!
//! Spec reference: `07-wz-x86_64.md` §4.1–§4.3.

use wz_obj::{
    CfiOp, CoffGccUnwindBase, ItaniumLsda, MsvcSehFuncInfo, ObjSymbolId, UnwindRecord,
    Win64UnwindCode,
};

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
    build_win64_unwind_at(frame, events, 0)
}

/// Builds a PE/COFF `UnwindRecord::Win64Unwind` starting at byte offset `begin_offset` from
/// function entry (`0` for standard prologues, `sw_start` for shrink-wrapped Win64 functions).
pub fn build_win64_unwind_at(
    frame: &FrameLayout,
    events: &[PrologEvent],
    begin_offset: u32,
) -> UnwindRecord {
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
        begin_offset,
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

/// Builds a PE/COFF `UnwindRecord::Win64Unwind` for a shrink-wrapped Win64 function whose
/// prologue begins at `sw_start` (`[0..sw_start)` is a frameless leaf; `.pdata` covers `[sw_start..end)`).
pub fn build_win64_unwind_shrink_wrapped(
    frame: &FrameLayout,
    sw_start: u32,
    events: &[ShrinkWrapCfiEvent],
) -> UnwindRecord {
    let prolog: Vec<PrologEvent> = events
        .iter()
        .filter_map(|ev| match *ev {
            ShrinkWrapCfiEvent::PushGpr { offset, reg } => Some(PrologEvent::PushGpr {
                end_offset: offset.saturating_sub(sw_start),
                reg,
            }),
            ShrinkWrapCfiEvent::AllocStack { offset, size } => Some(PrologEvent::AllocStack {
                end_offset: offset.saturating_sub(sw_start),
                size,
            }),
            ShrinkWrapCfiEvent::EnterEntryState { .. }
            | ShrinkWrapCfiEvent::LeaveEntryState { .. } => None,
        })
        .collect();
    build_win64_unwind_at(frame, &prolog, sw_start)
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

/// DWARF x86-64 XMM register number (`xmm0..=xmm15` -> `17..=32`, System V AMD64 ABI Table 3.36).
pub const fn dwarf_xmm_reg_x86_64(xmm: u8) -> u16 {
    17 + xmm as u16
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
            PrologEvent::SaveXmm128 {
                xmm, stack_offset, ..
            } => {
                // `movaps [rsp + stack_offset], xmm{xmm}` stores the 128-bit register at
                // `rsp + stack_offset == (CFA - cfa_off) + stack_offset`.
                let cfa_rel = i64::from(stack_offset) - (cfa_off as i64);
                ops.push(CfiOp::Offset {
                    reg: dwarf_xmm_reg_x86_64(xmm),
                    offset: cfa_rel,
                });
            }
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
/// SysV64 [`UnwindRecord::DwarfCfi`] record or converts a Windows GNU
/// [`UnwindRecord::Win64Unwind`] record into [`UnwindRecord::CoffGccSeh`].
pub fn attach_itanium_eh(
    record: &mut UnwindRecord,
    personality_sym: ObjSymbolId,
    itanium_lsda: ItaniumLsda,
) {
    match record {
        UnwindRecord::DwarfCfi {
            lsda, personality, ..
        } => {
            *personality = Some(personality_sym);
            *lsda = Some(itanium_lsda);
        }
        UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            ..
        } => {
            *record = UnwindRecord::CoffGccSeh {
                base: CoffGccUnwindBase::Win64 {
                    prolog_size: *prolog_size,
                    frame_reg: *frame_reg,
                    frame_offset: *frame_offset,
                    codes: std::mem::take(codes),
                },
                handler: Some(personality_sym),
                lsda: Some(itanium_lsda),
            };
        }
        UnwindRecord::CoffGccSeh { handler, lsda, .. } => {
            *handler = Some(personality_sym);
            *lsda = Some(itanium_lsda);
        }
        _ => {}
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

    #[test]
    fn win64_non_seh_uses_fp_prologue_orders_set_fp_reg_after_alloc_and_xmm_saves() {
        use crate::emit::{EmitConfig, emit_function};
        use crate::enc::Assembler;
        use crate::enc::regs::{GprSize, Mem, VecReg};
        use crate::frame::SehFrameKind;
        use crate::regs::{preg_gpr, preg_xmm};
        use crate::vcode::{MKind, VCode};
        use wz_ir::StackSlot;
        use wz_regalloc::AllocOutput;
        use wz_target::{ObjectFormat, X86_64Features};

        // Minimal valid VCode (single Ret block).
        let mut vc = VCode::new();
        let b0 = vc.begin_block(0);
        vc.push_inst(MKind::Ret, &[]);
        vc.end_block(b0, &[]);
        vc.finalize_preds();
        let mut alloc = AllocOutput::default();
        let env = crate::regs::win64_env(X86_64Features::baseline(), true);
        wz_regalloc::allocate_into(&vc, &env, &wz_regalloc::RegallocOptions::default(), &mut alloc)
            .expect("regalloc");

        let mut clobbered = PRegSet::empty();
        clobbered.insert(preg_gpr(Gpr::Rbx));
        clobbered.insert(preg_xmm(6));
        clobbered.insert(preg_xmm(14));
        let slots = [StackSlot {
            size: 32,
            align: 16,
            addr_taken: false,
            name: None,
            scalable: false,
        }];
        let frame = FrameLayout::compute(
            AbiKind::Win64,
            &slots,
            &SpillSlotTable::default(),
            clobbered,
            true,
            0,
            true,
            false,
        );
        assert!(frame.uses_fp);
        assert_eq!(frame.stack_realign, 0);
        assert_eq!(frame.seh_kind, SehFrameKind::None);
        assert_eq!(frame.saved_gprs, vec![Gpr::Rbx]);
        assert_eq!(frame.saved_xmms.len(), 2);
        assert!(frame.stack_alloc > 0);

        let cfg = EmitConfig {
            format: ObjectFormat::Coff,
            pic: true,
            features: X86_64Features::baseline(),
            patchable_min_prefix: 0,
            chkstk_sym: None,
            returns_wide_avx: false,
            emit_debug: false,
            opt_size: false,
            external_const_pool: false,
        };
        let emitted = emit_function(&vc, &alloc, &frame, &cfg).expect("emit win64 uses_fp");
        match &emitted.unwind {
            UnwindRecord::Win64Unwind {
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                ..
            } => {
                assert_eq!(*frame_reg, Gpr::Rbp.enc());
                assert_eq!(*frame_offset, 0);
                // `codes` are sorted in descending `prolog_offset`: `SetFpReg` MUST be first
                // (emitted last in the prologue, strictly after `SaveXmm128`, `Alloc*`, `PushNonVol`).
                let set_fp_off = match codes.first() {
                    Some(Win64UnwindCode::SetFpReg { prolog_offset }) => *prolog_offset,
                    other => panic!("expected SetFpReg first in Win64 XDATA, got {other:?}"),
                };
                assert_eq!(set_fp_off, *prolog_size);

                let alloc_off = codes
                    .iter()
                    .find_map(|c| match *c {
                        Win64UnwindCode::AllocSmall { prolog_offset, .. }
                        | Win64UnwindCode::AllocLarge { prolog_offset, .. } => Some(prolog_offset),
                        _ => None,
                    })
                    .expect("missing Alloc unwind code");
                let push_rbx_off = codes
                    .iter()
                    .find_map(|c| match *c {
                        Win64UnwindCode::PushNonVol { prolog_offset, reg }
                            if reg == Gpr::Rbx.enc() =>
                        {
                            Some(prolog_offset)
                        }
                        _ => None,
                    })
                    .expect("missing PushNonVol(Rbx)");
                let push_rbp_off = codes
                    .iter()
                    .find_map(|c| match *c {
                        Win64UnwindCode::PushNonVol { prolog_offset, reg }
                            if reg == Gpr::Rbp.enc() =>
                        {
                            Some(prolog_offset)
                        }
                        _ => None,
                    })
                    .expect("missing PushNonVol(Rbp)");

                assert!(
                    push_rbp_off < push_rbx_off && push_rbx_off < alloc_off && alloc_off < set_fp_off,
                    "expected push rbp < push rbx < alloc < set_fp_reg, got codes={codes:?}"
                );

                // Every `UWOP_SAVE_XMM128` must lie strictly between `Alloc*` and `SetFpReg`
                // and match the exact `movaps [rsp + off], xmmK` instruction in the prologue.
                let prolog_bytes = &emitted.bytes[..usize::from(*prolog_size)];
                assert_eq!(
                    &prolog_bytes[prolog_bytes.len() - 3..],
                    &[0x48, 0x89, 0xE5],
                    "Win64 non-SEH uses_fp prologue must end with `mov rbp, rsp`"
                );
                let mut seen_xmms = Vec::new();
                for c in codes {
                    if let Win64UnwindCode::SaveXmm128 {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } = *c
                    {
                        assert!(
                            alloc_off < prolog_offset && prolog_offset < set_fp_off,
                            "SaveXmm128(xmm{reg}) must occur after Alloc and before SetFpReg: {codes:?}"
                        );
                        seen_xmms.push((reg, stack_offset as i32));
                        let mut expected_asm = Assembler::new();
                        expected_asm
                            .movaps_mr(Mem::base(Gpr::Rsp, stack_offset as i32), VecReg::new(reg))
                            .unwrap();
                        let expected_bytes = expected_asm.finish(ObjectFormat::Coff).unwrap().bytes;
                        let end = usize::from(prolog_offset);
                        assert_eq!(
                            &prolog_bytes[end - expected_bytes.len()..end],
                            expected_bytes.as_slice(),
                            "UWOP_SAVE_XMM128 offset {stack_offset} for xmm{reg} must match emitted movaps"
                        );
                    }
                }
                seen_xmms.sort_unstable();
                assert_eq!(seen_xmms, frame.saved_xmms);
            }
            other => panic!("expected Win64Unwind, got {other:?}"),
        }

        // SysV64 (`Elf`) with `uses_fp` must remain unchanged: `push rbp; mov rbp, rsp` first.
        let mut sysv_clob = PRegSet::empty();
        sysv_clob.insert(preg_gpr(Gpr::Rbx));
        let sysv_frame = FrameLayout::compute(
            AbiKind::SysV64,
            &slots,
            &SpillSlotTable::default(),
            sysv_clob,
            true,
            0,
            true,
            false,
        );
        let sysv_cfg = EmitConfig {
            format: ObjectFormat::Elf,
            ..cfg
        };
        let sysv_emitted = emit_function(&vc, &alloc, &sysv_frame, &sysv_cfg).expect("emit sysv64");
        let mut expected_fp = Assembler::new();
        expected_fp.push(Gpr::Rbp);
        expected_fp.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rsp).unwrap();
        let fp_bytes = expected_fp.finish(ObjectFormat::Elf).unwrap().bytes;
        assert_eq!(
            &sysv_emitted.bytes[..fp_bytes.len()],
            fp_bytes.as_slice(),
            "SysV64 uses_fp must keep `push rbp; mov rbp, rsp` first"
        );
        match &sysv_emitted.unwind {
            UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                let fp_pos = cfi_ops
                    .iter()
                    .position(|op| *op == CfiOp::DefCfaRegister(dwarf_reg_x86_64(Gpr::Rbp)))
                    .expect("missing DefCfaRegister(rbp)");
                let rbx_pos = cfi_ops
                    .iter()
                    .position(|op| {
                        matches!(op, CfiOp::Offset { reg, .. } if *reg == dwarf_reg_x86_64(Gpr::Rbx))
                    })
                    .expect("missing Offset(rbx)");
                assert!(
                    fp_pos < rbx_pos,
                    "SysV64 DWARF CFI must establish rbp before saving rbx: {cfi_ops:?}"
                );
            }
            other => panic!("expected DwarfCfi, got {other:?}"),
        }
    }
}
