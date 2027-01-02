//! x86-64 stack frame layout for Win64 PE/COFF and SysV64 ELF/Mach-O
//! (`07-wz-x86_64.md` §3.6, §4.1–§4.2).
//!
//! # Standard Frame Layout (`uses_fp == true` or `stack_alloc > 0`)
//! ```text
//!   Higher addresses
//!   [Caller stack args]      <- rbp + 16 + in_arg_disp  (when FP active)
//!                               rsp + frame_total + 8 + in_arg_disp (frameless)
//!   [Return address]         <- rbp + 8 (8B pushed by CALL)
//!   [Saved RBP]              <- rbp + 0 (if push_rbp)
//!   [Saved callee-saved GPRs]<- pushed in prologue order right below saved RBP
//!   ---- RSP after `sub rsp, stack_alloc` is 16-byte aligned ----
//!   [Saved Win64 XMM6..15]   <- 16B aligned at [rsp + xmm_save_offs[i]]
//!   [IR StackSlots]          <- aligned at [rsp + ir_slot_offs[i]]
//!   [Regalloc SpillSlots]    <- aligned at [rsp + spill_slot_offs[i]]
//!   [Emergency cycle slot]   <- 16B aligned (if needed)
//!   [Outgoing stack args]    <- [rsp + 32..] (Win64) or [rsp + 0..] (SysV64)
//!   [Win64 32B shadow space] <- [rsp + 0..32] (Win64 non-leaf only)
//!   Lower addresses (RSP)
//! ```
//!
//! For frameless SysV64 leaf functions (`uses_red_zone == true`), all locals and
//! spills live at negative offsets `[rsp - 128 .. rsp)` with `stack_alloc == 0`.

use wz_ir::StackSlot;
use wz_regalloc::{
    AllocOutput, Block, Edit, Inst, InstPoint, Operand, PRegSet, RegClass, RematKind,
    SpillSlotTable,
};
use wz_target::{CallingConv, ObjectFormat};

use crate::abi::{AbiKind, SYSV64_RED_ZONE_SIZE, WIN64_CHKSTK_THRESHOLD, WIN64_SHADOW_SPACE};
use crate::enc::regs::Gpr;
use crate::regs::{gpr_of, preg_gpr, vec_reg_of};
use crate::vcode::{MBlock, MKind, VAddr, VCode};

/// Win64 MSVC SEH frame role (`None` for standard non-SEH functions).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum SehFrameKind {
    /// Standard function (SysV64 or non-SEH Win64).
    #[default]
    None,
    /// Win64 MSVC SEH parent function establishing `rbp == EstablisherFrame`
    /// (`frame_reg = RBP, frame_offset = 0`) and initializing `UnwindHelp = -2i64`
    /// at `[rbp + unwind_help_off]`.
    Parent { unwind_help_off: i32 },
    /// Outlined Win64 MSVC SEH `?dtor$N` / `?catch$N` funclet receiving the parent's
    /// EstablisherFrame pointer in `rdx` and addressing parent IR slots via `[rbp + off]`.
    Funclet,
}

/// Complete stack-frame layout computed after register allocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrameLayout {
    pub abi: AbiKind,
    /// Whether this function uses `CallingConv::Naked` (emits zero prologue/epilogue/padding/traps).
    pub is_naked: bool,
    /// Whether `rbp` is pushed and set up as a frame pointer (`push rbp; mov rbp, rsp`).
    pub uses_fp: bool,
    /// Whether this function is a SysV64 leaf using the 128-byte red zone (`stack_alloc == 0`).
    pub uses_red_zone: bool,
    /// Dynamic vector stack realignment (`0` = standard 16B ABI alignment, `32` = AVX2, `64` = AVX-512).
    /// When non-zero, `uses_fp` is forced (`rbp` frame pointer), prologue executes `and rsp, -align`,
    /// epilogue restores `mov rsp, rbp`, and wide vector spills/reloads use aligned `vmovdqa`/`vmovdqa64`.
    pub stack_realign: u32,
    /// Pre-realignment Win64 XMM save area allocation above `rbp` (non-zero only when
    /// `stack_realign > 0 && !saved_xmms.is_empty()`).
    pub xmm_save_alloc: u32,
    /// Whether the Win64 prologue must probe stack pages via `__chkstk`.
    pub needs_chkstk: bool,
    /// Whether the SysV64 prologue must probe stack pages inline (`>= 4096` bytes, non-naked).
    pub needs_inline_stack_probe: bool,
    /// Win64 MSVC SEH frame role (controls prologue order, `UnwindHelp`, and `rbp` slot base).
    pub seh_kind: SehFrameKind,
    /// Callee-saved GPRs pushed in the prologue (excluding `rbp` which is tracked by `uses_fp`).
    pub saved_gprs: Vec<Gpr>,
    /// Win64 callee-saved XMM registers (`6..=15`) saved via `movaps` at 16B-aligned offsets.
    pub saved_xmms: Vec<(u8, i32)>,
    /// Byte size subtracted from `rsp` (`sub rsp, stack_alloc` or `__chkstk`). Always `0` for red-zone leaves.
    pub stack_alloc: u32,
    /// Total bytes from post-prologue `rsp` to the caller's return address slot (`saved_gprs*8 + (uses_fp?8:0) + stack_alloc`).
    pub rsp_to_ret_addr: i32,
    /// Offset of each IR `StackSlot` relative to post-prologue `rsp` (or `rbp` when SEH active; negative when `uses_red_zone`).
    pub ir_slot_offsets: Vec<i32>,
    /// Required power-of-two alignment of each IR `StackSlot` (slots with `align > 16`
    /// reserve extra padding and align dynamically via `lea` + `and -align`).
    pub ir_slot_aligns: Vec<u32>,
    /// Offset of each `wz-regalloc` `SpillSlot` relative to post-prologue `rsp` (negative when `uses_red_zone`).
    pub spill_slot_offsets: Vec<i32>,
    /// Outgoing call stack area size (includes Win64 32B shadow space when non-leaf).
    pub outgoing_area: u32,
    /// Optional SysV64 callee-saved shrink-wrap plan `(ret_bb, slow_bb)`:
    /// omits callee-saved pushes and `sub rsp, stack_alloc` from block 0 / `ret_bb`
    /// and defers them to `slow_bb` entry with symmetric DWARF CFI.
    pub shrink_wrap: Option<(MBlock, MBlock)>,
    /// `[rsp + off]` offset of the 176-byte 16B-aligned SysV64 variadic register-save area.
    pub reg_save_offset: Option<i32>,
}

impl FrameLayout {
    /// Returns the dynamic stack realignment (`64`, `32`, or `0`) warranted by wide
    /// `Vec512`/`Vec256` spill slots in `spills`.
    pub fn desired_stack_realign(spills: &SpillSlotTable) -> u32 {
        let mut align = 0u32;
        for s in &spills.slots {
            match s.class {
                RegClass::Vec512 => return 64,
                RegClass::Vec256 => align = align.max(32),
                _ => {}
            }
        }
        align
    }

    /// Computes the frame layout for a function after `wz-regalloc`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        abi: AbiKind,
        ir_slots: &[StackSlot],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
        force_fp: bool,
        allow_red_zone: bool,
    ) -> Self {
        let cc = default_cc_for_abi(abi);
        Self::compute_internal(
            abi,
            cc,
            ir_slots,
            None,
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            force_fp,
            allow_red_zone,
            false,
            false,
        )
    }

    /// Computes the frame layout for a function with an explicit [`CallingConv`].
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_cc(
        abi: AbiKind,
        cc: CallingConv,
        ir_slots: &[StackSlot],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
        force_fp: bool,
        allow_red_zone: bool,
    ) -> Self {
        Self::compute_internal(
            abi,
            cc,
            ir_slots,
            None,
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            force_fp,
            allow_red_zone,
            false,
            false,
        )
    }

    /// Computes the frame layout after `wz-regalloc`, allocating stack space only for
    /// IR stack slots marked `true` in `used_ir_slots` (slots promoted away by SROA/mem2reg
    /// leave zero references in `VCode` and consume zero stack bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_for_vcode(
        abi: AbiKind,
        ir_slots: &[StackSlot],
        used_ir_slots: &[bool],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
        force_fp: bool,
        allow_red_zone: bool,
    ) -> Self {
        let cc = default_cc_for_abi(abi);
        Self::compute_internal(
            abi,
            cc,
            ir_slots,
            Some(used_ir_slots),
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            force_fp,
            allow_red_zone,
            false,
            false,
        )
    }

    /// Computes the frame layout after `wz-regalloc` for an explicit [`CallingConv`],
    /// allocating stack space only for IR stack slots marked `true` in `used_ir_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_for_vcode_with_cc(
        abi: AbiKind,
        cc: CallingConv,
        ir_slots: &[StackSlot],
        used_ir_slots: &[bool],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
        force_fp: bool,
        allow_red_zone: bool,
    ) -> Self {
        Self::compute_internal(
            abi,
            cc,
            ir_slots,
            Some(used_ir_slots),
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            force_fp,
            allow_red_zone,
            false,
            false,
        )
    }

    /// Computes a Win64 MSVC SEH parent frame layout: forces `rbp` EstablisherFrame
    /// (`frame_reg = RBP, frame_offset = 0`) and reserves an 8-byte aligned `UnwindHelp` slot.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_seh_parent(
        ir_slots: &[StackSlot],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
    ) -> Self {
        Self::compute_internal(
            AbiKind::Win64,
            CallingConv::Win64,
            ir_slots,
            None,
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            true,
            false,
            true,
            false,
        )
    }

    /// Computes a Win64 MSVC SEH parent frame layout, allocating stack space only for
    /// IR stack slots marked `true` in `used_ir_slots` (live across parent + all funclets).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_seh_parent_used(
        ir_slots: &[StackSlot],
        used_ir_slots: &[bool],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
    ) -> Self {
        Self::compute_seh_parent_used_with_cc(
            CallingConv::Win64,
            ir_slots,
            used_ir_slots,
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
        )
    }

    /// Computes a Win64 MSVC SEH parent frame layout with an explicit [`CallingConv`].
    #[allow(clippy::too_many_arguments)]
    pub fn compute_seh_parent_used_with_cc(
        cc: CallingConv,
        ir_slots: &[StackSlot],
        used_ir_slots: &[bool],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
    ) -> Self {
        Self::compute_internal(
            AbiKind::Win64,
            cc,
            ir_slots,
            Some(used_ir_slots),
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            true,
            false,
            true,
            false,
        )
    }

    /// Computes a Win64 MSVC SEH outlined funclet frame layout: allocates only funclet-local
    /// spills/outgoing space on its own stack while sharing `parent_ir_slot_offsets` via `rbp`.
    pub fn compute_seh_funclet(
        parent_ir_slot_offsets: &[i32],
        parent_ir_slot_aligns: &[u32],
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
    ) -> Self {
        let mut fl = Self::compute_internal(
            AbiKind::Win64,
            CallingConv::Win64,
            &[],
            None,
            spills,
            clobbered_callee_saved,
            has_calls,
            max_outgoing_stack_bytes,
            true,
            false,
            false,
            true,
        );
        fl.ir_slot_offsets = parent_ir_slot_offsets.to_vec();
        fl.ir_slot_aligns = parent_ir_slot_aligns.to_vec();
        fl
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_internal(
        abi: AbiKind,
        cc: CallingConv,
        ir_slots: &[StackSlot],
        used_ir_slots: Option<&[bool]>,
        spills: &SpillSlotTable,
        clobbered_callee_saved: PRegSet,
        has_calls: bool,
        max_outgoing_stack_bytes: u32,
        force_fp: bool,
        allow_red_zone: bool,
        is_seh_parent: bool,
        is_seh_funclet: bool,
    ) -> Self {
        if cc == CallingConv::Naked {
            return Self {
                abi,
                is_naked: true,
                uses_fp: false,
                uses_red_zone: false,
                stack_realign: 0,
                xmm_save_alloc: 0,
                needs_chkstk: false,
                needs_inline_stack_probe: false,
                seh_kind: SehFrameKind::None,
                saved_gprs: Vec::new(),
                saved_xmms: Vec::new(),
                stack_alloc: 0,
                rsp_to_ret_addr: 0,
                ir_slot_offsets: vec![0; ir_slots.len()],
                ir_slot_aligns: vec![1; ir_slots.len()],
                spill_slot_offsets: vec![0; spills.slots.len()],
                outgoing_area: 0,
                shrink_wrap: None,
                reg_save_offset: None,
            };
        }
        let is_slot_used =
            |idx: usize| used_ir_slots.is_none_or(|u| u.get(idx).copied().unwrap_or(false));
        // 1. Collect clobbered callee-saved GPRs and XMMs for `(abi, cc)` in deterministic ABI order.
        let abi_cs_gprs = crate::regs::callee_saved_gprs(abi, cc);
        let mut saved_gprs = Vec::new();
        for &g in abi_cs_gprs {
            if g != Gpr::Rbp && clobbered_callee_saved.contains(crate::regs::preg_gpr(g)) {
                saved_gprs.push(g);
            }
        }
        let rbp_clobbered = clobbered_callee_saved.contains(crate::regs::preg_gpr(Gpr::Rbp));

        let abi_cs_xmms = crate::regs::callee_saved_xmm_idxs(abi, cc);
        let mut allowed_xmm_mask: u16 = 0;
        for &n in abi_cs_xmms {
            if n < 16 {
                allowed_xmm_mask |= 1u16 << n;
            }
        }
        let mut xmm_mask: u16 = 0;
        if allowed_xmm_mask != 0 {
            for p in clobbered_callee_saved.iter() {
                if let Some((vr, _)) = vec_reg_of(p)
                    && vr.enc() < 16
                {
                    let bit = 1u16 << vr.enc();
                    if (allowed_xmm_mask & bit) != 0 {
                        xmm_mask |= bit;
                    }
                }
            }
        }
        let mut xmm_nums = Vec::new();
        for &n in abi_cs_xmms {
            if n < 16 && (xmm_mask & (1u16 << n)) != 0 {
                xmm_nums.push(n);
            }
        }

        // Only establish a frame pointer (`uses_fp = true` -> `UWOP_SET_FPREG` / `.cfi_def_cfa_register`)
        // when explicitly requested (`force_fp`), i.e., `rbp` is reserved from regalloc.
        // If `rbp` was merely clobbered by regalloc as a general-purpose callee-saved GPR,
        // save/restore it in `saved_gprs` (`UWOP_PUSH_NONVOL`) so `RtlVirtualUnwind` never
        // treats a regalloc-overwritten `rbp` as the frame pointer.
        let uses_fp = force_fp;
        if rbp_clobbered && !uses_fp {
            saved_gprs.insert(0, Gpr::Rbp);
        }

        // Check SysV64 128-byte red-zone eligibility: leaf, no saved GPRs, no FP, no calls,
        // no alignment > 16 (entry RSP is 8 mod 16 so at most 16-byte alignment is guaranteed
        // without dynamic realignment), and all IR slots + spills fit inside 128 bytes.
        let max_slot_align = ir_slots
            .iter()
            .enumerate()
            .filter(|&(i, _)| is_slot_used(i))
            .map(|(_, s)| s.align)
            .chain(spills.slots.iter().map(|s| s.align))
            .max()
            .unwrap_or(1);
        let mut red_zone_ok = abi == AbiKind::SysV64
            && allow_red_zone
            && !has_calls
            && !uses_fp
            && saved_gprs.is_empty()
            && xmm_nums.is_empty()
            && max_outgoing_stack_bytes == 0
            && max_slot_align <= 16;

        if red_zone_ok {
            let mut neg_cursor: i32 = 0;
            let mut overflowed = false;
            // On entry to a SysV64 leaf function, `rsp % 16 == 8` (return address pushed).
            // Aligning `(neg_cursor + 8)` downward to `align` guarantees `(rsp + neg_cursor) % align == 0`.
            let alloc_red_zone = |cursor: &mut i32, size: u32, align: u32| -> Option<i32> {
                let sz = i32::try_from(size.max(1)).ok()?;
                let a = i32::try_from(align.clamp(1, 16)).ok()?;
                let raw = cursor.checked_sub(sz)?;
                let aligned = if a == 16 {
                    // Round `(raw + 8)` down toward -inf to a multiple of 16, then subtract 8.
                    ((raw + 8) & !15) - 8
                } else {
                    raw & !(a - 1)
                };
                *cursor = aligned;
                Some(aligned)
            };
            let mut ir_offs = Vec::with_capacity(ir_slots.len());
            for (i, s) in ir_slots.iter().enumerate() {
                if !is_slot_used(i) {
                    ir_offs.push(0);
                    continue;
                }
                if let Some(off) = alloc_red_zone(&mut neg_cursor, s.size, s.align) {
                    ir_offs.push(off);
                } else {
                    overflowed = true;
                    break;
                }
            }
            let mut spill_offs = Vec::with_capacity(spills.slots.len());
            if !overflowed {
                for s in &spills.slots {
                    if let Some(off) = alloc_red_zone(&mut neg_cursor, s.size, s.align) {
                        spill_offs.push(off);
                    } else {
                        overflowed = true;
                        break;
                    }
                }
            }
            if !overflowed && -neg_cursor <= SYSV64_RED_ZONE_SIZE as i32 {
                return Self {
                    abi,
                    is_naked: false,
                    uses_fp: false,
                    uses_red_zone: true,
                    stack_realign: 0,
                    xmm_save_alloc: 0,
                    needs_chkstk: false,
                    needs_inline_stack_probe: false,
                    seh_kind: SehFrameKind::None,
                    saved_gprs: Vec::new(),
                    saved_xmms: Vec::new(),
                    stack_alloc: 0,
                    rsp_to_ret_addr: 0,
                    ir_slot_offsets: ir_offs,
                    ir_slot_aligns: ir_slots
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            if is_slot_used(i) {
                                s.align.max(1).next_power_of_two()
                            } else {
                                1
                            }
                        })
                        .collect(),
                    spill_slot_offsets: spill_offs,
                    outgoing_area: 0,
                    shrink_wrap: None,
                    reg_save_offset: None,
                };
            }
            red_zone_ok = false;
        }
        let _ = red_zone_ok;

        // 2. Standard frame layout from post-prologue RSP upward.
        // Outgoing argument area sits at `[rsp + 0 .. outgoing_area)`.
        let outgoing_area = match abi {
            AbiKind::Win64 if has_calls => max_outgoing_stack_bytes.max(WIN64_SHADOW_SPACE),
            AbiKind::Win64 => 0,
            AbiKind::SysV64 if has_calls => max_outgoing_stack_bytes,
            AbiKind::SysV64 => 0,
        };
        let mut cursor: u32 = align_up(outgoing_area, 16);

        // Spill slots
        let mut spill_slot_offsets = Vec::with_capacity(spills.slots.len());
        for s in &spills.slots {
            let align = s.align.clamp(1, 64);
            let size = s.size.max(1);
            cursor = align_up(cursor, align);
            spill_slot_offsets.push(cursor as i32);
            cursor = cursor.saturating_add(size);
        }

        // IR stack slots (only allocate space for slots actually referenced by VCode).
        let mut ir_slot_offsets = Vec::with_capacity(ir_slots.len());
        let mut ir_slot_aligns = Vec::with_capacity(ir_slots.len());
        for (i, s) in ir_slots.iter().enumerate() {
            if !is_slot_used(i) {
                ir_slot_offsets.push(0);
                ir_slot_aligns.push(1);
                continue;
            }
            let align = s.align.max(1).next_power_of_two();
            let size = s.size.max(1);
            ir_slot_aligns.push(align);
            if align > 16 {
                // RSP/RBP is only guaranteed 16-byte aligned; reserve `size + (align - 1)`
                // bytes so dynamic address alignment `((base + off + align - 1) & -align)`
                // always yields a strictly `align`-aligned address inside the frame
                // without modifying RSP or complicating Win64 SEH unwind tables.
                cursor = align_up(cursor, 16);
                ir_slot_offsets.push(cursor as i32);
                cursor = cursor
                    .saturating_add(size)
                    .saturating_add(align.saturating_sub(1));
            } else {
                cursor = align_up(cursor, align);
                ir_slot_offsets.push(cursor as i32);
                cursor = cursor.saturating_add(size);
            }
        }

        // Win64 MSVC SEH parent `UnwindHelp` slot (`i64`, 8-byte aligned, initialized to `-2`).
        let seh_kind = if is_seh_parent {
            cursor = align_up(cursor, 8);
            let unwind_help_off = cursor as i32;
            cursor = cursor.saturating_add(8);
            SehFrameKind::Parent { unwind_help_off }
        } else if is_seh_funclet {
            SehFrameKind::Funclet
        } else {
            SehFrameKind::None
        };

        // Dynamic 32B/64B stack realignment for wide AVX2/AVX-512 vector spills
        // (only when RBP frame pointer is active and not a Win64 SEH parent/funclet).
        let stack_realign = if uses_fp && !is_seh_parent && !is_seh_funclet {
            Self::desired_stack_realign(spills)
        } else {
            0
        };

        // Win64 callee-saved XMM6..15 slots (16-byte aligned!).
        // When `stack_realign > 0`, place Win64 XMM saves in a pre-realignment area right above
        // `rbp` so `UWOP_SAVE_XMM128` offsets stay exact relative to `rbp` after `and rsp, -align`.
        let num_pushes = saved_gprs.len() as u32 + u32::from(uses_fp);
        let push_bytes = num_pushes * 8;
        let mut saved_xmms = Vec::with_capacity(xmm_nums.len());
        let xmm_save_alloc = if stack_realign > 0 && !xmm_nums.is_empty() {
            let mut xcur = 0u32;
            for n in xmm_nums {
                saved_xmms.push((n, xcur as i32));
                xcur = xcur.saturating_add(16);
            }
            let misalign = (8 + push_bytes + xcur) % 16;
            if misalign == 0 {
                xcur
            } else {
                xcur + (16 - misalign)
            }
        } else {
            if !xmm_nums.is_empty() {
                cursor = align_up(cursor, 16);
                for n in xmm_nums {
                    saved_xmms.push((n, cursor as i32));
                    cursor = cursor.saturating_add(16);
                }
            }
            0
        };

        // Align total stack so post-prologue RSP is 16-byte aligned (or `stack_realign`-byte
        // aligned when dynamic realignment is active).
        let need_align16 = has_calls || cursor > 0 || !saved_xmms.is_empty() || stack_realign > 0;
        let stack_alloc = if !need_align16 {
            0
        } else if stack_realign > 0 {
            align_up(cursor, stack_realign)
        } else {
            let misalign = (8 + push_bytes + cursor) % 16;
            if misalign == 0 {
                cursor
            } else {
                cursor + (16 - misalign)
            }
        };

        let needs_chkstk = abi == AbiKind::Win64 && stack_alloc >= WIN64_CHKSTK_THRESHOLD;
        let needs_inline_stack_probe =
            abi == AbiKind::SysV64 && stack_alloc >= WIN64_CHKSTK_THRESHOLD;
        let rsp_to_ret_addr = (push_bytes + xmm_save_alloc + stack_alloc) as i32;

        // Sanity check: no saved GPR overlaps RSP.
        debug_assert!(
            saved_gprs
                .iter()
                .all(|&g| g != Gpr::Rsp && gpr_of(crate::regs::preg_gpr(g)) == Some(g))
        );

        Self {
            abi,
            is_naked: false,
            uses_fp,
            uses_red_zone: false,
            stack_realign,
            xmm_save_alloc,
            needs_chkstk,
            needs_inline_stack_probe,
            seh_kind,
            saved_gprs,
            saved_xmms,
            stack_alloc,
            rsp_to_ret_addr,
            ir_slot_offsets,
            ir_slot_aligns,
            spill_slot_offsets,
            outgoing_area,
            shrink_wrap: None,
            reg_save_offset: None,
        }
    }

    /// Clones this frame layout and reserves the 176-byte 16-byte-aligned SysV64 variadic
    /// register-save area (`6*8` GP + `8*16` XMM) at `[rsp + off]`, preserving stack alignment.
    pub fn with_sysv_reg_save(&self) -> Self {
        let mut fl = self.clone();
        let num_pushes = fl.saved_gprs.len() as u32 + u32::from(fl.uses_fp);
        let push_bytes = num_pushes * 8;
        let reg_save_off = align_up(fl.stack_alloc, 16);
        let raw_end = reg_save_off.saturating_add(176);
        let new_alloc = if fl.stack_realign > 0 {
            align_up(raw_end, fl.stack_realign)
        } else {
            let misalign = (8 + push_bytes + raw_end) % 16;
            if misalign == 0 {
                raw_end
            } else {
                raw_end + (16 - misalign)
            }
        };
        fl.uses_red_zone = false;
        fl.shrink_wrap = None;
        fl.stack_alloc = new_alloc;
        fl.needs_inline_stack_probe =
            fl.abi == AbiKind::SysV64 && new_alloc >= WIN64_CHKSTK_THRESHOLD;
        fl.rsp_to_ret_addr = (push_bytes + fl.xmm_save_alloc + new_alloc) as i32;
        fl.reg_save_offset = Some(reg_save_off as i32);
        fl
    }

    /// Returns the `[rbp + disp]` offset of caller incoming stack argument at `in_arg_disp`
    /// for a frame with `uses_fp == true` (handles SysV64 standard `rbp`, Win64/COFF/SEH
    /// post-alloc `mov rbp, rsp`, and `stack_realign > 0`).
    #[inline]
    pub fn caller_stack_arg_rbp_offset(&self, in_arg_disp: i32, format: ObjectFormat) -> i32 {
        if self.stack_realign > 0 {
            self.incoming_arg_rbp_offset(in_arg_disp)
        } else if self.abi == AbiKind::Win64
            || format == ObjectFormat::Coff
            || !matches!(self.seh_kind, SehFrameKind::None)
        {
            self.incoming_arg_rsp_offset(in_arg_disp)
        } else {
            16 + in_arg_disp
        }
    }

    /// Returns the `[rsp + disp]` offset of caller incoming stack argument at `in_arg_disp`
    /// (where `in_arg_disp` is relative to caller's outgoing `[rsp + 0]`, i.e., `32+` on Win64,
    /// `0+` on SysV64).
    #[inline]
    pub const fn incoming_arg_rsp_offset(&self, in_arg_disp: i32) -> i32 {
        // Return address sits at `[rsp + rsp_to_ret_addr]`; caller's pre-call RSP is `+8` above it.
        self.rsp_to_ret_addr + 8 + in_arg_disp
    }

    /// Returns the `[rbp + disp]` offset of caller incoming stack argument at `in_arg_disp`
    /// when `stack_realign > 0` (`rbp` points right below `xmm_save_alloc` + `saved_gprs` + `saved rbp`).
    #[inline]
    pub fn incoming_arg_rbp_offset(&self, in_arg_disp: i32) -> i32 {
        let num_pushes = self.saved_gprs.len() as i32 + i32::from(self.uses_fp);
        self.xmm_save_alloc as i32 + num_pushes * 8 + 8 + in_arg_disp
    }

    /// Returns the `[rsp + disp]` offset of IR `StackSlot(slot) + disp`.
    #[inline]
    pub fn ir_slot_rsp_offset(&self, slot: u32, disp: i32) -> i32 {
        self.ir_slot_offsets[slot as usize] + disp
    }

    /// Returns the required power-of-two alignment of IR `StackSlot(slot)`.
    #[inline]
    pub fn ir_slot_align(&self, slot: u32) -> u32 {
        self.ir_slot_aligns.get(slot as usize).copied().unwrap_or(1)
    }

    /// Returns the `[rsp + disp]` offset of `wz-regalloc` `SpillSlot(slot)`.
    #[inline]
    pub fn spill_slot_rsp_offset(&self, slot: u32) -> i32 {
        self.spill_slot_offsets[slot as usize]
    }

    /// Analyzes whether this SysV64 or Win64 function is safely eligible for callee-saved
    /// shrink-wrapping and sets `self.shrink_wrap = Some((ret_bb, slow_bb))` when eligible.
    ///
    /// Eligible iff:
    /// - Target is SysV64 (ELF64/Mach-O) or Win64 (PE/COFF), non-EH, non-FP, non-red-zone,
    ///   with zero saved XMMs and at least one saved GPR or `stack_alloc > 0`.
    /// - Block 0 has no predecessors and branches directly to two distinct blocks `{ret_bb, slow_bb}`
    ///   where `ret_bb` has `preds == [0]`, `succs == []`, ends in `MKind::Ret`, and `slow_bb` has
    ///   `preds == [0]` (strictly dominating every non-fast-path block with no backedge to `slow_bb`).
    /// - Neither block 0 nor `ret_bb` touches any callee-saved GPR, wide YMM/ZMM register (when
    ///   `vcode.uses_wide_avx`), spill slot, IR stack slot, incoming/outgoing stack argument,
    ///   inline asm, or call. On Win64 PE/COFF, the emitter places `[0, ret_bb]` strictly before
    ///   `slow_bb` so `[0..sw_start)` is a frameless leaf and `.pdata` covers `[sw_start..end)`.
    pub fn try_enable_sysv64_shrink_wrap(
        &mut self,
        vcode: &VCode,
        alloc: &AllocOutput,
        format: ObjectFormat,
    ) {
        self.shrink_wrap = None;
        let abi_ok = (self.abi == AbiKind::SysV64 && format != ObjectFormat::Coff)
            || (self.abi == AbiKind::Win64 && format == ObjectFormat::Coff);
        if self.is_naked
            || !abi_ok
            || self.seh_kind != SehFrameKind::None
            || self.uses_fp
            || self.uses_red_zone
            || self.needs_chkstk
            || self.needs_inline_stack_probe
            || !self.saved_xmms.is_empty()
            || (self.saved_gprs.is_empty() && self.stack_alloc == 0)
        {
            return;
        }
        if !vcode.itanium_invokes.is_empty()
            || !vcode.itanium_landing_pads.is_empty()
            || vcode.itanium_personality.is_some()
            || vcode.variadic.is_some()
        {
            return;
        }
        if vcode.blocks.len() < 3 {
            return;
        }
        let b0 = &vcode.blocks[0];
        if !b0.preds.is_empty() || b0.succs.len() != 2 {
            return;
        }
        let s0 = b0.succs[0].0;
        let s1 = b0.succs[1].0;
        if s0 == 0 || s1 == 0 || s0 == s1 {
            return;
        }

        let mut saved_set = PRegSet::empty();
        for &g in &self.saved_gprs {
            saved_set.insert(preg_gpr(g));
        }

        if !block_is_fast_path_clean(0, vcode, alloc, &saved_set) {
            return;
        }

        for (cand_ret, cand_slow) in [(s0, s1), (s1, s0)] {
            let rb = &vcode.blocks[cand_ret as usize];
            let sb = &vcode.blocks[cand_slow as usize];
            if rb.preds != [Block(0)] || !rb.succs.is_empty() || rb.start >= rb.end {
                continue;
            }
            if sb.preds != [Block(0)] {
                continue;
            }
            let last_kind = &vcode.insts[(rb.end - 1) as usize].kind;
            if !matches!(last_kind, MKind::Ret) {
                continue;
            }
            if block_is_fast_path_clean(cand_ret, vcode, alloc, &saved_set) {
                self.shrink_wrap = Some((cand_ret, cand_slow));
                return;
            }
        }
    }
}

fn block_is_fast_path_clean(
    bb: MBlock,
    vcode: &VCode,
    alloc: &AllocOutput,
    saved_set: &PRegSet,
) -> bool {
    let blk = &vcode.blocks[bb as usize];
    for inst_idx in blk.start..blk.end {
        let inst_id = Inst(inst_idx);
        let minst = &vcode.insts[inst_idx as usize];
        if minst.is_call {
            return false;
        }
        if matches!(
            minst.kind,
            MKind::InlineAsm(_) | MKind::InlineAsmBr(_) | MKind::LeaSlot { .. }
        ) {
            return false;
        }
        if let Some(addr) = minst.kind.mem_vaddr()
            && matches!(
                addr,
                VAddr::FrameSlot { .. } | VAddr::InArg { .. } | VAddr::OutArg { .. }
            )
        {
            return false;
        }
        for &p in alloc.inst_allocs(inst_id) {
            if p.is_valid()
                && (saved_set.contains(p)
                    || (vcode.uses_wide_avx
                        && crate::regs::vec_reg_of(p)
                            .is_some_and(|(_, w)| w != crate::enc::regs::VecWidth::V128)))
            {
                return false;
            }
        }
        for op in vcode.inst_ops(inst_id) {
            if let Operand::CallClobberSet(mask) = *op
                && mask.intersects(saved_set)
            {
                return false;
            }
        }
        for pt in [InstPoint::use_pt(inst_id), InstPoint::def_pt(inst_id)] {
            for pe in alloc.edits_at(pt) {
                match pe.edit {
                    Edit::Spill { .. } | Edit::Reload { .. } => return false,
                    Edit::Move { from, to, .. } => {
                        if saved_set.contains(from) || saved_set.contains(to) {
                            return false;
                        }
                    }
                    Edit::Remat { kind, dst, .. } => {
                        if matches!(kind, RematKind::StackSlotAddr(_)) || saved_set.contains(dst) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Returns `true` iff any emitted instruction in `vcode` or register-allocator edit in
/// `alloc` may write `xmm15` (`SCRATCH_VEC_IDX`). Used on Win64 (where `xmm15` is
/// callee-saved) to avoid saving/restoring `xmm15` in functions that only perform simple
/// vector loads/stores/copies/zero-inits (`InlineCopy`, `InlineFill`, `VecLoad`/`VecStore`,
/// `VecConst`, `VecCmp(Eq/Ule/Uge)`).
pub(crate) fn vcode_may_touch_vec_scratch(
    vcode: &VCode,
    alloc: &AllocOutput,
    features: wz_target::X86_64Features,
) -> bool {
    if features.supports_avx512() {
        return true;
    }
    if alloc.edits.iter().any(|pe| {
        pe.edit.written_reg().is_some_and(|p| {
            crate::regs::vec_reg_of(p)
                .is_some_and(|(vr, _)| vr.enc() == crate::regs::SCRATCH_VEC_IDX)
        })
    }) {
        return true;
    }
    let use_vex128 = features.supports_avx();
    vcode.insts.iter().enumerate().any(|(idx, mi)| {
        let inst_id = Inst(idx as u32);
        !match &mi.kind {
            MKind::AluRR { .. }
            | MKind::AluRI { .. }
            | MKind::UnaryR { .. }
            | MKind::DoubleShiftCl { .. }
            | MKind::ImulWide { .. }
            | MKind::DivRem { .. }
            | MKind::DivRem128 { .. }
            | MKind::MovImm { .. }
            | MKind::MovExtend { .. }
            | MKind::Bmi1 { .. }
            | MKind::Bmi2 { .. }
            | MKind::AddCarry { .. }
            | MKind::SubBorrow { .. }
            | MKind::MaterializeCarry { .. }
            | MKind::RestoreCarry { .. }
            | MKind::Cmp { .. }
            | MKind::CmpMemImm { .. }
            | MKind::CmpMemReg { .. }
            | MKind::Test { .. }
            | MKind::Bt { .. }
            | MKind::Ucomi { .. }
            | MKind::SetCc { .. }
            | MKind::SetCc8 { .. }
            | MKind::CmovCc { .. }
            | MKind::Load { .. }
            | MKind::Store { .. }
            | MKind::StoreImm { .. }
            | MKind::IncMem { .. }
            | MKind::BitMem { .. }
            | MKind::AluMem { .. }
            | MKind::ShiftMem { .. }
            | MKind::LockRmw { .. }
            | MKind::LockCmpXchg { .. }
            | MKind::LockCmpXchg16B { .. }
            | MKind::LockStore16B { .. }
            | MKind::LockRmw128 { .. }
            | MKind::Atomic128MinMaxLibcall { .. }
            | MKind::Fence { .. }
            | MKind::Prefetch { .. }
            | MKind::LeaSlot { .. }
            | MKind::LeaSym { .. }
            | MKind::LeaRip { .. }
            | MKind::LeaMem { .. }
            | MKind::TlsAddr { .. }
            | MKind::VaStart
            | MKind::CallDirect { .. }
            | MKind::CallIndirect { .. }
            | MKind::InvokeDirect { .. }
            | MKind::InvokeIndirect { .. }
            | MKind::TailCallDirect { .. }
            | MKind::TailCallIndirect { .. }
            | MKind::Jmp { .. }
            | MKind::Jcc { .. }
            | MKind::JccPair { .. }
            | MKind::SwitchJumpTable { .. }
            | MKind::Switch128 { .. }
            | MKind::Ret
            | MKind::SehCatchRet { .. }
            | MKind::Trap { .. }
            | MKind::Ud2
            | MKind::VecLoad { .. }
            | MKind::VecStore { .. }
            | MKind::VecLoadZext { .. }
            | MKind::VecConst { .. }
            | MKind::VecArithConst { .. }
            | MKind::VecArithMem { .. }
            | MKind::ScalarFpConst { .. }
            | MKind::ScalarFpImm { .. }
            | MKind::ScalarFpMem { .. }
            | MKind::UcomiImm { .. }
            | MKind::UcomiMem { .. }
            | MKind::CpuidXgetbvProbe { .. }
            | MKind::InlineFill { .. }
            | MKind::InlineFillDyn { .. }
            | MKind::InlineCopy { .. }
            | MKind::InlineCopyDyn { .. }
            | MKind::VecTestZero { .. }
            | MKind::Vzeroupper
            | MKind::FixedDefs
            | MKind::FixedUses
            | MKind::Copy
            | MKind::Nop => true,
            MKind::ScalarCvt { kind } => !matches!(
                kind,
                crate::vcode::ScalarCvtKind::F16ToF32 | crate::vcode::ScalarCvtKind::F32ToF16
            ),
            MKind::ScalarFp { op, .. } => {
                use crate::vcode::ScalarFpOp;
                match op {
                    ScalarFpOp::Sqrt
                    | ScalarFpOp::Neg
                    | ScalarFpOp::Abs
                    | ScalarFpOp::Nearest
                    | ScalarFpOp::Floor
                    | ScalarFpOp::Ceil
                    | ScalarFpOp::Trunc => true,
                    ScalarFpOp::Add
                    | ScalarFpOp::Sub
                    | ScalarFpOp::Mul
                    | ScalarFpOp::Div
                    | ScalarFpOp::HwMin
                    | ScalarFpOp::HwMax => {
                        if use_vex128 || matches!(op, ScalarFpOp::Add | ScalarFpOp::Mul) {
                            true
                        } else {
                            let ops = vcode.inst_ops(inst_id);
                            let regs = alloc.inst_allocs(inst_id);
                            let mut dst_v = None;
                            let mut lhs_v = None;
                            let mut rhs_v = None;
                            for (k, o) in ops.iter().enumerate() {
                                let Some(vr) = regs.get(k).and_then(|&p| vec_reg_of(p)).map(|(v, _)| v) else { continue };
                                if o.is_def() && dst_v.is_none() { dst_v = Some(vr); }
                                else if o.is_use() {
                                    if lhs_v.is_none() { lhs_v = Some(vr); } else if rhs_v.is_none() { rhs_v = Some(vr); }
                                }
                            }
                            matches!((dst_v, lhs_v, rhs_v), (Some(d), Some(l), Some(r)) if d == l || d != r)
                        }
                    }
                    ScalarFpOp::Fma => {
                        let ops = vcode.inst_ops(inst_id);
                        let regs = alloc.inst_allocs(inst_id);
                        let mut dst_v = None;
                        let mut uses = [None; 3];
                        let mut u = 0;
                        for (k, o) in ops.iter().enumerate() {
                            let Some(vr) = regs.get(k).and_then(|&p| vec_reg_of(p)).map(|(v, _)| v) else { continue };
                            if o.is_def() && dst_v.is_none() { dst_v = Some(vr); }
                            else if o.is_use() && u < 3 { uses[u] = Some(vr); u += 1; }
                        }
                        matches!((dst_v, uses[0], uses[1], uses[2]), (Some(d), Some(a), Some(b), Some(c)) if d == a || d == b || d != c)
                    }
                    ScalarFpOp::Min | ScalarFpOp::Max => false,
                }
            }
            MKind::VecMovemask { width, lane } => {
                *width != crate::enc::regs::VecWidth::V512 && *lane != wz_ir::LaneType::I16
            }
            MKind::VecSplat { width, lane } => {
                *width != crate::enc::regs::VecWidth::V512 && *lane != wz_ir::LaneType::F16
            }
            MKind::VecShiftImm { width, .. } => *width != crate::enc::regs::VecWidth::V512,
            MKind::VecExtractLane { width, lane, index } => {
                *width != crate::enc::regs::VecWidth::V512
                    && !(*width == crate::enc::regs::VecWidth::V256
                        && *index >= 16 / (lane.bytes() as u8))
                    && match lane {
                        wz_ir::LaneType::I8
                        | wz_ir::LaneType::I16
                        | wz_ir::LaneType::F32
                        | wz_ir::LaneType::F64 => true,
                        wz_ir::LaneType::I32 | wz_ir::LaneType::I64 => {
                            *index == 0 || features.sse41
                        }
                        wz_ir::LaneType::F16 => false,
                    }
            }
            MKind::VecInsertLane { width, lane, index } => {
                use crate::enc::regs::VecWidth;
                use wz_ir::LaneType;
                if *width != VecWidth::V128 {
                    false
                } else {
                    let regs = alloc.inst_allocs(inst_id);
                    let all_low = regs.iter().all(|&p| vec_reg_of(p).is_none_or(|(v, _)| v.enc() < 16));
                    all_low
                        && match lane {
                            LaneType::I8 | LaneType::I16 | LaneType::I32 => true,
                            LaneType::I64 => features.sse41,
                            LaneType::F32 => {
                                *index != 0
                                    || features.supports_avx()
                                    || (regs.len() >= 3 && (regs[2] != regs[1] || regs[2] == regs[0]))
                            }
                            LaneType::F64 => {
                                features.supports_avx()
                                    || (regs.len() >= 3 && (regs[2] != regs[1] || regs[2] == regs[0]))
                            }
                            LaneType::F16 => false,
                        }
                }
            }
            MKind::ScalarFpCmpMask { rhs_bits, .. } => {
                use_vex128
                    || rhs_bits.is_some()
                    || {
                        let regs = alloc.inst_allocs(inst_id);
                        regs.len() >= 3 && (regs[2] == regs[0] || regs[2] != regs[1])
                    }
            }
            MKind::ScalarFpBlend { zero_arm, .. } => {
                use_vex128
                    || *zero_arm == 1
                    || (*zero_arm == 2 && {
                        let regs = alloc.inst_allocs(inst_id);
                        regs.len() >= 3 && (regs[2] == regs[0] || regs[2] != regs[1])
                    })
            }
            MKind::VecArith { op, width, lane } => {
                use crate::enc::regs::VecWidth;
                use crate::vcode::VecArithOp;
                use wz_ir::LaneType;
                if *width == VecWidth::V512 {
                    false
                } else {
                    match op {
                        VecArithOp::Sqrt => matches!(lane, LaneType::F32 | LaneType::F64),
                        VecArithOp::SwizzleVpermd
                        | VecArithOp::SwizzleInLane16
                        | VecArithOp::ConcatHalves
                        | VecArithOp::ExtractLo128
                        | VecArithOp::ExtractHi128
                        | VecArithOp::MulLow32To64
                        | VecArithOp::MulLowS32To64
                        | VecArithOp::Fma => true,
                        VecArithOp::Add
                        | VecArithOp::Sub
                        | VecArithOp::Mul
                        | VecArithOp::Div
                        | VecArithOp::Min
                        | VecArithOp::Max
                        | VecArithOp::UMin
                        | VecArithOp::UMax
                        | VecArithOp::AddSatS
                        | VecArithOp::AddSatU
                        | VecArithOp::SubSatS
                        | VecArithOp::SubSatU
                        | VecArithOp::And
                        | VecArithOp::Or
                        | VecArithOp::Xor
                        | VecArithOp::AndNot => {
                            let use_vex = features.supports_avx()
                                && (*width == VecWidth::V256 || !lane.is_int() || features.supports_avx2());
                            let is_fallback = (lane.is_float() && matches!(op, VecArithOp::Min | VecArithOp::Max))
                                || (*op == VecArithOp::Mul
                                    && (matches!(lane, LaneType::I8 | LaneType::I64)
                                        || (*lane == LaneType::I32 && !use_vex && !features.sse41)))
                                || (matches!(
                                    op,
                                    VecArithOp::AddSatS
                                        | VecArithOp::AddSatU
                                        | VecArithOp::SubSatS
                                        | VecArithOp::SubSatU
                                ) && matches!(lane, LaneType::I32 | LaneType::I64));
                            if is_fallback {
                                false
                            } else if use_vex {
                                true
                            } else if *width == VecWidth::V128 {
                                let is_comm_int = lane.is_int()
                                    && matches!(
                                        op,
                                        VecArithOp::Add
                                            | VecArithOp::Mul
                                            | VecArithOp::Min
                                            | VecArithOp::Max
                                            | VecArithOp::UMin
                                            | VecArithOp::UMax
                                            | VecArithOp::AddSatS
                                            | VecArithOp::AddSatU
                                            | VecArithOp::And
                                            | VecArithOp::Or
                                            | VecArithOp::Xor
                                    );
                                if is_comm_int {
                                    true
                                } else {
                                    let regs = alloc.inst_allocs(inst_id);
                                    regs.len() >= 3
                                        && (regs[2] == regs[0] || regs[2] != regs[1])
                                }
                            } else {
                                false
                            }
                        }
                        _ => false,
                    }
                }
            }
            MKind::VecCmp {
                width,
                lane,
                pred: crate::vcode::VecCmpPred::Int(ip),
            } => {
                use wz_ir::{ICmpPred, LaneType};
                let use_vex = features.supports_avx2()
                    || (*width == crate::enc::regs::VecWidth::V128 && use_vex128);
                *width != crate::enc::regs::VecWidth::V512
                    && match ip {
                        ICmpPred::Eq => *lane != LaneType::I64 || features.sse41 || use_vex,
                        ICmpPred::Sgt | ICmpPred::Slt => {
                            if *lane == LaneType::I64 && !features.sse42 && !use_vex {
                                false
                            } else if use_vex {
                                true
                            } else {
                                let regs = alloc.inst_allocs(inst_id);
                                let (a_idx, b_idx) = if *ip == ICmpPred::Sgt { (0, 1) } else { (1, 0) };
                                regs.len() >= 3 && (regs[2] == regs[a_idx] || regs[2] != regs[b_idx])
                            }
                        }
                        ICmpPred::Ule | ICmpPred::Uge => {
                            *lane == LaneType::I8
                                || ((features.sse41 || use_vex)
                                    && matches!(lane, LaneType::I16 | LaneType::I32))
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    })
}

#[inline]
const fn default_cc_for_abi(abi: AbiKind) -> CallingConv {
    match abi {
        AbiKind::Win64 => CallingConv::Win64,
        AbiKind::SysV64 => CallingConv::SysV64,
    }
}

#[inline]
const fn align_up(v: u32, align: u32) -> u32 {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    (v.saturating_add(mask)) & !mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::{preg_gpr, preg_xmm};
    use wz_ir::StackSlot;
    use wz_regalloc::{RegClass, SpillSlotDesc};

    #[test]
    fn win64_frame_aligns_rsp_saves_xmm6_15_and_triggers_chkstk() {
        let mut clobbers = PRegSet::default();
        clobbers.insert(preg_gpr(Gpr::Rbx));
        clobbers.insert(preg_xmm(6));
        clobbers.insert(preg_xmm(14));

        let slots = [StackSlot {
            size: 4096,
            align: 16,
            addr_taken: false,
            scalable: false,
            name: None,
        }];
        let spills = SpillSlotTable {
            slots: vec![SpillSlotDesc {
                class: RegClass::Gpr64,
                size: 8,
                align: 8,
                offset: 0,
                is_scalable: false,
            }],
            frame_size: 8,
            max_align: 8,
            scalable_z_units: 0,
            scalable_p_units: 0,
        };
        let fl = FrameLayout::compute(
            AbiKind::Win64,
            &slots,
            &spills,
            clobbers,
            true,
            48,
            true,
            false,
        );
        assert!(fl.uses_fp);
        assert!(fl.needs_chkstk);
        assert_eq!(fl.saved_gprs, vec![Gpr::Rbx]);
        assert_eq!(fl.saved_xmms.len(), 2);
        assert_eq!(fl.saved_xmms[0].0, 6);
        assert_eq!(fl.saved_xmms[1].0, 14);
        assert_eq!(fl.saved_xmms[0].1 % 16, 0);
        assert_eq!(fl.saved_xmms[1].1 % 16, 0);
        // Post-prologue RSP must be 16-byte aligned: (8 ret + pushes*8 + stack_alloc) % 16 == 0.
        assert_eq!((8 + fl.rsp_to_ret_addr) % 16, 0);
        // Incoming Win64 5th arg at in_arg_disp=32 sits 40 bytes above saved return addr.
        assert_eq!(fl.incoming_arg_rsp_offset(32), fl.rsp_to_ret_addr + 40);
    }

    #[test]
    fn sysv64_leaf_uses_128b_red_zone_with_zero_stack_alloc() {
        let slots = [StackSlot {
            size: 32,
            align: 16,
            addr_taken: false,
            scalable: false,
            name: None,
        }];
        let fl = FrameLayout::compute(
            AbiKind::SysV64,
            &slots,
            &SpillSlotTable::default(),
            PRegSet::default(),
            false,
            0,
            false,
            true,
        );
        assert!(fl.uses_red_zone);
        assert_eq!(fl.stack_alloc, 0);
        // Entry RSP is `8 mod 16`, so a 32B 16B-aligned slot sits at `[rsp - 40 .. rsp - 8)`.
        assert_eq!(fl.ir_slot_offsets[0], -40);
        assert_eq!((8 + fl.ir_slot_offsets[0]).rem_euclid(16), 0);

        // Alignment > 16 (e.g. 32B AVX slot) must disqualify the red zone.
        let over_aligned = [StackSlot {
            size: 32,
            align: 32,
            addr_taken: false,
            scalable: false,
            name: None,
        }];
        let fl_over = FrameLayout::compute(
            AbiKind::SysV64,
            &over_aligned,
            &SpillSlotTable::default(),
            PRegSet::default(),
            false,
            0,
            false,
            true,
        );
        assert!(!fl_over.uses_red_zone);
    }

    #[test]
    fn dead_unreferenced_ir_slots_allocate_zero_bytes_and_preserve_red_zone() {
        let slots = [
            StackSlot {
                size: 512 * 1024,
                align: 64,
                addr_taken: false,
                scalable: false,
                name: None,
            },
            StackSlot {
                size: 32,
                align: 16,
                addr_taken: false,
                scalable: false,
                name: None,
            },
            StackSlot {
                size: 256 * 1024,
                align: 32,
                addr_taken: true,
                scalable: false,
                name: None,
            },
        ];
        // Only slot 1 is referenced in VCode; dead 512KB + 256KB slots must consume 0 bytes.
        let used = [false, true, false];
        let fl_win = FrameLayout::compute_for_vcode(
            AbiKind::Win64,
            &slots,
            &used,
            &SpillSlotTable::default(),
            PRegSet::default(),
            false,
            0,
            false,
            false,
        );
        assert!(!fl_win.needs_chkstk);
        assert!(fl_win.stack_alloc <= 64, "dead slots bloated Win64 stack: {}", fl_win.stack_alloc);
        assert_eq!(fl_win.ir_slot_offsets[0], 0);
        assert_eq!(fl_win.ir_slot_offsets[2], 0);
        assert_eq!((8 + fl_win.rsp_to_ret_addr) % 16, 0);

        // On SysV64 leaf, dead 64B-aligned 512KB slot must not disqualify the 128B red zone.
        let fl_sysv = FrameLayout::compute_for_vcode(
            AbiKind::SysV64,
            &slots,
            &used,
            &SpillSlotTable::default(),
            PRegSet::default(),
            false,
            0,
            false,
            true,
        );
        assert!(fl_sysv.uses_red_zone);
        assert_eq!(fl_sysv.stack_alloc, 0);
        assert_eq!(fl_sysv.ir_slot_offsets[1], -40);

        // Win64 SEH parent frame also omits dead slots while allocating live ones.
        let fl_seh = FrameLayout::compute_seh_parent_used(
            &slots,
            &used,
            &SpillSlotTable::default(),
            PRegSet::default(),
            true,
            32,
        );
        assert!(!fl_seh.needs_chkstk);
        assert!(fl_seh.stack_alloc <= 128, "dead slots bloated SEH stack: {}", fl_seh.stack_alloc);
        assert!(fl_seh.ir_slot_offsets[1] != 0);
        assert_eq!(fl_seh.ir_slot_offsets[0], 0);
        assert_eq!(fl_seh.ir_slot_offsets[2], 0);
    }

    #[test]
    fn naked_frame_is_completely_empty_on_win64_and_sysv64() {
        let mut clobbers = PRegSet::default();
        clobbers.insert(preg_gpr(Gpr::Rbx));
        clobbers.insert(preg_gpr(Gpr::Rbp));
        clobbers.insert(preg_xmm(6));
        let slots = [StackSlot {
            size: 8192,
            align: 64,
            addr_taken: true,
            name: None,
            scalable: false,
        }];
        let spills = SpillSlotTable {
            slots: vec![SpillSlotDesc {
                class: RegClass::Vec256,
                size: 32,
                align: 32,
                offset: 0,
                is_scalable: false,
            }],
            frame_size: 32,
            max_align: 32,
            scalable_z_units: 0,
            scalable_p_units: 0,
        };
        for abi in [AbiKind::Win64, AbiKind::SysV64] {
            let fl = FrameLayout::compute_with_cc(
                abi,
                CallingConv::Naked,
                &slots,
                &spills,
                clobbers,
                true,
                64,
                true,
                true,
            );
            assert!(fl.is_naked);
            assert!(!fl.uses_fp);
            assert!(!fl.uses_red_zone);
            assert_eq!(fl.stack_realign, 0);
            assert_eq!(fl.xmm_save_alloc, 0);
            assert!(!fl.needs_chkstk);
            assert!(!fl.needs_inline_stack_probe);
            assert_eq!(fl.seh_kind, SehFrameKind::None);
            assert!(fl.saved_gprs.is_empty());
            assert!(fl.saved_xmms.is_empty());
            assert_eq!(fl.stack_alloc, 0);
            assert_eq!(fl.rsp_to_ret_addr, 0);
            assert_eq!(fl.outgoing_area, 0);
            assert_eq!(fl.shrink_wrap, None);
        }
    }

    #[test]
    fn vec_scratch_tracking_skips_xmm15_for_or_movemask_and_scalar_fp_add() {
        use crate::enc::regs::VecWidth;
        use crate::vcode::{ScalarFpOp, VecArithOp};
        use wz_ir::LaneType;
        let feats = wz_target::X86_64Features::baseline();
        let alloc = AllocOutput::default();

        let mut vc_safe = VCode::new();
        vc_safe.begin_block(0);
        vc_safe.push_inst(MKind::VecArith { op: VecArithOp::Or, width: VecWidth::V128, lane: LaneType::I8 }, &[]);
        vc_safe.push_inst(MKind::VecMovemask { width: VecWidth::V128, lane: LaneType::I8 }, &[]);
        vc_safe.push_inst(MKind::ScalarFp { op: ScalarFpOp::Add, double: true }, &[]);
        vc_safe.end_block(0, &[]);
        assert!(!vcode_may_touch_vec_scratch(&vc_safe, &alloc, feats));

        let mut vc_min = VCode::new();
        vc_min.begin_block(0);
        vc_min.push_inst(MKind::ScalarFp { op: ScalarFpOp::Min, double: true }, &[]);
        vc_min.end_block(0, &[]);
        assert!(vcode_may_touch_vec_scratch(&vc_min, &alloc, feats));

        let mut vc_s5 = VCode::new();
        vc_s5.begin_block(0);
        vc_s5.push_inst(MKind::InlineCopyDyn { sym: crate::SymRef(0) }, &[]);
        vc_s5.push_inst(MKind::VecTestZero { width: VecWidth::V128 }, &[]);
        vc_s5.push_inst(
            MKind::VecArith {
                op: VecArithOp::SwizzleInLane16,
                width: VecWidth::V128,
                lane: LaneType::I8,
            },
            &[],
        );
        vc_s5.push_inst(
            MKind::VecExtractLane {
                width: VecWidth::V128,
                lane: LaneType::I8,
                index: 3,
            },
            &[],
        );
        vc_s5.push_inst(
            MKind::ScalarFpCmpMask {
                imm: 0,
                double: true,
                rhs_bits: Some(0),
            },
            &[],
        );
        vc_s5.push_inst(
            MKind::ScalarFpBlend {
                double: true,
                zero_arm: 1,
            },
            &[],
        );
        vc_s5.end_block(0, &[]);
        assert!(!vcode_may_touch_vec_scratch(&vc_s5, &alloc, feats));

        // High-128 extraction on V256 still needs VEC_SCRATCH (`vextracti128 xmm15, ...`).
        let mut vc_hi = VCode::new();
        vc_hi.begin_block(0);
        vc_hi.push_inst(
            MKind::VecExtractLane {
                width: VecWidth::V256,
                lane: LaneType::I8,
                index: 16,
            },
            &[],
        );
        vc_hi.end_block(0, &[]);
        assert!(vcode_may_touch_vec_scratch(
            &vc_hi,
            &alloc,
            wz_target::X86_64Features::x86_64_v3()
        ));

        // Non-zero I32/I64 extract without SSE4.1 uses `pshufd xmm15, ...`.
        let mut vc_i32_sse2 = VCode::new();
        vc_i32_sse2.begin_block(0);
        vc_i32_sse2.push_inst(
            MKind::VecExtractLane {
                width: VecWidth::V128,
                lane: LaneType::I32,
                index: 2,
            },
            &[],
        );
        vc_i32_sse2.end_block(0, &[]);
        assert!(vcode_may_touch_vec_scratch(&vc_i32_sse2, &alloc, feats));
        assert!(!vcode_may_touch_vec_scratch(
            &vc_i32_sse2,
            &alloc,
            wz_target::X86_64Features::sse41_ssse3()
        ));
    }
}
