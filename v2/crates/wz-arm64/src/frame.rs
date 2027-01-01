//! Stack frame layout (always frame-pointer based in this phase).
//!
//! ```text
//!  high  ┌──────────────────────────────┐
//!        │ incoming stack arguments      │  x29 + 16 ...
//!        ├──────────────────────────────┤  CFA = x29 + 16
//!        │ x30 (lr)                      │  x29 + 8
//!        │ x29 (caller fp)               │  x29 + 0   <- x29
//!        │ callee-saved pairs            │  x19@fp-8, x20@fp-16, x21@fp-24, ...
//!        │   (x19..x28 then d8..d15)     │  (Apple compact-unwind FRAME order)
//!        ├──────────────────────────────┤  <- sp after pushes
//!        │ (alignment padding)           │
//!        │ frame objects (large buffers  │  sp + obj_offsets[i]
//!        │   high, hot direct-mem low)   │
//!        │ spill area                    │  sp + spill_base
//!        │ outgoing stack arguments      │  sp + 0
//!  low   └──────────────────────────────┘  <- sp (16-byte aligned)
//! ```
//!
//! Frames of `>= 4096` bytes call `___chkstk_darwin` (size in `x9`) before
//! moving `sp`. Objects aligned beyond 16 bytes realign `sp` downward; the
//! epilogue always restores `sp` from `x29`.

use std::cmp::Reverse;

use wz_regalloc::{AllocOutput, Block, Edit, Inst, InstPoint, Operand, PRegSet, RegClass, RematKind};
use wz_target::{CallingConv, Os};

use crate::isel::Lowered;
use crate::regs::{
    CSR_FPR_PAIRS, CSR_GPR_PAIRS, callee_saved_reg_set_for_cc, callee_saved_vregs_are_128bit,
    callee_saved_vregs_for_cc, is_callee_saved, pv, px,
};
use crate::vcode::{MBase, MBlock, MKind, VCode};

pub(crate) mod guard;

/// Threshold at which the prologue probes the stack (Darwin / Windows / Linux).
pub const PROBE_THRESHOLD: u64 = 4096;

/// Maximum `locals_size` eligible for a frameless leaf frame (spec 05 §7.2).
pub const FRAMELESS_MAX_LOCALS: u64 = 1024;

/// Callee-saved shrink-wrapping plan (spec 05 §7.3):
/// entry block `0` branches to either fast-path `ret_bb` (no prologue/epilogue)
/// or `slow_bb` (where the full frame prologue is emitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShrinkWrapPlan {
    pub ret_bb: MBlock,
    pub slow_bb: MBlock,
}

/// Final frame layout of one function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameLayout {
    /// Target OS (controls stack-probing helper & callee-saved pair ordering).
    pub os: Os,
    /// Saved GPR pairs `(lo, hi)` (e.g. `(19, 20)`), in compact-unwind order.
    pub gpr_pairs: Vec<(u8, u8)>,
    /// Optional odd saved GPR (e.g. `x15` for `PreserveMost`/`Cold`/`PreserveAll`), 16B slot.
    pub gpr_single: Option<u8>,
    /// Saved 64-bit FP pairs `(lo, hi)` (e.g. `(8, 9)`), in compact-unwind order.
    pub fpr_pairs: Vec<(u8, u8)>,
    /// Saved 128-bit vector pairs `(lo, hi)` (`q` regs for `Cold`/`PreserveAll`), 32B per pair.
    pub qpr_pairs: Vec<(u8, u8)>,
    /// Optional odd saved 128-bit vector register (`q` reg for `PreserveAll`), 16B slot.
    pub qpr_single: Option<u8>,
    /// Bytes of callee-saved registers below `x29`.
    pub csr_size: u32,
    /// `sp`-relative offset of every frame object (`VL`-scaled offset when `obj_is_scalable[i]` is true).
    pub obj_offsets: Vec<u64>,
    /// Parallel to `obj_offsets`: `true` when frame object `i` is a scalable SVE stack slot.
    pub obj_is_scalable: Vec<bool>,
    /// `sp`-relative base of the spill area.
    pub spill_base: u64,
    /// `sp` decrement after the callee-saved pushes (16-byte multiple).
    pub locals_size: u64,
    /// Alignment beyond 16 that `sp` must be rounded down to (0 = none).
    pub realign: u32,
    /// Frameless leaf frame (omits `stp x29, x30` and `mov x29, sp`).
    pub frameless: bool,
    /// Inline assembly requires the FP-based stack reset in the epilogue.
    pub has_inline_asm: bool,
    /// Callee-saved shrink-wrapping plan (`MachO` / `Elf` only).
    pub shrink_wrap: Option<ShrinkWrapPlan>,
    /// Pre-frame Windows ARM64 variadic home area size (`64` when variadic on Windows, else `0`).
    pub win_varargs_home_size: u32,
    /// Scalable SVE stack-frame layout (empty/zero-cost for all non-SVE functions).
    pub sve: crate::emit_sve::SveFrameLayout,
}

impl Default for FrameLayout {
    fn default() -> Self {
        Self {
            os: Os::MacOs,
            gpr_pairs: Vec::new(),
            gpr_single: None,
            fpr_pairs: Vec::new(),
            qpr_pairs: Vec::new(),
            qpr_single: None,
            csr_size: 0,
            obj_offsets: Vec::new(),
            obj_is_scalable: Vec::new(),
            spill_base: 0,
            locals_size: 0,
            realign: 0,
            frameless: false,
            has_inline_asm: false,
            shrink_wrap: None,
            win_varargs_home_size: 0,
            sve: crate::emit_sve::SveFrameLayout::default(),
        }
    }
}

impl FrameLayout {
    pub fn compute(l: &Lowered, alloc: &AllocOutput, os: Os) -> Self {
        Self::compute_with_opt(l, alloc, os, wz_target::OptLevel::Default)
    }

    pub fn compute_with_opt(
        l: &Lowered,
        alloc: &AllocOutput,
        os: Os,
        opt_level: wz_target::OptLevel,
    ) -> Self {
        Self::compute_with_opt_and_cold(l, alloc, os, opt_level, false)
    }

    pub fn compute_with_opt_and_cold(
        l: &Lowered,
        alloc: &AllocOutput,
        os: Os,
        opt_level: wz_target::OptLevel,
        is_cold: bool,
    ) -> Self {
        Self::compute_with_opt_cold_and_cc(
            l,
            alloc,
            os,
            opt_level,
            is_cold,
            CallingConv::C,
            PRegSet::empty(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_opt_cold_and_cc(
        l: &Lowered,
        alloc: &AllocOutput,
        os: Os,
        opt_level: wz_target::OptLevel,
        is_cold: bool,
        cc: CallingConv,
        ret_regs: PRegSet,
    ) -> Self {
        Self::compute_inner(l, alloc, os, opt_level, is_cold, cc, ret_regs, None)
    }

    /// Computes a Windows ARM64 SEH parent or funclet frame layout: forces `force_used_objs`
    /// to be allocated even if only accessed by funclets, and caps frame alignment at 16 bytes
    /// (`realign == 0`) so every frame object has a fixed negative `x29`-relative offset.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_seh(
        l: &Lowered,
        alloc: &AllocOutput,
        os: Os,
        opt_level: wz_target::OptLevel,
        is_cold: bool,
        cc: CallingConv,
        ret_regs: PRegSet,
        force_used_objs: &[bool],
    ) -> Self {
        Self::compute_inner(
            l,
            alloc,
            os,
            opt_level,
            is_cold,
            cc,
            ret_regs,
            Some(force_used_objs),
        )
    }

    /// Returns the fixed signed byte offset of frame object `obj` relative to `x29` (FP)
    /// for a classic framed Windows ARM64 function with `realign == 0`.
    #[inline]
    pub fn fp_offset(&self, obj: usize) -> i64 {
        (self.obj_offsets[obj] as i64) - (self.locals_size as i64) - i64::from(self.csr_size)
    }

    /// Returns a contiguous `[sp + start .. sp + end)` byte range of the local stack frame
    /// that is provably non-address-taken (register-allocator spill slots plus any contiguous
    /// non-escaping directly-accessed frame objects immediately above `spill_base`).
    ///
    /// Accesses inside this range cannot alias general-pointer (`rn != sp/x17/x29`) loads or
    /// stores, allowing post-emit windowed `ldp`/`stp` pairing across them.
    pub fn no_alias_sp_range(&self, l: &Lowered, alloc: &AllocOutput) -> std::ops::Range<u64> {
        if l.is_naked || l.has_inline_asm {
            return 0..0;
        }
        let start = self.spill_base;
        let spill_end = start.saturating_add(u64::from(alloc.spill_slots.frame_size));
        if l.frame_objs.is_empty() || (self.os == Os::Windows && !l.landing_pads.is_empty()) {
            return start..spill_end;
        }
        let mut used = vec![false; l.frame_objs.len()];
        let mut addr_taken = vec![false; l.frame_objs.len()];
        for vi in &l.vcode.insts {
            match vi.kind {
                MKind::FrameAddr { obj, .. } => {
                    if let Some(u) = used.get_mut(obj as usize) {
                        *u = true;
                    }
                    if let Some(a) = addr_taken.get_mut(obj as usize) {
                        *a = true;
                    }
                }
                MKind::Mem {
                    base: MBase::Frame(obj),
                    volatile,
                    ..
                } => {
                    if let Some(u) = used.get_mut(obj as usize) {
                        *u = true;
                    }
                    if volatile
                        && let Some(a) = addr_taken.get_mut(obj as usize)
                    {
                        *a = true;
                    }
                }
                _ => {}
            }
        }
        for &(obj, _) in &l.vcode.remat_tables.frame {
            if let Some(u) = used.get_mut(obj as usize) {
                *u = true;
            }
            if let Some(a) = addr_taken.get_mut(obj as usize) {
                *a = true;
            }
        }
        if let Some(crate::vcode::VariadicInfo::LinuxAapcs64 { save_obj, .. }) = l.vcode.variadic
            && let Some(u) = used.get_mut(save_obj as usize)
        {
            *u = true;
            addr_taken[save_obj as usize] = true;
        }
        let mut min_escaped_off = self.locals_size;
        for idx in 0..l.frame_objs.len() {
            if used[idx] && !l.frame_objs[idx].scalable && addr_taken[idx] {
                min_escaped_off = min_escaped_off.min(self.obj_offsets[idx]);
            }
        }
        let end = if min_escaped_off < spill_end {
            spill_end
        } else {
            min_escaped_off.min(self.locals_size)
        };
        start..end
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_inner(
        l: &Lowered,
        alloc: &AllocOutput,
        os: Os,
        opt_level: wz_target::OptLevel,
        is_cold: bool,
        cc: CallingConv,
        ret_regs: PRegSet,
        force_used_objs: Option<&[bool]>,
    ) -> Self {
        if l.is_naked {
            return FrameLayout {
                os,
                gpr_pairs: Vec::new(),
                gpr_single: None,
                fpr_pairs: Vec::new(),
                qpr_pairs: Vec::new(),
                qpr_single: None,
                csr_size: 0,
                obj_offsets: vec![0; l.frame_objs.len()],
                obj_is_scalable: vec![false; l.frame_objs.len()],
                spill_base: 0,
                locals_size: 0,
                realign: 0,
                frameless: true,
                has_inline_asm: l.has_inline_asm,
                shrink_wrap: None,
                win_varargs_home_size: 0,
                sve: crate::emit_sve::SveFrameLayout::default(),
            };
        }

        // Only allocate frame space for frame objects actually referenced by the lowered
        // VCode (IR stack slots promoted away by mem2reg leave zero references and need no space).
        let mut obj_used = vec![false; l.frame_objs.len()];
        let mut obj_addr_taken = vec![l.has_inline_asm; l.frame_objs.len()];
        let mut obj_mem_weight = vec![0u32; l.frame_objs.len()];
        for vi in &l.vcode.insts {
            match vi.kind {
                MKind::FrameAddr { obj, .. } => {
                    if let Some(u) = obj_used.get_mut(obj as usize) {
                        *u = true;
                    }
                    if let Some(a) = obj_addr_taken.get_mut(obj as usize) {
                        *a = true;
                    }
                }
                MKind::Mem {
                    base: MBase::Frame(obj),
                    volatile,
                    ..
                } => {
                    if let Some(u) = obj_used.get_mut(obj as usize) {
                        *u = true;
                    }
                    if volatile
                        && let Some(a) = obj_addr_taken.get_mut(obj as usize)
                    {
                        *a = true;
                    }
                }
                _ => {}
            }
        }
        for blk in &l.vcode.blocks {
            let weight: u32 = if blk.cold {
                0
            } else if blk.loop_depth > 0 {
                16
            } else {
                1
            };
            if weight == 0 {
                continue;
            }
            let start = (blk.start as usize).min(l.vcode.insts.len());
            let end = (blk.end as usize).min(l.vcode.insts.len());
            for vi in &l.vcode.insts[start..end] {
                if let MKind::Mem {
                    base: MBase::Frame(obj),
                    ..
                } = vi.kind
                    && let Some(w) = obj_mem_weight.get_mut(obj as usize)
                {
                    *w = w.saturating_add(weight);
                }
            }
        }
        for &(obj, _) in &l.vcode.remat_tables.frame {
            if let Some(u) = obj_used.get_mut(obj as usize) {
                *u = true;
            }
            if let Some(a) = obj_addr_taken.get_mut(obj as usize) {
                *a = true;
            }
        }
        if let Some(crate::vcode::VariadicInfo::LinuxAapcs64 { save_obj, .. }) = l.vcode.variadic
            && let Some(u) = obj_used.get_mut(save_obj as usize)
        {
            *u = true;
            obj_addr_taken[save_obj as usize] = true;
        }
        let win_varargs_home_size = if matches!(
            l.vcode.variadic,
            Some(crate::vcode::VariadicInfo::WindowsArm64 { .. })
        ) {
            64
        } else {
            0
        };
        if let Some(extra) = force_used_objs {
            for ((dst, escaped), &src) in obj_used
                .iter_mut()
                .zip(obj_addr_taken.iter_mut())
                .zip(extra.iter())
            {
                *dst |= src;
                *escaped |= src;
            }
        }

        let no_realign = force_used_objs.is_some();
        let mut off = u64::from(l.out_args).next_multiple_of(16);
        let mut max_align = 16u32;
        let sa = if no_realign {
            16
        } else {
            alloc.spill_slots.max_align.max(16)
        };
        max_align = max_align.max(sa);
        // Place register-allocator spill slots at the lowest `sp` offsets (right above
        // outgoing stack arguments) so spill bursts stay inside ARM64's 504-byte `ldp`/`stp`
        // signed imm7 range even when the function has large stack buffers.
        let spill_base = if alloc.spill_slots.frame_size > 0 {
            off = off.next_multiple_of(u64::from(sa));
            let base = off;
            off = off.saturating_add(u64::from(alloc.spill_slots.frame_size));
            base
        } else {
            off
        };
        let mut obj_offsets = vec![0u64; l.frame_objs.len()];
        let obj_is_scalable: Vec<bool> = l.frame_objs.iter().map(|o| o.scalable).collect();
        let mut scalable_slot_vl_units = 0u32;
        let mut used_indices: Vec<usize> = obj_used
            .iter()
            .enumerate()
            .filter_map(|(idx, &used)| (used && !l.frame_objs[idx].scalable).then_some(idx))
            .collect();
        let eff_align = |idx: usize| -> u32 {
            let o = &l.frame_objs[idx];
            let a = if o.size >= 16 {
                o.align.max(16)
            } else {
                o.align.max(1)
            };
            if no_realign { a.min(16) } else { a }
        };
        // Keep non-escaping directly `sp`-accessed small/medium objects immediately above
        // `spill_base` so `no_alias_sp_range()` covers both spills and non-escaping locals,
        // while keeping descending-alignment packing inside each tier.
        let obj_tier = |idx: usize| -> u8 {
            let sz = l.frame_objs[idx].size;
            let w = obj_mem_weight[idx];
            let escaped = obj_addr_taken[idx];
            if !escaped && w >= 16 && sz <= 128 {
                0
            } else if !escaped && w > 0 && sz <= 128 {
                1
            } else if w >= 16 && sz <= 128 {
                2
            } else if w > 0 && sz <= 128 {
                3
            } else if w == 0 && sz <= 64 {
                4
            } else if w > 0 {
                5
            } else {
                6
            }
        };
        used_indices.sort_unstable_by_key(|&idx| {
            let tier = obj_tier(idx);
            let size_order = if tier >= 5 { l.frame_objs[idx].size } else { 0 };
            (tier, size_order, Reverse(eff_align(idx)), idx)
        });
        for idx in used_indices {
            let o = &l.frame_objs[idx];
            let a = eff_align(idx);
            max_align = max_align.max(a);
            off = off.next_multiple_of(u64::from(a));
            obj_offsets[idx] = off;
            off = off.saturating_add(u64::from(o.size));
        }
        let mut scalable_used: Vec<(usize, u32)> = Vec::new();
        for (idx, o) in l.frame_objs.iter().enumerate() {
            if obj_used[idx] && o.scalable {
                let vl_units = o.size.div_ceil(16).max(1);
                scalable_used.push((idx, vl_units));
                scalable_slot_vl_units = scalable_slot_vl_units.saturating_add(vl_units);
            }
        }
        let sve = crate::emit_sve::SveFrameLayout::compute_with_slots(alloc, scalable_slot_vl_units);
        let mut slot_vl_cursor = sve.scalable_slot_base_vl();
        for (idx, vl_units) in scalable_used {
            obj_offsets[idx] = u64::from(slot_vl_cursor);
            slot_vl_cursor = slot_vl_cursor.saturating_add(vl_units);
        }
        let locals_size = off.next_multiple_of(16);
        let realign = if max_align > 16 { max_align } else { 0 };

        let abi_cs = callee_saved_reg_set_for_cc(cc);
        let mut cs = alloc.clobbered_callee_saved;
        let is_extended_cc = matches!(
            cc,
            CallingConv::PreserveMost | CallingConv::Cold | CallingConv::PreserveAll
        );
        if is_extended_cc {
            for op in &l.vcode.ops {
                if let Operand::CallClobberSet(mask) = *op {
                    cs = cs.union(mask.intersection(abi_cs));
                }
            }
            if abi_cs.contains(pv(31))
                && (l.has_calls
                    || l.has_inline_asm
                    || l.vcode
                        .classes
                        .iter()
                        .any(|c| matches!(c, RegClass::Vec128)))
            {
                cs.insert(pv(31));
            }
            if locals_size.saturating_add(u64::from(realign)) >= PROBE_THRESHOLD {
                if os == Os::MacOs && abi_cs.contains(px(9)) {
                    cs.insert(px(9));
                } else if os == Os::Windows && abi_cs.contains(px(15)) {
                    cs.insert(px(15));
                }
            }
            for p in ret_regs.iter() {
                cs.remove(p);
            }
        }

        let mut gpr_pairs: Vec<(u8, u8)> = CSR_GPR_PAIRS
            .iter()
            .copied()
            .filter(|&(a, b)| cs.contains(px(a)) || cs.contains(px(b)))
            .collect();
        let mut gpr_single = None;
        if is_extended_cc {
            let extra: Vec<u8> = (9..=15u8)
                .filter(|&r| abi_cs.contains(px(r)) && cs.contains(px(r)))
                .collect();
            let (chunks, rem) = extra.as_chunks::<2>();
            gpr_single = rem.first().copied();
            for &[a, b] in chunks {
                gpr_pairs.push((a, b));
            }
        }

        let (fpr_pairs, qpr_pairs, qpr_single) = if callee_saved_vregs_are_128bit(cc) {
            let saved_q: Vec<u8> = callee_saved_vregs_for_cc(cc)
                .iter()
                .copied()
                .filter(|&v| cs.contains(pv(v)))
                .collect();
            let (chunks, rem) = saved_q.as_chunks::<2>();
            let single = rem.first().copied();
            let mut pairs = Vec::with_capacity(chunks.len());
            for &[a, b] in chunks {
                pairs.push((a, b));
            }
            (Vec::new(), pairs, single)
        } else {
            let pairs = CSR_FPR_PAIRS
                .iter()
                .copied()
                .filter(|&(a, b)| cs.contains(pv(a)) || cs.contains(pv(b)))
                .collect();
            (pairs, Vec::new(), None)
        };

        let csr_size = (16 * gpr_pairs.len()
            + 16 * usize::from(gpr_single.is_some())
            + 16 * fpr_pairs.len()
            + 32 * qpr_pairs.len()
            + 16 * usize::from(qpr_single.is_some())) as u32;

        let frameless = !l.has_calls
            && !l.has_inline_asm
            && !l.force_fp
            && l.landing_pads.is_empty()
            && gpr_pairs.is_empty()
            && gpr_single.is_none()
            && fpr_pairs.is_empty()
            && qpr_pairs.is_empty()
            && qpr_single.is_none()
            && sve.is_empty()
            && realign == 0
            && locals_size <= FRAMELESS_MAX_LOCALS;

        let mut layout = FrameLayout {
            os,
            gpr_pairs,
            gpr_single,
            fpr_pairs,
            qpr_pairs,
            qpr_single,
            csr_size,
            obj_offsets,
            obj_is_scalable,
            spill_base,
            locals_size,
            realign,
            frameless,
            has_inline_asm: l.has_inline_asm,
            shrink_wrap: None,
            win_varargs_home_size,
            sve,
        };

        if !matches!(opt_level, wz_target::OptLevel::None | wz_target::OptLevel::Less)
            && !is_cold
            && !is_extended_cc
            && !layout.frameless
            && layout.sve.is_empty()
            && (layout.csr_size >= 32
                || (opt_level == wz_target::OptLevel::Aggressive
                    && (layout.csr_size <= 16 || guard::short_guard(l))))
            && os != Os::Windows
            && !l.force_fp
            && layout.realign == 0
            && !layout.needs_probe()
            && l.landing_pads.is_empty()
        {
            layout.shrink_wrap = compute_shrink_wrap(&l.vcode, alloc);
        }

        layout
    }

    /// Returns `true` when this layout saves non-standard CSRs (`x9..=x15`, odd single GPR,
    /// or 128-bit `q` registers) outside Apple compact-unwind / parallel-frame encodings.
    pub fn has_extra_csrs(&self) -> bool {
        self.gpr_single.is_some()
            || !self.qpr_pairs.is_empty()
            || self.qpr_single.is_some()
            || self.gpr_pairs.iter().any(|&(lo, hi)| lo < 19 || hi != lo + 1)
    }

    /// Total frame size below the caller's `sp` (frame record + saves + locals).
    pub fn total_size(&self) -> u64 {
        if self.frameless {
            self.locals_size
        } else {
            16 + u64::from(self.csr_size) + self.locals_size + u64::from(self.realign)
        }
    }

    /// Whether the prologue probes the stack before allocating locals
    /// (`___chkstk_darwin` on Darwin, `__chkstk` on Windows ARM64, and an inline
    /// 4 KiB page-touch loop on Linux ELF64).
    pub fn needs_probe(&self) -> bool {
        !self.frameless
            && self.locals_size.saturating_add(u64::from(self.realign)) >= PROBE_THRESHOLD
    }

    /// Whether the epilogue can safely omit `mov sp, x29` on non-Windows targets
    /// (requires no locals, no callee-saved pushes, and no dynamic realignment so
    /// `sp == x29` already holds whenever the function body has no inline asm).
    pub fn can_elide_epilogue_mov_sp_fp(&self) -> bool {
        self.os != Os::Windows
            && !self.frameless
            && self.sve.is_empty()
            && self.csr_size == 0
            && self.locals_size == 0
            && self.realign == 0
    }

    /// Whether the epilogue can pop a single callee-saved pair directly with `[sp], #16`
    /// and omit `mov sp, x29` on non-Windows targets (requires `csr_size == 16`, no locals,
    /// and no dynamic realignment). Larger CSR sets (`csr_size >= 32`) use parallel
    /// `[x29, #-off]` restores plus a single `add sp` to avoid chaining 3+ dependent
    /// post-indexed `sp` updates before `ret`.
    pub fn can_pop_csr_via_sp_post_index(&self) -> bool {
        self.os != Os::Windows
            && !self.frameless
            && self.sve.is_empty()
            && !self.has_extra_csrs()
            && self.csr_size > 0
            && self.csr_size <= 16
            && self.locals_size == 0
            && self.realign == 0
    }

    /// Whether a unified non-Windows epilogue can restore `x29`/`x30` directly from
    /// `[sp, #(locals_size + csr_size)]` and tear down the frame with
    /// `add sp, sp, #(16 + locals_size + csr_size)` instead of `mov sp, x29`
    /// (requires `realign == 0`, `!needs_probe()`, and `locals_size + csr_size <= 496`
    /// so `sp` stays fixed at `x29 - csr_size - locals_size` with no inline asm).
    pub fn can_restore_fp_via_sp_offset(&self) -> bool {
        self.os != Os::Windows
            && !self.frameless
            && self.sve.is_empty()
            && !self.has_extra_csrs()
            && self.realign == 0
            && !self.needs_probe()
            && (self.locals_size > 0 || self.csr_size > 0)
            && self.locals_size.is_multiple_of(8)
            && self.csr_size.is_multiple_of(8)
            && self.locals_size.saturating_add(u64::from(self.csr_size)) <= 496
    }
}

fn compute_shrink_wrap(vc: &VCode, alloc: &AllocOutput) -> Option<ShrinkWrapPlan> {
    if vc.blocks.len() < 3 {
        return None;
    }
    let entry = &vc.blocks[0];
    if entry.succs.len() != 2 || entry.succs[0] == entry.succs[1] {
        return None;
    }
    if !block_is_shrink_wrap_clean(vc, alloc, 0) {
        return None;
    }
    let s0 = entry.succs[0].0;
    let s1 = entry.succs[1].0;
    for (ret_bb, slow_bb) in [(s0, s1), (s1, s0)] {
        if !(slow_bb == 1 || (ret_bb == 1 && slow_bb == 2)) {
            continue;
        }
        let rb = &vc.blocks[ret_bb as usize];
        let sb = &vc.blocks[slow_bb as usize];
        if rb.preds != [Block(0)] || !rb.succs.is_empty() || rb.end <= rb.start {
            continue;
        }
        if !matches!(vc.insts[rb.end as usize - 1].kind, MKind::Ret) {
            continue;
        }
        if sb.preds != [Block(0)] || sb.loop_depth != 0 {
            continue;
        }
        if !block_is_shrink_wrap_clean(vc, alloc, ret_bb) {
            continue;
        }
        return Some(ShrinkWrapPlan { ret_bb, slow_bb });
    }
    None
}

fn block_is_shrink_wrap_clean(vc: &VCode, alloc: &AllocOutput, mb: MBlock) -> bool {
    let blk = &vc.blocks[mb as usize];
    if !blk.phis.is_empty() {
        return false;
    }
    for i in blk.start..blk.end {
        let inst = Inst(i);
        let vi = &vc.insts[i as usize];
        if vi.is_call {
            return false;
        }
        match vi.kind {
            MKind::InlineAsm(_)
            | MKind::InlineAsmBr(_)
            | MKind::Sve(_)
            | MKind::TailCall { .. }
            | MKind::FrameAddr { .. }
            | MKind::Mem {
                base: MBase::Frame(_) | MBase::OutArg | MBase::InArg,
                ..
            } => return false,
            _ => {}
        }
        if alloc.inst_allocs(inst).iter().any(|&p| is_callee_saved(p)) {
            return false;
        }
        for pt in [InstPoint::use_pt(inst), InstPoint::def_pt(inst)] {
            for pe in alloc.edits_at(pt) {
                match pe.edit {
                    Edit::Move { from, to, .. } => {
                        if is_callee_saved(from) || is_callee_saved(to) {
                            return false;
                        }
                    }
                    Edit::Remat { kind, dst, .. } => {
                        if matches!(kind, RematKind::StackSlotAddr(_)) || is_callee_saved(dst) {
                            return false;
                        }
                    }
                    Edit::Spill { .. } | Edit::Reload { .. } => return false,
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isel::Lowered;
    use crate::regs::px;
    use crate::vcode::{MKind, OpList, VBlock, VCode, VInst};
    use wz_regalloc::{AllocOutput, Block, PRegSet};

    fn make_two_succ_lowered() -> Lowered {
        let mut vc = VCode::default();
        vc.blocks.push(VBlock {
            start: 0,
            end: 1,
            succs: vec![Block(1), Block(2)],
            preds: vec![],
            ..VBlock::default()
        });
        vc.blocks.push(VBlock {
            start: 1,
            end: 2,
            succs: vec![],
            preds: vec![Block(0)],
            ..VBlock::default()
        });
        vc.blocks.push(VBlock {
            start: 2,
            end: 3,
            succs: vec![],
            preds: vec![Block(0)],
            ..VBlock::default()
        });
        vc.insts.push(VInst {
            kind: MKind::BrFlags {
                cond: crate::enc::Cond::Eq,
                taken: 1,
                not_taken: 2,
            },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        let _ = OpList::default();
        Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: true,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        }
    }

    #[test]
    fn shrink_wrap_requires_four_csrs_and_non_cold() {
        let lowered = make_two_succ_lowered();
        let mut small_cs = PRegSet::empty();
        small_cs.insert(px(19)); // 1 GPR pair => csr_size == 16 (< 32)
        let alloc_small = AllocOutput {
            clobbered_callee_saved: small_cs,
            inst_op_start: vec![0, 0, 0, 0],
            ..AllocOutput::default()
        };
        let layout_small = FrameLayout::compute_with_opt_and_cold(
            &lowered,
            &alloc_small,
            Os::MacOs,
            wz_target::OptLevel::Default,
            false,
        );
        assert_eq!(layout_small.csr_size, 16);
        assert!(layout_small.shrink_wrap.is_none(), "csr_size < 32 must not shrink-wrap");

        let mut big_cs = PRegSet::empty();
        big_cs.insert(px(19));
        big_cs.insert(px(21)); // 2 GPR pairs => csr_size == 32
        let alloc_big = AllocOutput {
            clobbered_callee_saved: big_cs,
            inst_op_start: vec![0, 0, 0, 0],
            ..AllocOutput::default()
        };
        let layout_big = FrameLayout::compute_with_opt_and_cold(
            &lowered,
            &alloc_big,
            Os::MacOs,
            wz_target::OptLevel::Default,
            false,
        );
        assert_eq!(layout_big.csr_size, 32);
        assert!(layout_big.shrink_wrap.is_some(), "csr_size >= 32 non-cold should shrink-wrap");

        let layout_cold = FrameLayout::compute_with_opt_and_cold(
            &lowered,
            &alloc_big,
            Os::MacOs,
            wz_target::OptLevel::Default,
            true,
        );
        assert!(layout_cold.shrink_wrap.is_none(), "cold functions must not shrink-wrap");
    }

    #[test]
    fn shrink_wrap_cfa_tracks_fp_restore_at_each_exit() {
        use crate::emit::emit_function_with_opt;
        use crate::isel::ModuleInfo;
        use wz_obj::CfiOp;
        use wz_target::{OptLevel, TargetSpec};

        let module = wz_ir::Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&module, &ctx);
        let mut l = make_two_succ_lowered();
        let vc = &mut l.vcode;
        vc.blocks[2].succs = vec![Block(3), Block(4)];
        vc.insts[2].kind = MKind::BrFlags {
            cond: crate::enc::Cond::Lt,
            taken: 3,
            not_taken: 4,
        };
        for start in [3, 4] {
            vc.blocks.push(VBlock {
                start,
                end: start + 1,
                preds: vec![Block(2)],
                ..VBlock::default()
            });
            vc.insts.push(vc.insts[1].clone());
        }

        for (two_pairs, inline_asm) in [(true, false), (true, true), (false, false)] {
            l.has_inline_asm = inline_asm;
            let mut cs = PRegSet::empty();
            cs.insert(px(19));
            if two_pairs {
                cs.insert(px(21));
            }
            let alloc = AllocOutput {
                clobbered_callee_saved: cs,
                inst_op_start: vec![0; 6],
                block_entry_start: vec![0; l.vcode.blocks.len() + 1],
                ..AllocOutput::default()
            };
            let opt = OptLevel::Aggressive;
            let mut layout = FrameLayout::compute_with_opt(&l, &alloc, Os::MacOs, opt);
            if !two_pairs {
                // Exercise the short-guard pop independently of guard recognition.
                layout.shrink_wrap = compute_shrink_wrap(&l.vcode, &alloc);
            }
            let out = emit_function_with_opt(&mi, &l, &alloc, &layout, false, 0, opt).unwrap();
            let sw = out.shrink_wrap_offsets.unwrap();
            assert_eq!(sw.slow_epilog_ranges.len(), 2);
            let words = out.asm.code.as_chunks::<4>().0;
            let mut rows = Vec::new();
            let mut cfa = (31, 0);
            let mut saved = cfa;
            for op in crate::unwind::shrink_wrap_cfi(&layout, &sw) {
                match op {
                    CfiOp::AdvanceLoc(n) => rows.extend(std::iter::repeat_n(cfa, (n / 4) as usize)),
                    CfiOp::DefCfa { reg, offset } => cfa = (reg, offset),
                    CfiOp::DefCfaOffset(offset) => cfa.1 = offset,
                    CfiOp::DefCfaRegister(reg) => cfa.0 = reg,
                    CfiOp::RememberState => saved = cfa,
                    CfiOp::RestoreState => cfa = saved,
                    _ => {}
                }
            }
            assert_eq!(rows[sw.ret_bb_range.0 as usize / 4], (31, 0));
            for (_, end) in sw.slow_epilog_ranges {
                let ret = end as usize / 4 - 1;
                assert_eq!(u32::from_le_bytes(words[ret]), 0xd65f_03c0);
                assert_eq!(rows[ret], (31, 0));
                assert_eq!(rows[ret - 2], (29, 16));
                if two_pairs && !inline_asm {
                    // ldp x29, x30, [sp, #32] / add sp, sp, #48
                    assert_eq!(u32::from_le_bytes(words[ret - 2]), 0xa942_7bfd);
                    assert_eq!(u32::from_le_bytes(words[ret - 1]), 0x9100_c3ff);
                    assert_eq!(rows[ret - 1], (31, 48));
                } else {
                    // ldp x29, x30, [sp], #16 still has the current FP on entry.
                    assert_eq!(u32::from_le_bytes(words[ret - 1]), 0xa8c1_7bfd);
                    assert_eq!(rows[ret - 1], (29, 16));
                }
            }
        }
    }

    #[test]
    fn frame_objs_sorted_by_descending_alignment_shrinks_locals() {
        use crate::isel::FrameObj;

        let mut vc = VCode::default();
        // Reference objects 0 (u8), 1 (u64), 2 (u16), 3 (u128); leave object 4 (u64) unused.
        for obj in 0u32..4 {
            vc.insts.push(VInst {
                kind: MKind::FrameAddr { obj, addend: 0 },
                ops_start: 0,
                ops_len: 0,
                is_call: false,
                move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
                ir_inst: None,
            });
        }
        vc.blocks.push(VBlock {
            start: 0,
            end: 4,
            ..VBlock::default()
        });
        let lowered = Lowered {
            vcode: vc,
            frame_objs: vec![
                FrameObj { size: 1, align: 1, scalable: false },
                FrameObj { size: 8, align: 8, scalable: false },
                FrameObj { size: 2, align: 2, scalable: false },
                FrameObj { size: 16, align: 16, scalable: false },
                FrameObj { size: 8, align: 8, scalable: false }, // unused
            ],
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let alloc = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0, 0],
            ..AllocOutput::default()
        };
        let layout = FrameLayout::compute(&lowered, &alloc, Os::MacOs);
        // Sorted descending alignment: obj3@0 (16B), obj1@16 (8B), obj2@24 (2B), obj0@26 (1B).
        assert_eq!(layout.obj_offsets, vec![26, 16, 24, 0, 0]);
        assert_eq!(layout.locals_size, 32, "descending-align packing must fit in 32B (vs 48B raw)");
    }

    #[test]
    fn multi_csr_zero_local_epilogue_uses_parallel_restore_and_aligns_16b_buffers() {
        use crate::isel::FrameObj;

        let mut vc = VCode::default();
        vc.insts.push(VInst {
            kind: MKind::FrameAddr { obj: 0, addend: 0 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(VInst {
            kind: MKind::FrameAddr { obj: 1, addend: 0 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(VBlock {
            start: 0,
            end: 2,
            ..VBlock::default()
        });
        let lowered_buf = Lowered {
            vcode: vc,
            frame_objs: vec![
                FrameObj { size: 8, align: 8, scalable: false },
                FrameObj { size: 24, align: 1, scalable: false }, // e.g. zmij::Buffer
            ],
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: true,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let alloc_empty = AllocOutput {
            inst_op_start: vec![0, 0, 0],
            ..AllocOutput::default()
        };
        let layout_buf = FrameLayout::compute(&lowered_buf, &alloc_empty, Os::MacOs);
        assert_eq!(layout_buf.obj_offsets[1] % 16, 0, "24B buffer must be 16-byte aligned");

        let lowered_zero_locals = Lowered {
            vcode: VCode::default(),
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: true,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let mut one_pair = PRegSet::empty();
        one_pair.insert(px(19));
        let layout_one = FrameLayout::compute(
            &lowered_zero_locals,
            &AllocOutput { clobbered_callee_saved: one_pair, ..AllocOutput::default() },
            Os::MacOs,
        );
        assert!(layout_one.can_pop_csr_via_sp_post_index());

        let mut two_pairs = one_pair;
        two_pairs.insert(px(21));
        let layout_two = FrameLayout::compute(
            &lowered_zero_locals,
            &AllocOutput { clobbered_callee_saved: two_pairs, ..AllocOutput::default() },
            Os::MacOs,
        );
        assert!(!layout_two.can_pop_csr_via_sp_post_index());
        assert!(layout_two.can_restore_fp_via_sp_offset());
    }

    #[test]
    fn aggressive_shrink_wraps_zero_csr_with_slow_locals_and_emits_valid_cfi() {
        use crate::emit::emit_function_with_opt;
        use crate::isel::{FrameObj, ModuleInfo};
        use wz_obj::CfiOp;
        use wz_target::{OptLevel, TargetSpec};

        let module = wz_ir::Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&module, &ctx);
        let mut l = make_two_succ_lowered();
        l.frame_objs.push(FrameObj {
            size: 16,
            align: 8,
            scalable: false,
        });
        // Reference frame object ONLY in `slow_bb` (block 2); `entry` and `ret_bb` stay frameless.
        l.vcode.insts.insert(
            2,
            VInst {
                kind: MKind::FrameAddr { obj: 0, addend: 0 },
                ops_start: 0,
                ops_len: 0,
                is_call: false,
                move_dst: VInst::NO_MOVE,
                move_src: VInst::NO_MOVE,
                ir_inst: None,
            },
        );
        l.vcode.blocks[2].end = 4;

        let alloc = AllocOutput {
            clobbered_callee_saved: PRegSet::empty(),
            inst_op_start: vec![0, 0, 0, 1, 1],
            allocs: vec![px(0)],
            block_entry_start: vec![0; l.vcode.blocks.len() + 1],
            ..AllocOutput::default()
        };
        let layout_def = FrameLayout::compute_with_opt(&l, &alloc, Os::MacOs, OptLevel::Default);
        assert!(layout_def.shrink_wrap.is_none());

        let layout = FrameLayout::compute_with_opt(&l, &alloc, Os::MacOs, OptLevel::Aggressive);
        assert_eq!(layout.csr_size, 0);
        assert_eq!(layout.locals_size, 16);
        assert_eq!(
            layout.shrink_wrap,
            Some(ShrinkWrapPlan {
                ret_bb: 1,
                slow_bb: 2,
            })
        );

        let out = emit_function_with_opt(&mi, &l, &alloc, &layout, false, 0, OptLevel::Aggressive)
            .unwrap();
        let sw = out.shrink_wrap_offsets.expect("shrink wrap offsets");
        assert!(sw.slow_prolog_offset > 0);
        let cfi = crate::unwind::shrink_wrap_cfi(&layout, &sw);
        assert!(cfi.iter().any(|op| matches!(op, CfiOp::DefCfaOffset(32))));
    }

    #[test]
    fn spills_and_hot_direct_objects_sit_below_large_buffers() {
        use crate::enc::LdStOp;
        use crate::isel::FrameObj;
        use crate::vcode::MemOp;
        use wz_regalloc::{SpillSlotDesc, SpillSlotTable};

        let mut vc = VCode::default();
        // Block 0 (entry, depth 0): address of a 1024-byte buffer (obj 0) + direct load of obj 1.
        vc.insts.push(VInst {
            kind: MKind::FrameAddr { obj: 0, addend: 0 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(VInst {
            kind: MKind::Mem {
                load: true,
                op: MemOp::Int(LdStOp::LdrX),
                base: MBase::Frame(1),
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        // Block 1 (hot loop, depth 1): direct load of obj 2 (32B struct).
        vc.insts.push(VInst {
            kind: MKind::Mem {
                load: true,
                op: MemOp::Int(LdStOp::LdrX),
                base: MBase::Frame(2),
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(VBlock {
            start: 0,
            end: 2,
            loop_depth: 0,
            ..VBlock::default()
        });
        vc.blocks.push(VBlock {
            start: 2,
            end: 3,
            loop_depth: 1,
            ..VBlock::default()
        });

        let lowered = Lowered {
            vcode: vc,
            frame_objs: vec![
                FrameObj { size: 1024, align: 16, scalable: false }, // obj 0: large addr-only buffer
                FrameObj { size: 64, align: 16, scalable: false },   // obj 1: non-loop direct mem
                FrameObj { size: 32, align: 16, scalable: false },   // obj 2: hot-loop direct mem
            ],
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: true,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let alloc = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0],
            spill_slots: SpillSlotTable {
                slots: vec![
                    SpillSlotDesc {
                        offset: 0,
                        size: 8,
                        align: 8,
                        class: RegClass::Gpr64,
                        is_scalable: false,
                    },
                    SpillSlotDesc {
                        offset: 8,
                        size: 8,
                        align: 8,
                        class: RegClass::Gpr64,
                        is_scalable: false,
                    },
                ],
                frame_size: 16,
                max_align: 8,
                scalable_z_units: 0,
                scalable_p_units: 0,
            },
            ..AllocOutput::default()
        };

        let layout = FrameLayout::compute(&lowered, &alloc, Os::MacOs);
        assert_eq!(layout.spill_base, 0, "spills must start at sp+0");
        assert_eq!(layout.obj_offsets[2], 16, "hot-loop direct object must follow spills");
        assert_eq!(layout.obj_offsets[1], 48, "non-loop direct object must follow hot-loop object");
        assert_eq!(layout.obj_offsets[0], 112, "1024B addr-only buffer must sit last");
        assert!(layout.obj_offsets[2] <= 504 && layout.obj_offsets[1] <= 504);
        assert_eq!(layout.locals_size, 1136);
        assert_eq!(
            layout.no_alias_sp_range(&lowered, &alloc),
            0..112,
            "no_alias_sp_range must cover spills (0..16) + non-escaping locals (16..112) and stop before addr-taken obj 0 (112)"
        );
    }
}
