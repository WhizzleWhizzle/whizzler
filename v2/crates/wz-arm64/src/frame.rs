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
//!        │ spill area                    │  sp + spill_base
//!        │ frame objects (IR slots,      │  sp + obj_offsets[i]
//!        │   byval / helper temporaries) │
//!        │ outgoing stack arguments      │  sp + 0
//!  low   └──────────────────────────────┘  <- sp (16-byte aligned)
//! ```
//!
//! Frames of `>= 4096` bytes call `___chkstk_darwin` (size in `x9`) before
//! moving `sp`. Objects aligned beyond 16 bytes realign `sp` downward; the
//! epilogue always restores `sp` from `x29`.

use std::cmp::Reverse;

use wz_regalloc::{AllocOutput, Block, Edit, Inst, InstPoint, RematKind};
use wz_target::Os;

use crate::isel::Lowered;
use crate::regs::{CSR_FPR_PAIRS, CSR_GPR_PAIRS, is_callee_saved, pv, px};
use crate::vcode::{MBase, MBlock, MKind, VCode};

/// Threshold at which the prologue probes the stack (Darwin / Windows).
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
    /// Saved FP pairs `(lo, hi)` (e.g. `(8, 9)`), in compact-unwind order.
    pub fpr_pairs: Vec<(u8, u8)>,
    /// Bytes of callee-saved registers below `x29`.
    pub csr_size: u32,
    /// `sp`-relative offset of every frame object.
    pub obj_offsets: Vec<u64>,
    /// `sp`-relative base of the spill area.
    pub spill_base: u64,
    /// `sp` decrement after the callee-saved pushes (16-byte multiple).
    pub locals_size: u64,
    /// Alignment beyond 16 that `sp` must be rounded down to (0 = none).
    pub realign: u32,
    /// Frameless leaf frame (omits `stp x29, x30` and `mov x29, sp`).
    pub frameless: bool,
    /// Callee-saved shrink-wrapping plan (`MachO` / `Elf` only).
    pub shrink_wrap: Option<ShrinkWrapPlan>,
}

impl Default for FrameLayout {
    fn default() -> Self {
        Self {
            os: Os::MacOs,
            gpr_pairs: Vec::new(),
            fpr_pairs: Vec::new(),
            csr_size: 0,
            obj_offsets: Vec::new(),
            spill_base: 0,
            locals_size: 0,
            realign: 0,
            frameless: false,
            shrink_wrap: None,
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
        if l.is_naked {
            return FrameLayout {
                os,
                gpr_pairs: Vec::new(),
                fpr_pairs: Vec::new(),
                csr_size: 0,
                obj_offsets: vec![0; l.frame_objs.len()],
                spill_base: 0,
                locals_size: 0,
                realign: 0,
                frameless: true,
                shrink_wrap: None,
            };
        }
        let cs = alloc.clobbered_callee_saved;
        let gpr_pairs: Vec<(u8, u8)> = CSR_GPR_PAIRS
            .iter()
            .copied()
            .filter(|&(a, b)| cs.contains(px(a)) || cs.contains(px(b)))
            .collect();
        let fpr_pairs: Vec<(u8, u8)> = CSR_FPR_PAIRS
            .iter()
            .copied()
            .filter(|&(a, b)| cs.contains(pv(a)) || cs.contains(pv(b)))
            .collect();
        let csr_size = 16 * (gpr_pairs.len() + fpr_pairs.len()) as u32;

        // Only allocate frame space for frame objects actually referenced by the lowered
        // VCode (IR stack slots promoted away by mem2reg leave zero references and need no space).
        let mut obj_used = vec![false; l.frame_objs.len()];
        for vi in &l.vcode.insts {
            match vi.kind {
                MKind::FrameAddr { obj, .. }
                | MKind::Mem {
                    base: MBase::Frame(obj),
                    ..
                } => {
                    if let Some(u) = obj_used.get_mut(obj as usize) {
                        *u = true;
                    }
                }
                _ => {}
            }
        }
        for &(obj, _) in &l.vcode.remat_tables.frame {
            if let Some(u) = obj_used.get_mut(obj as usize) {
                *u = true;
            }
        }

        let mut off = u64::from(l.out_args).next_multiple_of(16);
        let mut max_align = 16u32;
        let mut obj_offsets = vec![0u64; l.frame_objs.len()];
        let mut used_indices: Vec<usize> = obj_used
            .iter()
            .enumerate()
            .filter_map(|(idx, &used)| used.then_some(idx))
            .collect();
        let eff_align = |idx: usize| -> u32 {
            let o = &l.frame_objs[idx];
            if o.size >= 32 {
                o.align.max(16)
            } else {
                o.align.max(1)
            }
        };
        used_indices.sort_unstable_by_key(|&idx| (Reverse(eff_align(idx)), idx));
        for idx in used_indices {
            let o = &l.frame_objs[idx];
            let a = eff_align(idx);
            max_align = max_align.max(a);
            off = off.next_multiple_of(u64::from(a));
            obj_offsets[idx] = off;
            off = off.saturating_add(u64::from(o.size));
        }
        let sa = alloc.spill_slots.max_align.max(16);
        max_align = max_align.max(sa);
        let spill_base = off.next_multiple_of(u64::from(sa));
        let locals_size = spill_base
            .saturating_add(u64::from(alloc.spill_slots.frame_size))
            .next_multiple_of(16);
        let realign = if max_align > 16 { max_align } else { 0 };

        let frameless = !l.has_calls
            && !l.has_inline_asm
            && !l.force_fp
            && l.landing_pads.is_empty()
            && gpr_pairs.is_empty()
            && fpr_pairs.is_empty()
            && realign == 0
            && locals_size <= FRAMELESS_MAX_LOCALS;

        let mut layout = FrameLayout {
            os,
            gpr_pairs,
            fpr_pairs,
            csr_size,
            obj_offsets,
            spill_base,
            locals_size,
            realign,
            frameless,
            shrink_wrap: None,
        };

        if !matches!(opt_level, wz_target::OptLevel::None | wz_target::OptLevel::Less)
            && !is_cold
            && !layout.frameless
            && layout.csr_size >= 32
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

    /// Total frame size below the caller's `sp` (frame record + saves + locals).
    pub fn total_size(&self) -> u64 {
        if self.frameless {
            self.locals_size
        } else {
            16 + u64::from(self.csr_size) + self.locals_size + u64::from(self.realign)
        }
    }

    /// Whether the prologue calls the platform stack-probe helper (`___chkstk_darwin` on Darwin,
    /// `__chkstk` on Windows ARM64; Linux does not require explicit stack probing).
    pub fn needs_probe(&self) -> bool {
        !self.frameless
            && self.os != Os::Linux
            && self.locals_size.saturating_add(u64::from(self.realign)) >= PROBE_THRESHOLD
    }

    /// Whether the epilogue can safely omit `mov sp, x29` on non-Windows targets
    /// (requires no locals, no callee-saved pushes, and no dynamic realignment so
    /// `sp == x29` already holds whenever the function body has no inline asm).
    pub fn can_elide_epilogue_mov_sp_fp(&self) -> bool {
        self.os != Os::Windows
            && !self.frameless
            && self.csr_size == 0
            && self.locals_size == 0
            && self.realign == 0
    }

    /// Whether the epilogue can pop callee-saved pairs directly with `[sp], #16`
    /// and omit `mov sp, x29` on non-Windows targets (requires `csr_size > 0`,
    /// no locals, and no dynamic realignment so `sp == fp - csr_size` already holds).
    pub fn can_pop_csr_via_sp_post_index(&self) -> bool {
        self.os != Os::Windows
            && !self.frameless
            && self.csr_size > 0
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
            && self.realign == 0
            && !self.needs_probe()
            && self.locals_size > 0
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
                FrameObj { size: 1, align: 1 },
                FrameObj { size: 8, align: 8 },
                FrameObj { size: 2, align: 2 },
                FrameObj { size: 16, align: 16 },
                FrameObj { size: 8, align: 8 }, // unused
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
}
