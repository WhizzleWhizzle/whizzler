//! Unwind descriptions for the frames built by [`crate::frame`].
//!
//! Apple compact unwind, `UNWIND_ARM64_MODE_FRAME`: the unwinder recovers
//! `sp = x29 + 16`, `x29`/`x30` from `[x29]`, then walks callee-saved pairs
//! downward from `x29 - 8` in the fixed order x19/x20, x21/x22, ..., x27/x28,
//! d8/d9, ..., d14/d15 (first register of each pair at the higher address). The
//! prologue stores exactly that layout, so every frame produced by this backend is
//! expressible in compact form. [`dwarf_record`] describes the same frame as DWARF
//! CFI (used when compact unwind is disabled, and as documentation of the frame).

use wz_ir::BlockId;
use wz_obj::{
    CfiOp, ItaniumAction, ItaniumCallSite, ItaniumLsda, ObjSymbolId, UNWIND_ARM64_MODE_DWARF,
    UNWIND_ARM64_MODE_FRAME, UNWIND_ARM64_MODE_FRAMELESS, UNWIND_ARM64_MODE_MASK, UNWIND_HAS_LSDA,
    UnwindRecord, WinArm64EpilogScope, WinArm64UnwindData,
};
use wz_target::Os;

use crate::FxHashMap;
use crate::enc::SymRef;
use crate::frame::FrameLayout;

/// Compact-unwind pair bits.
pub const FRAME_X19_X20: u32 = 0x0000_0001;
pub const FRAME_X21_X22: u32 = 0x0000_0002;
pub const FRAME_X23_X24: u32 = 0x0000_0004;
pub const FRAME_X25_X26: u32 = 0x0000_0008;
pub const FRAME_X27_X28: u32 = 0x0000_0010;
pub const FRAME_D8_D9: u32 = 0x0000_0100;
pub const FRAME_D10_D11: u32 = 0x0000_0200;
pub const FRAME_D12_D13: u32 = 0x0000_0400;
pub const FRAME_D14_D15: u32 = 0x0000_0800;

/// The compact encoding of `layout`.
pub fn compact_encoding(layout: &FrameLayout) -> u32 {
    if layout.frameless {
        let units = layout.locals_size / 16;
        if layout.locals_size.is_multiple_of(16) && units <= 0x0fff {
            return UNWIND_ARM64_MODE_FRAMELESS | ((units as u32) << 12);
        }
        return UNWIND_ARM64_MODE_DWARF;
    }
    if layout.shrink_wrap.is_some() || !layout.sve.is_empty() || layout.has_extra_csrs() {
        return UNWIND_ARM64_MODE_DWARF;
    }
    let mut enc = UNWIND_ARM64_MODE_FRAME;
    for &(lo, _) in &layout.gpr_pairs {
        enc |= match lo {
            19 => FRAME_X19_X20,
            21 => FRAME_X21_X22,
            23 => FRAME_X23_X24,
            25 => FRAME_X25_X26,
            _ => FRAME_X27_X28,
        };
    }
    for &(lo, _) in &layout.fpr_pairs {
        enc |= match lo {
            8 => FRAME_D8_D9,
            10 => FRAME_D10_D11,
            12 => FRAME_D12_D13,
            _ => FRAME_D14_D15,
        };
    }
    enc
}

/// Compact unwind record (`UNWIND_ARM64_MODE_FRAME`).
pub fn compact_record(layout: &FrameLayout) -> UnwindRecord {
    UnwindRecord::MachoCompact {
        encoding: compact_encoding(layout),
        fallback_cfi: None,
        lsda: None,
        personality: None,
    }
}

/// DWARF register numbers: `x0..x30` = 0..30, `sp` = 31, `v0..v31` = 64..95.
const DW_FP: u16 = 29;
const DW_LR: u16 = 30;
const DW_SP: u16 = 31;

/// Resolved byte offsets for shrink-wrapped DWARF CFI emission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShrinkWrapOffsets {
    /// Byte offset where `slow_bb`'s prologue begins.
    pub slow_prolog_offset: u32,
    /// Code that runs without the frame, in address order, including the instructions that
    /// tear the frame down on the way in.
    pub unframed_ranges: Vec<UnframedRange>,
    /// `(start, end)` byte ranges of every slow-path epilogue (`sub sp..; ldp..; ret`).
    pub slow_epilog_ranges: Vec<(u32, u32)>,
}

/// Byte range `start..end` that leaves the frame region of a shrink-wrapped function: the
/// frame is torn down in `start..restored` and gone in `restored..end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnframedRange {
    pub start: u32,
    pub restored: u32,
    pub end: u32,
}

impl UnframedRange {
    /// Code that never had a frame.
    pub fn frameless(start: u32, end: u32) -> Self {
        Self {
            start,
            restored: start,
            end,
        }
    }
}

/// Whether `layout` uses the parallel non-Windows prologue/epilogue
/// (`sub sp; stp fp, lr, [sp, #csr]; add fp, sp, #csr; stp ... [sp, #off]`).
pub(crate) fn uses_parallel_frame(layout: &FrameLayout) -> bool {
    layout.os != Os::Windows
        && !layout.frameless
        && layout.sve.is_empty()
        && !layout.has_extra_csrs()
        && (!layout.gpr_pairs.is_empty() || !layout.fpr_pairs.is_empty())
        && 16 + layout.csr_size <= 504
}

/// Whether `layout` uses the unified single-`sub sp` non-Windows prologue
/// (`sub sp, sp, #(16 + csr + locals); stp fp, lr, [sp, #(locals + csr)];
/// add fp, sp, #(locals + csr); stp ... [sp, #(locals + csr - 16*(k+1))]`).
///
/// The `locals_size + csr_size <= 496` bound keeps every `PairMode::Offset`
/// displacement in `[0, 496]` (within the signed 7-bit scaled-by-8 max of `504`)
/// and `16 + csr_size + locals_size <= 512` (well within the 12-bit `sub sp` max).
pub(crate) fn uses_unified_single_sp_frame(layout: &FrameLayout, os: Os) -> bool {
    os != Os::Windows
        && !layout.frameless
        && layout.sve.is_empty()
        && !layout.has_extra_csrs()
        && layout.realign == 0
        && !layout.needs_probe()
        && (layout.locals_size > 0 || layout.csr_size > 0)
        && layout.locals_size.saturating_add(u64::from(layout.csr_size)) <= 496
}

fn push_framed_prolog_cfi(ops: &mut Vec<CfiOp>, layout: &FrameLayout) {
    let unified = uses_unified_single_sp_frame(layout, layout.os);
    if unified || uses_parallel_frame(layout) {
        let sp_to_fp = if unified {
            layout.locals_size + u64::from(layout.csr_size)
        } else {
            u64::from(layout.csr_size)
        };
        // sub sp, sp, #(16 + sp_to_fp)
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::DefCfaOffset(16 + sp_to_fp));
        // stp x29, x30, [sp, #sp_to_fp]
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: DW_FP,
            offset: -16,
        });
        ops.push(CfiOp::Offset {
            reg: DW_LR,
            offset: -8,
        });
        // add x29, sp, #sp_to_fp (or mov x29, sp when sp_to_fp == 0)
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::DefCfa {
            reg: DW_FP,
            offset: 16,
        });
    } else {
        // stp x29, x30, [sp, #-16]!
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::DefCfaOffset(16));
        ops.push(CfiOp::Offset {
            reg: DW_FP,
            offset: -16,
        });
        ops.push(CfiOp::Offset {
            reg: DW_LR,
            offset: -8,
        });
        // mov x29, sp
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::DefCfaRegister(DW_FP));
    }
    // Callee-saved saves below `fp` (CFA = fp + 16; fp/lr occupy [CFA - 16, CFA)).
    let mut cfa_off = -16i64;
    for &(lo, hi) in &layout.gpr_pairs {
        cfa_off -= 16;
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: u16::from(lo),
            offset: cfa_off + 8,
        });
        ops.push(CfiOp::Offset {
            reg: u16::from(hi),
            offset: cfa_off,
        });
    }
    if let Some(r) = layout.gpr_single {
        cfa_off -= 16;
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: u16::from(r),
            offset: cfa_off,
        });
    }
    for &(lo, hi) in &layout.fpr_pairs {
        cfa_off -= 16;
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: 64 + u16::from(lo),
            offset: cfa_off + 8,
        });
        ops.push(CfiOp::Offset {
            reg: 64 + u16::from(hi),
            offset: cfa_off,
        });
    }
    for &(lo, hi) in &layout.qpr_pairs {
        cfa_off -= 32;
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: 64 + u16::from(lo),
            offset: cfa_off + 16,
        });
        ops.push(CfiOp::Offset {
            reg: 64 + u16::from(hi),
            offset: cfa_off,
        });
    }
    if let Some(r) = layout.qpr_single {
        cfa_off -= 16;
        ops.push(CfiOp::AdvanceLoc(4));
        ops.push(CfiOp::Offset {
            reg: 64 + u16::from(r),
            offset: cfa_off,
        });
    }
}

fn push_restore_to_initial_cfi(ops: &mut Vec<CfiOp>, layout: &FrameLayout) {
    ops.push(CfiOp::DefCfa {
        reg: DW_SP,
        offset: 0,
    });
    ops.push(CfiOp::Restore(DW_FP));
    ops.push(CfiOp::Restore(DW_LR));
    for &(lo, hi) in &layout.gpr_pairs {
        ops.push(CfiOp::Restore(u16::from(lo)));
        ops.push(CfiOp::Restore(u16::from(hi)));
    }
    if let Some(r) = layout.gpr_single {
        ops.push(CfiOp::Restore(u16::from(r)));
    }
    for &(lo, hi) in &layout.fpr_pairs {
        ops.push(CfiOp::Restore(64 + u16::from(lo)));
        ops.push(CfiOp::Restore(64 + u16::from(hi)));
    }
    for &(lo, hi) in &layout.qpr_pairs {
        ops.push(CfiOp::Restore(64 + u16::from(lo)));
        ops.push(CfiOp::Restore(64 + u16::from(hi)));
    }
    if let Some(r) = layout.qpr_single {
        ops.push(CfiOp::Restore(64 + u16::from(r)));
    }
}

/// CFI program for the prologue emitted by `emit` (one advance per instruction).
pub fn frame_cfi(layout: &FrameLayout) -> Vec<CfiOp> {
    if layout.frameless {
        return if layout.locals_size > 0 {
            vec![
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(layout.locals_size),
            ]
        } else {
            Vec::new()
        };
    }
    let mut ops = Vec::new();
    push_framed_prolog_cfi(&mut ops, layout);
    if !layout.sve.is_empty() {
        let addvl_words = layout.sve.total_vl_units.div_ceil(32);
        let fixed_to_sve_top = 16 + i64::from(layout.csr_size);
        ops.push(CfiOp::AdvanceLoc(4 * addvl_words));
        ops.push(layout.sve.cfa_expression(false, fixed_to_sve_top));
        let sve_saves = layout.sve.saved_z.len() + layout.sve.saved_p.len();
        if sve_saves > 0 {
            ops.push(CfiOp::AdvanceLoc(4 * sve_saves as u32));
            ops.extend(layout.sve.callee_save_cfi_ops(fixed_to_sve_top));
        }
        if layout.locals_size > 0 || layout.realign > 0 {
            ops.push(CfiOp::DefCfa {
                reg: DW_FP,
                offset: 16,
            });
        }
    }
    ops
}

/// Builds accurate DWARF CFI for a shrink-wrapped function using `RememberState`
/// and `RestoreState` around every unframed range and slow-path epilogue.
pub fn shrink_wrap_cfi(layout: &FrameLayout, offsets: &ShrinkWrapOffsets) -> Vec<CfiOp> {
    let mut ops = Vec::new();
    if offsets.slow_prolog_offset > 0 {
        ops.push(CfiOp::AdvanceLoc(offsets.slow_prolog_offset));
    }
    push_framed_prolog_cfi(&mut ops, layout);
    let prolog_base = if uses_unified_single_sp_frame(layout, layout.os)
        || uses_parallel_frame(layout)
    {
        3
    } else {
        2
    };
    let prolog_cfi_bytes = 4 * (prolog_base + layout.gpr_pairs.len() + layout.fpr_pairs.len()) as u32;
    let mut cur_pc = offsets.slow_prolog_offset + prolog_cfi_bytes;

    // Collect every region after the slow prologue where the frame is inactive (unframed
    // ranges laid out after `slow_bb`, plus each slow-path epilogue).
    #[derive(Clone, Copy)]
    struct Window {
        start: u32,
        restore_at: u32,
        end: u32,
    }
    let mut windows: Vec<Window> = Vec::new();
    for r in &offsets.unframed_ranges {
        if r.start >= cur_pc && r.end > r.start {
            windows.push(Window {
                start: r.start,
                restore_at: r.restored,
                end: r.end,
            });
        }
    }
    for &(ep_start, ep_end) in &offsets.slow_epilog_ranges {
        if ep_start >= cur_pc && ep_end > ep_start {
            // SP is back at its entry value at the final return or tail branch.
            let ret_at = ep_end.saturating_sub(4).max(ep_start);
            windows.push(Window {
                start: ep_start,
                restore_at: ret_at,
                end: ep_end,
            });
        }
    }
    windows.sort_by_key(|w| w.start);

    let separate_sp_add = !layout.has_inline_asm
        && !layout.can_pop_csr_via_sp_post_index()
        && layout.can_restore_fp_via_sp_offset();
    for w in windows {
        if w.start < cur_pc {
            continue;
        }
        if w.start > cur_pc {
            ops.push(CfiOp::AdvanceLoc(w.start - cur_pc));
            cur_pc = w.start;
        }
        ops.push(CfiOp::RememberState);
        // The offset LDP has restored the caller's FP at the following ADD.
        if separate_sp_add && w.restore_at - cur_pc >= 8 {
            let add_at = w.restore_at - 4;
            ops.push(CfiOp::AdvanceLoc(add_at - cur_pc));
            ops.push(CfiOp::DefCfa {
                reg: DW_SP,
                offset: layout.total_size(),
            });
            cur_pc = add_at;
        }
        if w.restore_at > cur_pc {
            ops.push(CfiOp::AdvanceLoc(w.restore_at - cur_pc));
            cur_pc = w.restore_at;
        }
        push_restore_to_initial_cfi(&mut ops, layout);
        if w.end > cur_pc {
            ops.push(CfiOp::AdvanceLoc(w.end - cur_pc));
            cur_pc = w.end;
        }
        ops.push(CfiOp::RestoreState);
    }
    ops
}

/// DWARF-only unwind record for `layout`.
pub fn dwarf_record(layout: &FrameLayout) -> UnwindRecord {
    UnwindRecord::MachoCompact {
        encoding: UNWIND_ARM64_MODE_DWARF,
        fallback_cfi: Some(frame_cfi(layout)),
        lsda: None,
        personality: None,
    }
}

/// Mach-O unwind record: uses native compact unwind (`UNWIND_ARM64_MODE_FRAME` or
/// `UNWIND_ARM64_MODE_FRAMELESS`, with `UNWIND_HAS_LSDA` when an LSDA is present)
/// whenever `layout` is compact-representable and `!force_dwarf`; falls back to
/// `UNWIND_ARM64_MODE_DWARF` + `__eh_frame` CFI only when `force_dwarf` is set,
/// shrink-wrapping is active, or `compact_encoding` cannot represent the frame.
pub fn macho_record(
    layout: &FrameLayout,
    force_dwarf: bool,
    lsda: Option<ItaniumLsda>,
    personality: Option<ObjSymbolId>,
) -> UnwindRecord {
    macho_record_with_shrink(layout, None, force_dwarf, lsda, personality)
}

/// Mach-O unwind record with optional shrink-wrap PC offsets.
pub fn macho_record_with_shrink(
    layout: &FrameLayout,
    shrink: Option<&ShrinkWrapOffsets>,
    force_dwarf: bool,
    lsda: Option<ItaniumLsda>,
    personality: Option<ObjSymbolId>,
) -> UnwindRecord {
    let base_enc = compact_encoding(layout);
    let can_use_compact = !force_dwarf
        && layout.shrink_wrap.is_none()
        && (base_enc & UNWIND_ARM64_MODE_MASK) != UNWIND_ARM64_MODE_DWARF;
    if can_use_compact {
        let encoding = if lsda.is_some() {
            base_enc | UNWIND_HAS_LSDA
        } else {
            base_enc
        };
        UnwindRecord::MachoCompact {
            encoding,
            fallback_cfi: None,
            lsda,
            personality,
        }
    } else {
        let cfi = match shrink {
            Some(sw) => shrink_wrap_cfi(layout, sw),
            None => frame_cfi(layout),
        };
        UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(cfi),
            lsda,
            personality,
        }
    }
}

/// Linux ELF64 DWARF CFI unwind record with optional Itanium LSDA and personality.
pub fn elf_record(
    layout: &FrameLayout,
    lsda: Option<ItaniumLsda>,
    personality: Option<ObjSymbolId>,
) -> UnwindRecord {
    elf_record_with_shrink(layout, None, lsda, personality)
}

/// Linux ELF64 DWARF CFI unwind record with optional shrink-wrap PC offsets.
pub fn elf_record_with_shrink(
    layout: &FrameLayout,
    shrink: Option<&ShrinkWrapOffsets>,
    lsda: Option<ItaniumLsda>,
    personality: Option<ObjSymbolId>,
) -> UnwindRecord {
    let cfi_ops = match shrink {
        Some(sw) => shrink_wrap_cfi(layout, sw),
        None => frame_cfi(layout),
    };
    UnwindRecord::DwarfCfi {
        cfi_ops,
        lsda,
        personality,
    }
}

/// Resolved landing-pad metadata collected during instruction selection.
/// Lowered Itanium `LandingPad` clause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItaniumLpClause {
    /// `Some(sym)` for `Catch(GlobalRef)`, `None` for `CatchAll`.
    Catch(Option<SymRef>),
    /// Exception-specification filter list (`[]` for `UnwindAction::Terminate` / `nounwind`).
    Filter(Vec<SymRef>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItaniumLpDesc {
    pub is_cleanup: bool,
    pub clauses: Vec<ItaniumLpClause>,
}

/// A resolved invoke call site ready for LSDA construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedInvokeSite {
    pub start: u32,
    pub length: u32,
    pub landing_pad: u32,
    pub unwind_ir: BlockId,
}

fn sleb128_byte_len(mut value: i64) -> u32 {
    let mut len = 0u32;
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        len += 1;
        let sign_bit = (byte & 0x40) != 0;
        if (value == 0 && !sign_bit) || (value == -1 && sign_bit) {
            return len;
        }
    }
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn intern_lsda_type(type_table: &mut Vec<Option<ObjSymbolId>>, entry: Option<ObjSymbolId>) -> i32 {
    if let Some(pos) = type_table.iter().position(|e| *e == entry) {
        return (pos + 1) as i32;
    }
    type_table.push(entry);
    type_table.len() as i32
}

fn intern_lsda_filter(
    filter_table: &mut Vec<u8>,
    type_table: &mut Vec<Option<ObjSymbolId>>,
    syms: &[SymRef],
) -> i32 {
    let mut encoded = Vec::with_capacity(syms.len() + 1);
    for &sym in syms {
        let idx = intern_lsda_type(type_table, Some(ObjSymbolId(sym.0)));
        push_uleb128(&mut encoded, idx as u64);
    }
    encoded.push(0);
    if let Some(pos) = filter_table
        .windows(encoded.len())
        .position(|w| w == encoded.as_slice())
    {
        return -(pos as i32) - 1;
    }
    let off = filter_table.len();
    filter_table.extend_from_slice(&encoded);
    -(off as i32) - 1
}

/// Builds a `wz_obj::ItaniumLsda` from resolved invoke call sites and landing-pad descriptors,
/// covering all non-invoke gaps in `[0..code_end)` with `landing_pad = 0` entries so ordinary
/// calls continue unwinding instead of aborting.
///
/// This legacy entry point does not receive non-invoke `bl`/`blr` offsets, so it conservatively
/// skips coalescing; prefer [`build_itanium_lsda_with_calls`] when those offsets are available.
pub fn build_itanium_lsda(
    sites: &[ResolvedInvokeSite],
    landing_pads: &[(BlockId, ItaniumLpDesc)],
    code_end: u32,
) -> ItaniumLsda {
    build_itanium_lsda_impl(sites, None, landing_pads, code_end)
}

/// Builds a `wz_obj::ItaniumLsda` from resolved invoke call sites, sorted non-invoke `bl`/`blr`
/// byte offsets, and landing-pad descriptors.
///
/// Consecutive invoke sites sharing the same non-zero `(landing_pad, action)` are coalesced into
/// a single entry whenever no offset in `non_invoke_call_offsets` lies in `[prev_end, cs.start)`,
/// avoiding redundant `lp = 0` gap entries while keeping `[0..code_end)` contiguously covered.
pub fn build_itanium_lsda_with_calls(
    sites: &[ResolvedInvokeSite],
    non_invoke_call_offsets: &[u32],
    landing_pads: &[(BlockId, ItaniumLpDesc)],
    code_end: u32,
) -> ItaniumLsda {
    debug_assert!(
        non_invoke_call_offsets.windows(2).all(|w| w[0] <= w[1]),
        "non_invoke_call_offsets must be sorted"
    );
    build_itanium_lsda_impl(sites, Some(non_invoke_call_offsets), landing_pads, code_end)
}

fn build_itanium_lsda_impl(
    sites: &[ResolvedInvokeSite],
    non_invoke_call_offsets: Option<&[u32]>,
    landing_pads: &[(BlockId, ItaniumLpDesc)],
    code_end: u32,
) -> ItaniumLsda {
    let lp_map: FxHashMap<BlockId, &ItaniumLpDesc> =
        landing_pads.iter().map(|(b, d)| (*b, d)).collect();
    let mut type_table: Vec<Option<ObjSymbolId>> = Vec::new();
    let mut filter_table: Vec<u8> = Vec::new();
    let mut actions: Vec<ItaniumAction> = Vec::new();
    let mut action_byte_cursor: u32 = 0;
    let mut lp_action_cache: FxHashMap<BlockId, u32> = FxHashMap::default();
    let mut invoke_sites: Vec<ItaniumCallSite> = Vec::with_capacity(sites.len());

    for site in sites {
        let action = if let Some(&cached) = lp_action_cache.get(&site.unwind_ir) {
            cached
        } else if let Some(desc) = lp_map.get(&site.unwind_ir) {
            let computed = if desc.clauses.is_empty() {
                0u32
            } else {
                let first_action_1based = action_byte_cursor + 1;
                let mut filters: Vec<i32> = Vec::with_capacity(desc.clauses.len() + 1);
                for cl in &desc.clauses {
                    match cl {
                        ItaniumLpClause::Catch(sym_opt) => {
                            filters.push(intern_lsda_type(
                                &mut type_table,
                                sym_opt.map(|s| ObjSymbolId(s.0)),
                            ));
                        }
                        ItaniumLpClause::Filter(syms) => {
                            filters.push(intern_lsda_filter(
                                &mut filter_table,
                                &mut type_table,
                                syms,
                            ));
                        }
                    }
                }
                if desc.is_cleanup {
                    filters.push(0);
                }
                for (idx, &tf) in filters.iter().enumerate() {
                    let next_disp = if idx + 1 == filters.len() { 0 } else { 1 };
                    actions.push(ItaniumAction {
                        type_filter: tf,
                        next_disp,
                    });
                    action_byte_cursor +=
                        sleb128_byte_len(i64::from(tf)) + sleb128_byte_len(i64::from(next_disp));
                }
                first_action_1based
            };
            lp_action_cache.insert(site.unwind_ir, computed);
            computed
        } else {
            0u32
        };
        invoke_sites.push(ItaniumCallSite {
            start: site.start,
            length: site.length,
            landing_pad: site.landing_pad,
            action,
        });
    }

    invoke_sites.sort_by_key(|cs| (cs.start, cs.length));
    let mut call_sites: Vec<ItaniumCallSite> = Vec::with_capacity(invoke_sites.len() * 2 + 1);
    let mut cursor = 0u32;
    for cs in invoke_sites {
        let cs_end = cs.start.saturating_add(cs.length);
        if let Some(non_invokes) = non_invoke_call_offsets
            && let Some(prev) = call_sites.last_mut()
            && prev.landing_pad != 0
            && prev.landing_pad == cs.landing_pad
            && prev.action == cs.action
        {
            let prev_end = prev.start.saturating_add(prev.length);
            if cs.start >= prev_end {
                let idx = non_invokes.partition_point(|&off| off < prev_end);
                let has_intervening = non_invokes
                    .get(idx)
                    .is_some_and(|&off| off < cs.start);
                if !has_intervening {
                    prev.length = cs_end.saturating_sub(prev.start);
                    cursor = cursor.max(cs_end);
                    continue;
                }
            }
        }
        if cs.start > cursor {
            call_sites.push(ItaniumCallSite {
                start: cursor,
                length: cs.start - cursor,
                landing_pad: 0,
                action: 0,
            });
        }
        cursor = cursor.max(cs_end);
        call_sites.push(cs);
    }
    if cursor < code_end {
        call_sites.push(ItaniumCallSite {
            start: cursor,
            length: code_end - cursor,
            landing_pad: 0,
            action: 0,
        });
    }
    ItaniumLsda {
        call_sites,
        actions,
        type_table,
        filter_table,
    }
}

/// Encodes a Windows ARM64 stack allocation unwind code for `bytes` (must be a multiple of 16).
fn push_win_arm64_alloc(out: &mut Vec<u8>, bytes: u64) {
    let units = (bytes / 16).min(0x00FF_FFFF) as u32;
    if units == 0 {
        return;
    }
    if units <= 31 {
        // alloc_s: 000x_xxxx
        out.push(units as u8);
    } else if units <= 2047 {
        // alloc_m: 1100_0xxx xxxx_xxxx
        out.push(0xC0 | ((units >> 8) as u8 & 0x07));
        out.push((units & 0xFF) as u8);
    } else {
        // alloc_l: 1110_0000 + 24-bit big-endian count
        out.push(0xE0);
        out.push(((units >> 16) & 0xFF) as u8);
        out.push(((units >> 8) & 0xFF) as u8);
        out.push((units & 0xFF) as u8);
    }
}

/// Encodes `save_regp_x` for `stp x(lo), x(lo+1), [sp, #-16]!` (`lo` in `19..=27`).
fn win_arm64_save_regp_x(lo: u8) -> [u8; 2] {
    let x = lo.saturating_sub(19);
    // 1100_11xx xxzz_zzzz with z = 1 (offset = -8*(z+1) = -16)
    [0xCC | ((x >> 2) & 0x03), ((x & 0x03) << 6) | 1]
}

/// Encodes `save_fregp_x` for `stp d(lo), d(lo+1), [sp, #-16]!` (`lo` in `8..=14`).
fn win_arm64_save_fregp_x(lo: u8) -> [u8; 2] {
    let x = lo.saturating_sub(8);
    // 1101_101x xxzz_zzzz with z = 1 (offset = -8*(z+1) = -16)
    [0xDA | ((x >> 2) & 0x01), ((x & 0x03) << 6) | 1]
}

/// Builds a Windows ARM64 `.pdata`/`.xdata` (`UnwindRecord::WinArm64Unwind`) descriptor
/// matching the exact prologue and epilogues emitted by `emit`.
pub fn win_arm64_record(
    layout: &FrameLayout,
    prolog_setup_nops: usize,
    epilog_offsets: &[u32],
) -> UnwindRecord {
    win_arm64_record_with_seh(layout, prolog_setup_nops, epilog_offsets, None, None)
}

/// Builds a Windows ARM64 `.pdata`/`.xdata` (`UnwindRecord::WinArm64Unwind`) descriptor
/// with optional MSVC SEH exception handler and [`wz_obj::MsvcSehFuncInfo`].
pub fn win_arm64_record_with_seh(
    layout: &FrameLayout,
    prolog_setup_nops: usize,
    epilog_offsets: &[u32],
    handler: Option<ObjSymbolId>,
    seh_func_info: Option<wz_obj::MsvcSehFuncInfo>,
) -> UnwindRecord {
    UnwindRecord::WinArm64Unwind {
        packed_or_xdata: win_arm64_unwind_data(layout, prolog_setup_nops, epilog_offsets),
        handler,
        seh_func_info,
    }
}

/// Builds the raw [`WinArm64UnwindData`] descriptor matching the exact prologue and
/// epilogues emitted by `emit` (shared by `WinArm64Unwind` and `CoffGccSeh`).
pub fn win_arm64_unwind_data(
    layout: &FrameLayout,
    prolog_setup_nops: usize,
    epilog_offsets: &[u32],
) -> WinArm64UnwindData {
    const END: u8 = 0xE4;
    const NOP: u8 = 0xE3;
    const SET_FP: u8 = 0xE1;
    const ADD_FP: u8 = 0xE2;
    const SAVE_FPLR_X16: u8 = 0x81;

    if layout.frameless {
        debug_assert_eq!(layout.win_varargs_home_size, 0);
        let mut unwind_codes = Vec::new();
        if layout.locals_size > 0 {
            push_win_arm64_alloc(&mut unwind_codes, layout.locals_size);
        }
        unwind_codes.push(END);

        let mut epilog_scopes = Vec::with_capacity(epilog_offsets.len());
        if !epilog_offsets.is_empty() {
            let epilog_start_index = 0u16;
            for &start_offset in epilog_offsets {
                epilog_scopes.push(WinArm64EpilogScope {
                    start_offset,
                    start_index: epilog_start_index,
                });
            }
        }
        return WinArm64UnwindData::Extended {
            epilog_in_header: false,
            epilog_scopes,
            unwind_codes,
        };
    }

    // Collect prologue operations in forward execution order, then emit reversed.
    // When dynamic realignment (`realign > 0`) is combined with callee-saved pushes
    // (`csr_size > 0`), `add x29, sp, #csr_size` is emitted *after* the CSR pushes so
    // unwinding executes `ADD_FP(csr_size / 8)` (restoring `sp = x29 - csr_size`,
    // discarding the dynamic alignment delta) *before* popping CSR pairs.
    let realign_csr = layout.realign > 0 && layout.csr_size > 0;
    let mut prolog_ops: Vec<Vec<u8>> = Vec::new();
    // 0. Windows ARM64 variadic pre-frame home area (`sub sp, sp, #64` + 4 `stp x(2k), x(2k+1)`).
    if layout.win_varargs_home_size > 0 {
        let mut home_alloc = Vec::new();
        push_win_arm64_alloc(&mut home_alloc, u64::from(layout.win_varargs_home_size));
        prolog_ops.push(home_alloc);
        for _ in 0..4 {
            prolog_ops.push(vec![NOP]);
        }
    }
    // 1. stp x29, x30, [sp, #-16]!
    prolog_ops.push(vec![SAVE_FPLR_X16]);
    // 2. mov x29, sp (unless deferred to `add x29, sp, #csr_size` after CSR pushes)
    if !realign_csr {
        prolog_ops.push(vec![SET_FP]);
    }
    // 3. Callee-saved GPR pairs & optional odd single GPR.
    for &(lo, hi) in &layout.gpr_pairs {
        if lo >= 19 && hi == lo + 1 {
            prolog_ops.push(win_arm64_save_regp_x(lo).to_vec());
        } else {
            prolog_ops.push(vec![0x01]); // alloc_s(1): 16-byte SP adjustment
        }
    }
    if layout.gpr_single.is_some() {
        prolog_ops.push(vec![0x01]);
    }
    // 4. Callee-saved 64-bit FPR pairs & 128-bit QPR saves.
    for &(lo, _) in &layout.fpr_pairs {
        prolog_ops.push(win_arm64_save_fregp_x(lo).to_vec());
    }
    for _ in &layout.qpr_pairs {
        prolog_ops.push(vec![0x02]); // alloc_s(2): 32-byte SP adjustment
    }
    if layout.qpr_single.is_some() {
        prolog_ops.push(vec![0x01]);
    }
    // 4b. add x29, sp, #csr_size (when realign > 0 && csr_size > 0)
    if realign_csr {
        prolog_ops.push(vec![ADD_FP, (layout.csr_size / 8) as u8]);
    }
    // 5. Stack setup nops (e.g. movz/movk x15 + bl __chkstk) + sp decrement.
    for _ in 0..prolog_setup_nops {
        prolog_ops.push(vec![NOP]);
    }
    let total = layout.locals_size.saturating_add(u64::from(layout.realign));
    if total > 0 {
        let mut alloc_code = Vec::new();
        push_win_arm64_alloc(&mut alloc_code, total);
        prolog_ops.push(alloc_code);
    }
    if layout.realign > 0 {
        // mov x17, sp; and sp, x17, #mask
        prolog_ops.push(vec![NOP]);
        prolog_ops.push(vec![NOP]);
    }

    let mut unwind_codes = Vec::new();
    for op in prolog_ops.into_iter().rev() {
        unwind_codes.extend_from_slice(&op);
    }
    unwind_codes.push(END);

    let mut epilog_scopes = Vec::with_capacity(epilog_offsets.len());
    if !epilog_offsets.is_empty() {
        let epilog_start_index = unwind_codes.len() as u16;
        // Epilogue in forward execution order:
        // 1. sub sp, x29, #csr
        if layout.csr_size == 0 {
            unwind_codes.push(SET_FP);
        } else {
            unwind_codes.push(ADD_FP);
            unwind_codes.push((layout.csr_size / 8) as u8);
        }
        // 2. Restore QPR/FPR saves in reverse order.
        if layout.qpr_single.is_some() {
            unwind_codes.push(0x01);
        }
        unwind_codes.extend(std::iter::repeat_n(0x02, layout.qpr_pairs.len()));
        for &(lo, _) in layout.fpr_pairs.iter().rev() {
            unwind_codes.extend_from_slice(&win_arm64_save_fregp_x(lo));
        }
        // 3. Restore GPR saves in reverse order.
        if layout.gpr_single.is_some() {
            unwind_codes.push(0x01);
        }
        for &(lo, hi) in layout.gpr_pairs.iter().rev() {
            if lo >= 19 && hi == lo + 1 {
                unwind_codes.extend_from_slice(&win_arm64_save_regp_x(lo));
            } else {
                unwind_codes.push(0x01);
            }
        }
        // 4. ldp x29, x30, [sp], #16
        unwind_codes.push(SAVE_FPLR_X16);
        // 4b. Windows ARM64 variadic post-epilogue (`add sp, sp, #64`) before `ret`.
        if layout.win_varargs_home_size > 0 {
            push_win_arm64_alloc(&mut unwind_codes, u64::from(layout.win_varargs_home_size));
        }
        // 5. ret
        unwind_codes.push(END);

        for &start_offset in epilog_offsets {
            epilog_scopes.push(WinArm64EpilogScope {
                start_offset,
                start_index: epilog_start_index,
            });
        }
    }

    WinArm64UnwindData::Extended {
        epilog_in_header: false,
        epilog_scopes,
        unwind_codes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::ShrinkWrapPlan;

    fn sample_lsda() -> ItaniumLsda {
        ItaniumLsda {
            call_sites: vec![ItaniumCallSite {
                start: 0,
                length: 16,
                landing_pad: 16,
                action: 0,
            }],
            actions: Vec::new(),
            type_table: Vec::new(),
            filter_table: Vec::new(),
        }
    }

    #[test]
    fn macho_record_uses_compact_unwind_with_lsda_for_framed_and_frameless() {
        let framed = FrameLayout {
            gpr_pairs: vec![(19, 20), (21, 22)],
            csr_size: 32,
            locals_size: 64,
            ..Default::default()
        };

        let rec = macho_record_with_shrink(
            &framed,
            None,
            false,
            Some(sample_lsda()),
            Some(ObjSymbolId(99)),
        );
        match rec {
            UnwindRecord::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => {
                assert_eq!(
                    encoding,
                    UNWIND_ARM64_MODE_FRAME | FRAME_X19_X20 | FRAME_X21_X22 | UNWIND_HAS_LSDA
                );
                assert!(fallback_cfi.is_none());
                assert!(lsda.is_some());
                assert_eq!(personality, Some(ObjSymbolId(99)));
            }
            other => panic!("expected MachoCompact, got {other:?}"),
        }

        let frameless = FrameLayout {
            frameless: true,
            locals_size: 48,
            ..Default::default()
        };
        let rec_fl = macho_record_with_shrink(
            &frameless,
            None,
            false,
            Some(sample_lsda()),
            Some(ObjSymbolId(99)),
        );
        match rec_fl {
            UnwindRecord::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                ..
            } => {
                assert_eq!(
                    encoding,
                    UNWIND_ARM64_MODE_FRAMELESS | (3 << 12) | UNWIND_HAS_LSDA
                );
                assert!(fallback_cfi.is_none());
                assert!(lsda.is_some());
            }
            other => panic!("expected MachoCompact, got {other:?}"),
        }
    }

    #[test]
    fn macho_record_falls_back_to_dwarf_when_forced_shrink_wrapped_or_huge_frameless() {
        let framed = FrameLayout {
            locals_size: 32,
            ..Default::default()
        };
        let forced = macho_record_with_shrink(
            &framed,
            None,
            true,
            Some(sample_lsda()),
            Some(ObjSymbolId(99)),
        );
        assert!(matches!(
            forced,
            UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_DWARF,
                fallback_cfi: Some(_),
                ..
            }
        ));

        let sw = FrameLayout {
            shrink_wrap: Some(ShrinkWrapPlan::early_return(3, 1, 2)),
            ..Default::default()
        };
        let sw_rec = macho_record_with_shrink(&sw, None, false, None, None);
        assert!(matches!(
            sw_rec,
            UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_DWARF,
                fallback_cfi: Some(_),
                ..
            }
        ));

        let huge_fl = FrameLayout {
            frameless: true,
            locals_size: 0x1000 * 16, // exceeds 12-bit 16B-unit field
            ..Default::default()
        };
        let huge_rec = macho_record_with_shrink(&huge_fl, None, false, None, None);
        assert!(matches!(
            huge_rec,
            UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_DWARF,
                fallback_cfi: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn parallel_frame_cfi_matches_darwin_linux_and_keeps_windows_legacy() {
        let darwin = FrameLayout {
            os: Os::MacOs,
            gpr_pairs: vec![(19, 20), (21, 22)],
            fpr_pairs: vec![(8, 9)],
            csr_size: 48,
            locals_size: 16,
            ..Default::default()
        };
        assert!(uses_unified_single_sp_frame(&darwin, darwin.os));
        assert!(uses_parallel_frame(&darwin));
        assert_eq!(
            frame_cfi(&darwin),
            vec![
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(80),
                CfiOp::AdvanceLoc(4),
                CfiOp::Offset { reg: DW_FP, offset: -16 },
                CfiOp::Offset { reg: DW_LR, offset: -8 },
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfa { reg: DW_FP, offset: 16 },
                CfiOp::AdvanceLoc(4),
                CfiOp::Offset { reg: 19, offset: -24 },
                CfiOp::Offset { reg: 20, offset: -32 },
                CfiOp::AdvanceLoc(4),
                CfiOp::Offset { reg: 21, offset: -40 },
                CfiOp::Offset { reg: 22, offset: -48 },
                CfiOp::AdvanceLoc(4),
                CfiOp::Offset { reg: 72, offset: -56 },
                CfiOp::Offset { reg: 73, offset: -64 },
            ]
        );
        // Verify shrink_wrap_cfi accounts for the 3-instruction unified prologue.
        let sw_ops = shrink_wrap_cfi(
            &darwin,
            &ShrinkWrapOffsets {
                slow_prolog_offset: 8,
                unframed_ranges: vec![UnframedRange::frameless(0, 8)],
                slow_epilog_ranges: vec![(40, 64)],
            },
        );
        // Prolog ends at 8 + 4 * (3 + 3) = 32, so gap to epilog at 40 is 8 bytes.
        assert!(
            sw_ops.windows(2).any(|w| w[0] == CfiOp::AdvanceLoc(8) && w[1] == CfiOp::RememberState),
            "expected 8-byte advance from unified prolog end (32) to epilog start (40): {sw_ops:?}"
        );
        // Verify `csr_size == 0` framed functions within 496B still use unified single-`sub sp`.
        let no_csr = FrameLayout {
            os: Os::Linux,
            csr_size: 0,
            locals_size: 32,
            ..Default::default()
        };
        assert!(uses_unified_single_sp_frame(&no_csr, no_csr.os));
        assert!(!uses_parallel_frame(&no_csr));
        assert_eq!(
            frame_cfi(&no_csr),
            vec![
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(48),
                CfiOp::AdvanceLoc(4),
                CfiOp::Offset { reg: DW_FP, offset: -16 },
                CfiOp::Offset { reg: DW_LR, offset: -8 },
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfa { reg: DW_FP, offset: 16 },
            ]
        );
        let no_csr_sw = shrink_wrap_cfi(
            &no_csr,
            &ShrinkWrapOffsets {
                slow_prolog_offset: 8,
                unframed_ranges: vec![UnframedRange::frameless(0, 8)],
                slow_epilog_ranges: vec![(28, 40)],
            },
        );
        // Prolog ends at 8 + 4 * 3 = 20, so gap to epilog at 28 is 8 bytes.
        assert!(
            no_csr_sw
                .windows(2)
                .any(|w| w[0] == CfiOp::AdvanceLoc(8) && w[1] == CfiOp::RememberState),
            "expected 8-byte advance from no-CSR unified prolog end (20) to epilog start (28): {no_csr_sw:?}"
        );
        // Large locals (> 496B total) fall back to two-step parallel prologue (`DefCfaOffset(16 + csr)`).
        let large_locals = FrameLayout {
            locals_size: 512,
            ..darwin.clone()
        };
        assert!(!uses_unified_single_sp_frame(&large_locals, large_locals.os));
        assert!(uses_parallel_frame(&large_locals));
        assert!(matches!(frame_cfi(&large_locals)[1], CfiOp::DefCfaOffset(64)));
        // Compact unwind encoding stays bit-exact (`UNWIND_ARM64_MODE_FRAME`).
        assert_eq!(
            compact_encoding(&darwin),
            UNWIND_ARM64_MODE_FRAME | FRAME_X19_X20 | FRAME_X21_X22 | FRAME_D8_D9
        );
        let win = FrameLayout {
            os: Os::Windows,
            ..darwin.clone()
        };
        assert!(!uses_unified_single_sp_frame(&win, win.os));
        assert!(!uses_parallel_frame(&win));
        assert!(matches!(frame_cfi(&win)[1], CfiOp::DefCfaOffset(16)));
    }

    fn cleanup_lp(bb: u32) -> (BlockId, ItaniumLpDesc) {
        (
            BlockId::new(bb),
            ItaniumLpDesc {
                is_cleanup: true,
                clauses: Vec::new(),
            },
        )
    }

    fn catch_all_lp(bb: u32) -> (BlockId, ItaniumLpDesc) {
        (
            BlockId::new(bb),
            ItaniumLpDesc {
                is_cleanup: false,
                clauses: vec![ItaniumLpClause::Catch(None)],
            },
        )
    }

    fn assert_contiguous_coverage(lsda: &ItaniumLsda, code_end: u32) {
        let mut cursor = 0u32;
        for cs in &lsda.call_sites {
            assert_eq!(cs.start, cursor, "LSDA call_sites must be contiguous");
            cursor = cursor.saturating_add(cs.length);
        }
        assert_eq!(cursor, code_end, "LSDA call_sites must cover [0..code_end)");
    }

    #[test]
    fn lsda_coalesces_consecutive_invokes_with_same_lp_and_action() {
        let sites = vec![
            ResolvedInvokeSite {
                start: 16,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
            // Adjacent to previous site (`20 == 16 + 4`).
            ResolvedInvokeSite {
                start: 20,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
            // Separated by non-call instructions (`[24..40)` has no non-invoke `bl`/`blr`).
            ResolvedInvokeSite {
                start: 40,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
        ];
        let lps = vec![cleanup_lp(1)];
        let lsda = build_itanium_lsda_with_calls(&sites, &[8, 48], &lps, 64);
        assert_contiguous_coverage(&lsda, 64);
        assert_eq!(
            lsda.call_sites,
            vec![
                ItaniumCallSite {
                    start: 0,
                    length: 16,
                    landing_pad: 0,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 16,
                    length: 28,
                    landing_pad: 120,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 44,
                    length: 20,
                    landing_pad: 0,
                    action: 0,
                },
            ]
        );

        // Legacy 3-arg entry point stays conservative (no coalescing without call offsets).
        let legacy = build_itanium_lsda(&sites, &lps, 64);
        assert_contiguous_coverage(&legacy, 64);
        assert_eq!(
            legacy.call_sites.iter().filter(|cs| cs.landing_pad == 120).count(),
            3
        );
    }

    #[test]
    fn lsda_does_not_coalesce_across_intervening_non_invoke_call() {
        let sites = vec![
            ResolvedInvokeSite {
                start: 16,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
            ResolvedInvokeSite {
                start: 32,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
            ResolvedInvokeSite {
                start: 48,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
        ];
        let lps = vec![cleanup_lp(1)];
        // Calls at exact gap boundaries `20 == prev_end` and `44 == cs.start - 4` must both block coalescing.
        let lsda = build_itanium_lsda_with_calls(&sites, &[20, 44], &lps, 64);
        assert_contiguous_coverage(&lsda, 64);
        assert_eq!(
            lsda.call_sites,
            vec![
                ItaniumCallSite {
                    start: 0,
                    length: 16,
                    landing_pad: 0,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 16,
                    length: 4,
                    landing_pad: 120,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 20,
                    length: 12,
                    landing_pad: 0,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 32,
                    length: 4,
                    landing_pad: 120,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 36,
                    length: 12,
                    landing_pad: 0,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 48,
                    length: 4,
                    landing_pad: 120,
                    action: 0,
                },
                ItaniumCallSite {
                    start: 52,
                    length: 12,
                    landing_pad: 0,
                    action: 0,
                },
            ]
        );
    }

    #[test]
    fn lsda_does_not_coalesce_different_landing_pad_or_action() {
        let sites = vec![
            ResolvedInvokeSite {
                start: 16,
                length: 4,
                landing_pad: 100,
                unwind_ir: BlockId::new(1),
            },
            // Same action (0), different landing pad (120).
            ResolvedInvokeSite {
                start: 24,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(1),
            },
            // Same landing pad (120), different action (catch-all != cleanup).
            ResolvedInvokeSite {
                start: 32,
                length: 4,
                landing_pad: 120,
                unwind_ir: BlockId::new(2),
            },
        ];
        let lps = vec![cleanup_lp(1), catch_all_lp(2)];
        let lsda = build_itanium_lsda_with_calls(&sites, &[], &lps, 48);
        assert_contiguous_coverage(&lsda, 48);
        let invoke_entries: Vec<&ItaniumCallSite> = lsda
            .call_sites
            .iter()
            .filter(|cs| cs.landing_pad != 0)
            .collect();
        assert_eq!(invoke_entries.len(), 3);
        assert_eq!(invoke_entries[0].landing_pad, 100);
        assert_eq!(invoke_entries[0].action, 0);
        assert_eq!(invoke_entries[1].landing_pad, 120);
        assert_eq!(invoke_entries[1].action, 0);
        assert_eq!(invoke_entries[2].landing_pad, 120);
        assert_ne!(invoke_entries[2].action, 0);
    }
}
