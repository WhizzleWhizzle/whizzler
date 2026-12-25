//! Final emission: prologue/epilogue, allocator edits, pseudo-instruction
//! expansion and encoding through [`Assembler`].
//!
//! Scratch discipline: `x17` is reserved for this module (large offsets,
//! constants inside edits and pseudos); `x16` is the allocator's scratch and is
//! only used here *inside* a single pseudo instruction (never across edits).

use wz_ir::{AtomicOrder, AtomicRmwOp, BlockId};
use wz_obj::{UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, WinArm64UnwindData};
use wz_regalloc::{
    AllocOutput, Block, Constraint, Edit, Inst, InstPoint, Loc, Operand, PReg, PRegSet,
    PlacedEdit, RegClass, RematKind,
};
use wz_target::{ObjectFormat, OptLevel, Os};

use crate::{CodegenError, FxHashMap, FxHashSet, NounwindSyms, OutlinedFunction};
use crate::enc::asm::AsmScratch;
use crate::enc::{
    A64Inst, AddSubOp, AddrMode, AsmOutput, Assembler, BarrierOpt, CarryOp, CcmpRhs, Cond,
    CondCmpOp, CondSelOp, DataProc1Op, Extend, FpMemSize, FpSize, Gpr, Label, LdStOp,
    LogicImmOp, LogicOp, MemSize, PairMode, PairOp, PoolDst, RegExtend, RelocKind, Shift, Size,
    SymAccess, SymRef, VArr, VReg, VecBinOp, VecIndexedOp, VecUnOp, fp_imm8_from_f32,
    fp_imm8_from_f64, materialize_imm64,
};
use crate::frame::FrameLayout;
use crate::isel::{HelperId, Lowered, ModuleInfo};
use crate::regs::{gpr, vreg};
use crate::unwind::{ResolvedInvokeSite, ShrinkWrapOffsets};
use crate::vcode::{
    AsmDataReg, AsmFpr, AsmGpr, AsmMemOff, AsmRhs, AsmStep, AsmUnOp, CallTgt, InlineAsmData,
    MBase, MBlock, MKind, MemOp, VCode, map_regs,
};

const X16: Gpr = Gpr::IP0;
const X17: Gpr = Gpr::IP1;

/// Finalized emission results for one function.
pub struct EmitOutput {
    pub asm: AsmOutput,
    pub invoke_sites: Vec<ResolvedInvokeSite>,
    /// Sorted, deduplicated byte offsets of every emitted non-`Invoke` `bl`/`blr` in `[0, code_end)`.
    pub non_invoke_call_offsets: Vec<u32>,
    pub epilog_offsets: Vec<u32>,
    pub prolog_setup_nops: usize,
    pub inst_offsets: Vec<(u32, u32)>,
    pub shrink_wrap_offsets: Option<ShrinkWrapOffsets>,
    /// Byte offset where executable instructions end (before any trailing literal pool).
    pub code_end: u32,
    /// Byte offset immediately after the entry prologue (`0` when frameless with no locals or shrink-wrapped).
    pub prolog_end: u32,
    /// Whether this function emitted a jump table (`br` + inline offset table).
    pub has_jump_table: bool,
    /// Whether this function uses callee-saved shrink-wrapping.
    pub has_shrink_wrap: bool,
    /// Whether this function emitted any inline or trailing literal-pool islands.
    pub has_literal_pool: bool,
}

struct PostIndexPlan {
    post_index: Vec<Option<i16>>,
    skip_inst: Vec<bool>,
}

#[derive(Clone, Copy)]
struct SwitchRange {
    lo: u64,
    hi: u64,
    target: MBlock,
}

struct Emitter<'a> {
    a: Assembler,
    vc: &'a VCode,
    alloc: &'a AllocOutput,
    layout: &'a FrameLayout,
    format: ObjectFormat,
    labels: Vec<Label>,
    resolved_target: Vec<usize>,
    next_emitted: Vec<Option<usize>>,
    invoke_sites: Vec<(Label, Label, BlockId, MBlock)>,
    non_invoke_call_labels: Vec<Label>,
    epilog_labels: Vec<Label>,
    slow_epilog_spans: Vec<(Label, Label)>,
    post_index: Vec<Option<i16>>,
    pair_inst: Vec<Option<A64Inst>>,
    copy_dyn_32_sym: Option<SymRef>,
    nounwind_syms: Option<&'a NounwindSyms>,
    noreturn_syms: Option<&'a FxHashSet<u32>>,
    has_inline_asm: bool,
    is_naked: bool,
    dedup_traps: bool,
    opt_cache_enabled: bool,
    min_opt_offset: u32,
    last_trap_imm: Option<u16>,
    last_was_call: bool,
    last_code_block: usize,
    has_jump_table: bool,
    /// Cached `x17 == sp + base` offset valid within the current basic block until any
    /// write to `x17` or `sp`, label bind, branch, call, or opaque pseudo/inline-asm sequence.
    x17_sp_base: Option<i64>,
    /// Per-block GPR immediate cache (`x0..=x30`) for immediate reuse and `xzr` zero stores.
    gpr_imm_cache: [Option<u64>; 31],
    /// Monotonic cursor into `alloc.edits` for `O(1)` sequential `UsePt`/`DefPt` emission.
    edit_cursor: usize,
    /// Per-block spill-slot reload cache `(sp_offset, byte_size, reg)` exclusively for
    /// dedicated regalloc `Edit::Spill` / `Edit::Reload` edits (never user stack slots).
    sp_reload_cache: [Option<(i32, u8, PReg)>; 8],
}

#[allow(dead_code)]
pub fn emit_function(
    mi: &ModuleInfo<'_>,
    l: &Lowered,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    emit_debug: bool,
    patchable_min_prefix: usize,
) -> Result<EmitOutput, CodegenError> {
    emit_function_with_opt(
        mi,
        l,
        alloc,
        layout,
        emit_debug,
        patchable_min_prefix,
        OptLevel::Default,
    )
}

pub fn emit_function_with_opt(
    mi: &ModuleInfo<'_>,
    l: &Lowered,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    emit_debug: bool,
    patchable_min_prefix: usize,
    opt_level: OptLevel,
) -> Result<EmitOutput, CodegenError> {
    emit_function_with_opt_and_nounwind(
        mi,
        l,
        alloc,
        layout,
        emit_debug,
        patchable_min_prefix,
        opt_level,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn emit_function_with_opt_and_nounwind(
    mi: &ModuleInfo<'_>,
    l: &Lowered,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    emit_debug: bool,
    patchable_min_prefix: usize,
    opt_level: OptLevel,
    nounwind_syms: Option<&NounwindSyms>,
) -> Result<EmitOutput, CodegenError> {
    let mut asm_scratch = AsmScratch::default();
    emit_function_with_opt_syms_and_scratch(
        mi,
        l,
        alloc,
        layout,
        emit_debug,
        patchable_min_prefix,
        opt_level,
        nounwind_syms,
        None,
        &mut asm_scratch,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub fn emit_function_with_opt_and_syms(
    mi: &ModuleInfo<'_>,
    l: &Lowered,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    emit_debug: bool,
    patchable_min_prefix: usize,
    opt_level: OptLevel,
    nounwind_syms: Option<&NounwindSyms>,
    noreturn_syms: Option<&FxHashSet<u32>>,
) -> Result<EmitOutput, CodegenError> {
    let mut asm_scratch = AsmScratch::default();
    emit_function_with_opt_syms_and_scratch(
        mi,
        l,
        alloc,
        layout,
        emit_debug,
        patchable_min_prefix,
        opt_level,
        nounwind_syms,
        noreturn_syms,
        &mut asm_scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn emit_function_with_opt_syms_and_scratch(
    mi: &ModuleInfo<'_>,
    l: &Lowered,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    emit_debug: bool,
    patchable_min_prefix: usize,
    opt_level: OptLevel,
    nounwind_syms: Option<&NounwindSyms>,
    noreturn_syms: Option<&FxHashSet<u32>>,
    asm_scratch: &mut AsmScratch,
) -> Result<EmitOutput, CodegenError> {
    let format = mi.m.target.object_format();
    let patchable_min_prefix = if l.is_naked { 0 } else { patchable_min_prefix };
    let skip_opts =
        matches!(opt_level, OptLevel::None | OptLevel::Less) || patchable_min_prefix > 0 || l.is_naked;
    let min_bytes = patchable_min_prefix.next_multiple_of(4) as u32;
    let mut pi_plan = if skip_opts {
        PostIndexPlan {
            post_index: Vec::new(),
            skip_inst: Vec::new(),
        }
    } else {
        compute_post_index_fusion(&l.vcode, alloc)
    };
    let pair_inst = if skip_opts {
        Vec::new()
    } else {
        compute_ldp_stp_pairing(&l.vcode, alloc, layout, &mut pi_plan)
    };
    let dead_remat = if skip_opts {
        Vec::new()
    } else {
        compute_dead_remat_defs(&l.vcode, alloc, &pi_plan.skip_inst)
    };
    let nb = l.vcode.blocks.len();

    // Forward empty jump-only blocks (such as critical-edge split blocks whose phi
    // copies all coalesced to nothing) directly to their final target so loop
    // back-edges never bounce through a trampoline `b`.
    let mut skip_block = vec![false; nb];
    let mut resolved_target: Vec<usize> = (0..nb).collect();
    if !skip_opts {
        let mut empty_jump_target: Vec<Option<usize>> = vec![None; nb];
        let mut empty_edit_cursor = 0usize;
        for (b, slot) in empty_jump_target.iter_mut().enumerate().skip(1) {
            if l.landing_pads.iter().any(|&(m, _)| m as usize == b) {
                continue;
            }
            if let Some(sw) = layout.shrink_wrap
                && (b == sw.slow_bb as usize || b == sw.ret_bb as usize)
            {
                continue;
            }
            let blk = &l.vcode.blocks[b];
            let mut edits_noop = |pt: InstPoint| {
                alloc
                    .peek_edits_from(&mut empty_edit_cursor, pt)
                    .iter()
                    .all(|pe| matches!(pe.edit, Edit::Move { from, to, .. } if from == to))
            };
            if blk.end > blk.start {
                let last_i = blk.end - 1;
                let prefix_empty = (blk.start..last_i).all(|pi| {
                    if !edits_noop(InstPoint::use_pt(Inst(pi)))
                        || !edits_noop(InstPoint::def_pt(Inst(pi)))
                    {
                        return false;
                    }
                    if dead_remat.get(pi as usize).copied().unwrap_or(false) {
                        return true;
                    }
                    match &l.vcode.insts[pi as usize].kind {
                        MKind::Nop => true,
                        MKind::Real(t) => {
                            let allocs = alloc.inst_allocs(Inst(pi));
                            let g = |r: Gpr| gpr(allocs[r.index() as usize]);
                            let v = |r: VReg| vreg(allocs[r.hw() as usize]);
                            is_noop_self_copy(&map_regs(t, &g, &v))
                        }
                        _ => false,
                    }
                });
                if prefix_empty
                    && let MKind::Jump { target } = l.vcode.insts[last_i as usize].kind
                    && target as usize != b
                    && edits_noop(InstPoint::use_pt(Inst(last_i)))
                    && edits_noop(InstPoint::def_pt(Inst(last_i)))
                {
                    *slot = Some(target as usize);
                }
            }
        }
        for b in 1..nb {
            if empty_jump_target[b].is_none() {
                continue;
            }
            let mut cur = b;
            let mut steps = 0usize;
            while let Some(nxt) = empty_jump_target[cur] {
                cur = nxt;
                steps += 1;
                if steps >= nb || cur == b {
                    cur = b;
                    break;
                }
            }
            if cur != b {
                skip_block[b] = true;
                resolved_target[b] = cur;
            }
        }
    }

    // Deduplicate identical landing-pad split blocks (e.g. multiple `Invoke` unwind edges
    // targeting the same IR `LandingPad` that each save `(x0, x1)` to `lp_obj(pad)` and
    // jump to `pad`). Redirecting identical split blocks to a single canonical block removes
    // duplicate trampoline stubs from `__TEXT,__text` AND gives consecutive invokes the same
    // landing-pad offset so `unwind.rs` coalesces their LSDA call-site entries.
    if !skip_opts && !l.landing_pads.is_empty() && patchable_min_prefix == 0 {
        #[derive(PartialEq, Eq, Hash)]
        enum LpStep {
            Edit(Edit),
            Paired(A64Inst),
            Real(A64Inst),
            Mem {
                load: bool,
                op: MemOp,
                base: MBase,
                off: i64,
                volatile: bool,
                zero: bool,
                regs: [Option<PReg>; 2],
            },
            Const {
                dst: PReg,
                bits: u64,
            },
            FConst {
                dst: PReg,
                size: FpSize,
                bits: u64,
            },
            FrameAddr {
                dst: PReg,
                obj: u32,
                addend: i64,
            },
        }
        #[derive(PartialEq, Eq, Hash)]
        struct LpSig {
            pad_ir: u32,
            target: usize,
            steps: Vec<LpStep>,
        }
        let mut seen_lp: FxHashMap<LpSig, usize> = FxHashMap::default();
        for &(m_blk, pad_ir) in &l.landing_pads {
            let b = m_blk as usize;
            if b == 0 || skip_block[b] {
                continue;
            }
            if let Some(sw) = layout.shrink_wrap
                && (b == sw.slow_bb as usize || b == sw.ret_bb as usize)
            {
                continue;
            }
            let blk = &l.vcode.blocks[b];
            if blk.end <= blk.start {
                continue;
            }
            let last_i = blk.end - 1;
            let MKind::Jump { target } = l.vcode.insts[last_i as usize].kind else {
                continue;
            };
            let resolved_tgt = resolved_target[target as usize];
            if resolved_tgt == b {
                continue;
            }
            if !alloc
                .edits_at(InstPoint::def_pt(Inst(last_i)))
                .iter()
                .all(|pe| matches!(pe.edit, Edit::Move { from, to, .. } if from == to))
            {
                continue;
            }
            let mut steps = Vec::new();
            let mut ok = true;
            for pi in blk.start..blk.end {
                let inst = Inst(pi);
                let vi = &l.vcode.insts[pi as usize];
                if emit_debug
                    && vi.ir_inst.is_some()
                    && !matches!(vi.kind, MKind::Args | MKind::FixedDefs | MKind::Nop)
                {
                    ok = false;
                    break;
                }
                if pi_plan.post_index.get(pi as usize).copied().flatten().is_some() {
                    ok = false;
                    break;
                }
                for pe in alloc.edits_at(InstPoint::use_pt(inst)) {
                    if !matches!(pe.edit, Edit::Move { from, to, .. } if from == to) {
                        steps.push(LpStep::Edit(pe.edit));
                    }
                }
                if pi != last_i
                    && !pi_plan.skip_inst.get(pi as usize).copied().unwrap_or(false)
                    && !dead_remat.get(pi as usize).copied().unwrap_or(false)
                {
                    if let Some(paired) = pair_inst.get(pi as usize).copied().flatten() {
                        steps.push(LpStep::Paired(paired));
                    } else {
                        let allocs = alloc.inst_allocs(inst);
                        match &vi.kind {
                            MKind::FixedDefs | MKind::Nop => {}
                            MKind::Real(t) => {
                                let g = |r: Gpr| gpr(allocs[r.index() as usize]);
                                let v = |r: VReg| vreg(allocs[r.hw() as usize]);
                                let mapped = map_regs(t, &g, &v);
                                if matches!(
                                    mapped,
                                    A64Inst::B { .. }
                                        | A64Inst::Bl { .. }
                                        | A64Inst::Br { .. }
                                        | A64Inst::Blr { .. }
                                        | A64Inst::Ret { .. }
                                        | A64Inst::BCond { .. }
                                        | A64Inst::Cbz { .. }
                                        | A64Inst::Tbz { .. }
                                        | A64Inst::Adr { .. }
                                        | A64Inst::Adrp { .. }
                                        | A64Inst::LoadLiteral { .. }
                                        | A64Inst::LoadLiteralFp { .. }
                                ) {
                                    ok = false;
                                    break;
                                }
                                if !is_noop_self_copy(&mapped) {
                                    steps.push(LpStep::Real(mapped));
                                }
                            }
                            MKind::Mem {
                                load,
                                op,
                                base,
                                off,
                                volatile,
                                zero,
                            } => {
                                if *volatile {
                                    ok = false;
                                    break;
                                }
                                steps.push(LpStep::Mem {
                                    load: *load,
                                    op: *op,
                                    base: *base,
                                    off: *off,
                                    volatile: *volatile,
                                    zero: *zero,
                                    regs: [allocs.first().copied(), allocs.get(1).copied()],
                                });
                            }
                            MKind::Const { bits } => {
                                let Some(&dst) = allocs.first() else {
                                    ok = false;
                                    break;
                                };
                                steps.push(LpStep::Const { dst, bits: *bits });
                            }
                            MKind::FConst { size, bits } => {
                                let Some(&dst) = allocs.first() else {
                                    ok = false;
                                    break;
                                };
                                steps.push(LpStep::FConst {
                                    dst,
                                    size: *size,
                                    bits: *bits,
                                });
                            }
                            MKind::FrameAddr { obj, addend } => {
                                let Some(&dst) = allocs.first() else {
                                    ok = false;
                                    break;
                                };
                                steps.push(LpStep::FrameAddr {
                                    dst,
                                    obj: *obj,
                                    addend: *addend,
                                });
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if pi != last_i {
                    for pe in alloc.edits_at(InstPoint::def_pt(inst)) {
                        if !matches!(pe.edit, Edit::Move { from, to, .. } if from == to) {
                            steps.push(LpStep::Edit(pe.edit));
                        }
                    }
                }
            }
            if !ok {
                continue;
            }
            let sig = LpSig {
                pad_ir: pad_ir.raw(),
                target: resolved_tgt,
                steps,
            };
            if let Some(&canon_b) = seen_lp.get(&sig) {
                skip_block[b] = true;
                resolved_target[b] = canon_b;
                for rt in &mut resolved_target {
                    if *rt == b {
                        *rt = canon_b;
                    }
                }
            } else {
                seen_lp.insert(sig, b);
            }
        }
    }

    let mut next_emitted: Vec<Option<usize>> = vec![None; nb];
    let mut nxt_live = None;
    for b in (0..nb).rev() {
        next_emitted[b] = nxt_live;
        if !skip_block[b] {
            nxt_live = Some(b);
        }
    }

    let mut reused_asm = std::mem::take(&mut asm_scratch.asm);
    reused_asm.reset();
    let mut e = Emitter {
        a: reused_asm,
        vc: &l.vcode,
        alloc,
        layout,
        format,
        labels: Vec::new(),
        resolved_target: resolved_target.clone(),
        next_emitted,
        invoke_sites: Vec::new(),
        non_invoke_call_labels: Vec::new(),
        epilog_labels: Vec::new(),
        slow_epilog_spans: Vec::new(),
        post_index: pi_plan.post_index,
        pair_inst,
        copy_dyn_32_sym: mi.copy_dyn_32_sym,
        nounwind_syms,
        noreturn_syms,
        has_inline_asm: l.has_inline_asm,
        is_naked: l.is_naked,
        dedup_traps: true,
        opt_cache_enabled: true,
        min_opt_offset: min_bytes,
        last_trap_imm: None,
        last_was_call: false,
        last_code_block: 0,
        has_jump_table: false,
        x17_sp_base: None,
        gpr_imm_cache: [None; 31],
        edit_cursor: 0,
        sp_reload_cache: [None; 8],
    };
    let mut raw_labels: Vec<Label> = (0..nb).map(|_| e.a.new_label()).collect();
    let mut trap_tail_labels: Vec<Option<Label>> = vec![None; nb];
    if patchable_min_prefix == 0 {
        let mut prev_trap: Option<(usize, u16)> = None;
        let mut collapsed_any = false;
        let mut trap_edit_cursor = 0usize;
        for b in 0..nb {
            if skip_block[b] {
                continue;
            }
            let blk = &l.vcode.blocks[b];
            let is_special = l.landing_pads.iter().any(|&(m, _)| m as usize == b)
                || layout
                    .shrink_wrap
                    .is_some_and(|sw| b == sw.slow_bb as usize || b == sw.ret_bb as usize);
            let single_trap = if !is_special && blk.end > blk.start {
                let last_i = blk.end - 1;
                let prefix_empty = (blk.start..last_i).all(|pi| {
                    let is_nop_or_dead = matches!(l.vcode.insts[pi as usize].kind, MKind::Nop)
                        || dead_remat.get(pi as usize).copied().unwrap_or(false);
                    is_nop_or_dead
                        && alloc
                            .peek_edits_from(&mut trap_edit_cursor, InstPoint::use_pt(Inst(pi)))
                            .is_empty()
                        && alloc
                            .peek_edits_from(&mut trap_edit_cursor, InstPoint::def_pt(Inst(pi)))
                            .is_empty()
                });
                if prefix_empty
                    && let Some(imm) = trap_imm(&l.vcode.insts[last_i as usize].kind)
                    && alloc
                        .peek_edits_from(&mut trap_edit_cursor, InstPoint::use_pt(Inst(last_i)))
                        .is_empty()
                    && alloc
                        .peek_edits_from(&mut trap_edit_cursor, InstPoint::def_pt(Inst(last_i)))
                        .is_empty()
                {
                    Some(imm)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(imm) = single_trap
                && let Some((target_b, prev_imm)) = prev_trap
                && prev_imm == imm
            {
                let t_lbl = *trap_tail_labels[target_b].get_or_insert_with(|| e.a.new_label());
                raw_labels[b] = t_lbl;
                skip_block[b] = true;
                collapsed_any = true;
                continue;
            }
            prev_trap = if blk.end > blk.start {
                let last_i = blk.end - 1;
                if let Some(imm) = trap_imm(&l.vcode.insts[last_i as usize].kind)
                    && alloc
                        .peek_edits_from(&mut trap_edit_cursor, InstPoint::def_pt(Inst(last_i)))
                        .is_empty()
                {
                    Some((b, imm))
                } else {
                    None
                }
            } else {
                None
            };
        }
        if collapsed_any {
            let mut nxt_live = None;
            for b in (0..nb).rev() {
                e.next_emitted[b] = nxt_live;
                if !skip_block[b] {
                    nxt_live = Some(b);
                }
            }
        }
    }
    let mut last_code_block = 0usize;
    let mut last_code_edit_cursor = 0usize;
    for (b, &skipped) in skip_block.iter().enumerate() {
        if skipped {
            continue;
        }
        let blk = &l.vcode.blocks[b];
        let has_emit = (blk.start..blk.end).any(|i| {
            let inst = Inst(i);
            let has_edit = [InstPoint::use_pt(inst), InstPoint::def_pt(inst)]
                .into_iter()
                .any(|pt| {
                    alloc
                        .peek_edits_from(&mut last_code_edit_cursor, pt)
                        .iter()
                        .any(|pe| !matches!(pe.edit, Edit::Move { from, to, .. } if from == to))
                });
            if has_edit {
                return true;
            }
            if pi_plan.skip_inst.get(i as usize).copied().unwrap_or(false)
                || dead_remat.get(i as usize).copied().unwrap_or(false)
            {
                return false;
            }
            match &l.vcode.insts[i as usize].kind {
                MKind::Args | MKind::FixedDefs | MKind::Nop => false,
                MKind::Real(t) => {
                    let allocs = alloc.inst_allocs(inst);
                    let g = |r: Gpr| gpr(allocs[r.index() as usize]);
                    let v = |r: VReg| vreg(allocs[r.hw() as usize]);
                    !is_noop_self_copy(&map_regs(t, &g, &v))
                }
                MKind::Jump { target } => {
                    e.next_emitted[b] != Some(e.resolved_target[*target as usize])
                }
                _ => true,
            }
        });
        if has_emit {
            last_code_block = b;
        }
    }
    e.last_code_block = last_code_block;
    e.labels = (0..nb).map(|b| raw_labels[resolved_target[b]]).collect();

    // Determine single-predecessor fallthrough blocks across which `gpr_imm_cache`
    // and `sp_reload_cache` can safely persist (excluding multi-pred merges, loop
    // headers, `Invoke`, `JumpTable`, `SwitchChain`, landing pads, and shrink-wrap
    // boundaries).
    let mut preserve_cache_into = vec![false; nb];
    let mut resolved_pred_src: Vec<Option<usize>> = vec![None; nb];
    if !skip_opts && patchable_min_prefix == 0 {
        let mut pred_count = vec![0u32; nb];
        let mut pred_blocked = vec![false; nb];
        for (p, &skipped) in skip_block.iter().enumerate() {
            if skipped {
                continue;
            }
            let blk = &l.vcode.blocks[p];
            if blk.end <= blk.start {
                continue;
            }
            let last_kind = &l.vcode.insts[blk.end as usize - 1].kind;
            match last_kind {
                MKind::Jump { target } => {
                    let t = resolved_target[*target as usize];
                    pred_count[t] = pred_count[t].saturating_add(1);
                    resolved_pred_src[t] = Some(p);
                }
                MKind::BrFlags {
                    taken, not_taken, ..
                }
                | MKind::BrZero {
                    taken, not_taken, ..
                }
                | MKind::BrBit {
                    taken, not_taken, ..
                } => {
                    let t0 = resolved_target[*taken as usize];
                    let t1 = resolved_target[*not_taken as usize];
                    pred_count[t0] = pred_count[t0].saturating_add(1);
                    resolved_pred_src[t0] = Some(p);
                    pred_count[t1] = pred_count[t1].saturating_add(1);
                    resolved_pred_src[t1] = Some(p);
                }
                MKind::Invoke { normal, unwind, .. } => {
                    pred_blocked[resolved_target[*normal as usize]] = true;
                    pred_blocked[resolved_target[*unwind as usize]] = true;
                }
                MKind::JumpTable(jt) => {
                    for &(_, t) in &jt.outliers {
                        pred_blocked[resolved_target[t as usize]] = true;
                    }
                    pred_blocked[resolved_target[jt.default as usize]] = true;
                    for &t in &jt.targets {
                        pred_blocked[resolved_target[t as usize]] = true;
                    }
                }
                MKind::SwitchChain(sc) => {
                    for &(_, t) in &sc.cases {
                        pred_blocked[resolved_target[t as usize]] = true;
                    }
                    pred_blocked[resolved_target[sc.default as usize]] = true;
                }
                _ => {
                    for &s in &blk.succs {
                        pred_blocked[resolved_target[s.0 as usize]] = true;
                    }
                }
            }
        }
        for &(m_blk, _) in &l.landing_pads {
            pred_blocked[m_blk as usize] = true;
            pred_blocked[resolved_target[m_blk as usize]] = true;
        }
        if let Some(sw) = layout.shrink_wrap {
            pred_blocked[sw.slow_bb as usize] = true;
            pred_blocked[sw.ret_bb as usize] = true;
        }
        for b in 1..nb {
            if !skip_block[b]
                && !pred_blocked[b]
                && pred_count[b] == 1
                && let Some(p) = resolved_pred_src[b]
                && e.next_emitted[p] == Some(b)
            {
                preserve_cache_into[b] = true;
            }
        }
    }

    let chkstk = mi.helper(HelperId::Chkstk);
    let mut prolog_setup_nops = 0usize;
    let mut prolog_end_lbl: Option<Label> = None;
    let mut slow_prolog_lbl: Option<Label> = None;
    let mut ret_bb_end_lbl: Option<Label> = None;

    if layout.shrink_wrap.is_none() {
        prolog_setup_nops = e.prologue(chkstk);
        let lbl = e.a.new_label();
        e.a.bind(lbl);
        prolog_end_lbl = Some(lbl);
    }
    let mut last_ir_inst: Option<u32> = None;
    let mut emit_loop_err: Option<CodegenError> = None;
    let mut prev_emitted: Option<usize> = None;
    'blocks: for (b, &skipped) in skip_block.iter().enumerate() {
        if skipped {
            continue;
        }
        e.a.bind(e.labels[b]);
        e.x17_sp_base = None;
        e.last_trap_imm = None;
        e.last_was_call = false;
        let keep_caches = preserve_cache_into[b]
            && prev_emitted.is_some()
            && prev_emitted == resolved_pred_src[b];
        if !keep_caches {
            e.gpr_imm_cache = [None; 31];
            e.sp_reload_cache = [None; 8];
        }
        if let Some(sw) = layout.shrink_wrap
            && b == sw.slow_bb as usize
        {
            let lbl = e.a.new_label();
            e.a.bind(lbl);
            slow_prolog_lbl = Some(lbl);
            prolog_setup_nops = e.prologue(chkstk);
        }
        let blk = &l.vcode.blocks[b];
        for i in blk.start..blk.end {
            let inst = Inst(i);
            if let Err(err) = e.edits(InstPoint::use_pt(inst)) {
                emit_loop_err = Some(err);
                break 'blocks;
            }
            if i + 1 == blk.end
                && let Some(t_lbl) = trap_tail_labels[b]
            {
                e.a.bind(t_lbl);
                e.last_trap_imm = None;
                e.last_was_call = false;
                e.gpr_imm_cache = [None; 31];
                e.sp_reload_cache = [None; 8];
            }
            let vi = &l.vcode.insts[i as usize];
            if emit_debug
                && let Some(ir_raw) = vi.ir_inst
                && last_ir_inst != Some(ir_raw)
                && !matches!(vi.kind, MKind::Args | MKind::FixedDefs | MKind::Nop)
            {
                e.a.mark_debug_inst(ir_raw);
                last_ir_inst = Some(ir_raw);
            }
            if !pi_plan.skip_inst.get(i as usize).copied().unwrap_or(false)
                && !dead_remat.get(i as usize).copied().unwrap_or(false)
            {
                if let Some(mut paired) = e.pair_inst.get(i as usize).copied().flatten() {
                    e.last_trap_imm = None;
                    e.last_was_call = false;
                    if e.can_opt_cache()
                        && let A64Inst::LoadStorePair {
                            op: PairOp::StpX | PairOp::StpW,
                            rt,
                            rt2,
                            ..
                        } = &mut paired
                    {
                        if rt.index() < 31 && e.gpr_imm_cache[rt.index() as usize] == Some(0) {
                            *rt = Gpr::ZR;
                        }
                        if rt2.index() < 31 && e.gpr_imm_cache[rt2.index() as usize] == Some(0) {
                            *rt2 = Gpr::ZR;
                        }
                    }
                    e.emit_a64(paired);
                } else {
                    let preserve_cache_on_term = i + 1 == blk.end
                        && e.next_emitted[b].is_some_and(|nxt| preserve_cache_into[nxt]);
                    if let Err(err) =
                        e.inst_with_term_cache(i as usize, b, preserve_cache_on_term)
                    {
                        emit_loop_err = Some(err);
                        break 'blocks;
                    }
                }
            }
            if let Err(err) = e.edits(InstPoint::def_pt(inst)) {
                emit_loop_err = Some(err);
                break 'blocks;
            }
        }
        if let Some(sw) = layout.shrink_wrap
            && b == sw.ret_bb as usize
        {
            let lbl = e.a.new_label();
            e.a.bind(lbl);
            ret_bb_end_lbl = Some(lbl);
        }
        prev_emitted = Some(b);
    }
    if let Some(err) = emit_loop_err {
        asm_scratch.asm = e.a;
        return Err(err);
    }

    // Ensure patchable minimum prefix length (4-byte instruction granularity).
    while e.a.nominal_offset() < min_bytes {
        e.a.emit(A64Inst::Nop);
    }

    if !skip_opts {
        e.a.peephole_zext_and_pair_ldst(min_bytes as usize);
    }
    if !skip_opts && patchable_min_prefix == 0 {
        e.a.peephole_ushr_xtn_to_shrn();
        e.a.peephole_elide_shrn_tst_0x8888_with_cfg(e.invoke_sites.is_empty());
        e.a.peephole_neon_popcnt_mask();
    }
    if patchable_min_prefix == 0
        && format != ObjectFormat::Coff
        && e.layout.frameless
        && e.layout.locals_size == 0
        && e.layout.shrink_wrap.is_none()
        && e.invoke_sites.is_empty()
        && !e.has_inline_asm
    {
        e.a.peephole_tail_merge_mov_ret();
    }
    if !skip_opts && patchable_min_prefix == 0 {
        let allow_b_to_ret = format != ObjectFormat::Coff
            && e.layout.shrink_wrap.is_none()
            && !e.has_inline_asm;
        let allow_elide_noreturn_brk = e.layout.shrink_wrap.is_none();
        e.a.peephole_branch_folding_with_noreturn(
            allow_b_to_ret,
            allow_elide_noreturn_brk,
            e.noreturn_syms,
        );
        e.a.peephole_misc_cleanup();
        e.a.peephole_size_and_bool_cleanup();
        e.a.peephole_adrp_add_ldst_and_cse(&mi.data_sym_aligns);
    }

    let code_end_lbl = e.a.new_label();
    e.a.bind(code_end_lbl);

    let labels = e.labels;
    let pending_invokes = e.invoke_sites;
    let non_invoke_call_labels = e.non_invoke_call_labels;
    let epilog_labels = e.epilog_labels;
    let slow_epilog_spans = e.slow_epilog_spans;
    let has_jump_table = e.has_jump_table;
    let asm_res = e.a.finish_with_scratch(asm_scratch);
    asm_scratch.asm = e.a;
    let mut asm =
        asm_res.map_err(|err| CodegenError::new(format!("wz-arm64: assembler error: {err:?}")))?;

    let code_end = asm.label_offset(code_end_lbl).unwrap_or(asm.code.len() as u32);
    let prolog_end = prolog_end_lbl
        .and_then(|l| asm.label_offset(l))
        .unwrap_or(0);

    let invoke_sites: Vec<ResolvedInvokeSite> = pending_invokes
        .into_iter()
        .map(|(start_lbl, end_lbl, unwind_ir, unwind_m)| {
            let start = asm.label_offset(start_lbl).unwrap_or(0);
            let end = asm.label_offset(end_lbl).unwrap_or(start);
            let landing_pad = asm.label_offset(labels[unwind_m as usize]).unwrap_or(0);
            ResolvedInvokeSite {
                start,
                length: end.saturating_sub(start),
                landing_pad,
                unwind_ir,
            }
        })
        .collect();

    let mut non_invoke_call_offsets: Vec<u32> = non_invoke_call_labels
        .into_iter()
        .filter_map(|lbl| asm.label_offset(lbl))
        .collect();
    non_invoke_call_offsets.sort_unstable();
    non_invoke_call_offsets.dedup();

    let epilog_offsets: Vec<u32> = epilog_labels
        .into_iter()
        .filter_map(|lbl| asm.label_offset(lbl))
        .collect();

    let inst_offsets = std::mem::take(&mut asm.debug_offsets);

    let shrink_wrap_offsets = layout.shrink_wrap.map(|sw| {
        let slow_prolog_offset = slow_prolog_lbl
            .and_then(|l| asm.label_offset(l))
            .unwrap_or(0);
        let ret_start = asm.label_offset(labels[sw.ret_bb as usize]).unwrap_or(0);
        let ret_end = ret_bb_end_lbl
            .and_then(|l| asm.label_offset(l))
            .unwrap_or(ret_start);
        let slow_epilog_ranges = slow_epilog_spans
            .into_iter()
            .filter_map(|(s, e_lbl)| Some((asm.label_offset(s)?, asm.label_offset(e_lbl)?)))
            .collect();
        ShrinkWrapOffsets {
            slow_prolog_offset,
            ret_bb_range: (ret_start, ret_end),
            slow_epilog_ranges,
        }
    });
    asm_scratch.recycle_output(&mut asm);

    let has_literal_pool = asm.pool_islands > 0;
    Ok(EmitOutput {
        asm,
        invoke_sites,
        non_invoke_call_offsets,
        epilog_offsets,
        prolog_setup_nops,
        inst_offsets,
        shrink_wrap_offsets,
        code_end,
        prolog_end,
        has_jump_table,
        has_shrink_wrap: layout.shrink_wrap.is_some(),
        has_literal_pool,
    })
}

impl Emitter<'_> {
    // ----------------------------------------------------------------- frame

    fn prologue(&mut self, chkstk: SymRef) -> usize {
        self.x17_sp_base = None;
        self.gpr_imm_cache = [None; 31];
        self.sp_reload_cache = [None; 8];
        if self.layout.frameless {
            if self.layout.locals_size > 0 {
                self.a.emit(A64Inst::add_imm(
                    AddSubOp::Sub,
                    Size::X,
                    Gpr::SP,
                    Gpr::SP,
                    self.layout.locals_size as u16,
                ));
            }
            return 0;
        }
        let a = &mut self.a;
        let unified = crate::unwind::uses_unified_single_sp_frame(self.layout, self.layout.os);
        if unified || crate::unwind::uses_parallel_frame(self.layout) {
            let csr = self.layout.csr_size;
            let sp_to_fp = if unified {
                self.layout.locals_size + u64::from(csr)
            } else {
                u64::from(csr)
            };
            let total_sub = 16 + sp_to_fp;
            a.emit(A64Inst::add_imm(
                AddSubOp::Sub,
                Size::X,
                Gpr::SP,
                Gpr::SP,
                total_sub as u16,
            ));
            a.emit(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::FP,
                rt2: Gpr::LR,
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: sp_to_fp as i16,
            });
            a.emit(A64Inst::add_imm(
                AddSubOp::Add,
                Size::X,
                Gpr::FP,
                Gpr::SP,
                sp_to_fp as u16,
            ));
            let n_gpr = self.layout.gpr_pairs.len();
            for (k, &(lo, hi)) in self.layout.gpr_pairs.iter().enumerate() {
                let off = sp_to_fp - 16 * (k as u64 + 1);
                a.emit(A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(hi),
                    rt2: Gpr::new(lo),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: off as i16,
                });
            }
            for (m, &(lo, hi)) in self.layout.fpr_pairs.iter().enumerate() {
                let off = sp_to_fp - 16 * ((n_gpr + m) as u64 + 1);
                a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::D,
                    rt: VReg::new(hi),
                    rt2: VReg::new(lo),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: off as i16,
                });
            }
            if unified {
                // `locals_size` was folded into the single `sub sp`, and unified frames
                // guarantee `realign == 0 && !needs_probe()`.
                return 0;
            }
        } else {
            let win_pair_order = self.layout.os == Os::Windows;
            let win_realign_csr = self.layout.os == Os::Windows
                && self.layout.realign > 0
                && self.layout.csr_size > 0;
            a.emit(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::FP,
                rt2: Gpr::LR,
                rn: Gpr::SP,
                mode: PairMode::PreIndex,
                offset: -16,
            });
            if !win_realign_csr {
                a.emit(A64Inst::mov(Size::X, Gpr::FP, Gpr::SP));
            }
            for &(lo, hi) in &self.layout.gpr_pairs {
                let (rt, rt2) = if win_pair_order {
                    (Gpr::new(lo), Gpr::new(hi))
                } else {
                    (Gpr::new(hi), Gpr::new(lo))
                };
                a.emit(A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt,
                    rt2,
                    rn: Gpr::SP,
                    mode: PairMode::PreIndex,
                    offset: -16,
                });
            }
            for &(lo, hi) in &self.layout.fpr_pairs {
                let (rt, rt2) = if win_pair_order {
                    (VReg::new(lo), VReg::new(hi))
                } else {
                    (VReg::new(hi), VReg::new(lo))
                };
                a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::D,
                    rt,
                    rt2,
                    rn: Gpr::SP,
                    mode: PairMode::PreIndex,
                    offset: -16,
                });
            }
            if win_realign_csr {
                // Establish `x29 = sp + csr_size` (pointing at `[caller_x29, x30]`) after CSR pushes
                // so Windows `.xdata` `ADD_FP` restores `sp = x29 - csr_size` before popping CSRs.
                a.emit(A64Inst::add_imm(
                    AddSubOp::Add,
                    Size::X,
                    Gpr::FP,
                    Gpr::SP,
                    self.layout.csr_size as u16,
                ));
            }
        }
        let total = self.layout.locals_size.saturating_add(u64::from(self.layout.realign));
        let mut setup_nops = 0usize;
        if self.layout.needs_probe() {
            if self.layout.os == Os::Windows {
                // Windows ARM64 probe protocol (spec 05 §7.1):
                // `mov x15, #(total / 16); bl __chkstk; sub sp, sp, x15, lsl #4`.
                let units = total / 16;
                let seq = materialize_imm64(Gpr::new(15), units, Size::X);
                for i in seq.iter() {
                    a.emit(*i);
                }
                a.bl_sym(chkstk, 0);
                setup_nops = seq.len() + 1;
                a.emit(A64Inst::AddSubExtended {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: Gpr::SP,
                    rn: Gpr::SP,
                    rm: Gpr::new(15),
                    extend: Extend::Uxtx,
                    amount: 4,
                });
            } else {
                // Darwin probe protocol: size in bytes in x9; ___chkstk_darwin touches
                // every page below sp. Do not reuse x9 after the call: statically linked
                // `___chkstk_darwin_probe` implementations decrement x9 in place during
                // their 4 KiB page loop, leaving x9 <= 0x1000 on return.
                for i in materialize_imm64(Gpr::new(9), total, Size::X).iter() {
                    a.emit(*i);
                }
                a.bl_sym(chkstk, 0);
                if total & 0xfff == 0 && (total >> 12) < 4096 {
                    a.emit(A64Inst::AddSubImm {
                        op: AddSubOp::Sub,
                        size: Size::X,
                        rd: Gpr::SP,
                        rn: Gpr::SP,
                        imm12: (total >> 12) as u16,
                        lsl12: true,
                    });
                } else {
                    for i in materialize_imm64(X17, total, Size::X).iter() {
                        a.emit(*i);
                    }
                    a.emit(A64Inst::AddSubExtended {
                        op: AddSubOp::Sub,
                        size: Size::X,
                        rd: Gpr::SP,
                        rn: Gpr::SP,
                        rm: X17,
                        extend: Extend::Uxtx,
                        amount: 0,
                    });
                }
            }
        } else if total > 0 {
            if total < 4096 {
                a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, total as u16));
            } else if total & 0xfff == 0 && (total >> 12) < 4096 {
                a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: Gpr::SP,
                    rn: Gpr::SP,
                    imm12: (total >> 12) as u16,
                    lsl12: true,
                });
            } else {
                let seq = materialize_imm64(X17, total, Size::X);
                setup_nops = seq.len();
                for i in seq.iter() {
                    a.emit(*i);
                }
                a.emit(A64Inst::AddSubExtended {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: Gpr::SP,
                    rn: Gpr::SP,
                    rm: X17,
                    extend: Extend::Uxtx,
                    amount: 0,
                });
            }
        }
        if self.layout.realign > 0 {
            let mask = !(u64::from(self.layout.realign) - 1);
            // `and` (immediate) reads XZR for register 31, so go through x17.
            a.emit(A64Inst::mov(Size::X, X17, Gpr::SP));
            a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, Gpr::SP, X17, mask).expect("alignment mask"));
        }
        setup_nops
    }

    /// Tears down the stack frame (if any) without emitting the final `ret`/branch,
    /// returning the slow-path epilogue start label when shrink-wrapping is active.
    fn epilogue_teardown(&mut self, b: usize) -> Option<Label> {
        self.x17_sp_base = None;
        self.gpr_imm_cache = [None; 31];
        self.sp_reload_cache = [None; 8];
        if let Some(sw) = self.layout.shrink_wrap
            && b == sw.ret_bb as usize
        {
            return None;
        }
        let ep_lbl = self.a.new_label();
        self.a.bind(ep_lbl);
        self.epilog_labels.push(ep_lbl);
        if self.layout.frameless {
            if self.layout.locals_size > 0 {
                self.a.emit(A64Inst::add_imm(
                    AddSubOp::Add,
                    Size::X,
                    Gpr::SP,
                    Gpr::SP,
                    self.layout.locals_size as u16,
                ));
            }
            return None;
        }
        let a = &mut self.a;
        let csr = self.layout.csr_size;
        let unified = crate::unwind::uses_unified_single_sp_frame(self.layout, self.layout.os);
        if unified || crate::unwind::uses_parallel_frame(self.layout) {
            if self.layout.can_pop_csr_via_sp_post_index() && !self.has_inline_asm {
                for &(lo, hi) in self.layout.fpr_pairs.iter().rev() {
                    a.emit(A64Inst::LoadStorePairFp {
                        load: true,
                        size: FpMemSize::D,
                        rt: VReg::new(hi),
                        rt2: VReg::new(lo),
                        rn: Gpr::SP,
                        mode: PairMode::PostIndex,
                        offset: 16,
                    });
                }
                for &(lo, hi) in self.layout.gpr_pairs.iter().rev() {
                    a.emit(A64Inst::LoadStorePair {
                        op: PairOp::LdpX,
                        rt: Gpr::new(hi),
                        rt2: Gpr::new(lo),
                        rn: Gpr::SP,
                        mode: PairMode::PostIndex,
                        offset: 16,
                    });
                }
                a.emit(A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::FP,
                    rt2: Gpr::LR,
                    rn: Gpr::SP,
                    mode: PairMode::PostIndex,
                    offset: 16,
                });
            } else {
                let n_gpr = self.layout.gpr_pairs.len();
                for (m, &(lo, hi)) in self.layout.fpr_pairs.iter().enumerate().rev() {
                    let off = -16 * ((n_gpr + m) as i16 + 1);
                    a.emit(A64Inst::LoadStorePairFp {
                        load: true,
                        size: FpMemSize::D,
                        rt: VReg::new(hi),
                        rt2: VReg::new(lo),
                        rn: Gpr::FP,
                        mode: PairMode::Offset,
                        offset: off,
                    });
                }
                for (k, &(lo, hi)) in self.layout.gpr_pairs.iter().enumerate().rev() {
                    let off = -16 * (k as i16 + 1);
                    a.emit(A64Inst::LoadStorePair {
                        op: PairOp::LdpX,
                        rt: Gpr::new(hi),
                        rt2: Gpr::new(lo),
                        rn: Gpr::FP,
                        mode: PairMode::Offset,
                        offset: off,
                    });
                }
                if unified && self.layout.can_restore_fp_via_sp_offset() && !self.has_inline_asm {
                    let sp_to_fp = self.layout.locals_size + u64::from(csr);
                    let total_sub = 16 + sp_to_fp;
                    a.emit(A64Inst::LoadStorePair {
                        op: PairOp::LdpX,
                        rt: Gpr::FP,
                        rt2: Gpr::LR,
                        rn: Gpr::SP,
                        mode: PairMode::Offset,
                        offset: sp_to_fp as i16,
                    });
                    a.emit(A64Inst::add_imm(
                        AddSubOp::Add,
                        Size::X,
                        Gpr::SP,
                        Gpr::SP,
                        total_sub as u16,
                    ));
                } else {
                    // Restore `sp` strictly after all `[x29, #-off]` CSR restores so `sp` stays
                    // below every CSR slot (max 144 B > 128 B Darwin red zone).
                    a.emit(A64Inst::mov(Size::X, Gpr::SP, Gpr::FP));
                    a.emit(A64Inst::LoadStorePair {
                        op: PairOp::LdpX,
                        rt: Gpr::FP,
                        rt2: Gpr::LR,
                        rn: Gpr::SP,
                        mode: PairMode::PostIndex,
                        offset: 16,
                    });
                }
            }
        } else {
            let win_pair_order = self.layout.os == Os::Windows;
            if csr == 0 {
                if !(self.layout.can_elide_epilogue_mov_sp_fp() && !self.has_inline_asm) {
                    a.emit(A64Inst::mov(Size::X, Gpr::SP, Gpr::FP));
                }
            } else {
                a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::FP, csr as u16));
            }
            for &(lo, hi) in self.layout.fpr_pairs.iter().rev() {
                let (rt, rt2) = if win_pair_order {
                    (VReg::new(lo), VReg::new(hi))
                } else {
                    (VReg::new(hi), VReg::new(lo))
                };
                a.emit(A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::D,
                    rt,
                    rt2,
                    rn: Gpr::SP,
                    mode: PairMode::PostIndex,
                    offset: 16,
                });
            }
            for &(lo, hi) in self.layout.gpr_pairs.iter().rev() {
                let (rt, rt2) = if win_pair_order {
                    (Gpr::new(lo), Gpr::new(hi))
                } else {
                    (Gpr::new(hi), Gpr::new(lo))
                };
                a.emit(A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt,
                    rt2,
                    rn: Gpr::SP,
                    mode: PairMode::PostIndex,
                    offset: 16,
                });
            }
            a.emit(A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::FP,
                rt2: Gpr::LR,
                rn: Gpr::SP,
                mode: PairMode::PostIndex,
                offset: 16,
            });
        }
        if self.layout.shrink_wrap.is_some() {
            Some(ep_lbl)
        } else {
            None
        }
    }

    fn epilogue(&mut self, b: usize) {
        let sw_ep_lbl = self.epilogue_teardown(b);
        self.a.emit(A64Inst::ret());
        self.x17_sp_base = None;
        self.gpr_imm_cache = [None; 31];
        self.sp_reload_cache = [None; 8];
        if let Some(ep_lbl) = sw_ep_lbl {
            let ep_end = self.a.new_label();
            self.a.bind(ep_end);
            self.slow_epilog_spans.push((ep_lbl, ep_end));
        }
    }

    // ------------------------------------------------------------- helpers

    #[inline]
    fn is_nounwind_sym(&self, sym: SymRef) -> bool {
        self.nounwind_syms.is_some_and(|set| set.contains(sym))
    }

    #[inline]
    fn record_non_invoke_call(&mut self) {
        let lbl = self.a.new_label();
        self.a.bind(lbl);
        self.non_invoke_call_labels.push(lbl);
    }

    #[inline]
    fn emit_a64(&mut self, inst: A64Inst) {
        if !self.a.is_pinned() && is_noop_self_copy(&inst) {
            return;
        }
        if is_a64_call(&inst) {
            self.record_non_invoke_call();
        }
        if a64_writes_x17_or_sp(&inst) {
            self.x17_sp_base = None;
        }
        self.invalidate_gpr_imm_cache(&inst);
        self.invalidate_sp_reload_cache(&inst);
        self.a.emit(inst);
    }

    #[inline]
    fn sp_reload_cache_clear_reg(&mut self, reg: PReg) {
        for slot in &mut self.sp_reload_cache {
            if let Some((_, _, r)) = *slot
                && r == reg
            {
                *slot = None;
            }
        }
    }

    #[inline]
    fn sp_reload_cache_clear_gpr(&mut self, r: Gpr) {
        if r.is_sp() {
            self.sp_reload_cache = [None; 8];
        } else if r.index() < 31 {
            self.sp_reload_cache_clear_reg(crate::regs::px(r.index()));
        }
    }

    #[inline]
    fn sp_reload_cache_clear_vec(&mut self, r: VReg) {
        self.sp_reload_cache_clear_reg(crate::regs::pv(r.hw() as u8));
    }

    #[inline]
    fn sp_reload_cache_evict_range(&mut self, off: i32, sz: u8) {
        let b0 = i64::from(off);
        let b1 = b0 + i64::from(sz);
        for slot in &mut self.sp_reload_cache {
            if let Some((c_off, c_sz, _)) = *slot {
                let a0 = i64::from(c_off);
                let a1 = a0 + i64::from(c_sz);
                if a0 < b1 && b0 < a1 {
                    *slot = None;
                }
            }
        }
    }

    #[inline]
    fn sp_reload_cache_record(&mut self, off: i32, sz: u8, reg: PReg) {
        self.sp_reload_cache_evict_range(off, sz);
        if !self.can_opt_cache() || self.a.is_pinned() {
            return;
        }
        if !crate::regs::is_vec(reg) && (reg.0 == X17.index() || reg.0 >= 31) {
            return;
        }
        self.sp_reload_cache_clear_reg(reg);
        if let Some(empty) = self.sp_reload_cache.iter_mut().find(|s| s.is_none()) {
            *empty = Some((off, sz, reg));
        } else {
            self.sp_reload_cache.rotate_left(1);
            self.sp_reload_cache[7] = Some((off, sz, reg));
        }
    }

    #[inline]
    fn sp_reload_cache_lookup(&self, off: i32, sz: u8, dst: PReg) -> Option<PReg> {
        if !self.can_opt_cache() || self.a.is_pinned() {
            return None;
        }
        let want_vec = crate::regs::is_vec(dst);
        if !want_vec && dst.0 >= 31 {
            return None;
        }
        for entry in self.sp_reload_cache.iter().flatten() {
            let (c_off, c_sz, c_reg) = *entry;
            if c_off == off && c_sz == sz && crate::regs::is_vec(c_reg) == want_vec {
                return Some(c_reg);
            }
        }
        None
    }

    #[inline]
    fn is_frame_or_sp_base(rn: Gpr) -> bool {
        rn.is_sp() || rn == Gpr::FP || rn == X17
    }

    fn invalidate_sp_reload_cache(&mut self, inst: &A64Inst) {
        match *inst {
            A64Inst::AddSubImm { rd, .. }
            | A64Inst::AddSubShifted { rd, .. }
            | A64Inst::AddSubExtended { rd, .. }
            | A64Inst::AddSubCarry { rd, .. }
            | A64Inst::LogicalShifted { rd, .. }
            | A64Inst::LogicalImm { rd, .. }
            | A64Inst::MovWide { rd, .. }
            | A64Inst::DataProc3 { rd, .. }
            | A64Inst::DataProc2 { rd, .. }
            | A64Inst::DataProc1 { rd, .. }
            | A64Inst::Bitfield { rd, .. }
            | A64Inst::Extr { rd, .. }
            | A64Inst::CondSelect { rd, .. }
            | A64Inst::Adr { rd, .. }
            | A64Inst::Adrp { rd, .. }
            | A64Inst::LoadLiteral { rt: rd, .. }
            | A64Inst::FmovToGpr { rd, .. }
            | A64Inst::FmovToGprHigh { rd, .. }
            | A64Inst::FpToInt { rd, .. }
            | A64Inst::VecUmov { rd, .. }
            | A64Inst::VecSmov { rd, .. }
            | A64Inst::Mrs { rt: rd, .. } => self.sp_reload_cache_clear_gpr(rd),
            A64Inst::LoadStore { op, rt, rn, mode } => {
                let is_store = matches!(
                    op,
                    LdStOp::Strb | LdStOp::Strh | LdStOp::StrW | LdStOp::StrX
                );
                if is_store && Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                if !is_store {
                    self.sp_reload_cache_clear_gpr(rt);
                }
                if matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)) {
                    self.sp_reload_cache_clear_gpr(rn);
                }
            }
            A64Inst::LoadStoreFp {
                load,
                rt,
                rn,
                mode,
                ..
            } => {
                if !load && Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                if load {
                    self.sp_reload_cache_clear_vec(rt);
                }
                if matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)) {
                    self.sp_reload_cache_clear_gpr(rn);
                }
            }
            A64Inst::Prfm { .. } => {}
            A64Inst::LoadStorePair {
                op,
                rt,
                rt2,
                rn,
                mode,
                ..
            } => {
                let is_store = matches!(op, PairOp::StpW | PairOp::StpX);
                if is_store && Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                if !is_store {
                    self.sp_reload_cache_clear_gpr(rt);
                    self.sp_reload_cache_clear_gpr(rt2);
                }
                if matches!(mode, PairMode::PreIndex | PairMode::PostIndex) {
                    self.sp_reload_cache_clear_gpr(rn);
                }
            }
            A64Inst::LoadStorePairFp {
                load,
                rt,
                rt2,
                rn,
                mode,
                ..
            } => {
                if !load && Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                if load {
                    self.sp_reload_cache_clear_vec(rt);
                    self.sp_reload_cache_clear_vec(rt2);
                }
                if matches!(mode, PairMode::PreIndex | PairMode::PostIndex) {
                    self.sp_reload_cache_clear_gpr(rn);
                }
            }
            A64Inst::LoadExclusive { rt, .. }
            | A64Inst::LoadAcquire { rt, .. }
            | A64Inst::LoadAcquireRcpc { rt, .. } => {
                self.sp_reload_cache_clear_gpr(rt);
            }
            A64Inst::StoreExclusive { rs, rn, .. }
            | A64Inst::StoreExclusivePair { rs, rn, .. } => {
                if Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                self.sp_reload_cache_clear_gpr(rs);
            }
            A64Inst::StoreRelease { rn, .. } => {
                if Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                }
            }
            A64Inst::LoadExclusivePair { rt, rt2, .. } => {
                self.sp_reload_cache_clear_gpr(rt);
                self.sp_reload_cache_clear_gpr(rt2);
            }
            A64Inst::VecLdSt1 {
                load,
                rt,
                regs,
                rn,
                post,
                ..
            } => {
                if !load && Self::is_frame_or_sp_base(rn) {
                    self.sp_reload_cache = [None; 8];
                    return;
                }
                if load {
                    for k in 0..regs {
                        self.sp_reload_cache_clear_reg(crate::regs::pv(
                            ((rt.hw() + u32::from(k)) % 32) as u8,
                        ));
                    }
                }
                if post.is_some() {
                    self.sp_reload_cache_clear_gpr(rn);
                }
            }
            A64Inst::LoadLiteralFp { rt: rd, .. }
            | A64Inst::FpUnary { rd, .. }
            | A64Inst::FpCvt { rd, .. }
            | A64Inst::FpBinary { rd, .. }
            | A64Inst::FpTernary { rd, .. }
            | A64Inst::FpCsel { rd, .. }
            | A64Inst::FpMovImm { rd, .. }
            | A64Inst::FmovFromGpr { rd, .. }
            | A64Inst::FmovFromGprHigh { rd, .. }
            | A64Inst::IntToFp { rd, .. }
            | A64Inst::VecBinary { rd, .. }
            | A64Inst::VecIndexed { rd, .. }
            | A64Inst::VecUnary { rd, .. }
            | A64Inst::VecAcross { rd, .. }
            | A64Inst::VecShiftImm { rd, .. }
            | A64Inst::VecDupElement { rd, .. }
            | A64Inst::VecDupGpr { rd, .. }
            | A64Inst::VecInsGpr { rd, .. }
            | A64Inst::VecInsElement { rd, .. }
            | A64Inst::VecExt { rd, .. }
            | A64Inst::VecTbl { rd, .. }
            | A64Inst::VecMovi { rd, .. }
            | A64Inst::VecFmovImm { rd, .. }
            | A64Inst::Crypto2 { rd, .. }
            | A64Inst::Crypto3 { rd, .. } => self.sp_reload_cache_clear_vec(rd),
            A64Inst::CondCompare { .. }
            | A64Inst::Clrex
            | A64Inst::Barrier { .. }
            | A64Inst::Isb
            | A64Inst::Sb
            | A64Inst::FpCmp { .. }
            | A64Inst::Nop
            | A64Inst::Hint { .. }
            | A64Inst::Msr { .. }
            | A64Inst::MsrImm { .. } => {}
            A64Inst::Cas { .. }
            | A64Inst::Casp { .. }
            | A64Inst::AtomicRmw { .. }
            | A64Inst::LoadStorePairOrdered { .. }
            | A64Inst::AtomicPair128 { .. }
            | A64Inst::B { .. }
            | A64Inst::Bl { .. }
            | A64Inst::Br { .. }
            | A64Inst::Blr { .. }
            | A64Inst::Ret { .. }
            | A64Inst::BCond { .. }
            | A64Inst::Cbz { .. }
            | A64Inst::Tbz { .. }
            | A64Inst::Brk { .. }
            | A64Inst::Udf { .. }
            | A64Inst::Svc { .. }
            | A64Inst::RawWord(_) => {
                self.sp_reload_cache = [None; 8];
            }
        }
    }

    fn invalidate_gpr_imm_cache(&mut self, inst: &A64Inst) {
        let clear = |cache: &mut [Option<u64>; 31], r: Gpr| {
            let idx = r.index() as usize;
            if idx < 31 {
                cache[idx] = None;
            }
        };
        match *inst {
            A64Inst::AddSubImm { rd, .. }
            | A64Inst::AddSubShifted { rd, .. }
            | A64Inst::AddSubExtended { rd, .. }
            | A64Inst::AddSubCarry { rd, .. }
            | A64Inst::LogicalShifted { rd, .. }
            | A64Inst::LogicalImm { rd, .. }
            | A64Inst::MovWide { rd, .. }
            | A64Inst::DataProc3 { rd, .. }
            | A64Inst::DataProc2 { rd, .. }
            | A64Inst::DataProc1 { rd, .. }
            | A64Inst::Bitfield { rd, .. }
            | A64Inst::Extr { rd, .. }
            | A64Inst::CondSelect { rd, .. }
            | A64Inst::Adr { rd, .. }
            | A64Inst::Adrp { rd, .. }
            | A64Inst::LoadLiteral { rt: rd, .. }
            | A64Inst::FmovToGpr { rd, .. }
            | A64Inst::FmovToGprHigh { rd, .. }
            | A64Inst::FpToInt { rd, .. }
            | A64Inst::VecUmov { rd, .. }
            | A64Inst::VecSmov { rd, .. }
            | A64Inst::Mrs { rt: rd, .. } => clear(&mut self.gpr_imm_cache, rd),
            A64Inst::LoadStore { op, rt, rn, mode } => {
                if !matches!(
                    op,
                    LdStOp::Strb | LdStOp::Strh | LdStOp::StrW | LdStOp::StrX
                ) {
                    clear(&mut self.gpr_imm_cache, rt);
                }
                if matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)) {
                    clear(&mut self.gpr_imm_cache, rn);
                }
            }
            A64Inst::LoadStoreFp { rn, mode, .. } => {
                if matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)) {
                    clear(&mut self.gpr_imm_cache, rn);
                }
            }
            A64Inst::Prfm { .. } => {}
            A64Inst::LoadStorePair {
                op,
                rt,
                rt2,
                rn,
                mode,
                ..
            } => {
                if !matches!(op, PairOp::StpW | PairOp::StpX) {
                    clear(&mut self.gpr_imm_cache, rt);
                    clear(&mut self.gpr_imm_cache, rt2);
                }
                if matches!(mode, PairMode::PreIndex | PairMode::PostIndex) {
                    clear(&mut self.gpr_imm_cache, rn);
                }
            }
            A64Inst::LoadStorePairFp { rn, mode, .. } => {
                if matches!(mode, PairMode::PreIndex | PairMode::PostIndex) {
                    clear(&mut self.gpr_imm_cache, rn);
                }
            }
            A64Inst::LoadExclusive { rt, .. }
            | A64Inst::LoadAcquire { rt, .. }
            | A64Inst::LoadAcquireRcpc { rt, .. } => {
                clear(&mut self.gpr_imm_cache, rt);
            }
            A64Inst::StoreExclusive { rs, .. } | A64Inst::StoreExclusivePair { rs, .. } => {
                clear(&mut self.gpr_imm_cache, rs);
            }
            A64Inst::LoadExclusivePair { rt, rt2, .. } => {
                clear(&mut self.gpr_imm_cache, rt);
                clear(&mut self.gpr_imm_cache, rt2);
            }
            A64Inst::VecLdSt1 { rn, post, .. } => {
                if post.is_some() {
                    clear(&mut self.gpr_imm_cache, rn);
                }
            }
            A64Inst::CondCompare { .. }
            | A64Inst::StoreRelease { .. }
            | A64Inst::Clrex
            | A64Inst::Barrier { .. }
            | A64Inst::Isb
            | A64Inst::Sb
            | A64Inst::LoadLiteralFp { .. }
            | A64Inst::FpUnary { .. }
            | A64Inst::FpCvt { .. }
            | A64Inst::FpBinary { .. }
            | A64Inst::FpTernary { .. }
            | A64Inst::FpCmp { .. }
            | A64Inst::FpCsel { .. }
            | A64Inst::FpMovImm { .. }
            | A64Inst::FmovFromGpr { .. }
            | A64Inst::FmovFromGprHigh { .. }
            | A64Inst::IntToFp { .. }
            | A64Inst::VecBinary { .. }
            | A64Inst::VecIndexed { .. }
            | A64Inst::VecUnary { .. }
            | A64Inst::VecAcross { .. }
            | A64Inst::VecShiftImm { .. }
            | A64Inst::VecDupElement { .. }
            | A64Inst::VecDupGpr { .. }
            | A64Inst::VecInsGpr { .. }
            | A64Inst::VecInsElement { .. }
            | A64Inst::VecExt { .. }
            | A64Inst::VecTbl { .. }
            | A64Inst::VecMovi { .. }
            | A64Inst::VecFmovImm { .. }
            | A64Inst::Crypto2 { .. }
            | A64Inst::Crypto3 { .. }
            | A64Inst::Nop
            | A64Inst::Hint { .. }
            | A64Inst::Msr { .. }
            | A64Inst::MsrImm { .. } => {}
            A64Inst::Cas { .. }
            | A64Inst::Casp { .. }
            | A64Inst::AtomicRmw { .. }
            | A64Inst::LoadStorePairOrdered { .. }
            | A64Inst::AtomicPair128 { .. }
            | A64Inst::B { .. }
            | A64Inst::Bl { .. }
            | A64Inst::Br { .. }
            | A64Inst::Blr { .. }
            | A64Inst::Ret { .. }
            | A64Inst::BCond { .. }
            | A64Inst::Cbz { .. }
            | A64Inst::Tbz { .. }
            | A64Inst::Brk { .. }
            | A64Inst::Udf { .. }
            | A64Inst::Svc { .. }
            | A64Inst::RawWord(_) => {
                self.gpr_imm_cache = [None; 31];
            }
        }
    }

    #[inline]
    fn can_opt_cache(&self) -> bool {
        self.opt_cache_enabled && self.a.nominal_offset() >= self.min_opt_offset
    }

    #[inline]
    fn can_dedup_trap(&self) -> bool {
        self.dedup_traps && self.a.nominal_offset() >= self.min_opt_offset
    }

    fn imm(&mut self, rd: Gpr, v: u64) {
        if self.can_opt_cache() && rd.index() < 31 {
            let ri = rd.index() as usize;
            if self.gpr_imm_cache[ri] == Some(v) {
                return;
            }
            let seq = materialize_imm64(rd, v, Size::X);
            if seq.len() >= 2
                && let Some(src_idx) = self.gpr_imm_cache.iter().position(|&c| c == Some(v))
            {
                self.emit_a64(A64Inst::mov(Size::X, rd, Gpr::new(src_idx as u8)));
                self.gpr_imm_cache[ri] = Some(v);
                return;
            }
            for i in seq.iter() {
                self.emit_a64(*i);
            }
            self.gpr_imm_cache[ri] = Some(v);
            return;
        }
        for i in materialize_imm64(rd, v, Size::X).iter() {
            self.emit_a64(*i);
        }
    }

    /// `rd = base + off` (no flags; uses `x17` for large offsets).
    fn add_off(&mut self, rd: Gpr, base: Gpr, off: i64) {
        let m = off.unsigned_abs();
        let op = if off < 0 { AddSubOp::Sub } else { AddSubOp::Add };
        if m < 4096 {
            self.emit_a64(A64Inst::add_imm(op, Size::X, rd, base, m as u16));
        } else if m & 0xfff == 0 && m >> 12 < 4096 {
            self.emit_a64(A64Inst::AddSubImm {
                op,
                size: Size::X,
                rd,
                rn: base,
                imm12: (m >> 12) as u16,
                lsl12: true,
            });
        } else {
            self.imm(X17, off as u64);
            self.emit_a64(A64Inst::AddSubExtended {
                op: AddSubOp::Add,
                size: Size::X,
                rd,
                rn: base,
                rm: X17,
                extend: Extend::Uxtx,
                amount: 0,
            });
        }
    }

    /// Addressing base and mode for an access of `bytes` at `base + off` (may set up `x17`
    /// and cache/reuse `self.x17_sp_base` across a 512B window for large unaligned `sp` offsets).
    fn addr(&mut self, base: Gpr, bytes: u32, off: i64) -> (Gpr, AddrMode) {
        let b = i64::from(bytes);
        if off >= 0 && off % b == 0 && off / b <= 4095 {
            (base, AddrMode::Scaled(off as u32))
        } else if (-256..=255).contains(&off) {
            (base, AddrMode::Unscaled(off as i16))
        } else if base.is_sp() && off >= 0 {
            if let Some(cached_base) = self.x17_sp_base
                && let Some(delta) = off.checked_sub(cached_base)
                && (-256..=255).contains(&delta)
            {
                return (X17, AddrMode::Unscaled(delta as i16));
            }
            let base_off = off & !0xff;
            let delta = off - base_off;
            debug_assert!((0..=255).contains(&delta));
            let m = base_off as u64;
            if m < 4096 {
                self.a
                    .emit(A64Inst::add_imm(AddSubOp::Add, Size::X, X17, Gpr::SP, m as u16));
            } else if m & 0xfff == 0 && (m >> 12) < 4096 {
                self.a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Add,
                    size: Size::X,
                    rd: X17,
                    rn: Gpr::SP,
                    imm12: (m >> 12) as u16,
                    lsl12: true,
                });
            } else {
                self.imm(X17, m);
                self.a.emit(A64Inst::AddSubExtended {
                    op: AddSubOp::Add,
                    size: Size::X,
                    rd: X17,
                    rn: Gpr::SP,
                    rm: X17,
                    extend: Extend::Uxtx,
                    amount: 0,
                });
            }
            self.x17_sp_base = Some(base_off);
            self.gpr_imm_cache[X17.index() as usize] = None;
            self.sp_reload_cache_clear_gpr(X17);
            (X17, AddrMode::Unscaled(delta as i16))
        } else {
            self.imm(X17, off as u64);
            (
                base,
                AddrMode::Reg {
                    rm: X17,
                    extend: RegExtend::Lsl,
                    shifted: false,
                },
            )
        }
    }

    fn ldst(&mut self, op: MemOp, load: bool, reg: PReg, base: Gpr, off: i64) {
        let (eff_base, mode) = self.addr(base, op.bytes(), off);
        match op {
            MemOp::Int(o) => {
                let mut rt = gpr(reg);
                if !load
                    && self.can_opt_cache()
                    && !self.a.is_pinned()
                    && matches!(
                        o,
                        LdStOp::Strb | LdStOp::Strh | LdStOp::StrW | LdStOp::StrX
                    )
                    && rt.index() < 31
                    && self.gpr_imm_cache[rt.index() as usize] == Some(0)
                {
                    rt = Gpr::ZR;
                }
                self.emit_a64(A64Inst::ldst(o, rt, eff_base, mode));
            }
            MemOp::Fp(size) => self.emit_a64(A64Inst::LoadStoreFp {
                load,
                size,
                rt: vreg(reg),
                rn: eff_base,
                mode,
            }),
        }
    }

    fn spill_off(&self, slot: wz_regalloc::SpillSlot) -> i64 {
        let d = &self.alloc.spill_slots.slots[slot.index()];
        (self.layout.spill_base as i64).wrapping_add(i64::from(d.offset))
    }

    fn class_memop(class: RegClass, load: bool) -> MemOp {
        if class == RegClass::Gpr64 {
            MemOp::Int(if load { LdStOp::LdrX } else { LdStOp::StrX })
        } else {
            MemOp::Fp(FpMemSize::Q)
        }
    }

    fn fconst(&mut self, rd: VReg, size: FpSize, bits: u64) {
        self.sp_reload_cache_clear_vec(rd);
        if size == FpSize::H {
            let bits16 = bits & 0xffff;
            if bits16 == 0 {
                self.a.emit(A64Inst::FmovFromGpr {
                    size: FpSize::S,
                    int_size: Size::W,
                    rd,
                    rn: Gpr::ZR,
                });
            } else {
                self.imm(X17, bits16);
                self.a.emit(A64Inst::FmovFromGpr {
                    size: FpSize::S,
                    int_size: Size::W,
                    rd,
                    rn: X17,
                });
            }
            return;
        }
        if bits == 0 {
            self.a.emit(A64Inst::FmovFromGpr {
                size,
                int_size: if size == FpSize::S { Size::W } else { Size::X },
                rd,
                rn: Gpr::ZR,
            });
            return;
        }
        let imm8 = if size == FpSize::S {
            fp_imm8_from_f32(f32::from_bits(bits as u32))
        } else {
            fp_imm8_from_f64(f64::from_bits(bits))
        };
        if let Some(imm8) = imm8 {
            self.a.emit(A64Inst::FpMovImm { size, rd, imm8 });
        } else {
            match size {
                FpSize::S => self.a.load_literal(PoolDst::S(rd), u128::from(bits as u32)),
                FpSize::D => self.a.load_literal(PoolDst::D(rd), u128::from(bits)),
                FpSize::H => unreachable!(),
            }
        }
    }

    fn sym_addr(&mut self, rd: Gpr, sym: SymRef, addend: i64, got: bool) {
        if gpr_is_x17_or_sp(rd) {
            self.x17_sp_base = None;
        }
        if rd.index() < 31 {
            self.gpr_imm_cache[rd.index() as usize] = None;
        }
        self.sp_reload_cache_clear_gpr(rd);
        if got && self.format != ObjectFormat::Coff {
            self.a.sym_addr(rd, sym, 0, SymAccess::Got);
            if addend != 0 {
                self.add_off(rd, rd, addend);
            }
        } else if self.format == ObjectFormat::Coff {
            // COFF ARM64 instruction relocations require zero explicit addend.
            self.a.sym_addr(rd, sym, 0, SymAccess::Direct);
            if addend != 0 {
                self.add_off(rd, rd, addend);
            }
        } else {
            self.a.sym_addr(rd, sym, addend, SymAccess::Direct);
        }
    }

    fn frame_addr(&mut self, rd: Gpr, obj: u32, addend: i64) {
        let off = (self.layout.obj_offsets[obj as usize] as i64).wrapping_add(addend);
        self.add_off(rd, Gpr::SP, off);
    }

    fn remat(&mut self, kind: RematKind, dst: PReg) {
        match kind {
            RematKind::ConstInt(v) => self.imm(gpr(dst), v),
            RematKind::ConstF32(b) => self.fconst(vreg(dst), FpSize::S, u64::from(b)),
            RematKind::ConstF64(b) => self.fconst(vreg(dst), FpSize::D, b),
            RematKind::ConstVecByte(b) => {
                let rd = vreg(dst);
                self.sp_reload_cache_clear_vec(rd);
                if b == 0 {
                    self.a.emit(A64Inst::VecMovi {
                        arr: VArr::D2,
                        rd,
                        imm8: 0,
                        shift: 0,
                        invert: false,
                    });
                } else {
                    self.a.emit(A64Inst::VecMovi {
                        arr: VArr::B16,
                        rd,
                        imm8: b,
                        shift: 0,
                        invert: false,
                    });
                }
            }
            RematKind::StackSlotAddr(i) => {
                let (obj, addend) = self.vc.remat_tables.frame[i as usize];
                self.frame_addr(gpr(dst), obj, addend);
            }
            RematKind::GlobalAddr(i) => {
                let (sym, addend, got) = self.vc.remat_tables.sym[i as usize];
                self.sym_addr(gpr(dst), sym, addend, got);
            }
        }
    }

    fn try_emit_spill_pair(
        &mut self,
        load: bool,
        class: RegClass,
        r1: PReg,
        o1: i64,
        r2: PReg,
        o2: i64,
    ) -> bool {
        let sz: i64 = if class == RegClass::Gpr64 { 8 } else { 16 };
        let (min_off, lo, hi) = match o2.checked_sub(o1) {
            Some(d) if d == sz => (o1, r1, r2),
            Some(d) if d == -sz => (o2, r2, r1),
            _ => return false,
        };
        if min_off % sz != 0 || !(-64 * sz..=63 * sz).contains(&min_off) {
            return false;
        }
        let want_sz = sz as u8;
        if load {
            if let Ok(off1) = i32::try_from(o1)
                && self.sp_reload_cache_lookup(off1, want_sz, r1) == Some(r1)
            {
                return false;
            }
            if let Ok(off2) = i32::try_from(o2)
                && self.sp_reload_cache_lookup(off2, want_sz, r2) == Some(r2)
            {
                return false;
            }
        }
        let inst = if class == RegClass::Gpr64 {
            let mut r_lo = gpr(lo);
            let mut r_hi = gpr(hi);
            if !load && self.can_opt_cache() && !self.a.is_pinned() {
                if r_lo.index() < 31 && self.gpr_imm_cache[r_lo.index() as usize] == Some(0) {
                    r_lo = Gpr::ZR;
                }
                if r_hi.index() < 31 && self.gpr_imm_cache[r_hi.index() as usize] == Some(0) {
                    r_hi = Gpr::ZR;
                }
            }
            A64Inst::LoadStorePair {
                op: if load { PairOp::LdpX } else { PairOp::StpX },
                rt: r_lo,
                rt2: r_hi,
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: min_off as i16,
            }
        } else {
            A64Inst::LoadStorePairFp {
                load,
                size: FpMemSize::Q,
                rt: vreg(lo),
                rt2: vreg(hi),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: min_off as i16,
            }
        };
        if load {
            self.emit_a64(inst);
        } else {
            debug_assert!(!is_a64_call(&inst) && !a64_writes_x17_or_sp(&inst));
            self.invalidate_gpr_imm_cache(&inst);
            self.a.emit(inst);
        }
        if let (Ok(off1), Ok(off2)) = (i32::try_from(o1), i32::try_from(o2)) {
            self.sp_reload_cache_record(off1, want_sz, r1);
            self.sp_reload_cache_record(off2, want_sz, r2);
        } else {
            self.sp_reload_cache = [None; 8];
        }
        true
    }

    fn edits(&mut self, pt: InstPoint) -> Result<(), CodegenError> {
        let edits = self.alloc.edits_from(&mut self.edit_cursor, pt);
        if !edits.is_empty() {
            self.last_trap_imm = None;
            self.last_was_call = false;
        }
        let mut idx = 0;
        while idx < edits.len() {
            if idx + 1 < edits.len() {
                match (edits[idx].edit, edits[idx + 1].edit) {
                    (
                        Edit::Spill {
                            src: s1,
                            slot: sl1,
                            class: c1,
                        },
                        Edit::Spill {
                            src: s2,
                            slot: sl2,
                            class: c2,
                        },
                    ) if c1 == c2 => {
                        let o1 = self.spill_off(sl1);
                        let o2 = self.spill_off(sl2);
                        if self.try_emit_spill_pair(false, c1, s1, o1, s2, o2) {
                            idx += 2;
                            continue;
                        }
                    }
                    (
                        Edit::Reload {
                            slot: sl1,
                            dst: d1,
                            class: c1,
                        },
                        Edit::Reload {
                            slot: sl2,
                            dst: d2,
                            class: c2,
                        },
                    ) if c1 == c2 && d1 != d2 => {
                        let o1 = self.spill_off(sl1);
                        let o2 = self.spill_off(sl2);
                        if self.try_emit_spill_pair(true, c1, d1, o1, d2, o2) {
                            idx += 2;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            match edits[idx].edit {
                Edit::Move { from, to, class } => {
                    if from != to {
                        if class == RegClass::Gpr64 {
                            let g_from = gpr(from);
                            let g_to = gpr(to);
                            let cached = if g_from.hw() < 31 {
                                self.gpr_imm_cache[g_from.hw() as usize]
                            } else {
                                None
                            };
                            if self.can_opt_cache()
                                && cached.is_some()
                                && g_to.hw() < 31
                                && self.gpr_imm_cache[g_to.hw() as usize] == cached
                            {
                                idx += 1;
                                continue;
                            }
                            if self.can_opt_cache()
                                && !self.a.is_pinned()
                                && cached == Some(0)
                                && g_to.hw() < 31
                            {
                                self.emit_a64(A64Inst::mov(Size::X, g_to, Gpr::ZR));
                                self.gpr_imm_cache[g_to.hw() as usize] = Some(0);
                            } else {
                                self.emit_a64(A64Inst::mov(Size::X, g_to, g_from));
                                if g_to.hw() < 31 {
                                    self.gpr_imm_cache[g_to.hw() as usize] = cached;
                                }
                            }
                        } else {
                            self.emit_a64(A64Inst::vmov(vreg(to), vreg(from)));
                        }
                    }
                }
                Edit::Spill { src, slot, class } => {
                    let off = self.spill_off(slot);
                    let sz: u8 = if class == RegClass::Gpr64 { 8 } else { 16 };
                    let op = Self::class_memop(class, false);
                    let (eff_base, mode) = self.addr(Gpr::SP, op.bytes(), off);
                    let inst = match op {
                        MemOp::Int(o) => {
                            let mut rt = gpr(src);
                            if self.can_opt_cache()
                                && !self.a.is_pinned()
                                && rt.index() < 31
                                && self.gpr_imm_cache[rt.index() as usize] == Some(0)
                            {
                                rt = Gpr::ZR;
                            }
                            A64Inst::ldst(o, rt, eff_base, mode)
                        }
                        MemOp::Fp(size) => A64Inst::LoadStoreFp {
                            load: false,
                            size,
                            rt: vreg(src),
                            rn: eff_base,
                            mode,
                        },
                    };
                    debug_assert!(!is_a64_call(&inst) && !a64_writes_x17_or_sp(&inst));
                    self.invalidate_gpr_imm_cache(&inst);
                    self.a.emit(inst);
                    if let Ok(off32) = i32::try_from(off) {
                        self.sp_reload_cache_record(off32, sz, src);
                    } else {
                        self.sp_reload_cache = [None; 8];
                    }
                }
                Edit::Reload { slot, dst, class } => {
                    let off = self.spill_off(slot);
                    let sz: u8 = if class == RegClass::Gpr64 { 8 } else { 16 };
                    if let Ok(off32) = i32::try_from(off)
                        && let Some(cached_reg) = self.sp_reload_cache_lookup(off32, sz, dst)
                    {
                        if cached_reg == dst {
                            idx += 1;
                            continue;
                        }
                        if class == RegClass::Gpr64 {
                            let g_from = gpr(cached_reg);
                            let g_to = gpr(dst);
                            let imm_cached = if g_from.hw() < 31 {
                                self.gpr_imm_cache[g_from.hw() as usize]
                            } else {
                                None
                            };
                            self.emit_a64(A64Inst::mov(Size::X, g_to, g_from));
                            if g_to.hw() < 31 {
                                self.gpr_imm_cache[g_to.hw() as usize] = imm_cached;
                            }
                        } else {
                            self.emit_a64(A64Inst::vmov(vreg(dst), vreg(cached_reg)));
                        }
                        self.sp_reload_cache_record(off32, sz, dst);
                        idx += 1;
                        continue;
                    }
                    self.ldst(Self::class_memop(class, true), true, dst, Gpr::SP, off);
                    if let Ok(off32) = i32::try_from(off) {
                        self.sp_reload_cache_record(off32, sz, dst);
                    }
                }
                Edit::Remat { kind, dst, .. } => self.remat(kind, dst),
            }
            idx += 1;
        }
        Ok(())
    }

    // ------------------------------------------------------------ instructions

    fn op_reg(&self, i: usize, k: usize) -> PReg {
        self.alloc.inst_allocs(Inst(i as u32))[k]
    }

    fn next_is(&self, b: usize, target: u32) -> bool {
        self.next_emitted[b] == Some(self.resolved_target[target as usize])
    }

    fn jump(&mut self, b: usize, target: u32) {
        if !self.next_is(b, target) {
            self.a.b(self.labels[target as usize]);
        }
    }

    #[cfg(test)]
    fn inst(&mut self, i: usize, b: usize) -> Result<(), CodegenError> {
        self.inst_with_term_cache(i, b, false)
    }

    fn inst_with_term_cache(
        &mut self,
        i: usize,
        b: usize,
        preserve_cache_on_term: bool,
    ) -> Result<(), CodegenError> {
        let vi = &self.vc.insts[i];
        let prev_was_call = self.last_was_call;
        self.last_was_call = false;
        let keep_imm_cache = matches!(
            &vi.kind,
            MKind::Real(_)
                | MKind::Const { .. }
                | MKind::FConst { .. }
                | MKind::VConst { .. }
                | MKind::VecTbl2
                | MKind::FrameAddr { .. }
                | MKind::SymAddr { .. }
                | MKind::Mem { .. }
                | MKind::Args
                | MKind::FixedDefs
                | MKind::Nop
        ) || (preserve_cache_on_term
            && matches!(
                &vi.kind,
                MKind::Jump { .. }
                    | MKind::BrFlags { .. }
                    | MKind::BrZero { .. }
                    | MKind::BrBit { .. }
            ));
        if trap_imm(&vi.kind).is_none() && !matches!(&vi.kind, MKind::Nop) {
            self.last_trap_imm = None;
        }
        let saved_opt_cache = self.opt_cache_enabled;
        if !keep_imm_cache {
            self.opt_cache_enabled = false;
            self.gpr_imm_cache = [None; 31];
            self.sp_reload_cache = [None; 8];
        }
        let res = self.inst_inner(i, b, prev_was_call);
        if !keep_imm_cache {
            self.opt_cache_enabled = saved_opt_cache;
            self.gpr_imm_cache = [None; 31];
            self.sp_reload_cache = [None; 8];
        }
        res
    }

    fn inst_inner(&mut self, i: usize, b: usize, prev_was_call: bool) -> Result<(), CodegenError> {
        let vc = self.vc;
        let vi = &vc.insts[i];
        match &vi.kind {
            MKind::Real(t) => {
                let allocs = self.alloc.inst_allocs(Inst(i as u32));
                let g = |r: Gpr| gpr(allocs[r.index() as usize]);
                let v = |r: VReg| vreg(allocs[r.hw() as usize]);
                let mut inst = map_regs(t, &g, &v);
                if let Some(delta) = self.post_index.get(i).copied().flatten() {
                    match &mut inst {
                        A64Inst::LoadStore { mode, .. } | A64Inst::LoadStoreFp { mode, .. } => {
                            *mode = AddrMode::PostIndex(delta);
                        }
                        _ => {}
                    }
                }
                if !is_noop_self_copy(&inst) {
                    self.emit_a64(inst);
                }
            }
            MKind::Const { bits } => {
                let d = gpr(self.op_reg(i, 0));
                self.imm(d, *bits);
            }
            MKind::FConst { size, bits } => {
                let d = vreg(self.op_reg(i, 0));
                self.fconst(d, *size, *bits);
            }
            MKind::VConst { idx } => {
                let bytes = self.vc.vconsts[*idx as usize];
                let d = vreg(self.op_reg(i, 0));
                self.sp_reload_cache_clear_vec(d);
                if let Some((arr, imm8, shift, invert)) = crate::isel::match_vec_movi_bytes(bytes) {
                    self.a.emit(A64Inst::VecMovi {
                        arr,
                        rd: d,
                        imm8,
                        shift,
                        invert,
                    });
                } else {
                    self.a.load_literal(PoolDst::Q(d), u128::from_le_bytes(bytes));
                }
            }
            MKind::VecTbl2 => {
                let dst = vreg(self.op_reg(i, 0));
                self.sp_reload_cache_clear_vec(dst);
                let t0 = vreg(self.op_reg(i, 1));
                let t1 = vreg(self.op_reg(i, 2));
                let idx = vreg(self.op_reg(i, 3));
                debug_assert_eq!(
                    (t0.hw() + 1) % 32,
                    t1.hw(),
                    "VecTbl2 requires consecutive vector registers"
                );
                self.a.emit(A64Inst::VecTbl {
                    q: true,
                    tbx: false,
                    rd: dst,
                    rn: t0,
                    regs: 2,
                    rm: idx,
                });
            }
            MKind::FrameAddr { obj, addend } => {
                let d = gpr(self.op_reg(i, 0));
                self.frame_addr(d, *obj, *addend);
            }
            MKind::SymAddr { sym, addend, got } => {
                let d = gpr(self.op_reg(i, 0));
                self.sym_addr(d, *sym, *addend, *got);
            }
            MKind::Tlv { sym } => {
                self.x17_sp_base = None;
                let x0 = Gpr::new(0);
                let x8 = Gpr::new(8);
                self.a.emit_reloc(
                    A64Inst::Adrp { rd: x0, pages: 0 },
                    RelocKind::TlvpLoadPage21,
                    *sym,
                    0,
                );
                self.a.emit_reloc(
                    A64Inst::LoadStore {
                        op: LdStOp::LdrX,
                        rt: x0,
                        rn: x0,
                        mode: AddrMode::Scaled(0),
                    },
                    RelocKind::TlvpLoadPageOff12,
                    *sym,
                    0,
                );
                self.a.emit(A64Inst::LoadStore {
                    op: LdStOp::LdrX,
                    rt: x8,
                    rn: x0,
                    mode: AddrMode::Scaled(0),
                });
                self.record_non_invoke_call();
                self.a.emit(A64Inst::Blr { rn: x8 });
            }
            MKind::TlsElfLe { sym } => {
                self.x17_sp_base = None;
                let d = gpr(self.op_reg(i, 0));
                self.a.tls_elf_le(d, *sym);
            }
            MKind::TlsElfIe { sym } => {
                self.x17_sp_base = None;
                let d = gpr(self.op_reg(i, 0));
                self.a.tls_elf_ie(d, X17, *sym);
            }
            MKind::Mem {
                load,
                op,
                base,
                off,
                volatile,
                zero,
            } => {
                if *volatile {
                    self.a.set_pin_emits(true);
                }
                if let Some(delta) = self.post_index.get(i).copied().flatten() {
                    debug_assert_eq!(*base, MBase::Reg);
                    let rn = gpr(self.op_reg(i, usize::from(!*zero)));
                    let mode = AddrMode::PostIndex(delta);
                    match *op {
                        MemOp::Int(o) => {
                            let mut rt = if *zero {
                                Gpr::ZR
                            } else {
                                gpr(self.op_reg(i, 0))
                            };
                            if !*zero
                                && !*load
                                && !*volatile
                                && self.can_opt_cache()
                                && matches!(
                                    o,
                                    LdStOp::Strb | LdStOp::Strh | LdStOp::StrW | LdStOp::StrX
                                )
                                && rt.index() < 31
                                && self.gpr_imm_cache[rt.index() as usize] == Some(0)
                            {
                                rt = Gpr::ZR;
                            }
                            self.emit_a64(A64Inst::ldst(o, rt, rn, mode));
                        }
                        MemOp::Fp(size) => self.emit_a64(A64Inst::LoadStoreFp {
                            load: *load,
                            size,
                            rt: vreg(self.op_reg(i, 0)),
                            rn,
                            mode,
                        }),
                    }
                    if *volatile {
                        self.a.set_pin_emits(false);
                    }
                    return Ok(());
                }
                let reg_rn = (*base == MBase::Reg)
                    .then(|| gpr(self.op_reg(i, usize::from(!*zero))));
                let (rn, off) = resolve_mem_base(self.layout, *base, *off, reg_rn);
                if *zero {
                    let MemOp::Int(o) = *op else {
                        unreachable!("zero store must be integer MemOp");
                    };
                    let (eff_rn, mode) = self.addr(rn, op.bytes(), off);
                    self.emit_a64(A64Inst::ldst(o, Gpr::ZR, eff_rn, mode));
                } else {
                    let data = self.op_reg(i, 0);
                    self.ldst(*op, *load, data, rn, off);
                }
                if *volatile {
                    self.a.set_pin_emits(false);
                }
            }
            MKind::Args | MKind::FixedDefs | MKind::Nop => {}
            MKind::Call { tgt } => {
                self.x17_sp_base = None;
                self.last_was_call = true;
                match tgt {
                    CallTgt::Sym(s) => {
                        if !self.is_nounwind_sym(*s) {
                            self.record_non_invoke_call();
                        }
                        self.a.bl_sym(*s, 0);
                    }
                    CallTgt::Reg => {
                        self.record_non_invoke_call();
                        let r = gpr(self.op_reg(i, 0));
                        self.a.emit(A64Inst::Blr { rn: r });
                    }
                }
            }
            MKind::TailCall { tgt } => {
                self.x17_sp_base = None;
                let sw_ep_lbl = self.epilogue_teardown(b);
                match tgt {
                    CallTgt::Sym(s) => self.a.b_sym(*s, 0),
                    CallTgt::Reg => {
                        let r = gpr(self.op_reg(i, 0));
                        self.a.emit(A64Inst::Br { rn: r });
                    }
                }
                if let Some(ep_lbl) = sw_ep_lbl {
                    let ep_end = self.a.new_label();
                    self.a.bind(ep_end);
                    self.slow_epilog_spans.push((ep_lbl, ep_end));
                }
            }
            MKind::Invoke {
                tgt,
                normal,
                unwind,
                unwind_ir,
            } => {
                self.x17_sp_base = None;
                let (start_lbl, end_lbl) = match tgt {
                    CallTgt::Sym(s) => self.a.bl_sym_span(*s, 0),
                    CallTgt::Reg => {
                        let r = gpr(self.op_reg(i, 0));
                        self.a.emit_span(A64Inst::Blr { rn: r })
                    }
                };
                self.invoke_sites
                    .push((start_lbl, end_lbl, *unwind_ir, *unwind));
                self.jump(b, *normal);
            }
            MKind::Ret => self.epilogue(b),
            MKind::Jump { target } => {
                self.x17_sp_base = None;
                self.jump(b, *target);
            }
            MKind::BrFlags { cond, taken, not_taken } => {
                self.x17_sp_base = None;
                if self.next_is(b, *taken) {
                    self.a.b_cond(cond.invert(), self.labels[*not_taken as usize]);
                } else {
                    self.a.b_cond(*cond, self.labels[*taken as usize]);
                    self.jump(b, *not_taken);
                }
            }
            MKind::BrZero { size, nonzero, taken, not_taken } => {
                self.x17_sp_base = None;
                let r = gpr(self.op_reg(i, 0));
                if self.next_is(b, *taken) {
                    if *nonzero {
                        self.a.cbz(*size, r, self.labels[*not_taken as usize]);
                    } else {
                        self.a.cbnz(*size, r, self.labels[*not_taken as usize]);
                    }
                } else {
                    if *nonzero {
                        self.a.cbnz(*size, r, self.labels[*taken as usize]);
                    } else {
                        self.a.cbz(*size, r, self.labels[*taken as usize]);
                    }
                    self.jump(b, *not_taken);
                }
            }
            MKind::BrBit { bit, nonzero, taken, not_taken } => {
                self.x17_sp_base = None;
                let r = gpr(self.op_reg(i, 0));
                if self.next_is(b, *taken) {
                    if *nonzero {
                        self.a.tbz(r, *bit, self.labels[*not_taken as usize]);
                    } else {
                        self.a.tbnz(r, *bit, self.labels[*not_taken as usize]);
                    }
                } else {
                    if *nonzero {
                        self.a.tbnz(r, *bit, self.labels[*taken as usize]);
                    } else {
                        self.a.tbz(r, *bit, self.labels[*taken as usize]);
                    }
                    self.jump(b, *not_taken);
                }
            }
            MKind::JumpTable(jt) => {
                self.x17_sp_base = None;
                self.has_jump_table = true;
                let scrut = gpr(self.op_reg(i, 0));
                let idx = gpr(self.op_reg(i, 1));
                let cmp_sz = if jt.bits <= 32 { Size::W } else { Size::X };
                for &(k, t) in &jt.outliers {
                    if k < 4096 {
                        self.a.emit(A64Inst::cmp_imm(cmp_sz, scrut, k as u16));
                    } else {
                        self.imm(X17, k);
                        self.a.emit(A64Inst::cmp(cmp_sz, scrut, X17));
                    }
                    self.a.b_cond(Cond::Eq, self.labels[t as usize]);
                }
                let n = jt.targets.len() as u64;
                if n < 4096 {
                    self.a.emit(A64Inst::cmp_imm(Size::X, idx, n as u16));
                } else {
                    self.imm(X17, n);
                    self.a.emit(A64Inst::cmp(Size::X, idx, X17));
                }
                self.a.b_cond(Cond::Hs, self.labels[jt.default as usize]);
                let labels: Vec<Label> =
                    jt.targets.iter().map(|&t| self.labels[t as usize]).collect();
                self.a.jump_table(idx, X16, X17, &labels);
            }
            MKind::SwitchChain(sc) => {
                self.x17_sp_base = None;
                let lo = gpr(self.op_reg(i, 0));
                if sc.bits > 64 {
                    let h = gpr(self.op_reg(i, 1));
                    for &(k, t) in &sc.cases {
                        self.imm(X17, k as u64);
                        self.imm(X16, (k >> 64) as u64);
                        self.a.emit(A64Inst::cmp(Size::X, lo, X17));
                        self.a.emit(A64Inst::CondCompare {
                            op: CondCmpOp::Ccmp,
                            size: Size::X,
                            rn: h,
                            rhs: CcmpRhs::Reg(X16),
                            nzcv: 0,
                            cond: Cond::Eq,
                        });
                        self.a.b_cond(Cond::Eq, self.labels[t as usize]);
                    }
                    self.jump(b, sc.default);
                } else {
                    let size = if sc.bits <= 32 { Size::W } else { Size::X };
                    self.emit_switch_chain_u64(b, size, lo, &sc.cases, sc.default);
                }
            }
            MKind::Trap { imm } => {
                self.x17_sp_base = None;
                if !self.can_dedup_trap() || self.last_trap_imm != Some(*imm) {
                    self.a.emit(A64Inst::Brk { imm: *imm });
                    self.last_trap_imm = Some(*imm);
                }
            }
            MKind::Unreachable { imm } => {
                self.x17_sp_base = None;
                if self.is_naked {
                    // Naked functions emit only their `naked_asm!` body (no trailing `brk`).
                } else if self.can_dedup_trap()
                    && self.layout.shrink_wrap.is_none()
                    && prev_was_call
                    && b < self.last_code_block
                {
                    // Elide dead `brk` after noreturn `bl` while LR stays strictly `< code_end`.
                } else if !self.can_dedup_trap() || self.last_trap_imm != Some(*imm) {
                    self.a.emit(A64Inst::Brk { imm: *imm });
                    self.last_trap_imm = Some(*imm);
                }
            }
            MKind::InlineCopy { len, overlap } => {
                self.x17_sp_base = None;
                let d = gpr(self.op_reg(i, 0));
                let s = if self.vc.inst_ops(i).len() > 1 { gpr(self.op_reg(i, 1)) } else { d };
                self.inline_copy(i, d, s, *len, *overlap);
            }
            MKind::InlineCopyDyn { sym, inline_fast } => {
                self.x17_sp_base = None;
                let dst = gpr(self.op_reg(i, 0));
                let src = gpr(self.op_reg(i, 1));
                let len = gpr(self.op_reg(i, 2));
                debug_assert_eq!((dst, src, len), (Gpr::new(0), Gpr::new(1), Gpr::new(2)));
                if !*inline_fast
                    && let Some(helper_sym) = self.copy_dyn_32_sym
                {
                    self.a.bl_sym(helper_sym, 0);
                } else {
                    self.inline_copy_dyn(dst, src, len, *sym);
                }
            }
            MKind::InlineFill { len, byte } => {
                self.x17_sp_base = None;
                let d = gpr(self.op_reg(i, 0));
                if *byte == Some(0) && *len >= 32 && self.vc.inst_ops(i).len() > 1 {
                    let q = vreg(self.op_reg(i, 1));
                    self.inline_fill_zero_q(d, q, *len);
                } else {
                    let src = match byte {
                        Some(0) => Gpr::ZR,
                        Some(c) => {
                            self.imm(X16, u64::from(*c) * 0x0101_0101_0101_0101);
                            X16
                        }
                        None => {
                            let r = gpr(self.op_reg(i, 1));
                            self.a
                                .emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, X16, r, 0xff).expect("0xff mask"));
                            self.imm(X17, 0x0101_0101_0101_0101);
                            self.a.emit(A64Inst::mul(Size::X, X16, X16, X17));
                            X16
                        }
                    };
                    self.inline_fill(d, src, *len);
                }
            }
            MKind::InlineFillDyn { byte } => {
                self.x17_sp_base = None;
                let d = gpr(self.op_reg(i, 0));
                let n = gpr(self.op_reg(i, 1));
                let cur = gpr(self.op_reg(i, 2));
                let rem = gpr(self.op_reg(i, 3));
                let q = vreg(self.op_reg(i, 4));
                let done = self.a.new_label();
                self.a.cbz(Size::X, n, done);
                let src = match byte {
                    Some(0) => Gpr::ZR,
                    Some(c) => {
                        self.imm(X16, u64::from(*c) * 0x0101_0101_0101_0101);
                        X16
                    }
                    None => {
                        let r = gpr(self.op_reg(i, 5));
                        self.a
                            .emit(A64Inst::logic_imm(LogicImmOp::And, Size::X, X16, r, 0xff).expect("0xff mask"));
                        self.imm(X17, 0x0101_0101_0101_0101);
                        self.a.emit(A64Inst::mul(Size::X, X16, X16, X17));
                        X16
                    }
                };
                let small = self.a.new_label();
                self.a.emit(A64Inst::cmp_imm(Size::X, n, 32));
                self.a.b_cond(Cond::Lo, small);
                self.a.emit(A64Inst::VecDupGpr {
                    arr: VArr::D2,
                    rd: q,
                    rn: src,
                });
                self.a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, d, n));
                self.a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: X17,
                    rn: X17,
                    imm12: 32,
                    lsl12: false,
                });
                self.a.emit(A64Inst::mov(Size::X, cur, d));
                self.a.emit(A64Inst::mov(Size::X, rem, n));
                let loop64 = self.a.new_label();
                let tail32 = self.a.new_label();
                let last32 = self.a.new_label();
                self.a.emit(A64Inst::cmp_imm(Size::X, rem, 64));
                self.a.b_cond(Cond::Lo, tail32);
                self.a.bind(loop64);
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rt2: q,
                    rn: cur,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rt2: q,
                    rn: cur,
                    mode: PairMode::Offset,
                    offset: 32,
                });
                self.a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Add,
                    size: Size::X,
                    rd: cur,
                    rn: cur,
                    imm12: 64,
                    lsl12: false,
                });
                self.a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: rem,
                    rn: rem,
                    imm12: 64,
                    lsl12: false,
                });
                self.a.emit(A64Inst::cmp_imm(Size::X, rem, 64));
                self.a.b_cond(Cond::Hs, loop64);
                self.a.bind(tail32);
                self.a.emit(A64Inst::cmp_imm(Size::X, rem, 32));
                self.a.b_cond(Cond::Ls, last32);
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rt2: q,
                    rn: cur,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.bind(last32);
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rt2: q,
                    rn: X17,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.b(done);
                self.a.bind(small);
                let lt16 = self.a.new_label();
                self.a.tbz(n, 4, lt16);
                self.a.emit(A64Inst::VecDupGpr {
                    arr: VArr::D2,
                    rd: q,
                    rn: src,
                });
                self.a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rn: d,
                    mode: AddrMode::Scaled(0),
                });
                self.a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, d, n));
                self.a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q,
                    rn: X17,
                    mode: AddrMode::Unscaled(-16),
                });
                self.a.b(done);
                self.a.bind(lt16);
                let lt8 = self.a.new_label();
                self.a.tbz(n, 3, lt8);
                self.a.emit(A64Inst::ldst(LdStOp::StrX, src, d, AddrMode::Scaled(0)));
                self.a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, d, n));
                self.a.emit(A64Inst::ldst(LdStOp::StrX, src, X17, AddrMode::Unscaled(-8)));
                self.a.b(done);
                self.a.bind(lt8);
                let lt4 = self.a.new_label();
                self.a.tbz(n, 2, lt4);
                self.a.emit(A64Inst::ldst(LdStOp::StrW, src, d, AddrMode::Scaled(0)));
                self.a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, d, n));
                self.a.emit(A64Inst::ldst(LdStOp::StrW, src, X17, AddrMode::Unscaled(-4)));
                self.a.b(done);
                self.a.bind(lt4);
                let lt2 = self.a.new_label();
                self.a.tbz(n, 1, lt2);
                self.a.emit(A64Inst::ldst(LdStOp::Strh, src, d, AddrMode::Scaled(0)));
                self.a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, d, n));
                self.a.emit(A64Inst::ldst(LdStOp::Strh, src, X17, AddrMode::Unscaled(-2)));
                self.a.b(done);
                self.a.bind(lt2);
                self.a.emit(A64Inst::ldst(LdStOp::Strb, src, d, AddrMode::Scaled(0)));
                self.a.bind(done);
            }
            MKind::AtomicRmwLlsc {
                op,
                size,
                acquire,
                release,
            } => {
                self.x17_sp_base = None;
                let old = gpr(self.op_reg(i, 0));
                let p = gpr(self.op_reg(i, 1));
                let v = gpr(self.op_reg(i, 2));
                let rsz = if *size == MemSize::X { Size::X } else { Size::W };
                let top = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusive {
                    acquire: *acquire,
                    size: *size,
                    rt: old,
                    rn: p,
                });
                let store_val = match op {
                    AtomicRmwOp::Xchg => v,
                    AtomicRmwOp::Add => {
                        self.a.emit(A64Inst::add_reg(AddSubOp::Add, rsz, X17, old, v));
                        X17
                    }
                    AtomicRmwOp::Sub => {
                        self.a.emit(A64Inst::add_reg(AddSubOp::Sub, rsz, X17, old, v));
                        X17
                    }
                    AtomicRmwOp::And => {
                        self.a.emit(A64Inst::logic(LogicOp::And, rsz, X17, old, v));
                        X17
                    }
                    AtomicRmwOp::Nand => {
                        self.a.emit(A64Inst::logic(LogicOp::And, rsz, X17, old, v));
                        self.a.emit(A64Inst::mvn(rsz, X17, X17));
                        X17
                    }
                    AtomicRmwOp::Or => {
                        self.a.emit(A64Inst::logic(LogicOp::Orr, rsz, X17, old, v));
                        X17
                    }
                    AtomicRmwOp::Xor => {
                        self.a.emit(A64Inst::logic(LogicOp::Eor, rsz, X17, old, v));
                        X17
                    }
                    AtomicRmwOp::Max | AtomicRmwOp::Min => {
                        let cond = if *op == AtomicRmwOp::Max { Cond::Gt } else { Cond::Lt };
                        match size {
                            MemSize::B => {
                                self.a.emit(A64Inst::sext(Size::W, X16, old, 8));
                                self.a.emit(A64Inst::sext(Size::W, X17, v, 8));
                                self.a.emit(A64Inst::cmp(Size::W, X16, X17));
                            }
                            MemSize::H => {
                                self.a.emit(A64Inst::sext(Size::W, X16, old, 16));
                                self.a.emit(A64Inst::sext(Size::W, X17, v, 16));
                                self.a.emit(A64Inst::cmp(Size::W, X16, X17));
                            }
                            MemSize::W | MemSize::X => {
                                self.a.emit(A64Inst::cmp(rsz, old, v));
                            }
                        }
                        self.a.emit(A64Inst::csel(CondSelOp::Csel, rsz, X17, old, v, cond));
                        X17
                    }
                    AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
                        let cond = if *op == AtomicRmwOp::UMax { Cond::Hi } else { Cond::Lo };
                        self.a.emit(A64Inst::cmp(rsz, old, v));
                        self.a.emit(A64Inst::csel(CondSelOp::Csel, rsz, X17, old, v, cond));
                        X17
                    }
                    AtomicRmwOp::FAdd => {
                        return Err(CodegenError::unsupported("atomic rmw FAdd"));
                    }
                };
                self.a.emit(A64Inst::StoreExclusive {
                    release: *release,
                    size: *size,
                    rs: X16,
                    rt: store_val,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
            }
            MKind::AtomicCasLlsc {
                size,
                acquire,
                release,
            } => {
                self.x17_sp_base = None;
                let old = gpr(self.op_reg(i, 0));
                let p = gpr(self.op_reg(i, 1));
                let exp = gpr(self.op_reg(i, 2));
                let des = gpr(self.op_reg(i, 3));
                let csz = if *size == MemSize::X { Size::X } else { Size::W };
                let top = self.a.new_label();
                let fail = self.a.new_label();
                let done = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusive {
                    acquire: *acquire,
                    size: *size,
                    rt: old,
                    rn: p,
                });
                self.a.emit(A64Inst::cmp(csz, old, exp));
                self.a.b_cond(Cond::Ne, fail);
                self.a.emit(A64Inst::StoreExclusive {
                    release: *release,
                    size: *size,
                    rs: X16,
                    rt: des,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
                self.a.b(done);
                self.a.bind(fail);
                self.a.emit(A64Inst::Clrex);
                self.a.bind(done);
            }
            MKind::AtomicCas128Lse { acquire, release } => {
                self.x17_sp_base = None;
                self.a.emit(A64Inst::Casp {
                    size: Size::X,
                    acquire: *acquire,
                    release: *release,
                    rs: Gpr::new(0),
                    rt: Gpr::new(2),
                    rn: Gpr::new(4),
                });
            }
            MKind::AtomicCas128Llsc { acquire, release } => {
                self.x17_sp_base = None;
                let old_lo = gpr(self.op_reg(i, 0));
                let old_hi = gpr(self.op_reg(i, 1));
                let p = gpr(self.op_reg(i, 2));
                let exp_lo = gpr(self.op_reg(i, 3));
                let exp_hi = gpr(self.op_reg(i, 4));
                let des_lo = gpr(self.op_reg(i, 5));
                let des_hi = gpr(self.op_reg(i, 6));
                let top = self.a.new_label();
                let fail = self.a.new_label();
                let done = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusivePair {
                    acquire: *acquire,
                    size: Size::X,
                    rt: old_lo,
                    rt2: old_hi,
                    rn: p,
                });
                self.a.emit(A64Inst::cmp(Size::X, old_lo, exp_lo));
                self.a.emit(A64Inst::CondCompare {
                    op: CondCmpOp::Ccmp,
                    size: Size::X,
                    rn: old_hi,
                    rhs: CcmpRhs::Reg(exp_hi),
                    nzcv: 0,
                    cond: Cond::Eq,
                });
                self.a.b_cond(Cond::Ne, fail);
                self.a.emit(A64Inst::StoreExclusivePair {
                    release: *release,
                    size: Size::X,
                    rs: X16,
                    rt: des_lo,
                    rt2: des_hi,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
                self.a.b(done);
                self.a.bind(fail);
                self.a.emit(A64Inst::Clrex);
                self.a.bind(done);
            }
            MKind::AtomicLoad128Lse2 { order } => {
                self.x17_sp_base = None;
                let lo = gpr(self.op_reg(i, 0));
                let hi = gpr(self.op_reg(i, 1));
                let p = gpr(self.op_reg(i, 2));
                if matches!(order, AtomicOrder::SeqCst) {
                    self.a.emit(A64Inst::dmb(BarrierOpt::Ish));
                }
                self.a.emit(A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: lo,
                    rt2: hi,
                    rn: p,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                match order {
                    AtomicOrder::SeqCst => self.a.emit(A64Inst::dmb(BarrierOpt::Ish)),
                    AtomicOrder::Acquire | AtomicOrder::AcqRel => {
                        self.a.emit(A64Inst::dmb(BarrierOpt::IshLd));
                    }
                    _ => {}
                }
            }
            MKind::AtomicLoad128Llsc { acquire, release } => {
                self.x17_sp_base = None;
                let lo = gpr(self.op_reg(i, 0));
                let hi = gpr(self.op_reg(i, 1));
                let p = gpr(self.op_reg(i, 2));
                let top = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusivePair {
                    acquire: *acquire,
                    size: Size::X,
                    rt: lo,
                    rt2: hi,
                    rn: p,
                });
                self.a.emit(A64Inst::StoreExclusivePair {
                    release: *release,
                    size: Size::X,
                    rs: X16,
                    rt: lo,
                    rt2: hi,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
            }
            MKind::AtomicStore128Llsc { acquire, release } => {
                self.x17_sp_base = None;
                let p = gpr(self.op_reg(i, 0));
                let vlo = gpr(self.op_reg(i, 1));
                let vhi = gpr(self.op_reg(i, 2));
                let top = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusivePair {
                    acquire: *acquire,
                    size: Size::X,
                    rt: X16,
                    rt2: X17,
                    rn: p,
                });
                self.a.emit(A64Inst::StoreExclusivePair {
                    release: *release,
                    size: Size::X,
                    rs: X16,
                    rt: vlo,
                    rt2: vhi,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
            }
            MKind::AtomicRmw128Llsc {
                op,
                acquire,
                release,
            } => {
                self.x17_sp_base = None;
                let old_lo = gpr(self.op_reg(i, 0));
                let old_hi = gpr(self.op_reg(i, 1));
                let tmp_lo = gpr(self.op_reg(i, 2));
                let tmp_hi = gpr(self.op_reg(i, 3));
                let p = gpr(self.op_reg(i, 4));
                let vlo = gpr(self.op_reg(i, 5));
                let vhi = gpr(self.op_reg(i, 6));
                let top = self.a.new_label();
                self.a.bind(top);
                self.a.emit(A64Inst::LoadExclusivePair {
                    acquire: *acquire,
                    size: Size::X,
                    rt: old_lo,
                    rt2: old_hi,
                    rn: p,
                });
                let (st_lo, st_hi) = match op {
                    AtomicRmwOp::Xchg => (vlo, vhi),
                    AtomicRmwOp::Add => {
                        self.a
                            .emit(A64Inst::add_reg(AddSubOp::Adds, Size::X, tmp_lo, old_lo, vlo));
                        self.a.emit(A64Inst::AddSubCarry {
                            op: CarryOp::Adc,
                            size: Size::X,
                            rd: tmp_hi,
                            rn: old_hi,
                            rm: vhi,
                        });
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::Sub => {
                        self.a
                            .emit(A64Inst::add_reg(AddSubOp::Subs, Size::X, tmp_lo, old_lo, vlo));
                        self.a.emit(A64Inst::AddSubCarry {
                            op: CarryOp::Sbc,
                            size: Size::X,
                            rd: tmp_hi,
                            rn: old_hi,
                            rm: vhi,
                        });
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::And => {
                        self.a
                            .emit(A64Inst::logic(LogicOp::And, Size::X, tmp_lo, old_lo, vlo));
                        self.a
                            .emit(A64Inst::logic(LogicOp::And, Size::X, tmp_hi, old_hi, vhi));
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::Nand => {
                        self.a
                            .emit(A64Inst::logic(LogicOp::And, Size::X, tmp_lo, old_lo, vlo));
                        self.a.emit(A64Inst::mvn(Size::X, tmp_lo, tmp_lo));
                        self.a
                            .emit(A64Inst::logic(LogicOp::And, Size::X, tmp_hi, old_hi, vhi));
                        self.a.emit(A64Inst::mvn(Size::X, tmp_hi, tmp_hi));
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::Or => {
                        self.a
                            .emit(A64Inst::logic(LogicOp::Orr, Size::X, tmp_lo, old_lo, vlo));
                        self.a
                            .emit(A64Inst::logic(LogicOp::Orr, Size::X, tmp_hi, old_hi, vhi));
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::Xor => {
                        self.a
                            .emit(A64Inst::logic(LogicOp::Eor, Size::X, tmp_lo, old_lo, vlo));
                        self.a
                            .emit(A64Inst::logic(LogicOp::Eor, Size::X, tmp_hi, old_hi, vhi));
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::Max | AtomicRmwOp::Min | AtomicRmwOp::UMax | AtomicRmwOp::UMin => {
                        let cond = match op {
                            AtomicRmwOp::Max => Cond::Lt,
                            AtomicRmwOp::Min => Cond::Ge,
                            AtomicRmwOp::UMax => Cond::Lo,
                            AtomicRmwOp::UMin => Cond::Hs,
                            _ => unreachable!(),
                        };
                        self.a.emit(A64Inst::cmp(Size::X, vlo, old_lo));
                        self.a.emit(A64Inst::AddSubCarry {
                            op: CarryOp::Sbcs,
                            size: Size::X,
                            rd: Gpr::ZR,
                            rn: vhi,
                            rm: old_hi,
                        });
                        self.a
                            .emit(A64Inst::csel(CondSelOp::Csel, Size::X, tmp_lo, old_lo, vlo, cond));
                        self.a
                            .emit(A64Inst::csel(CondSelOp::Csel, Size::X, tmp_hi, old_hi, vhi, cond));
                        (tmp_lo, tmp_hi)
                    }
                    AtomicRmwOp::FAdd => {
                        return Err(CodegenError::unsupported("atomic rmw FAdd of i128"));
                    }
                };
                self.a.emit(A64Inst::StoreExclusivePair {
                    release: *release,
                    size: Size::X,
                    rs: X16,
                    rt: st_lo,
                    rt2: st_hi,
                    rn: p,
                });
                self.a.cbnz(Size::W, X16, top);
            }
            MKind::InlineAsm(data) => {
                self.x17_sp_base = None;
                let pin = !is_unpinned_pure_xtn(data);
                if pin {
                    self.a.set_pin_emits(true);
                }
                self.emit_inline_asm(i, &data.steps, data.label_count);
                if pin {
                    self.a.set_pin_emits(false);
                }
                self.x17_sp_base = None;
            }
        }
        Ok(())
    }

    fn inline_copy(&mut self, inst_idx: usize, d: Gpr, s: Gpr, len: u32, overlap: bool) {
        let len = i64::from(len);
        if overlap {
            // All loads strictly precede all stores (overlap-safe up to 64 bytes).
            if len > 32 {
                let q0 = vreg(self.op_reg(inst_idx, 2));
                let q1 = vreg(self.op_reg(inst_idx, 3));
                let q2 = vreg(self.op_reg(inst_idx, 4));
                let q3 = vreg(self.op_reg(inst_idx, 5));
                let tail = (len - 32) as u16;
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: s,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, X16, s, tail));
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q2,
                    rt2: q3,
                    rn: X16,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: d,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, X17, d, tail));
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q2,
                    rt2: q3,
                    rn: X17,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                return;
            }
            if len == 32 {
                let q0 = vreg(self.op_reg(inst_idx, 2));
                let q1 = vreg(self.op_reg(inst_idx, 3));
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: s,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: d,
                    mode: PairMode::Offset,
                    offset: 0,
                });
                return;
            }
            if len > 16 {
                let q0 = vreg(self.op_reg(inst_idx, 2));
                let q1 = vreg(self.op_reg(inst_idx, 3));
                let m1 = self.addr_simple(16, 0);
                let m2 = self.addr_simple(16, len - 16);
                self.a.emit(A64Inst::LoadStoreFp { load: true, size: FpMemSize::Q, rt: q0, rn: s, mode: m1 });
                self.a.emit(A64Inst::LoadStoreFp { load: true, size: FpMemSize::Q, rt: q1, rn: s, mode: m2 });
                self.a.emit(A64Inst::LoadStoreFp { load: false, size: FpMemSize::Q, rt: q0, rn: d, mode: m1 });
                self.a.emit(A64Inst::LoadStoreFp { load: false, size: FpMemSize::Q, rt: q1, rn: d, mode: m2 });
                return;
            }
            let (op_l, op_s, w) = match len {
                8.. => (LdStOp::LdrX, LdStOp::StrX, 8),
                4..=7 => (LdStOp::LdrW, LdStOp::StrW, 4),
                2..=3 => (LdStOp::Ldrh, LdStOp::Strh, 2),
                _ => (LdStOp::Ldrb, LdStOp::Strb, 1),
            };
            let m1 = self.addr_simple(w, 0);
            self.a.emit(A64Inst::ldst(op_l, X16, s, m1));
            if len > w {
                let m2 = self.addr_simple(w, len - w);
                self.a.emit(A64Inst::ldst(op_l, X17, s, m2));
                self.a.emit(A64Inst::ldst(op_s, X16, d, m1));
                self.a.emit(A64Inst::ldst(op_s, X17, d, m2));
            } else {
                self.a.emit(A64Inst::ldst(op_s, X16, d, m1));
            }
            return;
        }
        let mut off = 0i64;
        if len >= 32 && self.vc.inst_ops(inst_idx).len() >= 4 {
            let q0 = vreg(self.op_reg(inst_idx, 2));
            let q1 = vreg(self.op_reg(inst_idx, 3));
            while len - off >= 32 && off <= 1008 {
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: s,
                    mode: PairMode::Offset,
                    offset: off as i16,
                });
                self.a.emit(A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rt2: q1,
                    rn: d,
                    mode: PairMode::Offset,
                    offset: off as i16,
                });
                off += 32;
            }
            if len - off >= 16 {
                let m = self.addr_simple(16, off);
                self.a.emit(A64Inst::LoadStoreFp {
                    load: true,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: s,
                    mode: m,
                });
                self.a.emit(A64Inst::LoadStoreFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: q0,
                    rn: d,
                    mode: m,
                });
                off += 16;
            }
        }
        while len - off >= 16 {
            self.a.emit(A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: X16,
                rt2: X17,
                rn: s,
                mode: PairMode::Offset,
                offset: off as i16,
            });
            self.a.emit(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: X16,
                rt2: X17,
                rn: d,
                mode: PairMode::Offset,
                offset: off as i16,
            });
            off += 16;
        }
        for (w, l, st) in [
            (8, LdStOp::LdrX, LdStOp::StrX),
            (4, LdStOp::LdrW, LdStOp::StrW),
            (2, LdStOp::Ldrh, LdStOp::Strh),
            (1, LdStOp::Ldrb, LdStOp::Strb),
        ] {
            if len - off >= w {
                let m = self.addr_simple(w, off);
                self.a.emit(A64Inst::ldst(l, X16, s, m));
                self.a.emit(A64Inst::ldst(st, X16, d, m));
                off += w;
            }
        }
    }

    /// Runtime-length inline fast-path `memcpy`: handles `len <= 32` inline using
    /// overlapping NEON/scalar loads before stores (and branchless 3-byte copy for `1..=3`),
    /// falling back to `bl sym` when `len > 32`.
    /// Inputs are pinned to `x0 = dst`, `x1 = src`, `x2 = len`; all caller-saved
    /// registers (`x0..=x18`, `x30`, `v0..=v7`, `v16..=v31`) are clobbered by `CallClobberSet`.
    fn inline_copy_dyn(&mut self, dst: Gpr, src: Gpr, len: Gpr, sym: SymRef) {
        emit_copy_dyn_32_body(&mut self.a, dst, src, len, sym, false, None);
    }

    fn inline_fill_zero_q(&mut self, d: Gpr, q: VReg, len: u32) {
        let len = i64::from(len);
        self.a.emit(A64Inst::VecMovi {
            arr: VArr::D2,
            rd: q,
            imm8: 0,
            shift: 0,
            invert: false,
        });
        let mut off = 0i64;
        while len - off >= 32 && off <= 1008 {
            self.a.emit(A64Inst::LoadStorePairFp {
                load: false,
                size: FpMemSize::Q,
                rt: q,
                rt2: q,
                rn: d,
                mode: PairMode::Offset,
                offset: off as i16,
            });
            off += 32;
        }
        while len - off >= 16 {
            let m = self.addr_simple(16, off);
            self.a.emit(A64Inst::LoadStoreFp {
                load: false,
                size: FpMemSize::Q,
                rt: q,
                rn: d,
                mode: m,
            });
            off += 16;
        }
        for (w, st) in [(8, LdStOp::StrX), (4, LdStOp::StrW), (2, LdStOp::Strh), (1, LdStOp::Strb)] {
            if len - off >= w {
                let m = self.addr_simple(w, off);
                self.a.emit(A64Inst::ldst(st, Gpr::ZR, d, m));
                off += w;
            }
        }
    }

    fn inline_fill(&mut self, d: Gpr, src: Gpr, len: u32) {
        let len = i64::from(len);
        let mut off = 0i64;
        while len - off >= 16 {
            self.a.emit(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: src,
                rt2: src,
                rn: d,
                mode: PairMode::Offset,
                offset: off as i16,
            });
            off += 16;
        }
        for (w, st) in [(8, LdStOp::StrX), (4, LdStOp::StrW), (2, LdStOp::Strh), (1, LdStOp::Strb)] {
            if len - off >= w {
                let m = self.addr_simple(w, off);
                self.a.emit(A64Inst::ldst(st, src, d, m));
                off += w;
            }
        }
    }

    fn emit_cmp_u64(&mut self, size: Size, rn: Gpr, k: u64, scratch: Gpr) {
        debug_assert_ne!(rn, scratch);
        if k < 4096 {
            self.a.emit(A64Inst::cmp_imm(size, rn, k as u16));
        } else if k & 0xfff == 0 && (k >> 12) < 4096 {
            self.a.emit(A64Inst::AddSubImm {
                op: AddSubOp::Subs,
                size,
                rd: Gpr::ZR,
                rn,
                imm12: (k >> 12) as u16,
                lsl12: true,
            });
        } else {
            self.imm(scratch, k);
            self.a.emit(A64Inst::cmp(size, rn, scratch));
        }
    }

    fn emit_sub_u64(&mut self, size: Size, dst: Gpr, src: Gpr, k: u64) {
        debug_assert_ne!(dst, src);
        if k < 4096 {
            self.a
                .emit(A64Inst::add_imm(AddSubOp::Sub, size, dst, src, k as u16));
        } else if k & 0xfff == 0 && (k >> 12) < 4096 {
            self.a.emit(A64Inst::AddSubImm {
                op: AddSubOp::Sub,
                size,
                rd: dst,
                rn: src,
                imm12: (k >> 12) as u16,
                lsl12: true,
            });
        } else {
            self.imm(dst, k);
            self.a.emit(A64Inst::add_reg(AddSubOp::Sub, size, dst, src, dst));
        }
    }

    fn emit_switch_range(&mut self, size: Size, lo: Gpr, r: SwitchRange) {
        let tgt = self.labels[r.target as usize];
        if r.lo == r.hi {
            self.emit_cmp_u64(size, lo, r.lo, X17);
            self.a.b_cond(Cond::Eq, tgt);
        } else if r.lo == 0 {
            self.emit_cmp_u64(size, lo, r.hi, X17);
            self.a.b_cond(Cond::Ls, tgt);
        } else {
            let span = r.hi - r.lo;
            self.emit_sub_u64(size, X17, lo, r.lo);
            self.emit_cmp_u64(size, X17, span, X16);
            self.a.b_cond(Cond::Ls, tgt);
        }
    }

    fn emit_switch_linear(
        &mut self,
        b: usize,
        size: Size,
        lo: Gpr,
        ranges: &[SwitchRange],
        default: MBlock,
        is_tail: bool,
    ) {
        if ranges.is_empty() {
            if is_tail {
                self.jump(b, default);
            } else {
                self.a.b(self.labels[default as usize]);
            }
            return;
        }
        for &r in &ranges[..ranges.len() - 1] {
            self.emit_switch_range(size, lo, r);
        }
        let last = *ranges.last().unwrap();
        if is_tail && self.next_is(b, last.target) && !self.next_is(b, default) {
            let def_lbl = self.labels[default as usize];
            if last.lo == last.hi {
                self.emit_cmp_u64(size, lo, last.lo, X17);
                self.a.b_cond(Cond::Ne, def_lbl);
            } else if last.lo == 0 {
                self.emit_cmp_u64(size, lo, last.hi, X17);
                self.a.b_cond(Cond::Hi, def_lbl);
            } else {
                let span = last.hi - last.lo;
                self.emit_sub_u64(size, X17, lo, last.lo);
                self.emit_cmp_u64(size, X17, span, X16);
                self.a.b_cond(Cond::Hi, def_lbl);
            }
        } else {
            self.emit_switch_range(size, lo, last);
            if is_tail {
                self.jump(b, default);
            } else {
                self.a.b(self.labels[default as usize]);
            }
        }
    }

    fn emit_switch_bsearch(
        &mut self,
        b: usize,
        size: Size,
        lo: Gpr,
        ranges: &[SwitchRange],
        default: MBlock,
        is_tail: bool,
    ) {
        if ranges.len() <= 3 {
            self.emit_switch_linear(b, size, lo, ranges, default, is_tail);
            return;
        }
        let mid = ranges.len() / 2;
        let pivot = ranges[mid];
        let left = &ranges[..mid];
        let right = &ranges[mid + 1..];
        let left_lbl = self.a.new_label();

        self.emit_cmp_u64(size, lo, pivot.lo, X17);
        self.a.b_cond(Cond::Lo, left_lbl);
        if pivot.lo == pivot.hi {
            self.a.b_cond(Cond::Eq, self.labels[pivot.target as usize]);
        } else {
            self.emit_cmp_u64(size, lo, pivot.hi, X17);
            self.a.b_cond(Cond::Ls, self.labels[pivot.target as usize]);
        }
        self.emit_switch_bsearch(b, size, lo, right, default, false);
        self.a.bind(left_lbl);
        self.emit_switch_bsearch(b, size, lo, left, default, is_tail);
    }

    fn emit_switch_chain_u64(
        &mut self,
        b: usize,
        size: Size,
        lo: Gpr,
        cases: &[(u128, MBlock)],
        default: MBlock,
    ) {
        let def_resolved = self.resolved_target[default as usize];
        let mut sorted: Vec<(u64, usize, MBlock)> = cases
            .iter()
            .enumerate()
            .map(|(idx, &(k, t))| (k as u64, idx, t))
            .collect();
        sorted.sort_unstable_by_key(|&(k, idx, _)| (k, idx));
        sorted.dedup_by_key(|e| e.0);
        sorted.retain(|&(_, _, t)| self.resolved_target[t as usize] != def_resolved);
        if sorted.is_empty() {
            self.jump(b, default);
            return;
        }

        // Collapse contiguous keys sharing the same target into unsigned ranges.
        let mut ranges: Vec<SwitchRange> = Vec::with_capacity(sorted.len());
        for &(k, _, t) in &sorted {
            let tr = self.resolved_target[t as usize];
            if let Some(last) = ranges.last_mut()
                && self.resolved_target[last.target as usize] == tr
                && last.hi.checked_add(1) == Some(k)
            {
                last.hi = k;
            } else {
                ranges.push(SwitchRange { lo: k, hi: k, target: t });
            }
        }

        // Extract single-target 64-bit bitmask clusters (`>= 3` ranges sharing one target
        // within a 64-value span `max - min <= 63`).
        loop {
            let mut by_target: Vec<(usize, usize)> = ranges
                .iter()
                .enumerate()
                .map(|(ri, r)| (self.resolved_target[r.target as usize], ri))
                .collect();
            by_target.sort_unstable();

            let mut best: Option<(usize, u64, Vec<usize>)> = None;
            for group in by_target.chunk_by(|a, b| a.0 == b.0) {
                if group.len() < 3 {
                    continue;
                }
                let mut lo_pos = 0usize;
                for (hi_pos, &(_, right_idx)) in group.iter().enumerate() {
                    let hi_bound = ranges[right_idx].hi;
                    while hi_bound - ranges[group[lo_pos].1].lo > 63 {
                        lo_pos += 1;
                    }
                    let span_cnt = hi_pos + 1 - lo_pos;
                    if span_cnt < 3 {
                        continue;
                    }
                    let key_total: u64 = group[lo_pos..=hi_pos]
                        .iter()
                        .map(|&(_, ri)| ranges[ri].hi - ranges[ri].lo + 1)
                        .sum();
                    if best
                        .as_ref()
                        .is_none_or(|&(bc, bk, _)| (span_cnt, key_total) > (bc, bk))
                    {
                        let chosen_idxs = group[lo_pos..=hi_pos].iter().map(|&(_, ri)| ri).collect();
                        best = Some((span_cnt, key_total, chosen_idxs));
                    }
                }
            }

            let Some((_, _, chosen)) = best else {
                break;
            };
            let min = ranges[chosen[0]].lo;
            let max = ranges[*chosen.last().unwrap()].hi;
            let span = max - min;
            let target = ranges[chosen[0]].target;
            let mut mask = 0u64;
            for &ri in &chosen {
                let r = ranges[ri];
                let shift = (r.lo - min) as u32;
                let width = (r.hi - r.lo + 1) as u32;
                let bits = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
                mask |= bits << shift;
            }
            let is_last = chosen.len() == ranges.len();

            let diff = if min == 0 {
                lo
            } else {
                self.emit_sub_u64(size, X17, lo, min);
                X17
            };
            self.a.emit(A64Inst::cmp_imm(size, diff, span as u16));
            if is_last {
                let def_lbl = self.labels[default as usize];
                let tgt_lbl = self.labels[target as usize];
                self.a.b_cond(Cond::Hi, def_lbl);
                self.imm(X16, mask);
                self.a
                    .emit(A64Inst::shift_reg(Shift::Lsr, Size::X, X16, X16, diff));
                if self.next_is(b, target) && !self.next_is(b, default) {
                    self.a.tbz(X16, 0, def_lbl);
                } else {
                    self.a.tbnz(X16, 0, tgt_lbl);
                    self.jump(b, default);
                }
                return;
            }
            let skip_lbl = self.a.new_label();
            let tgt_lbl = self.labels[target as usize];
            self.a.b_cond(Cond::Hi, skip_lbl);
            self.imm(X16, mask);
            self.a
                .emit(A64Inst::shift_reg(Shift::Lsr, Size::X, X16, X16, diff));
            self.a.tbnz(X16, 0, tgt_lbl);
            self.a.bind(skip_lbl);
            let mut remove = vec![false; ranges.len()];
            for ri in chosen {
                remove[ri] = true;
            }
            let mut idx = 0usize;
            ranges.retain(|_| {
                let keep = !remove[idx];
                idx += 1;
                keep
            });
        }

        if ranges.len() >= 6 {
            self.emit_switch_bsearch(b, size, lo, &ranges, default, true);
        } else {
            self.emit_switch_linear(b, size, lo, &ranges, default, true);
        }
    }

    /// Small in-range offset addressing (no scratch register).
    fn addr_simple(&self, bytes: i64, off: i64) -> AddrMode {
        if off % bytes == 0 {
            AddrMode::Scaled(off as u32)
        } else {
            AddrMode::Unscaled(off as i16)
        }
    }

    fn resolve_asm_gpr(&self, inst_idx: usize, r: AsmGpr) -> Gpr {
        match r {
            AsmGpr::Op(k) => gpr(self.op_reg(inst_idx, usize::from(k))),
            AsmGpr::Fixed(g) => g,
        }
    }

    fn resolve_asm_fpr(&self, inst_idx: usize, r: AsmFpr) -> VReg {
        match r {
            AsmFpr::Op(k) => vreg(self.op_reg(inst_idx, usize::from(k))),
            AsmFpr::Fixed(v) => v,
        }
    }

    fn emit_inline_asm(&mut self, i: usize, steps: &[AsmStep], label_count: u32) {
        let asm_labels: Vec<Label> = (0..label_count).map(|_| self.a.new_label()).collect();
        for step in steps {
            match *step {
                AsmStep::Raw(inst) => {
                    if is_a64_call(&inst) {
                        self.record_non_invoke_call();
                    }
                    self.a.emit(inst);
                }
                AsmStep::Mrs { rt, reg } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    self.a.emit(A64Inst::Mrs { rt, reg });
                }
                AsmStep::Msr { reg, rt } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    self.a.emit(A64Inst::Msr { reg, rt });
                }
                AsmStep::Mov { size, rd, src } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    match src {
                        AsmRhs::Reg(rn) => {
                            let rn = self.resolve_asm_gpr(i, rn);
                            self.a.emit(A64Inst::mov(size, rd, rn));
                        }
                        AsmRhs::Imm(v) => {
                            for inst in materialize_imm64(rd, v, size).iter() {
                                self.a.emit(*inst);
                            }
                        }
                    }
                }
                AsmStep::UnOp { op, size, rd, rn } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    let inst = match op {
                        AsmUnOp::Mvn => A64Inst::mvn(size, rd, rn),
                        AsmUnOp::Neg => A64Inst::neg(size, rd, rn),
                        AsmUnOp::Rbit => A64Inst::DataProc1 {
                            op: DataProc1Op::Rbit,
                            size,
                            rd,
                            rn,
                        },
                        AsmUnOp::Rev => A64Inst::DataProc1 {
                            op: DataProc1Op::Rev,
                            size,
                            rd,
                            rn,
                        },
                        AsmUnOp::Rev16 => A64Inst::DataProc1 {
                            op: DataProc1Op::Rev16,
                            size,
                            rd,
                            rn,
                        },
                        AsmUnOp::Rev32 => A64Inst::DataProc1 {
                            op: DataProc1Op::Rev32,
                            size,
                            rd,
                            rn,
                        },
                        AsmUnOp::Clz => A64Inst::DataProc1 {
                            op: DataProc1Op::Clz,
                            size,
                            rd,
                            rn,
                        },
                    };
                    self.a.emit(inst);
                }
                AsmStep::DataProc2(op, size, rd, rn, rm) => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    let rm = self.resolve_asm_gpr(i, rm);
                    self.a.emit(A64Inst::DataProc2 {
                        op,
                        size,
                        rd,
                        rn,
                        rm,
                    });
                }
                AsmStep::AddSub { op, size, rd, rn, rhs } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    match rhs {
                        AsmRhs::Reg(rm) => {
                            let rm = self.resolve_asm_gpr(i, rm);
                            self.a.emit(A64Inst::add_reg(op, size, rd, rn, rm));
                        }
                        AsmRhs::Imm(v) => {
                            let (imm12, lsl12) = if v < 4096 {
                                (v as u16, false)
                            } else {
                                ((v >> 12) as u16, true)
                            };
                            self.a.emit(A64Inst::AddSubImm {
                                op,
                                size,
                                rd,
                                rn,
                                imm12,
                                lsl12,
                            });
                        }
                    }
                }
                AsmStep::Logic { op, size, rd, rn, rhs } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    match rhs {
                        AsmRhs::Reg(rm) => {
                            let rm = self.resolve_asm_gpr(i, rm);
                            self.a.emit(A64Inst::logic(op, size, rd, rn, rm));
                        }
                        AsmRhs::Imm(v) => {
                            let iop = match op {
                                LogicOp::And => LogicImmOp::And,
                                LogicOp::Orr => LogicImmOp::Orr,
                                LogicOp::Eor => LogicImmOp::Eor,
                                LogicOp::Ands => LogicImmOp::Ands,
                                _ => unreachable!("validated by inline asm parser"),
                            };
                            self.a.emit(
                                A64Inst::logic_imm(iop, size, rd, rn, v)
                                    .expect("validated bitmask"),
                            );
                        }
                    }
                }
                AsmStep::Shift { shift, size, rd, rn, rhs } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    match rhs {
                        AsmRhs::Reg(rm) => {
                            let rm = self.resolve_asm_gpr(i, rm);
                            self.a.emit(A64Inst::shift_reg(shift, size, rd, rn, rm));
                        }
                        AsmRhs::Imm(v) => {
                            let sh = v as u8;
                            let inst = match shift {
                                crate::enc::Shift::Lsl => A64Inst::lsl_imm(size, rd, rn, sh),
                                crate::enc::Shift::Lsr => A64Inst::lsr_imm(size, rd, rn, sh),
                                crate::enc::Shift::Asr => A64Inst::asr_imm(size, rd, rn, sh),
                                crate::enc::Shift::Ror => A64Inst::ror_imm(size, rd, rn, sh),
                            };
                            self.a.emit(inst);
                        }
                    }
                }
                AsmStep::Cmp { is_cmn, size, rn, rhs } => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    let op = if is_cmn { AddSubOp::Adds } else { AddSubOp::Subs };
                    match rhs {
                        AsmRhs::Reg(rm) => {
                            let rm = self.resolve_asm_gpr(i, rm);
                            self.a.emit(A64Inst::add_reg(op, size, Gpr::ZR, rn, rm));
                        }
                        AsmRhs::Imm(v) => {
                            let (imm12, lsl12) = if v < 4096 {
                                (v as u16, false)
                            } else {
                                ((v >> 12) as u16, true)
                            };
                            self.a.emit(A64Inst::AddSubImm {
                                op,
                                size,
                                rd: Gpr::ZR,
                                rn,
                                imm12,
                                lsl12,
                            });
                        }
                    }
                }
                AsmStep::Tst { size, rn, rhs } => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    match rhs {
                        AsmRhs::Reg(rm) => {
                            let rm = self.resolve_asm_gpr(i, rm);
                            self.a.emit(A64Inst::tst(size, rn, rm));
                        }
                        AsmRhs::Imm(v) => {
                            self.a.emit(
                                A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, rn, v)
                                    .expect("validated bitmask"),
                            );
                        }
                    }
                }
                AsmStep::LdSt {
                    load,
                    op,
                    rt,
                    rn,
                    off,
                } => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    let (eff_rn, mode) = match off {
                        AsmMemOff::Imm(offset) => {
                            self.x17_sp_base = None;
                            let res = self.addr(rn, op.bytes(), offset);
                            self.x17_sp_base = None;
                            res
                        }
                        AsmMemOff::Reg {
                            rm,
                            extend,
                            shifted,
                        } => (
                            rn,
                            AddrMode::Reg {
                                rm: self.resolve_asm_gpr(i, rm),
                                extend,
                                shifted,
                            },
                        ),
                    };
                    match (op, rt) {
                        (MemOp::Int(iop), AsmDataReg::Gpr(g)) => {
                            let rt = self.resolve_asm_gpr(i, g);
                            self.a.emit(A64Inst::ldst(iop, rt, eff_rn, mode));
                        }
                        (MemOp::Fp(fsz), AsmDataReg::Fpr(f)) => {
                            let rt = self.resolve_asm_fpr(i, f);
                            self.a.emit(A64Inst::LoadStoreFp {
                                load,
                                size: fsz,
                                rt,
                                rn: eff_rn,
                                mode,
                            });
                        }
                        _ => unreachable!("inline asm load/store reg class mismatch"),
                    }
                }
                AsmStep::Prfm {
                    prfop,
                    rn,
                    off,
                    unscaled,
                } => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    let (eff_rn, mode) = match off {
                        AsmMemOff::Imm(offset) if unscaled && (-256..=255).contains(&offset) => {
                            (rn, AddrMode::Unscaled(offset as i16))
                        }
                        AsmMemOff::Imm(offset) => {
                            self.x17_sp_base = None;
                            let res = self.addr(rn, 8, offset);
                            self.x17_sp_base = None;
                            res
                        }
                        AsmMemOff::Reg {
                            rm,
                            extend,
                            shifted,
                        } => (
                            rn,
                            AddrMode::Reg {
                                rm: self.resolve_asm_gpr(i, rm),
                                extend,
                                shifted,
                            },
                        ),
                    };
                    self.a.emit(A64Inst::Prfm {
                        prfop,
                        rn: eff_rn,
                        mode,
                    });
                }
                AsmStep::VMov { rd, rn } => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::vmov(rd, rn));
                }
                AsmStep::VecBin(op, arr, rd, rn, rm) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    let rm = self.resolve_asm_fpr(i, rm);
                    self.a.emit(A64Inst::vec(op, arr, rd, rn, rm));
                }
                AsmStep::VecIndexed(op, arr, rd, rn, rm, index) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    let rm = self.resolve_asm_fpr(i, rm);
                    self.a.emit(A64Inst::VecIndexed {
                        op,
                        arr,
                        rd,
                        rn,
                        rm,
                        index,
                    });
                }
                AsmStep::VecDupElem(arr, rd, rn, index) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::VecDupElement {
                        arr,
                        rd,
                        rn,
                        index,
                    });
                }
                AsmStep::VecUn(op, arr, rd, rn) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::vec_un(op, arr, rd, rn));
                }
                AsmStep::VecShiftImm(op, arr, rd, rn, shift) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::VecShiftImm {
                        op,
                        arr,
                        rd,
                        rn,
                        shift,
                    });
                }
                AsmStep::Crypto2(op, rd, rn) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::Crypto2 { op, rd, rn });
                }
                AsmStep::Crypto3(op, rd, rn, rm) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    let rm = self.resolve_asm_fpr(i, rm);
                    self.a.emit(A64Inst::Crypto3 { op, rd, rn, rm });
                }
                AsmStep::FpUnary { op, size, rd, rn } => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::FpUnary { op, size, rd, rn });
                }
                AsmStep::FpBinary {
                    op,
                    size,
                    rd,
                    rn,
                    rm,
                } => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    let rm = self.resolve_asm_fpr(i, rm);
                    self.a.emit(A64Inst::FpBinary {
                        op,
                        size,
                        rd,
                        rn,
                        rm,
                    });
                }
                AsmStep::FpTernary(op, size, rd, rn, rm, ra) => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    let rm = self.resolve_asm_fpr(i, rm);
                    let ra = self.resolve_asm_fpr(i, ra);
                    self.a.emit(A64Inst::FpTernary {
                        op,
                        size,
                        rd,
                        rn,
                        rm,
                        ra,
                    });
                }
                AsmStep::FpCvt { from, to, rd, rn } => {
                    let rd = self.resolve_asm_fpr(i, rd);
                    let rn = self.resolve_asm_fpr(i, rn);
                    self.a.emit(A64Inst::FpCvt { from, to, rd, rn });
                }
                AsmStep::CondSelect {
                    op,
                    size,
                    rd,
                    rn,
                    rm,
                    cond,
                } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    let rm = self.resolve_asm_gpr(i, rm);
                    self.a.emit(A64Inst::CondSelect {
                        op,
                        size,
                        rd,
                        rn,
                        rm,
                        cond,
                    });
                }
                AsmStep::CondCompare(op, size, rn, rhs, nzcv, cond) => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    let rhs = match rhs {
                        AsmRhs::Reg(rm) => CcmpRhs::Reg(self.resolve_asm_gpr(i, rm)),
                        AsmRhs::Imm(v) => CcmpRhs::Imm(v as u8),
                    };
                    self.a.emit(A64Inst::CondCompare {
                        op,
                        size,
                        rn,
                        rhs,
                        nzcv,
                        cond,
                    });
                }
                AsmStep::AddSubCarry {
                    op,
                    size,
                    rd,
                    rn,
                    rm,
                } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let rn = self.resolve_asm_gpr(i, rn);
                    let rm = self.resolve_asm_gpr(i, rm);
                    self.a.emit(A64Inst::AddSubCarry {
                        op,
                        size,
                        rd,
                        rn,
                        rm,
                    });
                }
                AsmStep::LoadAcquire { size, rt, rn } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::LoadAcquire { size, rt, rn });
                }
                AsmStep::StoreRelease { size, rt, rn } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::StoreRelease { size, rt, rn });
                }
                AsmStep::LoadStorePair {
                    op,
                    rt,
                    rt2,
                    rn,
                    mode,
                    offset,
                } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt2 = self.resolve_asm_gpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::LoadStorePair {
                        op,
                        rt,
                        rt2,
                        rn,
                        mode,
                        offset,
                    });
                }
                AsmStep::LoadStorePairFp {
                    load,
                    size,
                    rt,
                    rt2,
                    rn,
                    mode,
                    offset,
                } => {
                    let rt = self.resolve_asm_fpr(i, rt);
                    let rt2 = self.resolve_asm_fpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::LoadStorePairFp {
                        load,
                        size,
                        rt,
                        rt2,
                        rn,
                        mode,
                        offset,
                    });
                }
                AsmStep::SysCache { base_word, rt } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt_bits = if rt.is_zr() { 31u32 } else { rt.hw() };
                    self.a.emit(A64Inst::RawWord(base_word | rt_bits));
                }
                AsmStep::RawVec3 {
                    base_word,
                    rd,
                    rn,
                    rm,
                    rm_low16,
                } => {
                    let rd = self.resolve_asm_fpr(i, rd).hw();
                    let rn = self.resolve_asm_fpr(i, rn).hw();
                    let rm = self.resolve_asm_fpr(i, rm).hw();
                    debug_assert!(
                        !rm_low16 || rm < 16,
                        "inline asm indexed .h operand requires v0..v15, got v{rm}"
                    );
                    let rm_bits = if rm_low16 { rm & 0xF } else { rm };
                    self.a
                        .emit(A64Inst::RawWord(base_word | (rm_bits << 16) | (rn << 5) | rd));
                }
                AsmStep::LoadExclusive {
                    acquire,
                    size,
                    rt,
                    rn,
                } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::LoadExclusive {
                        acquire,
                        size,
                        rt,
                        rn,
                    });
                }
                AsmStep::StoreExclusive {
                    release,
                    size,
                    rs,
                    rt,
                    rn,
                } => {
                    let rs = self.resolve_asm_gpr(i, rs);
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::StoreExclusive {
                        release,
                        size,
                        rs,
                        rt,
                        rn,
                    });
                }
                AsmStep::LoadExclusivePair {
                    acquire,
                    size,
                    rt,
                    rt2,
                    rn,
                } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt2 = self.resolve_asm_gpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::LoadExclusivePair {
                        acquire,
                        size,
                        rt,
                        rt2,
                        rn,
                    });
                }
                AsmStep::StoreExclusivePair {
                    release,
                    size,
                    rs,
                    rt,
                    rt2,
                    rn,
                } => {
                    let rs = self.resolve_asm_gpr(i, rs);
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt2 = self.resolve_asm_gpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::StoreExclusivePair {
                        release,
                        size,
                        rs,
                        rt,
                        rt2,
                        rn,
                    });
                }
                AsmStep::Cas(size, acquire, release, rs, rt, rn) => {
                    let rs = self.resolve_asm_gpr(i, rs);
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::Cas {
                        size,
                        acquire,
                        release,
                        rs,
                        rt,
                        rn,
                    });
                }
                AsmStep::Casp(size, acquire, release, rs, rt, rn) => {
                    let rs = self.resolve_asm_gpr(i, rs);
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::Casp {
                        size,
                        acquire,
                        release,
                        rs,
                        rt,
                        rn,
                    });
                }
                AsmStep::LoadStorePairOrdered { load, rt, rt2, rn } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt2 = self.resolve_asm_gpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a
                        .emit(A64Inst::LoadStorePairOrdered { load, rt, rt2, rn });
                }
                AsmStep::AtomicPair128(op, acquire, release, rt, rt2, rn) => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let rt2 = self.resolve_asm_gpr(i, rt2);
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::AtomicPair128 {
                        op,
                        acquire,
                        release,
                        rt,
                        rt2,
                        rn,
                    });
                }
                AsmStep::Label(slot) => {
                    self.a.bind(asm_labels[slot as usize]);
                }
                AsmStep::Branch { cond, label_slot } => {
                    let target = asm_labels[label_slot as usize];
                    match cond {
                        Some(cond) => self.a.b_cond(cond, target),
                        None => self.a.b(target),
                    }
                }
                AsmStep::Adr { rd, label_slot } => {
                    let rd = self.resolve_asm_gpr(i, rd);
                    let target = asm_labels[label_slot as usize];
                    self.a.adr(rd, target);
                }
                AsmStep::Bl { label_slot } => {
                    let target = asm_labels[label_slot as usize];
                    self.record_non_invoke_call();
                    self.a.bl(target);
                }
                AsmStep::Cbz {
                    size,
                    nonzero,
                    rt,
                    label_slot,
                } => {
                    let rt = self.resolve_asm_gpr(i, rt);
                    let target = asm_labels[label_slot as usize];
                    if nonzero {
                        self.a.cbnz(size, rt, target);
                    } else {
                        self.a.cbz(size, rt, target);
                    }
                }
                AsmStep::Ret(rn) => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::Ret { rn });
                }
                AsmStep::Br(rn) => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.a.emit(A64Inst::Br { rn });
                }
                AsmStep::Blr(rn) => {
                    let rn = self.resolve_asm_gpr(i, rn);
                    self.record_non_invoke_call();
                    self.a.emit(A64Inst::Blr { rn });
                }
            }
        }
    }
}

#[inline]
fn trap_imm(kind: &MKind) -> Option<u16> {
    match *kind {
        MKind::Trap { imm } | MKind::Unreachable { imm } => Some(imm),
        _ => None,
    }
}

/// Returns `true` when `data` is a single-step pure, `nomem`, non-unwinding,
/// returning NEON `xtn` with no labels, safe to emit unpinned so
/// `peephole_ushr_xtn_to_shrn` can fuse `ushr; xtn -> shrn`.
#[inline]
fn is_unpinned_pure_xtn(data: &InlineAsmData) -> bool {
    data.label_count == 0
        && data.pure_asm
        && data.nomem
        && !data.may_unwind
        && !data.noreturn
        && matches!(
            data.steps.as_slice(),
            [AsmStep::VecUn(VecUnOp::Xtn, VArr::B8 | VArr::H4 | VArr::S2, _, _)]
        )
}

#[inline]
fn is_a64_call(inst: &A64Inst) -> bool {
    match *inst {
        A64Inst::Bl { .. } | A64Inst::Blr { .. } => true,
        A64Inst::RawWord(w) => {
            (w & 0xFC00_0000) == 0x9400_0000
                || (w & 0xFFFF_FC1F) == 0xD63F_0000
                || (w & 0xFFFF_F81F) == 0xD63F_081F
                || (w & 0xFFFF_F800) == 0xD73F_0800
        }
        _ => false,
    }
}

#[inline]
fn gpr_is_x17_or_sp(r: Gpr) -> bool {
    r == X17 || r.is_sp()
}

#[inline]
fn addr_mode_writes_x17_or_sp(rn: Gpr, mode: AddrMode) -> bool {
    matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)) && gpr_is_x17_or_sp(rn)
}

#[inline]
fn pair_mode_writes_x17_or_sp(rn: Gpr, mode: PairMode) -> bool {
    matches!(mode, PairMode::PreIndex | PairMode::PostIndex) && gpr_is_x17_or_sp(rn)
}

/// Returns `true` if `inst` may overwrite `x17` or `sp` (or transfer control / act opaquely).
fn a64_writes_x17_or_sp(inst: &A64Inst) -> bool {
    match *inst {
        A64Inst::AddSubImm { rd, .. }
        | A64Inst::AddSubShifted { rd, .. }
        | A64Inst::AddSubExtended { rd, .. }
        | A64Inst::AddSubCarry { rd, .. }
        | A64Inst::LogicalShifted { rd, .. }
        | A64Inst::LogicalImm { rd, .. }
        | A64Inst::MovWide { rd, .. }
        | A64Inst::DataProc3 { rd, .. }
        | A64Inst::DataProc2 { rd, .. }
        | A64Inst::DataProc1 { rd, .. }
        | A64Inst::Bitfield { rd, .. }
        | A64Inst::Extr { rd, .. }
        | A64Inst::CondSelect { rd, .. }
        | A64Inst::Adr { rd, .. }
        | A64Inst::Adrp { rd, .. }
        | A64Inst::LoadLiteral { rt: rd, .. }
        | A64Inst::FmovToGpr { rd, .. }
        | A64Inst::FmovToGprHigh { rd, .. }
        | A64Inst::FpToInt { rd, .. }
        | A64Inst::VecUmov { rd, .. }
        | A64Inst::VecSmov { rd, .. }
        | A64Inst::Mrs { rt: rd, .. } => gpr_is_x17_or_sp(rd),
        A64Inst::LoadStore { op, rt, rn, mode } => {
            let is_load = !matches!(
                op,
                LdStOp::Strb | LdStOp::Strh | LdStOp::StrW | LdStOp::StrX
            );
            (is_load && gpr_is_x17_or_sp(rt)) || addr_mode_writes_x17_or_sp(rn, mode)
        }
        A64Inst::LoadStoreFp { rn, mode, .. } => addr_mode_writes_x17_or_sp(rn, mode),
        A64Inst::Prfm { .. } => false,
        A64Inst::LoadStorePair {
            op,
            rt,
            rt2,
            rn,
            mode,
            ..
        } => {
            let is_load = !matches!(op, PairOp::StpW | PairOp::StpX);
            (is_load && (gpr_is_x17_or_sp(rt) || gpr_is_x17_or_sp(rt2)))
                || pair_mode_writes_x17_or_sp(rn, mode)
        }
        A64Inst::LoadStorePairFp { rn, mode, .. } => pair_mode_writes_x17_or_sp(rn, mode),
        A64Inst::LoadExclusive { rt, .. }
        | A64Inst::LoadAcquire { rt, .. }
        | A64Inst::LoadAcquireRcpc { rt, .. } => {
            gpr_is_x17_or_sp(rt)
        }
        A64Inst::StoreExclusive { rs, .. } | A64Inst::StoreExclusivePair { rs, .. } => {
            gpr_is_x17_or_sp(rs)
        }
        A64Inst::LoadExclusivePair { rt, rt2, .. } => {
            gpr_is_x17_or_sp(rt) || gpr_is_x17_or_sp(rt2)
        }
        A64Inst::VecLdSt1 { rn, post, .. } => post.is_some() && gpr_is_x17_or_sp(rn),
        A64Inst::CondCompare { .. }
        | A64Inst::StoreRelease { .. }
        | A64Inst::Clrex
        | A64Inst::Barrier { .. }
        | A64Inst::Isb
        | A64Inst::Sb
        | A64Inst::LoadLiteralFp { .. }
        | A64Inst::FpUnary { .. }
        | A64Inst::FpCvt { .. }
        | A64Inst::FpBinary { .. }
        | A64Inst::FpTernary { .. }
        | A64Inst::FpCmp { .. }
        | A64Inst::FpCsel { .. }
        | A64Inst::FpMovImm { .. }
        | A64Inst::FmovFromGpr { .. }
        | A64Inst::FmovFromGprHigh { .. }
        | A64Inst::IntToFp { .. }
        | A64Inst::VecBinary { .. }
        | A64Inst::VecIndexed { .. }
        | A64Inst::VecUnary { .. }
        | A64Inst::VecAcross { .. }
        | A64Inst::VecShiftImm { .. }
        | A64Inst::VecDupElement { .. }
        | A64Inst::VecDupGpr { .. }
        | A64Inst::VecInsGpr { .. }
        | A64Inst::VecInsElement { .. }
        | A64Inst::VecExt { .. }
        | A64Inst::VecTbl { .. }
        | A64Inst::VecMovi { .. }
        | A64Inst::VecFmovImm { .. }
        | A64Inst::Crypto2 { .. }
        | A64Inst::Crypto3 { .. }
        | A64Inst::Nop
        | A64Inst::Hint { .. }
        | A64Inst::Msr { .. }
        | A64Inst::MsrImm { .. } => false,
        A64Inst::Cas { .. }
        | A64Inst::Casp { .. }
        | A64Inst::AtomicRmw { .. }
        | A64Inst::LoadStorePairOrdered { .. }
        | A64Inst::AtomicPair128 { .. }
        | A64Inst::B { .. }
        | A64Inst::Bl { .. }
        | A64Inst::Br { .. }
        | A64Inst::Blr { .. }
        | A64Inst::Ret { .. }
        | A64Inst::BCond { .. }
        | A64Inst::Cbz { .. }
        | A64Inst::Tbz { .. }
        | A64Inst::Brk { .. }
        | A64Inst::Udf { .. }
        | A64Inst::Svc { .. }
        | A64Inst::RawWord(_) => true,
    }
}

/// Resolves `(base_gpr, byte_offset)` for an [`MKind::Mem`] instruction.
fn resolve_mem_base(layout: &FrameLayout, base: MBase, off: i64, reg_rn: Option<Gpr>) -> (Gpr, i64) {
    match base {
        MBase::Reg => (reg_rn.expect("MBase::Reg requires base GPR"), off),
        MBase::Frame(obj) => (
            Gpr::SP,
            (layout.obj_offsets[obj as usize] as i64).wrapping_add(off),
        ),
        MBase::OutArg => (Gpr::SP, off),
        MBase::InArg => {
            if layout.frameless {
                (Gpr::SP, (layout.locals_size as i64).wrapping_add(off))
            } else {
                (Gpr::FP, 16i64.wrapping_add(off))
            }
        }
    }
}

/// Returns `true` for 64-bit GPR or 128-bit vector / scalar FP self-copies that are
/// pure no-ops. Never matches 32-bit `mov w, w` (which zeroes upper 32 bits) or
/// 64-bit `orr v.8b, v.8b, v.8b` (which zeroes upper 64 bits).
fn is_noop_self_copy(inst: &A64Inst) -> bool {
    match *inst {
        A64Inst::LogicalShifted {
            op: LogicOp::Orr,
            size: Size::X,
            rd,
            rn,
            rm,
            shift: Shift::Lsl,
            amount: 0,
        } => (rn.is_zr() && rd == rm) || (rm.is_zr() && rd == rn),
        A64Inst::AddSubImm {
            op: AddSubOp::Add | AddSubOp::Sub,
            size: Size::X,
            rd,
            rn,
            imm12: 0,
            lsl12: false,
        } => rd == rn,
        A64Inst::VecBinary {
            op: VecBinOp::Orr,
            arr: VArr::B16,
            rd,
            rn,
            rm,
        } => rd == rn && rd == rm,
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Post-Index Writeback Fusion (`05-wz-regalloc-and-arm64.md` §8.1)
// ---------------------------------------------------------------------------

/// Matches a post-regalloc base-register zero-offset load/store eligible for
/// post-index writeback, returning its physical base register `Rn`.
fn extract_zero_mem(vc: &VCode, alloc: &AllocOutput, i: usize) -> Option<Gpr> {
    let vi = &vc.insts[i];
    let allocs = alloc.inst_allocs(Inst(i as u32));
    match &vi.kind {
        MKind::Mem {
            op,
            base: MBase::Reg,
            off: 0,
            zero,
            ..
        } => {
            let rn = gpr(allocs[usize::from(!*zero)]);
            if rn.is_sp() || rn.is_zr() {
                return None;
            }
            if !*zero
                && let MemOp::Int(_) = op
                && gpr(allocs[0]) == rn
            {
                return None;
            }
            Some(rn)
        }
        MKind::Real(A64Inst::LoadStore {
            rt,
            rn,
            mode: AddrMode::Scaled(0) | AddrMode::Unscaled(0),
            ..
        }) => {
            if rn.is_sp() || rn.is_zr() {
                return None;
            }
            let prn = gpr(allocs[rn.index() as usize]);
            if prn.is_sp() || prn.is_zr() {
                return None;
            }
            if !rt.is_sp() && !rt.is_zr() && gpr(allocs[rt.index() as usize]) == prn {
                return None;
            }
            Some(prn)
        }
        MKind::Real(A64Inst::LoadStoreFp {
            rn,
            mode: AddrMode::Scaled(0) | AddrMode::Unscaled(0),
            ..
        }) => {
            if rn.is_sp() || rn.is_zr() {
                return None;
            }
            let prn = gpr(allocs[rn.index() as usize]);
            if prn.is_sp() || prn.is_zr() {
                return None;
            }
            Some(prn)
        }
        _ => None,
    }
}

/// Matches a post-regalloc in-place `add/sub Rn, Rn, #imm` (`-256 <= delta <= 255`, `delta != 0`).
fn extract_inplace_addsub(vc: &VCode, alloc: &AllocOutput, j: usize) -> Option<(Gpr, i16)> {
    let MKind::Real(A64Inst::AddSubImm {
        op,
        size: Size::X,
        rd,
        rn,
        imm12,
        lsl12: false,
    }) = vc.insts[j].kind
    else {
        return None;
    };
    if !matches!(op, AddSubOp::Add | AddSubOp::Sub) || rd.is_sp() || rd.is_zr() || rn.is_sp() || rn.is_zr() {
        return None;
    }
    let allocs = alloc.inst_allocs(Inst(j as u32));
    let prd = gpr(allocs[rd.index() as usize]);
    let prn = gpr(allocs[rn.index() as usize]);
    if prd != prn || prn.is_sp() || prn.is_zr() {
        return None;
    }
    let delta: i32 = if op == AddSubOp::Add {
        i32::from(imm12)
    } else {
        -i32::from(imm12)
    };
    if delta == 0 || !(-256..=255).contains(&delta) {
        return None;
    }
    Some((prn, delta as i16))
}

fn edits_touch_gpr(alloc: &AllocOutput, pt: InstPoint, target: Gpr) -> bool {
    let target_preg = crate::regs::px(target.index());
    alloc.edits_at(pt).iter().any(|pe| match pe.edit {
        Edit::Move { from, to, .. } => from == target_preg || to == target_preg,
        Edit::Spill { src, .. } => src == target_preg,
        Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => dst == target_preg,
    })
}

/// Returns `true` if instruction `k` (between a load/store and a block's conditional
/// branch) can safely be crossed by post-index writeback on `target_rn`.
fn can_cross_for_post_index(vc: &VCode, alloc: &AllocOutput, k: usize, target_rn: Gpr) -> bool {
    let inst = Inst(k as u32);
    if edits_touch_gpr(alloc, InstPoint::use_pt(inst), target_rn)
        || edits_touch_gpr(alloc, InstPoint::def_pt(inst), target_rn)
    {
        return false;
    }
    let target_preg = crate::regs::px(target_rn.index());
    if alloc.inst_allocs(inst).contains(&target_preg) {
        return false;
    }
    matches!(
        vc.insts[k].kind,
        MKind::Nop
            | MKind::BrFlags { .. }
            | MKind::BrZero { .. }
            | MKind::BrBit { .. }
            | MKind::Real(
                A64Inst::AddSubImm { .. }
                    | A64Inst::AddSubShifted { .. }
                    | A64Inst::LogicalImm { .. }
                    | A64Inst::LogicalShifted { .. }
                    | A64Inst::CondCompare { .. }
            )
    )
}

fn is_post_index_barrier(kind: &MKind) -> bool {
    matches!(
        kind,
        MKind::Call { .. }
            | MKind::TailCall { .. }
            | MKind::Invoke { .. }
            | MKind::InlineAsm(_)
            | MKind::Ret
            | MKind::Jump { .. }
            | MKind::BrFlags { .. }
            | MKind::BrZero { .. }
            | MKind::BrBit { .. }
            | MKind::SwitchChain(_)
            | MKind::JumpTable(_)
            | MKind::Trap { .. }
            | MKind::Unreachable { .. }
            | MKind::InlineCopy { .. }
            | MKind::InlineCopyDyn { .. }
            | MKind::InlineFill { .. }
            | MKind::InlineFillDyn { .. }
            | MKind::Tlv { .. }
            | MKind::AtomicRmwLlsc { .. }
            | MKind::AtomicCasLlsc { .. }
            | MKind::AtomicCas128Lse { .. }
            | MKind::AtomicCas128Llsc { .. }
            | MKind::AtomicLoad128Lse2 { .. }
            | MKind::AtomicLoad128Llsc { .. }
            | MKind::AtomicStore128Llsc { .. }
            | MKind::AtomicRmw128Llsc { .. }
    )
}

fn compute_post_index_fusion(vc: &VCode, alloc: &AllocOutput) -> PostIndexPlan {
    let n = vc.insts.len();
    let mut post_index = vec![None; n];
    let mut skip_inst = vec![false; n];

    // 1. Intra-block fusion: `ldr/str Rt, [Rn, #0]` followed by `add/sub Rn, Rn, #imm9`
    //    (allowing intervening instructions that do not touch `Rn` and are not barriers).
    for blk in &vc.blocks {
        let start = blk.start as usize;
        let end = blk.end as usize;
        for i in start..end {
            if post_index[i].is_some() || skip_inst[i] {
                continue;
            }
            let Some(rn) = extract_zero_mem(vc, alloc, i) else {
                continue;
            };
            let i_inst = Inst(i as u32);
            if edits_touch_gpr(alloc, InstPoint::def_pt(i_inst), rn) {
                continue;
            }
            let rn_preg = crate::regs::px(rn.index());
            for j in (i + 1)..end {
                if post_index[j].is_some() || skip_inst[j] {
                    break;
                }
                let j_inst = Inst(j as u32);
                if let Some((add_rn, delta)) = extract_inplace_addsub(vc, alloc, j)
                    && rn == add_rn
                {
                    if !edits_touch_gpr(alloc, InstPoint::use_pt(j_inst), rn) {
                        post_index[i] = Some(delta);
                        skip_inst[j] = true;
                    }
                    break;
                }
                if is_post_index_barrier(&vc.insts[j].kind)
                    || alloc.inst_allocs(j_inst).contains(&rn_preg)
                    || edits_touch_gpr(alloc, InstPoint::use_pt(j_inst), rn)
                    || edits_touch_gpr(alloc, InstPoint::def_pt(j_inst), rn)
                {
                    break;
                }
            }
        }
    }

    // 2. Cross-branch safe merge: `B0` ends with `ldr/str Rt, [Rn, #0]` (+ optional
    //    `cmp`/`tst` not touching `Rn`) + conditional branch `B0 -> {B1, B2}`, where
    //    BOTH `B1` and `B2` (each having sole pred `B0`, no entry edits) begin with
    //    the identical `add/sub Rn, Rn, #imm9`.
    for (b, blk) in vc.blocks.iter().enumerate() {
        if blk.succs.len() != 2 || blk.end <= blk.start {
            continue;
        }
        let s1 = blk.succs[0].index();
        let s2 = blk.succs[1].index();
        if s1 == s2 {
            continue;
        }
        let b1 = &vc.blocks[s1];
        let b2 = &vc.blocks[s2];
        if b1.preds != [Block(b as u32)]
            || b2.preds != [Block(b as u32)]
            || b1.end <= b1.start
            || b2.end <= b2.start
        {
            continue;
        }
        let j1 = b1.start as usize;
        let j2 = b2.start as usize;
        if skip_inst[j1] || skip_inst[j2] {
            continue;
        }
        if !alloc.edits_at(InstPoint::use_pt(Inst(j1 as u32))).is_empty()
            || !alloc.edits_at(InstPoint::use_pt(Inst(j2 as u32))).is_empty()
        {
            continue;
        }
        let Some((rn, delta)) = extract_inplace_addsub(vc, alloc, j1) else {
            continue;
        };
        let Some((rn2, delta2)) = extract_inplace_addsub(vc, alloc, j2) else {
            continue;
        };
        if rn != rn2 || delta != delta2 {
            continue;
        }

        let term_idx = blk.end as usize - 1;
        if !matches!(
            vc.insts[term_idx].kind,
            MKind::BrFlags { .. } | MKind::BrZero { .. } | MKind::BrBit { .. }
        ) {
            continue;
        }
        if !can_cross_for_post_index(vc, alloc, term_idx, rn) {
            continue;
        }
        let mut cursor = term_idx;
        while cursor > blk.start as usize {
            cursor -= 1;
            if post_index[cursor].is_none()
                && !skip_inst[cursor]
                && extract_zero_mem(vc, alloc, cursor) == Some(rn)
                && alloc
                    .edits_at(InstPoint::def_pt(Inst(cursor as u32)))
                    .is_empty()
            {
                post_index[cursor] = Some(delta);
                skip_inst[j1] = true;
                skip_inst[j2] = true;
                break;
            }
            if !can_cross_for_post_index(vc, alloc, cursor, rn) {
                break;
            }
        }
    }

    PostIndexPlan {
        post_index,
        skip_inst,
    }
}

// ---------------------------------------------------------------------------
// Post-RA Adjacent Load/Store Pairing (`ldp` / `stp`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairKind {
    W,
    X,
    Sw,
    FpS,
    FpD,
    FpQ,
}

impl PairKind {
    const fn bytes(self) -> i64 {
        match self {
            PairKind::W | PairKind::Sw | PairKind::FpS => 4,
            PairKind::X | PairKind::FpD => 8,
            PairKind::FpQ => 16,
        }
    }
}

#[derive(Clone, Copy)]
enum PairReg {
    Gpr(Gpr),
    Fp(VReg),
}

#[derive(Clone, Copy)]
struct PairCand {
    load: bool,
    kind: PairKind,
    rt: PairReg,
    rn: Gpr,
    off: i64,
}

fn extract_pair_cand(
    vc: &VCode,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    i: usize,
) -> Option<PairCand> {
    let vi = &vc.insts[i];
    let allocs = alloc.inst_allocs(Inst(i as u32));
    match &vi.kind {
        MKind::Mem {
            load,
            op,
            base,
            off,
            volatile,
            zero,
        } => {
            if *volatile {
                return None;
            }
            let reg_rn = (*base == MBase::Reg).then(|| gpr(allocs[usize::from(!*zero)]));
            let (rn, resolved_off) = resolve_mem_base(layout, *base, *off, reg_rn);
            if rn.is_zr() {
                return None;
            }
            let (kind, rt) = match *op {
                MemOp::Int(iop) => {
                    let kind = match (iop, *load) {
                        (LdStOp::LdrW, true) | (LdStOp::StrW, false) => PairKind::W,
                        (LdStOp::LdrX, true) | (LdStOp::StrX, false) => PairKind::X,
                        (LdStOp::Ldrsw, true) => PairKind::Sw,
                        _ => return None,
                    };
                    let rt = if *zero { Gpr::ZR } else { gpr(allocs[0]) };
                    (kind, PairReg::Gpr(rt))
                }
                MemOp::Fp(fsz) => {
                    let kind = match fsz {
                        FpMemSize::S => PairKind::FpS,
                        FpMemSize::D => PairKind::FpD,
                        FpMemSize::Q => PairKind::FpQ,
                        FpMemSize::B | FpMemSize::H => return None,
                    };
                    (kind, PairReg::Fp(vreg(allocs[0])))
                }
            };
            Some(PairCand {
                load: *load,
                kind,
                rt,
                rn,
                off: resolved_off,
            })
        }
        MKind::Real(A64Inst::LoadStore { op, rt, rn, mode }) => {
            let off = match *mode {
                AddrMode::Scaled(u) => i64::from(u),
                AddrMode::Unscaled(s) => i64::from(s),
                _ => return None,
            };
            let (load, kind) = match *op {
                LdStOp::LdrW => (true, PairKind::W),
                LdStOp::StrW => (false, PairKind::W),
                LdStOp::LdrX => (true, PairKind::X),
                LdStOp::StrX => (false, PairKind::X),
                LdStOp::Ldrsw => (true, PairKind::Sw),
                _ => return None,
            };
            if rn.is_zr() || rt.is_sp() {
                return None;
            }
            let prn = if rn.is_sp() {
                Gpr::SP
            } else {
                gpr(allocs[rn.index() as usize])
            };
            if prn.is_zr() {
                return None;
            }
            let prt = if rt.is_zr() {
                Gpr::ZR
            } else {
                gpr(allocs[rt.index() as usize])
            };
            Some(PairCand {
                load,
                kind,
                rt: PairReg::Gpr(prt),
                rn: prn,
                off,
            })
        }
        MKind::Real(A64Inst::LoadStoreFp {
            load,
            size,
            rt,
            rn,
            mode,
        }) => {
            let off = match *mode {
                AddrMode::Scaled(u) => i64::from(u),
                AddrMode::Unscaled(s) => i64::from(s),
                _ => return None,
            };
            let kind = match *size {
                FpMemSize::S => PairKind::FpS,
                FpMemSize::D => PairKind::FpD,
                FpMemSize::Q => PairKind::FpQ,
                FpMemSize::B | FpMemSize::H => return None,
            };
            if rn.is_zr() {
                return None;
            }
            let prn = if rn.is_sp() {
                Gpr::SP
            } else {
                gpr(allocs[rn.index() as usize])
            };
            if prn.is_zr() {
                return None;
            }
            let prt = vreg(allocs[rt.hw() as usize]);
            Some(PairCand {
                load: *load,
                kind,
                rt: PairReg::Fp(prt),
                rn: prn,
                off,
            })
        }
        _ => None,
    }
}

fn try_build_pair(c1: PairCand, c2: PairCand) -> Option<A64Inst> {
    if c1.load != c2.load || c1.kind != c2.kind || c1.rn != c2.rn || c1.rn.is_zr() {
        return None;
    }
    let sz = c1.kind.bytes();
    let (min_off, rt_lo, rt_hi) = match c2.off.checked_sub(c1.off) {
        Some(d) if d == sz => (c1.off, c1.rt, c2.rt),
        Some(d) if d == -sz => (c2.off, c2.rt, c1.rt),
        _ => return None,
    };
    if min_off % sz != 0 || !(-64 * sz..=63 * sz).contains(&min_off) {
        return None;
    }
    let offset = min_off as i16;
    match (rt_lo, rt_hi) {
        (PairReg::Gpr(r1), PairReg::Gpr(r2)) => {
            if r1.is_sp() || r2.is_sp() {
                return None;
            }
            if c1.load {
                if r1 == r2 || r1.is_zr() || r2.is_zr() {
                    return None;
                }
                // Reject when the first load clobbers the base register used by the second load.
                if let PairReg::Gpr(c1_rt) = c1.rt
                    && c1_rt == c1.rn
                {
                    return None;
                }
            }
            let op = match (c1.kind, c1.load) {
                (PairKind::W, true) => PairOp::LdpW,
                (PairKind::W, false) => PairOp::StpW,
                (PairKind::X, true) => PairOp::LdpX,
                (PairKind::X, false) => PairOp::StpX,
                (PairKind::Sw, true) => PairOp::Ldpsw,
                _ => return None,
            };
            Some(A64Inst::LoadStorePair {
                op,
                rt: r1,
                rt2: r2,
                rn: c1.rn,
                mode: PairMode::Offset,
                offset,
            })
        }
        (PairReg::Fp(v1), PairReg::Fp(v2)) => {
            if c1.load && v1 == v2 {
                return None;
            }
            let size = match c1.kind {
                PairKind::FpS => FpMemSize::S,
                PairKind::FpD => FpMemSize::D,
                PairKind::FpQ => FpMemSize::Q,
                _ => return None,
            };
            Some(A64Inst::LoadStorePairFp {
                load: c1.load,
                size,
                rt: v1,
                rt2: v2,
                rn: c1.rn,
                mode: PairMode::Offset,
                offset,
            })
        }
        _ => None,
    }
}

const LDP_STP_WINDOW: usize = 6;

#[derive(Default)]
struct InstEffects {
    gpr_reads: u32,
    gpr_writes: u32,
    fp_reads: u32,
    fp_writes: u32,
    reads_mem: bool,
    writes_mem: bool,
    /// When the instruction is a non-volatile single-register store with a
    /// resolved `(base, byte_offset, byte_size)`, records it for disjoint-store checks.
    store_range: Option<(Gpr, i64, i64)>,
}

impl InstEffects {
    fn read_gpr(&mut self, r: Gpr) {
        if !r.is_zr() {
            self.gpr_reads |= 1u32 << r.index();
        }
    }

    fn write_gpr(&mut self, r: Gpr) {
        if !r.is_zr() {
            self.gpr_writes |= 1u32 << r.index();
        }
    }

    fn read_fp(&mut self, r: VReg) {
        self.fp_reads |= 1u32 << r.hw();
    }

    fn write_fp(&mut self, r: VReg) {
        self.fp_writes |= 1u32 << r.hw();
    }

    fn reads_pair_reg(&self, r: PairReg) -> bool {
        match r {
            PairReg::Gpr(g) => !g.is_zr() && (self.gpr_reads & (1u32 << g.index())) != 0,
            PairReg::Fp(v) => (self.fp_reads & (1u32 << v.hw())) != 0,
        }
    }

    fn writes_pair_reg(&self, r: PairReg) -> bool {
        match r {
            PairReg::Gpr(g) => !g.is_zr() && (self.gpr_writes & (1u32 << g.index())) != 0,
            PairReg::Fp(v) => (self.fp_writes & (1u32 << v.hw())) != 0,
        }
    }

    fn writes_gpr(&self, g: Gpr) -> bool {
        !g.is_zr() && (self.gpr_writes & (1u32 << g.index())) != 0
    }

    fn is_disjoint_store_from(&self, base: Gpr, off: i64, size: i64) -> bool {
        if self.reads_mem || !self.writes_mem {
            return false;
        }
        let Some((sbase, soff, ssize)) = self.store_range else {
            return false;
        };
        if sbase != base || size <= 0 || ssize <= 0 {
            return false;
        }
        let (Some(end1), Some(end2)) = (off.checked_add(size), soff.checked_add(ssize)) else {
            return false;
        };
        end1 <= soff || end2 <= off
    }
}

/// Conservatively summarizes register and memory effects of instruction `k`.
/// Returns `None` for any control-flow, barrier, atomic, call, inline-asm, pair,
/// or unrecognized instruction so windowed `ldp`/`stp` pairing stops immediately.
fn extract_inst_effects(
    vc: &VCode,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    k: usize,
) -> Option<InstEffects> {
    let vi = &vc.insts[k];
    let allocs = alloc.inst_allocs(Inst(k as u32));
    let mut eff = InstEffects::default();
    match &vi.kind {
        MKind::Nop => Some(eff),
        MKind::Const { .. } => {
            eff.write_gpr(gpr(allocs[0]));
            Some(eff)
        }
        MKind::FConst { .. } | MKind::VConst { .. } => {
            eff.write_fp(vreg(allocs[0]));
            // Literal-pool emission reads read-only memory.
            eff.reads_mem = true;
            Some(eff)
        }
        MKind::FrameAddr { .. } => {
            eff.read_gpr(Gpr::SP);
            eff.write_gpr(gpr(allocs[0]));
            Some(eff)
        }
        MKind::SymAddr { got, .. } => {
            eff.write_gpr(gpr(allocs[0]));
            eff.reads_mem = *got;
            Some(eff)
        }
        MKind::Mem {
            load,
            op,
            base,
            off,
            volatile,
            zero,
        } => {
            if *volatile {
                return None;
            }
            let reg_rn = (*base == MBase::Reg).then(|| gpr(allocs[usize::from(!*zero)]));
            let (rn, resolved_off) = resolve_mem_base(layout, *base, *off, reg_rn);
            eff.read_gpr(rn);
            eff.reads_mem = *load;
            eff.writes_mem = !*load;
            if !*load && !rn.is_zr() {
                eff.store_range = Some((rn, resolved_off, i64::from(op.bytes())));
            }
            if !*zero {
                match op {
                    MemOp::Int(_) => {
                        let rt = gpr(allocs[0]);
                        if *load {
                            eff.write_gpr(rt);
                        } else {
                            eff.read_gpr(rt);
                        }
                    }
                    MemOp::Fp(_) => {
                        let rt = vreg(allocs[0]);
                        if *load {
                            eff.write_fp(rt);
                        } else {
                            eff.read_fp(rt);
                        }
                    }
                }
            }
            Some(eff)
        }
        MKind::Real(t) => {
            let g = |r: Gpr| gpr(allocs[r.index() as usize]);
            let v = |r: VReg| vreg(allocs[r.hw() as usize]);
            let inst = map_regs(t, &g, &v);
            use A64Inst as I;
            match inst {
                I::Nop | I::Hint { .. } => Some(eff),
                I::AddSubImm { rd, rn, .. }
                | I::LogicalImm { rd, rn, .. }
                | I::DataProc1 { rd, rn, .. }
                | I::Bitfield { rd, rn, .. } => {
                    eff.read_gpr(rn);
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::AddSubShifted { rd, rn, rm, .. }
                | I::AddSubExtended { rd, rn, rm, .. }
                | I::AddSubCarry { rd, rn, rm, .. }
                | I::LogicalShifted { rd, rn, rm, .. }
                | I::DataProc2 { rd, rn, rm, .. }
                | I::Extr { rd, rn, rm, .. }
                | I::CondSelect { rd, rn, rm, .. } => {
                    eff.read_gpr(rn);
                    eff.read_gpr(rm);
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::DataProc3 { rd, rn, rm, ra, .. } => {
                    eff.read_gpr(rn);
                    eff.read_gpr(rm);
                    eff.read_gpr(ra);
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::MovWide { op, rd, .. } => {
                    if op == crate::enc::MovWideOp::Movk {
                        eff.read_gpr(rd);
                    }
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::Adr { rd, .. } | I::Adrp { rd, .. } => {
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::CondCompare { rn, rhs, .. } => {
                    eff.read_gpr(rn);
                    if let CcmpRhs::Reg(rm) = rhs {
                        eff.read_gpr(rm);
                    }
                    Some(eff)
                }
                I::LoadStore { op, rt, rn, mode } => {
                    let off = match mode {
                        AddrMode::Scaled(u) => i64::from(u),
                        AddrMode::Unscaled(s) => i64::from(s),
                        _ => return None,
                    };
                    let load = matches!(
                        op,
                        LdStOp::Ldrb
                            | LdStOp::Ldrh
                            | LdStOp::LdrW
                            | LdStOp::LdrX
                            | LdStOp::LdrsbW
                            | LdStOp::LdrsbX
                            | LdStOp::LdrshW
                            | LdStOp::LdrshX
                            | LdStOp::Ldrsw
                    );
                    eff.read_gpr(rn);
                    eff.reads_mem = load;
                    eff.writes_mem = !load;
                    if load {
                        eff.write_gpr(rt);
                    } else {
                        eff.read_gpr(rt);
                        if !rn.is_zr() {
                            eff.store_range = Some((rn, off, 1i64 << op.log2()));
                        }
                    }
                    Some(eff)
                }
                I::LoadStoreFp {
                    load,
                    size,
                    rt,
                    rn,
                    mode,
                } => {
                    let off = match mode {
                        AddrMode::Scaled(u) => i64::from(u),
                        AddrMode::Unscaled(s) => i64::from(s),
                        _ => return None,
                    };
                    eff.read_gpr(rn);
                    eff.reads_mem = load;
                    eff.writes_mem = !load;
                    if load {
                        eff.write_fp(rt);
                    } else {
                        eff.read_fp(rt);
                        if !rn.is_zr() {
                            eff.store_range = Some((rn, off, i64::from(size.bytes())));
                        }
                    }
                    Some(eff)
                }
                I::FpUnary { rd, rn, .. }
                | I::FpCvt { rd, rn, .. }
                | I::VecUnary { rd, rn, .. }
                | I::VecAcross { rd, rn, .. }
                | I::VecShiftImm { rd, rn, .. }
                | I::VecDupElement { rd, rn, .. } => {
                    eff.read_fp(rn);
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::VecInsElement { rd, rn, .. } => {
                    eff.read_fp(rn);
                    eff.read_fp(rd);
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::FpBinary { rd, rn, rm, .. }
                | I::FpCsel { rd, rn, rm, .. }
                | I::VecExt { rd, rn, rm, .. } => {
                    eff.read_fp(rn);
                    eff.read_fp(rm);
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::VecBinary { op, rd, rn, rm, .. } => {
                    eff.read_fp(rn);
                    eff.read_fp(rm);
                    if matches!(
                        op,
                        VecBinOp::Mla
                            | VecBinOp::Mls
                            | VecBinOp::Smlal
                            | VecBinOp::Smlal2
                            | VecBinOp::Umlal
                            | VecBinOp::Umlal2
                            | VecBinOp::Smlsl
                            | VecBinOp::Smlsl2
                            | VecBinOp::Sdot
                            | VecBinOp::Udot
                            | VecBinOp::Fmla
                            | VecBinOp::Fmls
                            | VecBinOp::Bsl
                            | VecBinOp::Bit
                            | VecBinOp::Bif
                    ) {
                        eff.read_fp(rd);
                    }
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::VecIndexed { op, rd, rn, rm, .. } => {
                    eff.read_fp(rn);
                    eff.read_fp(rm);
                    if matches!(
                        op,
                        VecIndexedOp::Mla
                            | VecIndexedOp::Mls
                            | VecIndexedOp::Fmla
                            | VecIndexedOp::Fmls
                    ) {
                        eff.read_fp(rd);
                    }
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::FpTernary { rd, rn, rm, ra, .. } => {
                    eff.read_fp(rn);
                    eff.read_fp(rm);
                    eff.read_fp(ra);
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::FpCmp { rn, rm, .. } => {
                    eff.read_fp(rn);
                    if let Some(r) = rm {
                        eff.read_fp(r);
                    }
                    Some(eff)
                }
                I::FpMovImm { rd, .. } | I::VecMovi { rd, .. } | I::VecFmovImm { rd, .. } => {
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::FmovToGpr { rd, rn, .. }
                | I::FmovToGprHigh { rd, rn }
                | I::FpToInt { rd, rn, .. }
                | I::VecUmov { rd, rn, .. }
                | I::VecSmov { rd, rn, .. } => {
                    eff.read_fp(rn);
                    eff.write_gpr(rd);
                    Some(eff)
                }
                I::FmovFromGpr { rd, rn, .. }
                | I::FmovFromGprHigh { rd, rn }
                | I::IntToFp { rd, rn, .. }
                | I::VecDupGpr { rd, rn, .. } => {
                    eff.read_gpr(rn);
                    eff.write_fp(rd);
                    Some(eff)
                }
                I::VecInsGpr { rd, rn, .. } => {
                    eff.read_gpr(rn);
                    eff.read_fp(rd);
                    eff.write_fp(rd);
                    Some(eff)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn compute_ldp_stp_pairing(
    vc: &VCode,
    alloc: &AllocOutput,
    layout: &FrameLayout,
    pi_plan: &mut PostIndexPlan,
) -> Vec<Option<A64Inst>> {
    let n = vc.insts.len();
    let mut pair_inst = vec![None; n];
    for blk in &vc.blocks {
        let end = blk.end as usize;
        for i in (blk.start as usize)..end {
            if pair_inst[i].is_some()
                || pi_plan.post_index[i].is_some()
                || pi_plan.skip_inst[i]
                || !alloc.edits_at(InstPoint::def_pt(Inst(i as u32))).is_empty()
            {
                continue;
            }
            let Some(c1) = extract_pair_cand(vc, alloc, layout, i) else {
                continue;
            };
            let mut between = InstEffects::default();
            let mut all_stores_disjoint_from_c1 = true;
            let scan_end = end.min(i + LDP_STP_WINDOW);
            for j in (i + 1)..scan_end {
                if pair_inst[j].is_some()
                    || pi_plan.post_index[j].is_some()
                    || pi_plan.skip_inst[j]
                    || !alloc.edits_at(InstPoint::use_pt(Inst(j as u32))).is_empty()
                {
                    break;
                }
                if let Some(c2) = extract_pair_cand(vc, alloc, layout, j)
                    && let Some(inst) = try_build_pair(c1, c2)
                {
                    if c1.load {
                        // Load pairing hoists `j` up to `i`: forbid intervening stores,
                        // writes to `base`, and any WAR/WAW hazard on `rt2`.
                        if !between.writes_mem
                            && !between.writes_gpr(c1.rn)
                            && !between.reads_pair_reg(c2.rt)
                            && !between.writes_pair_reg(c2.rt)
                        {
                            pair_inst[i] = Some(inst);
                            pi_plan.skip_inst[j] = true;
                            break;
                        }
                    } else {
                        // Store pairing sinks `i` down to `j`: forbid intervening loads,
                        // non-disjoint stores, writes to `base`, and writes to `rt1`.
                        if !between.reads_mem
                            && all_stores_disjoint_from_c1
                            && !between.writes_gpr(c1.rn)
                            && !between.writes_pair_reg(c1.rt)
                        {
                            if j == i + 1 {
                                pair_inst[i] = Some(inst);
                                pi_plan.skip_inst[j] = true;
                            } else {
                                pair_inst[j] = Some(inst);
                                pi_plan.skip_inst[i] = true;
                            }
                            break;
                        }
                    }
                }
                if !alloc.edits_at(InstPoint::def_pt(Inst(j as u32))).is_empty() {
                    break;
                }
                let Some(eff) = extract_inst_effects(vc, alloc, layout, j) else {
                    break;
                };
                between.gpr_reads |= eff.gpr_reads;
                between.gpr_writes |= eff.gpr_writes;
                between.fp_reads |= eff.fp_reads;
                between.fp_writes |= eff.fp_writes;
                between.reads_mem |= eff.reads_mem;
                between.writes_mem |= eff.writes_mem;
                if eff.writes_mem && !eff.is_disjoint_store_from(c1.rn, c1.off, c1.kind.bytes()) {
                    all_stores_disjoint_from_c1 = false;
                }
                if between.writes_gpr(c1.rn)
                    || (c1.load && between.writes_mem)
                    || (!c1.load
                        && (between.reads_mem
                            || !all_stores_disjoint_from_c1
                            || between.writes_pair_reg(c1.rt)))
                {
                    break;
                }
            }
        }
    }
    pair_inst
}

fn emit_copy_dyn_32_body(
    a: &mut Assembler,
    dst: Gpr,
    src: Gpr,
    len: Gpr,
    sym: SymRef,
    tail_branch: bool,
    non_invoke_call_labels: Option<&mut Vec<Label>>,
) {
    let q0 = VReg::new(0);
    let q1 = VReg::new(1);
    let t3 = Gpr::new(3);
    let t4 = Gpr::new(4);
    let t5 = Gpr::new(5);

    let done = a.new_label();
    let slow = a.new_label();
    let lt16 = a.new_label();
    let lt8 = a.new_label();
    let lt4 = a.new_label();

    a.cbz(Size::X, len, done);
    a.emit(A64Inst::cmp_imm(Size::X, len, 32));
    a.b_cond(Cond::Hi, slow);

    // 16..=32 bytes: two overlapping 16B NEON loads before two 16B stores.
    a.emit(A64Inst::cmp_imm(Size::X, len, 16));
    a.b_cond(Cond::Lo, lt16);
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rn: src,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q1,
        rn: X16,
        mode: AddrMode::Unscaled(-16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rn: dst,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q1,
        rn: X17,
        mode: AddrMode::Unscaled(-16),
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 8..=15 bytes: two overlapping 8B loads before two 8B stores.
    a.bind(lt16);
    a.emit(A64Inst::cmp_imm(Size::X, len, 8));
    a.b_cond(Cond::Lo, lt8);
    a.emit(A64Inst::ldst(LdStOp::LdrX, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrX, X17, X17, AddrMode::Unscaled(-8)));
    a.emit(A64Inst::ldst(LdStOp::StrX, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrX, X17, X16, AddrMode::Unscaled(-8)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 4..=7 bytes: two overlapping 4B loads before two 4B stores.
    a.bind(lt8);
    a.emit(A64Inst::cmp_imm(Size::X, len, 4));
    a.b_cond(Cond::Lo, lt4);
    a.emit(A64Inst::ldst(LdStOp::LdrW, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrW, X17, X17, AddrMode::Unscaled(-4)));
    a.emit(A64Inst::ldst(LdStOp::StrW, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrW, X17, X16, AddrMode::Unscaled(-4)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 1..=3 bytes: branchless 3-byte overlapping copy (offsets 0, len>>1, len-1).
    a.bind(lt4);
    a.emit(A64Inst::ldst(LdStOp::Ldrb, t3, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::lsr_imm(Size::X, X16, len, 1));
    a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, X17, len, 1));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t4,
        src,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t5,
        src,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(LdStOp::Strb, t3, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t4,
        dst,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t5,
        dst,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // len > 32: fallback to libc `memcpy(x0, x1, x2)` (`x0..x2` untouched).
    a.bind(slow);
    if tail_branch {
        a.b_sym(sym, 0);
    } else {
        if let Some(labels) = non_invoke_call_labels {
            let lbl = a.new_label();
            a.bind(lbl);
            labels.push(lbl);
        }
        a.bl_sym(sym, 0);
    }

    a.bind(done);
    if tail_branch {
        a.emit(A64Inst::ret());
    }
}

/// Emits the shared frameless module-local `__wz_copy_dyn_32` helper stub:
/// handles `0..=32` byte copies inline and tail-branches (`b memcpy`) for `len > 32`,
/// preserving `x30` with zero stack frame.
pub(crate) fn emit_copy_dyn_32_stub(
    format: ObjectFormat,
    sym: SymRef,
    memcpy_sym: SymRef,
) -> Result<OutlinedFunction, CodegenError> {
    let mut a = Assembler::new();
    emit_copy_dyn_32_body(
        &mut a,
        Gpr::new(0),
        Gpr::new(1),
        Gpr::new(2),
        memcpy_sym,
        true,
        None,
    );
    let asm = a
        .finish()
        .map_err(|err| CodegenError::new(format!("wz-arm64: __wz_copy_dyn_32 asm error: {err:?}")))?;
    let relocs = asm.obj_relocs_for(format);
    let unwind = match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff => UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xE4], // END
            },
            handler: None,
            seh_func_info: None,
        },
    };
    Ok(OutlinedFunction {
        sym,
        name: "__wz_copy_dyn_32".to_owned(),
        bytes: asm.code,
        relocs,
        align: asm.align.max(4),
        unwind,
    })
}

fn is_pure_remat_def(kind: &MKind) -> bool {
    matches!(
        kind,
        MKind::Const { .. }
            | MKind::FConst { .. }
            | MKind::VConst { .. }
            | MKind::FrameAddr { .. }
            | MKind::SymAddr { .. }
    )
}

fn apply_edits_rev(live: &mut PRegSet, edits: &[PlacedEdit]) {
    for pe in edits.iter().rev() {
        match pe.edit {
            Edit::Move { from, to, .. } => {
                if from != to {
                    if to.is_valid() {
                        live.remove(to);
                    }
                    if from.is_valid() {
                        live.insert(from);
                    }
                }
            }
            Edit::Spill { src, .. } => {
                if src.is_valid() {
                    live.insert(src);
                }
            }
            Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => {
                if dst.is_valid() {
                    live.remove(dst);
                }
            }
        }
    }
}

/// Identifies pure single-`DefReg` rematerializable definitions (`Const`, `FConst`,
/// `VConst`, `FrameAddr`, `SymAddr`) whose assigned physical register is never read
/// before being overwritten or dying (e.g. when `wz-regalloc` spills the vreg to
/// `Loc::Remat` and emits `Edit::Remat` at every actual use).
fn compute_dead_remat_defs(vc: &VCode, alloc: &AllocOutput, skip_inst: &[bool]) -> Vec<bool> {
    let n = vc.insts.len();
    let mut dead = vec![false; n];
    if n == 0 {
        return dead;
    }
    let mut all_regs = PRegSet::empty();
    for p in 0..31u8 {
        all_regs.insert(PReg(p));
    }
    for p in 32..64u8 {
        all_regs.insert(PReg(p));
    }
    for blk in &vc.blocks {
        let mut live = PRegSet::empty();
        for &succ in &blk.succs {
            let sblk = &vc.blocks[succ.index()];
            if blk.succs.len() > 1 && !sblk.phis.is_empty() {
                live = all_regs;
                break;
            }
            let mut succ_live = PRegSet::empty();
            for &(_, loc) in alloc.entry_locs(succ) {
                if let Loc::Reg(r) = loc
                    && r.is_valid()
                {
                    succ_live.insert(r);
                }
            }
            // Account for `EditPhase::EdgeIn` edits placed at the start of a single-predecessor
            // successor of a multi-successor block (which run before `entry_locs(succ)`).
            if sblk.preds.len() == 1 && blk.succs.len() > 1 && sblk.start < sblk.end {
                let head_edits = alloc.edits_at(InstPoint::use_pt(Inst(sblk.start)));
                let edge_in_end =
                    head_edits.partition_point(|pe| pe.phase() == wz_regalloc::EditPhase::EdgeIn);
                apply_edits_rev(&mut succ_live, &head_edits[..edge_in_end]);
            }
            live = live.union(succ_live);
        }
        for i in (blk.start as usize..blk.end as usize).rev() {
            let inst = Inst(i as u32);
            apply_edits_rev(&mut live, alloc.edits_at(InstPoint::def_pt(inst)));
            let vi = &vc.insts[i];
            let ops = vc.inst_ops(i);
            let allocs = alloc.inst_allocs(inst);
            let is_skipped = skip_inst.get(i).copied().unwrap_or(false);
            if !vi.is_call
                && !is_skipped
                && is_pure_remat_def(&vi.kind)
                && ops.len() == 1
                && matches!(ops[0], Operand::Def(_, Constraint::AnyReg))
                && allocs.len() == 1
                && allocs[0].is_valid()
                && !live.contains(allocs[0])
            {
                dead[i] = true;
            } else {
                if !is_skipped {
                    for (op, &r) in ops.iter().zip(allocs) {
                        if op.is_def() && r.is_valid() {
                            live.remove(r);
                        }
                    }
                    for op in ops {
                        if let Operand::CallClobberSet(mask) = *op {
                            for p in mask.iter() {
                                live.remove(p);
                            }
                        }
                    }
                }
                for (op, &r) in ops.iter().zip(allocs) {
                    if op.is_use() && r.is_valid() {
                        live.insert(r);
                    }
                }
            }
            apply_edits_rev(&mut live, alloc.edits_at(InstPoint::use_pt(inst)));
        }
    }
    dead
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::encode;
    use crate::regs::{pv, px};
    use wz_regalloc::{EditPhase, PlacedEdit, SpillSlot, SpillSlotDesc, SpillSlotTable};

    #[test]
    fn self_copy_elision_preserves_zero_extending_narrow_moves() {
        assert!(is_noop_self_copy(&A64Inst::mov(Size::X, Gpr::new(5), Gpr::new(5))));
        assert!(!is_noop_self_copy(&A64Inst::mov(Size::X, Gpr::new(5), Gpr::new(6))));
        assert!(!is_noop_self_copy(&A64Inst::mov(Size::W, Gpr::new(5), Gpr::new(5))));
        assert!(is_noop_self_copy(&A64Inst::add_imm(
            AddSubOp::Add,
            Size::X,
            Gpr::new(5),
            Gpr::new(5),
            0,
        )));
        assert!(!is_noop_self_copy(&A64Inst::add_imm(
            AddSubOp::Add,
            Size::W,
            Gpr::new(5),
            Gpr::new(5),
            0,
        )));
        assert!(is_noop_self_copy(&A64Inst::vmov(VReg::new(2), VReg::new(2))));
        assert!(!is_noop_self_copy(&A64Inst::vec(
            VecBinOp::Orr,
            VArr::B8,
            VReg::new(2),
            VReg::new(2),
            VReg::new(2),
        )));
        assert!(!is_noop_self_copy(&A64Inst::FpUnary {
            op: crate::enc::FpUnaryOp::Fmov,
            size: FpSize::D,
            rd: VReg::new(2),
            rn: VReg::new(2),
        }));
    }

    #[test]
    fn ldp_stp_pairing_handles_zr_descending_fp_and_rejects_hazards() {
        let gcand = |load: bool, kind: PairKind, rt: Gpr, rn: Gpr, off: i64| PairCand {
            load,
            kind,
            rt: PairReg::Gpr(rt),
            rn,
            off,
        };
        let fcand = |load: bool, kind: PairKind, rt: VReg, rn: Gpr, off: i64| PairCand {
            load,
            kind,
            rt: PairReg::Fp(rt),
            rn,
            off,
        };

        // Store with XZR and duplicate XZR pairs cleanly.
        assert_eq!(
            try_build_pair(
                gcand(false, PairKind::X, Gpr::new(12), Gpr::SP, 0x90),
                gcand(false, PairKind::X, Gpr::ZR, Gpr::SP, 0x98),
            ),
            Some(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::new(12),
                rt2: Gpr::ZR,
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 0x90,
            })
        );
        assert_eq!(
            try_build_pair(
                gcand(false, PairKind::X, Gpr::ZR, Gpr::SP, 16),
                gcand(false, PairKind::X, Gpr::ZR, Gpr::SP, 8),
            ),
            Some(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: Gpr::ZR,
                rt2: Gpr::ZR,
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 8,
            })
        );

        // First load clobbering base `c1.rt == rn` MUST be rejected (ascending & descending).
        assert_eq!(
            try_build_pair(
                gcand(true, PairKind::X, Gpr::new(0), Gpr::new(0), 0),
                gcand(true, PairKind::X, Gpr::new(1), Gpr::new(0), 8),
            ),
            None
        );
        assert_eq!(
            try_build_pair(
                gcand(true, PairKind::X, Gpr::new(0), Gpr::new(0), 8),
                gcand(true, PairKind::X, Gpr::new(1), Gpr::new(0), 0),
            ),
            None
        );

        // Second load writing `rn` is legal with `PairMode::Offset` (no writeback).
        assert_eq!(
            try_build_pair(
                gcand(true, PairKind::X, Gpr::new(1), Gpr::new(0), 0),
                gcand(true, PairKind::X, Gpr::new(0), Gpr::new(0), 8),
            ),
            Some(A64Inst::LoadStorePair {
                op: PairOp::LdpX,
                rt: Gpr::new(1),
                rt2: Gpr::new(0),
                rn: Gpr::new(0),
                mode: PairMode::Offset,
                offset: 0,
            })
        );

        // Duplicate destination loads, misaligned offsets, and out-of-range offsets are rejected.
        assert_eq!(
            try_build_pair(
                gcand(true, PairKind::X, Gpr::new(1), Gpr::new(0), 0),
                gcand(true, PairKind::X, Gpr::new(1), Gpr::new(0), 8),
            ),
            None
        );
        assert_eq!(
            try_build_pair(
                gcand(false, PairKind::X, Gpr::new(1), Gpr::new(0), 4),
                gcand(false, PairKind::X, Gpr::new(2), Gpr::new(0), 12),
            ),
            None
        );
        assert_eq!(
            try_build_pair(
                gcand(false, PairKind::X, Gpr::new(1), Gpr::new(0), 512),
                gcand(false, PairKind::X, Gpr::new(2), Gpr::new(0), 520),
            ),
            None
        );

        // FP pair load/store & duplicate-dest rejection.
        assert_eq!(
            try_build_pair(
                fcand(true, PairKind::FpQ, VReg::new(2), Gpr::SP, 0),
                fcand(true, PairKind::FpQ, VReg::new(3), Gpr::SP, 16),
            ),
            Some(A64Inst::LoadStorePairFp {
                load: true,
                size: FpMemSize::Q,
                rt: VReg::new(2),
                rt2: VReg::new(3),
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: 0,
            })
        );
        assert_eq!(
            try_build_pair(
                fcand(true, PairKind::FpD, VReg::new(2), Gpr::SP, 0),
                fcand(true, PairKind::FpD, VReg::new(2), Gpr::SP, 8),
            ),
            None
        );

        // Volatile `MKind::Mem` must never be extracted as a pairing candidate.
        let mut vc = VCode::default();
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 0,
                volatile: true,
                zero: false,
            },
            ops_start: 0,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 2],
            allocs: vec![px(1), px(0)],
            ..AllocOutput::default()
        };
        let layout = FrameLayout::default();
        assert!(extract_pair_cand(&vc, &alloc, &layout, 0).is_none());
    }

    #[test]
    fn spill_and_reload_edits_pair_into_stp_and_ldp() {
        let pt = InstPoint::use_pt(Inst(0));
        let alloc = AllocOutput {
            spill_slots: SpillSlotTable {
                slots: vec![
                    SpillSlotDesc {
                        offset: 0,
                        size: 8,
                        align: 8,
                        class: RegClass::Gpr64,
                    },
                    SpillSlotDesc {
                        offset: 8,
                        size: 8,
                        align: 8,
                        class: RegClass::Gpr64,
                    },
                    SpillSlotDesc {
                        offset: 16,
                        size: 16,
                        align: 16,
                        class: RegClass::Vec128,
                    },
                    SpillSlotDesc {
                        offset: 32,
                        size: 16,
                        align: 16,
                        class: RegClass::Vec128,
                    },
                ],
                frame_size: 48,
                max_align: 16,
            },
            edits: vec![
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 0),
                    edit: Edit::Spill {
                        src: px(9),
                        slot: SpillSlot(0),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 1),
                    edit: Edit::Spill {
                        src: px(10),
                        slot: SpillSlot(1),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 2),
                    edit: Edit::Spill {
                        src: pv(4),
                        slot: SpillSlot(2),
                        class: RegClass::Vec128,
                    },
                },
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 3),
                    edit: Edit::Spill {
                        src: pv(5),
                        slot: SpillSlot(3),
                        class: RegClass::Vec128,
                    },
                },
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 4),
                    edit: Edit::Reload {
                        slot: SpillSlot(1),
                        dst: px(11),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 5),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(12),
                        class: RegClass::Gpr64,
                    },
                },
            ],
            ..AllocOutput::default()
        };

        let vc = VCode::default();
        let layout = FrameLayout::default();
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        e.edits(pt).expect("edits emission");
        let asm = e.a.finish().expect("asm finish");
        let words: Vec<u32> = asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(
            words,
            vec![
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(9),
                    rt2: Gpr::new(10),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 0,
                }),
                encode(&A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::Q,
                    rt: VReg::new(4),
                    rt2: VReg::new(5),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 16,
                }),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::new(12),
                    rt2: Gpr::new(11),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 0,
                }),
            ]
        );
    }

    fn run_pairing(
        insts: Vec<(MKind, Vec<PReg>)>,
        edits: Vec<PlacedEdit>,
    ) -> (Vec<Option<A64Inst>>, Vec<bool>, Vec<u32>) {
        let mut vc = VCode::default();
        let mut inst_op_start = Vec::with_capacity(insts.len() + 1);
        let mut allocs = Vec::new();
        for (kind, regs) in insts {
            inst_op_start.push(allocs.len() as u32);
            let ops_len = regs.len() as u16;
            allocs.extend(regs);
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: 0,
                ops_len,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        }
        inst_op_start.push(allocs.len() as u32);
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: vc.insts.len() as u32,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start,
            allocs,
            edits,
            ..AllocOutput::default()
        };
        let layout = FrameLayout::default();
        let mut pi_plan = PostIndexPlan {
            post_index: vec![None; vc.insts.len()],
            skip_inst: vec![false; vc.insts.len()],
        };
        let pair_inst = compute_ldp_stp_pairing(&vc, &alloc, &layout, &mut pi_plan);
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: pi_plan.post_index.clone(),
            pair_inst: pair_inst.clone(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        for (i, &skipped) in pi_plan.skip_inst.iter().enumerate() {
            if !skipped {
                if let Some(paired) = e.pair_inst[i] {
                    e.a.emit(paired);
                } else {
                    e.inst(i, 0).expect("emit inst");
                }
            }
        }
        let asm = e.a.finish().expect("asm finish");
        let words = asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        (pair_inst, pi_plan.skip_inst, words)
    }

    fn ldr_x(off: i64, rt: u8, rn: u8) -> (MKind, Vec<PReg>) {
        (
            MKind::Mem {
                load: true,
                op: MemOp::Int(LdStOp::LdrX),
                base: MBase::Reg,
                off,
                volatile: false,
                zero: false,
            },
            vec![px(rt), px(rn)],
        )
    }

    fn str_x(off: i64, rt: u8, rn: u8) -> (MKind, Vec<PReg>) {
        (
            MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off,
                volatile: false,
                zero: false,
            },
            vec![px(rt), px(rn)],
        )
    }

    fn add_imm_x(rd: u8, rn: u8, imm: u16) -> (MKind, Vec<PReg>) {
        (
            MKind::Real(A64Inst::add_imm(
                AddSubOp::Add,
                Size::X,
                Gpr::new(0),
                Gpr::new(1),
                imm,
            )),
            vec![px(rd), px(rn)],
        )
    }

    #[test]
    fn windowed_ldp_stp_pairs_across_pure_alu_and_disjoint_stores() {
        // Positive load: `ldr x0, [x8, #0]; add x2, x2, #1; ldr x1, [x8, #8]`
        // -> `ldp x0, x1, [x8, #0]; add x2, x2, #1`
        let (pairs, skips, words) =
            run_pairing(vec![ldr_x(0, 0, 8), add_imm_x(2, 2, 1), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs[0].is_some() && skips[2] && !skips[0] && !skips[1]);
        assert_eq!(
            words,
            vec![
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::new(0),
                    rt2: Gpr::new(1),
                    rn: Gpr::new(8),
                    mode: PairMode::Offset,
                    offset: 0,
                }),
                encode(&A64Inst::add_imm(
                    AddSubOp::Add,
                    Size::X,
                    Gpr::new(2),
                    Gpr::new(2),
                    1,
                )),
            ]
        );

        // Positive store: `str x0, [x8, #0]; add x2, x2, #1; str x1, [x8, #8]`
        // -> `add x2, x2, #1; stp x0, x1, [x8, #0]`
        let (pairs, skips, words) =
            run_pairing(vec![str_x(0, 0, 8), add_imm_x(2, 2, 1), str_x(8, 1, 8)], vec![]);
        assert!(pairs[2].is_some() && skips[0] && !skips[1] && !skips[2]);
        assert_eq!(
            words,
            vec![
                encode(&A64Inst::add_imm(
                    AddSubOp::Add,
                    Size::X,
                    Gpr::new(2),
                    Gpr::new(2),
                    1,
                )),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(0),
                    rt2: Gpr::new(1),
                    rn: Gpr::new(8),
                    mode: PairMode::Offset,
                    offset: 0,
                }),
            ]
        );

        // Positive store across a provably disjoint store on the same base `[x8, #16]`.
        let (pairs, skips, words) =
            run_pairing(vec![str_x(0, 0, 8), str_x(16, 9, 8), str_x(8, 1, 8)], vec![]);
        assert!(pairs[2].is_some() && skips[0] && !skips[1]);
        assert_eq!(
            words,
            vec![
                encode(&A64Inst::ldst(
                    LdStOp::StrX,
                    Gpr::new(9),
                    Gpr::new(8),
                    AddrMode::Scaled(16),
                )),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(0),
                    rt2: Gpr::new(1),
                    rn: Gpr::new(8),
                    mode: PairMode::Offset,
                    offset: 0,
                }),
            ]
        );
    }

    #[test]
    fn windowed_ldp_stp_rejects_hazards() {
        // Intervening store blocks `ldp`.
        let (pairs, skips, _) =
            run_pairing(vec![ldr_x(0, 0, 8), str_x(0, 3, 9), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening read of `rt2` (`x1`) blocks `ldp` (WAR hazard).
        let (pairs, skips, _) =
            run_pairing(vec![ldr_x(0, 0, 8), add_imm_x(2, 1, 1), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening write of `rt2` (`x1`) blocks `ldp` (WAW hazard).
        let (pairs, skips, _) =
            run_pairing(vec![ldr_x(0, 0, 8), add_imm_x(1, 2, 1), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening write of `base` (`x8`) blocks `ldp` and `stp`.
        let (pairs, skips, _) =
            run_pairing(vec![ldr_x(0, 0, 8), add_imm_x(8, 8, 16), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));
        let (pairs, skips, _) =
            run_pairing(vec![str_x(0, 0, 8), add_imm_x(8, 8, 16), str_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening write of `rt1` (`x0`) blocks `stp`.
        let (pairs, skips, _) =
            run_pairing(vec![str_x(0, 0, 8), add_imm_x(0, 2, 1), str_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening load blocks `stp`.
        let (pairs, skips, _) =
            run_pairing(vec![str_x(0, 0, 8), ldr_x(0, 3, 9), str_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening overlapping store (`str w9, [x8, #4]` overlaps `[x8, #0..8]`) blocks `stp`.
        let str_w4 = (
            MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrW),
                base: MBase::Reg,
                off: 4,
                volatile: false,
                zero: false,
            },
            vec![px(9), px(8)],
        );
        let (pairs, skips, _) =
            run_pairing(vec![str_x(0, 0, 8), str_w4, str_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // First load overwriting base (`rt1 == rn`) blocks `ldp` even across safe ALU.
        let (pairs, skips, _) =
            run_pairing(vec![ldr_x(0, 8, 8), add_imm_x(2, 2, 1), ldr_x(8, 1, 8)], vec![]);
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));

        // Intervening RA edit blocks `ldp`.
        let edit = PlacedEdit {
            point: InstPoint::use_pt(Inst(1)),
            order: PlacedEdit::order_key(EditPhase::DefSpill, 0),
            edit: Edit::Move {
                from: px(4),
                to: px(5),
                class: RegClass::Gpr64,
            },
        };
        let (pairs, skips, _) = run_pairing(
            vec![ldr_x(0, 0, 8), add_imm_x(2, 2, 1), ldr_x(8, 1, 8)],
            vec![edit],
        );
        assert!(pairs.iter().all(Option::is_none) && skips.iter().all(|&s| !s));
    }

    #[test]
    fn x17_sp_base_clusters_unaligned_stack_accesses_in_512b_window() {
        let vc = VCode::default();
        let alloc = AllocOutput::default();
        let layout = FrameLayout::default();
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        // 4 unaligned loads in [0x200..=0x2ff] plus 1 negative-delta load at 0x1f9 (0x1f9 - 0x200 = -7).
        for (reg, off) in [
            (px(0), 0x281),
            (px(1), 0x289),
            (px(2), 0x291),
            (px(3), 0x299),
            (px(4), 0x1f9),
        ] {
            e.ldst(MemOp::Int(LdStOp::LdrX), true, reg, Gpr::SP, off);
        }
        // Page-boundary unaligned load at 0x1081 -> `add x17, sp, #1, lsl #12` + `ldur x5, [x17, #0x81]`.
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(5), Gpr::SP, 0x1081);
        // Huge offset cluster: 0x1234567 and 0x123456f share one `movz/movk + add x17, sp, x17`.
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(6), Gpr::SP, 0x123_4567);
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(7), Gpr::SP, 0x123_456f);

        let asm = e.a.finish().expect("asm finish");
        let words: Vec<u32> = asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let add_200 = encode(&A64Inst::add_imm(
            AddSubOp::Add,
            Size::X,
            X17,
            Gpr::SP,
            0x200,
        ));
        let add_1000 = encode(&A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: X17,
            rn: Gpr::SP,
            imm12: 1,
            lsl12: true,
        });
        let movz_huge = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movz,
            size: Size::X,
            rd: X17,
            imm16: 0x4500,
            shift: 0,
        });
        let movk_huge = encode(&A64Inst::MovWide {
            op: crate::enc::MovWideOp::Movk,
            size: Size::X,
            rd: X17,
            imm16: 0x0123,
            shift: 16,
        });
        let add_sp_x17 = encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Add,
            size: Size::X,
            rd: X17,
            rn: Gpr::SP,
            rm: X17,
            extend: Extend::Uxtx,
            amount: 0,
        });
        assert_eq!(
            words,
            vec![
                add_200,
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(0),
                    X17,
                    AddrMode::Unscaled(0x81),
                )),
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(1),
                    X17,
                    AddrMode::Unscaled(0x89),
                )),
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(2),
                    X17,
                    AddrMode::Unscaled(0x91),
                )),
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(3),
                    X17,
                    AddrMode::Unscaled(0x99),
                )),
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(4),
                    X17,
                    AddrMode::Unscaled(-7),
                )),
                add_1000,
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(5),
                    X17,
                    AddrMode::Unscaled(0x81),
                )),
                movz_huge,
                movk_huge,
                add_sp_x17,
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(6),
                    X17,
                    AddrMode::Unscaled(0x67),
                )),
                encode(&A64Inst::ldst(
                    LdStOp::LdrX,
                    Gpr::new(7),
                    X17,
                    AddrMode::Unscaled(0x6f),
                )),
            ]
        );
    }

    #[test]
    fn x17_sp_base_invalidates_on_call_label_x17_and_sp_writes() {
        let mut vc = VCode::default();
        let ops_call = vc.ops.len() as u32;
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Call {
                tgt: CallTgt::Sym(SymRef(0)),
            },
            ops_start: ops_call,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 1,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput::default();
        let layout = FrameLayout::default();
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };

        // 1. Establish cache for 0x200.
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(0), Gpr::SP, 0x281);
        assert_eq!(e.x17_sp_base, Some(0x200));

        // 2. Call invalidates cache -> next [sp+0x281] re-emits `add x17, sp, #0x200`.
        e.inst(0, 0).expect("emit call");
        assert_eq!(e.x17_sp_base, None);
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(1), Gpr::SP, 0x281);
        assert_eq!(e.x17_sp_base, Some(0x200));

        // 3. Direct write to X17 invalidates cache.
        e.emit_a64(A64Inst::mov(Size::X, X17, Gpr::new(0)));
        assert_eq!(e.x17_sp_base, None);
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(2), Gpr::SP, 0x281);
        assert_eq!(e.x17_sp_base, Some(0x200));

        // 4. SP update invalidates cache.
        e.emit_a64(A64Inst::add_imm(
            AddSubOp::Sub,
            Size::X,
            Gpr::SP,
            Gpr::SP,
            16,
        ));
        assert_eq!(e.x17_sp_base, None);
        e.ldst(MemOp::Int(LdStOp::LdrX), true, px(3), Gpr::SP, 0x281);
        assert_eq!(e.x17_sp_base, Some(0x200));

        // 5. Block-level `emit_function_with_opt` label bind resets cache across blocks.
        let mut vc2 = VCode::default();
        vc2.ops.push(Operand::Def(
            wz_regalloc::VReg(0),
            Constraint::AnyReg,
        ));
        vc2.ops.push(Operand::Def(
            wz_regalloc::VReg(1),
            Constraint::AnyReg,
        ));
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: true,
                op: MemOp::Int(LdStOp::LdrX),
                base: MBase::OutArg,
                off: 0x281,
                volatile: false,
                zero: false,
            },
            ops_start: 0,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: true,
                op: MemOp::Int(LdStOp::LdrX),
                base: MBase::OutArg,
                off: 0x281,
                volatile: false,
                zero: false,
            },
            ops_start: 1,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 1,
            ..crate::vcode::VBlock::default()
        });
        vc2.blocks.push(crate::vcode::VBlock {
            start: 1,
            end: 2,
            ..crate::vcode::VBlock::default()
        });
        let alloc2 = AllocOutput {
            inst_op_start: vec![0, 1, 2],
            allocs: vec![px(0), px(1)],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
            vcode: vc2,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let out_layout = FrameLayout {
            frameless: true,
            ..FrameLayout::default()
        };
        let emitted = emit_function_with_opt(
            &mi,
            &lowered,
            &alloc2,
            &out_layout,
            false,
            0,
            OptLevel::Default,
        )
        .expect("emit two blocks");
        let add_200 = encode(&A64Inst::add_imm(
            AddSubOp::Add,
            Size::X,
            X17,
            Gpr::SP,
            0x200,
        ));
        let count_direct = e
            .a
            .finish()
            .expect("asm finish")
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&c| u32::from_le_bytes(c) == add_200)
            .count();
        assert_eq!(
            count_direct, 4,
            "expected 4 `add x17, sp, #0x200` (initial + after call + after x17 write + after sp update)"
        );
        let count_blocks = emitted
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|&&c| u32::from_le_bytes(c) == add_200)
            .count();
        assert_eq!(
            count_blocks, 2,
            "block label bind must reset x17_sp_base so block 1 re-emits `add x17, sp, #0x200`"
        );
    }

    fn emit_frame_words(layout: &FrameLayout) -> (Vec<u32>, Vec<u32>) {
        let vc = VCode::default();
        let alloc = AllocOutput::default();
        let mut prolog_e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        let setup_nops = prolog_e.prologue(SymRef(0));
        assert_eq!(setup_nops, 0);
        let p_words: Vec<u32> = prolog_e
            .a
            .finish()
            .expect("prolog finish")
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();

        let mut epilog_e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        epilog_e.epilogue(0);
        let e_words: Vec<u32> = epilog_e
            .a
            .finish()
            .expect("epilog finish")
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        (p_words, e_words)
    }

    #[test]
    fn unified_single_sp_prologue_and_fp_relative_epilogue() {
        // 1. Framed function with GPR + FPR CSR pairs and locals within 496B total.
        let layout = FrameLayout {
            os: Os::MacOs,
            gpr_pairs: vec![(19, 20), (21, 22)],
            fpr_pairs: vec![(8, 9)],
            csr_size: 48,
            locals_size: 32,
            ..Default::default()
        };
        let (prolog, epilog) = emit_frame_words(&layout);
        // Single `sub sp, sp, #96` (no second `sub sp`), `sp_to_fp = 80`.
        assert_eq!(
            prolog,
            vec![
                encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, 96)),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::FP,
                    rt2: Gpr::LR,
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 80,
                }),
                encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::FP, Gpr::SP, 80)),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(20),
                    rt2: Gpr::new(19),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 64,
                }),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::new(22),
                    rt2: Gpr::new(21),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 48,
                }),
                encode(&A64Inst::LoadStorePairFp {
                    load: false,
                    size: FpMemSize::D,
                    rt: VReg::new(9),
                    rt2: VReg::new(8),
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 32,
                }),
            ]
        );
        // Epilogue restores CSRs directly from `x29`, then restores fp/lr from `[sp, #80]`
        // and releases the frame via `add sp, sp, #96` without `mov sp, x29`.
        assert_eq!(
            epilog,
            vec![
                encode(&A64Inst::LoadStorePairFp {
                    load: true,
                    size: FpMemSize::D,
                    rt: VReg::new(9),
                    rt2: VReg::new(8),
                    rn: Gpr::FP,
                    mode: PairMode::Offset,
                    offset: -48,
                }),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::new(22),
                    rt2: Gpr::new(21),
                    rn: Gpr::FP,
                    mode: PairMode::Offset,
                    offset: -32,
                }),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::new(20),
                    rt2: Gpr::new(19),
                    rn: Gpr::FP,
                    mode: PairMode::Offset,
                    offset: -16,
                }),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::FP,
                    rt2: Gpr::LR,
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 80,
                }),
                encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::SP, Gpr::SP, 96)),
                encode(&A64Inst::ret()),
            ]
        );

        // 2. Framed function with `csr_size == 0` and `locals_size == 32`.
        let no_csr = FrameLayout {
            os: Os::Linux,
            csr_size: 0,
            locals_size: 32,
            ..Default::default()
        };
        let (nc_prolog, nc_epilog) = emit_frame_words(&no_csr);
        assert_eq!(
            nc_prolog,
            vec![
                encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, 48)),
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::StpX,
                    rt: Gpr::FP,
                    rt2: Gpr::LR,
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 32,
                }),
                encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::FP, Gpr::SP, 32)),
            ]
        );
        assert_eq!(
            nc_epilog,
            vec![
                encode(&A64Inst::LoadStorePair {
                    op: PairOp::LdpX,
                    rt: Gpr::FP,
                    rt2: Gpr::LR,
                    rn: Gpr::SP,
                    mode: PairMode::Offset,
                    offset: 32,
                }),
                encode(&A64Inst::add_imm(AddSubOp::Add, Size::X, Gpr::SP, Gpr::SP, 48)),
                encode(&A64Inst::ret()),
            ]
        );

        // 3. Large locals (> 496B total) keep two-step prologue and `mov sp, x29` epilogue.
        let large = FrameLayout {
            locals_size: 512,
            ..layout.clone()
        };
        let (lg_prolog, lg_epilog) = emit_frame_words(&large);
        assert_eq!(
            lg_prolog[0],
            encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, 64))
        );
        assert_eq!(
            *lg_prolog.last().unwrap(),
            encode(&A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, 512))
        );
        let mov_sp_fp = encode(&A64Inst::mov(Size::X, Gpr::SP, Gpr::FP));
        assert!(lg_epilog.contains(&mov_sp_fp), "large locals must keep mov sp, x29: {lg_epilog:#x?}");

        // 4. Realigned frames must keep `mov sp, x29` (SP is dynamically shifted).
        let realigned = FrameLayout {
            realign: 32,
            ..layout.clone()
        };
        assert!(!realigned.can_restore_fp_via_sp_offset());
        let (_, ra_epilog) = emit_frame_words(&realigned);
        assert!(ra_epilog.contains(&mov_sp_fp), "realigned frame must keep mov sp, x29: {ra_epilog:#x?}");
    }

    #[test]
    fn non_invoke_call_offsets_tracks_calls_and_tlv_and_excludes_invokes() {
        let mut vc = VCode::default();
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Call {
                tgt: CallTgt::Sym(SymRef(0)),
            },
            ops_start: 0,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Invoke {
                tgt: CallTgt::Sym(SymRef(1)),
                normal: 1,
                unwind: 2,
                unwind_ir: BlockId::new(2),
            },
            ops_start: 0,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Tlv { sym: SymRef(2) },
            ops_start: 0,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 2,
            ..crate::vcode::VBlock::default()
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 2,
            end: 4,
            ..crate::vcode::VBlock::default()
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 4,
            end: 5,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0, 0, 0],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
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
        };
        let layout = FrameLayout {
            frameless: true,
            ..FrameLayout::default()
        };
        let emitted = emit_function_with_opt(
            &mi,
            &lowered,
            &alloc,
            &layout,
            false,
            0,
            OptLevel::Default,
        )
        .expect("emit call/invoke/tlv");
        assert_eq!(emitted.invoke_sites.len(), 1);
        // Layout: bl(Call) @ 0, bl(Invoke) @ 4, adrp/ldr/ldr/blr(Tlv) @ 8/12/16/20, ret @ 24, ret @ 28
        assert_eq!(emitted.invoke_sites[0].start, 4);
        assert_eq!(emitted.invoke_sites[0].length, 4);
        assert_eq!(emitted.non_invoke_call_offsets, vec![0, 20]);
    }

    #[test]
    fn dead_remat_def_suppression_handles_remat_overwrite_and_live_uses() {
        let mut vc = VCode::default();
        let v_dead_sym = vc.new_vreg(RegClass::Gpr64);
        let v_dead_frame = vc.new_vreg(RegClass::Gpr64);
        let v_live_const = vc.new_vreg(RegClass::Gpr64);
        let v_dead_vconst = vc.new_vreg(RegClass::Vec128);
        vc.remat[v_dead_sym.index()] = Some(RematKind::GlobalAddr(0));
        vc.remat[v_dead_frame.index()] = Some(RematKind::StackSlotAddr(0));
        vc.remat[v_live_const.index()] = Some(RematKind::ConstInt(7));
        vc.remat[v_dead_vconst.index()] = Some(RematKind::ConstVecByte(0));
        vc.remat_tables.sym.push((SymRef(1), 0, false));
        vc.remat_tables.frame.push((0, 0));

        let push = |vc: &mut VCode, kind: MKind, ops: Vec<Operand>| {
            let s = vc.ops.len() as u32;
            let l = ops.len() as u16;
            vc.ops.extend(ops);
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: s,
                ops_len: l,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        // i0: SymAddr -> x10 (dead, immediately overwritten by i1)
        push(
            &mut vc,
            MKind::SymAddr { sym: SymRef(1), addend: 0, got: false },
            vec![Operand::Def(v_dead_sym, Constraint::AnyReg)],
        );
        // i1: FrameAddr -> x10 (dead, rematerialized before i3)
        push(
            &mut vc,
            MKind::FrameAddr { obj: 0, addend: 0 },
            vec![Operand::Def(v_dead_frame, Constraint::AnyReg)],
        );
        // i2: Const(7) -> x9 (live, used by i3 in x9 without remat)
        push(
            &mut vc,
            MKind::Const { bits: 7 },
            vec![Operand::Def(v_live_const, Constraint::AnyReg)],
        );
        // i3: VConst(0) -> v16 (dead, never read)
        let vc_idx = vc.push_vconst([0; 16]);
        push(
            &mut vc,
            MKind::VConst { idx: vc_idx },
            vec![Operand::Def(v_dead_vconst, Constraint::AnyReg)],
        );
        // i4: Ret using x9 (live) and x10 (rematerialized at UsePt(4)!)
        push(
            &mut vc,
            MKind::Ret,
            vec![
                Operand::Use(v_live_const, Constraint::Fixed(px(0))),
                Operand::Use(v_dead_frame, Constraint::Fixed(px(1))),
            ],
        );
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 5,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 1, 2, 3, 4, 6],
            allocs: vec![px(10), px(10), px(9), pv(16), px(0), px(1)],
            edits: vec![
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(4)),
                    order: PlacedEdit::order_key(EditPhase::OperandCopy, 0),
                    edit: Edit::Move { from: px(9), to: px(0), class: RegClass::Gpr64 },
                },
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(4)),
                    order: PlacedEdit::order_key(EditPhase::OperandCopy, 1),
                    edit: Edit::Remat {
                        kind: RematKind::StackSlotAddr(0),
                        dst: px(1),
                        class: RegClass::Gpr64,
                        vreg: v_dead_frame,
                    },
                },
            ],
            ..AllocOutput::default()
        };
        let dead = compute_dead_remat_defs(&vc, &alloc, &[false; 5]);
        assert_eq!(dead, vec![true, true, false, true, false]);
    }

    #[test]
    fn elides_redundant_epilogue_mov_sp_fp_and_collapses_consecutive_brk() {
        let mut vc = VCode::default();
        let push = |vc: &mut VCode, kind: MKind| {
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: 0,
                ops_len: 0,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        // b0: Ret
        push(&mut vc, MKind::Ret);
        // b1: Trap(1)
        push(&mut vc, MKind::Trap { imm: 1 });
        // b2: Trap(1) (adjacent duplicate -> collapses into b1)
        push(&mut vc, MKind::Trap { imm: 1 });
        vc.blocks.push(crate::vcode::VBlock { start: 0, end: 1, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 1, end: 2, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 2, end: 3, ..crate::vcode::VBlock::default() });

        let alloc = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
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
        };

        // Non-Windows, csr=0, locals=0, realign=0: no `mov sp, x29` (0x9100_03BF) and only 1 `brk #1`!
        let layout_mac = FrameLayout {
            os: Os::MacOs,
            ..FrameLayout::default()
        };
        let em_mac = emit_function_with_opt(&mi, &lowered, &alloc, &layout_mac, false, 0, OptLevel::Default).unwrap();
        let ws_mac: Vec<u32> = em_mac
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mov_sp_fp = encode(&A64Inst::mov(Size::X, Gpr::SP, Gpr::FP));
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        assert!(!ws_mac.contains(&mov_sp_fp), "expected mov sp, x29 elided on MacOs: {ws_mac:#x?}");
        assert_eq!(ws_mac.iter().filter(|&&w| w == brk1).count(), 1, "expected consecutive brk #1 collapsed: {ws_mac:#x?}");

        // Windows keeps `mov sp, x29` to match `.xdata` `SET_FP`.
        let layout_win = FrameLayout {
            os: Os::Windows,
            ..FrameLayout::default()
        };
        let em_win = emit_function_with_opt(&mi, &lowered, &alloc, &layout_win, false, 0, OptLevel::Default).unwrap();
        let ws_win: Vec<u32> = em_win
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(ws_win.contains(&mov_sp_fp), "Windows must keep mov sp, x29 for .xdata: {ws_win:#x?}");
    }

    #[test]
    fn copy_dyn_32_stub_emits_frameless_tail_branch_for_macho_elf_and_coff() {
        let copy_sym = SymRef(10);
        let memcpy_sym = SymRef(3);
        let b_memcpy = encode(&A64Inst::B { offset: 0 });
        for (fmt, want_reloc, expect_macho_frameless) in [
            (ObjectFormat::MachO, wz_obj::RelocKind::Arm64Branch26, true),
            (ObjectFormat::Elf, wz_obj::RelocKind::Arm64Branch26, false),
            (ObjectFormat::Coff, wz_obj::RelocKind::CoffArm64Branch26, false),
        ] {
            let stub = emit_copy_dyn_32_stub(fmt, copy_sym, memcpy_sym).expect("emit stub");
            assert_eq!(stub.sym, copy_sym);
            assert_eq!(stub.name, "__wz_copy_dyn_32");
            assert_eq!(stub.relocs.len(), 1);
            assert_eq!(stub.relocs[0].symbol.0, memcpy_sym.0);
            assert_eq!(stub.relocs[0].kind, want_reloc);
            let ws: Vec<u32> = stub
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            assert!(ws.contains(&b_memcpy), "expected tail branch `b memcpy` in stub: {ws:#x?}");
            assert!(ws.contains(&encode(&A64Inst::ret())), "expected `ret` in stub");
            if expect_macho_frameless {
                assert!(matches!(
                    stub.unwind,
                    UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAMELESS, .. }
                ));
            }
        }
    }

    #[test]
    fn pure_xtn_inline_asm_unpins_and_fuses_with_ushr_while_impure_stays_pinned() {
        use crate::enc::VecShiftOp;
        use crate::regs::pv;

        let make_lowered = |nomem: bool, pure_asm: bool, may_unwind: bool, two_steps: bool| {
            let mut vc = VCode::default();
            let v0 = vc.new_vreg(RegClass::Vec128);
            let v1 = vc.new_vreg(RegClass::Vec128);
            vc.ops.push(Operand::Def(v0, Constraint::Fixed(pv(0))));
            vc.ops.push(Operand::Use(v1, Constraint::Fixed(pv(1))));
            vc.insts.push(crate::vcode::VInst {
                kind: MKind::Real(A64Inst::VecShiftImm {
                    op: VecShiftOp::Ushr,
                    arr: VArr::H8,
                    rd: VReg::new(0),
                    rn: VReg::new(1),
                    shift: 8,
                }),
                ops_start: 0,
                ops_len: 2,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
            let mut steps = vec![AsmStep::VecUn(
                VecUnOp::Xtn,
                VArr::B8,
                AsmFpr::Op(0),
                AsmFpr::Op(1),
            )];
            if two_steps {
                steps.push(AsmStep::Raw(A64Inst::Nop));
            }
            vc.ops.push(Operand::Def(v0, Constraint::Fixed(pv(0))));
            vc.ops.push(Operand::Use(v0, Constraint::Fixed(pv(0))));
            vc.insts.push(crate::vcode::VInst {
                kind: MKind::InlineAsm(Box::new(InlineAsmData {
                    steps,
                    label_count: 0,
                    pure_asm,
                    nomem,
                    may_unwind,
                    noreturn: false,
                })),
                ops_start: 2,
                ops_len: 2,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
            vc.insts.push(crate::vcode::VInst {
                kind: MKind::Ret,
                ops_start: 4,
                ops_len: 0,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
            vc.blocks.push(crate::vcode::VBlock {
                start: 0,
                end: 3,
                ..crate::vcode::VBlock::default()
            });
            let alloc = AllocOutput {
                inst_op_start: vec![0, 2, 4, 4],
                allocs: vec![pv(0), pv(1), pv(0), pv(0)],
                ..AllocOutput::default()
            };
            let lowered = Lowered {
                vcode: vc,
                frame_objs: Vec::new(),
                out_args: 0,
                landing_pads: Vec::new(),
                itanium_personality: None,
                itanium_landing_pads: Vec::new(),
                has_calls: false,
                has_inline_asm: true,
                force_fp: false,
                is_naked: false,
            };
            (lowered, alloc)
        };

        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let layout = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            ..FrameLayout::default()
        };
        let shrn = encode(&A64Inst::VecShiftImm {
            op: VecShiftOp::Shrn,
            arr: VArr::B8,
            rd: VReg::new(0),
            rn: VReg::new(1),
            shift: 8,
        });
        let xtn = encode(&A64Inst::vec_un(VecUnOp::Xtn, VArr::B8, VReg::new(0), VReg::new(0)));

        // Pure single-step nomem non-unwinding `xtn` fuses with preceding `ushr` -> `shrn`.
        let (l_pure, a_pure) = make_lowered(true, true, false, false);
        let em_pure = emit_function_with_opt(&mi, &l_pure, &a_pure, &layout, false, 0, OptLevel::Default).unwrap();
        let ws_pure: Vec<u32> = em_pure.asm.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(ws_pure, vec![shrn, encode(&A64Inst::ret())]);

        // Impure / may_unwind / multi-step `xtn` inline asm stays pinned and does not fuse.
        for (nomem, pure_asm, may_unwind, two_steps) in [
            (false, true, false, false),
            (true, false, false, false),
            (true, true, true, false),
            (true, true, false, true),
        ] {
            let (l, a) = make_lowered(nomem, pure_asm, may_unwind, two_steps);
            let em = emit_function_with_opt(&mi, &l, &a, &layout, false, 0, OptLevel::Default).unwrap();
            let ws: Vec<u32> = em.asm.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            assert!(!ws.contains(&shrn), "pinned inline asm must not fuse into shrn: {ws:#x?}");
            assert!(ws.contains(&xtn), "pinned inline asm must keep xtn: {ws:#x?}");
        }
    }

    #[test]
    fn elides_mid_function_unreachable_brk_after_call_and_keeps_trailing_and_trap() {
        let mut vc = VCode::default();
        let push = |vc: &mut VCode, kind: MKind, is_call: bool| {
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: 0,
                ops_len: 0,
                is_call,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        // b0: Call; Unreachable (mid-function -> brk #1 elided)
        push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(5)) }, true);
        push(&mut vc, MKind::Unreachable { imm: 1 }, false);
        // b1: Call; Trap (explicit Trap -> brk #1 kept)
        push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(6)) }, true);
        push(&mut vc, MKind::Trap { imm: 1 }, false);
        // b2: Nop; Unreachable (collapsed into b1's Trap via trap_tail_labels!)
        push(&mut vc, MKind::Nop, false);
        push(&mut vc, MKind::Unreachable { imm: 1 }, false);
        // b3: Call; Unreachable (trailing at code_end -> brk #1 kept)
        push(&mut vc, MKind::Call { tgt: CallTgt::Sym(SymRef(7)) }, true);
        push(&mut vc, MKind::Unreachable { imm: 1 }, false);
        vc.blocks.push(crate::vcode::VBlock { start: 0, end: 2, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 2, end: 4, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 4, end: 6, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 6, end: 8, ..crate::vcode::VBlock::default() });

        let alloc = AllocOutput {
            inst_op_start: vec![0; 9],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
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
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, false, 0, OptLevel::Default).unwrap();
        let ws: Vec<u32> = em.asm.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        // Expect prologue (2 insts) + b0(bl) + b1(bl; brk) + b2(collapsed) + b3(bl; brk) = 7 insts, 2 brks.
        assert_eq!(ws.iter().filter(|&&w| w == brk1).count(), 2, "expected 2 brk #1 total: {ws:#x?}");
        assert_eq!(ws.last().copied(), Some(brk1), "trailing call; unreachable must keep brk #1");
        assert!(!ws.windows(2).any(|w| w == [brk1, brk1]), "no consecutive brk; brk allowed");
    }

    #[test]
    fn gpr_imm_cache_reuses_multi_inst_imm_substitutes_xzr_and_pops_csr_without_mov_sp_fp() {
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let x2 = vc.new_vreg(RegClass::Gpr64);
        // 0: Const 0 -> x0
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0 },
            ops_start: 0,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 1: Duplicate Const 0 -> x0 (elided)
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0 },
            ops_start: 1,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 2: Store x0 -> [x2, #0] (substitutes xzr!)
        vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
        vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 2,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 3: Multi-inst Const 0x1234_5678 -> x0 (2 insts)
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 4,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 4: Same Multi-inst Const 0x1234_5678 -> x1 (1 inst: mov x1, x0!)
        vc.ops.push(Operand::Def(x1, Constraint::Fixed(px(1))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 5,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 5: Ret (with 1 CSR pair and locals_size=0 -> pops [sp], #16 without mov sp, x29)
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 6,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 6,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 1, 2, 4, 5, 6, 6],
            allocs: vec![px(0), px(0), px(0), px(2), px(0), px(1)],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            gpr_pairs: vec![(19, 20)],
            csr_size: 16,
            locals_size: 0,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, false, 0, OptLevel::Default).unwrap();
        let ws: Vec<u32> = em.asm.code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let str_xzr = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
        let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
        let mov_sp_fp = encode(&A64Inst::mov(Size::X, Gpr::SP, Gpr::FP));
        let ldp_csr_sp = encode(&A64Inst::LoadStorePair {
            op: PairOp::LdpX,
            rt: Gpr::new(20),
            rt2: Gpr::new(19),
            rn: Gpr::SP,
            mode: PairMode::PostIndex,
            offset: 16,
        });
        assert!(ws.contains(&str_xzr), "expected zero store rewritten to str xzr: {ws:#x?}");
        assert!(ws.contains(&mov_x1_x0), "expected multi-inst imm reused as mov x1, x0: {ws:#x?}");
        assert!(!ws.contains(&mov_sp_fp), "expected csr>0,locals=0 epilogue to omit mov sp, x29: {ws:#x?}");
        assert!(ws.contains(&ldp_csr_sp), "expected post-index CSR pop from sp: {ws:#x?}");
    }

    #[test]
    fn o0_debug_runs_linear_zext_and_ldst_pair_peepholes_without_breaking_offsets() {
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let x2 = vc.new_vreg(RegClass::Gpr64);
        // 0: str x0, [x2, #0]
        vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
        vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 0,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(1),
        });
        // 1: str x1, [x2, #8] (adjacent -> pairs into stp x0, x1, [x2, #0])
        vc.ops.push(Operand::Use(x1, Constraint::Fixed(px(1))));
        vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 8,
                volatile: false,
                zero: false,
            },
            ops_start: 2,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(2),
        });
        // 2: ret
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 4,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(3),
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 3,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 2, 4, 4],
            allocs: vec![px(0), px(2), px(1), px(2)],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: true,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            ..FrameLayout::default()
        };
        let em_o0 = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::None)
            .expect("o0 emit");
        let ws_o0: Vec<u32> = em_o0
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let str0 = encode(&A64Inst::ldst(
            LdStOp::StrX,
            Gpr::new(0),
            Gpr::new(2),
            AddrMode::Scaled(0),
        ));
        let str1 = encode(&A64Inst::ldst(
            LdStOp::StrX,
            Gpr::new(1),
            Gpr::new(2),
            AddrMode::Scaled(8),
        ));
        assert_eq!(
            ws_o0,
            vec![str0, str1, encode(&A64Inst::ret())],
            "-O0 must skip peephole_zext_and_pair_ldst for compile speed"
        );
        assert!(
            em_o0.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug offsets at -O0 must remain strictly increasing: {:?}",
            em_o0.inst_offsets
        );

        let em_o2 =
            emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::Default)
                .expect("o2 emit");
        let ws_o2: Vec<u32> = em_o2
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let stp = encode(&A64Inst::LoadStorePair {
            op: PairOp::StpX,
            rt: Gpr::new(0),
            rt2: Gpr::new(1),
            rn: Gpr::new(2),
            mode: PairMode::Offset,
            offset: 0,
        });
        assert_eq!(
            ws_o2,
            vec![stp, encode(&A64Inst::ret())],
            "-O2 must fuse adjacent stores into stp"
        );
        assert!(
            em_o2.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug offsets at -O2 must remain strictly increasing: {:?}",
            em_o2.inst_offsets
        );
        // When patchable_min_prefix > 0, peepholes stay off so prefix length is preserved.
        let em_patch =
            emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 12, OptLevel::None)
                .expect("patchable o0 emit");
        assert!(em_patch.asm.code.len() >= 12);
    }

    #[test]
    fn o0_debug_runs_trap_tail_collapse_and_tail_merge_mov_ret() {
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let mut ops = Vec::new();
        let push = |vc: &mut VCode, ops: &mut Vec<Operand>, kind: MKind, op_list: &[Operand], ir: u32| {
            let s = vc.ops.len() as u32;
            vc.ops.extend_from_slice(op_list);
            ops.extend_from_slice(op_list);
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: s,
                ops_len: op_list.len() as u16,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: Some(ir),
            });
        };
        let mut allocs = Vec::new();
        let mut inst_op_start = Vec::new();
        // b0: cond branch to b1 (ret) or b2 (trap1)
        inst_op_start.push(allocs.len() as u32);
        push(
            &mut vc,
            &mut ops,
            MKind::BrFlags {
                cond: Cond::Eq,
                taken: 1,
                not_taken: 2,
            },
            &[],
            1,
        );
        // b1: mov x0, x1; b b5 (shared `ret` label immediately after b4's `mov x0, x1`)
        inst_op_start.push(allocs.len() as u32);
        push(
            &mut vc,
            &mut ops,
            MKind::Real(A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1))),
            &[Operand::Def(x0, Constraint::Fixed(px(0))), Operand::Use(x1, Constraint::Fixed(px(1)))],
            2,
        );
        allocs.extend([px(0), px(1)]);
        inst_op_start.push(allocs.len() as u32);
        push(&mut vc, &mut ops, MKind::Jump { target: 5 }, &[], 3);
        // b2: Trap(1)
        inst_op_start.push(allocs.len() as u32);
        push(&mut vc, &mut ops, MKind::Trap { imm: 1 }, &[], 4);
        // b3: Trap(1) (consecutive duplicate -> collapsed into b2)
        inst_op_start.push(allocs.len() as u32);
        push(&mut vc, &mut ops, MKind::Trap { imm: 1 }, &[], 5);
        // b4: mov x0, x1 (falls through into b5: ret, placing L_b5 between mov and ret)
        inst_op_start.push(allocs.len() as u32);
        push(
            &mut vc,
            &mut ops,
            MKind::Real(A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1))),
            &[Operand::Def(x0, Constraint::Fixed(px(0))), Operand::Use(x1, Constraint::Fixed(px(1)))],
            6,
        );
        allocs.extend([px(0), px(1)]);
        // b5: ret
        inst_op_start.push(allocs.len() as u32);
        push(&mut vc, &mut ops, MKind::Ret, &[], 7);
        inst_op_start.push(allocs.len() as u32);

        vc.blocks.push(crate::vcode::VBlock { start: 0, end: 1, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 1, end: 3, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 3, end: 4, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 4, end: 5, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 5, end: 6, ..crate::vcode::VBlock::default() });
        vc.blocks.push(crate::vcode::VBlock { start: 6, end: 7, ..crate::vcode::VBlock::default() });

        let alloc = AllocOutput {
            inst_op_start,
            allocs,
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: true,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::None)
            .expect("o0 emit");
        let ws: Vec<u32> = em
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        let mov_x0_x1 = encode(&A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1)));
        assert_eq!(ws.iter().filter(|&&w| w == brk1).count(), 1, "expected trap blocks collapsed at -O0");
        assert!(ws.iter().filter(|&&w| w == mov_x0_x1).count() == 1, "expected mov x0,x1; b L_ret tail-merged at -O0: {ws:#x?}");
        assert!(
            em.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug offsets must stay strictly increasing: {:?}",
            em.inst_offsets
        );

        let em_p = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 12, OptLevel::None)
            .expect("patchable o0 emit");
        let ws_p: Vec<u32> = em_p
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(em.asm.code.len() < em_p.asm.code.len());
        assert_eq!(ws_p.iter().filter(|&&w| w == brk1).count(), 2, "patchable mode must keep duplicate traps");
    }

    #[test]
    fn emit_debug_keeps_opt_cache_and_dedup_traps_with_monotonic_offsets() {
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let x2 = vc.new_vreg(RegClass::Gpr64);
        // b0: Const 0 -> x0, dup Const 0 -> x0 (elided), StrX x0 -> [x2] (xzr),
        //     Call SymRef(5), Unreachable #1 (elided because b0 < last_code_block).
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0 },
            ops_start: 0,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(1),
        });
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0 },
            ops_start: 1,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(2),
        });
        vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
        vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 2,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(3),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Call {
                tgt: CallTgt::Sym(SymRef(5)),
            },
            ops_start: 4,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(4),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Unreachable { imm: 1 },
            ops_start: 4,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(5),
        });
        // b1: Multi-inst Const 0x1234_5678 -> x0, reuse -> x1 (mov x1, x0),
        //     Trap #1, duplicate Trap #1 (elided).
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 4,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(6),
        });
        vc.ops.push(Operand::Def(x1, Constraint::Fixed(px(1))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 5,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(7),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Trap { imm: 1 },
            ops_start: 6,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(8),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Trap { imm: 1 },
            ops_start: 6,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(9),
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 5,
            ..crate::vcode::VBlock::default()
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 5,
            end: 9,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 1, 2, 4, 4, 4, 5, 6, 6, 6],
            allocs: vec![px(0), px(0), px(0), px(2), px(0), px(1)],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: true,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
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
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::Default)
            .expect("debug opt emit");
        let ws: Vec<u32> = em
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let str_xzr = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
        let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        assert!(ws.contains(&str_xzr), "emit_debug must keep xzr zero-store folding: {ws:#x?}");
        assert!(ws.contains(&mov_x1_x0), "emit_debug must keep multi-inst imm caching: {ws:#x?}");
        assert_eq!(
            ws.iter().filter(|&&w| w == brk1).count(),
            1,
            "emit_debug must keep trap/unreachable deduplication: {ws:#x?}"
        );
        assert!(!em.inst_offsets.is_empty(), "emit_debug must preserve inst_offsets");
        assert!(
            em.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "inst_offsets must stay strictly monotonic: {:?}",
            em.inst_offsets
        );
        assert!(
            em.inst_offsets.iter().all(|&(_, off)| off <= em.code_end),
            "inst_offsets must stay within code_end={}: {:?}",
            em.code_end,
            em.inst_offsets
        );
    }

    #[test]
    fn o0_enables_opt_cache_and_dedup_traps_only_past_min_bytes_and_skips_nop_trampolines() {
        // 1. `-O0` with `patchable_min_prefix == 0` folds zero-store, caches multi-inst imm,
        //    and deduplicates consecutive traps while keeping monotonic debug offsets.
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let x2 = vc.new_vreg(RegClass::Gpr64);
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0 },
            ops_start: 0,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(1),
        });
        vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
        vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::Reg,
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 1,
            ops_len: 2,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(2),
        });
        vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 3,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(3),
        });
        vc.ops.push(Operand::Def(x1, Constraint::Fixed(px(1))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits: 0x1234_5678 },
            ops_start: 4,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(4),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Trap { imm: 1 },
            ops_start: 5,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(5),
        });
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Trap { imm: 1 },
            ops_start: 5,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: Some(6),
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 6,
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 1, 3, 4, 5, 5, 5],
            allocs: vec![px(0), px(0), px(2), px(0), px(1)],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ctx = crate::ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: true,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered = Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::None)
            .expect("o0 emit");
        let ws: Vec<u32> = em
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let str_xzr = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
        let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
        let brk1 = encode(&A64Inst::Brk { imm: 1 });
        assert!(ws.contains(&str_xzr), "-O0 should fold zero store to xzr: {ws:#x?}");
        assert!(ws.contains(&mov_x1_x0), "-O0 should reuse cached multi-inst imm: {ws:#x?}");
        assert_eq!(ws.iter().filter(|&&w| w == brk1).count(), 1, "-O0 should dedup traps: {ws:#x?}");
        assert!(em.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1));

        // With `patchable_min_prefix == 12`, instructions inside `[0, 12)` stay untouched.
        let em_p = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 12, OptLevel::None)
            .expect("patchable o0 emit");
        let ws_p: Vec<u32> = em_p
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let str_x0 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
        assert!(ws_p.contains(&str_x0), "patchable prefix must keep str x0 untouched: {ws_p:#x?}");

        // 2. `empty_jump_target` skips `Nop` + no-op self-move trampoline blocks.
        let mut vc2 = VCode::default();
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Jump { target: 1 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Nop,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Jump { target: 2 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.blocks.push(crate::vcode::VBlock { start: 0, end: 1, ..crate::vcode::VBlock::default() });
        vc2.blocks.push(crate::vcode::VBlock { start: 1, end: 3, ..crate::vcode::VBlock::default() });
        vc2.blocks.push(crate::vcode::VBlock { start: 3, end: 4, ..crate::vcode::VBlock::default() });
        let mut alloc2 = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0, 0],
            ..AllocOutput::default()
        };
        alloc2.edits.push(PlacedEdit {
            point: InstPoint::use_pt(Inst(2)),
            order: PlacedEdit::order_key(EditPhase::EdgeOut, 0),
            edit: Edit::Move {
                from: px(0),
                to: px(0),
                class: RegClass::Gpr64,
            },
        });
        let lowered2 = Lowered {
            vcode: vc2,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            force_fp: false,
            is_naked: false,
        };
        let em2 = emit_function_with_opt(&mi, &lowered2, &alloc2, &layout, false, 0, OptLevel::Default)
            .expect("trampoline emit");
        assert_eq!(em2.asm.code.len(), 4, "nop + self-move jump trampoline must vanish");
    }

    #[test]
    fn darwin_chkstk_does_not_reuse_x9() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let m = wz_ir::Module::new(target);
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
        let mi = crate::isel::ModuleInfo::new(&m, &ctx);
        let vc = VCode::default();
        let alloc = AllocOutput::default();
        let emit_prologue_words = |locals_size: u64| -> Vec<u32> {
            let layout = FrameLayout {
                os: Os::MacOs,
                locals_size,
                ..FrameLayout::default()
            };
            let mut e = Emitter {
                a: Assembler::new(),
                vc: &vc,
                alloc: &alloc,
                layout: &layout,
                format: ObjectFormat::MachO,
                labels: Vec::new(),
                resolved_target: Vec::new(),
                next_emitted: Vec::new(),
                invoke_sites: Vec::new(),
                non_invoke_call_labels: Vec::new(),
                epilog_labels: Vec::new(),
                slow_epilog_spans: Vec::new(),
                post_index: Vec::new(),
                pair_inst: Vec::new(),
                copy_dyn_32_sym: None,
                nounwind_syms: None,
                noreturn_syms: None,
                has_inline_asm: false,
                is_naked: false,
                dedup_traps: true,
                opt_cache_enabled: true,
                min_opt_offset: 0,
                last_trap_imm: None,
                last_was_call: false,
                last_code_block: 0,
                has_jump_table: false,
                x17_sp_base: None,
                gpr_imm_cache: [None; 31],
                edit_cursor: 0,
                sp_reload_cache: [None; 8],
            };
            let _ = e.prologue(SymRef(42));
            let out = e.a.finish().expect("chkstk finish");
            out.code
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect()
        };

        // Page-aligned 0x2_0000: uses shifted immediate `sub sp, sp, #0x20, lsl #12` (never x9).
        let ws_aligned = emit_prologue_words(0x2_0000);
        let expected_aligned_sub = crate::enc::encode(&A64Inst::AddSubImm {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::SP,
            rn: Gpr::SP,
            imm12: 0x20,
            lsl12: true,
        });
        assert_eq!(ws_aligned.len(), 5, "expected 5 prologue instructions: {ws_aligned:#x?}");
        assert_eq!(ws_aligned[4], expected_aligned_sub, "expected sub sp, sp, #0x20, lsl #12");

        // Non-page-aligned 0x3870: rematerializes total in x17 and emits `sub sp, sp, x17`.
        let ws_unaligned = emit_prologue_words(0x3870);
        let expected_unaligned_sub = crate::enc::encode(&A64Inst::AddSubExtended {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::SP,
            rn: Gpr::SP,
            rm: X17,
            extend: Extend::Uxtx,
            amount: 0,
        });
        assert_eq!(ws_unaligned.len(), 6, "expected 6 prologue instructions: {ws_unaligned:#x?}");
        assert_eq!(ws_unaligned[5], expected_unaligned_sub, "expected sub sp, sp, x17");
        let _ = mi;
    }

    #[test]
    fn sp_reload_cache_elides_reuses_and_invalidates_cleanly() {
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        // 0: Call sym 0 (invalidates cache)
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Call {
                tgt: CallTgt::Sym(SymRef(0)),
            },
            ops_start: 0,
            ops_len: 0,
            is_call: true,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 1: Frame/SP store `str x0, [sp, #0]` (invalidates cache)
        vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Mem {
                load: false,
                op: MemOp::Int(LdStOp::StrX),
                base: MBase::OutArg,
                off: 0,
                volatile: false,
                zero: false,
            },
            ops_start: 0,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        // 2: Def `mov x10, x11` (invalidates only x10, not x9)
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Real(A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1))),
            ops_start: 1,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 3,
            ..crate::vcode::VBlock::default()
        });
        let pt0 = InstPoint::use_pt(Inst(0));
        let pt1 = InstPoint::use_pt(Inst(1));
        let pt2 = InstPoint::use_pt(Inst(2));
        let spill_slots = SpillSlotTable {
            slots: vec![
                SpillSlotDesc {
                    offset: 0,
                    size: 8,
                    align: 8,
                    class: RegClass::Gpr64,
                },
                SpillSlotDesc {
                    offset: 16,
                    size: 16,
                    align: 16,
                    class: RegClass::Vec128,
                },
                SpillSlotDesc {
                    offset: 32,
                    size: 8,
                    align: 8,
                    class: RegClass::Gpr64,
                },
            ],
            frame_size: 48,
            max_align: 16,
        };
        let alloc = AllocOutput {
            inst_op_start: vec![0, 0, 1, 1],
            allocs: vec![px(0)],
            spill_slots,
            edits: vec![
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 0),
                    edit: Edit::Spill {
                        src: px(9),
                        slot: SpillSlot(0),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 1),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(9),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 2),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(10),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 3),
                    edit: Edit::Spill {
                        src: pv(3),
                        slot: SpillSlot(1),
                        class: RegClass::Vec128,
                    },
                },
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 4),
                    edit: Edit::Reload {
                        slot: SpillSlot(1),
                        dst: pv(3),
                        class: RegClass::Vec128,
                    },
                },
                PlacedEdit {
                    point: pt0,
                    order: PlacedEdit::order_key(EditPhase::DefSpill, 5),
                    edit: Edit::Reload {
                        slot: SpillSlot(1),
                        dst: pv(4),
                        class: RegClass::Vec128,
                    },
                },
                // After call at inst 0, reload slot 0 into x10 must emit ldr.
                PlacedEdit {
                    point: pt1,
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(10),
                        class: RegClass::Gpr64,
                    },
                },
                // After SP store at inst 1, reload slot 0 into x10 must emit ldr again.
                PlacedEdit {
                    point: pt2,
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(10),
                        class: RegClass::Gpr64,
                    },
                },
            ],
            ..AllocOutput::default()
        };
        let layout = FrameLayout::default();
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false,
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_sp_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };

        // 1. Spill x9 -> [sp,#0], reload x9 (elided), reload x10 (mov x10, x9),
        //    spill q3 -> [sp,#16], reload q3 (elided), reload q4 (vmov v4, v3).
        e.edits(pt0).expect("pt0 edits");
        assert_eq!(e.sp_reload_cache_lookup(0, 8, px(9)), Some(px(10)));
        assert_eq!(e.sp_reload_cache_lookup(16, 16, pv(3)), Some(pv(4)));

        // 2. Def of x10 invalidates slot 0 (which was held in x10) but keeps slot 1 in v4.
        e.emit_a64(A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(11)));
        assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), None);
        assert_eq!(e.sp_reload_cache_lookup(16, 16, pv(4)), Some(pv(4)));

        // 3. Call invalidates entire cache.
        e.inst(0, 0).expect("call inst");
        assert!(e.sp_reload_cache.iter().all(Option::is_none));
        e.edits(pt1).expect("pt1 edits");
        assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), Some(px(10)));

        // 4. SP store invalidates entire cache.
        e.inst(1, 0).expect("sp store inst");
        assert!(e.sp_reload_cache.iter().all(Option::is_none));
        e.edits(pt2).expect("pt2 edits");
        assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), Some(px(10)));

        // 5. Block label bind resets cache (test via `emit_function_with_opt` with 2 blocks).
        let asm = e.a.finish().expect("asm finish");
        let words: Vec<u32> = asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let str_x9 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(0)));
        let mov_x10_x9 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(9)));
        let str_q3 = encode(&A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt: VReg::new(3),
            rn: Gpr::SP,
            mode: AddrMode::Scaled(16),
        });
        let mov_v4_v3 = encode(&A64Inst::vmov(VReg::new(4), VReg::new(3)));
        let mov_x10_x11 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(11)));
        let ldr_x10 = encode(&A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(0)));
        let str_x0 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(0)));
        assert_eq!(words.len(), 9, "unexpected word count: {words:#x?}");
        assert_eq!(words[0], str_x9);
        assert_eq!(words[1], mov_x10_x9);
        assert_eq!(words[2], str_q3);
        assert_eq!(words[3], mov_v4_v3);
        assert_eq!(words[4], mov_x10_x11);
        // words[5] is `bl sym0`
        assert_eq!(words[6], ldr_x10);
        assert_eq!(words[7], str_x0);
        assert_eq!(words[8], ldr_x10);

        // 6. Verify block-label reset across blocks in `emit_function_with_opt`.
        // Insert an intervening `ret` block (`b1`) so `str` and `ldr` are not adjacent in the
        // instruction stream (avoiding `peephole_misc_cleanup`'s adjacent store-load rule).
        let mut vc2 = VCode::default();
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Jump { target: 2 },
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.insts.push(crate::vcode::VInst {
            kind: MKind::Ret,
            ops_start: 0,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
        vc2.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 1,
            ..crate::vcode::VBlock::default()
        });
        vc2.blocks.push(crate::vcode::VBlock {
            start: 1,
            end: 2,
            ..crate::vcode::VBlock::default()
        });
        vc2.blocks.push(crate::vcode::VBlock {
            start: 2,
            end: 3,
            ..crate::vcode::VBlock::default()
        });
        let alloc2 = AllocOutput {
            inst_op_start: vec![0, 0, 0, 0],
            spill_slots: SpillSlotTable {
                slots: vec![SpillSlotDesc {
                    offset: 0,
                    size: 8,
                    align: 8,
                    class: RegClass::Gpr64,
                }],
                frame_size: 16,
                max_align: 16,
            },
            edits: vec![
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(0)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Spill {
                        src: px(9),
                        slot: SpillSlot(0),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(2)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(9),
                        class: RegClass::Gpr64,
                    },
                },
            ],
            ..AllocOutput::default()
        };
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let lowered2 = Lowered {
            vcode: vc2,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            is_naked: false,
            force_fp: false,
        };
        let layout2 = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            locals_size: 16,
            spill_base: 0,
            ..FrameLayout::default()
        };
        let em2 = emit_function_with_opt(&mi, &lowered2, &alloc2, &layout2, false, 0, OptLevel::Default)
            .expect("emit 3-block fn");
        let ws2: Vec<u32> = em2
            .asm
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let ldr_x9 = encode(&A64Inst::ldst(LdStOp::LdrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(0)));
        assert!(ws2.contains(&str_x9), "expected spill str x9 in block 0: {ws2:#x?}");
        assert!(
            ws2.contains(&ldr_x9),
            "block label bind must invalidate sp_reload_cache so block 2 emits ldr x9: {ws2:#x?}"
        );
    }

    #[test]
    fn preserves_caches_across_single_pred_fallthrough_and_clears_on_merge_or_invoke() {
        let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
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
        let mi = ModuleInfo::new(&mi_m, &ctx);
        let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
        let mov_x10_x9 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(9)));
        let ldr_x10 = encode(&A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(0)));

        // 1. Positive: b0 sets Const 0x1234_5678 -> x0, spills x9 to slot 0, branches to b2 or
        //    falls through to single-pred b1; b1 materializes 0x1234_5678 -> x1 and reloads slot 0 -> x10.
        let mut vc = VCode::default();
        let x0 = vc.new_vreg(RegClass::Gpr64);
        let x1 = vc.new_vreg(RegClass::Gpr64);
        let push_const = |vc: &mut VCode, v, pr: PReg, bits: u64| {
            let s = vc.ops.len() as u32;
            vc.ops.push(Operand::Def(v, Constraint::Fixed(pr)));
            vc.insts.push(crate::vcode::VInst {
                kind: MKind::Const { bits },
                ops_start: s,
                ops_len: 1,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        let push_none = |vc: &mut VCode, kind: MKind| {
            let s = vc.ops.len() as u32;
            vc.insts.push(crate::vcode::VInst {
                kind,
                ops_start: s,
                ops_len: 0,
                is_call: false,
                move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
                ir_inst: None,
            });
        };
        push_const(&mut vc, x0, px(0), 0x1234_5678);
        push_none(
            &mut vc,
            MKind::BrFlags {
                cond: Cond::Eq,
                taken: 2,
                not_taken: 1,
            },
        );
        push_const(&mut vc, x1, px(1), 0x1234_5678);
        push_none(&mut vc, MKind::Ret);
        push_none(&mut vc, MKind::Ret);
        vc.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 2,
            succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
            preds: vec![],
            ..crate::vcode::VBlock::default()
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 2,
            end: 4,
            succs: vec![],
            preds: vec![wz_regalloc::Block(0)],
            ..crate::vcode::VBlock::default()
        });
        vc.blocks.push(crate::vcode::VBlock {
            start: 4,
            end: 5,
            succs: vec![],
            preds: vec![wz_regalloc::Block(0)],
            ..crate::vcode::VBlock::default()
        });
        let alloc = AllocOutput {
            inst_op_start: vec![0, 1, 1, 2, 2, 2],
            allocs: vec![px(0), px(1)],
            spill_slots: SpillSlotTable {
                slots: vec![SpillSlotDesc {
                    offset: 0,
                    size: 8,
                    align: 8,
                    class: RegClass::Gpr64,
                }],
                frame_size: 16,
                max_align: 16,
            },
            edits: vec![
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(1)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Spill {
                        src: px(9),
                        slot: SpillSlot(0),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(2)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(10),
                        class: RegClass::Gpr64,
                    },
                },
            ],
            block_entry_start: vec![0; vc.blocks.len() + 1],
            ..AllocOutput::default()
        };
        let lowered = Lowered {
            vcode: vc,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            is_naked: false,
            force_fp: false,
        };
        let layout = FrameLayout {
            os: Os::MacOs,
            frameless: true,
            locals_size: 16,
            spill_base: 0,
            ..FrameLayout::default()
        };
        let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, false, 0, OptLevel::Default).unwrap();
        let ws: Vec<u32> = em.asm.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        assert!(ws.contains(&mov_x1_x0), "expected gpr_imm_cache reuse across single-pred fallthrough: {ws:#x?}");
        assert!(ws.contains(&mov_x10_x9), "expected sp_reload_cache reuse across single-pred fallthrough: {ws:#x?}");
        assert!(!ws.contains(&ldr_x10), "expected reload folded to mov x10, x9: {ws:#x?}");

        // 2. Negative: multi-pred block b2 (preds b0 and b1) must clear both caches.
        let mut vc_m = VCode::default();
        let mx0 = vc_m.new_vreg(RegClass::Gpr64);
        let mx12 = vc_m.new_vreg(RegClass::Gpr64);
        let mx1 = vc_m.new_vreg(RegClass::Gpr64);
        push_const(&mut vc_m, mx0, px(0), 0x1234_5678);
        push_none(
            &mut vc_m,
            MKind::BrFlags {
                cond: Cond::Eq,
                taken: 2,
                not_taken: 1,
            },
        );
        // Keep b1 non-empty so it is not skipped/folded away (and separates str from ldr).
        push_const(&mut vc_m, mx12, px(12), 0x99);
        push_none(&mut vc_m, MKind::Jump { target: 2 });
        push_const(&mut vc_m, mx1, px(1), 0x1234_5678);
        push_none(&mut vc_m, MKind::Ret);
        vc_m.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 2,
            succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
            preds: vec![],
            ..crate::vcode::VBlock::default()
        });
        vc_m.blocks.push(crate::vcode::VBlock {
            start: 2,
            end: 4,
            succs: vec![wz_regalloc::Block(2)],
            preds: vec![wz_regalloc::Block(0)],
            ..crate::vcode::VBlock::default()
        });
        vc_m.blocks.push(crate::vcode::VBlock {
            start: 4,
            end: 6,
            succs: vec![],
            preds: vec![wz_regalloc::Block(0), wz_regalloc::Block(1)],
            ..crate::vcode::VBlock::default()
        });
        let alloc_m = AllocOutput {
            inst_op_start: vec![0, 1, 1, 2, 2, 3, 3],
            allocs: vec![px(0), px(12), px(1)],
            spill_slots: alloc.spill_slots.clone(),
            edits: vec![
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(1)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Spill {
                        src: px(9),
                        slot: SpillSlot(0),
                        class: RegClass::Gpr64,
                    },
                },
                PlacedEdit {
                    point: InstPoint::use_pt(Inst(4)),
                    order: PlacedEdit::order_key(EditPhase::Transition, 0),
                    edit: Edit::Reload {
                        slot: SpillSlot(0),
                        dst: px(10),
                        class: RegClass::Gpr64,
                    },
                },
            ],
            block_entry_start: vec![0; vc_m.blocks.len() + 1],
            ..AllocOutput::default()
        };
        let lowered_m = Lowered {
            vcode: vc_m,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: Vec::new(),
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: false,
            has_inline_asm: false,
            is_naked: false,
            force_fp: false,
        };
        let em_m = emit_function_with_opt(&mi, &lowered_m, &alloc_m, &layout, false, 0, OptLevel::Default).unwrap();
        let ws_m: Vec<u32> = em_m.asm.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        assert!(!ws_m.contains(&mov_x1_x0), "multi-pred merge must clear gpr_imm_cache: {ws_m:#x?}");
        assert!(ws_m.contains(&ldr_x10), "multi-pred merge must clear sp_reload_cache: {ws_m:#x?}");

        // 3. Negative: `Invoke` normal edge must clear both caches even with single pred.
        let mut vc_i = VCode::default();
        let ix0 = vc_i.new_vreg(RegClass::Gpr64);
        let ix1 = vc_i.new_vreg(RegClass::Gpr64);
        push_const(&mut vc_i, ix0, px(0), 0x1234_5678);
        push_none(
            &mut vc_i,
            MKind::Invoke {
                tgt: CallTgt::Sym(SymRef(0)),
                normal: 1,
                unwind: 2,
                unwind_ir: BlockId::new(2),
            },
        );
        push_const(&mut vc_i, ix1, px(1), 0x1234_5678);
        push_none(&mut vc_i, MKind::Ret);
        push_none(&mut vc_i, MKind::Ret);
        vc_i.blocks.push(crate::vcode::VBlock {
            start: 0,
            end: 2,
            succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
            preds: vec![],
            ..crate::vcode::VBlock::default()
        });
        vc_i.blocks.push(crate::vcode::VBlock {
            start: 2,
            end: 4,
            succs: vec![],
            preds: vec![wz_regalloc::Block(0)],
            ..crate::vcode::VBlock::default()
        });
        vc_i.blocks.push(crate::vcode::VBlock {
            start: 4,
            end: 5,
            succs: vec![],
            preds: vec![wz_regalloc::Block(0)],
            ..crate::vcode::VBlock::default()
        });
        let alloc_i = AllocOutput {
            inst_op_start: vec![0, 1, 1, 2, 2, 2],
            allocs: vec![px(0), px(1)],
            spill_slots: alloc.spill_slots.clone(),
            edits: alloc.edits.clone(),
            block_entry_start: vec![0; vc_i.blocks.len() + 1],
            ..AllocOutput::default()
        };
        let lowered_i = Lowered {
            vcode: vc_i,
            frame_objs: Vec::new(),
            out_args: 0,
            landing_pads: vec![(2, BlockId::new(2))],
            itanium_personality: None,
            itanium_landing_pads: Vec::new(),
            has_calls: true,
            has_inline_asm: false,
            is_naked: false,
            force_fp: false,
        };
        let layout_i = FrameLayout {
            os: Os::MacOs,
            frameless: false,
            locals_size: 16,
            spill_base: 0,
            ..FrameLayout::default()
        };
        let em_i = emit_function_with_opt(&mi, &lowered_i, &alloc_i, &layout_i, false, 0, OptLevel::Default).unwrap();
        let ws_i: Vec<u32> = em_i.asm.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        assert!(!ws_i.contains(&mov_x1_x0), "Invoke normal edge must clear gpr_imm_cache: {ws_i:#x?}");
        assert!(ws_i.contains(&ldr_x10), "Invoke normal edge must clear sp_reload_cache: {ws_i:#x?}");
    }
}
