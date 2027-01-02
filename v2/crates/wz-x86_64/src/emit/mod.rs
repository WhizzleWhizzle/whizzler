//! x86-64 machine-code emission from register-allocated [`VCode`]
//! (`07-wz-x86_64.md` §1, §3–§5).
//!
//! Coordinates:
//! - Function prologue emission & exact [`PrologEvent`] recording (Win64
//!   `.pdata`/`.xdata` and SysV64 DWARF CFI)
//! - Win64 `__chkstk` stack probing (`>= 4096` bytes) & `xmm6..15` saves
//! - Epilogue & tail-call teardown with AVX-SSE `vzeroupper` transition hygiene
//! - `wz-regalloc` `Edit` lowering (`Move`, `Spill`, `Reload`, `Remat`) across
//!   `Gpr64`, `Vec128`, `Vec256`, `Vec512`, and AVX-512 `Predicate` classes
//! - Dispatching SIMD instructions to [`simd`] and scalar/control-flow
//!   instructions to [`scalar`]

mod copy;
mod probe;
mod remat;
mod scalar;
mod simd;
mod tls;
mod variadic;

use remat::{
    LeaRematTracker, emit_edits, emit_k_move, emit_vec_load_unaligned, emit_vec_store_unaligned,
};

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, TrapCode};
use wz_obj::{ItaniumAction, ItaniumCallSite, ItaniumLsda, ObjSymbolId, Relocation, UnwindRecord};
use wz_regalloc::{AllocOutput, Inst, InstPoint, PReg, RegClass};
use wz_target::{ObjectFormat, X86_64Features};

use crate::CodegenError;
use crate::abi::AbiKind;
use crate::enc::asm::{ConstantPoolEntry, ExternalConstPoolFixup};
use crate::enc::encode::{AluOp as EncAluOp, EvexConfig};
use crate::enc::regs::{Gpr, GprRm, GprSize, KReg, LabelId, Mem, SymRef, SymReloc, VecReg, VecRm, VecWidth};
use crate::enc::Assembler;
use crate::frame::{FrameLayout, SehFrameKind};
use crate::regs::{SCRATCH_GPR_EMIT, gpr_of, kreg_of, vec_reg_of};
use crate::unwind::{
    PrologEvent, ShrinkWrapCfiEvent, attach_itanium_eh, build_dwarf_cfi_shrink_wrapped,
    build_dwarf_cfi_unwind, build_win64_unwind,
};
use crate::vcode::{ItaniumLpDesc, MBlock, MKind, VAddr, VCode};

/// Code-emission configuration for a single x86-64 function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmitConfig {
    /// Target object container format (`Elf`, `MachO`, or `Coff`).
    pub format: ObjectFormat,
    /// Position-independent code mode (controls GOT/RIP-relative lowering).
    pub pic: bool,
    /// Enabled CPU ISA features for this function (must satisfy all emitted instructions).
    pub features: X86_64Features,
    /// Minimum contiguous overwrite-safe prologue prefix (`>= 5` or `>= 14` for `wz-patcher`).
    pub patchable_min_prefix: usize,
    /// Symbol handle for Win64 `__chkstk` stack-probing helper when `frame.needs_chkstk`.
    pub chkstk_sym: Option<SymRef>,
    /// `true` if the function returns a 256-bit (`ymm0`) or 512-bit (`zmm0`) value
    /// (suppresses `vzeroupper` in the epilogue so upper return bits are preserved).
    pub returns_wide_avx: bool,
    /// `true` to record per-IR-instruction byte offsets for DWARF/CodeView line tables.
    pub emit_debug: bool,
    /// `true` for size-optimized functions (`-Os`/`-Oz`): uses 1-byte function alignment.
    pub opt_size: bool,
    /// `true` to keep constant pools out of `.text` and return them in
    /// [`EmittedFunctionDetails::const_pool`] for module-level `.rodata`/literal deduplication.
    pub external_const_pool: bool,
}

/// Finalized x86-64 machine code, object relocations, alignment, unwind record,
/// and optional `(ir_inst_raw, byte_offset)` debug line anchors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmittedFunction {
    pub bytes: Vec<u8>,
    pub relocs: Vec<Relocation>,
    pub align: u32,
    pub unwind: UnwindRecord,
    pub inst_offsets: Vec<(u32, u32)>,
}

/// Pending shrink-wrap DWARF CFI event recorded with marker labels before relaxation.
#[derive(Copy, Clone, Debug)]
pub(super) enum PendingSwCfiEvent {
    PushGpr { label: LabelId, reg: Gpr },
    AllocStack { label: LabelId, size: u32 },
    EnterEntryState { label: LabelId },
    LeaveEntryState { label: LabelId },
}

/// Detailed emission output including resolved machine block offsets and SEH invoke IP spans.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EmittedFunctionDetails {
    pub emitted: EmittedFunction,
    /// Resolved byte offset of each machine block `0..vcode.blocks.len()`.
    pub block_offsets: Vec<u32>,
    /// Byte offset where executable instructions end (before any trailing inline jump table / pool).
    pub code_end: u32,
    /// Resolved `(call_start, call_end, eh_state)` spans for Win64 MSVC SEH `IPtoStateMap`.
    pub invoke_spans: Vec<(u32, u32, i32)>,
    /// Externalized constant pool entries (populated when `EmitConfig::external_const_pool`).
    pub const_pool: Vec<ConstantPoolEntry>,
    /// PC-relative fixups into `const_pool`.
    pub const_pool_fixups: Vec<ExternalConstPoolFixup>,
}

/// Shared read-only emission context passed to scalar instruction emitters.
pub(super) struct EmitCtx<'a> {
    pub vcode: &'a VCode,
    pub alloc: &'a AllocOutput,
    pub frame: &'a FrameLayout,
    pub cfg: &'a EmitConfig,
    pub block_labels: &'a [LabelId],
}

/// Emits finalized machine code, relocations, and platform unwind metadata for `vcode`.
pub fn emit_function(
    vcode: &VCode,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    cfg: &EmitConfig,
) -> Result<EmittedFunction, CodegenError> {
    Ok(emit_function_detailed(vcode, alloc, frame, cfg)?.emitted)
}

/// Emits finalized machine code along with resolved block offsets and SEH invoke IP spans.
pub(crate) fn emit_function_detailed(
    vcode: &VCode,
    alloc: &AllocOutput,
    frame: &FrameLayout,
    cfg: &EmitConfig,
) -> Result<EmittedFunctionDetails, CodegenError> {
    let est_cap = vcode.insts.len().saturating_mul(6).max(32);
    let mut asm = Assembler::with_capacity(est_cap);

    let mut block_labels = Vec::with_capacity(vcode.blocks.len());
    for _ in 0..vcode.blocks.len() {
        block_labels.push(asm.create_label());
    }

    let invoke_state_map: FxHashMap<u32, i32> = vcode
        .seh_invoke_states
        .iter()
        .map(|&(inst, st)| (inst.0, st))
        .collect();
    let mut pending_invoke_spans: Vec<(LabelId, LabelId, i32)> =
        Vec::with_capacity(vcode.seh_invoke_states.len());

    let itanium_invoke_map: FxHashMap<u32, (BlockId, MBlock)> = vcode
        .itanium_invokes
        .iter()
        .map(|&(inst, uw_ir, uw_m)| (inst.0, (uw_ir, uw_m)))
        .collect();
    let mut pending_itanium_sites: Vec<(LabelId, LabelId, BlockId, MBlock)> =
        Vec::with_capacity(vcode.itanium_invokes.len());

    let mut pending_debug_labels: Vec<(u32, LabelId)> = Vec::new();
    let mut last_ir_inst: Option<u32> = None;

    let owned_frame;
    let frame = if matches!(
        vcode.variadic,
        Some(crate::vcode::VariadicPrologueInfo::SysV64 { .. })
    ) && frame.reg_save_offset.is_none()
    {
        owned_frame = frame.with_sysv_reg_save();
        &owned_frame
    } else {
        frame
    };

    let shrink_wrap = frame.shrink_wrap;
    let mut pending_sw_cfi: Vec<PendingSwCfiEvent> = Vec::new();
    let mut sw_prologue_emitted = false;

    // 1. Emit function prologue and record exact end-of-instruction offsets for unwind tables.
    //    When SysV64 shrink-wrapping is active or the function is naked, entry block 0 omits the prologue.
    let prolog_events = if shrink_wrap.is_some() || frame.is_naked {
        Vec::new()
    } else {
        emit_prologue(&mut asm, frame, cfg)?
    };

    // Naked functions emit ONLY the user's assembly: never insert patchable NOP prefixes.
    let patchable_min_prefix = if frame.is_naked {
        0
    } else {
        cfg.patchable_min_prefix
    };
    // If a non-empty prologue is shorter than `patchable_min_prefix`, pad immediately after
    // the prologue (before binding any block labels) so `Assembler::finish` never prepends
    // NOPs before offset 0 and invalidates recorded `PrologEvent` offsets.
    if !prolog_events.is_empty() && patchable_min_prefix > 0 {
        let prolog_end = asm.offset() as usize;
        if prolog_end < patchable_min_prefix {
            asm.nop_len(patchable_min_prefix - prolog_end);
        }
    }
    asm.pad_patchable_prologue(patchable_min_prefix);
    if !frame.is_naked
        && let Some(info) = vcode.variadic
    {
        variadic::emit_variadic_prologue(&mut asm, info, frame, cfg.format)?;
    }

    let ctx = EmitCtx {
        vcode,
        alloc,
        frame,
        cfg,
        block_labels: &block_labels,
    };

    // 2. Emit every basic block in RPO order, applying regalloc edits at UsePt(i) and DefPt(i).
    //    Precompute pure single-predecessor empty critical-edge `Jmp` trampolines so a preceding
    //    `Jcc` can invert and fall straight through to `bi + 2` without an extra `jmp`.
    let num_blocks = vcode.blocks.len();
    let mut empty_jmp_target: Vec<Option<MBlock>> = vec![None; num_blocks];
    let mut skip_empty_jmp = vec![false; num_blocks];
    let mut jcc_trampoline_override: Vec<Option<(MBlock, MBlock)>> = vec![None; num_blocks];
    if !frame.is_naked {
        for (bi, blk) in vcode.blocks.iter().enumerate().skip(1) {
            if blk.end == blk.start + 1
                && let MKind::Jmp { target } = vcode.insts[blk.start as usize].kind
                && target != bi as MBlock
                && alloc.edits_at(InstPoint::use_pt(Inst(blk.start))).is_empty()
                && alloc.edits_at(InstPoint::def_pt(Inst(blk.start))).is_empty()
                && shrink_wrap.is_none_or(|(r, s)| bi as MBlock != r && bi as MBlock != s)
                && !vcode.itanium_invokes.iter().any(|&(_, _, lp)| lp == bi as MBlock)
            {
                empty_jmp_target[bi] = Some(target);
            }
        }
        for (bi, &tramp_opt) in empty_jmp_target
            .iter()
            .enumerate()
            .skip(1)
            .take(num_blocks.saturating_sub(2))
        {
            let prev_bi = bi - 1;
            let fall_bi = bi + 1;
            let Some(tramp_tgt) = tramp_opt else {
                continue;
            };
            if vcode.blocks[bi].preds.as_slice() != [wz_regalloc::Block(prev_bi as u32)] {
                continue;
            }
            let last_idx = vcode.blocks[prev_bi].end.saturating_sub(1);
            if let MKind::Jcc { taken, not_taken, .. } = vcode.insts[last_idx as usize].kind
                && alloc.edits_at(InstPoint::def_pt(Inst(last_idx))).is_empty()
            {
                if not_taken == bi as MBlock && taken == fall_bi as MBlock {
                    skip_empty_jmp[bi] = true;
                    jcc_trampoline_override[prev_bi] = Some((taken, tramp_tgt));
                } else if taken == bi as MBlock && not_taken == fall_bi as MBlock {
                    skip_empty_jmp[bi] = true;
                    jcc_trampoline_override[prev_bi] = Some((tramp_tgt, not_taken));
                }
            }
        }
    }

    // Precompute pure 2-instruction `Cmp/Test + Jcc` loop headers with zero regalloc edits
    // so backward `Jmp` latches can tail-duplicate the header test (loop rotation), eliminating
    // unconditional backedge jumps in hot loops.
    type RotatableHeader = (Inst, Inst, crate::enc::Cc, MBlock, MBlock);
    let mut rotatable_header: Vec<Option<RotatableHeader>> = vec![None; num_blocks];
    // Loop rotation is SEH-safe because `pending_invoke_spans` binds labels directly around
    // emitted `Invoke` instructions and `build_ip_to_state_map` sorts resolved spans by IP;
    // rotatable headers contain only `Cmp/Test + Jcc` and never emit invoke spans.
    if shrink_wrap.is_none() && !frame.is_naked {
        for (bi, blk) in vcode.blocks.iter().enumerate().skip(1) {
            if blk.end == blk.start + 2
                && !skip_empty_jmp[bi]
                && !vcode.itanium_invokes.iter().any(|&(_, _, lp)| lp == bi as MBlock)
            {
                let i0 = Inst(blk.start);
                let i1 = Inst(blk.start + 1);
                let is_pure_cmp = matches!(
                    vcode.insts[i0.index()].kind,
                    MKind::Cmp { .. } | MKind::Test { .. } | MKind::Bt { .. }
                );
                let eff_jcc = match vcode.insts[i1.index()].kind {
                    MKind::Jcc {
                        cc,
                        taken,
                        not_taken,
                    } => {
                        let (eff_taken, eff_not_taken) =
                            jcc_trampoline_override[bi].unwrap_or((taken, not_taken));
                        if eff_taken != bi as MBlock
                            && eff_not_taken != bi as MBlock
                            && !skip_empty_jmp[eff_taken as usize]
                            && !skip_empty_jmp[eff_not_taken as usize]
                        {
                            Some((cc, eff_taken, eff_not_taken))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if is_pure_cmp
                    && let Some((cc, eff_taken, eff_not_taken)) = eff_jcc
                    && alloc.edits_at(InstPoint::use_pt(i0)).is_empty()
                    && alloc.edits_at(InstPoint::def_pt(i0)).is_empty()
                    && alloc.edits_at(InstPoint::use_pt(i1)).is_empty()
                    && alloc.edits_at(InstPoint::def_pt(i1)).is_empty()
                {
                    rotatable_header[bi] = Some((i0, i1, cc, eff_taken, eff_not_taken));
                }
            }
        }
    }

    // Transitive empty-`Jmp` target resolver (bounded to guard against cycles).
    let resolve_empty_jmp = |mut tgt: MBlock| -> MBlock {
        for _ in 0..8 {
            if let Some(next) = empty_jmp_target[tgt as usize]
                && next != tgt
            {
                tgt = next;
            } else {
                break;
            }
        }
        tgt
    };

    // Precompute emit-time hot-latch promotion for inner loop diamonds `(B, T1..Tk, L)`:
    // when `B` branches between a single-entry side chain `T1..Tk` (`1 <= k <= 3`, ending in
    // `Jmp(L)`) and a tiny 2-instruction pure latch `L` (e.g. `lea ptr+8; jmp hdr` with a
    // rotatable loop header `hdr`), emit `L` immediately after `B` so the skip path falls
    // straight through to the latch with one branch instead of two, and tail-duplicate `L` +
    // rotated `hdr` at the end of `Tk`. Blocks `T2..Tk` may also have external (e.g. cold grow)
    // predecessors outside `[bi..=l_bi]` because `T1..Tk` keep their labels and relative order.
    let mut emit_order: Vec<usize> = (0..num_blocks).collect();
    let mut tail_dup_latch: Vec<Option<(Inst, MBlock)>> = vec![None; num_blocks];
    let mut jcc_promoted_override: Vec<Option<(MBlock, MBlock)>> = vec![None; num_blocks];
    // Hot-latch promotion is SEH-safe: block 0 never moves, `L` contains only pure ALU/LEA +
    // `Jmp`, and any `Invoke` spans in other blocks carry self-contained label pairs sorted by IP.
    if shrink_wrap.is_none() && !frame.is_naked && num_blocks >= 3 {
        let mut bi = 0usize;
        while bi + 2 < num_blocks {
            let b_blk = &vcode.blocks[bi];
            if skip_empty_jmp[bi] || b_blk.end == b_blk.start || b_blk.loop_depth == 0 {
                bi += 1;
                continue;
            }
            let b_term = Inst(b_blk.end - 1);
            let b_jcc = match vcode.insts[b_term.index()].kind {
                MKind::Jcc {
                    taken, not_taken, ..
                } if alloc.edits_at(InstPoint::def_pt(b_term)).is_empty() => {
                    let (ea, eb) = jcc_trampoline_override[bi].unwrap_or((taken, not_taken));
                    Some((ea as usize, eb as usize))
                }
                _ => None,
            };
            let Some((t_a, t_b)) = b_jcc else {
                bi += 1;
                continue;
            };
            let first_t = if jcc_trampoline_override[bi].is_some() {
                bi + 2
            } else {
                bi + 1
            };
            let raw_l = if t_a == first_t {
                t_b
            } else if t_b == first_t {
                t_a
            } else {
                bi += 1;
                continue;
            };
            let l_bi = empty_jmp_target[raw_l].map_or(raw_l, |t| t as usize);
            if l_bi <= first_t || l_bi > first_t + 5 || l_bi >= num_blocks {
                bi += 1;
                continue;
            }
            let chain_ok = (first_t..l_bi).all(|t| {
                let tb = &vcode.blocks[t];
                let expected_pred = if t == first_t { bi } else { t - 1 };
                if skip_empty_jmp[t] {
                    // A skipped empty critical-edge trampoline strictly inside `T1..Tk`
                    // (consumed by `jcc_trampoline_override[t - 1]`) emits zero bytes and
                    // keeps `[T1..Tk]` contiguous when rotated as a unit.
                    return t > first_t && t + 1 < l_bi && jcc_trampoline_override[t - 1].is_some();
                }
                let preds_ok = if t == first_t {
                    tb.preds.as_slice() == [wz_regalloc::Block(expected_pred as u32)]
                } else {
                    let prev_real = if skip_empty_jmp[t - 1] { t - 2 } else { t - 1 };
                    tb.preds.iter().any(|&p| {
                        let pi = p.index();
                        pi == expected_pred || pi == prev_real
                    }) && tb.preds.iter().all(|&p| {
                        let pi = p.index();
                        pi == expected_pred || pi == prev_real || pi < bi || pi > l_bi
                    })
                };
                !vcode.itanium_invokes.iter().any(|&(_, _, lp)| lp == t as MBlock)
                    && tb.end > tb.start
                    && preds_ok
                    && if t + 1 < l_bi {
                        let next_t = if t + 2 < l_bi && skip_empty_jmp[t + 1] {
                            t + 2
                        } else {
                            t + 1
                        };
                        let term = Inst(tb.end - 1);
                        match vcode.insts[term.index()].kind {
                            MKind::Jmp { target } => {
                                jcc_trampoline_override[t].is_none() && target as usize == next_t
                            }
                            MKind::Jcc {
                                taken, not_taken, ..
                            } => {
                                let (eff_t, eff_nt) =
                                    jcc_trampoline_override[t].unwrap_or((taken, not_taken));
                                let (ta, tb_idx) = (eff_t as usize, eff_nt as usize);
                                (ta == next_t && (tb_idx < bi || tb_idx > l_bi))
                                    || (tb_idx == next_t && (ta < bi || ta > l_bi))
                            }
                            _ => false,
                        }
                    } else {
                        let term = Inst(tb.end - 1);
                        jcc_trampoline_override[t].is_none()
                            && matches!(
                                vcode.insts[term.index()].kind,
                                MKind::Jmp { target } if target as usize == l_bi
                            )
                            && alloc.edits_at(InstPoint::def_pt(term)).is_empty()
                    }
            });
            let l_blk = &vcode.blocks[l_bi];
            let l_ok = chain_ok
                && !skip_empty_jmp[l_bi]
                && jcc_trampoline_override[l_bi].is_none()
                && !vcode
                    .itanium_invokes
                    .iter()
                    .any(|&(_, _, lp)| lp == l_bi as MBlock)
                && l_blk.end == l_blk.start + 2
                && l_blk.loop_depth == b_blk.loop_depth;
            if l_ok {
                let l_i0 = Inst(l_blk.start);
                let l_i1 = Inst(l_blk.start + 1);
                let l_pure_inc = matches!(
                    vcode.insts[l_i0.index()].kind,
                    MKind::LeaMem { .. } | MKind::AluRI { .. } | MKind::AluRR { .. }
                );
                let l_rot_hdr = match vcode.insts[l_i1.index()].kind {
                    MKind::Jmp { target }
                        if (target as usize) < bi
                            && rotatable_header[target as usize].is_some() =>
                    {
                        Some(target)
                    }
                    _ => None,
                };
                if l_pure_inc
                    && let Some(hdr) = l_rot_hdr
                    && alloc.edits_at(InstPoint::use_pt(l_i0)).is_empty()
                    && alloc.edits_at(InstPoint::def_pt(l_i0)).is_empty()
                    && alloc.edits_at(InstPoint::use_pt(l_i1)).is_empty()
                    && alloc.edits_at(InstPoint::def_pt(l_i1)).is_empty()
                {
                    emit_order[first_t..=l_bi].rotate_right(1);
                    tail_dup_latch[l_bi - 1] = Some((l_i0, hdr));
                    if l_bi != raw_l {
                        let new_a = if t_a == raw_l { l_bi } else { t_a } as MBlock;
                        let new_b = if t_b == raw_l { l_bi } else { t_b } as MBlock;
                        jcc_promoted_override[bi] = Some((new_a, new_b));
                    }
                    bi = l_bi + 1;
                    continue;
                }
            }
            bi += 1;
        }

        // General Latch-at-Top rotation for rotated innermost diamond loops `[H, ..., L]`:
        // when `L` has >= 2 in-loop predecessors (a skip/guard branch inside the loop jumps
        // directly to `L`) and terminates in `Jcc` back to `H` vs loop exit, rotating `L`
        // immediately before `H` (`[L, H, ...]`) makes `L` fall through into `H` so both
        // skip and body paths execute at most 1 taken branch per iteration (zero code bloat).
        let mut h_pos = 1usize;
        while h_pos + 2 < emit_order.len() {
            let h = emit_order[h_pos];
            let h_blk = &vcode.blocks[h];
            let prev_bi = emit_order[h_pos - 1];
            if skip_empty_jmp[h]
                || h_blk.cold
                || h_blk.loop_depth == 0
                || vcode.blocks[prev_bi].loop_depth >= h_blk.loop_depth
                || skip_empty_jmp[prev_bi]
                || jcc_trampoline_override[prev_bi].is_some()
            {
                h_pos += 1;
                continue;
            }
            let h_depth = h_blk.loop_depth;
            let mut end_pos = h_pos;
            while end_pos + 1 < emit_order.len() {
                let nb = emit_order[end_pos + 1];
                let nblk = &vcode.blocks[nb];
                if nblk.cold || nblk.loop_depth < h_depth {
                    break;
                }
                end_pos += 1;
            }
            // If the loop's critical-edge backedge trampoline `T_back` sits right after
            // latch `L` as a skipped empty `Jmp(H)` (`jcc_trampoline_override[L].is_some()`),
            // rotate `[L, T_back]` together to `h_pos` so `L` still falls through past the
            // zero-byte `T_back` straight into `H`. Otherwise peel any trailing non-skipped
            // empty `Jmp` blocks so `l_pos` names the real `Jcc` latch.
            let (l_pos, rot_len) = if end_pos >= h_pos + 3
                && skip_empty_jmp[emit_order[end_pos]]
                && jcc_trampoline_override[emit_order[end_pos - 1]].is_some()
            {
                (end_pos - 1, 2usize)
            } else {
                let mut lp = end_pos;
                while lp > h_pos + 1
                    && empty_jmp_target[emit_order[lp]].is_some()
                    && !skip_empty_jmp[emit_order[lp]]
                {
                    lp -= 1;
                }
                (lp, 1usize)
            };
            if l_pos < h_pos + 2 {
                h_pos += 1;
                continue;
            }
            let rot_end = l_pos + rot_len - 1;
            let l = emit_order[l_pos];
            let l_blk = &vcode.blocks[l];
            let last_body = emit_order[l_pos - 1];
            let span_clean = l_blk.loop_depth == h_depth
                && l_blk.end > l_blk.start
                && !skip_empty_jmp[l]
                && (rot_len == 2 || jcc_trampoline_override[l].is_none())
                && !skip_empty_jmp[last_body]
                && jcc_trampoline_override[last_body].is_none()
                && (rot_end + 1 >= emit_order.len() || !skip_empty_jmp[emit_order[rot_end + 1]])
                && (h_pos..=rot_end).all(|p| {
                    let b = emit_order[p];
                    tail_dup_latch[b].is_none()
                        && !vcode.itanium_invokes.iter().any(|&(_, _, lp)| lp == b as MBlock)
                })
                && (l_blk.start..l_blk.end).all(|idx| !invoke_state_map.contains_key(&idx));
            if span_clean {
                let l_term = Inst(l_blk.end - 1);
                let l_is_backedge_jcc = alloc.edits_at(InstPoint::def_pt(l_term)).is_empty()
                    && match vcode.insts[l_term.index()].kind {
                        MKind::Jcc { taken, not_taken, .. } => {
                            let (bt, bnt) = jcc_trampoline_override[l].unwrap_or((taken, not_taken));
                            let rt = resolve_empty_jmp(bt);
                            let rnt = resolve_empty_jmp(bnt);
                            let t_in = (h_pos..=end_pos).any(|p| emit_order[p] == rt as usize);
                            let nt_in = (h_pos..=end_pos).any(|p| emit_order[p] == rnt as usize);
                            (rt == h as MBlock && !nt_in) || (rnt == h as MBlock && !t_in)
                        }
                        _ => false,
                    };
                let in_loop_preds_of_l = (h_pos..l_pos)
                    .filter(|&pos| {
                        let b = emit_order[pos];
                        if skip_empty_jmp[b] {
                            return false;
                        }
                        let blk = &vcode.blocks[b];
                        if blk.end == blk.start {
                            return false;
                        }
                        match vcode.insts[(blk.end - 1) as usize].kind {
                            MKind::Jmp { target } => resolve_empty_jmp(target) as usize == l,
                            MKind::Jcc { taken, not_taken, .. } => {
                                let (bt, bnt) =
                                    jcc_trampoline_override[b].unwrap_or((taken, not_taken));
                                resolve_empty_jmp(bt) as usize == l
                                    || resolve_empty_jmp(bnt) as usize == l
                            }
                            MKind::JccPair { taken, not_taken, .. } => {
                                resolve_empty_jmp(taken) as usize == l
                                    || resolve_empty_jmp(not_taken) as usize == l
                            }
                            _ => false,
                        }
                    })
                    .count();
                if l_is_backedge_jcc && in_loop_preds_of_l >= 2 {
                    emit_order[h_pos..=rot_end].rotate_right(rot_len);
                    h_pos += rot_len + 1;
                    continue;
                }
            }
            h_pos += 1;
        }
    }

    if cfg.format == ObjectFormat::Coff
        && let Some((ret_bb, slow_bb)) = shrink_wrap
    {
        emit_order.retain(|&b| b != 0 && b != ret_bb as usize && b != slow_bb as usize);
        emit_order.splice(0..0, [0, ret_bb as usize, slow_bb as usize]);
    }
    let mut emit_pos_of = vec![0usize; num_blocks];
    for (pos, &bi) in emit_order.iter().enumerate() { emit_pos_of[bi] = pos; }
    let need_tracker = vcode.lea_remat.iter().any(Option::is_some) || !alloc.spill_slots.slots.is_empty();
    let mut lea_tracker = need_tracker.then(|| LeaRematTracker::new(&alloc.spill_slots));
    let mut active_flags: Option<remat::ActiveFlags> = None;

    for (emit_pos, &bi) in emit_order.iter().enumerate() {
        let blk = &vcode.blocks[bi];
        let mb = bi as MBlock;
        let align_loop_hdr = !cfg.opt_size
            && !frame.is_naked
            && shrink_wrap.is_none()
            && !skip_empty_jmp[bi]
            && !blk.cold
            && blk.loop_depth >= 1
            && emit_pos > 0
            && {
                let prev_blk = &vcode.blocks[emit_order[emit_pos - 1]];
                let prev_no_fallthrough = prev_blk.end > prev_blk.start
                    && match vcode.insts[(prev_blk.end - 1) as usize].kind {
                        MKind::Jmp { target } => resolve_empty_jmp(target) != mb,
                        MKind::Ret
                        | MKind::TailCallDirect { .. }
                        | MKind::TailCallIndirect { .. }
                        | MKind::Trap { .. }
                        | MKind::Ud2
                        | MKind::SwitchJumpTable(_)
                        | MKind::Switch128(_) => true,
                        _ => false,
                    };
                prev_blk.loop_depth < blk.loop_depth
                    && (prev_blk.loop_depth == 0 || prev_no_fallthrough)
            };
        if align_loop_hdr {
            asm.bind_aligned_label(block_labels[bi], 16);
        } else {
            asm.bind_label(block_labels[bi]);
        }
        if skip_empty_jmp[bi] {
            active_flags = None;
            continue;
        }
        remat::filter_active_flags_at_block_entry(&mut active_flags, vcode, &emit_order, emit_pos, bi, &skip_empty_jmp, &jcc_trampoline_override, &jcc_promoted_override, shrink_wrap.is_some());
        if let Some(tr) = lea_tracker.as_mut() {
            // Reset conservatively at block start: only assume entry_locs (guaranteed across all
            // predecessors) once EdgeIn has finished, and never assume live GPRs during EdgeIn.
            tr.clear();
        }

        if let Some((_, slow_bb)) = shrink_wrap
            && mb == slow_bb
        {
            for &gpr in &frame.saved_gprs {
                asm.push(gpr);
                let lbl = asm.create_marker_label();
                asm.bind_label(lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::PushGpr { label: lbl, reg: gpr });
            }
            if frame.stack_alloc > 0 {
                emit_rsp_adjust(&mut asm, EncAluOp::Sub, frame.stack_alloc)?;
                let lbl = asm.create_marker_label();
                asm.bind_label(lbl);
                pending_sw_cfi.push(PendingSwCfiEvent::AllocStack {
                    label: lbl,
                    size: frame.stack_alloc,
                });
            }
            sw_prologue_emitted = true;
        }

        let is_fast_ret_block = shrink_wrap.is_some_and(|(ret_bb, _)| mb == ret_bb);
        if is_fast_ret_block && sw_prologue_emitted {
            let lbl = asm.create_marker_label();
            asm.bind_label(lbl);
            pending_sw_cfi.push(PendingSwCfiEvent::EnterEntryState { label: lbl });
        }

        let next_block = if jcc_trampoline_override[bi].is_some() {
            emit_order.get(emit_pos + 2).map(|&b| b as MBlock)
        } else {
            emit_order.get(emit_pos + 1).map(|&b| b as MBlock)
        };

        let mut edit_cursor = alloc.edit_cursor_at(InstPoint::use_pt(Inst(blk.start)));
        for inst_idx in blk.start..blk.end {
            let inst_id = Inst(inst_idx);
            let use_edits = alloc.edits_from(&mut edit_cursor, InstPoint::use_pt(inst_id));
            if !use_edits.is_empty() { active_flags = None; }
            let fused_use_lea = if inst_idx + 1 < blk.end && !frame.is_naked {
                remat::match_fused_use_move_lea(vcode, alloc, inst_idx, blk.end, use_edits, inst_idx == blk.start)
            } else {
                None
            };
            let skip_edit = fused_use_lea.map(|(idx, _, _, _)| idx);
            let use_eflags_dead = use_edits.len() > usize::from(skip_edit.is_some())
                && remat::eflags_dead_from(vcode, inst_idx, blk.end);
            if inst_idx == blk.start {
                if let Some(tr) = lea_tracker.as_mut() {
                    let mut split_at = 0usize;
                    while split_at < use_edits.len()
                        && use_edits[split_at].phase() == wz_regalloc::EditPhase::EdgeIn
                    {
                        split_at += 1;
                    }
                    if split_at > 0 {
                        emit_edits(&mut asm, vcode, &use_edits[..split_at], frame, cfg, None, use_eflags_dead)?;
                    }
                    tr.reset_from_entry(alloc, wz_regalloc::Block(bi as u32));
                    remat::emit_edits_skip(&mut asm, vcode, &use_edits[split_at..], skip_edit.map(|k| k - split_at), frame, cfg, Some(tr), use_eflags_dead)?;
                } else {
                    remat::emit_edits_skip(&mut asm, vcode, use_edits, skip_edit, frame, cfg, None, use_eflags_dead)?;
                }
            } else {
                remat::emit_edits_skip(&mut asm, vcode, use_edits, skip_edit, frame, cfg, lea_tracker.as_mut(), use_eflags_dead)?;
            }

            let minst = &vcode.insts[inst_idx as usize];
            let suppress_naked_term = frame.is_naked
                && matches!(
                    minst.kind,
                    MKind::Ret
                        | MKind::Ud2
                        | MKind::Trap {
                            code: TrapCode::Unreachable
                        }
                );
            if cfg.emit_debug
                && !suppress_naked_term
                && let Some(ir_raw) = minst.ir_inst
                && last_ir_inst != Some(ir_raw)
                && !matches!(minst.kind, MKind::Nop | MKind::FixedDefs | MKind::FixedUses)
            {
                let lbl = asm.create_marker_label();
                asm.bind_label(lbl);
                pending_debug_labels.push((ir_raw, lbl));
                last_ir_inst = Some(ir_raw);
            }

            let effective_kind;
            let can_thread = inst_idx + 1 == blk.end
                && !is_fast_ret_block
                && shrink_wrap.is_none()
                && alloc
                    .peek_edits_from(&mut edit_cursor, InstPoint::def_pt(inst_id))
                    .is_empty();
            let kind_ref = if inst_idx + 1 == blk.end {
                match minst.kind {
                    MKind::Jcc {
                        cc,
                        taken,
                        not_taken,
                    } => {
                        let ov = jcc_promoted_override[bi].or(jcc_trampoline_override[bi]);
                        let (base_t, base_nt) = ov.unwrap_or((taken, not_taken));
                        if can_thread {
                            let res_t = resolve_empty_jmp(base_t);
                            let res_nt = resolve_empty_jmp(base_nt);
                            effective_kind = if res_t == res_nt {
                                MKind::Jmp { target: res_t }
                            } else {
                                // Never break a real fallthrough target into an out-of-line jump,
                                // EXCEPT when the fallthrough is itself an empty `jmp` block to a
                                // hot target while the other branch is cold (inverting eliminates
                                // an unconditional `jmp` on the hot backedge).
                                let flip_cold_t = res_nt != base_nt
                                    && vcode.blocks[res_t as usize].cold
                                    && !vcode.blocks[res_nt as usize].cold;
                                let flip_cold_nt = res_t != base_t
                                    && vcode.blocks[res_nt as usize].cold
                                    && !vcode.blocks[res_t as usize].cold;
                                let eff_t = if Some(base_t) == next_block && !flip_cold_nt {
                                    base_t
                                } else {
                                    res_t
                                };
                                let eff_nt = if Some(base_nt) == next_block && !flip_cold_t {
                                    base_nt
                                } else {
                                    res_nt
                                };
                                MKind::Jcc { cc, taken: eff_t, not_taken: eff_nt }
                            };
                            &effective_kind
                        } else if let Some((eff_taken, eff_not_taken)) = ov {
                            effective_kind = MKind::Jcc { cc, taken: eff_taken, not_taken: eff_not_taken };
                            &effective_kind
                        } else {
                            &minst.kind
                        }
                    }
                    MKind::JccPair { cc1, cc2, is_and, taken, not_taken } if can_thread => {
                        let res_t = resolve_empty_jmp(taken);
                        let res_nt = resolve_empty_jmp(not_taken);
                        effective_kind = if res_t == res_nt {
                            MKind::Jmp { target: res_t }
                        } else {
                            let eff_t = if Some(taken) == next_block { taken } else { res_t };
                            let eff_nt = if Some(not_taken) == next_block { not_taken } else { res_nt };
                            MKind::JccPair { cc1, cc2, is_and, taken: eff_t, not_taken: eff_nt }
                        };
                        &effective_kind
                    }
                    MKind::Jmp { target } if can_thread => {
                        let eff_t = resolve_empty_jmp(target);
                        if Some(target) != next_block && eff_t != target {
                            effective_kind = MKind::Jmp { target: eff_t };
                            &effective_kind
                        } else {
                            &minst.kind
                        }
                    }
                    _ => &minst.kind,
                }
            } else {
                &minst.kind
            };

            let mut skipped_dead_mov = false;
            if inst_idx + 1 == blk.end
                && !is_fast_ret_block
                && shrink_wrap.is_none()
                && alloc
                    .peek_edits_from(&mut edit_cursor, InstPoint::def_pt(inst_id))
                    .is_empty()
                && let Some((latch_inc, hdr_target)) = tail_dup_latch[bi]
                && let Some((hdr_cmp, hdr_jcc, cc, taken, not_taken)) =
                    rotatable_header[hdr_target as usize]
            {
                let rotated_jcc = if Some(taken) != next_block
                    && Some(not_taken) != next_block
                    && (not_taken as usize) <= bi
                    && (taken as usize) > bi
                {
                    MKind::Jcc {
                        cc: cc.invert(),
                        taken: not_taken,
                        not_taken: taken,
                    }
                } else {
                    MKind::Jcc {
                        cc,
                        taken,
                        not_taken,
                    }
                };
                scalar::emit_scalar_inst(
                    &mut asm,
                    &ctx,
                    latch_inc,
                    &vcode.insts[latch_inc.index()].kind,
                    next_block,
                    None,
                    &mut pending_invoke_spans,
                    None,
                    &mut pending_itanium_sites,
                    false,
                    false,
                    &mut pending_sw_cfi,
                )?;
                scalar::emit_scalar_inst(
                    &mut asm,
                    &ctx,
                    hdr_cmp,
                    &vcode.insts[hdr_cmp.index()].kind,
                    next_block,
                    None,
                    &mut pending_invoke_spans,
                    None,
                    &mut pending_itanium_sites,
                    false,
                    false,
                    &mut pending_sw_cfi,
                )?;
                scalar::emit_scalar_inst(
                    &mut asm,
                    &ctx,
                    hdr_jcc,
                    &rotated_jcc,
                    next_block,
                    None,
                    &mut pending_invoke_spans,
                    None,
                    &mut pending_itanium_sites,
                    false,
                    false,
                    &mut pending_sw_cfi,
                )?;
            } else if inst_idx + 1 == blk.end
                && !is_fast_ret_block
                && shrink_wrap.is_none()
                && alloc
                    .peek_edits_from(&mut edit_cursor, InstPoint::def_pt(inst_id))
                    .is_empty()
                && let MKind::Jmp { target } = *kind_ref
                && (target as usize) < bi
                && let Some((hdr_cmp, hdr_jcc, cc, taken, not_taken)) =
                    rotatable_header[target as usize]
            {
                // When neither target of the rotated header Jcc is `next_block`, prefer putting
                // the backward loop-body edge on the conditional jump so the hot backedge executes
                // a single `jcc` instead of `jcc exit; jmp body`.
                let (r_cc, r_taken, r_not_taken) = if Some(taken) != next_block
                    && Some(not_taken) != next_block
                    && emit_pos_of[not_taken as usize] <= emit_pos
                    && emit_pos_of[taken as usize] > emit_pos
                {
                    (cc.invert(), not_taken, taken)
                } else {
                    (cc, taken, not_taken)
                };
                scalar::emit_scalar_inst(
                    &mut asm,
                    &ctx,
                    hdr_cmp,
                    &vcode.insts[hdr_cmp.index()].kind,
                    next_block,
                    None,
                    &mut pending_invoke_spans,
                    None,
                    &mut pending_itanium_sites,
                    false,
                    false,
                    &mut pending_sw_cfi,
                )?;
                // If this rotated inner-loop exit (`r_not_taken`) is not `next_block` (e.g. a
                // promoted latch emitted before its side chain) and `r_not_taken` is an empty
                // jump to an enclosing rotatable loop header, inline that outer header test right
                // after `jcc r_taken` so inner-loop exit also executes zero unconditional `jmp`s.
                if Some(r_taken) != next_block
                    && Some(r_not_taken) != next_block
                    && let Some(outer_hdr) = empty_jmp_target[r_not_taken as usize]
                    && outer_hdr != target
                    && emit_pos_of[outer_hdr as usize] < emit_pos
                    && let Some((o_cmp, o_jcc, o_cc, o_taken, o_not_taken)) =
                        rotatable_header[outer_hdr as usize]
                {
                    asm.jcc_label(r_cc, block_labels[r_taken as usize]);
                    let o_rot_jcc = if Some(o_taken) != next_block
                        && Some(o_not_taken) != next_block
                        && emit_pos_of[o_not_taken as usize] <= emit_pos
                        && emit_pos_of[o_taken as usize] > emit_pos
                    {
                        MKind::Jcc {
                            cc: o_cc.invert(),
                            taken: o_not_taken,
                            not_taken: o_taken,
                        }
                    } else {
                        MKind::Jcc {
                            cc: o_cc,
                            taken: o_taken,
                            not_taken: o_not_taken,
                        }
                    };
                    scalar::emit_scalar_inst(
                        &mut asm,
                        &ctx,
                        o_cmp,
                        &vcode.insts[o_cmp.index()].kind,
                        next_block,
                        None,
                        &mut pending_invoke_spans,
                        None,
                        &mut pending_itanium_sites,
                        false,
                        false,
                        &mut pending_sw_cfi,
                    )?;
                    scalar::emit_scalar_inst(
                        &mut asm,
                        &ctx,
                        o_jcc,
                        &o_rot_jcc,
                        next_block,
                        None,
                        &mut pending_invoke_spans,
                        None,
                        &mut pending_itanium_sites,
                        false,
                        false,
                        &mut pending_sw_cfi,
                    )?;
                } else {
                    let rotated_jcc = MKind::Jcc {
                        cc: r_cc,
                        taken: r_taken,
                        not_taken: r_not_taken,
                    };
                    scalar::emit_scalar_inst(
                        &mut asm,
                        &ctx,
                        hdr_jcc,
                        &rotated_jcc,
                        next_block,
                        None,
                        &mut pending_invoke_spans,
                        None,
                        &mut pending_itanium_sites,
                        false,
                        false,
                        &mut pending_sw_cfi,
                    )?;
                }
                active_flags = None;
            } else if suppress_naked_term {
                active_flags = None;
            } else if (matches!(kind_ref, MKind::MovImm { .. } | MKind::ScalarFpConst { .. } | MKind::VecConst { .. } | MKind::LeaSlot { .. } | MKind::LeaMem { .. } | MKind::LeaSym { .. } | MKind::LeaRip { .. })
                && remat::is_dead_pure_const_in_block(vcode, alloc, bi, inst_idx, blk.end))
                || (matches!(kind_ref, MKind::Cmp { .. })
                    && remat::check_and_update_active_flags(&mut active_flags, vcode, alloc, inst_id, kind_ref, false))
            {
                skipped_dead_mov = true;
            } else if matches!(kind_ref, MKind::MovImm { imm: 0, .. })
                && remat::eflags_dead_from(vcode, inst_idx + 1, blk.end)
            {
                let dst = gpr_from_preg(reg_of(alloc, inst_id, 0)?)?;
                asm.alu_rr(EncAluOp::Xor, GprSize::B32, dst, dst)?;
                active_flags = None;
            } else if let Some((_, lea_sz, lea_dst, lea_mem)) = fused_use_lea {
                asm.lea(lea_sz, lea_dst, lea_mem)?;
                active_flags = None;
            } else if remat::try_emit_alu_ri_as_lea(&mut asm, vcode, alloc, inst_idx, blk.end, kind_ref)? {
                active_flags = None;
            } else if !simd::emit_simd_inst(&mut asm, inst_id, kind_ref, alloc, frame, cfg)? {
                let forwarded_jmp;
                let naked_asm;
                let emit_kind = if frame.is_naked
                    && let MKind::InlineAsm(data) = kind_ref
                    && data.noreturn
                {
                    let mut patched = data.clone();
                    patched.noreturn = false;
                    naked_asm = MKind::InlineAsm(patched);
                    &naked_asm
                } else if inst_idx + 1 == blk.end
                    && let MKind::Jmp { target } = *kind_ref
                {
                    let resolved = resolve_empty_jmp(target);
                    if resolved != target {
                        forwarded_jmp = MKind::Jmp { target: resolved };
                        &forwarded_jmp
                    } else {
                        kind_ref
                    }
                } else {
                    kind_ref
                };
                let invoke_state = invoke_state_map.get(&inst_idx).copied();
                let itanium_invoke = itanium_invoke_map.get(&inst_idx).copied();
                scalar::emit_scalar_inst(
                    &mut asm,
                    &ctx,
                    inst_id,
                    emit_kind,
                    next_block,
                    invoke_state,
                    &mut pending_invoke_spans,
                    itanium_invoke,
                    &mut pending_itanium_sites,
                    is_fast_ret_block,
                    shrink_wrap.is_some() && !is_fast_ret_block,
                    &mut pending_sw_cfi,
                )?;
            }

            if !skipped_dead_mov {
                if !matches!(kind_ref, MKind::Cmp { .. }) {
                    remat::check_and_update_active_flags(&mut active_flags, vcode, alloc, inst_id, kind_ref, false);
                }
                if let Some(tr) = lea_tracker.as_mut() { tr.apply_inst(vcode, alloc, inst_id); }
            }
            let def_edits = alloc.edits_from(&mut edit_cursor, InstPoint::def_pt(inst_id));
            if !def_edits.is_empty() { active_flags = None; }
            let def_eflags_dead = !def_edits.is_empty() && remat::eflags_dead_from(vcode, inst_idx + 1, blk.end);
            emit_edits(&mut asm, vcode, def_edits, frame, cfg, lea_tracker.as_mut(), def_eflags_dead)?;
        }

        if is_fast_ret_block && sw_prologue_emitted {
            let lbl = asm.create_marker_label();
            asm.bind_label(lbl);
            pending_sw_cfi.push(PendingSwCfiEvent::LeaveEntryState { label: lbl });
        }
    }

    // 3. Finalize branch relaxation, constant pool, jump tables, and symbol relocations.
    let (assembled, const_pool, const_pool_fixups) = if cfg.external_const_pool {
        let split = asm.finish_split(cfg.format, cfg.opt_size)?;
        (split.code, split.const_pool, split.const_pool_fixups)
    } else {
        let mut code = asm.finish(cfg.format)?;
        if cfg.opt_size && code.align <= 16 {
            code.align = 1;
        }
        (code, Vec::new(), Vec::new())
    };

    let block_offsets: Vec<u32> = block_labels
        .iter()
        .map(|l| assembled.label_offsets[l.0 as usize])
        .collect();
    let invoke_spans: Vec<(u32, u32, i32)> = pending_invoke_spans
        .into_iter()
        .map(|(s, e, st)| {
            (
                assembled.label_offsets[s.0 as usize],
                assembled.label_offsets[e.0 as usize],
                st,
            )
        })
        .collect();
    let inst_offsets: Vec<(u32, u32)> = pending_debug_labels
        .into_iter()
        .map(|(ir_raw, lbl)| (ir_raw, assembled.label_offsets[lbl.0 as usize]))
        .collect();

    // 4. Construct platform-specific unwind record (+ Itanium LSDA if invokes exist).
    let sw_events: Vec<ShrinkWrapCfiEvent> = if shrink_wrap.is_some() {
        pending_sw_cfi.into_iter().map(|ev| match ev {
            PendingSwCfiEvent::PushGpr { label, reg } => ShrinkWrapCfiEvent::PushGpr { offset: assembled.label_offsets[label.0 as usize], reg },
            PendingSwCfiEvent::AllocStack { label, size } => ShrinkWrapCfiEvent::AllocStack { offset: assembled.label_offsets[label.0 as usize], size },
            PendingSwCfiEvent::EnterEntryState { label } => ShrinkWrapCfiEvent::EnterEntryState { offset: assembled.label_offsets[label.0 as usize] },
            PendingSwCfiEvent::LeaveEntryState { label } => ShrinkWrapCfiEvent::LeaveEntryState { offset: assembled.label_offsets[label.0 as usize] },
        }).collect()
    } else { Vec::new() };
    let mut unwind = match cfg.format {
        ObjectFormat::Coff => match shrink_wrap {
            Some((_, slow_bb)) => crate::unwind::build_win64_unwind_shrink_wrapped(frame, block_offsets[slow_bb as usize], &sw_events),
            None => build_win64_unwind(frame, &prolog_events),
        },
        ObjectFormat::Elf | ObjectFormat::MachO => {
            if shrink_wrap.is_some() {
                build_dwarf_cfi_shrink_wrapped(&frame.saved_gprs, &sw_events)
            } else {
                build_dwarf_cfi_unwind(&prolog_events)
            }
        }
        ObjectFormat::Wasm => {
            return Err(CodegenError::new(
                "wz-x86_64: unsupported Wasm object format".to_owned(),
            ));
        }
    };

    if matches!(
        cfg.format,
        ObjectFormat::Elf | ObjectFormat::MachO | ObjectFormat::Coff
    ) && !pending_itanium_sites.is_empty()
        && let Some(pers_sym) = vcode.itanium_personality
    {
        let lsda = build_itanium_lsda_from_sites(
            &pending_itanium_sites,
            &vcode.itanium_landing_pads,
            &assembled.label_offsets,
            &block_labels,
            assembled.bytes.len() as u32,
        );
        attach_itanium_eh(&mut unwind, ObjSymbolId(pers_sym.0), lsda);
    }

    Ok(EmittedFunctionDetails {
        emitted: EmittedFunction {
            bytes: assembled.bytes,
            relocs: assembled.relocs,
            align: assembled.align,
            unwind,
            inst_offsets,
        },
        block_offsets,
        code_end: assembled.code_end,
        invoke_spans,
        const_pool,
        const_pool_fixups,
    })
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

fn intern_lsda_type(
    type_table: &mut Vec<Option<ObjSymbolId>>,
    entry: Option<ObjSymbolId>,
) -> i32 {
    if let Some(pos) = type_table.iter().position(|e| *e == entry) {
        return (pos + 1) as i32;
    }
    type_table.push(entry);
    type_table.len() as i32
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

fn intern_lsda_filter(
    filter_table: &mut Vec<u8>,
    type_table: &mut Vec<Option<ObjSymbolId>>,
    syms: &[crate::SymRef],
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

fn build_itanium_lsda_from_sites(
    sites: &[(LabelId, LabelId, BlockId, MBlock)],
    landing_pads: &[(BlockId, ItaniumLpDesc)],
    label_offsets: &[u32],
    block_labels: &[LabelId],
    code_len: u32,
) -> ItaniumLsda {
    let lp_map: FxHashMap<BlockId, &ItaniumLpDesc> = landing_pads
        .iter()
        .map(|(bb, desc)| (*bb, desc))
        .collect();
    let mut type_table: Vec<Option<ObjSymbolId>> = Vec::new();
    let mut filter_table: Vec<u8> = Vec::new();
    let mut actions: Vec<ItaniumAction> = Vec::new();
    let mut action_byte_cursor: u32 = 0;
    let mut lp_action_cache: FxHashMap<BlockId, u32> = FxHashMap::default();
    let mut call_sites: Vec<ItaniumCallSite> = Vec::with_capacity(sites.len());

    for &(start_lbl, end_lbl, unwind_ir, unwind_m) in sites {
        let start = label_offsets[start_lbl.0 as usize];
        let end = label_offsets[end_lbl.0 as usize];
        let length = end.saturating_sub(start);
        let landing_pad = label_offsets[block_labels[unwind_m as usize].0 as usize];

        let action = if let Some(&cached) = lp_action_cache.get(&unwind_ir) {
            cached
        } else if let Some(desc) = lp_map.get(&unwind_ir) {
            let computed = if desc.clauses.is_empty() {
                // Cleanup-only landing pad -> action = 0.
                0u32
            } else {
                let first_action_1based = action_byte_cursor + 1;
                let mut filters: Vec<i32> = Vec::with_capacity(desc.clauses.len() + 1);
                for cl in &desc.clauses {
                    match cl {
                        crate::vcode::ItaniumLpClause::Catch(sym_opt) => {
                            let obj_opt = sym_opt.map(|s| ObjSymbolId(s.0));
                            filters.push(intern_lsda_type(&mut type_table, obj_opt));
                        }
                        crate::vcode::ItaniumLpClause::Filter(syms) => {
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
            lp_action_cache.insert(unwind_ir, computed);
            computed
        } else {
            0u32
        };

        call_sites.push(ItaniumCallSite {
            start,
            length,
            landing_pad,
            action,
        });
    }

    call_sites.sort_by_key(|cs| cs.start);
    let mut covered = Vec::with_capacity(call_sites.len() * 2 + 1);
    let mut cursor = 0u32;
    for cs in call_sites {
        if cs.start > cursor {
            covered.push(ItaniumCallSite {
                start: cursor,
                length: cs.start - cursor,
                landing_pad: 0,
                action: 0,
            });
        }
        let end = cs.start.saturating_add(cs.length);
        covered.push(cs);
        cursor = cursor.max(end);
    }
    if cursor < code_len {
        covered.push(ItaniumCallSite {
            start: cursor,
            length: code_len - cursor,
            landing_pad: 0,
            action: 0,
        });
    }
    ItaniumLsda {
        call_sites: covered,
        actions,
        type_table,
        filter_table,
    }
}

/// Emits the function prologue and returns exact [`PrologEvent`] records for unwind emission.
fn emit_prologue(
    asm: &mut Assembler,
    frame: &FrameLayout,
    cfg: &EmitConfig,
) -> Result<Vec<PrologEvent>, CodegenError> {
    if frame.is_naked {
        return Ok(Vec::new());
    }
    let mut events = Vec::new();

    match frame.seh_kind {
        SehFrameKind::None => {
            if frame.stack_realign > 0 {
                // Dynamic 32B/64B stack realignment prologue:
                // 1. push rbp
                // 2. push <saved_gprs>
                // 3. [optional Win64] sub rsp, xmm_save_alloc; movaps [rsp + off], xmmK
                // 4. mov rbp, rsp  (DW_CFA_def_cfa_register rbp / UWOP_SET_FPREG)
                // 5. and rsp, -stack_realign
                // 6. sub rsp, stack_alloc (or __chkstk + sub rsp, rax)
                // Steps 5–6 happen strictly after `SetFpReg` so both SysV DWARF CFI and
                // Win64 RtlVirtualUnwind restore `rsp` from `rbp` cleanly.
                asm.push(Gpr::Rbp);
                events.push(PrologEvent::PushGpr {
                    end_offset: asm.offset(),
                    reg: Gpr::Rbp,
                });
                for &gpr in &frame.saved_gprs {
                    asm.push(gpr);
                    events.push(PrologEvent::PushGpr {
                        end_offset: asm.offset(),
                        reg: gpr,
                    });
                }
                if frame.xmm_save_alloc > 0 {
                    emit_rsp_adjust(asm, EncAluOp::Sub, frame.xmm_save_alloc)?;
                    events.push(PrologEvent::AllocStack {
                        end_offset: asm.offset(),
                        size: frame.xmm_save_alloc,
                    });
                    for &(xmm, off) in &frame.saved_xmms {
                        asm.movaps_mr(Mem::base(Gpr::Rsp, off), VecReg::new(xmm))?;
                        let stack_offset = u32::try_from(off).map_err(|_| {
                            CodegenError::new(format!(
                                "wz-x86_64: negative XMM save offset {off} in Win64 prologue"
                            ))
                        })?;
                        events.push(PrologEvent::SaveXmm128 {
                            end_offset: asm.offset(),
                            xmm,
                            stack_offset,
                        });
                    }
                }
                asm.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rsp)?;
                events.push(PrologEvent::SetFpReg {
                    end_offset: asm.offset(),
                });
                asm.alu_ri(
                    EncAluOp::And,
                    GprSize::B64,
                    GprRm::Reg(Gpr::Rsp),
                    -(frame.stack_realign as i32),
                )?;
                if cfg.format == ObjectFormat::Coff && frame.needs_chkstk {
                    let chkstk = cfg.chkstk_sym.ok_or_else(|| {
                        CodegenError::new(
                            "wz-x86_64: Win64 frame >= 4096 bytes requires EmitConfig::chkstk_sym"
                                .to_owned(),
                        )
                    })?;
                    asm.mov_ri32(GprSize::B32, Gpr::Rax, frame.stack_alloc as i32);
                    asm.call_sym(chkstk);
                    asm.alu_rr(EncAluOp::Sub, GprSize::B64, Gpr::Rsp, Gpr::Rax)?;
                } else if frame.needs_inline_stack_probe
                    || (cfg.format != ObjectFormat::Coff && frame.needs_chkstk)
                {
                    probe::emit_inline_stack_probe(asm, frame.stack_alloc, cfg, None)?;
                } else if frame.stack_alloc > 0 {
                    emit_rsp_adjust(asm, EncAluOp::Sub, frame.stack_alloc)?;
                }
            } else if frame.uses_fp
                && (frame.abi == AbiKind::Win64 || cfg.format == ObjectFormat::Coff)
            {
                // Win64 `.xdata` EstablisherFrame order (`RtlVirtualUnwind` with
                // `FrameRegister = RBP, FrameOffset = 0`): emit `mov rbp, rsp` (`SetFpReg`)
                // strictly AFTER `saved_gprs`, `stack_alloc`, and `SaveXmm128` so every
                // `UWOP_SAVE_XMM128` offset matches `[rbp + off]` == `[rsp + off]`.
                asm.push(Gpr::Rbp);
                events.push(PrologEvent::PushGpr {
                    end_offset: asm.offset(),
                    reg: Gpr::Rbp,
                });
                emit_prologue_saves_and_alloc(asm, frame, cfg, &mut events)?;
                asm.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rsp)?;
                events.push(PrologEvent::SetFpReg {
                    end_offset: asm.offset(),
                });
            } else {
                if frame.uses_fp {
                    asm.push(Gpr::Rbp);
                    events.push(PrologEvent::PushGpr {
                        end_offset: asm.offset(),
                        reg: Gpr::Rbp,
                    });
                    asm.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rsp)?;
                    events.push(PrologEvent::SetFpReg {
                        end_offset: asm.offset(),
                    });
                }

                emit_prologue_saves_and_alloc(asm, frame, cfg, &mut events)?;
            }
        }
        SehFrameKind::Parent { unwind_help_off } => {
            // Win64 SEH Establisher Frame order (`07-wz-x86_64.md` §4.3):
            // 1. push rbp
            // 2. push <saved_gprs>
            // 3. sub rsp, stack_alloc (or __chkstk)
            // 4. movaps [rsp + off], xmmK
            // 5. mov rbp, rsp  (UWOP_SET_FPREG with frame_reg=RBP, frame_offset=0)
            // 6. mov qword ptr [rbp + unwind_help_off], -2  (post-prologue!)
            asm.push(Gpr::Rbp);
            events.push(PrologEvent::PushGpr {
                end_offset: asm.offset(),
                reg: Gpr::Rbp,
            });
            emit_prologue_saves_and_alloc(asm, frame, cfg, &mut events)?;
            asm.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rsp)?;
            events.push(PrologEvent::SetFpReg {
                end_offset: asm.offset(),
            });
            // Initialize UnwindHelp = -2i64 immediately after the recorded prologue.
            asm.mov_mi(GprSize::B64, Mem::base(Gpr::Rbp, unwind_help_off), -2)?;
        }
        SehFrameKind::Funclet => {
            // Win64 SEH Outlined Funclet prologue (`07-wz-x86_64.md` §4.3):
            // 1. mov [rsp + 16], rdx  (home parent EstablisherFrame in shadow space; NOT an unwind code)
            // 2. push rbp
            // 3. push <funclet_saved_gprs>
            // 4. sub rsp, funclet_stack_alloc (or __chkstk)
            // 5. movaps [rsp + off], xmmK
            // 6. mov rbp, rdx         (load parent EstablisherFrame; NOT UWOP_SET_FPREG!)
            asm.mov_mr(GprSize::B64, Mem::base(Gpr::Rsp, 16), Gpr::Rdx)?;
            asm.push(Gpr::Rbp);
            events.push(PrologEvent::PushGpr {
                end_offset: asm.offset(),
                reg: Gpr::Rbp,
            });
            emit_prologue_saves_and_alloc(asm, frame, cfg, &mut events)?;
            asm.mov_rr(GprSize::B64, Gpr::Rbp, Gpr::Rdx)?;
        }
    }

    Ok(events)
}

fn emit_prologue_saves_and_alloc(
    asm: &mut Assembler,
    frame: &FrameLayout,
    cfg: &EmitConfig,
    events: &mut Vec<PrologEvent>,
) -> Result<(), CodegenError> {
    for &gpr in &frame.saved_gprs {
        asm.push(gpr);
        events.push(PrologEvent::PushGpr {
            end_offset: asm.offset(),
            reg: gpr,
        });
    }

    if cfg.format == ObjectFormat::Coff && frame.needs_chkstk {
        let chkstk = cfg.chkstk_sym.ok_or_else(|| {
            CodegenError::new(
                "wz-x86_64: Win64 frame >= 4096 bytes requires EmitConfig::chkstk_sym".to_owned(),
            )
        })?;
        // Win64 `__chkstk` protocol: `eax` = byte allocation size, probes every 4096B page
        // without clobbering `rax`, then caller executes `sub rsp, rax`.
        asm.mov_ri32(GprSize::B32, Gpr::Rax, frame.stack_alloc as i32);
        asm.call_sym(chkstk);
        asm.alu_rr(EncAluOp::Sub, GprSize::B64, Gpr::Rsp, Gpr::Rax)?;
        events.push(PrologEvent::AllocStack {
            end_offset: asm.offset(),
            size: frame.stack_alloc,
        });
    } else if frame.needs_inline_stack_probe
        || (cfg.format != ObjectFormat::Coff && frame.needs_chkstk)
    {
        probe::emit_inline_stack_probe(asm, frame.stack_alloc, cfg, Some(events))?;
    } else if frame.stack_alloc > 0 {
        emit_rsp_adjust(asm, EncAluOp::Sub, frame.stack_alloc)?;
        events.push(PrologEvent::AllocStack {
            end_offset: asm.offset(),
            size: frame.stack_alloc,
        });
    }

    for &(xmm, off) in &frame.saved_xmms {
        asm.movaps_mr(Mem::base(Gpr::Rsp, off), VecReg::new(xmm))?;
        let stack_offset = u32::try_from(off).map_err(|_| {
            CodegenError::new(format!(
                "wz-x86_64: negative XMM save offset {off} in Win64 prologue"
            ))
        })?;
        events.push(PrologEvent::SaveXmm128 {
            end_offset: asm.offset(),
            xmm,
            stack_offset,
        });
    }

    Ok(())
}

/// Emits frame teardown shared by `Ret` and `TailCall*` (restores `saved_xmms`,
/// releases `stack_alloc`, pops `saved_gprs` in reverse, and pops `rbp` if `uses_fp`).
pub(super) fn emit_epilogue_teardown(
    asm: &mut Assembler,
    vcode: &VCode,
    frame: &FrameLayout,
    cfg: &EmitConfig,
    suppress_vzeroupper: bool,
) -> Result<(), CodegenError> {
    if frame.is_naked {
        return Ok(());
    }
    if vcode.uses_wide_avx
        && !cfg.returns_wide_avx
        && !suppress_vzeroupper
        && cfg.features.supports_avx()
    {
        asm.vzeroupper();
    }

    if frame.stack_realign > 0 {
        asm.mov_rr(GprSize::B64, Gpr::Rsp, Gpr::Rbp)?;
        for &(xmm, off) in &frame.saved_xmms {
            asm.movaps_rm(VecReg::new(xmm), VecRm::Mem(Mem::base(Gpr::Rsp, off)))?;
        }
        if frame.xmm_save_alloc > 0 {
            emit_rsp_adjust(asm, EncAluOp::Add, frame.xmm_save_alloc)?;
        }
    } else {
        for &(xmm, off) in &frame.saved_xmms {
            asm.movaps_rm(VecReg::new(xmm), VecRm::Mem(Mem::base(Gpr::Rsp, off)))?;
        }

        if frame.stack_alloc > 0 {
            emit_rsp_adjust(asm, EncAluOp::Add, frame.stack_alloc)?;
        }
    }

    for &gpr in frame.saved_gprs.iter().rev() {
        asm.pop(gpr);
    }

    if frame.uses_fp {
        asm.pop(Gpr::Rbp);
    }

    Ok(())
}

/// Emits the complete function epilogue ending with `ret`.
pub(super) fn emit_epilogue(
    asm: &mut Assembler,
    vcode: &VCode,
    frame: &FrameLayout,
    cfg: &EmitConfig,
) -> Result<(), CodegenError> {
    if frame.is_naked {
        return Ok(());
    }
    emit_epilogue_teardown(asm, vcode, frame, cfg, false)?;
    asm.ret();
    Ok(())
}

/// Adjusts `rsp` by `amount` bytes using `add` or `sub` (`EncAluOp::Add` / `EncAluOp::Sub`).
pub(super) fn emit_rsp_adjust(
    asm: &mut Assembler,
    op: EncAluOp,
    amount: u32,
) -> Result<(), CodegenError> {
    if let Ok(imm32) = i32::try_from(amount) {
        asm.alu_ri(op, GprSize::B64, GprRm::Reg(Gpr::Rsp), imm32)?;
    } else {
        asm.mov_ri64(SCRATCH_GPR_EMIT, u64::from(amount));
        asm.alu_rr(op, GprSize::B64, Gpr::Rsp, SCRATCH_GPR_EMIT)?;
    }
    Ok(())
}

/// Returns the base register for IR `StackSlot` accesses (`rbp` in Win64 SEH parent & funclets,
/// `rsp` in standard functions).
#[inline]
pub(super) const fn slot_base_reg(frame: &FrameLayout) -> Gpr {
    match frame.seh_kind {
        SehFrameKind::Parent { .. } | SehFrameKind::Funclet => Gpr::Rbp,
        SehFrameKind::None => Gpr::Rsp,
    }
}

/// Resolves the `[rbp/rsp + disp]` offset of IR stack slot `slot` plus `addend`.
pub(super) fn frame_slot_offset(
    frame: &FrameLayout,
    slot: u32,
    addend: i32,
) -> Result<i32, CodegenError> {
    let base = *frame.ir_slot_offsets.get(slot as usize).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: IR stack slot {slot} out of bounds (len {})",
            frame.ir_slot_offsets.len()
        ))
    })?;
    base.checked_add(addend).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: stack slot {slot} displacement overflow ({base} + {addend})"
        ))
    })
}

/// Computes the effective address of IR stack slot `slot` plus `addend` into `dst`.
///
/// For slots with `align <= 16`, emits a single flag-preserving `lea dst, [base + off]`.
/// For over-aligned slots (`align > 16`), dynamically aligns the reserved base address
/// upward via `lea dst, [base + off + (align - 1)]; and dst, -align` (+ optional `lea`
/// for non-zero `addend`), keeping `RSP` and Win64 SEH unwind info strictly unchanged.
pub(super) fn emit_slot_addr_into(
    asm: &mut Assembler,
    dst: Gpr,
    frame: &FrameLayout,
    slot: u32,
    addend: i32,
) -> Result<(), CodegenError> {
    let align = frame.ir_slot_align(slot);
    if align <= 16 {
        let off = frame_slot_offset(frame, slot, addend)?;
        asm.lea(GprSize::B64, dst, Mem::base(slot_base_reg(frame), off))?;
        return Ok(());
    }
    let pad = i32::try_from(align - 1).map_err(|_| {
        CodegenError::new(format!(
            "wz-x86_64: over-aligned stack slot {slot} alignment {align} exceeds i32"
        ))
    })?;
    let base_off = frame_slot_offset(frame, slot, pad)?;
    let mask = i32::try_from(-(align as i64)).map_err(|_| {
        CodegenError::new(format!(
            "wz-x86_64: over-aligned stack slot {slot} mask for alignment {align} exceeds i32"
        ))
    })?;
    asm.lea(GprSize::B64, dst, Mem::base(slot_base_reg(frame), base_off))?;
    asm.alu_ri(EncAluOp::And, GprSize::B64, GprRm::Reg(dst), mask)?;
    if addend != 0 {
        asm.lea(GprSize::B64, dst, Mem::base(dst, addend))?;
    }
    Ok(())
}

/// Emits a register-to-register move preserving `EFLAGS` across all 5 register classes.
pub(super) fn emit_reg_move(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    from: PReg,
    to: PReg,
    class: RegClass,
) -> Result<(), CodegenError> {
    if from == to {
        return Ok(());
    }
    match class {
        RegClass::Gpr64 => {
            let src = gpr_from_preg(from)?;
            let dst = gpr_from_preg(to)?;
            asm.mov_rr(GprSize::B64, dst, src)?;
        }
        RegClass::Vec128 => {
            let (src, _) = vec_from_preg(from)?;
            let (dst, _) = vec_from_preg(to)?;
            emit_vec_move(asm, cfg, VecWidth::V128, dst, src)?;
        }
        RegClass::Vec256 => {
            let (src, _) = vec_from_preg(from)?;
            let (dst, _) = vec_from_preg(to)?;
            emit_vec_move(asm, cfg, VecWidth::V256, dst, src)?;
        }
        RegClass::Vec512 => {
            let (src, _) = vec_from_preg(from)?;
            let (dst, _) = vec_from_preg(to)?;
            emit_vec_move(asm, cfg, VecWidth::V512, dst, src)?;
        }
        RegClass::Predicate => {
            let src = kreg_from_preg(from)?;
            let dst = kreg_from_preg(to)?;
            emit_k_move(asm, cfg, dst, src);
        }
        RegClass::ScalableVec => {
            return Err(CodegenError::unsupported(
                "scalable vector register move on x86-64",
            ));
        }
    }
    Ok(())
}

/// Emits a vector register-to-register move using SSE, VEX, or EVEX as required by width/bank.
pub(super) fn emit_vec_move(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    dst: VecReg,
    src: VecReg,
) -> Result<(), CodegenError> {
    if dst == src {
        return Ok(());
    }
    if width == VecWidth::V512 || dst.enc() >= 16 || src.enc() >= 16 {
        asm.evex_vmovdqa64_rm(EvexConfig::new(width), dst, VecRm::Reg(src))?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vmovdqa_rm(width, dst, VecRm::Reg(src))?;
    } else {
        // `movaps` is 3B (vs 4B `movdqa`), 0-cycle renamed, and avoids SSE2 int<->FP bypass stalls.
        asm.movaps_rm(dst, VecRm::Reg(src))?;
    }
    Ok(())
}

/// Emits a zero-flag-impact vector register zeroing sequence (`pxor` / `vpxor` / `vpternlogd`).
pub(super) fn emit_vec_zero(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    dst: VecReg,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || dst.enc() >= 16 {
        asm.evex_vpternlogd(EvexConfig::new(width), dst, dst, VecRm::Reg(dst), 0x00)?;
    } else if width == VecWidth::V256 && !cfg.features.supports_avx2() {
        asm.vxorps(VecWidth::V256, dst, dst, VecRm::Reg(dst))?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vpxor(width, dst, dst, VecRm::Reg(dst))?;
    } else {
        asm.pxor(dst, VecRm::Reg(dst))?;
    }
    Ok(())
}

/// Materializes an integer immediate into `dst` without modifying `EFLAGS`.
pub(super) fn emit_mov_imm_gpr(asm: &mut Assembler, size: GprSize, dst: Gpr, imm: u64) {
    match size {
        GprSize::B8 => asm.mov_ri32(GprSize::B32, dst, i32::from(imm as u8)),
        GprSize::B16 => asm.mov_ri32(GprSize::B32, dst, i32::from(imm as u16)),
        GprSize::B32 => asm.mov_ri32(GprSize::B32, dst, imm as u32 as i32),
        GprSize::B64 => {
            if imm <= u64::from(u32::MAX) {
                // 32-bit `mov r32, imm32` zero-extends to 64 bits and preserves EFLAGS.
                asm.mov_ri32(GprSize::B32, dst, imm as u32 as i32);
            } else if let Ok(sext32) = i32::try_from(imm as i64) {
                asm.mov_ri32(GprSize::B64, dst, sext32);
            } else {
                asm.mov_ri64(dst, imm);
            }
        }
    }
}

/// Emits a symbol-address load (`mov dst, [rip + sym@GOTPCREL]` for GOT or `lea dst, [rip + sym]`).
pub(super) fn emit_lea_sym(
    asm: &mut Assembler,
    dst: Gpr,
    sym: SymRef,
    reloc: SymReloc,
    addend: i64,
) -> Result<(), CodegenError> {
    let mem = Mem::rip_sym(sym, reloc, addend);
    if reloc == SymReloc::GotPcRel {
        asm.mov_rm(GprSize::B64, dst, mem)?;
    } else {
        asm.lea(GprSize::B64, dst, mem)?;
    }
    Ok(())
}

fn gpr_from_preg(p: PReg) -> Result<Gpr, CodegenError> {
    gpr_of(p).ok_or_else(|| CodegenError::new(format!("wz-x86_64: expected GPR, got {p}")))
}

fn vec_from_preg(p: PReg) -> Result<(VecReg, VecWidth), CodegenError> {
    vec_reg_of(p)
        .ok_or_else(|| CodegenError::new(format!("wz-x86_64: expected vector reg, got {p}")))
}

fn kreg_from_preg(p: PReg) -> Result<KReg, CodegenError> {
    kreg_of(p).ok_or_else(|| CodegenError::new(format!("wz-x86_64: expected opmask reg, got {p}")))
}

// =============================================================================
// Shared operand & addressing helpers (used by both `emit::scalar` and `emit::simd`)
// =============================================================================

/// Returns the allocated physical register for operand `op_idx` of instruction `inst`.
pub(super) fn reg_of(alloc: &AllocOutput, inst: Inst, op_idx: usize) -> Result<PReg, CodegenError> {
    let regs = alloc.inst_allocs(inst);
    let preg = *regs.get(op_idx).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: operand index {op_idx} out of bounds for inst {} (len {})",
            inst.0,
            regs.len()
        ))
    })?;
    if !preg.is_valid() {
        return Err(CodegenError::new(format!(
            "wz-x86_64: invalid PReg for inst {} operand {op_idx}",
            inst.0
        )));
    }
    Ok(preg)
}

/// Returns the allocated [`Gpr`] for operand `op_idx` of instruction `inst`.
pub(super) fn gpr_op(alloc: &AllocOutput, inst: Inst, op_idx: usize) -> Result<Gpr, CodegenError> {
    let p = reg_of(alloc, inst, op_idx)?;
    gpr_of(p).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: expected GPR for inst {} operand {op_idx}, got {p}",
            inst.0
        ))
    })
}

/// Returns the allocated `(VecReg, VecWidth)` for operand `op_idx` of instruction `inst`.
pub(super) fn vec_op(
    alloc: &AllocOutput,
    inst: Inst,
    op_idx: usize,
) -> Result<(VecReg, VecWidth), CodegenError> {
    let p = reg_of(alloc, inst, op_idx)?;
    vec_reg_of(p).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: expected vector reg for inst {} operand {op_idx}, got {p}",
            inst.0
        ))
    })
}

/// Resolves a virtual addressing mode [`VAddr`] into a concrete [`Mem`] operand.
pub(super) fn resolve_vaddr(
    addr: VAddr,
    alloc: &AllocOutput,
    inst: Inst,
    frame: &FrameLayout,
) -> Result<Mem, CodegenError> {
    match addr {
        VAddr::BaseDisp { base_op, disp, seg } => {
            let base = gpr_op(alloc, inst, usize::from(base_op))?;
            Ok(Mem::Base { base, disp, seg })
        }
        VAddr::BaseIndexDisp {
            base_op,
            index_op,
            scale,
            disp,
            seg,
        } => {
            let base = gpr_op(alloc, inst, usize::from(base_op))?;
            let index = gpr_op(alloc, inst, usize::from(index_op))?;
            Ok(Mem::BaseIndex {
                base,
                index,
                scale,
                disp,
                seg,
            })
        }
        VAddr::FrameSlot { slot, disp } => {
            let off = frame_slot_offset(frame, slot, disp)?;
            Ok(Mem::base(slot_base_reg(frame), off))
        }
        VAddr::OutArg { disp } => Ok(Mem::base(Gpr::Rsp, disp)),
        VAddr::InArg { disp } => {
            if frame.stack_realign > 0 {
                Ok(Mem::base(Gpr::Rbp, frame.incoming_arg_rbp_offset(disp)))
            } else {
                Ok(Mem::base(Gpr::Rsp, frame.incoming_arg_rsp_offset(disp)))
            }
        }
        VAddr::RipLabel { label, addend } => Ok(Mem::RipLabel { label, addend }),
        VAddr::RipSym { sym, reloc, addend } => Ok(Mem::RipSym { sym, reloc, addend }),
    }
}

/// Emits a 2-condition branch terminator (`Oeq`/`One`/`Ueq`/`Une` after `ucomis`/`ucomid`)
/// using 2 `jcc` instructions and zero GPRs.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_jcc_pair(
    asm: &mut Assembler,
    block_labels: &[LabelId],
    cc1: crate::enc::Cc,
    cc2: crate::enc::Cc,
    is_and: bool,
    taken: MBlock,
    not_taken: MBlock,
    next_block: Option<MBlock>,
) -> Result<(), CodegenError> {
    let lbl = |b: MBlock| -> Result<LabelId, CodegenError> {
        block_labels
            .get(b as usize)
            .copied()
            .ok_or_else(|| CodegenError::new(format!("wz-x86_64: invalid block label {b}")))
    };
    if Some(not_taken) == next_block {
        if is_and {
            asm.jcc_label(cc1.invert(), lbl(not_taken)?);
            asm.jcc_label(cc2, lbl(taken)?);
        } else {
            asm.jcc_label(cc1, lbl(taken)?);
            asm.jcc_label(cc2, lbl(taken)?);
        }
    } else if Some(taken) == next_block {
        if is_and {
            asm.jcc_label(cc1.invert(), lbl(not_taken)?);
            asm.jcc_label(cc2.invert(), lbl(not_taken)?);
        } else {
            asm.jcc_label(cc1, lbl(taken)?);
            asm.jcc_label(cc2.invert(), lbl(not_taken)?);
        }
    } else if is_and {
        asm.jcc_label(cc1.invert(), lbl(not_taken)?);
        asm.jcc_label(cc2.invert(), lbl(not_taken)?);
        asm.jmp_label(lbl(taken)?);
    } else {
        asm.jcc_label(cc1, lbl(taken)?);
        asm.jcc_label(cc2, lbl(taken)?);
        asm.jmp_label(lbl(not_taken)?);
    }
    Ok(())
}
