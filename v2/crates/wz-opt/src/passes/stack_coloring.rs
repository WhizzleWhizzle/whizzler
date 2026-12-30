//! IR Stack-Slot Coloring (`06-wz-opt.md` §5.5).
//!
//! Packs non-overlapping `StackSlot`s prior to backend lowering while scaling
//! cleanly to `>= 8,192` stack slots within a strict `<= 8 MiB` peak memory bound:
//!
//! 1. **Slot Liveness Dataflow & Defensive Verification**:
//!    - Computes forward `may_live` and `must_live` bitsets over explicit
//!      `LifetimeStart(s)` / `LifetimeEnd(s)` markers across reachable CFG blocks.
//!    - Defensively verifies that every slot colored by its markers has an explicit
//!      `LifetimeStart`, does not have pointer identity observed via `ICmp`, and is never
//!      accessed outside its `must_live` range. Its address may escape: an access through
//!      it outside the lifetime is undefined. Unmarked slots must not escape. Any slot
//!      failing these checks is conservatively left uncolorable.
//! 2. **Interference Graph Construction (`<= 8 MiB` Peak Memory)**:
//!    - For `S <= 8,192` colorable slots: row-compressed triangular bit-matrix
//!      (`<= 4.03 MiB`) with word-parallel OR interference updates.
//!    - For `S > 8,192`: top-8,192 largest slots via exact triangular bit-matrix
//!      + `O(F log F)` linear interval-sweep fallback for remaining slots.
//!    - Two slots interfere only where one starts (or, unmarked, is touched) while the other
//!      is live. Being live on different edges into one block, such as a shared cleanup
//!      block, never puts both on the stack at once.
//! 3. **Greedy Size-First Coloring**:
//!    - Sorts slots by `(size DESC, align DESC, degree DESC)` and assigns each
//!      slot to the non-interfering `ColorGroup` minimizing `abs(group.size - slot.size)`
//!      waste, updating the group to `max(size)` and `max(align)`.
//! 4. **IR Rewrite & Slot Compaction**:
//!    - Rewrites all `AddrOfSlot`, `LifetimeStart`, and `LifetimeEnd` references
//!      to compacted canonical `SlotId`s, removes dead/conflicting `LifetimeEnd`
//!      markers on merged slots, and preserves alignment on all memory operations.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, OptLevel,
    ParamKind, SlotId, StackSlot, TypeId, ValueId,
};

use crate::analysis::{CfgInfo, EscapeKind, FnEffectSummary, compute_escape_map};
use crate::passes::util::{
    for_each_inst_value_use, forget_alias_scopes_through, operand_pool_span,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Exact triangular bit-matrix capacity (`8192` slots -> `~4.03 MiB`).
const EXACT_MATRIX_LIMIT: usize = 8_192;

/// IR Stack-Slot Coloring pass (`06-wz-opt.md` §5.5).
#[derive(Copy, Clone, Debug, Default)]
pub struct StackColoringPass;

impl FunctionPass for StackColoringPass {
    fn name(&self) -> &'static str {
        "stack-coloring"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level == OptLevel::None || func.blocks.is_empty() || func.slots.len() < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast zero-allocation pre-scan: coloring requires at least 2 distinct slots
        // referenced by AddrOfSlot (either with explicit LifetimeStart/LifetimeEnd markers
        // or eligible for sound single-block lifetime inference).
        let num_slots = func.slots.len();
        let mut first_slot: Option<usize> = None;
        let mut has_two_slots = false;
        'prescan: for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::AddrOfSlot
                    && let Some(&raw) = func.inst_raw_operands(&inst).first()
                {
                    let s = SlotId::new(raw).index();
                    if s < num_slots {
                        match first_slot {
                            None => first_slot = Some(s),
                            Some(prev) if prev != s => {
                                has_two_slots = true;
                                break 'prescan;
                            }
                            Some(_) => {}
                        }
                    }
                }
            }
        }
        if !has_two_slots {
            return Ok(PreservedAnalyses::ALL);
        }

        let effects = analyses.module_effects_arc();
        let cfg_info = analyses.cfg(func);
        if cfg_info.rpo().is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let changed = color_stack_slots(func, module, cfg_info, effects.as_deref(), ptr_bytes);
        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::COLD_TIER))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// Core Coloring Driver
// ---------------------------------------------------------------------------

struct ColorGroup {
    canon_slot: SlotId,
    size: u32,
    align: u32,
    addr_taken: bool,
    /// Whether any member is an unmarked multi-block slot, which rules out markers for all.
    is_mb: bool,
    members: Vec<u32>,
}

fn call_arg_non_capturing(
    func: &Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    inst: &Inst,
    arg_idx: usize,
) -> bool {
    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    let sig = if callee == func.id {
        Some(&func.sig)
    } else {
        module.and_then(|m| m.func_signature(callee))
    };
    if sig.is_some_and(|s| {
        matches!(
            s.param_attr(arg_idx).kind,
            ParamKind::SRet | ParamKind::ByVal { .. }
        )
    }) {
        return true;
    }
    effects
        .and_then(|em| em.get(&callee))
        .is_some_and(|s| s.nocapture_params.get(arg_idx) == Some(&true))
}

fn block_in_cfg_cycle(cfg: &CfgInfo, target: BlockId, num_blocks: usize) -> bool {
    let mut visited = vec![false; num_blocks];
    let mut stack: Vec<BlockId> = Vec::new();
    for &succ in cfg.succs(target) {
        if succ == target {
            return true;
        }
        if succ.index() < num_blocks && !visited[succ.index()] {
            visited[succ.index()] = true;
            stack.push(succ);
        }
    }
    while let Some(bb) = stack.pop() {
        for &succ in cfg.succs(bb) {
            if succ == target {
                return true;
            }
            if succ.index() < num_blocks && !visited[succ.index()] {
                visited[succ.index()] = true;
                stack.push(succ);
            }
        }
    }
    false
}

/// Returns `true` iff `v` resolves directly (peeling only pointer `Bitcast`s, never
/// `Select`/`PtrOffset`/`Phi`) to `AddrOfSlot(target_slot)` at offset 0.
fn is_exact_offset0_slot_ptr(func: &Function, mut v: ValueId, target_slot: SlotId) -> bool {
    for _ in 0..8 {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        match inst.op {
            Opcode::AddrOfSlot => {
                return func.inst_raw_operands(inst).first().copied() == Some(target_slot.raw());
            }
            Opcode::Bitcast => {
                let Some(&src) = func.inst_raw_operands(inst).first() else {
                    return false;
                };
                v = ValueId::new(src);
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `first_iid` unconditionally overwrites all `slot.size` bytes of
/// `slot` before any byte of `slot` can be read, making synthetic single-block lifetime
/// inference sound even when `first_iid`'s block sits inside a CFG cycle (loop).
fn first_mem_unconditionally_kills_slot(
    func: &Function,
    _module: Option<&Module>,
    val_slots: &[Vec<SlotId>],
    ptr_bytes: u32,
    slot: SlotId,
    first_iid: InstId,
) -> bool {
    let slot_size = func.slots[slot.index()].size;
    if slot_size == 0 {
        return false;
    }
    let inst = func.insts[first_iid.index()];
    if inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    let val_refs_slot = |v: ValueId| -> bool {
        v.is_valid()
            && val_slots
                .get(v.index())
                .is_some_and(|slots| slots.contains(&slot))
    };
    match inst.op {
        // Do NOT treat `Call` (`ParamKind::SRet`) as a full-slot kill: `SRet` carries
        // no byte size and can initialize only a prefix field of a larger aggregate slot.
        Opcode::Store if ops.len() >= 2 => {
            let dst = ValueId::new(ops[0]);
            let val = ValueId::new(ops[1]);
            !val_refs_slot(val)
                && is_exact_offset0_slot_ptr(func, dst, slot)
                && func
                    .value_type(val)
                    .and_then(|ty| ty.byte_size(ptr_bytes))
                    == Some(slot_size)
        }
        Opcode::Memset if ops.len() >= 3 => {
            let dst = ValueId::new(ops[0]);
            let val = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            !val_refs_slot(val)
                && !val_refs_slot(len_v)
                && is_exact_offset0_slot_ptr(func, dst, slot)
                && crate::passes::util::const_int_of(func, len_v)
                    .and_then(|(n, _)| u32::try_from(n).ok())
                    == Some(slot_size)
        }
        Opcode::Memcpy | Opcode::Memmove if ops.len() >= 3 => {
            let dst = ValueId::new(ops[0]);
            let src = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            !val_refs_slot(src)
                && !val_refs_slot(len_v)
                && is_exact_offset0_slot_ptr(func, dst, slot)
                && crate::passes::util::const_int_of(func, len_v)
                    .and_then(|(n, _)| u32::try_from(n).ok())
                    == Some(slot_size)
        }
        _ => false,
    }
}

fn color_stack_slots(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    ptr_bytes: u32,
) -> bool {
    let num_slots = func.slots.len();
    let escapes = compute_escape_map(func, effects);
    let (mut val_slots, may_be_non_slot) = compute_value_slot_origins(func, cfg);

    // Phase 1: Candidate filtering (explicit start+end, no pointer-identity/global-store/return
    // escape, no ICmp, no unreachable use).
    //
    // In Rust/LLVM semantics, dereferencing a stack slot outside its `[LifetimeStart, LifetimeEnd]`
    // interval is UB, so pointer arguments passed directly to `Call`/`Invoke`/`IndirectCall`
    // (`sret`, `&mut T`, `&T`) can safely share stack addresses when their lifetimes are disjoint.
    // Pointer-identity observations (`PtrToInt`, `ICmp`, non-pointer `Bitcast`, `InlineAsm`,
    // `Return`, `TailCall`, or stores of a slot pointer into non-`NoEscape` / escaping memory)
    // remain strictly blocked.
    let mut has_start = vec![false; num_slots];
    let mut has_end = vec![false; num_slots];
    let mut blocked: Vec<bool> = func.slots.iter().map(|s| s.scalable).collect();
    // Slots whose address is stored where this function cannot follow it: only markers bound them.
    let mut stored_away = vec![false; num_slots];

    // Any slot referenced in an unreachable block is conservatively left uncolorable.
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if cfg.is_reachable(bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                let ops = func.inst_raw_operands(&inst);
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        blocked[s.index()] = true;
                    }
                }
            }
        }
    }

    // Track `NoEscape` destination slots that receive a stored slot pointer so we can block
    // the stored slot if any `Load` from that destination slot leaks pointer identity or feeds
    // anything other than direct dereferences / calls.
    let mut stored_into_noescape: Vec<(SlotId, Vec<SlotId>)> = Vec::new();
    let mut noescape_load_leaks = vec![false; num_slots];
    let mut val_loaded_from: Vec<Vec<SlotId>> = Vec::new();

    // Scan reachable blocks for LifetimeStart/LifetimeEnd markers and pointer-identity escapes.
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = ops.first() {
                        let s = SlotId::new(raw);
                        if s.index() < num_slots {
                            has_start[s.index()] = true;
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = ops.first() {
                        let s = SlotId::new(raw);
                        if s.index() < num_slots {
                            has_end[s.index()] = true;
                        }
                    }
                }
                // Pointer equality/ordering observes distinct stack addresses.
                Opcode::ICmp => {
                    for &raw in ops.iter().take(2) {
                        mark_val_slots_blocked(&val_slots, ValueId::new(raw), &mut blocked);
                    }
                }
                Opcode::Bitcast => {
                    if func.value_type(inst.result) != Some(TypeId::PTR)
                        && let Some(&src_raw) = ops.first()
                    {
                        mark_val_slots_blocked(&val_slots, ValueId::new(src_raw), &mut blocked);
                    }
                }
                Opcode::Load => {
                    if let Some(&ptr_raw) = ops.first() {
                        let ptr = ValueId::new(ptr_raw);
                        if ptr.is_valid()
                            && let Some(src_slots) = val_slots.get(ptr.index())
                            && !src_slots.is_empty()
                        {
                            if inst.result.is_valid()
                                && func.value_type(inst.result) == Some(TypeId::PTR)
                            {
                                let mut any_noescape = false;
                                for &s in src_slots {
                                    if escapes[s.index()] == EscapeKind::NoEscape {
                                        if !any_noescape {
                                            if val_loaded_from.len() < func.values.len() {
                                                val_loaded_from
                                                    .resize(func.values.len(), Vec::new());
                                            }
                                            any_noescape = true;
                                        }
                                        push_unique_slot(
                                            &mut val_loaded_from[inst.result.index()],
                                            s,
                                        );
                                    }
                                }
                            } else {
                                // Non-PTR load from a NoEscape container may type-pun a stored
                                // pointer into an integer (observing address identity).
                                for &s in src_slots {
                                    if escapes[s.index()] == EscapeKind::NoEscape {
                                        noescape_load_leaks[s.index()] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::AtomicLoad | Opcode::VecMaskedLoad => {
                    if let Some(&ptr_raw) = ops.first() {
                        let ptr = ValueId::new(ptr_raw);
                        if ptr.is_valid()
                            && let Some(src_slots) = val_slots.get(ptr.index())
                        {
                            for &s in src_slots {
                                if escapes[s.index()] == EscapeKind::NoEscape {
                                    noescape_load_leaks[s.index()] = true;
                                }
                            }
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    // Copying raw bytes out of a NoEscape container may move a stored slot
                    // pointer into another slot or escaping memory.
                    if let Some(&src_raw) = ops.get(1) {
                        let src = ValueId::new(src_raw);
                        if src.is_valid()
                            && let Some(src_slots) = val_slots.get(src.index())
                        {
                            for &s in src_slots {
                                if escapes[s.index()] == EscapeKind::NoEscape {
                                    noescape_load_leaks[s.index()] = true;
                                }
                            }
                        }
                    }
                }
                Opcode::Store => {
                    if let (Some(&dst_raw), Some(&val_raw)) = (ops.first(), ops.get(1)) {
                        let dst = ValueId::new(dst_raw);
                        let val = ValueId::new(val_raw);
                        if val.is_valid()
                            && let Some(src_slots) = val_slots.get(val.index())
                            && !src_slots.is_empty()
                        {
                            let dst_ok = !inst.flags.contains(wz_ir::InstFlags::VOLATILE)
                                && dst.is_valid()
                                && dst.index() < may_be_non_slot.len()
                                && !may_be_non_slot[dst.index()]
                                && !val_slots[dst.index()].is_empty()
                                && val_slots[dst.index()]
                                    .iter()
                                    .all(|&d| escapes[d.index()] == EscapeKind::NoEscape);
                            if dst_ok {
                                for &d in &val_slots[dst.index()] {
                                    stored_into_noescape.push((d, src_slots.clone()));
                                }
                            } else {
                                mark_val_slots_blocked(&val_slots, val, &mut stored_away);
                            }
                        }
                    }
                }
                Opcode::AtomicStore | Opcode::AtomicRmw => {
                    if let Some(&val_raw) = ops.get(1) {
                        mark_val_slots_blocked(&val_slots, ValueId::new(val_raw), &mut blocked);
                    }
                }
                Opcode::VecMaskedStore => {
                    if let Some(&val_raw) = ops.get(2) {
                        mark_val_slots_blocked(&val_slots, ValueId::new(val_raw), &mut blocked);
                    }
                }
                Opcode::AtomicCmpXchg => {
                    if let Some(&exp_raw) = ops.get(1) {
                        mark_val_slots_blocked(&val_slots, ValueId::new(exp_raw), &mut blocked);
                    }
                    if let Some(&des_raw) = ops.get(2) {
                        mark_val_slots_blocked(&val_slots, ValueId::new(des_raw), &mut blocked);
                    }
                }
                // Well-bracketed Call/Invoke/IndirectCall pointer args are allowed when verified
                // `must_live` at the call site.
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall => {}
                // TailCall exits the current stack frame; never share/allow live slot pointers.
                Opcode::TailCall => {
                    for &raw in ops {
                        mark_val_slots_blocked(&val_slots, ValueId::new(raw), &mut blocked);
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match *op {
                                wz_ir::AsmOperandKind::In { value, .. }
                                | wz_ir::AsmOperandKind::InOut {
                                    in_value: value, ..
                                }
                                | wz_ir::AsmOperandKind::InLateOut {
                                    in_value: value, ..
                                } => {
                                    mark_val_slots_blocked(&val_slots, value, &mut blocked);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Non-escaping pointer derivations, constants, EH pads, and
                // control-flow terminators carrying only BlockIds / scrutinees.
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Phi
                | Opcode::Select
                | Opcode::Memset
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfGlobal
                | Opcode::Fence
                | Opcode::LandingPad
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::Switch
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet => {}
                // Return, PtrToInt, Resume, and any other instruction conservatively block.
                _ => {
                    for &raw in ops {
                        mark_val_slots_blocked(&val_slots, ValueId::new(raw), &mut blocked);
                    }
                }
            }
        }
    }

    // If any pointer loaded from a `NoEscape` container slot is used in an operation other
    // than a direct memory dereference or call/invoke argument, conservatively block every
    // slot whose address was stored into that container slot.
    if !stored_into_noescape.is_empty() {
        if !val_loaded_from.is_empty() {
            for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                let mark_leak = |v: ValueId,
                                 noescape_load_leaks: &mut [bool],
                                 val_loaded_from: &[Vec<SlotId>]| {
                    if v.is_valid()
                        && let Some(srcs) = val_loaded_from.get(v.index())
                    {
                        for &s in srcs {
                            noescape_load_leaks[s.index()] = true;
                        }
                    }
                };
                match inst.op {
                    Opcode::Load | Opcode::AtomicLoad | Opcode::VecMaskedLoad | Opcode::Memset => {}
                    Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                        if let Some(&val_raw) = ops.get(1) {
                            mark_leak(
                                ValueId::new(val_raw),
                                &mut noescape_load_leaks,
                                &val_loaded_from,
                            );
                        }
                    }
                    Opcode::VecMaskedStore => {
                        if let Some(&val_raw) = ops.get(2) {
                            mark_leak(
                                ValueId::new(val_raw),
                                &mut noescape_load_leaks,
                                &val_loaded_from,
                            );
                        }
                    }
                    Opcode::AtomicCmpXchg => {
                        if let Some(&exp_raw) = ops.get(1) {
                            mark_leak(
                                ValueId::new(exp_raw),
                                &mut noescape_load_leaks,
                                &val_loaded_from,
                            );
                        }
                        if let Some(&des_raw) = ops.get(2) {
                            mark_leak(
                                ValueId::new(des_raw),
                                &mut noescape_load_leaks,
                                &val_loaded_from,
                            );
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove => {}
                    Opcode::Call | Opcode::IndirectCall | Opcode::Invoke => {}
                    Opcode::InlineAsm | Opcode::InlineAsmBr => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                            for op in &asm.operands {
                                match *op {
                                    wz_ir::AsmOperandKind::In { value, .. }
                                    | wz_ir::AsmOperandKind::InOut {
                                        in_value: value, ..
                                    }
                                    | wz_ir::AsmOperandKind::InLateOut {
                                        in_value: value, ..
                                    } => mark_leak(
                                        value,
                                        &mut noescape_load_leaks,
                                        &val_loaded_from,
                                    ),
                                    _ => {}
                                }
                            }
                        }
                    }
                    Opcode::Jump
                    | Opcode::Branch
                    | Opcode::Switch
                    | Opcode::Unreachable
                    | Opcode::Trap
                    | Opcode::CatchSwitch
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
                    | Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::ConstVec
                    | Opcode::AddrOfSlot
                    | Opcode::AddrOfGlobal
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
                    | Opcode::Fence
                    | Opcode::LandingPad
                    | Opcode::CatchPad
                    | Opcode::CleanupPad => {}
                    _ => {
                        for &raw in ops {
                            mark_leak(
                                ValueId::new(raw),
                                &mut noescape_load_leaks,
                                &val_loaded_from,
                            );
                        }
                    }
                }
            }
        }
        }
        if !val_loaded_from.is_empty() {
            let mut container_stored: Vec<Vec<SlotId>> = vec![Vec::new(); num_slots];
            for (container, stored) in &stored_into_noescape {
                if noescape_load_leaks[container.index()] {
                    for &s in stored {
                        stored_away[s.index()] = true;
                    }
                } else {
                    for &s in stored {
                        push_unique_slot(&mut container_stored[container.index()], s);
                    }
                }
            }
            // Propagate stored slot origins into `val_slots` for any pointer reloaded from a
            // non-leaking NoEscape container so `must_live` / `owner_block` checks verify them.
            for (vi, containers) in val_loaded_from.iter().enumerate() {
                if containers.is_empty() || vi >= val_slots.len() {
                    continue;
                }
                for &c in containers {
                    if !noescape_load_leaks[c.index()] {
                        for &s in &container_stored[c.index()] {
                            push_unique_slot(&mut val_slots[vi], s);
                        }
                    }
                }
            }
        } else {
            for (container, stored) in &stored_into_noescape {
                if noescape_load_leaks[container.index()] {
                    for &s in stored {
                        stored_away[s.index()] = true;
                    }
                }
            }
        }
    }

    // Infer sound single-block lifetimes for unmarked slots (no LifetimeStart/LifetimeEnd)
    // whose references and derived values stay strictly inside one basic block `bb`, never
    // feed a Phi/terminator/InlineAsm/ICmp/PtrToInt, and never escape past `bb`.
    let mut syn_bad: Vec<bool> = (0..num_slots)
        .map(|si| blocked[si] || stored_away[si] || has_start[si] || has_end[si])
        .collect();
    let has_unmarked = syn_bad.iter().any(|&b| !b);
    let mut syn_bb: Vec<Option<BlockId>> = if has_unmarked {
        vec![None; num_slots]
    } else {
        Vec::new()
    };
    let mut syn_first_mem: Vec<Option<InstId>> = if has_unmarked {
        vec![None; num_slots]
    } else {
        Vec::new()
    };
    let mut syn_last_mem: Vec<Option<InstId>> = if has_unmarked {
        vec![None; num_slots]
    } else {
        Vec::new()
    };

    if has_unmarked {
        let record_bb = |s: SlotId,
                         bb: BlockId,
                         syn_bb: &mut [Option<BlockId>],
                         syn_bad: &mut [bool]| {
            let si = s.index();
            if si >= syn_bad.len() || syn_bad[si] {
                return;
            }
            match syn_bb[si] {
                None => syn_bb[si] = Some(bb),
                Some(prev) if prev != bb => syn_bad[si] = true,
                Some(_) => {}
            }
        };
        let record_mem = |s: SlotId,
                          bb: BlockId,
                          iid: InstId,
                          syn_bb: &mut [Option<BlockId>],
                          syn_first_mem: &mut [Option<InstId>],
                          syn_last_mem: &mut [Option<InstId>],
                          syn_bad: &mut [bool]| {
            let si = s.index();
            if si >= syn_bad.len() || syn_bad[si] {
                return;
            }
            match syn_bb[si] {
                None => syn_bb[si] = Some(bb),
                Some(prev) if prev != bb => {
                    syn_bad[si] = true;
                    return;
                }
                Some(_) => {}
            }
            if syn_first_mem[si].is_none() {
                syn_first_mem[si] = Some(iid);
            }
            syn_last_mem[si] = Some(iid);
        };

        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    // Pure address computations (`AddrOfSlot`, `PtrOffset`, `Bitcast`) do not
                    // access stack memory, so hoisting them into `bb0` must not prevent
                    // single-block lifetime inference when all memory ops sit in one block.
                    Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast => {}
                    Opcode::Select => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &s in slots {
                                    record_bb(s, bb, &mut syn_bb, &mut syn_bad);
                                }
                            }
                        });
                        if inst.result.is_valid()
                            && let Some(slots) = val_slots.get(inst.result.index())
                        {
                            for &s in slots {
                                record_bb(s, bb, &mut syn_bb, &mut syn_bad);
                            }
                        }
                    }
                    Opcode::Phi => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &s in slots {
                                    if s.index() < syn_bad.len() {
                                        syn_bad[s.index()] = true;
                                    }
                                }
                            }
                        });
                        if inst.result.is_valid()
                            && let Some(slots) = val_slots.get(inst.result.index())
                        {
                            for &s in slots {
                                if s.index() < syn_bad.len() {
                                    syn_bad[s.index()] = true;
                                }
                            }
                        }
                    }
                    Opcode::Load
                    | Opcode::Store
                    | Opcode::Memset
                    | Opcode::Memcpy
                    | Opcode::Memmove
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::VecMaskedLoad
                    | Opcode::VecMaskedStore => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &s in slots {
                                    record_mem(
                                        s,
                                        bb,
                                        iid,
                                        &mut syn_bb,
                                        &mut syn_first_mem,
                                        &mut syn_last_mem,
                                        &mut syn_bad,
                                    );
                                }
                            }
                        });
                    }
                    Opcode::Call => {
                        for (arg_idx, &raw) in ops.iter().enumerate() {
                            let v = ValueId::new(raw);
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                let non_cap =
                                    call_arg_non_capturing(func, module, effects, &inst, arg_idx);
                                for &s in slots {
                                    let si = s.index();
                                    if si < syn_bad.len() && !syn_bad[si] {
                                        if escapes[si] == EscapeKind::NoEscape || non_cap {
                                            record_mem(
                                                s,
                                                bb,
                                                iid,
                                                &mut syn_bb,
                                                &mut syn_first_mem,
                                                &mut syn_last_mem,
                                                &mut syn_bad,
                                            );
                                        } else {
                                            syn_bad[si] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &s in slots {
                                    if s.index() < syn_bad.len() {
                                        syn_bad[s.index()] = true;
                                    }
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    let mut syn_selected = vec![false; num_slots];
    let mut candidates: Vec<SlotId> = Vec::new();
    let mut syn_bounds: Vec<Option<(InstId, InstId)>> = vec![None; num_slots];
    let mut syn_starts_at: FxHashMap<InstId, Vec<SlotId>> = FxHashMap::default();
    let mut syn_ends_at: FxHashMap<InstId, Vec<SlotId>> = FxHashMap::default();
    let mut bb_cycle_cache: FxHashMap<BlockId, bool> = FxHashMap::default();
    for si in 0..num_slots {
        if !blocked[si] && has_start[si] {
            candidates.push(SlotId::from_usize(si));
        } else if !syn_bad[si]
            && let Some(bb) = syn_bb.get(si).copied().flatten()
            && let (Some(first_iid), Some(last_iid)) = (syn_first_mem[si], syn_last_mem[si])
        {
            let sid = SlotId::from_usize(si);
            let in_cycle = *bb_cycle_cache
                .entry(bb)
                .or_insert_with(|| block_in_cfg_cycle(cfg, bb, func.blocks.len()));
            if in_cycle
                && !first_mem_unconditionally_kills_slot(
                    func, module, &val_slots, ptr_bytes, sid, first_iid,
                )
            {
                continue;
            }
            syn_selected[si] = true;
            syn_bounds[si] = Some((first_iid, last_iid));
            syn_starts_at.entry(first_iid).or_default().push(sid);
            syn_ends_at.entry(last_iid).or_default().push(sid);
            candidates.push(sid);
        }
    }

    // Also include strictly unmarked (`!has_start && !has_end`), non-blocked slots whose
    // memory accesses span multiple blocks, sit in a CFG cycle without a full kill on entry,
    // or pass through `Invoke` to non-capturing callees. Their interference is computed via
    // sound forward-touched ∩ backward-used-before-kill block+instruction dataflow.
    let mut is_mb_slot = vec![false; num_slots];
    let mut mb_cand: Vec<bool> = (0..num_slots)
        .map(|si| !blocked[si] && !stored_away[si] && !has_start[si] && !has_end[si] && !syn_selected[si])
        .collect();
    for (_, stored) in &stored_into_noescape {
        for &s in stored {
            if s.index() < mb_cand.len() {
                mb_cand[s.index()] = false;
            }
        }
    }
    let mut mb_has_touch = vec![false; num_slots];
    if mb_cand.iter().any(|&b| b) {
        let mark_mb_touch = |v: ValueId,
                             val_slots: &[Vec<SlotId>],
                             mb_cand: &[bool],
                             mb_has_touch: &mut [bool]| {
            if v.is_valid()
                && let Some(slots) = val_slots.get(v.index())
            {
                for &s in slots {
                    let si = s.index();
                    if si < mb_cand.len() && mb_cand[si] {
                        mb_has_touch[si] = true;
                    }
                }
            }
        };
        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::AddrOfSlot
                    | Opcode::PtrOffset
                    | Opcode::Select
                    | Opcode::Phi => {}
                    Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {}
                    Opcode::Load
                    | Opcode::Store
                    | Opcode::Memset
                    | Opcode::Memcpy
                    | Opcode::Memmove
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::VecMaskedLoad
                    | Opcode::VecMaskedStore => {
                        for_each_inst_value_use(func, &inst, |v| {
                            mark_mb_touch(v, &val_slots, &mb_cand, &mut mb_has_touch);
                        });
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let skip = if inst.op == Opcode::Invoke { 2 } else { 0 };
                        for (arg_idx, &raw) in ops.iter().skip(skip).enumerate() {
                            let v = ValueId::new(raw);
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                let non_cap =
                                    call_arg_non_capturing(func, module, effects, &inst, arg_idx);
                                for &s in slots {
                                    let si = s.index();
                                    if si < mb_cand.len() && mb_cand[si] {
                                        if escapes[si] == EscapeKind::NoEscape || non_cap {
                                            mb_has_touch[si] = true;
                                        } else {
                                            mb_cand[si] = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &s in slots {
                                    if s.index() < mb_cand.len() {
                                        mb_cand[s.index()] = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
        }
        for si in 0..num_slots {
            if mb_cand[si] && mb_has_touch[si] {
                is_mb_slot[si] = true;
                candidates.push(SlotId::from_usize(si));
            }
        }
    }
    if candidates.len() < 2 {
        return false;
    }

    // Phase 2: Partition into exact bit-matrix tier (<= 8192) and interval-sweep fallback (> 8192).
    // Multi-block unmarked slots stay strictly in the exact tier (never passed to the
    // single-block interval-sweep fallback).
    let (exact_slots, fallback_slots) = if candidates.len() <= EXACT_MATRIX_LIMIT {
        (candidates, Vec::new())
    } else {
        candidates.sort_unstable_by(|&a, &b| {
            let sa = &func.slots[a.index()];
            let sb = &func.slots[b.index()];
            sb.size
                .cmp(&sa.size)
                .then_with(|| sb.align.cmp(&sa.align))
                .then_with(|| a.raw().cmp(&b.raw()))
        });
        let mut fallback = candidates.split_off(EXACT_MATRIX_LIMIT);
        fallback.retain(|&s| !is_mb_slot[s.index()]);
        (candidates, fallback)
    };

    let mut slot_to_canon: Vec<SlotId> = (0..num_slots).map(SlotId::from_usize).collect();
    let mut merged_mask = vec![false; num_slots];
    let mut canon_meta: Vec<StackSlot> = func.slots.clone();
    let mut redundant_ends: FxHashSet<InstId> = FxHashSet::default();
    let mut any_merged = false;
    // Merged slots that lose their markers because they share space with an unmarked slot.
    let mut unmarked = vec![false; num_slots];

    // Phase 3A: Exact bitset dataflow + triangular bit-matrix coloring for `exact_slots`.
    if exact_slots.len() >= 2 {
        let exact_groups = color_exact_tier(
            func,
            module,
            cfg,
            ptr_bytes,
            &val_slots,
            &exact_slots,
            &is_mb_slot,
            &syn_starts_at,
            &syn_ends_at,
            &mut redundant_ends,
        );
        for g in exact_groups {
            if g.members.len() > 1 {
                any_merged = true;
                canon_meta[g.canon_slot.index()].size = g.size;
                canon_meta[g.canon_slot.index()].align = g.align;
                canon_meta[g.canon_slot.index()].addr_taken = g.addr_taken;
                for &ei in &g.members {
                    let s = exact_slots[ei as usize];
                    slot_to_canon[s.index()] = g.canon_slot;
                    merged_mask[s.index()] = true;
                    unmarked[s.index()] = g.is_mb;
                }
            }
        }
    }

    // Phase 3B: Linear interval-sweep fallback for `fallback_slots` (when total candidates > 8192).
    if fallback_slots.len() >= 2 {
        let fb_groups = color_fallback_tier(
            func,
            cfg,
            &val_slots,
            &fallback_slots,
            &syn_starts_at,
            &syn_ends_at,
            &mut redundant_ends,
        );
        for g in fb_groups {
            if g.members.len() > 1 {
                any_merged = true;
                canon_meta[g.canon_slot.index()].size = g.size;
                canon_meta[g.canon_slot.index()].align = g.align;
                canon_meta[g.canon_slot.index()].addr_taken = g.addr_taken;
                for &fi in &g.members {
                    let s = fallback_slots[fi as usize];
                    slot_to_canon[s.index()] = g.canon_slot;
                    merged_mask[s.index()] = true;
                }
            }
        }
    }

    if !any_merged {
        return false;
    }

    // Phase 4: Compact `func.slots` and rewrite all slot references cleanly.
    let mut new_slots: Vec<StackSlot> = Vec::with_capacity(num_slots);
    let mut old_to_new: Vec<SlotId> = vec![SlotId::INVALID; num_slots];

    for (si, &canon) in slot_to_canon.iter().enumerate() {
        if canon.index() == si {
            old_to_new[si] = SlotId::from_usize(new_slots.len());
            new_slots.push(canon_meta[si].clone());
        }
    }
    for (si, &canon) in slot_to_canon.iter().enumerate() {
        old_to_new[si] = old_to_new[canon.index()];
    }

    let mut sharers = vec![0u32; new_slots.len()];
    for new in &old_to_new {
        sharers[new.index()] += 1;
    }
    let shared_addrs: Vec<ValueId> = func
        .insts
        .iter()
        .filter(|inst| inst.op == Opcode::AddrOfSlot && inst.result.is_valid())
        .filter(|inst| {
            let slot = func.inst_raw_operands(inst).first().map(|&raw| SlotId::new(raw).index());
            slot.and_then(|slot| old_to_new.get(slot)).is_some_and(|new| sharers[new.index()] > 1)
        })
        .map(|inst| inst.result)
        .collect();
    forget_alias_scopes_through(func, shared_addrs);

    // WZIR validates the whole instruction arena, including records unlinked by earlier
    // passes. Retire their slot operands just like Function::compact_aux_tables does.
    for idx in 0..func.insts.len() {
        let inst = func.insts[idx];
        if !matches!(
            inst.op,
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd
        ) {
            continue;
        }
        if func.inst_links[idx].block.is_valid() {
            let (start, len) = operand_pool_span(func, &inst);
            if len == 0 {
                continue;
            }
            let old = SlotId::new(func.operand_pool[start]).index();
            let Some(&new) = old_to_new.get(old) else {
                continue;
            };
            let iid = InstId::from_usize(idx);
            if inst.op != Opcode::AddrOfSlot
                && (unmarked[old] || merged_mask[old] && redundant_ends.contains(&iid))
            {
                func.unlink_inst(iid);
            } else {
                func.operand_pool[start] = new.raw();
                continue;
            }
        }
        let dead = &mut func.insts[idx];
        dead.op = if inst.result.is_valid() {
            Opcode::ConstUndef
        } else {
            Opcode::Unreachable
        };
        dead.flags = InstFlags::NONE;
        dead.ops_start = 0;
        dead.ops_len = 0;
        dead.aux = 0;
    }

    // Materialize explicit LifetimeEnd/LifetimeStart brackets for merged synthetic slots.
    // Insert all LifetimeEnds immediately after `last_mem` BEFORE inserting LifetimeStarts
    // immediately before `first_mem` so adjacent slots `[a..b]` and `[b_next..c]` emit
    // `[a, ..., b, End, Start, b_next, ..., c]` cleanly.
    if !syn_starts_at.is_empty() {
        let merged_syn: Vec<(SlotId, InstId, InstId)> = (0..num_slots)
            .filter_map(|si| {
                if merged_mask[si]
                    && !unmarked[si]
                    && let Some((first_iid, last_iid)) = syn_bounds[si]
                {
                    Some((old_to_new[si], first_iid, last_iid))
                } else {
                    None
                }
            })
            .collect();
        for &(new_slot, _, last_iid) in &merged_syn {
            let (ops_start, ops_len) = func.push_operands(&[new_slot.raw()]);
            let end_inst = Inst {
                op: Opcode::LifetimeEnd,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            };
            let after = func.inst_links[last_iid.index()].next;
            if after.is_valid() {
                func.insert_inst_before(after, end_inst);
            } else {
                let bb = func.inst_links[last_iid.index()].block;
                func.append_inst(bb, end_inst);
            }
        }
        for &(new_slot, first_iid, _) in &merged_syn {
            let (ops_start, ops_len) = func.push_operands(&[new_slot.raw()]);
            let start_inst = Inst {
                op: Opcode::LifetimeStart,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            };
            func.insert_inst_before(first_iid, start_inst);
        }
    }

    func.slots = new_slots;

    true
}

// ---------------------------------------------------------------------------
// Exact Bitset Dataflow & Triangular Bit-Matrix Coloring (`S <= 8,192`)
// ---------------------------------------------------------------------------

struct TriangularBitMatrix {
    n: usize,
    row_offsets: Vec<usize>,
    data: Vec<u64>,
    degree: Vec<u32>,
}

impl TriangularBitMatrix {
    fn new(n: usize) -> Self {
        let mut row_offsets = Vec::with_capacity(n + 1);
        let mut total_words = 0usize;
        for i in 0..n {
            row_offsets.push(total_words);
            total_words += i.div_ceil(64);
        }
        row_offsets.push(total_words);
        Self {
            n,
            row_offsets,
            data: vec![0u64; total_words],
            degree: vec![0u32; n],
        }
    }

    #[inline]
    fn has_edge(&self, a: usize, b: usize) -> bool {
        if a == b {
            return false;
        }
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        let base = self.row_offsets[hi];
        let word = self.data[base + (lo >> 6)];
        ((word >> (lo & 63)) & 1) != 0
    }

    #[inline]
    fn add_edge_ordered(&mut self, hi: usize, lo: usize) {
        debug_assert!(hi > lo && hi < self.n);
        let idx = self.row_offsets[hi] + (lo >> 6);
        let mask = 1u64 << (lo & 63);
        if (self.data[idx] & mask) == 0 {
            self.data[idx] |= mask;
            self.degree[hi] = self.degree[hi].saturating_add(1);
            self.degree[lo] = self.degree[lo].saturating_add(1);
        }
    }

    /// Adds interference edges between slot `a` and every slot `b != a` set in `live`.
    ///
    /// Uses word-parallel OR for all `b < a` (at most 128 word ops for `S = 8,192`)
    /// and trailing-zero iteration for active bits `b > a`.
    fn add_live_interferences(&mut self, a: usize, live: &[u64]) {
        // 1. Word-parallel OR for all `b < a` directly into row `a`.
        let row_start = self.row_offsets[a];
        let row_words = self.row_offsets[a + 1] - row_start;
        if row_words > 0 {
            let last_word_idx = row_words - 1;
            let rem_bits = a & 63;
            let last_mask = if rem_bits == 0 {
                u64::MAX
            } else {
                (1u64 << rem_bits) - 1
            };
            for (w, &live_word) in live.iter().enumerate().take(row_words) {
                let masked = if w == last_word_idx {
                    live_word & last_mask
                } else {
                    live_word
                };
                if masked == 0 {
                    continue;
                }
                let cell = &mut self.data[row_start + w];
                let mut added = masked & !*cell;
                if added != 0 {
                    *cell |= added;
                    self.degree[a] = self.degree[a].saturating_add(added.count_ones());
                    let base_bit = w << 6;
                    while added != 0 {
                        let tz = added.trailing_zeros() as usize;
                        let b = base_bit + tz;
                        self.degree[b] = self.degree[b].saturating_add(1);
                        added &= added - 1;
                    }
                }
            }
        }

        // 2. Set bit `a` in row `b` for every active `b > a`.
        let start_w = a >> 6;
        let bit_in_w = a & 63;
        for (w, &live_word) in live.iter().enumerate().skip(start_w) {
            let mut word = if w == start_w {
                if bit_in_w == 63 {
                    0
                } else {
                    live_word & (!0u64 << (bit_in_w + 1))
                }
            } else {
                live_word
            };
            let base_bit = w << 6;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let b = base_bit + tz;
                if b < self.n {
                    self.add_edge_ordered(b, a);
                }
                word &= word - 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn color_exact_tier(
    func: &Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    ptr_bytes: u32,
    val_slots: &[Vec<SlotId>],
    exact_slots: &[SlotId],
    is_mb_slot: &[bool],
    syn_starts_at: &FxHashMap<InstId, Vec<SlotId>>,
    syn_ends_at: &FxHashMap<InstId, Vec<SlotId>>,
    redundant_ends: &mut FxHashSet<InstId>,
) -> Vec<ColorGroup> {
    let s_count = exact_slots.len();
    let words = s_count.div_ceil(64);
    let num_blocks = func.blocks.len();

    let mut slot_to_exact = vec![u32::MAX; func.slots.len()];
    let mut is_mb_exact = vec![false; s_count];
    let mut has_mb = false;
    for (ei, &sid) in exact_slots.iter().enumerate() {
        slot_to_exact[sid.index()] = ei as u32;
        if is_mb_slot.get(sid.index()).copied().unwrap_or(false) {
            is_mb_exact[ei] = true;
            has_mb = true;
        }
    }

    let last_word_mask = {
        let rem = s_count & 63;
        if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        }
    };

    // Per-block GEN/KILL transfer summaries for forward lifetime dataflow.
    let mut gen_bits = vec![vec![0u64; words]; num_blocks];
    let mut kill = vec![vec![0u64; words]; num_blocks];

    for &bb in cfg.rpo() {
        let bi = bb.index();
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX {
                                set_bit(&mut gen_bits[bi], ei as usize);
                                clear_bit(&mut kill[bi], ei as usize);
                            }
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX {
                                clear_bit(&mut gen_bits[bi], ei as usize);
                                set_bit(&mut kill[bi], ei as usize);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Iterative forward dataflow for `may_live` (union) and `must_live` (intersection).
    let mut may_in = vec![vec![0u64; words]; num_blocks];
    let mut may_out = vec![vec![0u64; words]; num_blocks];

    let mut must_in = vec![vec![0u64; words]; num_blocks];
    let mut must_out = vec![vec![u64::MAX; words]; num_blocks];
    // Entry block `bb0` starts with all explicit-lifetime slots dead (`born_live == false`).
    if words > 0 {
        for bits in &mut must_out {
            bits[words - 1] &= last_word_mask;
        }
    }
    must_out[0].copy_from_slice(&gen_bits[0]);
    may_out[0].copy_from_slice(&gen_bits[0]);

    let mut new_in = vec![0u64; words];
    let mut new_out = vec![0u64; words];

    // Solve `may_live` fixed point.
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in cfg.rpo() {
            let bi = bb.index();
            if bi == 0 {
                continue;
            }
            new_in.fill(0);
            for &pred in cfg.preds(bb) {
                if !cfg.is_reachable(pred) {
                    continue;
                }
                let pi = pred.index();
                for (dst, &src) in new_in.iter_mut().zip(&may_out[pi]) {
                    *dst |= src;
                }
            }
            for (((dst, &in_w), &k_w), &g_w) in new_out
                .iter_mut()
                .zip(&new_in)
                .zip(&kill[bi])
                .zip(&gen_bits[bi])
            {
                *dst = (in_w & !k_w) | g_w;
            }
            if new_in != may_in[bi] {
                may_in[bi].copy_from_slice(&new_in);
            }
            if new_out != may_out[bi] {
                may_out[bi].copy_from_slice(&new_out);
                changed = true;
            }
        }
    }

    // Solve `must_live` fixed point.
    changed = true;
    while changed {
        changed = false;
        for &bb in cfg.rpo() {
            let bi = bb.index();
            if bi == 0 {
                continue;
            }
            let mut has_pred = false;
            for &pred in cfg.preds(bb) {
                if !cfg.is_reachable(pred) {
                    continue;
                }
                let pi = pred.index();
                if !has_pred {
                    new_in.copy_from_slice(&must_out[pi]);
                    has_pred = true;
                } else {
                    for (dst, &src) in new_in.iter_mut().zip(&must_out[pi]) {
                        *dst &= src;
                    }
                }
            }
            if !has_pred {
                new_in.fill(0);
            }
            for (((dst, &in_w), &k_w), &g_w) in new_out
                .iter_mut()
                .zip(&new_in)
                .zip(&kill[bi])
                .zip(&gen_bits[bi])
            {
                *dst = (in_w & !k_w) | g_w;
            }
            if new_in != must_in[bi] {
                must_in[bi].copy_from_slice(&new_in);
            }
            if new_out != must_out[bi] {
                must_out[bi].copy_from_slice(&new_out);
                changed = true;
            }
        }
    }

    // Defensive verification: every memory access to slot `s` must occur while `s` is `must_live`,
    // and no colorable slot may remain `may_live` at a function exit.
    let mut exact_valid = vec![true; s_count];
    let mut cur_may = vec![0u64; words];
    let mut cur_must = vec![0u64; words];

    for &bb in cfg.rpo() {
        let bi = bb.index();
        cur_may.copy_from_slice(&may_in[bi]);
        cur_must.copy_from_slice(&must_in[bi]);

        for iid in func.block_insts(bb) {
            if let Some(starts) = syn_starts_at.get(&iid) {
                for &sid in starts {
                    if sid.index() < slot_to_exact.len() {
                        let ei = slot_to_exact[sid.index()];
                        if ei != u32::MAX {
                            set_bit(&mut cur_may, ei as usize);
                            set_bit(&mut cur_must, ei as usize);
                        }
                    }
                }
            }
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = ops.first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX {
                                set_bit(&mut cur_may, ei as usize);
                                set_bit(&mut cur_must, ei as usize);
                            }
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = ops.first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX {
                                if !test_bit(&cur_must, ei as usize) {
                                    redundant_ends.insert(iid);
                                }
                                clear_bit(&mut cur_may, ei as usize);
                                clear_bit(&mut cur_must, ei as usize);
                            }
                        }
                    }
                }
                Opcode::TailCall => {
                    invalidate_live_bits(&cur_may, &mut exact_valid);
                }
                // `Return`, `Resume`, and `Unreachable` destroy or terminate the current frame,
                // so a slot with valid explicit start/end on normal paths that omits `LifetimeEnd`
                // on an early-return or unwind exit remains safe (while still interfering with
                // every slot started along that exit path).
                Opcode::Return | Opcode::Resume | Opcode::Unreachable => {}
                Opcode::CleanupRet if !inst.flags.contains(wz_ir::InstFlags::HAS_UNWIND_DEST) => {
                    invalidate_live_bits(&cur_may, &mut exact_valid);
                }
                _ => {
                    for ptr_val in mem_access_ptr_operands(func, &inst) {
                        if ptr_val.is_valid()
                            && let Some(slots) = val_slots.get(ptr_val.index())
                        {
                            for &sid in slots {
                                let ei = slot_to_exact[sid.index()];
                                if ei != u32::MAX
                                    && !is_mb_exact[ei as usize]
                                    && !test_bit(&cur_must, ei as usize)
                                {
                                    exact_valid[ei as usize] = false;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ends) = syn_ends_at.get(&iid) {
                for &sid in ends {
                    if sid.index() < slot_to_exact.len() {
                        let ei = slot_to_exact[sid.index()];
                        if ei != u32::MAX {
                            clear_bit(&mut cur_may, ei as usize);
                            clear_bit(&mut cur_must, ei as usize);
                        }
                    }
                }
            }
        }
    }

    let valid_indices: Vec<usize> = (0..s_count).filter(|&i| exact_valid[i]).collect();
    if valid_indices.len() < 2 {
        return Vec::new();
    }

    // Build a mask of valid exact slots so invalid slots never pollute interference edges.
    let mut valid_mask = vec![0u64; words];
    for &ei in &valid_indices {
        set_bit(&mut valid_mask, ei);
    }

    // Optional exact forward-touched ∩ backward-used-before-kill liveness for strictly
    // unmarked multi-block slots (`is_mb_exact`).
    //
    // A multi-block unmarked slot that is ONLY written via exact offset-0 `ParamKind::SRet`
    // direct `Call`/`Invoke` arguments to a SINGLE callee `FuncId` (never written via
    // `Store`/`Memcpy`-dst/`Memmove`-dst/`Memset`/atomics, never passed as a non-`SRet` arg
    // or duplicated in the same call, and never written by a second distinct `SRet` callee
    // that could initialize only a shorter prefix) cannot carry partial-field state across
    // an `SRet` call, so that `SRet` call/normal-edge `Invoke` soundly kills prior liveness
    // of the slot across loop iterations (e.g. `User::visit_map`).
    let (fwd_in, bwd_in, bwd_out, mb_block_events, sret_invoke_kills) = if has_mb {
        let exact_sret_callee = |inst: &Inst, arg_idx: usize, v: ValueId, sid: SlotId| -> Option<wz_ir::FuncId> {
            let cd = func.aux_calls.get(inst.aux as usize)?;
            let CallTarget::Direct(callee) = cd.target else {
                return None;
            };
            let sig = if callee == func.id {
                Some(&func.sig)
            } else {
                module.and_then(|m| m.func_signature(callee))
            };
            (sig.is_some_and(|s| s.param_attr(arg_idx).kind == ParamKind::SRet)
                && is_exact_offset0_slot_ptr(func, v, sid))
            .then_some(callee)
        };
        let mut sret_kill_eligible: Vec<bool> = (0..s_count)
            .map(|ei| is_mb_exact[ei] && func.slots[exact_slots[ei].index()].size > 0)
            .collect();
        let mut sret_callee: Vec<Option<wz_ir::FuncId>> = vec![None; s_count];
        let mut seen_call_sret: Vec<usize> = Vec::new();
        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Phi | Opcode::Select => {}
                    Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {}
                    Opcode::Load | Opcode::AtomicLoad | Opcode::VecMaskedLoad => {}
                    Opcode::Memcpy | Opcode::Memmove => {
                        for idx in [0usize, 2usize] {
                            if let Some(&raw) = ops.get(idx) {
                                let v = ValueId::new(raw);
                                if v.is_valid()
                                    && let Some(slots) = val_slots.get(v.index())
                                {
                                    for &sid in slots {
                                        let ei = slot_to_exact[sid.index()];
                                        if ei != u32::MAX {
                                            sret_kill_eligible[ei as usize] = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                            && let Some(tok) = cd.funclet
                            && tok.is_valid()
                            && let Some(slots) = val_slots.get(tok.index())
                        {
                            for &sid in slots {
                                let ei = slot_to_exact[sid.index()];
                                if ei != u32::MAX {
                                    sret_kill_eligible[ei as usize] = false;
                                }
                            }
                        }
                        let skip = if inst.op == Opcode::Invoke { 2 } else { 0 };
                        seen_call_sret.clear();
                        for (arg_idx, &raw) in ops.iter().skip(skip).enumerate() {
                            let v = ValueId::new(raw);
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &sid in slots {
                                    let ei = slot_to_exact[sid.index()];
                                    if ei == u32::MAX || !sret_kill_eligible[ei as usize] {
                                        continue;
                                    }
                                    let ei_u = ei as usize;
                                    if seen_call_sret.contains(&ei_u) {
                                        sret_kill_eligible[ei_u] = false;
                                    } else if let Some(callee) =
                                        exact_sret_callee(&inst, arg_idx, v, sid)
                                    {
                                        match sret_callee[ei_u] {
                                            None => {
                                                sret_callee[ei_u] = Some(callee);
                                                seen_call_sret.push(ei_u);
                                            }
                                            Some(prev) if prev == callee => {
                                                seen_call_sret.push(ei_u);
                                            }
                                            Some(_) => {
                                                sret_kill_eligible[ei_u] = false;
                                            }
                                        }
                                    } else {
                                        sret_kill_eligible[ei_u] = false;
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid()
                                && let Some(slots) = val_slots.get(v.index())
                            {
                                for &sid in slots {
                                    let ei = slot_to_exact[sid.index()];
                                    if ei != u32::MAX {
                                        sret_kill_eligible[ei as usize] = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
        }
        let is_exact_sret_kill = |inst: &Inst, sid: SlotId| -> bool {
            let skip = match inst.op {
                Opcode::Call => 0,
                Opcode::Invoke => 2,
                _ => return false,
            };
            let ops = func.inst_raw_operands(inst);
            ops.iter().skip(skip).enumerate().any(|(arg_idx, &raw)| {
                let v = ValueId::new(raw);
                v.is_valid() && exact_sret_callee(inst, arg_idx, v, sid).is_some()
            })
        };

        let mut fwd_gen = vec![vec![0u64; words]; num_blocks];
        let mut bwd_gen = vec![vec![0u64; words]; num_blocks];
        let mut bwd_kill = vec![vec![0u64; words]; num_blocks];
        let mut sret_invoke_kills: Vec<Vec<(usize, BlockId, BlockId)>> =
            vec![Vec::new(); num_blocks];
        type MbBlockEvent = (InstId, Vec<(usize, bool)>);
        let mut mb_block_events: Vec<Vec<MbBlockEvent>> =
            vec![Vec::new(); num_blocks];
        let mut seen_in_inst: Vec<usize> = Vec::new();
        for &bb in cfg.rpo() {
            let bi = bb.index();
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                seen_in_inst.clear();
                for ptr_val in mem_access_ptr_operands(func, &inst) {
                    if ptr_val.is_valid()
                        && let Some(slots) = val_slots.get(ptr_val.index())
                    {
                        for &sid in slots {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX && is_mb_exact[ei as usize] {
                                let ei_u = ei as usize;
                                if !seen_in_inst.contains(&ei_u) {
                                    seen_in_inst.push(ei_u);
                                }
                            }
                        }
                    }
                }
                if seen_in_inst.is_empty() {
                    continue;
                }
                let mut touches = Vec::with_capacity(seen_in_inst.len());
                for &ei_u in &seen_in_inst {
                    let sid = exact_slots[ei_u];
                    let is_kill = if inst.op == Opcode::Invoke {
                        let ops = func.inst_raw_operands(&inst);
                        if sret_kill_eligible[ei_u]
                            && ops.len() >= 2
                            && is_exact_sret_kill(&inst, sid)
                        {
                            sret_invoke_kills[bi].push((
                                ei_u,
                                BlockId::new(ops[0]),
                                BlockId::new(ops[1]),
                            ));
                        }
                        false
                    } else if sret_kill_eligible[ei_u] && is_exact_sret_kill(&inst, sid) {
                        true
                    } else {
                        first_mem_unconditionally_kills_slot(
                            func, module, val_slots, ptr_bytes, sid, iid,
                        )
                    };
                    set_bit(&mut fwd_gen[bi], ei_u);
                    touches.push((ei_u, is_kill));
                }
                mb_block_events[bi].push((iid, touches));
            }
            for (ev_i, (_, touches)) in mb_block_events[bi].iter().enumerate().rev() {
                let is_last_ev = ev_i + 1 == mb_block_events[bi].len();
                for &(ei_u, is_kill) in touches {
                    if is_last_ev
                        && !sret_invoke_kills[bi].is_empty()
                        && sret_invoke_kills[bi].iter().any(|&(k, _, _)| k == ei_u)
                    {
                        continue;
                    }
                    if is_kill {
                        clear_bit(&mut bwd_gen[bi], ei_u);
                        set_bit(&mut bwd_kill[bi], ei_u);
                    } else {
                        set_bit(&mut bwd_gen[bi], ei_u);
                        clear_bit(&mut bwd_kill[bi], ei_u);
                    }
                }
            }
        }

        let mut fwd_in = vec![vec![0u64; words]; num_blocks];
        let mut fwd_out = vec![vec![0u64; words]; num_blocks];
        fwd_out[0].copy_from_slice(&fwd_gen[0]);
        let mut f_changed = true;
        while f_changed {
            f_changed = false;
            for &bb in cfg.rpo() {
                let bi = bb.index();
                if bi == 0 {
                    continue;
                }
                new_in.fill(0);
                for &pred in cfg.preds(bb) {
                    if !cfg.is_reachable(pred) {
                        continue;
                    }
                    let pi = pred.index();
                    for (dst, &src) in new_in.iter_mut().zip(&fwd_out[pi]) {
                        *dst |= src;
                    }
                }
                for (dst, (&in_w, &g_w)) in new_out
                    .iter_mut()
                    .zip(new_in.iter().zip(&fwd_gen[bi]))
                {
                    *dst = in_w | g_w;
                }
                if new_in != fwd_in[bi] {
                    fwd_in[bi].copy_from_slice(&new_in);
                }
                if new_out != fwd_out[bi] {
                    fwd_out[bi].copy_from_slice(&new_out);
                    f_changed = true;
                }
            }
        }

        let mut bwd_in = vec![vec![0u64; words]; num_blocks];
        let mut bwd_out = vec![vec![0u64; words]; num_blocks];
        let mut adj_out = vec![0u64; words];
        let mut b_changed = true;
        while b_changed {
            b_changed = false;
            for &bb in cfg.rpo().iter().rev() {
                let bi = bb.index();
                new_out.fill(0);
                for &succ in cfg.succs(bb) {
                    if !cfg.is_reachable(succ) {
                        continue;
                    }
                    let si = succ.index();
                    for (dst, &src) in new_out.iter_mut().zip(&bwd_in[si]) {
                        *dst |= src;
                    }
                }
                adj_out.copy_from_slice(&new_out);
                for &(ei_u, _norm_bb, unwind_bb) in &sret_invoke_kills[bi] {
                    if !(cfg.is_reachable(unwind_bb) && test_bit(&bwd_in[unwind_bb.index()], ei_u))
                    {
                        clear_bit(&mut adj_out, ei_u);
                    }
                }
                for (((dst, &out_w), &k_w), &g_w) in new_in
                    .iter_mut()
                    .zip(&adj_out)
                    .zip(&bwd_kill[bi])
                    .zip(&bwd_gen[bi])
                {
                    *dst = (out_w & !k_w) | g_w;
                }
                if new_out != bwd_out[bi] {
                    bwd_out[bi].copy_from_slice(&new_out);
                }
                if new_in != bwd_in[bi] {
                    bwd_in[bi].copy_from_slice(&new_in);
                    b_changed = true;
                }
            }
        }

        (fwd_in, bwd_in, bwd_out, mb_block_events, sret_invoke_kills)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    // Build triangular interference matrix via linear sweep over reachable blocks.
    let mut matrix = TriangularBitMatrix::new(s_count);
    let mut live = vec![0u64; words];
    let mut bwd_cur = if has_mb { vec![0u64; words] } else { Vec::new() };
    let mut mb_after_bits: Vec<Vec<(usize, bool)>> = Vec::new();

    for &bb in cfg.rpo() {
        let bi = bb.index();
        for ((dst, &m_w), &v_w) in live.iter_mut().zip(&may_in[bi]).zip(&valid_mask) {
            *dst = m_w & v_w;
        }
        if has_mb {
            for ((dst, &f_w), &b_w) in live.iter_mut().zip(&fwd_in[bi]).zip(&bwd_in[bi]) {
                *dst |= f_w & b_w;
            }
            let events = &mb_block_events[bi];
            mb_after_bits.clear();
            if !events.is_empty() {
                bwd_cur.copy_from_slice(&bwd_out[bi]);
                mb_after_bits.resize(events.len(), Vec::new());
                for (ev_i, (_, touches)) in events.iter().enumerate().rev() {
                    let after_vec = &mut mb_after_bits[ev_i];
                    after_vec.reserve(touches.len());
                    for &(ei_u, _) in touches {
                        after_vec.push((ei_u, test_bit(&bwd_cur, ei_u)));
                    }
                    let is_last_ev = ev_i + 1 == events.len();
                    for &(ei_u, is_kill) in touches {
                        if is_last_ev
                            && let Some(&(_, _norm_bb, unwind_bb)) = sret_invoke_kills[bi]
                                .iter()
                                .find(|&&(k, _, _)| k == ei_u)
                        {
                            if cfg.is_reachable(unwind_bb)
                                && test_bit(&bwd_in[unwind_bb.index()], ei_u)
                            {
                                set_bit(&mut bwd_cur, ei_u);
                            } else {
                                clear_bit(&mut bwd_cur, ei_u);
                            }
                        } else if is_kill {
                            clear_bit(&mut bwd_cur, ei_u);
                        } else {
                            set_bit(&mut bwd_cur, ei_u);
                        }
                    }
                }
            }
        }

        let mut mb_ev_idx = 0usize;
        for iid in func.block_insts(bb) {
            if let Some(starts) = syn_starts_at.get(&iid) {
                for &sid in starts {
                    if sid.index() < slot_to_exact.len() {
                        let ei = slot_to_exact[sid.index()];
                        if ei != u32::MAX && exact_valid[ei as usize] {
                            let a = ei as usize;
                            matrix.add_live_interferences(a, &live);
                            set_bit(&mut live, a);
                        }
                    }
                }
            }
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX && exact_valid[ei as usize] {
                                let a = ei as usize;
                                matrix.add_live_interferences(a, &live);
                                set_bit(&mut live, a);
                            }
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_exact.len() {
                            let ei = slot_to_exact[sid.index()];
                            if ei != u32::MAX && exact_valid[ei as usize] {
                                clear_bit(&mut live, ei as usize);
                            }
                        }
                    }
                }
                _ => {}
            }
            if has_mb
                && mb_ev_idx < mb_block_events[bi].len()
                && mb_block_events[bi][mb_ev_idx].0 == iid
            {
                let after = &mb_after_bits[mb_ev_idx];
                // Interfere every mb slot touched by `iid` against all live slots and each other
                // (even for dead stores, so `iid` never clobbers another live slot).
                for &(ei_u, _) in after {
                    matrix.add_live_interferences(ei_u, &live);
                    set_bit(&mut live, ei_u);
                }
                for &(ei_u, is_live_after) in after {
                    if is_live_after {
                        set_bit(&mut live, ei_u);
                    } else {
                        clear_bit(&mut live, ei_u);
                    }
                }
                mb_ev_idx += 1;
            }
            if let Some(ends) = syn_ends_at.get(&iid) {
                for &sid in ends {
                    if sid.index() < slot_to_exact.len() {
                        let ei = slot_to_exact[sid.index()];
                        if ei != u32::MAX && exact_valid[ei as usize] {
                            clear_bit(&mut live, ei as usize);
                        }
                    }
                }
            }
        }
    }

    // Greedy size-first coloring: sort by `(size DESC, align DESC, degree DESC, slot_id ASC)`.
    let mut order = valid_indices;
    order.sort_unstable_by(|&a, &b| {
        let sa = &func.slots[exact_slots[a].index()];
        let sb = &func.slots[exact_slots[b].index()];
        sb.size
            .cmp(&sa.size)
            .then_with(|| sb.align.cmp(&sa.align))
            .then_with(|| matrix.degree[b].cmp(&matrix.degree[a]))
            .then_with(|| exact_slots[a].raw().cmp(&exact_slots[b].raw()))
    });

    let mut groups: Vec<ColorGroup> = Vec::new();
    for ei in order {
        let sid = exact_slots[ei];
        let slot = &func.slots[sid.index()];
        let deg = matrix.degree[ei];
        let ei_is_mb = is_mb_exact[ei];

        let mut best_group: Option<(usize, u32)> = None;
        for (gi, g) in groups.iter().enumerate() {
            let waste = g.size.abs_diff(slot.size);
            if let Some((_, best_waste)) = best_group
                && waste >= best_waste
            {
                continue;
            }
            let fits = if deg == 0 {
                true
            } else {
                g.members.iter().all(|&m| !matrix.has_edge(ei, m as usize))
            };
            if fits {
                best_group = Some((gi, waste));
                if waste == 0 {
                    break;
                }
            }
        }

        if let Some((gi, _)) = best_group {
            let g = &mut groups[gi];
            g.size = g.size.max(slot.size);
            g.align = g.align.max(slot.align);
            g.addr_taken |= slot.addr_taken;
            g.is_mb |= ei_is_mb;
            g.members.push(ei as u32);
        } else {
            groups.push(ColorGroup {
                canon_slot: sid,
                size: slot.size,
                align: slot.align,
                addr_taken: slot.addr_taken,
                is_mb: ei_is_mb,
                members: vec![ei as u32],
            });
        }
    }

    groups
}

// ---------------------------------------------------------------------------
// Linear Interval-Sweep Fallback (`S > 8,192`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct FallbackInterval {
    fb_idx: u32,
    start: u32,
    end: u32,
}

fn color_fallback_tier(
    func: &Function,
    cfg: &CfgInfo,
    val_slots: &[Vec<SlotId>],
    fallback_slots: &[SlotId],
    syn_starts_at: &FxHashMap<InstId, Vec<SlotId>>,
    syn_ends_at: &FxHashMap<InstId, Vec<SlotId>>,
    redundant_ends: &mut FxHashSet<InstId>,
) -> Vec<ColorGroup> {
    let f_count = fallback_slots.len();
    let mut slot_to_fb = vec![u32::MAX; func.slots.len()];
    for (fi, &sid) in fallback_slots.iter().enumerate() {
        slot_to_fb[sid.index()] = fi as u32;
    }

    // Track single-block well-formed lifetimes in linear RPO instruction coordinates.
    let mut owner_block: Vec<Option<BlockId>> = vec![None; f_count];
    let mut valid = vec![true; f_count];
    let mut is_syn = vec![false; f_count];
    let mut cur_live = vec![false; f_count];
    let mut first_start = vec![u32::MAX; f_count];
    let mut last_end = vec![0u32; f_count];
    let mut active_in_block: Vec<usize> = Vec::new();

    let mut pos: u32 = 0;
    for &bb in cfg.rpo() {
        active_in_block.clear();

        for iid in func.block_insts(bb) {
            if let Some(starts) = syn_starts_at.get(&iid) {
                for &sid in starts {
                    if sid.index() < slot_to_fb.len() {
                        let fi = slot_to_fb[sid.index()];
                        if fi != u32::MAX {
                            let idx = fi as usize;
                            is_syn[idx] = true;
                            match owner_block[idx] {
                                None => owner_block[idx] = Some(bb),
                                Some(prev) if prev != bb => valid[idx] = false,
                                _ => {}
                            }
                            if !cur_live[idx] {
                                cur_live[idx] = true;
                                active_in_block.push(idx);
                            }
                            if pos < first_start[idx] {
                                first_start[idx] = pos;
                            }
                        }
                    }
                }
            }
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = ops.first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_fb.len() {
                            let fi = slot_to_fb[sid.index()];
                            if fi != u32::MAX {
                                let idx = fi as usize;
                                match owner_block[idx] {
                                    None => owner_block[idx] = Some(bb),
                                    Some(prev) if prev != bb => valid[idx] = false,
                                    _ => {}
                                }
                                if !cur_live[idx] {
                                    cur_live[idx] = true;
                                    active_in_block.push(idx);
                                }
                                if pos < first_start[idx] {
                                    first_start[idx] = pos;
                                }
                            }
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = ops.first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < slot_to_fb.len() {
                            let fi = slot_to_fb[sid.index()];
                            if fi != u32::MAX {
                                let idx = fi as usize;
                                match owner_block[idx] {
                                    None => owner_block[idx] = Some(bb),
                                    Some(prev) if prev != bb => valid[idx] = false,
                                    _ => {}
                                }
                                if !cur_live[idx] {
                                    redundant_ends.insert(iid);
                                } else {
                                    cur_live[idx] = false;
                                }
                                if pos > last_end[idx] {
                                    last_end[idx] = pos;
                                }
                            }
                        }
                    }
                }
                _ => {
                    for ptr_val in mem_access_ptr_operands(func, &inst) {
                        if ptr_val.is_valid()
                            && let Some(slots) = val_slots.get(ptr_val.index())
                        {
                            for &sid in slots {
                                let fi = slot_to_fb[sid.index()];
                                if fi != u32::MAX {
                                    let idx = fi as usize;
                                    match owner_block[idx] {
                                        None => owner_block[idx] = Some(bb),
                                        Some(prev) if prev != bb => valid[idx] = false,
                                        _ => {}
                                    }
                                    if !cur_live[idx] {
                                        valid[idx] = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ends) = syn_ends_at.get(&iid) {
                for &sid in ends {
                    if sid.index() < slot_to_fb.len() {
                        let fi = slot_to_fb[sid.index()];
                        if fi != u32::MAX {
                            let idx = fi as usize;
                            match owner_block[idx] {
                                None => owner_block[idx] = Some(bb),
                                Some(prev) if prev != bb => valid[idx] = false,
                                _ => {}
                            }
                            cur_live[idx] = false;
                            if pos > last_end[idx] {
                                last_end[idx] = pos;
                            }
                        }
                    }
                }
            }
            pos = pos.saturating_add(1);
        }

        // Any fallback slot still live at block exit is conservatively uncolorable.
        for &idx in &active_in_block {
            if cur_live[idx] {
                valid[idx] = false;
                cur_live[idx] = false;
            }
        }
    }

    let mut intervals: Vec<FallbackInterval> = Vec::new();
    for fi in 0..f_count {
        if valid[fi] && (first_start[fi] < last_end[fi] || (is_syn[fi] && first_start[fi] != u32::MAX))
        {
            intervals.push(FallbackInterval {
                fb_idx: fi as u32,
                start: first_start[fi],
                end: last_end[fi],
            });
        }
    }
    if intervals.len() < 2 {
        return Vec::new();
    }

    intervals.sort_unstable_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| {
                let sa = &func.slots[fallback_slots[a.fb_idx as usize].index()];
                let sb = &func.slots[fallback_slots[b.fb_idx as usize].index()];
                sb.size.cmp(&sa.size)
            })
    });

    let mut groups: Vec<ColorGroup> = Vec::new();
    let mut active: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let mut free_by_size: BTreeMap<u32, Vec<usize>> = BTreeMap::new();

    for iv in intervals {
        while let Some(&Reverse((g_end, gi))) = active.peek() {
            if g_end < iv.start {
                active.pop();
                free_by_size.entry(groups[gi].size).or_default().push(gi);
            } else {
                break;
            }
        }

        let sid = fallback_slots[iv.fb_idx as usize];
        let slot = &func.slots[sid.index()];

        // Pick the free group whose size minimizes `abs(group.size - slot.size)` in O(log G).
        let chosen_size = {
            let lo = free_by_size.range(..=slot.size).next_back().map(|(&k, _)| k);
            let hi = free_by_size.range(slot.size..).next().map(|(&k, _)| k);
            match (lo, hi) {
                (Some(a), Some(b)) => {
                    if a.abs_diff(slot.size) <= b.abs_diff(slot.size) {
                        Some(a)
                    } else {
                        Some(b)
                    }
                }
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        };

        let gi = if let Some(sz_key) = chosen_size {
            let list = free_by_size.get_mut(&sz_key).unwrap();
            let gi = list.pop().unwrap();
            if list.is_empty() {
                free_by_size.remove(&sz_key);
            }
            let g = &mut groups[gi];
            g.size = g.size.max(slot.size);
            g.align = g.align.max(slot.align);
            g.addr_taken |= slot.addr_taken;
            g.members.push(iv.fb_idx);
            gi
        } else {
            let gi = groups.len();
            groups.push(ColorGroup {
                canon_slot: sid,
                size: slot.size,
                align: slot.align,
                addr_taken: slot.addr_taken,
                is_mb: false,
                members: vec![iv.fb_idx],
            });
            gi
        };

        active.push(Reverse((iv.end, gi)));
    }

    groups
}

// ---------------------------------------------------------------------------
// Pointer Provenance & Bitset Helpers
// ---------------------------------------------------------------------------

fn compute_value_slot_origins(
    func: &Function,
    cfg: &CfgInfo,
) -> (Vec<Vec<SlotId>>, Vec<bool>) {
    let num_vals = func.values.len();
    let num_slots = func.slots.len();
    let mut val_slots: Vec<Vec<SlotId>> = vec![Vec::new(); num_vals];
    let mut may_be_non_slot = vec![true; num_vals];

    let mut insts: Vec<InstId> = Vec::new();
    for &bb in cfg.rpo() {
        insts.extend(func.block_insts(bb));
    }

    for &iid in &insts {
        let inst = func.insts[iid.index()];
        if inst.result.is_invalid() || inst.result.index() >= num_vals {
            continue;
        }
        let dst = inst.result.index();
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        push_unique_slot(&mut val_slots[dst], s);
                        may_be_non_slot[dst] = false;
                    }
                }
            }
            Opcode::PtrOffset => {
                if !func.inst_raw_operands(&inst).is_empty() {
                    may_be_non_slot[dst] = false;
                }
            }
            Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                if let Some(&src) = func.inst_raw_operands(&inst).first()
                    && func.value_type(ValueId::new(src)) == Some(TypeId::PTR)
                {
                    may_be_non_slot[dst] = false;
                }
            }
            Opcode::Select
                if inst.ops_len >= 3 && func.value_type(inst.result) == Some(TypeId::PTR) =>
            {
                may_be_non_slot[dst] = false;
            }
            Opcode::Phi
                if inst.ops_len >= 2 && func.value_type(inst.result) == Some(TypeId::PTR) =>
            {
                may_be_non_slot[dst] = false;
            }
            _ => {}
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &iid in &insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            let dst = inst.result.index();
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset => {
                    if let Some(&base) = ops.first() {
                        let base_v = ValueId::new(base);
                        changed |= propagate_slots(&mut val_slots, base_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, base_v, dst);
                    }
                }
                Opcode::Bitcast => {
                    if func.value_type(inst.result) == Some(TypeId::PTR)
                        && let Some(&src) = ops.first()
                    {
                        let src_v = ValueId::new(src);
                        changed |= propagate_slots(&mut val_slots, src_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, src_v, dst);
                    }
                }
                Opcode::Select => {
                    if ops.len() >= 3 {
                        let t_v = ValueId::new(ops[1]);
                        let f_v = ValueId::new(ops[2]);
                        changed |= propagate_slots(&mut val_slots, t_v, dst);
                        changed |= propagate_slots(&mut val_slots, f_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, t_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, f_v, dst);
                    }
                }
                Opcode::Phi => {
                    for (_, inc_v) in func.phi_incomings(&inst) {
                        changed |= propagate_slots(&mut val_slots, inc_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, inc_v, dst);
                    }
                }
                _ => {}
            }
        }
    }

    (val_slots, may_be_non_slot)
}

fn propagate_non_slot(may_be_non_slot: &mut [bool], src: ValueId, dst: usize) -> bool {
    if src.is_invalid() || src.index() >= may_be_non_slot.len() || src.index() == dst {
        return false;
    }
    if may_be_non_slot[src.index()] && !may_be_non_slot[dst] {
        may_be_non_slot[dst] = true;
        true
    } else {
        false
    }
}

fn push_unique_slot(dst: &mut Vec<SlotId>, s: SlotId) -> bool {
    if !dst.contains(&s) {
        dst.push(s);
        true
    } else {
        false
    }
}

fn propagate_slots(val_slots: &mut [Vec<SlotId>], src: ValueId, dst: usize) -> bool {
    if src.is_invalid() || src.index() >= val_slots.len() || src.index() == dst {
        return false;
    }
    let src_copy = val_slots[src.index()].clone();
    let mut changed = false;
    for s in src_copy {
        changed |= push_unique_slot(&mut val_slots[dst], s);
    }
    changed
}

fn mark_val_slots_blocked(val_slots: &[Vec<SlotId>], v: ValueId, blocked: &mut [bool]) {
    if v.is_valid()
        && let Some(slots) = val_slots.get(v.index())
    {
        for &s in slots {
            if s.index() < blocked.len() {
                blocked[s.index()] = true;
            }
        }
    }
}

/// Returns pointer operands dereferenced or passed to a callee by `inst`.
fn mem_access_ptr_operands(func: &Function, inst: &wz_ir::Inst) -> Vec<ValueId> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
    match inst.op {
        Opcode::Load
        | Opcode::Store
        | Opcode::Memset
        | Opcode::AtomicLoad
        | Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            if let Some(&p) = ops.first() {
                out.push(ValueId::new(p));
            }
        }
        Opcode::Memcpy | Opcode::Memmove => {
            for &p in ops.iter().take(2) {
                out.push(ValueId::new(p));
            }
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
            for &w in ops {
                out.push(ValueId::new(w));
            }
        }
        Opcode::Invoke => {
            for &w in ops.iter().skip(2) {
                out.push(ValueId::new(w));
            }
        }
        _ => {}
    }
    out
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn clear_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] &= !(1u64 << (idx & 63));
}

#[inline]
fn test_bit(bits: &[u64], idx: usize) -> bool {
    ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

fn invalidate_live_bits(live: &[u64], valid: &mut [bool]) {
    for (w, &word_val) in live.iter().enumerate() {
        let mut word = word_val;
        let base_bit = w << 6;
        while word != 0 {
            let tz = word.trailing_zeros() as usize;
            let idx = base_bit + tz;
            if idx < valid.len() {
                valid[idx] = false;
            }
            word &= word - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "stack_coloring_sharing_tests.rs"]
mod sharing_tests;

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId};

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn default_cfg() -> OptPipelineConfig {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        cfg.verify_each = true;
        cfg
    }

    #[test]
    fn disjoint_lifetimes_merge_cleanly() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "disjoint",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);

            let s0 = fb.create_slot(16, 8);
            let s1 = fb.create_slot(16, 16);
            let s2 = fb.create_slot(8, 8);

            // Hoisted AddrOfSlot before LifetimeStart (common MIR/LLVM pattern).
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            let p2 = fb.addr_of_slot(s2);

            fb.lifetime_start(s0);
            fb.store(p0, a, 8);
            let v0 = fb.load(p0, TypeId::I64, 8);
            fb.lifetime_end(s0);

            fb.lifetime_start(s1);
            fb.store(p1, b, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);
            fb.lifetime_end(s1);

            fb.lifetime_start(s2);
            let sum01 = fb.add(v0, v1);
            fb.store(p2, sum01, 8);
            let v2 = fb.load(p2, TypeId::I64, 8);
            fb.lifetime_end(s2);

            fb.ret(&[v2]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(17), InterpValue::i64(25)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("disjoint stack coloring must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(f.slots.len(), 1, "3 disjoint slots should merge into 1");
        assert_eq!(f.slots[0].size, 16);
        assert_eq!(f.slots[0].align, 16);
    }

    #[test]
    fn overlapping_lifetimes_never_merge() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "overlap",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);

            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);

            fb.lifetime_start(s0);
            fb.store(p0, a, 8);
            fb.lifetime_start(s1);
            fb.store(p1, b, 8);
            let v0 = fb.load(p0, TypeId::I64, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);
            fb.lifetime_end(s1);
            fb.lifetime_end(s0);

            let res = fb.sub(v0, v1);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(100), InterpValue::i64(37)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("overlapping lifetimes must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.slots.len(),
            2,
            "overlapping stack slots must never be merged"
        );
    }

    #[test]
    fn unmarked_and_out_of_lifetime_slots_stay_untouched() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "unmarked_and_bad",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);

            // s0: no LifetimeStart / LifetimeEnd markers at all.
            let s0 = fb.create_slot(8, 8);
            let p0 = fb.addr_of_slot(s0);
            fb.store(p0, x, 8);
            let v0 = fb.load(p0, TypeId::I64, 8);

            // s1: LifetimeStart without LifetimeEnd (unclosed at exit).
            let s1 = fb.create_slot(8, 8);
            let p1 = fb.addr_of_slot(s1);
            fb.lifetime_start(s1);
            fb.store(p1, v0, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);

            // s2: valid lifetime markers, plus s3 with an out-of-lifetime access on one branch.
            let s2 = fb.create_slot(8, 8);
            let p2 = fb.addr_of_slot(s2);
            fb.lifetime_start(s2);
            fb.store(p2, v1, 8);
            let v2 = fb.load(p2, TypeId::I64, 8);
            fb.lifetime_end(s2);

            fb.ret(&[v2]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(99)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("unmarked/unclosed slots must stay untouched and verify");

        let f = after.defined_func(fid).unwrap();
        // `s0` (unmarked single-block NoEscape) soundly infers `[store(p0), load(p0)]` and
        // merges with disjoint `s2`, while unclosed `s1` (LifetimeStart without LifetimeEnd)
        // stays untouched.
        assert_eq!(f.slots.len(), 2);
    }

    #[test]
    fn out_of_lifetime_access_on_branch_prevents_merging() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "out_of_lifetime",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_start = fb.create_block();
            let bb_skip = fb.create_block();
            let bb_merge = fb.create_block();
            let cond = fb.param(0);
            let x = fb.param(1);

            fb.switch_to_block(bb0);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            // s0 has a completely valid lifetime in bb0.
            fb.lifetime_start(s0);
            fb.store(p0, x, 8);
            let v0 = fb.load(p0, TypeId::I64, 8);
            fb.lifetime_end(s0);
            fb.branch(cond, bb_start, bb_skip);

            // s1 is only started along bb_start, NOT along bb_skip, yet accessed in bb_merge!
            fb.switch_to_block(bb_start);
            fb.lifetime_start(s1);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_skip);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            fb.store(p1, v0, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);
            fb.lifetime_end(s1);
            fb.ret(&[v1]);
            fb.finish();
        }
        let module = mb.finish();

        // Execute along `cond = true` where runtime execution is defined; defensive `must_live`
        // verification must still mark `s1` uncolorable and prevent merging `s0` and `s1`.
        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::bool_val(true), InterpValue::i64(55)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("out-of-lifetime defensive check must preserve semantics");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.slots.len(),
            2,
            "slot accessed outside its must_live range must stay unmerged"
        );
    }

    #[test]
    fn scale_8200_disjoint_slots_merges_cleanly() {
        const NUM_SLOTS: usize = 8_200;
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "scale_8200",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let mut acc = fb.param(0);
            let one = fb.const_int(TypeId::I64, 1);

            for i in 0..NUM_SLOTS {
                let sz = if i < 8_192 { 16 } else { 8 };
                let s = fb.create_slot(sz, 8);
                let p = fb.addr_of_slot(s);
                fb.lifetime_start(s);
                let next = fb.add(acc, one);
                fb.store(p, next, 8);
                acc = fb.load(p, TypeId::I64, 8);
                fb.lifetime_end(s);
            }

            fb.ret(&[acc]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = default_cfg();
        let mut fcache = FunctionAnalysisCache::new();
        crate::pipeline::OptPipeline::run_single_function_pass(
            &StackColoringPass,
            &mut module,
            fid,
            &cfg,
            &mut fcache,
        )
        .expect("8200-slot coloring pass must succeed and verify");

        let f = module.defined_func(fid).unwrap();
        // 8,192 exact-matrix slots pack into 1 slot + 8 interval-sweep fallback slots pack into 1 slot.
        assert!(
            f.slots.len() <= 2,
            "expected 8,200 disjoint slots to pack into <= 2 slots, got {}",
            f.slots.len()
        );

        // Execute on reference interpreter with ample fuel to confirm semantic equivalence.
        let mut interp = wz_ir::Interpreter::new(
            &module,
            InterpConfig {
                step_fuel: 200_000,
                max_call_depth: 16,
            },
        );
        let outcome = interp
            .run(fid, &[InterpValue::i64(10)])
            .expect("8200-slot colored function must execute cleanly");
        assert_eq!(
            outcome.status,
            wz_ir::InterpStatus::Returned(vec![InterpValue::i64(10 + NUM_SLOTS as i64)])
        );
    }

    #[test]
    fn disjoint_call_and_invoke_slots_merge_cleanly() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let pers = mb.declare_extern(
            "__gxx_personality_v0",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let ext_fn = mb.declare_function(
            "touch_slot",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(ext_fn);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            let v = fb.param(1);
            let prev = fb.load(p, TypeId::I64, 8);
            let sum = fb.add(prev, v);
            fb.store(p, sum, 8);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut meta = wz_ir::FunctionMeta::new(TargetSpec::host().features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "caller_with_call_and_invoke",
            wz_ir::Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_norm = fb.create_block();
            let bb_unwind = fb.create_block();
            let a = fb.param(0);
            let b = fb.param(1);

            fb.switch_to_block(bb0);
            let s0 = fb.create_slot(16, 8);
            let s1 = fb.create_slot(16, 8);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);

            fb.lifetime_start(s0);
            fb.store(p0, a, 8);
            let r0 = fb
                .call(ext_fn, &[p0, b], TypeId::I64, None, None)
                .expect("call returns i64");
            fb.lifetime_end(s0);

            fb.lifetime_start(s1);
            fb.store(p1, r0, 8);
            let (_, r1_opt) = fb.invoke(ext_fn, &[p1, a], TypeId::I64, bb_norm, bb_unwind, None, None);
            let r1 = r1_opt.expect("invoke returns i64");

            fb.switch_to_block(bb_norm);
            fb.lifetime_end(s1);
            fb.ret(&[r1]);

            fb.switch_to_block(bb_unwind);
            let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, ex) = fb.landingpad(lpad_ty, pers, true, vec![]);
            fb.resume(ex);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(11), InterpValue::i64(29)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("disjoint Call/Invoke slots must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.slots.len(),
            1,
            "disjoint LifetimeStart..LifetimeEnd slots passed to Call/Invoke should color together"
        );
    }

    #[test]
    fn slot_live_at_resume_unwind_still_merges() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let pers = mb.declare_extern(
            "__gxx_personality_v0",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let callee = mb.declare_function(
            "maybe_unwind",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            let x = fb.param(1);
            let cur = fb.load(p, TypeId::I64, 8);
            let out = fb.add(cur, x);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut meta = wz_ir::FunctionMeta::new(TargetSpec::host().features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "resume_unwind_coloring",
            wz_ir::Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_norm = fb.create_block();
            let bb_unwind = fb.create_block();
            let a = fb.param(0);
            let b = fb.param(1);

            fb.switch_to_block(bb0);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);

            fb.lifetime_start(s0);
            fb.store(p0, a, 8);
            let (_, res0_opt) =
                fb.invoke(callee, &[p0, b], TypeId::I64, bb_norm, bb_unwind, None, None);
            let res0 = res0_opt.expect("invoke returns i64");

            // Normal path ends s0 then starts and uses s1.
            fb.switch_to_block(bb_norm);
            fb.lifetime_end(s0);
            fb.lifetime_start(s1);
            fb.store(p1, res0, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);
            fb.lifetime_end(s1);
            fb.ret(&[v1]);

            // Unwind path intentionally omits LifetimeEnd(s0) and resumes out of the frame.
            fb.switch_to_block(bb_unwind);
            let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, ex) = fb.landingpad(lpad_ty, pers, true, vec![]);
            fb.resume(ex);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &StackColoringPass,
            fid,
            &[InterpValue::i64(7), InterpValue::i64(13)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("slot live only at Resume must preserve semantics");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.slots.len(),
            1,
            "slot live at Resume must still color with a disjoint slot on the normal path"
        );
    }

    #[test]
    fn ptr_identity_escapes_never_merge() {
        let target = TargetSpec::host();

        // (a) PtrToInt
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "escape_ptrtoint",
                vec![],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let s0 = fb.create_slot(8, 8);
                let s1 = fb.create_slot(8, 8);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.lifetime_start(s0);
                let i0 = fb.cast(Opcode::PtrToInt, p0, TypeId::I64);
                fb.lifetime_end(s0);
                fb.lifetime_start(s1);
                let i1 = fb.cast(Opcode::PtrToInt, p1, TypeId::I64);
                fb.lifetime_end(s1);
                let eq = fb.icmp(wz_ir::ICmpPred::Eq, i0, i1);
                fb.ret(&[eq]);
                fb.finish();
            }
            let module = mb.finish();
            let after = diff_check_pass(
                &module,
                &StackColoringPass,
                fid,
                &[],
                default_cfg(),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                2,
                "PtrToInt-escaped slots must never merge"
            );
        }

        // (b) ICmp(Eq, slot_a, slot_b)
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "escape_icmp",
                vec![],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let s0 = fb.create_slot(8, 8);
                let s1 = fb.create_slot(8, 8);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.lifetime_start(s0);
                fb.lifetime_end(s0);
                fb.lifetime_start(s1);
                let eq = fb.icmp(wz_ir::ICmpPred::Eq, p0, p1);
                fb.lifetime_end(s1);
                fb.ret(&[eq]);
                fb.finish();
            }
            let module = mb.finish();
            let after = diff_check_pass(
                &module,
                &StackColoringPass,
                fid,
                &[],
                default_cfg(),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                2,
                "ICmp-observed slots must never merge"
            );
        }

        // (c) Return of slot pointer
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "escape_return",
                vec![TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let x = fb.param(0);
                let s0 = fb.create_slot(8, 8);
                let s1 = fb.create_slot(8, 8);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.lifetime_start(s0);
                fb.store(p0, x, 8);
                fb.lifetime_end(s0);
                fb.lifetime_start(s1);
                fb.store(p1, x, 8);
                fb.lifetime_end(s1);
                fb.ret(&[p0]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut fcache = FunctionAnalysisCache::new();
            crate::pipeline::OptPipeline::run_single_function_pass(
                &StackColoringPass,
                &mut module,
                fid,
                &default_cfg(),
                &mut fcache,
            )
            .unwrap();
            assert_eq!(
                module.defined_func(fid).unwrap().slots.len(),
                2,
                "Return-escaped slot must never merge"
            );
        }
    }

    #[test]
    fn unmarked_single_block_sret_slots_merge_and_reject_unsound() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: two sequential unmarked `sret` staging slots merge into 1 slot.
        {
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("produce_val", sret_sig);
            let fid = mb.declare_function(
                "seq_sret",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let x = fb.param(1);
                let s0 = fb.create_slot(32, 8);
                let s1 = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.call(callee, &[p0, x], TypeId::VOID, None, None);
                fb.memcpy(out, p0, c32, 8, false);
                fb.call(callee, &[p1, x], TypeId::VOID, None, None);
                fb.memcpy(out, p1, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                1,
                "disjoint unmarked single-block sret slots must merge into 1"
            );
        }

        // Negative 1: unmarked slot passed to non-sret capturing external call stays separate.
        {
            let mut mb = ModuleBuilder::new(target);
            let cap = mb.declare_extern(
                "capture_ext",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );
            let fid = mb.declare_function(
                "neg_cap_unmarked",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let s0 = fb.create_slot(32, 8);
                let s1 = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.call(cap, &[p0], TypeId::VOID, None, None);
                fb.memcpy(out, p0, c32, 8, false);
                fb.call(cap, &[p1], TypeId::VOID, None, None);
                fb.memcpy(out, p1, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                2,
                "unmarked slot passed to capturing call must NOT merge"
            );
        }

        // Positive: unmarked slot dead by its last read in the second block.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "cross_bb_unmarked",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let s0 = fb.create_slot(8, 8);
                let s1 = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.store(p0, x, 8);
                fb.jump(bb1);
                fb.switch_to_block(bb1);
                let v0 = fb.load(p0, TypeId::I64, 8);
                fb.store(p1, v0, 8);
                let v1 = fb.load(p1, TypeId::I64, 8);
                fb.ret(&[v1]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                1,
                "unmarked slot read for the last time in block 2 shares with the slot written after"
            );
        }

        // Positive 2: slot with LifetimeEnd on ok path and omitted LifetimeEnd on early Return.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "early_return_no_end",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let ok = fb.param(0);
                let x = fb.param(1);
                let s0 = fb.create_slot(16, 8);
                let s1 = fb.create_slot(16, 8);
                let bb0 = fb.create_block();
                let bb_ok = fb.create_block();
                let bb_err = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.lifetime_start(s0);
                fb.store(p0, x, 8);
                fb.branch(ok, bb_ok, bb_err);

                fb.switch_to_block(bb_ok);
                let v0 = fb.load(p0, TypeId::I64, 8);
                fb.lifetime_end(s0);
                fb.lifetime_start(s1);
                fb.store(p1, v0, 8);
                let v1 = fb.load(p1, TypeId::I64, 8);
                fb.lifetime_end(s1);
                fb.ret(&[v1]);

                fb.switch_to_block(bb_err);
                let z = fb.const_zero(TypeId::I64);
                fb.ret(&[z]);
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &StackColoringPass,
                fid,
                &[InterpValue::bool_val(true), InterpValue::i64(42)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                1,
                "slot omitting LifetimeEnd on early Return path must still merge with disjoint normal-path slot"
            );
        }

        // Negative 5: Unmarked single-block slot inside a CFG cycle (loop) that reads
        // loop-carried state before writing must NOT be synthetically colored with a later slot.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "loop_carried_unmarked_slot",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let sa = fb.create_slot(8, 8);
                let sb = fb.create_slot(8, 8);
                let sd = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                let bb_loop = fb.create_block();
                let bb_exit = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c999 = fb.const_int(TypeId::I64, 999);
                let pd = fb.addr_of_slot(sd);
                fb.store(pd, c0, 8);
                fb.jump(bb_loop);

                fb.switch_to_block(bb_loop);
                let (phi_i, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
                let pa = fb.addr_of_slot(sa);
                let pb = fb.addr_of_slot(sb);
                let is_first = fb.icmp(wz_ir::ICmpPred::Eq, i, c0);
                let rd = fb.select(is_first, pd, pa);
                let prev = fb.load(rd, TypeId::I64, 8);
                let inc = fb.add(prev, c1);
                fb.store(pa, inc, 8);
                fb.store(pb, c999, 8);
                let _vb = fb.load(pb, TypeId::I64, 8);
                let next_i = fb.add(i, c1);
                fb.add_phi_incoming(phi_i, bb_loop, next_i);
                let done = fb.icmp(wz_ir::ICmpPred::Eq, next_i, n);
                fb.branch(done, bb_exit, bb_loop);

                fb.switch_to_block(bb_exit);
                fb.ret(&[inc]);
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &StackColoringPass,
                fid,
                &[InterpValue::i64(4)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                3,
                "loop-carried unmarked slot read before write in a CFG cycle must NOT merge"
            );
        }
    }

    #[test]
    fn hoisted_addr_and_multiblock_unmarked_slots_color_soundly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = default_cfg();

        // 1. Unmarked single-block slots with `AddrOfSlot` hoisted into `bb0` merge cleanly.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "hoisted_addr_unmarked",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let s0 = fb.create_slot(16, 8);
                let s1 = fb.create_slot(16, 8);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.jump(bb1);

                fb.switch_to_block(bb1);
                fb.store(p0, a, 8);
                let v0 = fb.load(p0, TypeId::I64, 8);
                fb.store(p1, b, 8);
                let v1 = fb.load(p1, TypeId::I64, 8);
                let sum = fb.add(v0, v1);
                fb.ret(&[sum]);
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &StackColoringPass,
                fid,
                &[InterpValue::i64(11), InterpValue::i64(31)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                1,
                "unmarked single-block slots with hoisted AddrOfSlot must merge"
            );
        }

        // 2. Disjoint multi-block unmarked slots on `then` vs `else` branches merge cleanly.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "disjoint_multiblock_unmarked",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let s0 = fb.create_slot(16, 8);
                let s1 = fb.create_slot(16, 8);
                let bb0 = fb.create_block();
                let t1 = fb.create_block();
                let t2 = fb.create_block();
                let f1 = fb.create_block();
                let f2 = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.branch(cond, t1, f1);

                fb.switch_to_block(t1);
                fb.store(p0, x, 8);
                fb.jump(t2);
                fb.switch_to_block(t2);
                let vt = fb.load(p0, TypeId::I64, 8);
                fb.jump(merge);

                fb.switch_to_block(f1);
                let c7 = fb.const_int(TypeId::I64, 7);
                let y = fb.add(x, c7);
                fb.store(p1, y, 8);
                fb.jump(f2);
                fb.switch_to_block(f2);
                let vf = fb.load(p1, TypeId::I64, 8);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let (_, res) = fb.phi(TypeId::I64, &[(t2, vt), (f2, vf)]);
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            for c in [true, false] {
                let after = diff_check_pass(
                    &module,
                    &StackColoringPass,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::i64(20)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap();
                assert_eq!(
                    after.defined_func(fid).unwrap().slots.len(),
                    1,
                    "disjoint multi-block unmarked slots must merge"
                );
            }
        }

        // 3. Overlapping multi-block unmarked slots MUST NOT merge.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "overlapping_multiblock_unmarked",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let s0 = fb.create_slot(8, 8);
                let s1 = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();

                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.store(p0, a, 8);
                fb.jump(bb1);

                fb.switch_to_block(bb1);
                fb.store(p1, b, 8);
                let v1 = fb.load(p1, TypeId::I64, 8);
                fb.jump(bb2);

                fb.switch_to_block(bb2);
                let v0 = fb.load(p0, TypeId::I64, 8);
                let diff = fb.sub(v0, v1);
                fb.ret(&[diff]);
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &StackColoringPass,
                fid,
                &[InterpValue::i64(50), InterpValue::i64(13)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(
                after.defined_func(fid).unwrap().slots.len(),
                2,
                "overlapping multi-block unmarked slots must NOT merge"
            );
        }
    }

    #[test]
    fn sequential_loop_sret_invoke_slots_merge_and_prefix_write_rejected() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. Positive: User::visit_map-shaped loop with disjoint sequential unmarked sret Invoke
        //    slots (48 B each) merges into 1 stack slot.
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0_sc_19b_pos",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("next_value_pos_19b", sret_sig);
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "visit_map_seq_sret_pos_19b",
                wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let s0 = fb.create_slot(48, 8);
                let s1 = fb.create_slot(48, 8);
                let bb0 = fb.create_block();
                let hdr = fb.create_block();
                let disp = fb.create_block();
                let arm0 = fb.create_block();
                let arm0_ok = fb.create_block();
                let arm1 = fb.create_block();
                let arm1_ok = fb.create_block();
                let exit = fb.create_block();
                let unwind = fb.create_block();

                fb.switch_to_block(bb0);
                let z = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
                let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
                let done = fb.icmp(wz_ir::ICmpPred::Eq, i, n);
                fb.branch(done, exit, disp);

                fb.switch_to_block(disp);
                let bit = fb.binop(Opcode::And, InstFlags::NONE, i, one);
                let is_even = fb.icmp(wz_ir::ICmpPred::Eq, bit, z);
                fb.branch(is_even, arm0, arm1);

                fb.switch_to_block(arm0);
                fb.invoke(callee, &[p0, i], TypeId::VOID, arm0_ok, unwind, None, None);

                fb.switch_to_block(arm0_ok);
                let v0 = fb.load(p0, TypeId::I64, 8);
                let acc0 = fb.add(acc, v0);
                let i0 = fb.add(i, one);
                fb.add_phi_incoming(i_phi, arm0_ok, i0);
                fb.add_phi_incoming(acc_phi, arm0_ok, acc0);
                fb.jump(hdr);

                fb.switch_to_block(arm1);
                fb.invoke(callee, &[p1, i], TypeId::VOID, arm1_ok, unwind, None, None);

                fb.switch_to_block(arm1_ok);
                let v1 = fb.load(p1, TypeId::I64, 8);
                let acc1 = fb.add(acc, v1);
                let i1 = fb.add(i, one);
                fb.add_phi_incoming(i_phi, arm1_ok, i1);
                fb.add_phi_incoming(acc_phi, arm1_ok, acc1);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);

                fb.switch_to_block(unwind);
                let _ = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                1,
                "disjoint sequential loop SRet Invoke slots must merge into 1"
            );
        }

        // 2. Negative: slot with a direct Store at offset +8 before a prefix SRet call MUST NOT
        //    be treated as killed across the SRet call (must stay separate from s1).
        {
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("prefix_sret_19b", sret_sig);
            let fid = mb.declare_function(
                "prefix_write_sret_neg_19b",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let s0 = fb.create_slot(16, 8);
                let s1 = fb.create_slot(16, 8);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();

                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p0_hi = fb.ptr_offset(p0, c8);
                fb.store(p0_hi, a, 8);
                fb.jump(bb1);

                fb.switch_to_block(bb1);
                fb.store(p1, b, 8);
                let v1 = fb.load(p1, TypeId::I64, 8);
                fb.call(callee, &[p0, v1], TypeId::VOID, None, None);
                fb.jump(bb2);

                fb.switch_to_block(bb2);
                let v0 = fb.load(p0_hi, TypeId::I64, 8);
                let out = fb.add(v0, v1);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                2,
                "slot with direct Store before SRet call must NOT be killed by SRet"
            );
        }

        // 3. Negative: Invoke SRet slot read in the unwind landingpad must stay live across
        //    the Invoke and interfere with another slot live at the Invoke.
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0_sc_19b_neg",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("next_value_unwind_19b", sret_sig);
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "sret_unwind_live_neg_19b",
                wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let s0 = fb.create_slot(48, 8);
                let s1 = fb.create_slot(48, 8);
                let bb0 = fb.create_block();
                let hdr = fb.create_block();
                let inv_bb = fb.create_block();
                let norm = fb.create_block();
                let unwind = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(bb0);
                let z = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
                let done = fb.icmp(wz_ir::ICmpPred::Eq, i, n);
                fb.branch(done, exit, inv_bb);

                fb.switch_to_block(inv_bb);
                fb.invoke(callee, &[p1, i], TypeId::VOID, norm, unwind, None, None);

                fb.switch_to_block(norm);
                let v1 = fb.load(p1, TypeId::I64, 8);
                let ni = fb.add(i, one);
                fb.add_phi_incoming(i_phi, norm, ni);
                let _ = v1;
                // Invoke s0 after s1 is dead on norm, but unwind reads s0 while s1 is live.
                fb.invoke(callee, &[p0, ni], TypeId::VOID, hdr, unwind, None, None);

                fb.switch_to_block(unwind);
                let _ = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                let u0 = fb.load(p0, TypeId::I64, 8);
                fb.ret(&[u0]);

                fb.switch_to_block(exit);
                fb.ret(&[z]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                2,
                "SRet Invoke slot read on unwind path must interfere with slot live across Invoke"
            );
        }

        // Negative: two distinct SRet callees writing offset-0 of `s0` (e.g. 48B `make_pair`
        // followed by 24B prefix `make_head` while `tail` at +24 stays live across `s1`) must
        // NOT mark `make_head` as a full-slot kill of `s0`.
        {
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust)
                .with_param_attrs(vec![wz_ir::ParamAttrs::SRET]);
            let make_pair = mb.declare_extern("make_pair_48b_19b", sret_sig.clone());
            let make_tmp = mb.declare_extern("make_tmp_48b_19b", sret_sig.clone());
            let make_head = mb.declare_extern("make_head_24b_19b", sret_sig);
            let fid = mb.declare_function(
                "sret_distinct_callee_prefix_neg_19b",
                vec![],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let s0 = fb.create_slot(48, 8);
                let s1 = fb.create_slot(48, 8);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();

                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(s0);
                let p1 = fb.addr_of_slot(s1);
                fb.call(make_pair, &[p0], TypeId::VOID, None, None);
                fb.jump(bb1);

                fb.switch_to_block(bb1);
                fb.call(make_tmp, &[p1], TypeId::VOID, None, None);
                let v1 = fb.load(p1, TypeId::I64, 8);
                fb.call(make_head, &[p0], TypeId::VOID, None, None);
                fb.jump(bb2);

                fb.switch_to_block(bb2);
                let c24 = fb.const_int(TypeId::I64, 24);
                let tail_ptr = fb.ptr_offset(p0, c24);
                let v0 = fb.load(tail_ptr, TypeId::I64, 8);
                let sum = fb.add(v0, v1);
                fb.ret(&[sum]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(StackColoringPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert_eq!(
                m.defined_func(fid).unwrap().slots.len(),
                2,
                "distinct SRet callees writing offset-0 of s0 must NOT treat second call as a full-slot kill"
            );
        }
    }
}
