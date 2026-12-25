//! Dead Store Elimination (DSE) and Aggressive Dead Code Elimination (ADCE)
//! (`06-wz-opt.md` §3.7).
//!
//! - **DSE**:
//!   1. Eliminates non-volatile `Store`s to `NoEscape` `StackSlot`s that have zero reachable
//!      reads (`Load`, `Memcpy`, `Memmove`, atomics, etc.) anywhere in the function.
//!   2. Local backward scan within each basic block eliminating any non-volatile, non-atomic
//!      `Store(p1, v)` overwritten by a later `Store(p2, _)` with
//!      `alias(p1, sz, p2, sz) == MustAlias` (and `sz2 >= sz`) with no intervening `MayAlias`
//!      read, call, trap, volatile, atomic, or barrier.
//! - **ADCE**:
//!   Iteratively marks root side-effecting instructions (`classify_inst_effect != Pure`,
//!   terminators, EH pads, calls, stores, `LifetimeStart`/`LifetimeEnd`) and transitively
//!   marks their operand-defining instructions live, unlinking all unmarked pure instructions
//!   cleanly with [`unlink_inst_clean`].

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, FuncId, Function, InstFlags, InstId, Module, Opcode, SlotId, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::alias::{
    BaseObj, EscapeAndOrigins, PtrDecomp, alias_decomposed, compute_escape_map_and_origins,
    decompose_ptr,
};
use crate::analysis::{
    AliasResult, EffectKind, EscapeKind, FnEffectSummary, alias_with_module, classify_inst_effect,
};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Maximum number of active killing stores tracked during intra-block backward DSE.
const MAX_KILLING_STORES: usize = 64;

/// Maximum number of active slots tracked during intra-block slot-copy forwarding.
const MAX_DIRTY_SLOTS: usize = 64;

/// Combined Dead Store Elimination and Aggressive Dead Code Elimination pass (`06-wz-opt.md` §3.7).
#[derive(Copy, Clone, Debug, Default)]
pub struct DseAdcePass;

impl FunctionPass for DseAdcePass {
    fn name(&self) -> &'static str {
        "dse-adce"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let effects = analyses.module_effects();

        let (dse_changed, live_insts) = run_dse(func, module, effects, ptr_bytes);
        let mut changed = dse_changed;
        if run_adce(func, effects, &live_insts, dse_changed) {
            changed = true;
        }
        if matches!(cfg.level, crate::OptLevel::Default | crate::OptLevel::Aggressive)
            && sink_single_block_iv_increments(func)
        {
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// In single-block self-loops (e.g. Rust `.enumerate()` loops after `LoopRotate`),
/// sinks pure integer IV increments (`i_next = Add/Sub(i, loop_inv)`) whose sole use
/// in the entire function is `i`'s backedge PHI incoming past later uses of `i`
/// (e.g. `Select(s > top, i, best)`), right before the latch `ICmp`/`Branch`.
/// This eliminates live-range interference between `i` and `i_next`, avoiding a forced
/// backedge copy and an inverted two-branch latch on AArch64/x86-64.
fn sink_single_block_iv_increments(func: &mut Function) -> bool {
    let mut candidates: Vec<(BlockId, InstId, ValueId, ValueId, InstId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 {
            continue;
        }
        let bt = BlockId::new(tops[1]);
        let bf = BlockId::new(tops[2]);
        if !((bt == bb && bf != bb) || (bf == bb && bt != bb)) {
            continue;
        }
        // Prefer inserting right before the latch `ICmp` (if defined in `bb`) so
        // `cmp + b.cc` remains adjacent for hardware macro-fusion.
        let cond_v = ValueId::new(tops[0]);
        let insert_before = func
            .value_meta(cond_v)
            .filter(|m| !m.flags.contains(wz_ir::ValueFlags::IS_PARAM))
            .and_then(|m| {
                let cid = InstId::new(m.def);
                let ci = func.insts.get(cid.index())?;
                (ci.op == Opcode::ICmp
                    && func.inst_links[cid.index()].block == bb
                    && func.inst_links[cid.index()].next == last)
                    .then_some(cid)
            })
            .unwrap_or(last);

        for phi_id in func.block_insts(bb) {
            let phi = func.insts[phi_id.index()];
            if phi.op != Opcode::Phi {
                break;
            }
            let phi_val = phi.result;
            let Some(back_v) = func
                .phi_incomings(&phi)
                .into_iter()
                .find_map(|(pred, v)| (pred == bb).then_some(v))
            else {
                continue;
            };
            if back_v == phi_val {
                continue;
            }
            let Some(bm) = func.value_meta(back_v) else {
                continue;
            };
            if bm.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                continue;
            }
            let inc_id = InstId::new(bm.def);
            if inc_id == insert_before
                || inc_id == last
                || func.inst_links[inc_id.index()].block != bb
            {
                continue;
            }
            let inc = func.insts[inc_id.index()];
            if !matches!(inc.op, Opcode::Add | Opcode::Sub) {
                continue;
            }
            let iops = func.inst_raw_operands(&inc);
            if iops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
            let other = if a == phi_val {
                b
            } else if b == phi_val && inc.op == Opcode::Add {
                a
            } else {
                continue;
            };
            // `other` must be loop-invariant (const, param, or defined outside `bb`).
            let other_inv = func.value_meta(other).is_some_and(|m| {
                m.flags.contains(wz_ir::ValueFlags::CONST)
                    || m.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                    || func
                        .inst_links
                        .get(m.def as usize)
                        .is_some_and(|l| l.block.is_valid() && l.block != bb)
            });
            if !other_inv {
                continue;
            }
            // Only worth sinking if `phi_val` is used strictly after `inc_id` (and before `insert_before`).
            let mut cur = func.inst_links[inc_id.index()].next;
            let mut phi_used_after = false;
            let mut seen_target = false;
            while cur.is_valid() {
                if cur == insert_before {
                    seen_target = true;
                    break;
                }
                let ci = &func.insts[cur.index()];
                crate::passes::util::for_each_inst_value_use(func, ci, |u| {
                    if u == phi_val {
                        phi_used_after = true;
                    }
                });
                cur = func.inst_links[cur.index()].next;
            }
            if seen_target && phi_used_after {
                candidates.push((bb, inc_id, phi_val, back_v, insert_before));
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // Count exact uses of each candidate `back_v` across the entire function; sink only
    // when its sole use is the backedge PHI incoming `(bb, back_v)`.
    let mut use_counts: rustc_hash::FxHashMap<ValueId, u32> = rustc_hash::FxHashMap::default();
    for &(_, _, _, back_v, _) in &candidates {
        use_counts.insert(back_v, 0);
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            crate::passes::util::for_each_inst_value_use(func, inst, |u| {
                if let Some(c) = use_counts.get_mut(&u) {
                    *c = c.saturating_add(1);
                }
            });
        }
    }

    let mut moved = false;
    for (bb, inc_id, _, back_v, insert_before) in candidates {
        if use_counts.get(&back_v).copied().unwrap_or(0) != 1 {
            continue;
        }
        if inc_id == insert_before || func.inst_links[inc_id.index()].next == insert_before {
            continue;
        }
        func.unlink_inst(inc_id);
        let prev = func.inst_links[insert_before.index()].prev;
        func.inst_links[inc_id.index()] = wz_ir::InstLink {
            prev,
            next: insert_before,
            block: bb,
        };
        func.inst_links[insert_before.index()].prev = inc_id;
        if prev.is_valid() {
            func.inst_links[prev.index()].next = inc_id;
        } else {
            func.blocks[bb.index()].first_inst = inc_id;
        }
        moved = true;
    }
    moved
}

// ---------------------------------------------------------------------------
// Dead Store Elimination (DSE)
// ---------------------------------------------------------------------------

/// Unlinks all instructions in `dead` and scrubs `func.value_ranges` ONCE at the end
/// (avoiding `O(N^2)` per-instruction `value_ranges.retain` inside loops).
fn unlink_insts_batch(func: &mut Function, dead: &[InstId]) {
    if dead.is_empty() {
        return;
    }
    let has_ranges = !func.value_ranges.is_empty();
    let mut removed_any_val = false;
    for &iid in dead {
        if func.insts[iid.index()].result.is_valid() {
            removed_any_val = true;
        }
        func.unlink_inst(iid);
    }
    if has_ranges && removed_any_val {
        let values = &func.values;
        let inst_links = &func.inst_links;
        func.value_ranges.retain(|&(v, _)| {
            if v.is_invalid() {
                return false;
            }
            let Some(meta) = values.get(v.index()) else {
                return false;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return true;
            }
            let def = meta.def as usize;
            def < inst_links.len() && inst_links[def].block.is_valid()
        });
    }
}

fn run_dse(
    func: &mut Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    ptr_bytes: u32,
) -> (bool, Vec<InstId>) {
    let origins = compute_escape_map_and_origins(func, effects);
    let has_noescape = origins.escapes.contains(&EscapeKind::NoEscape);
    let mut changed = false;

    let _ = origins.saw_memset;
    let mut extra_live_insts: Vec<InstId> = Vec::new();
    if has_noescape {
        // `forward_noescape_slot_copies` rewrites `Memset`/`Memcpy`/`Memmove` chains through
        // `NoEscape` stack slots and deletes `A -> B -> A` roundtrips without creating new
        // instructions or invalidating slot-origin upper bounds.
        if origins.saw_copy
            && forward_noescape_slot_copies(func, module, effects, &origins, ptr_bytes)
        {
            changed = true;
        }
        if fold_const_small_stack_byte_luts(func, &origins, &mut extra_live_insts) {
            changed = true;
        }
        if origins.has_noescape_candidate_write
            && eliminate_unread_noescape_slot_stores(func, &origins)
        {
            changed = true;
        }
    }

    if origins.saw_copy {
        if eliminate_sret_slot_copy(func, &origins) {
            changed = true;
        }
        if eliminate_slot_to_slot_nrvo(func, &origins) {
            changed = true;
        }
    }

    if eliminate_local_overwritten_stores(func, module, effects, &origins.escapes, ptr_bytes) {
        changed = true;
    }

    let mut live_insts = origins.live_insts;
    if !extra_live_insts.is_empty() {
        live_insts.extend(extra_live_insts);
    }
    (changed, live_insts)
}

/// Folds dynamic `I8` loads from small (`2..=8`-byte) `NoEscape` stack slots whose bytes were
/// fully initialized to compile-time constants in the same block (e.g. Rust enum-discriminant
/// lookup tables `[0, 1, 2, 3][idx]` emitted inside `Table::get`'s hot loop).
/// - Identity tables (`c[k] == k`) fold directly to `Trunc(idx, I8)`.
/// - General constant byte tables fold to `Trunc(LShr(packed_u64, Shl(idx, 3)), I8)`.
/// Subsequent unread-slot DSE immediately deletes the stack stores and eliminates the
/// store-to-load forwarding stall.
fn fold_const_small_stack_byte_luts(
    func: &mut Function,
    origins: &EscapeAndOrigins,
    extra_live: &mut Vec<InstId>,
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }
    let escapes = &origins.escapes;
    let exact_slot = &origins.exact_slot;
    let val_slots = &origins.val_slots;

    // Fast pre-check: require at least one small (2..=8 byte) NoEscape slot.
    let mut has_small = false;
    for s in 0..num_slots {
        let sz = func.slots[s].size;
        if (2..=8).contains(&sz) && escapes.get(s).copied() == Some(EscapeKind::NoEscape) {
            has_small = true;
            break;
        }
    }
    if !has_small {
        return false;
    }

    // Pre-pass: identify function-wide immutable constant-initialized small (`2..=8` byte)
    // `NoEscape` stack slots (e.g., `IntoIter`'s `[Kind::Knight..]` / `Color::ALL` / `Kind::ALL`
    // initialized in a loop preheader and dynamically loaded inside the loop).
    let mut global_bytes: Vec<[Option<u8>; 8]> = vec![[None; 8]; num_slots];
    let mut global_dq: Vec<bool> = vec![false; num_slots];
    for s in 0..num_slots {
        let sz = func.slots[s].size;
        if !(2..=8).contains(&sz) || escapes.get(s).copied() != Some(EscapeKind::NoEscape) {
            global_dq[s] = true;
        }
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Select
                | Opcode::Phi
                | Opcode::ICmp
                | Opcode::Load
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                Opcode::Store => {
                    if let (Some(&ptr_raw), Some(&val_raw)) = (ops.first(), ops.get(1)) {
                        let ptr = ValueId::new(ptr_raw);
                        let val = ValueId::new(val_raw);
                        let mut ok = false;
                        let store_bytes = match func.value_type(val) {
                            Some(TypeId::I8) => Some(1usize),
                            Some(TypeId::I16) => Some(2usize),
                            Some(TypeId::I32) => Some(4usize),
                            Some(TypeId::I64) => Some(8usize),
                            _ => None,
                        };
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && let Some(nbytes) = store_bytes
                            && let Some((val_c, _)) = const_int_of(func, val)
                        {
                            let slot_off = if let Some(s) =
                                exact_slot.get(ptr.index()).copied().flatten()
                            {
                                Some((s, 0usize))
                            } else if let Some(pm) = func.value_meta(ptr)
                                && !pm.flags.contains(ValueFlags::IS_PARAM)
                                && let Some(&pinst) = func.insts.get(pm.def as usize)
                                && pinst.op == Opcode::PtrOffset
                            {
                                let pops = func.inst_raw_operands(&pinst);
                                if pops.len() >= 2
                                    && let Some(s) = exact_slot
                                        .get(ValueId::new(pops[0]).index())
                                        .copied()
                                        .flatten()
                                    && let Some((off_c, _)) =
                                        const_int_of(func, ValueId::new(pops[1]))
                                    && off_c < 8
                                {
                                    Some((s, off_c as usize))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some((s, off)) = slot_off {
                                let si = s.index();
                                let sz = func.slots[si].size as usize;
                                if !global_dq[si] && off + nbytes <= sz {
                                    let mut consistent = true;
                                    for j in 0..nbytes {
                                        let b = ((val_c >> (j * 8)) & 0xff) as u8;
                                        if let Some(prev) = global_bytes[si][off + j]
                                            && prev != b
                                        {
                                            consistent = false;
                                            break;
                                        }
                                        global_bytes[si][off + j] = Some(b);
                                    }
                                    if consistent {
                                        ok = true;
                                    } else {
                                        global_dq[si] = true;
                                    }
                                }
                            }
                        }
                        if !ok && ptr.is_valid() {
                            val_slots.for_each_slot(ptr.index(), |s| {
                                global_dq[s.index()] = true;
                            });
                        }
                    }
                }
                _ => {
                    for_each_inst_value_use(func, &inst, |v| {
                        if v.is_valid() {
                            val_slots.for_each_slot(v.index(), |s| {
                                global_dq[s.index()] = true;
                            });
                        }
                    });
                }
            }
        }
    }

    let mut slot_bytes: Vec<[Option<u8>; 8]> = vec![[None; 8]; num_slots];
    let mut dirty: Vec<usize> = Vec::new();
    let mut dead_loads: Vec<InstId> = Vec::new();
    let mut changed = false;

    for bi in 0..func.blocks.len() {
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let iid = cur;
            cur = func.inst_links[iid.index()].next;
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Select
                | Opcode::Phi
                | Opcode::ICmp => {}
                Opcode::Store => {
                    if let (Some(&ptr_raw), Some(&val_raw)) = (ops.first(), ops.get(1)) {
                        let ptr = ValueId::new(ptr_raw);
                        let val = ValueId::new(val_raw);
                        let mut handled_const_byte = false;
                        let store_bytes = match func.value_type(val) {
                            Some(TypeId::I8) => Some(1usize),
                            Some(TypeId::I16) => Some(2usize),
                            Some(TypeId::I32) => Some(4usize),
                            Some(TypeId::I64) => Some(8usize),
                            _ => None,
                        };
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && let Some(nbytes) = store_bytes
                            && let Some((val_c, _)) = const_int_of(func, val)
                        {
                            // Match either exact `slot_addr %s` (offset 0) or `PtrOffset(slot_addr %s, const_off)`.
                            let slot_off = if let Some(s) =
                                exact_slot.get(ptr.index()).copied().flatten()
                            {
                                Some((s, 0usize))
                            } else if let Some(pm) = func.value_meta(ptr)
                                && !pm.flags.contains(ValueFlags::IS_PARAM)
                                && let Some(&pinst) = func.insts.get(pm.def as usize)
                                && pinst.op == Opcode::PtrOffset
                            {
                                let pops = func.inst_raw_operands(&pinst);
                                if pops.len() >= 2
                                    && let Some(s) = exact_slot
                                        .get(ValueId::new(pops[0]).index())
                                        .copied()
                                        .flatten()
                                    && let Some((off_c, _)) =
                                        const_int_of(func, ValueId::new(pops[1]))
                                    && off_c < 8
                                {
                                    Some((s, off_c as usize))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some((s, off)) = slot_off {
                                let sz = func.slots[s.index()].size as usize;
                                if (2..=8).contains(&sz)
                                    && off + nbytes <= sz
                                    && escapes.get(s.index()).copied() == Some(EscapeKind::NoEscape)
                                {
                                    if slot_bytes[s.index()].iter().all(Option::is_none) {
                                        dirty.push(s.index());
                                    }
                                    for j in 0..nbytes {
                                        slot_bytes[s.index()][off + j] =
                                            Some(((val_c >> (j * 8)) & 0xff) as u8);
                                    }
                                    handled_const_byte = true;
                                }
                            }
                        }
                        if !handled_const_byte && ptr.is_valid() {
                            val_slots.for_each_slot(ptr.index(), |s| {
                                slot_bytes[s.index()] = [None; 8];
                            });
                        }
                    }
                }
                Opcode::Load => {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && inst.result.is_valid()
                        && func.value_type(inst.result) == Some(TypeId::I8)
                        && let Some(&ptr_raw) = ops.first()
                    {
                        let ptr = ValueId::new(ptr_raw);
                        if let Some(pm) = func.value_meta(ptr)
                            && !pm.flags.contains(ValueFlags::IS_PARAM)
                            && let Some(&pinst) = func.insts.get(pm.def as usize)
                            && pinst.op == Opcode::PtrOffset
                        {
                            let pops = func.inst_raw_operands(&pinst);
                            if pops.len() >= 2 {
                                let base = ValueId::new(pops[0]);
                                let idx_v = ValueId::new(pops[1]);
                                if let Some(s) = exact_slot.get(base.index()).copied().flatten()
                                    && escapes.get(s.index()).copied() == Some(EscapeKind::NoEscape)
                                {
                                    let sz = func.slots[s.index()].size as usize;
                                    let resolved_bytes = if (2..=8).contains(&sz)
                                        && slot_bytes[s.index()][..sz].iter().all(Option::is_some)
                                    {
                                        Some(slot_bytes[s.index()])
                                    } else if (2..=8).contains(&sz)
                                        && !global_dq[s.index()]
                                        && global_bytes[s.index()][..sz].iter().all(Option::is_some)
                                    {
                                        Some(global_bytes[s.index()])
                                    } else {
                                        None
                                    };
                                    if let Some(src_bytes) = resolved_bytes {
                                        let mut bytes = [0u8; 8];
                                        for k in 0..sz {
                                            bytes[k] = src_bytes[k].unwrap();
                                        }
                                        let is_identity = (0..sz).all(|k| bytes[k] == k as u8);
                                        let idx_ty = func.value_type(idx_v);
                                        let replacement = if is_identity && idx_ty == Some(TypeId::I8) {
                                            Some(idx_v)
                                        } else if is_identity
                                            && idx_ty.and_then(TypeId::int_bits).is_some_and(|b| b > 8)
                                        {
                                            let next_id = func.insts.len() as u32;
                                            let rv = func.alloc_value(
                                                next_id,
                                                TypeId::I8,
                                                ValueFlags::NONE,
                                            );
                                            let (os, ol) = func.push_operands(&[idx_v.raw()]);
                                            let tid = func.insert_inst_before(
                                                iid,
                                                wz_ir::Inst {
                                                    op: Opcode::Trunc,
                                                    flags: InstFlags::NONE,
                                                    result: rv,
                                                    ops_start: os,
                                                    ops_len: ol,
                                                    aux: 0,
                                                },
                                            );
                                            extra_live.push(tid);
                                            Some(rv)
                                        } else if idx_ty == Some(TypeId::I64) {
                                            let mut packed = 0u64;
                                            for k in 0..sz {
                                                packed |= u64::from(bytes[k]) << (k * 8);
                                            }
                                            let c_pack = insert_const_int_before(
                                                func,
                                                iid,
                                                TypeId::I64,
                                                u128::from(packed),
                                            );
                                            let c3 = insert_const_int_before(func, iid, TypeId::I64, 3);
                                            let sh_id = func.insts.len() as u32;
                                            let sh_v = func.alloc_value(
                                                sh_id,
                                                TypeId::I64,
                                                ValueFlags::NONE,
                                            );
                                            let (os1, ol1) =
                                                func.push_operands(&[idx_v.raw(), c3.raw()]);
                                            let sh_iid = func.insert_inst_before(
                                                iid,
                                                wz_ir::Inst {
                                                    op: Opcode::Shl,
                                                    flags: InstFlags::NONE,
                                                    result: sh_v,
                                                    ops_start: os1,
                                                    ops_len: ol1,
                                                    aux: 0,
                                                },
                                            );
                                            let lshr_id = func.insts.len() as u32;
                                            let lshr_v = func.alloc_value(
                                                lshr_id,
                                                TypeId::I64,
                                                ValueFlags::NONE,
                                            );
                                            let (os2, ol2) =
                                                func.push_operands(&[c_pack.raw(), sh_v.raw()]);
                                            let lshr_iid = func.insert_inst_before(
                                                iid,
                                                wz_ir::Inst {
                                                    op: Opcode::LShr,
                                                    flags: InstFlags::NONE,
                                                    result: lshr_v,
                                                    ops_start: os2,
                                                    ops_len: ol2,
                                                    aux: 0,
                                                },
                                            );
                                            let tr_id = func.insts.len() as u32;
                                            let tr_v = func.alloc_value(
                                                tr_id,
                                                TypeId::I8,
                                                ValueFlags::NONE,
                                            );
                                            let (os3, ol3) = func.push_operands(&[lshr_v.raw()]);
                                            let tr_iid = func.insert_inst_before(
                                                iid,
                                                wz_ir::Inst {
                                                    op: Opcode::Trunc,
                                                    flags: InstFlags::NONE,
                                                    result: tr_v,
                                                    ops_start: os3,
                                                    ops_len: ol3,
                                                    aux: 0,
                                                },
                                            );
                                            if let Some(m) = func.value_meta(c_pack) {
                                                extra_live.push(InstId::new(m.def));
                                            }
                                            if let Some(m) = func.value_meta(c3) {
                                                extra_live.push(InstId::new(m.def));
                                            }
                                            extra_live.push(sh_iid);
                                            extra_live.push(lshr_iid);
                                            extra_live.push(tr_iid);
                                            Some(tr_v)
                                        } else {
                                            None
                                        };
                                        if let Some(rep) = replacement {
                                            replace_all_uses_with(func, inst.result, rep);
                                            dead_loads.push(iid);
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if let Some(&raw) = ops.first() {
                        let s = SlotId::new(raw);
                        if s.index() < num_slots {
                            slot_bytes[s.index()] = [None; 8];
                        }
                    }
                }
                _ => {
                    for_each_inst_value_use(func, &inst, |v| {
                        if v.is_valid() {
                            val_slots.for_each_slot(v.index(), |s| {
                                slot_bytes[s.index()] = [None; 8];
                            });
                        }
                    });
                }
            }
        }
        for s in dirty.drain(..) {
            slot_bytes[s] = [None; 8];
        }
    }

    if !dead_loads.is_empty() {
        unlink_insts_batch(func, &dead_loads);
    }
    changed
}

#[derive(Copy, Clone)]
enum SlotContent {
    Fill {
        byte: ValueId,
        sz: u64,
    },
    Copy {
        src: ValueId,
        sz: u64,
        align: u32,
        src_readonly: bool,
    },
}

#[allow(clippy::too_many_arguments)]
fn invalidate_written_slot_content(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    val_slots: &crate::analysis::alias::SlotBitSets,
    slot_content: &mut [Option<SlotContent>],
    dirty_slots: &[usize],
    cache: &mut FxHashMap<ValueId, PtrDecomp>,
    written_dst: ValueId,
    written_sz: u64,
) {
    if written_dst.is_valid() {
        val_slots.for_each_slot(written_dst.index(), |s| {
            slot_content[s.index()] = None;
        });
    }
    let dst_base = ensure_decomp(cache, func, module, written_dst);
    for &si in dirty_slots {
        if let Some(SlotContent::Copy {
            src,
            sz,
            src_readonly,
            ..
        }) = slot_content[si]
        {
            if src_readonly {
                continue;
            }
            let src_base = ensure_decomp(cache, func, module, src);
            let disjoint = match (dst_base, src_base) {
                (Some(b1), Some(b2)) if bases_provably_disjoint(b1, b2) => true,
                _ => {
                    alias_cached(
                        func,
                        module,
                        escapes,
                        cache,
                        written_dst,
                        written_sz,
                        src,
                        sz,
                    ) == AliasResult::NoAlias
                }
            };
            if !disjoint {
                slot_content[si] = None;
            }
        }
    }
}

/// Forwards full-slot non-volatile `Memset(slot, byte, sz)` and `Memcpy`/`Memmove(slot, src, sz)`
/// through `NoEscape` stack slots within each basic block:
/// - `Memset(s, b, sz); Memcpy(dst, s, sz)` -> `Memset(dst, b, sz)`
/// - `Memcpy(s, orig, sz); Memcpy(dst, s, sz)` -> `Memcpy(dst, orig, sz)` (when `dst` and `orig`
///   are provably `NoAlias` and `orig` was not modified in between)
/// - `Memcpy(s, orig, sz); Memcpy(orig, s, sz)` -> delete redundant roundtrip copy!
/// Chained copies (`orig -> s0 -> s1 -> dst`) collapse in a single forward pass so subsequent DSE
/// deletes all redundant large temporary stack copies and initializations.
fn forward_noescape_slot_copies(
    func: &mut Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    origins: &EscapeAndOrigins,
    ptr_bytes: u32,
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }

    let escapes = &origins.escapes;
    let val_slots = &origins.val_slots;
    let exact_slot = &origins.exact_slot;

    // Reuse one `slot_content` table across blocks, resetting only dirty entries.
    let mut slot_content: Vec<Option<SlotContent>> = vec![None; num_slots];
    let mut dirty_slots: Vec<usize> = Vec::new();
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut dead_roundtrips: Vec<InstId> = Vec::new();
    let mut changed = false;

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        // Fast pre-check: forwarding requires at least 2 copy/memset ops in the same block
        // (at least one `Memcpy`/`Memmove` as consumer).
        let mut copy_count = 0u32;
        let mut has_memset = false;
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            match func.insts[cur.index()].op {
                Opcode::Memset => has_memset = true,
                Opcode::Memcpy | Opcode::Memmove => copy_count += 1,
                _ => {}
            }
            if copy_count >= 2 || (has_memset && copy_count >= 1) {
                break;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if !(copy_count >= 2 || (has_memset && copy_count >= 1)) {
            continue;
        }

        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let iid = cur;
            cur = func.inst_links[iid.index()].next;
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);

            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Select
                | Opcode::Phi
                | Opcode::ICmp
                | Opcode::Load => {}
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if let Some(&raw) = ops.first() {
                        let s = SlotId::new(raw);
                        if s.index() < num_slots {
                            slot_content[s.index()] = None;
                        }
                        for &si in &dirty_slots {
                            if let Some(SlotContent::Copy { src, .. }) = slot_content[si]
                                && val_slots.contains(src.index(), s)
                            {
                                slot_content[si] = None;
                            }
                        }
                    }
                }
                Opcode::Store => {
                    if let Some(&dst_raw) = ops.first() {
                        let dst = ValueId::new(dst_raw);
                        let sz = ops
                            .get(1)
                            .and_then(|&v| func.value_type(ValueId::new(v)))
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map_or(0, u64::from);
                        invalidate_written_slot_content(
                            func,
                            module,
                            escapes,
                            val_slots,
                            &mut slot_content,
                            &dirty_slots,
                            &mut decomp_cache,
                            dst,
                            sz,
                        );
                    }
                }
                Opcode::Memset => {
                    if ops.len() >= 4 {
                        let dst = ValueId::new(ops[0]);
                        let byte_v = ValueId::new(ops[1]);
                        let len_v = ValueId::new(ops[2]);
                        let len_u64 = const_int_of(func, len_v)
                            .and_then(|(c, _)| u64::try_from(c).ok());
                        invalidate_written_slot_content(
                            func,
                            module,
                            escapes,
                            val_slots,
                            &mut slot_content,
                            &dirty_slots,
                            &mut decomp_cache,
                            dst,
                            len_u64.unwrap_or(0),
                        );
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && dst.is_valid()
                            && let Some(s) = exact_slot.get(dst.index()).copied().flatten()
                            && escapes.get(s.index()).copied() == Some(EscapeKind::NoEscape)
                            && let Some(len_c) = len_u64
                            && let slot_sz = u64::from(func.slots[s.index()].size)
                            && slot_sz > 0
                            && len_c == slot_sz
                        {
                            if slot_content[s.index()].is_some()
                                || dirty_slots.len() < MAX_DIRTY_SLOTS
                            {
                                if slot_content[s.index()].is_none() {
                                    dirty_slots.push(s.index());
                                }
                                slot_content[s.index()] = Some(SlotContent::Fill {
                                    byte: byte_v,
                                    sz: slot_sz,
                                });
                            }
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if ops.len() >= 4 {
                        let dst = ValueId::new(ops[0]);
                        let src = ValueId::new(ops[1]);
                        let len_v = ValueId::new(ops[2]);
                        let cur_align = ops[3];
                        let len_u64 = const_int_of(func, len_v)
                            .and_then(|(c, _)| u64::try_from(c).ok());
                        let mut forwarded: Option<SlotContent> = None;
                        let mut deleted_roundtrip = false;

                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && src.is_valid()
                            && dst.is_valid()
                            && let Some(src_s) = exact_slot.get(src.index()).copied().flatten()
                            && escapes.get(src_s.index()).copied() == Some(EscapeKind::NoEscape)
                            && let Some(content) = slot_content[src_s.index()]
                            && let Some(len_c) = len_u64
                        {
                            match content {
                                SlotContent::Fill { byte, sz }
                                    if len_c == sz && !val_slots.contains(dst.index(), src_s) =>
                                {
                                    let op_idx = inst.ops_start as usize + 1;
                                    func.insts[iid.index()].op = Opcode::Memset;
                                    func.operand_pool[op_idx] = byte.raw();
                                    changed = true;
                                    forwarded = Some(SlotContent::Fill { byte, sz });
                                }
                                SlotContent::Copy {
                                    src: orig_src,
                                    sz,
                                    align: orig_align,
                                    src_readonly,
                                } if len_c == sz => {
                                    let _ = ensure_decomp(&mut decomp_cache, func, module, dst);
                                    let _ =
                                        ensure_decomp(&mut decomp_cache, func, module, orig_src);
                                    let al = alias_cached(
                                        func,
                                        module,
                                        escapes,
                                        &decomp_cache,
                                        dst,
                                        sz,
                                        orig_src,
                                        sz,
                                    );
                                    if al == AliasResult::MustAlias {
                                        // Redundant roundtrip: `orig -> s -> orig`.
                                        dead_roundtrips.push(iid);
                                        deleted_roundtrip = true;
                                        changed = true;
                                    } else if al == AliasResult::NoAlias {
                                        // Forward chain: `orig -> s -> dst` => `orig -> dst`.
                                        let new_align = cur_align.min(orig_align).max(1);
                                        let base_idx = inst.ops_start as usize;
                                        func.operand_pool[base_idx + 1] = orig_src.raw();
                                        func.operand_pool[base_idx + 3] = new_align;
                                        changed = true;
                                        forwarded = Some(SlotContent::Copy {
                                            src: orig_src,
                                            sz,
                                            align: new_align,
                                            src_readonly,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }

                        if deleted_roundtrip {
                            continue;
                        }

                        invalidate_written_slot_content(
                            func,
                            module,
                            escapes,
                            val_slots,
                            &mut slot_content,
                            &dirty_slots,
                            &mut decomp_cache,
                            dst,
                            len_u64.unwrap_or(0),
                        );

                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && dst.is_valid()
                            && let Some(dst_s) = exact_slot.get(dst.index()).copied().flatten()
                            && escapes.get(dst_s.index()).copied() == Some(EscapeKind::NoEscape)
                            && let Some(len_c) = len_u64
                            && let dst_sz = u64::from(func.slots[dst_s.index()].size)
                            && dst_sz > 0
                            && len_c == dst_sz
                        {
                            let new_content = if let Some(fc) = forwarded {
                                Some(fc)
                            } else if src.is_valid() && !val_slots.contains(src.index(), dst_s) {
                                let src_readonly = func.value_meta(src).is_some_and(|m| {
                                    m.flags.contains(ValueFlags::IS_PARAM)
                                        && m.flags.contains(ValueFlags::NO_ALIAS)
                                        && m.flags.contains(ValueFlags::READ_ONLY)
                                });
                                Some(SlotContent::Copy {
                                    src,
                                    sz: dst_sz,
                                    align: cur_align,
                                    src_readonly,
                                })
                            } else {
                                None
                            };
                            if let Some(nc) = new_content
                                && (slot_content[dst_s.index()].is_some()
                                    || dirty_slots.len() < MAX_DIRTY_SLOTS)
                            {
                                if slot_content[dst_s.index()].is_none() {
                                    dirty_slots.push(dst_s.index());
                                }
                                slot_content[dst_s.index()] = Some(nc);
                            }
                        }
                    }
                }
                _ => {
                    let eff = classify_inst_effect(func, &inst, effects);
                    if !matches!(eff, EffectKind::Pure | EffectKind::ReadOnly) {
                        for_each_inst_value_use(func, &inst, |v| {
                            if v.is_valid() {
                                val_slots.for_each_slot(v.index(), |s| {
                                    slot_content[s.index()] = None;
                                });
                            }
                        });
                        for &si in &dirty_slots {
                            if let Some(SlotContent::Copy {
                                src_readonly: false,
                                ..
                            }) = slot_content[si]
                            {
                                slot_content[si] = None;
                            }
                        }
                    }
                }
            }
        }

        for idx in dirty_slots.drain(..) {
            slot_content[idx] = None;
        }
        let _ = bb;
    }

    if !dead_roundtrips.is_empty() {
        unlink_insts_batch(func, &dead_roundtrips);
    }
    changed
}

/// Direct `sret` NRVO: when a function's `noalias` hidden struct-return (`sret`) parameter
/// has a single use across the entire function — a non-volatile full-slot
/// `Memcpy`/`Memmove(sret, slot_addr(S), S.size, align)` immediately preceding the sole
/// `Return` — construct `S` directly in `sret` and eliminate the local slot and copy.
fn eliminate_sret_slot_copy(func: &mut Function, origins: &EscapeAndOrigins) -> bool {
    let Some(sret_idx) = func.sig.sret_index() else {
        return false;
    };
    let Some(&sret_val) = func.params.get(sret_idx) else {
        return false;
    };
    let Some(sret_meta) = func.value_meta(sret_val) else {
        return false;
    };
    if sret_meta.ty != TypeId::PTR || !sret_meta.flags.contains(ValueFlags::NO_ALIAS) {
        return false;
    }

    let mut ret_bb: Option<BlockId> = None;
    let mut sret_use: Option<(BlockId, InstId)> = None;
    let mut sret_use_count = 0usize;

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Return {
                if ret_bb.is_some() {
                    return false;
                }
                ret_bb = Some(bb);
            }
            let mut uses_sret = false;
            for_each_inst_value_use(func, &inst, |u| {
                if u == sret_val {
                    uses_sret = true;
                }
            });
            if uses_sret {
                sret_use_count += 1;
                if sret_use_count > 1 {
                    return false;
                }
                sret_use = Some((bb, iid));
            }
        }
    }

    let (Some(ret_bb), Some((copy_bb, copy_iid))) = (ret_bb, sret_use) else {
        return false;
    };
    if copy_bb != ret_bb {
        return false;
    }

    let copy_inst = func.insts[copy_iid.index()];
    if !matches!(copy_inst.op, Opcode::Memcpy | Opcode::Memmove)
        || copy_inst.flags.contains(InstFlags::VOLATILE)
    {
        return false;
    }
    let ops = func.inst_raw_operands(&copy_inst);
    if ops.len() < 4 || ValueId::new(ops[0]) != sret_val {
        return false;
    }
    let src = ValueId::new(ops[1]);
    let len_v = ValueId::new(ops[2]);
    let copy_align = ops[3];
    let Some(slot) = origins.exact_slot.get(src.index()).copied().flatten() else {
        return false;
    };
    if origins.escapes.get(slot.index()).copied() == Some(EscapeKind::GlobalEscape) {
        return false;
    }
    let slot_meta = &func.slots[slot.index()];
    if slot_meta.size == 0 || copy_align < slot_meta.align {
        return false;
    }
    if !const_int_of(func, len_v).is_some_and(|(c, _)| c == u128::from(slot_meta.size)) {
        return false;
    }

    // Ensure nothing after `copy_iid` in `ret_bb` can access memory, trap, or call.
    let mut cur = func.inst_links[copy_iid.index()].next;
    while cur.is_valid() {
        let post_inst = func.insts[cur.index()];
        if !matches!(
            post_inst.op,
            Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::Return
        ) && classify_inst_effect(func, &post_inst, None) != EffectKind::Pure
        {
            return false;
        }
        cur = func.inst_links[cur.index()].next;
    }

    // Replace every `AddrOfSlot(slot)` with `sret_val` and remove the copy + slot lifetimes.
    let mut slot_addrs: Vec<(InstId, ValueId)> = Vec::new();
    let mut dead_insts: Vec<InstId> = vec![copy_iid];
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot => {
                    if func.inst_raw_operands(&inst).first().copied() == Some(slot.raw()) {
                        slot_addrs.push((iid, inst.result));
                    }
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if func.inst_raw_operands(&inst).first().copied() == Some(slot.raw()) {
                        dead_insts.push(iid);
                    }
                }
                _ => {}
            }
        }
    }
    if slot_addrs.is_empty() {
        return false;
    }

    unlink_insts_batch(func, &dead_insts);
    let mut addr_iids: Vec<InstId> = Vec::with_capacity(slot_addrs.len());
    for (aid, aval) in slot_addrs {
        replace_all_uses_with(func, aval, sret_val);
        addr_iids.push(aid);
    }
    unlink_insts_batch(func, &addr_iids);
    true
}

/// Returns `true` if `inst` touches `slot` beyond pure pointer derivation or lifetime markers.
#[inline]
fn inst_uses_slot_real(func: &Function, inst: &wz_ir::Inst, origins: &EscapeAndOrigins, slot: SlotId) -> bool {
    if matches!(
        inst.op,
        Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    ) {
        return false;
    }
    let mut hit = false;
    for_each_inst_value_use(func, inst, |v| {
        if !hit && v.is_valid() && origins.val_slots.contains(v.index(), slot) {
            hit = true;
        }
    });
    hit
}

/// Local slot-to-slot NRVO: eliminates large (`>= 32B`) full-slot `Memcpy`/`Memmove(dst_s, src_s, sz)`
/// when `src_s` and `dst_s` have strictly sequential, non-overlapping lifetimes proved by CFG
/// reachability (`dst_s` is never used on any path from entry before or bypassing `copy_iid`, and
/// `src_s` is never used after `copy_iid` or on any backedge looping through `copy_iid`).
fn eliminate_slot_to_slot_nrvo(func: &mut Function, origins: &EscapeAndOrigins) -> bool {
    if func.slots.len() < 2 || func.blocks.is_empty() || func.blocks.len() > 256 {
        return false;
    }

    let mut candidates: Vec<(BlockId, InstId, SlotId, SlotId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Memcpy | Opcode::Memmove)
                || inst.flags.contains(InstFlags::VOLATILE)
            {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 4 {
                continue;
            }
            let dst = ValueId::new(ops[0]);
            let src = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            let (Some(dst_s), Some(src_s)) = (
                origins.exact_slot.get(dst.index()).copied().flatten(),
                origins.exact_slot.get(src.index()).copied().flatten(),
            ) else {
                continue;
            };
            if dst_s == src_s {
                continue;
            }
            if origins.escapes.get(src_s.index()).copied() == Some(EscapeKind::GlobalEscape) {
                continue;
            }
            let src_meta = &func.slots[src_s.index()];
            let dst_meta = &func.slots[dst_s.index()];
            if src_meta.size < 32
                || src_meta.size != dst_meta.size
                || dst_meta.align < src_meta.align
            {
                continue;
            }
            if !const_int_of(func, len_v).is_some_and(|(c, _)| c == u128::from(src_meta.size)) {
                continue;
            }
            candidates.push((bb, iid, src_s, dst_s));
            if candidates.len() >= 32 {
                break;
            }
        }
        if candidates.len() >= 32 {
            break;
        }
    }

    if candidates.is_empty() {
        return false;
    }

    // Precompute per-slot real-use block masks in a single linear pass over the function
    // so each candidate BFS checks block touches in O(1) instead of rescanning instructions.
    let num_blocks = func.blocks.len();
    let mut cand_slot_idx: FxHashMap<SlotId, usize> = FxHashMap::default();
    for &(_, _, src_s, dst_s) in &candidates {
        let next = cand_slot_idx.len();
        cand_slot_idx.entry(src_s).or_insert(next);
        let next = cand_slot_idx.len();
        cand_slot_idx.entry(dst_s).or_insert(next);
    }
    let mut slot_touch_masks: Vec<[u64; 4]> = vec![[0u64; 4]; cand_slot_idx.len()];
    for bi in 0..num_blocks {
        let word = bi / 64;
        let bit = 1u64 << (bi % 64);
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::AddrOfSlot
                    | Opcode::PtrOffset
                    | Opcode::Bitcast
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            for_each_inst_value_use(func, &inst, |v| {
                if v.is_valid() {
                    origins.val_slots.for_each_slot(v.index(), |s| {
                        if let Some(&ci) = cand_slot_idx.get(&s) {
                            slot_touch_masks[ci][word] |= bit;
                        }
                    });
                }
            });
        }
    }

    let mut touched_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut visited = vec![false; num_blocks];
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    let mut changed = false;

    for (copy_bb, copy_iid, src_s, dst_s) in candidates {
        if touched_slots.contains(&src_s) || touched_slots.contains(&dst_s) {
            continue;
        }
        if !func.inst_links[copy_iid.index()].block.is_valid() {
            continue;
        }
        let dst_mask = slot_touch_masks[cand_slot_idx[&dst_s]];
        let src_mask = slot_touch_masks[cand_slot_idx[&src_s]];
        let touches = |mask: &[u64; 4], b: BlockId| -> bool {
            let idx = b.index();
            ((mask[idx / 64] >> (idx % 64)) & 1) != 0
        };

        // Check 1: No real use of `dst_s` anywhere reachable from `bb0` before or bypassing `copy_iid`.
        visited.fill(false);
        queue.clear();
        let entry = BlockId::new(0);
        visited[entry.index()] = true;
        queue.push_back(entry);
        let mut copy_bb_reachable = false;
        let mut dst_used_before = false;

        while let Some(b) = queue.pop_front() {
            if b == copy_bb {
                copy_bb_reachable = true;
                if touches(&dst_mask, b) {
                    for iid in func.block_insts(b) {
                        if iid == copy_iid {
                            break;
                        }
                        if inst_uses_slot_real(func, &func.insts[iid.index()], origins, dst_s) {
                            dst_used_before = true;
                            break;
                        }
                    }
                    if dst_used_before {
                        break;
                    }
                }
                // Do not traverse past `copy_bb` (all accesses after `copy_iid` are allowed).
                continue;
            }
            if touches(&dst_mask, b) {
                dst_used_before = true;
                break;
            }
            for &succ in func.block_succs(b) {
                if !visited[succ.index()] {
                    visited[succ.index()] = true;
                    queue.push_back(succ);
                }
            }
        }
        if !copy_bb_reachable || dst_used_before {
            continue;
        }

        // Check 2: No real use of `src_s` after `copy_iid` in `copy_bb` or in any block
        // reachable from `copy_bb`'s successors (including `copy_bb` itself if in a loop!).
        let mut src_used_after = false;
        if touches(&src_mask, copy_bb) {
            let mut cur = func.inst_links[copy_iid.index()].next;
            while cur.is_valid() {
                if inst_uses_slot_real(func, &func.insts[cur.index()], origins, src_s) {
                    src_used_after = true;
                    break;
                }
                cur = func.inst_links[cur.index()].next;
            }
            if src_used_after {
                continue;
            }
        }

        visited.fill(false);
        queue.clear();
        for &succ in func.block_succs(copy_bb) {
            if !visited[succ.index()] {
                visited[succ.index()] = true;
                queue.push_back(succ);
            }
        }
        while let Some(b) = queue.pop_front() {
            if touches(&src_mask, b) {
                src_used_after = true;
                break;
            }
            for &succ in func.block_succs(b) {
                if !visited[succ.index()] {
                    visited[succ.index()] = true;
                    queue.push_back(succ);
                }
            }
        }
        if src_used_after {
            continue;
        }

        // Rewrite every `AddrOfSlot(src_s)` to `AddrOfSlot(dst_s)`, remove the copy and
        // lifetime markers for both slots (widening `dst_s`'s lifetime cleanly).
        let mut dead_insts: Vec<InstId> = vec![copy_iid];
        let mut addr_pool_indices: Vec<usize> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::AddrOfSlot => {
                        if func.inst_raw_operands(&inst).first().copied() == Some(src_s.raw()) {
                            addr_pool_indices.push(inst.ops_start as usize);
                        }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if let Some(&raw) = func.inst_raw_operands(&inst).first()
                            && (raw == src_s.raw() || raw == dst_s.raw())
                        {
                            dead_insts.push(iid);
                        }
                    }
                    _ => {}
                }
            }
        }
        for idx in addr_pool_indices {
            func.operand_pool[idx] = dst_s.raw();
        }
        unlink_insts_batch(func, &dead_insts);
        touched_slots.insert(src_s);
        touched_slots.insert(dst_s);
        changed = true;
    }

    changed
}

struct CandidateWrite {
    iid: InstId,
    dst_val: ValueId,
    /// Value operand whose referenced slots have a read count contributed by this write
    /// (`ops[1]` for `Store`/`Memcpy`/`Memmove` when non-empty; `None` for `Memset`).
    read_val: Option<ValueId>,
    /// Number of destination slots in `val_slots[dst_val]` that currently have `read_count > 0`.
    remaining_read_dst_slots: u32,
    dead: bool,
}

/// Eliminates non-volatile `Store`s, `Memset`s, and slot-to-slot `Memcpy`/`Memmove`s
/// targeting `NoEscape` stack slots that are never read anywhere in `func`, cascading
/// dead chains in a single `O(I + S)` reference-counted worklist pass using precomputed
/// [`EscapeAndOrigins`].
fn eliminate_unread_noescape_slot_stores(
    func: &mut Function,
    origins: &EscapeAndOrigins,
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }

    let num_vals = func.values.len();
    let escapes = &origins.escapes;
    let live_insts = &origins.live_insts;
    let val_slots = &origins.val_slots;
    let may_be_non_slot = &origins.may_be_non_slot;

    // Reference count of live reads per slot; `u32::MAX` pins escaping slots as permanently read.
    let mut slot_read_count = vec![0u32; num_slots];
    for (s, cnt) in slot_read_count.iter_mut().enumerate() {
        if escapes.get(s).copied().unwrap_or(EscapeKind::GlobalEscape) != EscapeKind::NoEscape {
            *cnt = u32::MAX;
        }
    }

    let add_read = |counts: &mut [u32], v: ValueId| {
        if v.is_valid() {
            val_slots.for_each_slot(v.index(), |s| {
                let c = &mut counts[s.index()];
                *c = c.saturating_add(1);
            });
        }
    };

    let mut candidates: Vec<CandidateWrite> = Vec::new();
    let mut slot_writers: Vec<Vec<u32>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        if !func.inst_links[iid.index()].block.is_valid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            // Pure pointer propagation, address comparison, and lifetimes do not read slot bytes.
            Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Select
            | Opcode::Phi
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Bitcast => {
                if func.value_type(inst.result) != Some(TypeId::PTR)
                    && let Some(&src) = ops.first()
                {
                    add_read(&mut slot_read_count, ValueId::new(src));
                }
            }
            // Non-volatile Store writes only; volatile Store is observable.
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    if let Some(&ptr) = ops.first() {
                        add_read(&mut slot_read_count, ValueId::new(ptr));
                    }
                    if let Some(&val) = ops.get(1) {
                        add_read(&mut slot_read_count, ValueId::new(val));
                    }
                } else {
                    let read_val = ops.get(1).map(|&raw| ValueId::new(raw)).filter(|&v| {
                        v.is_valid() && v.index() < num_vals && !val_slots.is_empty(v.index())
                    });
                    if let Some(rv) = read_val {
                        add_read(&mut slot_read_count, rv);
                    }
                    if let Some(&ptr_raw) = ops.first() {
                        let ptr = ValueId::new(ptr_raw);
                        if ptr.is_valid()
                            && ptr.index() < num_vals
                            && !may_be_non_slot[ptr.index()]
                            && !val_slots.is_empty(ptr.index())
                        {
                            let w_idx = candidates.len() as u32;
                            val_slots.for_each_slot(ptr.index(), |s| {
                                slot_writers[s.index()].push(w_idx);
                            });
                            candidates.push(CandidateWrite {
                                iid,
                                dst_val: ptr,
                                read_val,
                                remaining_read_dst_slots: 0,
                                dead: false,
                            });
                        }
                    }
                }
            }
            // Non-volatile Memset writes only; volatile Memset is observable.
            Opcode::Memset => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    if let Some(&dst) = ops.first() {
                        add_read(&mut slot_read_count, ValueId::new(dst));
                    }
                } else if let Some(&dst_raw) = ops.first() {
                    let dst = ValueId::new(dst_raw);
                    if dst.is_valid()
                        && dst.index() < num_vals
                        && !may_be_non_slot[dst.index()]
                        && !val_slots.is_empty(dst.index())
                    {
                        let w_idx = candidates.len() as u32;
                        val_slots.for_each_slot(dst.index(), |s| {
                            slot_writers[s.index()].push(w_idx);
                        });
                        candidates.push(CandidateWrite {
                            iid,
                            dst_val: dst,
                            read_val: None,
                            remaining_read_dst_slots: 0,
                            dead: false,
                        });
                    }
                }
            }
            // Memcpy / Memmove read from `src` (`ops[1]`); volatile also observes `dst`.
            Opcode::Memcpy | Opcode::Memmove => {
                if let Some(&src) = ops.get(1) {
                    add_read(&mut slot_read_count, ValueId::new(src));
                }
                if inst.flags.contains(InstFlags::VOLATILE) {
                    if let Some(&dst) = ops.first() {
                        add_read(&mut slot_read_count, ValueId::new(dst));
                    }
                } else if let (Some(&dst_raw), Some(&src_raw)) = (ops.first(), ops.get(1)) {
                    let dst = ValueId::new(dst_raw);
                    let src = ValueId::new(src_raw);
                    if dst.is_valid()
                        && dst.index() < num_vals
                        && !may_be_non_slot[dst.index()]
                        && !val_slots.is_empty(dst.index())
                    {
                        let read_val = (src.is_valid()
                            && src.index() < num_vals
                            && !val_slots.is_empty(src.index()))
                        .then_some(src);
                        let w_idx = candidates.len() as u32;
                        val_slots.for_each_slot(dst.index(), |s| {
                            slot_writers[s.index()].push(w_idx);
                        });
                        candidates.push(CandidateWrite {
                            iid,
                            dst_val: dst,
                            read_val,
                            remaining_read_dst_slots: 0,
                            dead: false,
                        });
                    }
                }
            }
            // All other instructions (Load, Atomic*, VecMaskedLoad, Calls, InlineAsm, etc.)
            // conservatively mark any referenced slot as read.
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    add_read(&mut slot_read_count, v);
                });
            }
        }
    }

    if candidates.is_empty() {
        return false;
    }

    // Initialize per-candidate live destination slot counts and seed dead worklist.
    let mut dead_worklist: Vec<usize> = Vec::new();
    for (w_idx, cand) in candidates.iter_mut().enumerate() {
        let mut live_dsts = 0u32;
        val_slots.for_each_slot(cand.dst_val.index(), |s| {
            if slot_read_count[s.index()] > 0 {
                live_dsts += 1;
            }
        });
        cand.remaining_read_dst_slots = live_dsts;
        if live_dsts == 0 {
            dead_worklist.push(w_idx);
        }
    }

    if dead_worklist.is_empty() {
        return false;
    }

    let mut dead_stores: Vec<InstId> = Vec::new();
    while let Some(w_idx) = dead_worklist.pop() {
        if candidates[w_idx].dead {
            continue;
        }
        candidates[w_idx].dead = true;
        dead_stores.push(candidates[w_idx].iid);

        if let Some(rv) = candidates[w_idx].read_val {
            val_slots.for_each_slot(rv.index(), |s| {
                let si = s.index();
                if slot_read_count[si] < u32::MAX && slot_read_count[si] > 0 {
                    slot_read_count[si] -= 1;
                    if slot_read_count[si] == 0 {
                        for &dep_w in &slot_writers[si] {
                            let di = dep_w as usize;
                            if !candidates[di].dead {
                                candidates[di].remaining_read_dst_slots -= 1;
                                if candidates[di].remaining_read_dst_slots == 0 {
                                    dead_worklist.push(di);
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    unlink_insts_batch(func, &dead_stores);
    true
}

#[inline]
fn ensure_decomp(
    cache: &mut FxHashMap<ValueId, PtrDecomp>,
    func: &Function,
    module: Option<&Module>,
    ptr: ValueId,
) -> Option<BaseObj> {
    if ptr.is_invalid() {
        return None;
    }
    let decomp = cache
        .entry(ptr)
        .or_insert_with(|| decompose_ptr(func, module, ptr));
    Some(decomp.base)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn alias_cached(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    cache: &FxHashMap<ValueId, PtrDecomp>,
    p1: ValueId,
    sz1: u64,
    p2: ValueId,
    sz2: u64,
) -> AliasResult {
    if p1 == p2 {
        return AliasResult::MustAlias;
    }
    if p1.is_valid()
        && p2.is_valid()
        && let (Some(d1), Some(d2)) = (cache.get(&p1), cache.get(&p2))
    {
        return alias_decomposed(func, escapes, d1, sz1, d2, sz2);
    }
    alias_with_module(func, module, escapes, p1, sz1, p2, sz2)
}

/// Fast soundness-preserving check for `BaseObj` pairs that `alias_decomposed` unconditionally
/// classifies as `AliasResult::NoAlias` when `b1 != b2`.
#[inline]
fn bases_provably_disjoint(b1: BaseObj, b2: BaseObj) -> bool {
    if b1 == b2 {
        return false;
    }
    matches!(
        (b1, b2),
        (
            BaseObj::Slot(_),
            BaseObj::Slot(_)
                | BaseObj::GlobalData(_)
                | BaseObj::GlobalFunc(_)
                | BaseObj::Param(_)
                | BaseObj::HeapAlloc(_)
        ) | (
            BaseObj::GlobalData(_)
                | BaseObj::GlobalFunc(_)
                | BaseObj::Param(_)
                | BaseObj::HeapAlloc(_),
            BaseObj::Slot(_)
        ) | (
            BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_),
            BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_) | BaseObj::HeapAlloc(_)
        ) | (
            BaseObj::HeapAlloc(_),
            BaseObj::GlobalData(_)
                | BaseObj::GlobalFunc(_)
                | BaseObj::Param(_)
                | BaseObj::HeapAlloc(_)
        ) | (BaseObj::Param(_), BaseObj::HeapAlloc(_))
    )
}

/// Local intra-block backward scan eliminating overwritten non-volatile stores,
/// using memoized [`PtrDecomp`] per SSA value and `BaseObj`-bucketed `VecDeque`s.
fn eliminate_local_overwritten_stores(
    func: &mut Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    ptr_bytes: u32,
) -> bool {
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut all_dead: Vec<InstId> = Vec::new();
    let mut killing_stores: FxHashMap<BaseObj, VecDeque<(ValueId, u64)>> = FxHashMap::default();
    let mut insts: Vec<InstId> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        // Fast pre-check: local overwritten store elimination requires at least 2 memory writes
        // in the block; skip allocating `insts` for the majority of blocks with 0 or 1 stores.
        let mut write_count = 0u32;
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            if matches!(
                func.insts[cur.index()].op,
                Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
            ) {
                write_count += 1;
                if write_count >= 2 {
                    break;
                }
            }
            cur = func.inst_links[cur.index()].next;
        }
        if write_count < 2 {
            continue;
        }

        insts.clear();
        insts.extend(func.block_insts(bb));
        killing_stores.clear();

        let invalidate_read = |buckets: &mut FxHashMap<BaseObj, VecDeque<(ValueId, u64)>>,
                               cache: &FxHashMap<ValueId, PtrDecomp>,
                               read_ptr: ValueId,
                               read_base: Option<BaseObj>,
                               read_sz: u64| {
            buckets.retain(|&base, queue| {
                if let Some(rb) = read_base
                    && bases_provably_disjoint(rb, base)
                {
                    return true;
                }
                queue.retain(|&(kp, ksz)| {
                    alias_cached(func, module, escapes, cache, read_ptr, read_sz, kp, ksz)
                        == AliasResult::NoAlias
                });
                !queue.is_empty()
            });
        };

        let record_kill = |buckets: &mut FxHashMap<BaseObj, VecDeque<(ValueId, u64)>>,
                           base: BaseObj,
                           ptr: ValueId,
                           sz: u64| {
            let queue = buckets.entry(base).or_default();
            if queue.len() >= MAX_KILLING_STORES {
                queue.pop_front();
            }
            queue.push_back((ptr, sz));
        };

        for &iid in insts.iter().rev() {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);

            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        killing_stores.clear();
                        continue;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let Some(sz) = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map(u64::from)
                    else {
                        killing_stores.clear();
                        continue;
                    };

                    let base = ensure_decomp(&mut decomp_cache, func, module, ptr);
                    let overwritten = base.is_some_and(|b| {
                        killing_stores.get(&b).is_some_and(|q| {
                            q.iter().any(|&(kp, ksz)| {
                                ksz >= sz
                                    && alias_cached(
                                        func,
                                        module,
                                        escapes,
                                        &decomp_cache,
                                        ptr,
                                        sz,
                                        kp,
                                        sz,
                                    ) == AliasResult::MustAlias
                            })
                        })
                    });
                    if overwritten {
                        all_dead.push(iid);
                    } else if let Some(b) = base {
                        record_kill(&mut killing_stores, b, ptr, sz);
                    }
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.is_empty() {
                        killing_stores.clear();
                        continue;
                    }
                    if killing_stores.is_empty() {
                        continue;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let sz = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map_or(0, u64::from);
                    let base = ensure_decomp(&mut decomp_cache, func, module, ptr);
                    invalidate_read(&mut killing_stores, &decomp_cache, ptr, base, sz);
                }
                Opcode::VecMaskedLoad => {
                    if ops.is_empty() {
                        killing_stores.clear();
                        continue;
                    }
                    if killing_stores.is_empty() {
                        continue;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let sz = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map_or(0, u64::from);
                    let base = ensure_decomp(&mut decomp_cache, func, module, ptr);
                    invalidate_read(&mut killing_stores, &decomp_cache, ptr, base, sz);
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                        killing_stores.clear();
                        continue;
                    }
                    let dst = ValueId::new(ops[0]);
                    let src = ValueId::new(ops[1]);
                    let const_len = const_int_of(func, ValueId::new(ops[2]))
                        .and_then(|(c, _)| u64::try_from(c).ok());
                    if let Some(len) = const_len {
                        if len == 0 {
                            continue;
                        }
                        let dst_base = ensure_decomp(&mut decomp_cache, func, module, dst);
                        let overwritten = dst_base.is_some_and(|b| {
                            killing_stores.get(&b).is_some_and(|q| {
                                q.iter().any(|&(kp, ksz)| {
                                    ksz >= len
                                        && alias_cached(
                                            func,
                                            module,
                                            escapes,
                                            &decomp_cache,
                                            dst,
                                            len,
                                            kp,
                                            len,
                                        ) == AliasResult::MustAlias
                                })
                            })
                        });
                        if overwritten {
                            all_dead.push(iid);
                            continue;
                        }
                        let src_base = ensure_decomp(&mut decomp_cache, func, module, src);
                        // Reads happen before writes for overlapping memmove: invalidate
                        // later kills that `src` may read before recording `dst`.
                        if !killing_stores.is_empty() {
                            invalidate_read(&mut killing_stores, &decomp_cache, src, src_base, len);
                        }
                        // Only let `dst` kill earlier writes when provably disjoint from `src`
                        // so overlapping `memmove(p, p + k, n)` never drops writes feeding `src`.
                        if let Some(db) = dst_base
                            && alias_cached(
                                func,
                                module,
                                escapes,
                                &decomp_cache,
                                dst,
                                len,
                                src,
                                len,
                            ) == AliasResult::NoAlias
                        {
                            record_kill(&mut killing_stores, db, dst, len);
                        }
                    } else if !killing_stores.is_empty() {
                        let src_base = ensure_decomp(&mut decomp_cache, func, module, src);
                        invalidate_read(&mut killing_stores, &decomp_cache, src, src_base, 0);
                    }
                }
                Opcode::Memset => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 {
                        killing_stores.clear();
                        continue;
                    }
                    let dst = ValueId::new(ops[0]);
                    if let Some(len) = const_int_of(func, ValueId::new(ops[2]))
                        .and_then(|(c, _)| u64::try_from(c).ok())
                    {
                        if len == 0 {
                            all_dead.push(iid);
                            continue;
                        }
                        let dst_base = ensure_decomp(&mut decomp_cache, func, module, dst);
                        let overwritten = dst_base.is_some_and(|b| {
                            killing_stores.get(&b).is_some_and(|q| {
                                q.iter().any(|&(kp, ksz)| {
                                    ksz >= len
                                        && alias_cached(
                                            func,
                                            module,
                                            escapes,
                                            &decomp_cache,
                                            dst,
                                            len,
                                            kp,
                                            len,
                                        ) == AliasResult::MustAlias
                                })
                            })
                        });
                        if overwritten {
                            all_dead.push(iid);
                        } else if let Some(db) = dst_base {
                            record_kill(&mut killing_stores, db, dst, len);
                        }
                    }
                }
                Opcode::VecMaskedStore | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => {
                    if !killing_stores.is_empty()
                        && classify_inst_effect(func, &inst, effects) != EffectKind::Pure
                    {
                        killing_stores.clear();
                    }
                }
            }
        }
    }

    if all_dead.is_empty() {
        false
    } else {
        unlink_insts_batch(func, &all_dead);
        true
    }
}

// ---------------------------------------------------------------------------
// Aggressive Dead Code Elimination (ADCE)
// ---------------------------------------------------------------------------

#[inline]
fn is_adce_root(
    func: &Function,
    inst: &wz_ir::Inst,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    match inst.op {
        // Pure SSA, constants, arithmetic, bitwise, comparisons, casts, floats, SIMD, addressing:
        // never ADCE roots.
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Phi
        | Opcode::ExtractResult
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Neg
        | Opcode::AddOverflow
        | Opcode::SubOverflow
        | Opcode::MulOverflow
        | Opcode::AddCarry
        | Opcode::SubBorrow
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Rotl
        | Opcode::Rotr
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Bswap
        | Opcode::BitRev
        | Opcode::ICmp
        | Opcode::Select
        | Opcode::Trunc
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::Bitcast
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::FCopySign
        | Opcode::Fma
        | Opcode::FCmp
        | Opcode::FPTrunc
        | Opcode::FPExt
        | Opcode::SIToFP
        | Opcode::UIToFP
        | Opcode::FPToSISat
        | Opcode::FPToUISat
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::PtrOffset
        | Opcode::VecSplat
        | Opcode::VecExtractLane
        | Opcode::VecInsertLane
        | Opcode::VecShuffle
        | Opcode::VecSwizzle
        | Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor
        | Opcode::VecPopcnt
        | Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU
        | Opcode::VecSDot
        | Opcode::VecUDot
        | Opcode::VecSadZero
        | Opcode::VecMovemask
        | Opcode::VecSelect => false,

        // Non-volatile, non-atomic loads have no observable side effects (invalid-pointer
        // dereference is UB, not a defined trap); keep only volatile loads as ADCE roots.
        Opcode::Load => inst.flags.contains(InstFlags::VOLATILE),

        // Lifetime markers for dead slots (zero live `AddrOfSlot` uses) are swept in
        // `run_adce` after liveness propagation so orphaned `sret`/SROA lifetimes never
        // block `ScanUnrollPass` / `ByteReductionsPass` / `LicmPass`.
        Opcode::LifetimeStart | Opcode::LifetimeEnd => false,

        // Terminators, EH pads, memory writes, atomics, and unchecked traps:
        // always ADCE roots.
        Opcode::Jump
        | Opcode::Branch
        | Opcode::Switch
        | Opcode::Return
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::Resume
        | Opcode::Invoke
        | Opcode::TailCall
        | Opcode::CatchSwitch
        | Opcode::CatchRet
        | Opcode::CleanupRet
        | Opcode::LandingPad
        | Opcode::CatchPad
        | Opcode::CleanupPad
        | Opcode::IndirectCall
        | Opcode::Store
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore
        | Opcode::Memset
        | Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::AtomicLoad
        | Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::Fence
        | Opcode::FPToSI
        | Opcode::FPToUI => true,

        // Direct calls, integer div/rem, inline asm, and any future opcodes:
        // defer to `classify_inst_effect`.
        _ => {
            inst.op.is_terminator()
                || inst.op.is_eh_pad()
                || classify_inst_effect(func, inst, effects) != EffectKind::Pure
        }
    }
}

fn run_adce(
    func: &mut Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    pre_dse_live_insts: &[InstId],
    dse_changed: bool,
) -> bool {
    let num_insts = func.insts.len();
    let mut live = vec![false; num_insts];
    let mut worklist: Vec<InstId> = Vec::new();
    let mut lifetime_insts: Vec<InstId> = Vec::new();
    let mut total_insts = 0usize;
    let mut live_count = 0usize;

    // Seed all root side-effecting, control-flow, and EH instructions, deferring
    // `LifetimeStart`/`LifetimeEnd` until we know which slots still have a live `AddrOfSlot`.
    if !pre_dse_live_insts.is_empty() {
        for &iid in pre_dse_live_insts {
            if dse_changed && !func.inst_links[iid.index()].block.is_valid() {
                continue;
            }
            total_insts += 1;
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                lifetime_insts.push(iid);
            } else if is_adce_root(func, &inst, effects) {
                live[iid.index()] = true;
                live_count += 1;
                worklist.push(iid);
            }
        }
    } else {
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                total_insts += 1;
                let inst = func.insts[iid.index()];
                if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                    lifetime_insts.push(iid);
                } else if is_adce_root(func, &inst, effects) {
                    live[iid.index()] = true;
                    live_count += 1;
                    worklist.push(iid);
                }
            }
        }
    }

    let mut slot_has_live_addr = if lifetime_insts.is_empty() {
        Vec::new()
    } else {
        vec![false; func.slots.len()]
    };

    // Transitively mark operand-defining instructions live.
    while let Some(iid) = worklist.pop() {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && !slot_has_live_addr.is_empty()
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let si = SlotId::new(raw).index();
            if si < slot_has_live_addr.len() {
                slot_has_live_addr[si] = true;
            }
        }
        for_each_inst_value_use(func, &inst, |v| {
            let Some(meta) = func.value_meta(v) else {
                return;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return;
            }
            let def_iid = InstId::new(meta.def);
            if def_iid.index() < num_insts
                && !live[def_iid.index()]
                && func.inst_links[def_iid.index()].block.is_valid()
            {
                live[def_iid.index()] = true;
                live_count += 1;
                worklist.push(def_iid);
            }
        });
    }

    // Keep `LifetimeStart`/`LifetimeEnd` only for slots with at least one live `AddrOfSlot`.
    for iid in lifetime_insts {
        let inst = func.insts[iid.index()];
        let keep = func
            .inst_raw_operands(&inst)
            .first()
            .is_some_and(|&raw| {
                slot_has_live_addr
                    .get(SlotId::new(raw).index())
                    .copied()
                    .unwrap_or(false)
            });
        if keep {
            live[iid.index()] = true;
            live_count += 1;
        }
    }

    // Fast path: every linked instruction is live; skip the sweep pass entirely.
    if live_count == total_insts {
        return false;
    }

    // Sweep all unmarked pure instructions cleanly.
    let mut dead: Vec<InstId> = Vec::with_capacity(total_insts.saturating_sub(live_count));
    if !pre_dse_live_insts.is_empty() {
        for &iid in pre_dse_live_insts {
            if dse_changed && !func.inst_links[iid.index()].block.is_valid() {
                continue;
            }
            if !live[iid.index()] {
                dead.push(iid);
            }
        }
    } else {
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                if !live[iid.index()] {
                    dead.push(iid);
                }
            }
        }
    }

    let changed = !dead.is_empty();
    unlink_insts_batch(func, &dead);
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, InstFlags, InterpConfig, ModuleBuilder, Opcode, TargetSpec, TypeId,
        ValueFlags, ValueRange,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::OptPipelineConfig;

    #[test]
    fn dse_eliminates_overwritten_and_unread_noescape_stores_and_adce_sweeps_pure() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "dse_adce",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let out_ptr = fb.param(0);
            let x = fb.param(1);
            fb.add_value_flags(out_ptr, ValueFlags::NO_ALIAS);

            let dead_slot = fb.create_slot(8, 8);
            let live_slot = fb.create_slot(8, 8);

            fb.switch_to_block(bb0);
            let p_dead = fb.addr_of_slot(dead_slot);
            let p_live = fb.addr_of_slot(live_slot);

            // Dead pure computation with ValueRange metadata (must be swept & range scrubbed).
            let c99 = fb.const_int(TypeId::I64, 99);
            let dead_arith = fb.add(x, c99);
            fb.set_value_range(dead_arith, ValueRange::new(0, 1000));

            // Store to unread NoEscape slot -> eliminated by DSE, then dead_arith swept by ADCE!
            fb.store(p_dead, dead_arith, 8);

            // Overwritten store on live_slot with no intervening aliasing load -> first store dead!
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.store(p_live, c1, 8);
            // Intervening load from NoAlias param does NOT alias live_slot.
            let loaded_param = fb.load(out_ptr, TypeId::I64, 8);
            fb.store(p_live, c2, 8);
            let from_live = fb.load(p_live, TypeId::I64, 8);

            // Overwritten store to param pointer (same base, same offset, no intervening load).
            fb.store(out_ptr, c1, 8);
            let final_val = fb.add(loaded_param, from_live);
            fb.store(out_ptr, final_val, 8);

            fb.ret(&[final_val]);
            fb.finish();
        }

        let g = mb.add_data(
            "buf",
            8,
            wz_ir::DataSection::Data,
            10u64.to_le_bytes().to_vec(),
        );
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let gp = fb.addr_of_data(g);
            let c5 = fb.const_int(TypeId::I64, 5);
            let res = fb.call(fid, &[gp, c5], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        let store_count = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            store_count, 2,
            "expected only 2 live stores remaining (live_slot final + out_ptr final)"
        );
        assert!(
            f.value_ranges.is_empty(),
            "ADCE must scrub value_ranges for unlinked pure values"
        );
    }

    #[test]
    fn dse_preserves_volatile_and_intervening_aliasing_load() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("keep_stores", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let slot = fb.create_slot(8, 8);
            let vslot = fb.create_slot(8, 8);

            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            let vp = fb.addr_of_slot(vslot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);

            // Volatile stores to an unread slot must NEVER be eliminated.
            fb.store_with_flags(vp, c1, 8, InstFlags::VOLATILE);
            fb.store_with_flags(vp, c2, 8, InstFlags::VOLATILE);

            // Intervening load between two stores to the same slot keeps the first store live.
            fb.store(p, c1, 8);
            let mid = fb.load(p, TypeId::I64, 8);
            fb.store(p, c2, 8);
            let last = fb.load(p, TypeId::I64, 8);
            let sum = fb.add(mid, last);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            fid,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        let store_count = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(store_count, 4, "all 4 stores (2 volatile + 2 observed) must survive");
    }

    #[test]
    fn dse_forwards_noescape_memset_chain_and_eliminates_temp_slots() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "init_chain",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let out_ptr = fb.param(0);
            let s0 = fb.create_slot(64, 8);
            let s1 = fb.create_slot(64, 8);

            fb.switch_to_block(bb0);
            let p0 = fb.addr_of_slot(s0);
            let p1 = fb.addr_of_slot(s1);
            let zero = fb.const_int(TypeId::I8, 0x5a);
            let len = fb.const_int(TypeId::I64, 64);
            fb.memset(p0, zero, len, 8, false);
            fb.memcpy(p1, p0, len, 8, false);
            fb.memcpy(out_ptr, p1, len, 8, false);
            fb.ret(&[]);
            fb.finish();
        }
        let g = mb.add_data("buf", 8, wz_ir::DataSection::Data, vec![0u8; 64]);
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let gp = fb.addr_of_data(g);
            let _ = fb.call(fid, &[gp], TypeId::VOID, None, None);
            let loaded = fb.load(gp, TypeId::I64, 8);
            fb.ret(&[loaded]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        let mem_ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .filter(|op| matches!(op, Opcode::Memset | Opcode::Memcpy | Opcode::Memmove))
            .collect();
        assert_eq!(
            mem_ops,
            vec![Opcode::Memset],
            "chained slot memset->memcpy->memcpy must collapse to a single Memset on out_ptr"
        );
    }

    #[test]
    fn dse_preserves_store_read_by_memcpy() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("memcpy_read", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let src = fb.create_slot(8, 8);
            let dst = fb.create_slot(8, 8);

            fb.switch_to_block(bb0);
            let p_src = fb.addr_of_slot(src);
            let p_dst = fb.addr_of_slot(dst);
            let c77 = fb.const_int(TypeId::I64, 77);
            let len = fb.const_int(TypeId::I64, 8);
            fb.store(p_src, c77, 8);
            fb.memcpy(p_dst, p_src, len, 8, false);
            let out = fb.load(p_dst, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        diff_check_pass(
            &module,
            &DseAdcePass,
            fid,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("store feeding memcpy must NOT be eliminated");
    }

    #[test]
    fn dse_kills_dead_memset_and_preserves_volatile_and_self_memmove() {
        // 1) Dead Memset(32) overwritten by disjoint Memcpy(32) is eliminated;
        //    dead Store(dst) overwritten by Memset(32) is eliminated too.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "memset_overwritten_by_memcpy",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let src_ptr = fb.param(0);
            let slot = fb.create_slot(32, 16);
            fb.switch_to_block(bb0);
            let dst = fb.addr_of_slot(slot);
            let dead_val = fb.const_int(TypeId::I64, 123);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len32 = fb.const_int(TypeId::I64, 32);
            fb.store(dst, dead_val, 8);
            fb.memset(dst, z8, len32, 16, false);
            fb.memcpy(dst, src_ptr, len32, 1, false);
            let out = fb.load(dst, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        // 2) Self-overlapping Memmove(p, p, 8) must keep earlier Store(p, 77).
        let fid_self = mb.declare_function(
            "self_memmove_keeps_store",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_self);
            let bb0 = fb.create_block();
            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            let v77 = fb.const_int(TypeId::I64, 77);
            let len8 = fb.const_int(TypeId::I64, 8);
            fb.store(p, v77, 8);
            fb.memmove(p, p, len8, 8, false);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        // 3) Volatile Memset overwritten by Store must survive.
        let fid_vol = mb.declare_function(
            "volatile_memset_kept",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_vol);
            let bb0 = fb.create_block();
            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len8 = fb.const_int(TypeId::I64, 8);
            let v9 = fb.const_int(TypeId::I64, 9);
            fb.memset(p, z8, len8, 8, true);
            fb.store(p, v9, 8);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        // 4) Overwritten Memcpy(tmp, src, 8) followed by Memset(tmp, 0, 8) is killed.
        let fid_dead_cp = mb.declare_function(
            "dead_memcpy_before_memset",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_dead_cp);
            let bb0 = fb.create_block();
            let src_ptr = fb.param(0);
            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len8 = fb.const_int(TypeId::I64, 8);
            fb.memcpy(p, src_ptr, len8, 1, false);
            fb.memset(p, z8, len8, 8, false);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        diff_check_pass(&module, &DseAdcePass, fid_self, &[], cfg.clone(), InterpConfig::default())
            .expect("self memmove must preserve preceding store");

        let mut analyses = FunctionAnalysisCache::default();
        for f_id in [fid, fid_self, fid_vol, fid_dead_cp] {
            DseAdcePass
                .run(module.defined_func_mut(f_id).unwrap(), None, &cfg, &mut analyses)
                .expect("DseAdcePass must succeed");
        }
        wz_ir::verify_module(&module).expect("module must verify after DSE");

        let ops_of = |id: FuncId| -> Vec<Opcode> {
            let f = module.defined_func(id).unwrap();
            f.block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .filter(|op| {
                    matches!(
                        op,
                        Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
                    )
                })
                .collect()
        };
        assert_eq!(ops_of(fid), vec![Opcode::Memcpy]);
        assert_eq!(ops_of(fid_self), vec![Opcode::Store, Opcode::Memmove]);
        assert_eq!(ops_of(fid_vol), vec![Opcode::Memset, Opcode::Store]);
        assert_eq!(ops_of(fid_dead_cp), vec![Opcode::Memset]);
    }

    #[test]
    fn dse_cascades_deep_unread_noescape_chain_and_multiword_slots() {
        // Create 72 stack slots (> 64, exercising the multi-word SlotBitSets path)
        // chained in a 24-deep unread copy cascade (exceeding the old 16-iteration cap!),
        // plus one live slot that must survive, and a bucketed overwritten store test.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "deep_cascade",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            let slots: Vec<SlotId> = (0..72).map(|_| fb.create_slot(8, 8)).collect();
            fb.switch_to_block(bb0);

            let len8 = fb.const_int(TypeId::I64, 8);
            // 24-deep dead cascade on slots 48..72 (slot 71 is never read).
            let mut prev = fb.addr_of_slot(slots[48]);
            fb.store(prev, x, 8);
            for &s in &slots[49..72] {
                let next = fb.addr_of_slot(s);
                fb.memcpy(next, prev, len8, 8, false);
                prev = next;
            }

            // Live slots 0 and 1 with interleaved overwritten stores and disjoint loads.
            let p0 = fb.addr_of_slot(slots[0]);
            let p1 = fb.addr_of_slot(slots[1]);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.store(p0, c1, 8); // overwritten by store(p0, x) despite load(p1)
            fb.store(p1, c2, 8);
            let v1 = fb.load(p1, TypeId::I64, 8); // disjoint from p0!
            fb.store(p0, x, 8);
            let v0 = fb.load(p0, TypeId::I64, 8);
            let sum = fb.add(v0, v1);
            fb.ret(&[sum]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            fid,
            &[wz_ir::InterpValue::i64(40)],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must preserve semantics");

        let f = after.defined_func(fid).unwrap();
        let mem_writes: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .filter(|op| {
                matches!(
                    op,
                    Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
                )
            })
            .collect();
        // Entire 24-deep cascade + overwritten store to p0 must be gone, leaving only
        // the 2 live stores (p1 = 2, p0 = x).
        assert_eq!(mem_writes, vec![Opcode::Store, Opcode::Store]);
    }

    #[test]
    fn adce_deletes_dead_nonvolatile_loads_and_preserves_volatile_and_live_loads() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "vec_drop_noop_loads",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let ptr = fb.param(0);
            fb.switch_to_block(bb0);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(ptr, off8);
            // Dead non-volatile loads (mirrors no-op Vec<u8>::drop field loads) must be swept
            // along with their now-dead `PtrOffset`.
            let _dead1 = fb.load(p8, TypeId::I64, 8);
            let _dead2 = fb.load(ptr, TypeId::I64, 8);
            // Dead volatile load MUST remain live.
            let _vol = fb.load_with_flags(ptr, TypeId::I64, 8, InstFlags::VOLATILE);
            // Live non-volatile load fed to `Return` MUST remain live.
            let live = fb.load(ptr, TypeId::I64, 8);
            fb.ret(&[live]);
            fb.finish();
        }
        let mut bytes = 11u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&22u64.to_le_bytes());
        let g = mb.add_data("vec_buf", 8, wz_ir::DataSection::Data, bytes);
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let gp = fb.addr_of_data(g);
            let res = fb.call(fid, &[gp], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        let f = after.defined_func(fid).unwrap();
        let load_count = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        let ptr_off_count = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::PtrOffset)
            .count();
        assert_eq!(load_count, 2, "only the volatile load and live load must remain");
        assert_eq!(ptr_off_count, 0, "dead PtrOffset feeding only deleted load must be swept");
    }

    #[test]
    fn adce_sweeps_orphaned_lifetime_markers_for_dead_slots_and_preserves_live_ones() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "orphaned_lifetimes",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let dead_slot = fb.create_slot(32, 8);
            let live_slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            // Dead slot: only orphaned lifetime markers (zero live `AddrOfSlot` uses).
            fb.lifetime_start(dead_slot);
            fb.lifetime_end(dead_slot);
            // Live slot: accessed via `AddrOfSlot` + `Store`/`Load`.
            fb.lifetime_start(live_slot);
            let p = fb.addr_of_slot(live_slot);
            fb.store(p, x, 8);
            let v = fb.load(p, TypeId::I64, 8);
            fb.lifetime_end(live_slot);
            fb.ret(&[v]);
            fb.finish();
        }
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c42 = fb.const_int(TypeId::I64, 42);
            let r = fb.call(fid, &[c42], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");
        let f = after.defined_func(fid).unwrap();
        let mut dead_markers = 0usize;
        let mut live_markers = 0usize;
        for iid in f.block_insts(BlockId::new(0)) {
            let inst = f.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                let sid = SlotId::new(f.inst_raw_operands(&inst)[0]);
                if sid == SlotId::new(0) {
                    dead_markers += 1;
                } else if sid == SlotId::new(1) {
                    live_markers += 1;
                }
            }
        }
        assert_eq!(dead_markers, 0, "orphaned lifetimes for dead slot must be swept");
        assert_eq!(live_markers, 2, "lifetimes for live slot must be preserved");
    }

    #[test]
    fn dse_forwards_noescape_memcpy_chain_and_deletes_roundtrip() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "copy_chain_and_roundtrip",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let tmp1 = fb.create_slot(64, 8);
            let tmp2 = fb.create_slot(64, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let dst = fb.param(0);
            let src = fb.param(1);
            let sz = fb.const_int(TypeId::I64, 64);
            let p1 = fb.addr_of_slot(tmp1);
            let p2 = fb.addr_of_slot(tmp2);
            // Chain: src -> tmp1 -> dst
            fb.memcpy(p1, src, sz, 8, false);
            fb.memcpy(dst, p1, sz, 8, false);
            // Roundtrip: dst -> tmp2 -> dst (must be deleted completely)
            fb.memcpy(p2, dst, sz, 8, false);
            fb.memcpy(dst, p2, sz, 8, false);
            let v = fb.load(dst, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let f_mut = mb.module_mut().defined_func_mut(fid).unwrap();
        f_mut.values[0].flags = f_mut.values[0].flags.union(ValueFlags::NO_ALIAS);
        f_mut.values[1].flags = f_mut.values[1]
            .flags
            .union(ValueFlags::NO_ALIAS)
            .union(ValueFlags::READ_ONLY);

        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let s_in = fb.create_slot(64, 8);
            let s_out = fb.create_slot(64, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let pin = fb.addr_of_slot(s_in);
            let pout = fb.addr_of_slot(s_out);
            let c99 = fb.const_int(TypeId::I64, 99);
            let z = fb.const_int(TypeId::I8, 0);
            let sz = fb.const_int(TypeId::I64, 64);
            fb.memset(pin, z, sz, 8, false);
            fb.store(pin, c99, 8);
            let r = fb.call(fid, &[pout, pin], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");
        let f = after.defined_func(fid).unwrap();
        let copies = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(copies, 1, "chain + roundtrip must collapse to a single direct memcpy");
    }

    #[test]
    fn dse_sret_nrvo_and_slot_to_slot_nrvo_eliminate_large_copies() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let callee = mb.declare_function(
            "build_struct_sret",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let local = fb.create_slot(128, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sret = fb.param(0);
            let val = fb.param(1);
            let lp = fb.addr_of_slot(local);
            let z = fb.const_int(TypeId::I8, 0);
            let sz = fb.const_int(TypeId::I64, 128);
            fb.lifetime_start(local);
            fb.memset(lp, z, sz, 8, false);
            fb.store(lp, val, 8);
            fb.memcpy(sret, lp, sz, 8, false);
            fb.lifetime_end(local);
            fb.ret(&[]);
            fb.finish();
        }
        {
            let f_mut = mb.module_mut().defined_func_mut(callee).unwrap();
            f_mut.sig = f_mut
                .sig
                .clone()
                .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            f_mut.values[0].flags = f_mut.values[0].flags.union(ValueFlags::NO_ALIAS);
        }

        let caller = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller);
            let out_sret = fb.create_slot(128, 8);
            let tmp = fb.create_slot(128, 8);
            let dst = fb.create_slot(128, 8);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(out_sret);
            let tp = fb.addr_of_slot(tmp);
            let dp = fb.addr_of_slot(dst);
            let c123 = fb.const_int(TypeId::I64, 123);
            let z = fb.const_int(TypeId::I8, 0);
            let sz = fb.const_int(TypeId::I64, 128);
            fb.call(callee, &[sp, c123], TypeId::VOID, None, None);
            let from_callee = fb.load(sp, TypeId::I64, 8);
            fb.memset(tp, z, sz, 8, false);
            fb.store(tp, from_callee, 8);
            fb.memcpy(dp, tp, sz, 8, false);
            fb.jump(bb1);

            fb.switch_to_block(bb1);
            let v = fb.load(dp, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &DseAdcePass,
            caller,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");
        let f_callee = after.defined_func(callee).unwrap();
        assert!(
            !f_callee
                .block_insts(BlockId::new(0))
                .any(|iid| f_callee.insts[iid.index()].op == Opcode::Memcpy),
            "sret NRVO must eliminate the final memcpy in callee"
        );
        let f_caller = after.defined_func(caller).unwrap();
        assert!(
            !f_caller
                .block_insts(BlockId::new(0))
                .any(|iid| f_caller.insts[iid.index()].op == Opcode::Memcpy),
            "slot-to-slot NRVO must eliminate the disjoint 128-byte memcpy in caller"
        );
    }
}
