//! Scalar Replacement of Aggregates (SROA) and SSA stack-slot promotion (`mem2reg`)
//! (`06-wz-opt.md` §3.1).
//!
//! - **Step A (SROA)**: Splits `NoEscape` aggregate `StackSlot`s accessed exclusively via
//!   `AddrOfSlot` + constant `PtrOffset` with non-volatile, non-atomic `Load`/`Store`
//!   instructions whose `(offset, byte_size)` accesses partition cleanly into disjoint
//!   aligned scalar slices into per-field scalar `StackSlot`s.
//! - **Step B (`mem2reg`)**: Promotes `NoEscape` scalar `StackSlot`s whose only uses are
//!   non-volatile, non-atomic `Load`/`Store` of one single memory type at offset 0 (plus
//!   optional `LifetimeStart`/`LifetimeEnd`) to minimal SSA `Phi` nodes via
//!   `DomTree::dom_frontiers` and iterative dominator-tree DFS renaming.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, DataId, Function, ICmpPred, Inst, InstFlags, InstId, Module,
    Opcode, SlotId, StackSlot, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{EscapeKind, compute_escape_map_with_live};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, first_non_phi_inst,
    for_each_inst_value_use, insert_const_int_before, operand_pool_span,
    resolve_immutable_rodata_slice, resolve_rodata_ptr, sign_extend_bits,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Combined SROA and `mem2reg` stack-slot promotion pass (`06-wz-opt.md` §3.1).
#[derive(Copy, Clone, Debug, Default)]
pub struct SroaMem2RegPass;

impl FunctionPass for SroaMem2RegPass {
    fn name(&self) -> &'static str {
        "sroa-mem2reg"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() || func.slots.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast zero-allocation pre-scan: already-promoted functions still keep their
        // `func.slots` entries until `StackColoringPass`, so skip `SlotBitSets` +
        // `live_insts` allocation whenever no live `AddrOfSlot` instruction remains.
        let has_addr_of_slot = (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi))
                .any(|iid| func.insts[iid.index()].op == Opcode::AddrOfSlot)
        });
        if !has_addr_of_slot {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let mut changed = false;

        let effects_arc = analyses.module_effects_arc();
        let effects = effects_arc.as_deref();
        let (mut escapes, mut live_insts, saw_addr) = compute_escape_map_with_live(func, effects);
        if !saw_addr {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut has_noescape = escapes.contains(&EscapeKind::NoEscape);
        let mut all_noescape = !escapes.iter().any(|&e| e != EscapeKind::NoEscape);
        let mut has_memcpy = live_insts
            .iter()
            .any(|&iid| func.insts[iid.index()].op == Opcode::Memcpy);
        let can_try_sret = !func.aux_calls.is_empty()
            && has_memcpy
            && (has_noescape || func.sig.sret_index().is_some());
        if !has_noescape && !can_try_sret {
            return Ok(PreservedAnalyses::ALL);
        }

        if has_noescape
            && has_memcpy
            && let Some(m) = module
            && forward_readonly_rodata_slots(func, m, &live_insts, &escapes)
        {
            changed = true;
            collect_live_insts_into(func, &mut live_insts);
            if !live_insts
                .iter()
                .any(|&iid| func.insts[iid.index()].op == Opcode::AddrOfSlot)
            {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
            has_memcpy = live_insts
                .iter()
                .any(|&iid| func.insts[iid.index()].op == Opcode::Memcpy);
        }

        let mut scratch_guard = SroaScratchGuard::take();
        let scratch = scratch_guard.get_mut();

        let mut traced = if has_noescape {
            trace_slot_pointers(func, &live_insts, &escapes, scratch)
        } else {
            (FxHashMap::default(), vec![true; func.slots.len()])
        };
        let has_small_dyn_slot = matches!(
            cfg.level,
            wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
        ) && has_noescape
            && func.slots.iter().enumerate().any(|(i, s)| {
                traced.1[i]
                    && escapes[i] == EscapeKind::NoEscape
                    && s.size > 0
                    && s.size <= 64
            });
        if traced.0.is_empty() && !can_try_sret && !has_small_dyn_slot {
            return Ok(PreservedAnalyses::ALL);
        }

        for _ in 0..4 {
            if !has_memcpy {
                break;
            }
            let forwarded_sret = !func.aux_calls.is_empty()
                && forward_sret_staging_slots(
                    func,
                    module,
                    ptr_bytes,
                    analyses,
                    &live_insts,
                    &escapes,
                    &traced.0,
                );
            let forwarded_staging = if forwarded_sret || traced.0.is_empty() {
                false
            } else {
                forward_staging_slot_memcpys(
                    func,
                    ptr_bytes,
                    cfg.allow_uninit_memcpy_scalarize,
                    &live_insts,
                    &traced.0,
                    &traced.1,
                )
            };
            if !forwarded_sret && !forwarded_staging {
                break;
            }
            changed = true;
            // Only `forward_sret_staging_slots` redirects `Call` arguments and can change
            // escape states; `forward_staging_slot_memcpys` only forwards/removes memcpy/store
            // traffic on already-`NoEscape` staging slots without altering escape states.
            if all_noescape || !forwarded_sret {
                collect_live_insts_into(func, &mut live_insts);
                let sa2 = live_insts
                    .iter()
                    .any(|&iid| func.insts[iid.index()].op == Opcode::AddrOfSlot);
                if !sa2 {
                    return Ok(PreservedAnalyses::CFG_ONLY
                        .union(PreservedAnalyses::CALL_GRAPH)
                        .union(PreservedAnalyses::EFFECTS));
                }
            } else {
                let (e2, l2, sa2) = compute_escape_map_with_live(func, effects);
                if !sa2 {
                    return Ok(PreservedAnalyses::CFG_ONLY
                        .union(PreservedAnalyses::CALL_GRAPH)
                        .union(PreservedAnalyses::EFFECTS));
                }
                escapes = e2;
                live_insts = l2;
                has_noescape = escapes.contains(&EscapeKind::NoEscape);
                all_noescape = !escapes.iter().any(|&e| e != EscapeKind::NoEscape);
            }
            has_memcpy = live_insts
                .iter()
                .any(|&iid| func.insts[iid.index()].op == Opcode::Memcpy);
            traced = if has_noescape {
                trace_slot_pointers(func, &live_insts, &escapes, scratch)
            } else {
                (FxHashMap::default(), vec![true; func.slots.len()])
            };
            let more_sret = !func.aux_calls.is_empty()
                && has_memcpy
                && (has_noescape || func.sig.sret_index().is_some());
            if !has_noescape && !more_sret {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
        }
        let has_small_dyn_slot = matches!(
            cfg.level,
            wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
        ) && has_noescape
            && func.slots.iter().enumerate().any(|(i, s)| {
                traced.1[i]
                    && escapes[i] == EscapeKind::NoEscape
                    && s.size > 0
                    && s.size <= 64
            });
        if !has_noescape || (traced.0.is_empty() && !has_small_dyn_slot) {
            return Ok(if changed {
                PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS)
            } else {
                PreservedAnalyses::ALL
            });
        }

        if has_memcpy
            && scalarize_noescape_slot_memcpys(
                func,
                ptr_bytes,
                cfg.allow_uninit_memcpy_scalarize,
                analyses,
                &live_insts,
                &traced.0,
                &traced.1,
            )
        {
            changed = true;
            // `scalarize_noescape_slot_memcpys` only replaces `Memcpy` with scalar `Load`+`Store`
            // (never storing a slot pointer value or altering calls), so `escapes` stays exact.
            collect_live_insts_into(func, &mut live_insts);
            if !live_insts
                .iter()
                .any(|&iid| func.insts[iid.index()].op == Opcode::AddrOfSlot)
            {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
            traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
            if traced.0.is_empty() {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
        }

        let has_small_noescape = func
            .slots
            .iter()
            .enumerate()
            .any(|(i, s)| s.size > 0 && s.size <= 32 && !traced.1[i]);
        if has_small_noescape
            && fold_const_init_slot_loads(
                func,
                ptr_bytes,
                analyses,
                &live_insts,
                &traced.0,
                &traced.1,
            )
        {
            changed = true;
            // `fold_const_init_slot_loads` only replaces integer/vector `Load`s with constants,
            // never altering slot escape states.
            collect_live_insts_into(func, &mut live_insts);
            if !live_insts
                .iter()
                .any(|&iid| func.insts[iid.index()].op == Opcode::AddrOfSlot)
            {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
            traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
            if traced.0.is_empty() {
                return Ok(PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS));
            }
        }

        let is_little_endian = matches!(
            cfg.target.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        );
        if matches!(
            cfg.level,
            wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
        ) && promote_small_dyn_array_loads(
            func,
            ptr_bytes,
            analyses,
            &live_insts,
            &escapes,
            &traced.1,
        ) {
            changed = true;
            collect_live_insts_into(func, &mut live_insts);
            traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
        }
        if split_const_prefix_before_dyn_tail(
            func,
            ptr_bytes,
            &live_insts,
            &escapes,
            &traced.1,
        ) {
            changed = true;
            escapes.resize(func.slots.len(), EscapeKind::NoEscape);
            collect_live_insts_into(func, &mut live_insts);
            traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
        }
        if run_sroa(
            func,
            ptr_bytes,
            is_little_endian,
            &live_insts,
            &traced.0,
            &traced.1,
            scratch,
        ) {
            changed = true;
            // `run_sroa` only splits `NoEscape` slots into new scalar `NoEscape` slots accessed
            // solely via direct `AddrOfSlot` + non-volatile Load/Store/Memset/Lifetime ops, so
            // all existing escape states remain valid and every newly created slot is `NoEscape`.
            escapes.resize(func.slots.len(), EscapeKind::NoEscape);
            collect_live_insts_into(func, &mut live_insts);
            traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
        }

        let promoted_count = run_mem2reg(
            func,
            ptr_bytes,
            analyses,
            &live_insts,
            &traced.0,
            &traced.1,
            scratch,
        );
        let total_noescape = escapes
            .iter()
            .filter(|&&e| e == EscapeKind::NoEscape)
            .count();
        let has_remaining_noescape = promoted_count < total_noescape;
        if promoted_count > 0 {
            changed = true;
            if is_little_endian && has_remaining_noescape {
                collect_live_insts_into(func, &mut live_insts);
                traced = trace_slot_pointers(func, &live_insts, &escapes, scratch);
            }
        }

        if is_little_endian
            && has_remaining_noescape
            && !traced.0.is_empty()
            && forward_same_block_slot_subloads(
                func,
                ptr_bytes,
                &live_insts,
                &traced.0,
                &traced.1,
            )
        {
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// Shared pointer-origin tracing for AddrOfSlot + constant PtrOffset chains
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SlotPtrInfo {
    slot: SlotId,
    offset: i128,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PtrOrigin {
    Exact(SlotPtrInfo),
    /// Derived from a slot via a non-constant offset or merged across slots/pointers.
    Disqualified(SlotId),
}

#[derive(Default)]
struct SroaScratch {
    // Shared sparse active-slot mapping (`slot_idx -> dense active index`, or `u32::MAX`).
    slot_to_dense: Vec<u32>,
    active_slots: Vec<usize>,
    dq: Vec<bool>,
    // `trace_slot_pointers` scratch.
    trace_origins: FxHashMap<ValueId, PtrOrigin>,
    trace_worklist: Vec<ValueId>,
    trace_ptr_offsets: FxHashMap<ValueId, Vec<(ValueId, ValueId)>>,
    // `run_sroa` per-active-slot scratch.
    sroa_accesses: Vec<Vec<SlotAccess>>,
    sroa_addr_insts: Vec<Vec<InstId>>,
    sroa_lifetime_insts: Vec<Vec<InstId>>,
    sroa_zero_memsets: Vec<Vec<(InstId, u32, u32)>>,
    // `run_mem2reg` per-active-slot scratch.
    m2r_slot_ty: Vec<Option<TypeId>>,
    m2r_has_loads: Vec<bool>,
    m2r_loads: Vec<Vec<InstId>>,
    m2r_stores: Vec<Vec<InstId>>,
    m2r_zero_memsets: Vec<Vec<(InstId, u32)>>,
    m2r_lifetimes: Vec<Vec<InstId>>,
    m2r_addrs: Vec<Vec<InstId>>,
}

impl SroaScratch {
    fn reset_and_trim(&mut self) {
        self.slot_to_dense.clear();
        self.active_slots.clear();
        self.dq.clear();
        self.trace_origins.clear();
        self.trace_worklist.clear();
        self.trace_ptr_offsets.clear();
        for v in &mut self.sroa_accesses {
            v.clear();
        }
        for v in &mut self.sroa_addr_insts {
            v.clear();
        }
        for v in &mut self.sroa_lifetime_insts {
            v.clear();
        }
        for v in &mut self.sroa_zero_memsets {
            v.clear();
        }
        self.m2r_slot_ty.clear();
        self.m2r_has_loads.clear();
        for v in &mut self.m2r_loads {
            v.clear();
        }
        for v in &mut self.m2r_stores {
            v.clear();
        }
        for v in &mut self.m2r_zero_memsets {
            v.clear();
        }
        for v in &mut self.m2r_lifetimes {
            v.clear();
        }
        for v in &mut self.m2r_addrs {
            v.clear();
        }

        const MAX_ACTIVE_KEEP: usize = 512;
        const MAX_FLAT_KEEP: usize = 4096;
        if self.slot_to_dense.capacity() > MAX_FLAT_KEEP {
            self.slot_to_dense = Vec::new();
        }
        if self.trace_origins.capacity() > MAX_FLAT_KEEP {
            self.trace_origins = FxHashMap::default();
        }
        if self.trace_ptr_offsets.capacity() > MAX_FLAT_KEEP {
            self.trace_ptr_offsets = FxHashMap::default();
        }
        if self.sroa_accesses.len() > MAX_ACTIVE_KEEP {
            self.sroa_accesses.truncate(MAX_ACTIVE_KEEP);
            self.sroa_accesses.shrink_to_fit();
            self.sroa_addr_insts.truncate(MAX_ACTIVE_KEEP);
            self.sroa_addr_insts.shrink_to_fit();
            self.sroa_lifetime_insts.truncate(MAX_ACTIVE_KEEP);
            self.sroa_lifetime_insts.shrink_to_fit();
            self.sroa_zero_memsets.truncate(MAX_ACTIVE_KEEP);
            self.sroa_zero_memsets.shrink_to_fit();
        }
        if self.m2r_loads.len() > MAX_ACTIVE_KEEP {
            self.m2r_loads.truncate(MAX_ACTIVE_KEEP);
            self.m2r_loads.shrink_to_fit();
            self.m2r_stores.truncate(MAX_ACTIVE_KEEP);
            self.m2r_stores.shrink_to_fit();
            self.m2r_zero_memsets.truncate(MAX_ACTIVE_KEEP);
            self.m2r_zero_memsets.shrink_to_fit();
            self.m2r_lifetimes.truncate(MAX_ACTIVE_KEEP);
            self.m2r_lifetimes.shrink_to_fit();
            self.m2r_addrs.truncate(MAX_ACTIVE_KEEP);
            self.m2r_addrs.shrink_to_fit();
        }
    }
}

std::thread_local! {
    static SROA_SCRATCH_TLS: std::cell::RefCell<SroaScratch> =
        std::cell::RefCell::new(SroaScratch::default());
}

struct SroaScratchGuard(Option<SroaScratch>);

impl SroaScratchGuard {
    #[inline]
    fn take() -> Self {
        let s = SROA_SCRATCH_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self(Some(s))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut SroaScratch {
        self.0.as_mut().unwrap()
    }
}

impl Drop for SroaScratchGuard {
    fn drop(&mut self) {
        if let Some(mut s) = self.0.take() {
            s.reset_and_trim();
            SROA_SCRATCH_TLS.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
}

fn collect_live_insts_into(func: &Function, out: &mut Vec<InstId>) {
    out.clear();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        out.extend(func.block_insts(bb));
    }
}

/// Traces every SSA value derived from `AddrOfSlot(s)` (for `NoEscape` slots) through
/// `PtrOffset`. Any non-constant `PtrOffset` or multi-origin derivation disqualifies the slot.
fn trace_slot_pointers(
    func: &Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    scratch: &mut SroaScratch,
) -> (FxHashMap<ValueId, SlotPtrInfo>, Vec<bool>) {
    let num_slots = func.slots.len();
    let mut disqualified = vec![false; num_slots];
    for (s, dq) in disqualified.iter_mut().enumerate() {
        if escapes.get(s).copied().unwrap_or(EscapeKind::GlobalEscape) != EscapeKind::NoEscape {
            *dq = true;
        }
    }

    let origins = &mut scratch.trace_origins;
    let worklist = &mut scratch.trace_worklist;
    let ptr_offsets_by_base = &mut scratch.trace_ptr_offsets;
    origins.clear();
    worklist.clear();
    ptr_offsets_by_base.clear();

    // Single pass: seed AddrOfSlot definitions and index PtrOffset instructions by base pointer.
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.result.is_invalid() {
            continue;
        }
        match inst.op {
            Opcode::AddrOfSlot => {
                let ops = func.inst_raw_operands(&inst);
                if let Some(&slot_raw) = ops.first() {
                    let slot = SlotId::new(slot_raw);
                    if slot.index() < num_slots && !disqualified[slot.index()] {
                        origins.insert(
                            inst.result,
                            PtrOrigin::Exact(SlotPtrInfo { slot, offset: 0 }),
                        );
                        worklist.push(inst.result);
                    }
                }
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2 {
                    ptr_offsets_by_base
                        .entry(ValueId::new(ops[0]))
                        .or_default()
                        .push((inst.result, ValueId::new(ops[1])));
                }
            }
            _ => {}
        }
    }

    // Worklist propagation through PtrOffset chains in O(P) instead of O(D * I).
    if !ptr_offsets_by_base.is_empty() {
        while let Some(base) = worklist.pop() {
            let Some(children) = ptr_offsets_by_base.get(&base) else {
                continue;
            };
            let base_origin = origins[&base];
            for &(res, off_val) in children {
                let new_origin = match base_origin {
                    PtrOrigin::Disqualified(s) => {
                        disqualified[s.index()] = true;
                        PtrOrigin::Disqualified(s)
                    }
                    PtrOrigin::Exact(info) => {
                        if let Some((bits, width)) = const_int_of(func, off_val) {
                            let signed_off = sign_extend_bits(bits, width);
                            if let Some(total) = info.offset.checked_add(signed_off) {
                                PtrOrigin::Exact(SlotPtrInfo {
                                    slot: info.slot,
                                    offset: total,
                                })
                            } else {
                                disqualified[info.slot.index()] = true;
                                PtrOrigin::Disqualified(info.slot)
                            }
                        } else {
                            disqualified[info.slot.index()] = true;
                            PtrOrigin::Disqualified(info.slot)
                        }
                    }
                };
                if origins.get(&res) != Some(&new_origin) {
                    origins.insert(res, new_origin);
                    worklist.push(res);
                }
            }
        }
    }

    let mut exact: FxHashMap<ValueId, SlotPtrInfo> =
        FxHashMap::with_capacity_and_hasher(origins.len(), Default::default());
    for (&vid, &orig) in origins.iter() {
        if let PtrOrigin::Exact(info) = orig
            && !disqualified[info.slot.index()]
        {
            exact.insert(vid, info);
        }
    }
    (exact, disqualified)
}

// ---------------------------------------------------------------------------
// Step A-1: Forward same-block NoEscape staging-slot Memcpys
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
enum StagingWrite {
    Memcpy {
        iid: InstId,
        bb: BlockId,
        off: u32,
        len: u32,
        src: ValueId,
        align: u32,
    },
    Store {
        iid: InstId,
        bb: BlockId,
        off: u32,
        size: u32,
        val: ValueId,
        align: u32,
    },
}

#[derive(Copy, Clone, Debug)]
struct StagingRead {
    iid: InstId,
    bb: BlockId,
    off: u32,
    len: u32,
    dst: ValueId,
    len_v: ValueId,
    align: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PtrRoot {
    Param,
    Global,
    Slot(SlotId),
}

fn trace_ptr_root(func: &Function, mut ptr: ValueId) -> Option<PtrRoot> {
    for _ in 0..8 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return Some(PtrRoot::Param);
        }
        let def_idx = meta.def as usize;
        if def_idx >= func.insts.len() || func.inst_links[def_idx].block.is_invalid() {
            return None;
        }
        let inst = func.insts[def_idx];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfGlobal => return Some(PtrRoot::Global),
            Opcode::AddrOfSlot => return ops.first().map(|&s| PtrRoot::Slot(SlotId::new(s))),
            Opcode::PtrOffset if !ops.is_empty() => ptr = ValueId::new(ops[0]),
            _ => return None,
        }
    }
    None
}

fn ptr_ranges_disjoint(
    func: &Function,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    a: ValueId,
    a_len: u32,
    b: ValueId,
    b_len: u32,
) -> bool {
    let a_info = ptr_map.get(&a).copied();
    let b_info = ptr_map.get(&b).copied();
    match (a_info, b_info) {
        (Some(ai), Some(bi)) => {
            if ai.slot != bi.slot {
                return true;
            }
            let (Some(a_end), Some(b_end)) = (
                ai.offset.checked_add(i128::from(a_len)),
                bi.offset.checked_add(i128::from(b_len)),
            ) else {
                return false;
            };
            a_end <= bi.offset || b_end <= ai.offset
        }
        (Some(ai), None) => match trace_ptr_root(func, b) {
            Some(PtrRoot::Param | PtrRoot::Global) => true,
            Some(PtrRoot::Slot(s)) => s != ai.slot,
            None => false,
        },
        (None, Some(bi)) => match trace_ptr_root(func, a) {
            Some(PtrRoot::Param | PtrRoot::Global) => true,
            Some(PtrRoot::Slot(s)) => s != bi.slot,
            None => false,
        },
        (None, None) => false,
    }
}

fn no_intervening_aliasing_write(
    func: &Function,
    ptr_bytes: u32,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    intervening: &[InstId],
    src: ValueId,
    src_len: u32,
) -> bool {
    let src_slot = ptr_map.get(&src).map(|info| info.slot);
    let src_root = if src_slot.is_some() {
        src_slot.map(PtrRoot::Slot)
    } else {
        trace_ptr_root(func, src)
    };
    for &iid in intervening {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load | Opcode::VecMaskedLoad => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                    return false;
                }
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes)) else {
                    return false;
                };
                if !ptr_ranges_disjoint(func, ptr_map, ptr, sz, src, src_len) {
                    return false;
                }
            }
            Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let len_v = ValueId::new(ops[2]);
                let Some(mlen) =
                    const_int_of(func, len_v).and_then(|(lb, _)| u32::try_from(lb).ok())
                else {
                    return false;
                };
                if !ptr_ranges_disjoint(func, ptr_map, dst, mlen, src, src_len) {
                    return false;
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                let Some(&slot_raw) = ops.first() else {
                    return false;
                };
                let ls = SlotId::new(slot_raw);
                match src_root {
                    Some(PtrRoot::Slot(s)) if s != ls => {}
                    Some(PtrRoot::Param | PtrRoot::Global) => {}
                    _ => return false,
                }
            }
            Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::InlineAsm
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::VecMaskedStore
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::Resume => return false,
            _ => {}
        }
    }
    true
}

fn insert_memcpy_before(
    func: &mut Function,
    before: InstId,
    dst: ValueId,
    src: ValueId,
    len: ValueId,
    align: u32,
) {
    let (ops_start, ops_len) = func.push_operands(&[dst.raw(), src.raw(), len.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Memcpy,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

enum StagingRewrite {
    Direct {
        r_iid: InstId,
        r_dst: ValueId,
        w_src: ValueId,
        r_len_v: ValueId,
        align: u32,
    },
    TagAndPayload {
        r_iid: InstId,
        r_dst: ValueId,
        tag_val: ValueId,
        payload_off: u32,
        store_align: u32,
        src_payload: ValueId,
        payload_len: u32,
        r_len_ty: TypeId,
        copy_align: u32,
    },
}

enum SretForwardDst {
    CallerSret(ValueId),
    LocalSlot { slot: SlotId, off: u32 },
}

fn slot_or_val_used_reachable_from(
    func: &Function,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    start_bb: BlockId,
    target_slot: Option<SlotId>,
    target_val: Option<ValueId>,
) -> bool {
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![start_bb];
    let mut seen_count = 0usize;
    if start_bb.is_invalid() || start_bb.index() >= visited.len() {
        return true;
    }
    visited[start_bb.index()] = true;
    while let Some(bb) = stack.pop() {
        seen_count += 1;
        if seen_count > 32 {
            return true;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if target_val.is_some() && matches!(inst.op, Opcode::Return | Opcode::TailCall) {
                return true;
            }
            if let Some(ts) = target_slot
                && matches!(
                    inst.op,
                    Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd
                )
                && func.inst_raw_operands(&inst).first().copied() == Some(ts.raw())
            {
                return true;
            }
            if target_slot.is_some() || target_val.is_some() {
                let mut hit = false;
                for_each_inst_value_use(func, &inst, |v| {
                    if target_val == Some(v) {
                        hit = true;
                    }
                    if let Some(ts) = target_slot
                        && ptr_map.get(&v).is_some_and(|pi| pi.slot == ts)
                    {
                        hit = true;
                    }
                });
                if hit {
                    return true;
                }
            }
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_valid() {
            let term = &func.insts[last.index()];
            func.for_each_terminator_succ(term, |succ| {
                if succ.is_valid() && succ.index() < visited.len() && !visited[succ.index()] {
                    visited[succ.index()] = true;
                    stack.push(succ);
                }
            });
        }
    }
    false
}

fn intervening_ok_for_sret(
    func: &Function,
    ptr_bytes: u32,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    intervening: &[InstId],
    tmp_slot: SlotId,
    dst: &SretForwardDst,
    len: u32,
) -> bool {
    for &iid in intervening {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load | Opcode::VecMaskedLoad => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.is_empty() {
                    return false;
                }
                let ptr = ValueId::new(ops[0]);
                match *dst {
                    SretForwardDst::LocalSlot { slot, off } => {
                        let Some(sz) = func
                            .value_type(inst.result)
                            .and_then(|t| t.byte_size(ptr_bytes))
                        else {
                            return false;
                        };
                        if let Some(pi) = ptr_map.get(&ptr) {
                            if pi.slot == slot {
                                let (Some(p_end), d_start, d_end) = (
                                    pi.offset.checked_add(i128::from(sz)),
                                    i128::from(off),
                                    i128::from(off) + i128::from(len),
                                ) else {
                                    return false;
                                };
                                if !(p_end <= d_start || d_end <= pi.offset) {
                                    return false;
                                }
                            }
                        } else if !matches!(
                            trace_ptr_root(func, ptr),
                            Some(PtrRoot::Slot(_) | PtrRoot::Global | PtrRoot::Param)
                        ) {
                            return false;
                        }
                    }
                    SretForwardDst::CallerSret(_) => {
                        if !matches!(
                            trace_ptr_root(func, ptr),
                            Some(PtrRoot::Slot(_) | PtrRoot::Global)
                        ) {
                            return false;
                        }
                    }
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                    return false;
                }
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                match *dst {
                    SretForwardDst::LocalSlot { slot, off } => {
                        let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes))
                        else {
                            return false;
                        };
                        if let Some(pi) = ptr_map.get(&ptr) {
                            if pi.slot == slot {
                                let (Some(p_end), d_start, d_end) = (
                                    pi.offset.checked_add(i128::from(sz)),
                                    i128::from(off),
                                    i128::from(off) + i128::from(len),
                                ) else {
                                    return false;
                                };
                                if !(p_end <= d_start || d_end <= pi.offset) {
                                    return false;
                                }
                            }
                        } else if !matches!(
                            trace_ptr_root(func, ptr),
                            Some(PtrRoot::Slot(_) | PtrRoot::Global | PtrRoot::Param)
                        ) {
                            return false;
                        }
                    }
                    SretForwardDst::CallerSret(_) => {
                        if !matches!(
                            trace_ptr_root(func, ptr),
                            Some(PtrRoot::Slot(_) | PtrRoot::Global)
                        ) {
                            return false;
                        }
                    }
                }
            }
            Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => {
                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 {
                    return false;
                }
                let Some(mlen) =
                    const_int_of(func, ValueId::new(ops[2])).and_then(|(lb, _)| u32::try_from(lb).ok())
                else {
                    return false;
                };
                let ptr_range_disjoint = |ptr: ValueId| -> bool {
                    match *dst {
                        SretForwardDst::LocalSlot { slot, off } => {
                            if let Some(pi) = ptr_map.get(&ptr) {
                                if pi.slot == slot {
                                    let (Some(p_end), d_start, d_end) = (
                                        pi.offset.checked_add(i128::from(mlen)),
                                        i128::from(off),
                                        i128::from(off) + i128::from(len),
                                    ) else {
                                        return false;
                                    };
                                    if !(p_end <= d_start || d_end <= pi.offset) {
                                        return false;
                                    }
                                }
                                true
                            } else {
                                matches!(
                                    trace_ptr_root(func, ptr),
                                    Some(PtrRoot::Slot(_) | PtrRoot::Global | PtrRoot::Param)
                                )
                            }
                        }
                        SretForwardDst::CallerSret(_) => matches!(
                            trace_ptr_root(func, ptr),
                            Some(PtrRoot::Slot(_) | PtrRoot::Global)
                        ),
                    }
                };
                if !ptr_range_disjoint(ValueId::new(ops[0])) {
                    return false;
                }
                if matches!(inst.op, Opcode::Memcpy | Opcode::Memmove)
                    && !ptr_range_disjoint(ValueId::new(ops[1]))
                {
                    return false;
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                let Some(&slot_raw) = ops.first() else {
                    return false;
                };
                let ls = SlotId::new(slot_raw);
                if ls == tmp_slot {
                    return false;
                }
                if let SretForwardDst::LocalSlot { slot, .. } = *dst
                    && ls == slot
                {
                    return false;
                }
            }
            Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::InlineAsm
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::VecMaskedStore
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::Resume => return false,
            _ => {}
        }
    }
    true
}

/// Forwards single-use `sret` staging slots directly into the destination of a subsequent
/// `Memcpy(dst, sret_tmp, size)`:
/// - `Call/Invoke @f(sret_tmp, args...); Memcpy(dst, sret_tmp, size)`
///   -> `Call/Invoke @f(dst, args...)`
///
/// `dst` is either the caller's own unaliased `ParamKind::SRet` parameter or a
/// `NoEscape` local `StackSlot` (materializing `AddrOfSlot` + optional constant `PtrOffset`
/// before the call so dominance is always preserved).
fn forward_sret_staging_slots(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
) -> bool {
    let num_slots = func.slots.len();
    let num_vals = func.values.len();

    // Map every exact offset-0 `AddrOfSlot(s)` value to `s`.
    let mut val_exact_slot: Vec<Option<SlotId>> = vec![None; num_vals];
    let mut slot_disqualified = vec![false; num_slots];
    let mut local_slot_has_indirect_alias = vec![false; num_slots];
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 {
            slot_disqualified[si] = true;
        }
    }

    let caller_sret_val: Option<ValueId> = func
        .sig
        .sret_index()
        .and_then(|idx| func.params.get(idx).copied());
    let mut caller_sret_safe = caller_sret_val.is_some();

    let mut slot_calls: Vec<Vec<(InstId, usize)>> = vec![Vec::new(); num_slots];
    let mut slot_reads: Vec<Vec<(InstId, ValueId, u32, u32)>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && inst.result.index() < num_vals
            && let Some(&slot_raw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(slot_raw);
            if s.index() < num_slots {
                val_exact_slot[inst.result.index()] = Some(s);
            }
        }
    }

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Call | Opcode::Invoke => {
                let arg_start = if inst.op == Opcode::Invoke { 2 } else { 0 };
                let args = ops.get(arg_start..).unwrap_or(&[]);
                let cd = func.aux_calls.get(inst.aux as usize);
                let sret_idx_opt = cd.and_then(|c| match c.target {
                    CallTarget::Direct(callee) => {
                        let sig = if callee == func.id {
                            Some(&func.sig)
                        } else {
                            analyses
                                .func_sigs()
                                .and_then(|sigs| sigs.get(&callee))
                                .or_else(|| module.and_then(|m| m.func_signature(callee)))
                        };
                        sig.and_then(|s| s.sret_index())
                    }
                    CallTarget::Indirect(_) => None,
                });
                if let Some(cs_v) = caller_sret_val {
                    for (arg_idx, &raw) in args.iter().enumerate() {
                        if ValueId::new(raw) == cs_v && sret_idx_opt != Some(arg_idx) {
                            caller_sret_safe = false;
                        }
                    }
                    if cd.and_then(|c| c.funclet) == Some(cs_v) {
                        caller_sret_safe = false;
                    }
                }
                for (arg_idx, &raw) in args.iter().enumerate() {
                    let v = ValueId::new(raw);
                    if v.is_valid()
                        && let Some(s) = val_exact_slot.get(v.index()).copied().flatten()
                    {
                        if sret_idx_opt == Some(arg_idx) {
                            slot_calls[s.index()].push((iid, arg_idx));
                        } else {
                            slot_disqualified[s.index()] = true;
                        }
                    }
                }
                if let Some(tok) = cd.and_then(|c| c.funclet)
                    && let Some(s) = val_exact_slot.get(tok.index()).copied().flatten()
                {
                    slot_disqualified[s.index()] = true;
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                if let Some(s) = val_exact_slot.get(dst.index()).copied().flatten() {
                    slot_disqualified[s.index()] = true;
                }
                if let Some(s) = val_exact_slot.get(len_v.index()).copied().flatten() {
                    slot_disqualified[s.index()] = true;
                }
                if let Some(cs_v) = caller_sret_val
                    && (src == cs_v || len_v == cs_v)
                {
                    caller_sret_safe = false;
                }
                if let Some(s) = val_exact_slot.get(src.index()).copied().flatten() {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && let Some(len) =
                            const_int_of(func, len_v).and_then(|(lb, _)| u32::try_from(lb).ok())
                        && len == func.slots[s.index()].size
                    {
                        slot_reads[s.index()].push((iid, dst, len, align));
                    } else {
                        slot_disqualified[s.index()] = true;
                    }
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let val = ValueId::new(ops[1]);
                if caller_sret_val.is_some_and(|cs_v| val == cs_v) {
                    caller_sret_safe = false;
                }
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(s) = val_exact_slot.get(v.index()).copied().flatten() {
                        slot_disqualified[s.index()] = true;
                    }
                });
            }
            Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select => {
                let is_indirect_alias = matches!(inst.op, Opcode::Bitcast | Opcode::Select);
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(s) = val_exact_slot.get(v.index()).copied().flatten() {
                        slot_disqualified[s.index()] = true;
                        if is_indirect_alias {
                            local_slot_has_indirect_alias[s.index()] = true;
                        }
                    }
                    if is_indirect_alias
                        && let Some(pi) = ptr_map.get(&v)
                    {
                        local_slot_has_indirect_alias[pi.slot.index()] = true;
                    }
                    if caller_sret_val.is_some_and(|cs_v| v == cs_v) {
                        caller_sret_safe = false;
                    }
                });
            }
            _ => {
                let is_phi = inst.op == Opcode::Phi;
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(s) = val_exact_slot.get(v.index()).copied().flatten() {
                        slot_disqualified[s.index()] = true;
                        if is_phi {
                            local_slot_has_indirect_alias[s.index()] = true;
                        }
                    }
                    if is_phi
                        && let Some(pi) = ptr_map.get(&v)
                    {
                        local_slot_has_indirect_alias[pi.slot.index()] = true;
                    }
                    if caller_sret_val.is_some_and(|cs_v| v == cs_v) {
                        caller_sret_safe = false;
                    }
                });
            }
        }
    }

    let mut has_invoke_cand = false;
    let mut cands: Vec<(SlotId, InstId, usize, InstId, ValueId, u32, u32)> = Vec::new();
    for si in 0..num_slots {
        if slot_disqualified[si] || slot_calls[si].len() != 1 || slot_reads[si].len() != 1 {
            continue;
        }
        let (call_iid, sret_idx) = slot_calls[si][0];
        let (mc_iid, dst, len, r_align) = slot_reads[si][0];
        if func.insts[call_iid.index()].op == Opcode::Invoke {
            has_invoke_cand = true;
        }
        cands.push((
            SlotId::from_usize(si),
            call_iid,
            sret_idx,
            mc_iid,
            dst,
            len,
            r_align,
        ));
    }
    if cands.is_empty() {
        return false;
    }

    let cfg_opt = has_invoke_cand.then(|| analyses.cfg(func));
    let mut block_insts_cache: FxHashMap<BlockId, (Vec<InstId>, FxHashMap<InstId, usize>)> =
        FxHashMap::default();
    let mut touched_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut touched_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut applied: Vec<(InstId, usize, InstId, SretForwardDst, u32)> = Vec::new();

    for (tmp_slot, call_iid, sret_idx, mc_iid, dst, len, r_align) in cands {
        if touched_slots.contains(&tmp_slot)
            || touched_insts.contains(&call_iid)
            || touched_insts.contains(&mc_iid)
        {
            continue;
        }
        let tmp_align = func.slots[tmp_slot.index()].align.max(1);

        let fwd_dst = if caller_sret_safe && caller_sret_val == Some(dst) {
            if r_align < tmp_align {
                continue;
            }
            // Ensure caller_sret does not appear in any operand of `call_iid`.
            let call_inst = &func.insts[call_iid.index()];
            let call_ops = func.inst_raw_operands(call_inst);
            let arg_start = if call_inst.op == Opcode::Invoke { 2 } else { 0 };
            if call_ops
                .get(arg_start..)
                .unwrap_or(&[])
                .iter()
                .any(|&w| ValueId::new(w) == dst)
            {
                continue;
            }
            SretForwardDst::CallerSret(dst)
        } else if let Some(&dinfo) = ptr_map.get(&dst) {
            let ds = dinfo.slot;
            if ds == tmp_slot
                || touched_slots.contains(&ds)
                || local_slot_has_indirect_alias[ds.index()]
                || escapes.get(ds.index()).copied() != Some(EscapeKind::NoEscape)
            {
                continue;
            }
            let Ok(off) = u32::try_from(dinfo.offset) else {
                continue;
            };
            if off.saturating_add(len) > func.slots[ds.index()].size {
                continue;
            }
            if off > 0 && (off % tmp_align != 0 || func.slots[ds.index()].align < tmp_align) {
                continue;
            }
            SretForwardDst::LocalSlot { slot: ds, off }
        } else {
            continue;
        };

        let call_inst = func.insts[call_iid.index()];
        let call_bb = func.inst_links[call_iid.index()].block;
        let mc_bb = func.inst_links[mc_iid.index()].block;

        if call_inst.op == Opcode::Call {
            if call_bb != mc_bb {
                continue;
            }
            let (bb_insts, pos_map) = block_insts_cache.entry(call_bb).or_insert_with(|| {
                let insts: Vec<InstId> = func.block_insts(call_bb).collect();
                let mut map = FxHashMap::default();
                for (i, &id) in insts.iter().enumerate() {
                    map.insert(id, i);
                }
                (insts, map)
            });
            let (Some(&c_pos), Some(&m_pos)) = (pos_map.get(&call_iid), pos_map.get(&mc_iid)) else {
                continue;
            };
            if c_pos >= m_pos {
                continue;
            }
            if !intervening_ok_for_sret(
                func,
                ptr_bytes,
                ptr_map,
                &bb_insts[c_pos + 1..m_pos],
                tmp_slot,
                &fwd_dst,
                len,
            ) {
                continue;
            }
        } else {
            let call_ops = func.inst_raw_operands(&call_inst);
            if call_ops.len() < 2 {
                continue;
            }
            let normal_bb = BlockId::new(call_ops[0]);
            let unwind_bb = BlockId::new(call_ops[1]);
            if mc_bb != normal_bb || normal_bb == call_bb || normal_bb == unwind_bb {
                continue;
            }
            let Some(cfg_info) = cfg_opt else {
                continue;
            };
            if cfg_info.preds(normal_bb) != [call_bb] {
                continue;
            }
            let (bb_insts, pos_map) = block_insts_cache.entry(normal_bb).or_insert_with(|| {
                let insts: Vec<InstId> = func.block_insts(normal_bb).collect();
                let mut map = FxHashMap::default();
                for (i, &id) in insts.iter().enumerate() {
                    map.insert(id, i);
                }
                (insts, map)
            });
            let Some(&m_pos) = pos_map.get(&mc_iid) else {
                continue;
            };
            if !intervening_ok_for_sret(
                func,
                ptr_bytes,
                ptr_map,
                &bb_insts[..m_pos],
                tmp_slot,
                &fwd_dst,
                len,
            ) {
                continue;
            }
            let (t_slot, t_val) = match fwd_dst {
                SretForwardDst::CallerSret(v) => (None, Some(v)),
                SretForwardDst::LocalSlot { slot, .. } => (Some(slot), None),
            };
            if slot_or_val_used_reachable_from(func, ptr_map, unwind_bb, t_slot, t_val) {
                continue;
            }
        }

        touched_slots.insert(tmp_slot);
        if let SretForwardDst::LocalSlot { slot, .. } = fwd_dst {
            touched_slots.insert(slot);
        }
        touched_insts.insert(call_iid);
        touched_insts.insert(mc_iid);
        applied.push((call_iid, sret_idx, mc_iid, fwd_dst, tmp_align));
    }

    if applied.is_empty() {
        return false;
    }

    let mut dead_memcpys = Vec::with_capacity(applied.len());
    for (call_iid, sret_idx, mc_iid, fwd_dst, tmp_align) in applied {
        let new_arg = match fwd_dst {
            SretForwardDst::CallerSret(v) => v,
            SretForwardDst::LocalSlot { slot, off } => {
                func.slots[slot.index()].addr_taken = true;
                if off == 0 && func.slots[slot.index()].align < tmp_align {
                    func.slots[slot.index()].align = tmp_align;
                }
                let base = insert_addr_of_slot_before(func, call_iid, slot);
                if off == 0 {
                    base
                } else {
                    insert_ptr_offset_const_before(func, call_iid, base, off)
                }
            }
        };
        let call_inst = func.insts[call_iid.index()];
        let arg_start = if call_inst.op == Opcode::Invoke { 2 } else { 0 };
        let (pool_start, pool_len) = operand_pool_span(func, &call_inst);
        let pos = arg_start + sret_idx;
        if pos < pool_len {
            func.operand_pool[pool_start + pos] = new_arg.raw();
        }
        dead_memcpys.push(mc_iid);
    }

    batch_unlink_insts_clean(func, &dead_memcpys);
    true
}

fn forward_staging_slot_memcpys(
    func: &mut Function,
    ptr_bytes: u32,
    allow_uninit_padding_gap: bool,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    let mut dq = base_dq.to_vec();
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 {
            dq[s_idx] = true;
        }
    }

    let mut slot_bb: Vec<Option<BlockId>> = vec![None; num_slots];
    let mut slot_writes: Vec<Vec<StagingWrite>> = vec![Vec::new(); num_slots];
    let mut slot_reads: Vec<Vec<StagingRead>> = vec![Vec::new(); num_slots];

    let record_bb = |slot_bb: &mut [Option<BlockId>], dq: &mut [bool], s: usize, bb: BlockId| {
        if let Some(prev) = slot_bb[s] {
            if prev != bb {
                dq[s] = true;
            }
        } else {
            slot_bb[s] = Some(bb);
        }
    };

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let align = ops[2].max(1);
                if let Some(&vinfo) = ptr_map.get(&val) {
                    dq[vinfo.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    record_bb(&mut slot_bb, &mut dq, s, bb);
                    if dq[s] || inst.flags.contains(InstFlags::VOLATILE) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(val_ty) = func.value_type(val) else {
                        dq[s] = true;
                        continue;
                    };
                    let Some(sz) = val_ty.byte_size(ptr_bytes) else {
                        dq[s] = true;
                        continue;
                    };
                    let Ok(off) = u32::try_from(info.offset) else {
                        dq[s] = true;
                        continue;
                    };
                    if !val_ty.is_memory_type() || sz == 0 || off.saturating_add(sz) > func.slots[s].size
                    {
                        dq[s] = true;
                        continue;
                    }
                    slot_writes[s].push(StagingWrite::Store {
                        iid,
                        bb,
                        off,
                        size: sz,
                        val,
                        align,
                    });
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                if let Some(&linfo) = ptr_map.get(&len_v) {
                    dq[linfo.slot.index()] = true;
                }
                let dst_info = ptr_map.get(&dst).copied();
                let src_info = ptr_map.get(&src).copied();
                if let (Some(di), Some(si)) = (dst_info, src_info)
                    && di.slot == si.slot
                {
                    dq[di.slot.index()] = true;
                    continue;
                }
                let len_opt = (!inst.flags.contains(InstFlags::VOLATILE))
                    .then(|| {
                        const_int_of(func, len_v)
                            .and_then(|(lb, _)| u32::try_from(lb).ok())
                            .filter(|&l| l > 0)
                    })
                    .flatten();
                if let Some(di) = dst_info {
                    let s = di.slot.index();
                    record_bb(&mut slot_bb, &mut dq, s, bb);
                    if let (Some(len), Ok(off)) = (len_opt, u32::try_from(di.offset))
                        && off.saturating_add(len) <= func.slots[s].size
                    {
                        slot_writes[s].push(StagingWrite::Memcpy {
                            iid,
                            bb,
                            off,
                            len,
                            src,
                            align,
                        });
                    } else {
                        dq[s] = true;
                    }
                }
                if let Some(si) = src_info {
                    let s = si.slot.index();
                    record_bb(&mut slot_bb, &mut dq, s, bb);
                    if let (Some(len), Ok(off)) = (len_opt, u32::try_from(si.offset))
                        && off.saturating_add(len) <= func.slots[s].size
                    {
                        slot_reads[s].push(StagingRead {
                            iid,
                            bb,
                            off,
                            len,
                            dst,
                            len_v,
                            align,
                        });
                    } else {
                        dq[s] = true;
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        dq[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    let mut block_insts_cache: FxHashMap<BlockId, (Vec<InstId>, FxHashMap<InstId, usize>)> =
        FxHashMap::default();
    let mut rewrites: Vec<StagingRewrite> = Vec::new();
    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut modified_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut dep_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut modified_insts: FxHashSet<InstId> = FxHashSet::default();

    for s_idx in 0..num_slots {
        if dq[s_idx] || slot_reads[s_idx].len() != 1 {
            continue;
        }
        let slot_b = SlotId::from_usize(s_idx);
        if dep_slots.contains(&slot_b) {
            continue;
        }
        let read = slot_reads[s_idx][0];
        let writes = &slot_writes[s_idx];
        if writes.len() != 1 && writes.len() != 2 {
            continue;
        }

        let (bb_insts, pos_map) = block_insts_cache.entry(read.bb).or_insert_with(|| {
            let insts: Vec<InstId> = func.block_insts(read.bb).collect();
            let mut map = FxHashMap::default();
            for (i, &id) in insts.iter().enumerate() {
                map.insert(id, i);
            }
            (insts, map)
        });
        let Some(&r_idx) = pos_map.get(&read.iid) else {
            continue;
        };
        let has_slot_lifetime_between = |start_idx: usize, end_idx: usize| -> bool {
            bb_insts[start_idx + 1..end_idx].iter().any(|&iid| {
                let inst = &func.insts[iid.index()];
                matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                    && func.inst_raw_operands(inst).first().copied() == Some(slot_b.raw())
            })
        };
        let range_touches_modified = |start_idx: usize, end_idx: usize| -> bool {
            bb_insts[start_idx..=end_idx]
                .iter()
                .any(|iid| modified_insts.contains(iid))
        };

        let dst_slot = ptr_map.get(&read.dst).map(|i| i.slot);
        if dst_slot.is_some_and(|ds| modified_slots.contains(&ds)) {
            continue;
        }

        if writes.len() == 1 {
            let StagingWrite::Memcpy {
                iid: w_iid,
                bb: w_bb,
                off: w_off,
                len: w_len,
                src: w_src,
                align: w_align,
            } = writes[0]
            else {
                continue;
            };
            if w_bb != read.bb || w_off != read.off || w_len != read.len {
                continue;
            }
            let Some(&w_idx) = pos_map.get(&w_iid) else {
                continue;
            };
            if w_idx >= r_idx
                || range_touches_modified(w_idx, r_idx)
                || has_slot_lifetime_between(w_idx, r_idx)
            {
                continue;
            }
            let src_slot = ptr_map.get(&w_src).map(|i| i.slot);
            if src_slot.is_some_and(|ss| modified_slots.contains(&ss)) {
                continue;
            }
            if !ptr_ranges_disjoint(func, ptr_map, w_src, read.len, read.dst, read.len) {
                continue;
            }
            if !no_intervening_aliasing_write(
                func,
                ptr_bytes,
                ptr_map,
                &bb_insts[w_idx + 1..r_idx],
                w_src,
                read.len,
            ) {
                continue;
            }

            modified_slots.insert(slot_b);
            if let Some(ss) = src_slot {
                dep_slots.insert(ss);
            }
            if let Some(ds) = dst_slot {
                dep_slots.insert(ds);
            }
            modified_insts.insert(w_iid);
            modified_insts.insert(read.iid);
            dead_insts.push(w_iid);
            rewrites.push(StagingRewrite::Direct {
                r_iid: read.iid,
                r_dst: read.dst,
                w_src,
                r_len_v: read.len_v,
                align: w_align.min(read.align).max(1),
            });
        } else {
            if read.off != 0 {
                continue;
            }
            let (st, mc) = match (writes[0], writes[1]) {
                (s @ StagingWrite::Store { .. }, m @ StagingWrite::Memcpy { .. }) => (s, m),
                (m @ StagingWrite::Memcpy { .. }, s @ StagingWrite::Store { .. }) => (s, m),
                _ => continue,
            };
            let StagingWrite::Store {
                iid: w1_iid,
                bb: w1_bb,
                off: w1_off,
                size: w1_size,
                val: tag_val,
                align: w1_align,
            } = st
            else {
                continue;
            };
            let StagingWrite::Memcpy {
                iid: w2_iid,
                bb: w2_bb,
                off: w2_off,
                len: w2_len,
                src: src_payload,
                align: w2_align,
            } = mc
            else {
                continue;
            };
            let gap_ok = if allow_uninit_padding_gap {
                w2_off >= w1_size && w2_off.saturating_add(w2_len) <= read.len
            } else {
                w2_off == w1_size && w2_len == read.len - w1_size
            };
            if w1_bb != read.bb
                || w2_bb != read.bb
                || w1_off != 0
                || w1_size == 0
                || w1_size >= read.len
                || !gap_ok
            {
                continue;
            }
            let (Some(&w1_idx), Some(&w2_idx)) = (pos_map.get(&w1_iid), pos_map.get(&w2_iid))
            else {
                continue;
            };
            let first_w_idx = w1_idx.min(w2_idx);
            if w1_idx >= r_idx
                || w2_idx >= r_idx
                || range_touches_modified(first_w_idx, r_idx)
                || has_slot_lifetime_between(first_w_idx, r_idx)
            {
                continue;
            }
            let src_slot = ptr_map.get(&src_payload).map(|i| i.slot);
            if src_slot.is_some_and(|ss| modified_slots.contains(&ss)) {
                continue;
            }
            if !ptr_ranges_disjoint(func, ptr_map, src_payload, w2_len, read.dst, read.len) {
                continue;
            }
            if !no_intervening_aliasing_write(
                func,
                ptr_bytes,
                ptr_map,
                &bb_insts[w2_idx + 1..r_idx],
                src_payload,
                w2_len,
            ) {
                continue;
            }

            let dst_payload_align = read.align.min(1u32 << w2_off.trailing_zeros()).max(1);
            let copy_align = w2_align.min(dst_payload_align).max(1);
            let store_align = w1_align.min(read.align).max(1);
            let r_len_ty = func.value_type(read.len_v).unwrap_or(TypeId::I64);

            modified_slots.insert(slot_b);
            if let Some(ss) = src_slot {
                dep_slots.insert(ss);
            }
            if let Some(ds) = dst_slot {
                dep_slots.insert(ds);
            }
            modified_insts.insert(w1_iid);
            modified_insts.insert(w2_iid);
            modified_insts.insert(read.iid);
            dead_insts.push(w1_iid);
            dead_insts.push(w2_iid);
            dead_insts.push(read.iid);
            rewrites.push(StagingRewrite::TagAndPayload {
                r_iid: read.iid,
                r_dst: read.dst,
                tag_val,
                payload_off: w2_off,
                store_align,
                src_payload,
                payload_len: w2_len,
                r_len_ty,
                copy_align,
            });
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    for rw in rewrites {
        match rw {
            StagingRewrite::Direct {
                r_iid,
                r_dst,
                w_src,
                r_len_v,
                align,
            } => {
                let (ops_start, ops_len) =
                    func.push_operands(&[r_dst.raw(), w_src.raw(), r_len_v.raw(), align]);
                let slot = &mut func.insts[r_iid.index()];
                slot.ops_start = ops_start;
                slot.ops_len = ops_len;
            }
            StagingRewrite::TagAndPayload {
                r_iid,
                r_dst,
                tag_val,
                payload_off,
                store_align,
                src_payload,
                payload_len,
                r_len_ty,
                copy_align,
            } => {
                insert_store_before(func, r_iid, r_dst, tag_val, store_align);
                let dst_k = insert_ptr_offset_const_before(func, r_iid, r_dst, payload_off);
                let len_rem =
                    insert_const_int_before(func, r_iid, r_len_ty, u128::from(payload_len));
                insert_memcpy_before(func, r_iid, dst_k, src_payload, len_rem, copy_align);
            }
        }
    }

    batch_unlink_insts_clean(func, &dead_insts);
    true
}

/// Replaces read-only `NoEscape` stack slots whose sole write is a full-slot non-volatile
/// `Memcpy(slot, @rodata, slot.size)` (with zero escaping or address-identity uses) by
/// rewriting `AddrOfSlot(slot)` directly to `AddrOfGlobal(@rodata)` and deleting the copy.
/// Eliminates redundant stack-array copies and store-to-load stalls for dynamically indexed
/// `const` arrays (e.g. `VALUE[kind]` / `Kind::ALL` in chess engines and lookup tables) and
/// unlocks `InstCombine` constant-rodata load folding once loops unroll.
fn forward_readonly_rodata_slots(
    func: &mut Function,
    module: &Module,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }

    // 1. Find `Memcpy(dst, src, len)` candidates copying a full slot from an immutable
    //    `Rodata` global at offset 0.
    let mut init_memcpy: Vec<Option<(InstId, DataId, u32)>> = vec![None; num_slots];
    let mut dq = vec![false; num_slots];
    let mut any_cand = false;

    for (s_idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || escapes[s_idx] != EscapeKind::NoEscape {
            dq[s_idx] = true;
        }
    }

    // Helper: trace a value through `Bitcast` / zero-offset `PtrOffset` back to `AddrOfSlot`.
    let exact_slot_zero = |func: &Function, mut v: ValueId| -> Option<SlotId> {
        let mut off: i128 = 0;
        for _ in 0..8 {
            let meta = func.value_meta(v)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let def = func.insts.get(meta.def as usize)?;
            match def.op {
                Opcode::AddrOfSlot => {
                    if off != 0 {
                        return None;
                    }
                    return func.inst_raw_operands(def).first().map(|&raw| SlotId::new(raw));
                }
                Opcode::Bitcast => {
                    v = ValueId::new(*func.inst_raw_operands(def).first()?);
                }
                Opcode::PtrOffset => {
                    let pops = func.inst_raw_operands(def);
                    if pops.len() < 2 {
                        return None;
                    }
                    let (c, w) = const_int_of(func, ValueId::new(pops[1]))?;
                    off = off.checked_add(sign_extend_bits(c, w))?;
                    v = ValueId::new(pops[0]);
                }
                _ => return None,
            }
        }
        None
    };

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 4 {
            continue;
        }
        let dst = ValueId::new(ops[0]);
        let src = ValueId::new(ops[1]);
        let len_v = ValueId::new(ops[2]);
        let Some(slot) = exact_slot_zero(func, dst) else {
            continue;
        };
        let s = slot.index();
        if s >= num_slots || dq[s] {
            continue;
        }
        let slot_sz = func.slots[s].size;
        let Some((len_bits, _)) = const_int_of(func, len_v) else {
            dq[s] = true;
            continue;
        };
        if len_bits != u128::from(slot_sz) {
            dq[s] = true;
            continue;
        }
        let Some((did, src_off)) = resolve_rodata_ptr(func, src) else {
            dq[s] = true;
            continue;
        };
        if src_off != 0
            || resolve_immutable_rodata_slice(func, module, src, 0, slot_sz as usize).is_none()
        {
            dq[s] = true;
            continue;
        }
        let Some(obj) = module.data_objects.get(did.index()) else {
            dq[s] = true;
            continue;
        };
        if init_memcpy[s].is_some() {
            // Multiple initializing Memcpys to the same slot: skip conservatively.
            dq[s] = true;
            continue;
        }
        init_memcpy[s] = Some((iid, did, obj.align.max(1)));
        any_cand = true;
    }

    if !any_cand {
        return false;
    }

    // 2. Collect every SSA pointer value derived from any candidate `AddrOfSlot(s)` through
    //    `PtrOffset` / `Bitcast` (iterated to fixed point so block order never matters).
    let mut val_slot: FxHashMap<ValueId, SlotId> = FxHashMap::default();
    let mut addr_insts: Vec<(InstId, SlotId)> = Vec::new();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(raw);
            if s.index() < num_slots && !dq[s.index()] && init_memcpy[s.index()].is_some() {
                val_slot.insert(inst.result, s);
                addr_insts.push((iid, s));
            }
        }
    }
    if val_slot.is_empty() {
        return false;
    }
    loop {
        let mut grew = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || val_slot.contains_key(&inst.result) {
                continue;
            }
            if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                && let Some(&base_raw) = func.inst_raw_operands(&inst).first()
                && let Some(&s) = val_slot.get(&ValueId::new(base_raw))
            {
                val_slot.insert(inst.result, s);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    // 3. Verify every use of every derived pointer is strictly read-only, aligned within
    //    the rodata global's alignment, and never exposes pointer identity.
    let mut has_read = vec![false; num_slots];
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Bitcast => {}
            Opcode::PtrOffset => {
                if let Some(&off_raw) = ops.get(1)
                    && let Some(&s) = val_slot.get(&ValueId::new(off_raw))
                {
                    dq[s.index()] = true;
                }
            }
            Opcode::Load if ops.len() >= 2 => {
                if let Some(&s) = val_slot.get(&ValueId::new(ops[0])) {
                    let si = s.index();
                    let load_align = ops[1].max(1);
                    let g_align = init_memcpy[si].map_or(0, |(_, _, a)| a);
                    if inst.flags.contains(InstFlags::VOLATILE) || load_align > g_align {
                        dq[si] = true;
                    } else {
                        has_read[si] = true;
                    }
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                if let Some(&s) = val_slot.get(&ValueId::new(ops[0])) {
                    let si = s.index();
                    if init_memcpy[si].map(|(mid, _, _)| mid) != Some(iid) {
                        dq[si] = true;
                    }
                }
                if let Some(&s) = val_slot.get(&ValueId::new(ops[1])) {
                    let si = s.index();
                    let cp_align = ops[3].max(1);
                    let g_align = init_memcpy[si].map_or(0, |(_, _, a)| a);
                    if inst.flags.contains(InstFlags::VOLATILE) || cp_align > g_align {
                        dq[si] = true;
                    } else {
                        has_read[si] = true;
                    }
                }
                if let Some(&s) = val_slot.get(&ValueId::new(ops[2])) {
                    dq[s.index()] = true;
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&s) = val_slot.get(&v) {
                        dq[s.index()] = true;
                    }
                });
            }
        }
    }

    let mut promoted = vec![false; num_slots];
    let mut to_unlink: Vec<InstId> = Vec::new();
    for s in 0..num_slots {
        if !dq[s]
            && has_read[s]
            && let Some((mid, _, _)) = init_memcpy[s]
        {
            promoted[s] = true;
            to_unlink.push(mid);
        }
    }
    if to_unlink.is_empty() {
        return false;
    }

    // Rewrite every `AddrOfSlot(s)` for promoted slots in-place to `AddrOfGlobal(did)`.
    for (aiid, s) in addr_insts {
        let si = s.index();
        if !promoted[si] {
            continue;
        }
        let (_, did, _) = init_memcpy[si].unwrap();
        let (ops_start, ops_len) = func.push_operands(&[did.raw()]);
        let res = func.insts[aiid.index()].result;
        func.insts[aiid.index()] = Inst {
            op: Opcode::AddrOfGlobal,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        };
        if let Some(meta) = func.values.get_mut(res.index()) {
            meta.flags = ValueFlags(meta.flags.raw() & !ValueFlags::NO_ALIAS.raw());
        }
    }

    // Unlink `LifetimeStart`/`LifetimeEnd` markers for promoted slots along with the Memcpys.
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let si = SlotId::new(raw).index();
            if si < num_slots && promoted[si] {
                to_unlink.push(iid);
            }
        }
    }
    batch_unlink_insts_clean(func, &to_unlink);
    true
}

// ---------------------------------------------------------------------------
// Step A0: Scalarize small non-volatile Memcpys touching NoEscape stack slots
// ---------------------------------------------------------------------------

const MAX_SCALARIZE_MEMCPY_BYTES: u32 = 128;

fn scalarize_noescape_slot_memcpys(
    func: &mut Function,
    ptr_bytes: u32,
    allow_uninit_memcpy_scalarize: bool,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let mut sroa_dq = base_dq.to_vec();

    let num_slots = func.slots.len();
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 {
            sroa_dq[s_idx] = true;
        }
    }

    // Collect existing disjoint typed scalar slices per NoEscape slot AND mark any slot
    // with SROA-disqualifying uses (Select, Phi, volatile, non-zero Memset, etc.) so we
    // only scalarize Memcpys that actually unlock SROA/mem2reg.
    let mut slot_slices: Vec<Option<Vec<(u32, u32, TypeId)>>> = vec![Some(Vec::new()); num_slots];
    let mut has_candidate_memcpy = false;

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if ops.len() >= 2 => {
                let ptr = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        sroa_dq[s] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    let Ok(off) = u32::try_from(info.offset) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    if !ty.is_memory_type() || off.saturating_add(sz) > func.slots[s].size {
                        sroa_dq[s] = true;
                        continue;
                    }
                    record_slot_slice(&mut slot_slices[s], off, sz, ty);
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&vinfo) = ptr_map.get(&val) {
                    sroa_dq[vinfo.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        sroa_dq[s] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(val) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    let Ok(off) = u32::try_from(info.offset) else {
                        sroa_dq[s] = true;
                        continue;
                    };
                    if !ty.is_memory_type() || off.saturating_add(sz) > func.slots[s].size {
                        sroa_dq[s] = true;
                        continue;
                    }
                    record_slot_slice(&mut slot_slices[s], off, sz, ty);
                }
            }
            Opcode::Memset if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let fill = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&fill) {
                    sroa_dq[info.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&len) {
                    sroa_dq[info.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    let slot_sz = i128::from(func.slots[s].size);
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || const_int_of(func, fill).is_none_or(|(bits, _)| bits != 0)
                        || !const_int_of(func, len).is_some_and(|(lb, _)| {
                            u32::try_from(lb)
                                .is_ok_and(|l| info.offset >= 0 && info.offset + i128::from(l) <= slot_sz)
                        })
                    {
                        sroa_dq[s] = true;
                    }
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&len) {
                    sroa_dq[info.slot.index()] = true;
                }
                let ok_len = !inst.flags.contains(InstFlags::VOLATILE)
                    && const_int_of(func, len)
                        .and_then(|(lb, _)| u32::try_from(lb).ok())
                        .is_some_and(|l| l <= MAX_SCALARIZE_MEMCPY_BYTES);
                if !ok_len {
                    if let Some(&info) = ptr_map.get(&dst) {
                        sroa_dq[info.slot.index()] = true;
                    }
                    if let Some(&info) = ptr_map.get(&src) {
                        sroa_dq[info.slot.index()] = true;
                    }
                } else if ptr_map.contains_key(&dst) || ptr_map.contains_key(&src) {
                    has_candidate_memcpy = true;
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        sroa_dq[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    if !has_candidate_memcpy {
        return false;
    }

    for entry in &mut slot_slices {
        if let Some(vec) = entry {
            vec.sort_by_key(|&(off, sz, _)| (off, sz));
            let disjoint = vec
                .windows(2)
                .all(|w| w[0].0.saturating_add(w[0].1) <= w[1].0);
            if !disjoint {
                *entry = None;
            }
        }
    }

    // Fast pre-check: avoid computing CfgInfo and DomTree unless at least one
    // Memcpy touches a non-disqualified in-bounds NoEscape slot.
    let has_eligible_memcpy = live_insts.iter().any(|&iid| {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
            return false;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 4 {
            return false;
        }
        let Some((len_bits, _)) = const_int_of(func, ValueId::new(ops[2])) else {
            return false;
        };
        let Ok(len) = u32::try_from(len_bits) else {
            return false;
        };
        if len > MAX_SCALARIZE_MEMCPY_BYTES {
            return false;
        }
        let dst_ok = ptr_map
            .get(&ValueId::new(ops[0]))
            .is_some_and(|di| !sroa_dq[di.slot.index()]);
        let src_ok = ptr_map
            .get(&ValueId::new(ops[1]))
            .is_some_and(|si| !sroa_dq[si.slot.index()]);
        dst_ok || src_ok
    });
    if !has_eligible_memcpy {
        return false;
    }

    let (cfg_info, dom) = analyses.cfg_and_dom(func);

    // Compute per-slot union of all bytes ever written in the function (for slots <= 128B)
    // and track whether any slot has a `LifetimeStart`/`LifetimeEnd` outside `bb0`.
    // Any byte never written anywhere is provably uninitialized padding and can be safely
    // skipped when scalarizing a `Memcpy` from a `NoEscape` slot.
    let mut slot_ever_written: Vec<u128> = vec![0; num_slots];
    let mut slot_has_non_entry_lifetime: Vec<bool> = vec![false; num_slots];
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&slot_raw) = ops.first() {
                    let s = SlotId::new(slot_raw).index();
                    if s < num_slots && func.inst_links[iid.index()].block != BlockId::new(0) {
                        slot_has_non_entry_lifetime[s] = true;
                    }
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let is_undef = func.value_meta(val).is_some_and(|m| {
                    !m.flags.contains(ValueFlags::IS_PARAM)
                        && matches!(
                            func.insts.get(m.def as usize).map(|i| i.op),
                            Some(Opcode::ConstUndef | Opcode::ConstPoison)
                        )
                });
                if !is_undef
                    && let Some(&info) = ptr_map.get(&dst)
                    && !sroa_dq[info.slot.index()]
                    && func.slots[info.slot.index()].size <= MAX_SCALARIZE_MEMCPY_BYTES
                    && let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes))
                {
                    mark_byte_range(&mut slot_ever_written[info.slot.index()], 0, 128, info.offset, sz);
                }
            }
            Opcode::Memset if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let len_v = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&dst)
                    && !sroa_dq[info.slot.index()]
                    && func.slots[info.slot.index()].size <= MAX_SCALARIZE_MEMCPY_BYTES
                    && let Some((lb, _)) = const_int_of(func, len_v)
                    && let Ok(mlen) = u32::try_from(lb)
                {
                    mark_byte_range(&mut slot_ever_written[info.slot.index()], 0, 128, info.offset, mlen);
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let len_v = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&dst)
                    && !sroa_dq[info.slot.index()]
                    && func.slots[info.slot.index()].size <= MAX_SCALARIZE_MEMCPY_BYTES
                    && let Some((lb, _)) = const_int_of(func, len_v)
                    && let Ok(mlen) = u32::try_from(lb)
                {
                    mark_byte_range(&mut slot_ever_written[info.slot.index()], 0, 128, info.offset, mlen);
                }
            }
            _ => {}
        }
    }

    let mut dead_memcpys: Vec<InstId> = Vec::new();
    for &bb in cfg_info.rpo() {
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in bb_insts {
            if func.inst_links[iid.index()].block.is_invalid() {
                continue;
            }
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 4 {
                continue;
            }
            let dst = ValueId::new(ops[0]);
            let src = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            let align = ops[3].max(1);

            let Some((len_bits, _)) = const_int_of(func, len_v) else {
                continue;
            };
            let Ok(len) = u32::try_from(len_bits) else {
                continue;
            };
            if len > MAX_SCALARIZE_MEMCPY_BYTES {
                continue;
            }

            let dst_info = ptr_map.get(&dst).copied();
            let src_info = ptr_map.get(&src).copied();
            let dst_eligible = dst_info.is_some_and(|di| !sroa_dq[di.slot.index()]);
            let src_eligible = src_info.is_some_and(|si| !sroa_dq[si.slot.index()]);
            if !dst_eligible && !src_eligible {
                continue;
            }
            if let Some(di) = dst_info {
                let slot_sz = i128::from(func.slots[di.slot.index()].size);
                if di.offset < 0 || di.offset + i128::from(len) > slot_sz {
                    continue;
                }
            }
            if let Some(si) = src_info {
                let slot_sz = i128::from(func.slots[si.slot.index()].size);
                if si.offset < 0 || si.offset + i128::from(len) > slot_sz {
                    continue;
                }
            }

            if len == 0 {
                dead_memcpys.push(iid);
                continue;
            }

            let full_mask: u128 = if len == 128 {
                u128::MAX
            } else {
                (1u128 << len) - 1
            };
            // Soundness: `Opcode::Memcpy` may copy uninitialized padding bytes without trapping,
            // whereas scalar `Opcode::Load` traps on any uninitialized byte. When `src` is a
            // stack slot, compute the exact bitmask of provably initialized bytes along all
            // paths to `iid`. Any byte never written anywhere in the function is pure padding
            // and can be safely skipped; any byte that MAY be written on another path must be
            // provably initialized here.
            let copy_mask = if let Some(si) = src_info {
                let ever_in_range = if !sroa_dq[si.slot.index()]
                    && func.slots[si.slot.index()].size <= MAX_SCALARIZE_MEMCPY_BYTES
                {
                    (slot_ever_written[si.slot.index()] >> (si.offset as u32)) & full_mask
                } else {
                    full_mask
                };
                // Soundness: if the slot has any `LifetimeStart`/`LifetimeEnd` outside `bb0`,
                // a non-dominating path could reset the slot; skip the dominator-only fast
                // path and always run full CFG intersection dataflow.
                let must_mask = if slot_has_non_entry_lifetime[si.slot.index()] {
                    slot_bytes_cfg_init_mask(
                        func,
                        cfg_info,
                        ptr_map,
                        si.slot,
                        si.offset as u32,
                        len,
                        iid,
                        ptr_bytes,
                    ) & full_mask
                } else {
                    let dom_m = slot_bytes_dom_init_mask(
                        func,
                        dom,
                        ptr_map,
                        si.slot,
                        si.offset as u32,
                        len,
                        iid,
                        ptr_bytes,
                    ) & full_mask;
                    if (ever_in_range & !dom_m) != 0 {
                        slot_bytes_cfg_init_mask(
                            func,
                            cfg_info,
                            ptr_map,
                            si.slot,
                            si.offset as u32,
                            len,
                            iid,
                            ptr_bytes,
                        ) & full_mask
                    } else {
                        dom_m
                    }
                };
                if (ever_in_range & !must_mask) != 0 {
                    if allow_uninit_memcpy_scalarize {
                        // Native machine targets copy in-bounds stack bytes identically with
                        // scalar loads/stores; keep skipping bytes never written anywhere.
                        must_mask | ever_in_range
                    } else {
                        continue;
                    }
                } else {
                    must_mask
                }
            } else {
                full_mask
            };

            let dst_slices = dst_info.and_then(|di| {
                slot_slices[di.slot.index()]
                    .as_deref()
                    .map(|sl| (di.offset as u32, sl))
            });
            let src_slices = src_info.and_then(|si| {
                slot_slices[si.slot.index()]
                    .as_deref()
                    .map(|sl| (si.offset as u32, sl))
            });

            // Emit scalarized chunks for each contiguous run of 1-bits in `copy_mask`.
            let mut bit = 0u32;
            while bit < len {
                if ((copy_mask >> bit) & 1) == 0 {
                    bit += 1;
                    continue;
                }
                let run_start = bit;
                while bit < len && ((copy_mask >> bit) & 1) != 0 {
                    bit += 1;
                }
                let run_len = bit - run_start;
                let sub_dst_slices = dst_slices.map(|(base, sl)| (base + run_start, sl));
                let sub_src_slices = src_slices.map(|(base, sl)| (base + run_start, sl));
                let chunks = plan_memcpy_chunks(run_len, sub_dst_slices, sub_src_slices);
                for (chunk_rel, _sz, load_ty, store_ty) in chunks {
                    let rel_off = run_start + chunk_rel;
                    let src_p = if rel_off == 0 {
                        src
                    } else {
                        insert_ptr_offset_const_before(func, iid, src, rel_off)
                    };
                    let dst_p = if rel_off == 0 {
                        dst
                    } else {
                        insert_ptr_offset_const_before(func, iid, dst, rel_off)
                    };
                    let chunk_align = if rel_off == 0 {
                        align
                    } else {
                        align.min(1u32 << rel_off.trailing_zeros())
                    }
                    .max(1);
                    let loaded = insert_load_before(func, iid, src_p, load_ty, chunk_align);
                    let val = if load_ty == store_ty {
                        loaded
                    } else {
                        insert_same_size_cast_before(func, iid, loaded, load_ty, store_ty)
                    };
                    insert_store_before(func, iid, dst_p, val, chunk_align);
                }
            }
            dead_memcpys.push(iid);
        }
    }

    if dead_memcpys.is_empty() {
        return false;
    }
    batch_unlink_insts_clean(func, &dead_memcpys);
    true
}

fn record_slot_slice(entry: &mut Option<Vec<(u32, u32, TypeId)>>, off: u32, sz: u32, ty: TypeId) {
    if let Some(vec) = entry {
        if let Some(&(_, prev_sz, prev_ty)) = vec.iter().find(|&&(o, _, _)| o == off) {
            if prev_sz != sz || prev_ty != ty {
                *entry = None;
            }
        } else {
            vec.push((off, sz, ty));
        }
    }
}

#[inline]
fn mark_byte_range(mask: &mut u128, base_off: u32, len: u32, off: i128, sz: u32) {
    if off < 0 || sz == 0 || len == 0 {
        return;
    }
    let Ok(start) = u64::try_from(off) else {
        return;
    };
    let range_end = u64::from(base_off) + u64::from(len);
    let end = start.saturating_add(u64::from(sz));
    let lo = start.max(u64::from(base_off));
    let hi = end.min(range_end);
    if lo < hi {
        let rel_lo = (lo - u64::from(base_off)) as u32;
        let count = (hi - lo) as u32;
        let bits = if count >= 128 {
            u128::MAX
        } else {
            ((1u128 << count) - 1) << rel_lo
        };
        *mask |= bits;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_init_inst(
    func: &Function,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    slot: SlotId,
    base_off: u32,
    len: u32,
    ptr_bytes: u32,
    iid: InstId,
    init_mask: &mut u128,
) {
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            if ops.first().copied() == Some(slot.raw()) {
                *init_mask = 0;
            }
        }
        Opcode::Memset if ops.len() >= 4 => {
            let dst = ValueId::new(ops[0]);
            let fill = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            let is_undef = func.value_meta(fill).is_some_and(|m| {
                !m.flags.contains(ValueFlags::IS_PARAM)
                    && matches!(
                        func.insts.get(m.def as usize).map(|i| i.op),
                        Some(Opcode::ConstUndef | Opcode::ConstPoison)
                    )
            });
            if !is_undef
                && let Some(info) = resolve_slot_ptr_live(func, ptr_map, dst)
                && info.slot == slot
                && let Some((lb, _)) = const_int_of(func, len_v)
                && let Ok(mlen) = u32::try_from(lb)
            {
                mark_byte_range(init_mask, base_off, len, info.offset, mlen);
            }
        }
        Opcode::Store if ops.len() >= 3 => {
            let dst = ValueId::new(ops[0]);
            let val = ValueId::new(ops[1]);
            let is_undef = func.value_meta(val).is_some_and(|m| {
                !m.flags.contains(ValueFlags::IS_PARAM)
                    && matches!(
                        func.insts.get(m.def as usize).map(|i| i.op),
                        Some(Opcode::ConstUndef | Opcode::ConstPoison)
                    )
            });
            if !is_undef
                && let Some(info) = resolve_slot_ptr_live(func, ptr_map, dst)
                && info.slot == slot
                && let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes))
            {
                mark_byte_range(init_mask, base_off, len, info.offset, sz);
            }
        }
        _ => {}
    }
}

/// Returns the bitmask of bytes in `[base_off .. base_off + len)` (`1 <= len <= 128`) of
/// `slot` provably initialized along the dominator chain before `target_iid`.
#[allow(clippy::too_many_arguments)]
fn slot_bytes_dom_init_mask(
    func: &Function,
    dom: &crate::analysis::DomTree,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    slot: SlotId,
    base_off: u32,
    len: u32,
    target_iid: InstId,
    ptr_bytes: u32,
) -> u128 {
    if len == 0 || len > 128 {
        return 0;
    }
    let target_bb = func.inst_links[target_iid.index()].block;
    if target_bb.is_invalid() {
        return 0;
    }

    let mut chain = Vec::new();
    let mut cur = target_bb;
    loop {
        chain.push(cur);
        if cur == BlockId::new(0) {
            break;
        }
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom.is_invalid() || idom == cur {
            break;
        }
        cur = idom;
    }
    chain.reverse();

    let mut init_mask: u128 = 0;
    for &bb in &chain {
        for iid in func.block_insts(bb) {
            if bb == target_bb && iid == target_iid {
                return init_mask;
            }
            apply_init_inst(func, ptr_map, slot, base_off, len, ptr_bytes, iid, &mut init_mask);
        }
    }
    init_mask
}

/// Forward CFG intersection dataflow computing the bitmask of bytes in
/// `[base_off .. base_off + len)` (`1 <= len <= 128`) provably initialized on ALL paths
/// from `bb0` to `target_iid`.
#[allow(clippy::too_many_arguments)]
fn slot_bytes_cfg_init_mask(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    slot: SlotId,
    base_off: u32,
    len: u32,
    target_iid: InstId,
    ptr_bytes: u32,
) -> u128 {
    if len == 0 || len > 128 {
        return 0;
    }
    let target_bb = func.inst_links[target_iid.index()].block;
    if target_bb.is_invalid() {
        return 0;
    }
    let nb = func.blocks.len();
    let rpo = cfg.rpo();
    let full_mask: u128 = if len == 128 {
        u128::MAX
    } else {
        (1u128 << len) - 1
    };

    let mut in_mask: Vec<u128> = vec![0; nb];
    let mut out_mask: Vec<u128> = vec![full_mask; nb];
    let mut visited: Vec<bool> = vec![false; nb];

    let max_iters = (nb * 2).max(64);
    let mut converged = false;
    for _ in 0..max_iters {
        let mut changed = false;
        for &bb in rpo {
            let bi = bb.index();
            let entry_m = if bi == 0 {
                0
            } else {
                let mut acc = full_mask;
                let mut any_pred = false;
                for &p in cfg.preds(bb) {
                    if visited[p.index()] {
                        acc &= out_mask[p.index()];
                        any_pred = true;
                    }
                }
                if any_pred { acc } else { 0 }
            };
            let mut cur = entry_m;
            for iid in func.block_insts(bb) {
                apply_init_inst(func, ptr_map, slot, base_off, len, ptr_bytes, iid, &mut cur);
            }
            if !visited[bi] || in_mask[bi] != entry_m || out_mask[bi] != cur {
                visited[bi] = true;
                in_mask[bi] = entry_m;
                out_mask[bi] = cur;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return 0;
    }

    let mut cur = in_mask[target_bb.index()];
    for iid in func.block_insts(target_bb) {
        if iid == target_iid {
            return cur;
        }
        apply_init_inst(func, ptr_map, slot, base_off, len, ptr_bytes, iid, &mut cur);
    }
    cur
}

/// Resolves a pointer to `(slot, offset)` using `ptr_map`, also tracing any newly inserted
/// constant `PtrOffset`s created by earlier scalarized `Memcpy`s in the same pass.
fn resolve_slot_ptr_live(
    func: &Function,
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    mut ptr: ValueId,
) -> Option<SlotPtrInfo> {
    let mut delta: i128 = 0;
    for _ in 0..4 {
        if let Some(&info) = ptr_map.get(&ptr) {
            return Some(SlotPtrInfo {
                slot: info.slot,
                offset: info.offset.checked_add(delta)?,
            });
        }
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        if inst.op != Opcode::PtrOffset {
            return None;
        }
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 2 {
            return None;
        }
        let (bits, width) = const_int_of(func, ValueId::new(ops[1]))?;
        delta = delta.checked_add(sign_extend_bits(bits, width))?;
        ptr = ValueId::new(ops[0]);
    }
    None
}

type CopySliceHint<'a> = Option<(u32, &'a [(u32, u32, TypeId)])>;

fn find_slice_at(hint: CopySliceHint<'_>, rel_off: u32, rem: u32) -> Option<(u32, TypeId)> {
    let (base, slices) = hint?;
    let target = base.checked_add(rel_off)?;
    slices
        .iter()
        .find(|&&(o, sz, _)| o == target && sz <= rem && matches!(sz, 1 | 2 | 4 | 8 | 16 | 32 | 64))
        .map(|&(_, sz, ty)| (sz, ty))
}

fn slice_conflicts_range(hint: CopySliceHint<'_>, rel_off: u32, sz: u32) -> bool {
    let Some((base, slices)) = hint else {
        return false;
    };
    let start = base.saturating_add(rel_off);
    let end = start.saturating_add(sz);
    slices.iter().any(|&(o, s, _)| {
        let s_end = o.saturating_add(s);
        let overlaps = o < end && start < s_end;
        overlaps && !(o == start && s == sz)
    })
}

fn next_slice_boundary_dist(hint: CopySliceHint<'_>, rel_off: u32) -> u32 {
    let Some((base, slices)) = hint else {
        return u32::MAX;
    };
    let cur = base.saturating_add(rel_off);
    let mut best = u32::MAX;
    for &(o, s, _) in slices {
        if o > cur {
            best = best.min(o - cur);
        }
        let s_end = o.saturating_add(s);
        if s_end > cur {
            best = best.min(s_end - cur);
        }
    }
    best
}

fn can_same_size_cast(from: TypeId, to: TypeId) -> bool {
    if from == to {
        return true;
    }
    matches!(
        (from, to),
        (TypeId::I64, TypeId::PTR)
            | (TypeId::PTR, TypeId::I64)
            | (TypeId::I32, TypeId::F32)
            | (TypeId::F32, TypeId::I32)
            | (TypeId::I64, TypeId::F64)
            | (TypeId::F64, TypeId::I64)
    ) || (from.is_vec() && to.is_vec() && from.byte_size(8) == to.byte_size(8))
}

fn plan_memcpy_chunks(
    len: u32,
    dst_hint: CopySliceHint<'_>,
    src_hint: CopySliceHint<'_>,
) -> Vec<(u32, u32, TypeId, TypeId)> {
    let mut out = Vec::new();
    let mut off = 0u32;
    while off < len {
        let rem = len - off;
        let dh = find_slice_at(dst_hint, off, rem);
        let sh = find_slice_at(src_hint, off, rem);

        let chosen = if let (Some((dsz, dty)), Some((ssz, sty))) = (dh, sh)
            && dsz == ssz
            && can_same_size_cast(sty, dty)
        {
            Some((dsz, sty, dty))
        } else if let Some((dsz, dty)) = dh
            && !slice_conflicts_range(src_hint, off, dsz)
        {
            Some((dsz, dty, dty))
        } else if let Some((ssz, sty)) = sh
            && !slice_conflicts_range(dst_hint, off, ssz)
        {
            Some((ssz, sty, sty))
        } else {
            None
        };

        if let Some((sz, lty, sty)) = chosen {
            out.push((off, sz, lty, sty));
            off += sz;
            continue;
        }

        let limit = rem
            .min(next_slice_boundary_dist(dst_hint, off))
            .min(next_slice_boundary_dist(src_hint, off));
        // `Opcode::Memcpy` guarantees disjoint source and destination, so a non-power-of-2
        // tail (`rem` in {3, 5, 6, 7}) can use one overlapping tail chunk instead of splitting
        // into 4B/2B/1B subword memory operations that stall store-to-load forwarding.
        if limit == rem && off > 0 {
            if len > 8
                && len <= 64
                && matches!(rem, 3 | 5 | 6 | 7)
                && !slice_conflicts_range(dst_hint, len - 8, 8)
                && !slice_conflicts_range(src_hint, len - 8, 8)
            {
                out.push((len - 8, 8, TypeId::I64, TypeId::I64));
                break;
            }
            if len > 4
                && len < 8
                && rem == 3
                && !slice_conflicts_range(dst_hint, len - 4, 4)
                && !slice_conflicts_range(src_hint, len - 4, 4)
            {
                out.push((len - 4, 4, TypeId::I32, TypeId::I32));
                break;
            }
        }
        let (sz, ty) = if limit >= 8 {
            (8, TypeId::I64)
        } else if limit >= 4 {
            (4, TypeId::I32)
        } else if limit >= 2 {
            (2, TypeId::I16)
        } else {
            (1, TypeId::I8)
        };
        out.push((off, sz, ty, ty));
        off += sz;
    }
    out
}

fn insert_ptr_offset_const_before(
    func: &mut Function,
    before: InstId,
    base: ValueId,
    byte_off: u32,
) -> ValueId {
    let off_v = insert_const_int_before(func, before, TypeId::I64, u128::from(byte_off));
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, TypeId::PTR, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[base.raw(), off_v.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

fn insert_load_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

fn insert_store_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
) {
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn insert_same_size_cast_before(
    func: &mut Function,
    before: InstId,
    src: ValueId,
    from: TypeId,
    to: TypeId,
) -> ValueId {
    let op = match (from, to) {
        (TypeId::I64, TypeId::PTR) => Opcode::IntToPtr,
        (TypeId::PTR, TypeId::I64) => Opcode::PtrToInt,
        _ => Opcode::Bitcast,
    };
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, to, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[src.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

// ---------------------------------------------------------------------------
// Step A1: Fold loads from constant-initialized small NoEscape slots (up to 32 bytes)
// (e.g. `[0i8; 16]` written by 16 byte stores and loaded as `V128_I8` in `vcgtzq_s8`, or
// `array::IntoIter<Kind, 6>` where `[+16..22]` is written once in `bb2` and loaded across
// dominated unrolled blocks while `[+0..8]` is updated per block).
// ---------------------------------------------------------------------------

const MAX_CONST_SLOT_BYTES: usize = 64;

fn fold_const_init_slot_loads(
    func: &mut Function,
    ptr_bytes: u32,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let mut disqualified = base_dq.to_vec();

    let num_slots = func.slots.len();
    // Map qualifying slots (`<= 64B` and not base-disqualified) to a compact dense index so
    // per-byte writer tracking stays O(qualifying_slots) instead of allocating 64*num_slots.
    let mut slot_to_cand = vec![u32::MAX; num_slots];
    let mut cand_slots: Vec<usize> = Vec::new();
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || slot.size as usize > MAX_CONST_SLOT_BYTES {
            disqualified[s_idx] = true;
        } else if !disqualified[s_idx] {
            slot_to_cand[s_idx] = cand_slots.len() as u32;
            cand_slots.push(s_idx);
        }
    }
    if cand_slots.is_empty() {
        return false;
    }

    let num_cands = cand_slots.len();
    let mut byte_write_bb: Vec<[Option<BlockId>; MAX_CONST_SLOT_BYTES]> =
        vec![[None; MAX_CONST_SLOT_BYTES]; num_cands];
    let mut byte_multi_write: Vec<u64> = vec![0; num_cands];
    let mut cand_write_blocks: Vec<FxHashSet<BlockId>> = vec![FxHashSet::default(); num_cands];
    let mut cand_load_blocks: Vec<FxHashSet<BlockId>> = vec![FxHashSet::default(); num_cands];
    let mut slot_has_load = vec![false; num_slots];

    let record_write = |c: usize,
                        bb: BlockId,
                        slot_size: usize,
                        off_opt: Option<(usize, usize)>,
                        byte_write_bb: &mut [[Option<BlockId>; MAX_CONST_SLOT_BYTES]],
                        byte_multi_write: &mut [u64],
                        cand_write_blocks: &mut [FxHashSet<BlockId>]| {
        cand_write_blocks[c].insert(bb);
        if let Some((off, len)) = off_opt
            && len > 0
            && off.saturating_add(len) <= slot_size
        {
            for (k, slot_bb) in byte_write_bb[c]
                .iter_mut()
                .enumerate()
                .take(off + len)
                .skip(off)
            {
                if let Some(prev) = *slot_bb {
                    if prev != bb {
                        byte_multi_write[c] |= 1u64 << k;
                    }
                } else {
                    *slot_bb = Some(bb);
                }
            }
        } else {
            byte_multi_write[c] = u64::MAX;
        }
    };

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if ops.len() >= 2 => {
                if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[s] = true;
                    } else if slot_to_cand[s] != u32::MAX {
                        cand_load_blocks[slot_to_cand[s] as usize].insert(bb);
                    }
                    slot_has_load[s] = true;
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&vinfo) = ptr_map.get(&val) {
                    disqualified[vinfo.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[s] = true;
                    } else if slot_to_cand[s] != u32::MAX {
                        let c = slot_to_cand[s] as usize;
                        let sz = func
                            .value_type(val)
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .unwrap_or(0) as usize;
                        let off_opt = usize::try_from(info.offset).ok().map(|off| (off, sz));
                        record_write(
                            c,
                            bb,
                            func.slots[s].size as usize,
                            off_opt,
                            &mut byte_write_bb,
                            &mut byte_multi_write,
                            &mut cand_write_blocks,
                        );
                    }
                }
            }
            Opcode::Memset if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let fill = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                if let Some(&vinfo) = ptr_map.get(&fill) {
                    disqualified[vinfo.slot.index()] = true;
                }
                if let Some(&vinfo) = ptr_map.get(&len) {
                    disqualified[vinfo.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[s] = true;
                    } else if slot_to_cand[s] != u32::MAX {
                        let c = slot_to_cand[s] as usize;
                        let off_opt = const_int_of(func, len)
                            .and_then(|(len_bits, _)| {
                                Some((
                                    usize::try_from(info.offset).ok()?,
                                    usize::try_from(len_bits).ok()?,
                                ))
                            });
                        record_write(
                            c,
                            bb,
                            func.slots[s].size as usize,
                            off_opt,
                            &mut byte_write_bb,
                            &mut byte_multi_write,
                            &mut cand_write_blocks,
                        );
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        disqualified[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    // Group qualifying `(slot, write_block)` pairs by block so each write block is scanned once.
    // A write block `wb` is included if it either (a) also loads the slot (intra-block folding)
    // or (b) is the unique writer of at least one byte of a slot loaded in another block.
    let mut slots_by_block: FxHashMap<BlockId, Vec<usize>> = FxHashMap::default();
    let mut has_other_block_load: Vec<bool> = vec![false; num_cands];
    for (c, &s_idx) in cand_slots.iter().enumerate() {
        if disqualified[s_idx] || !slot_has_load[s_idx] || cand_write_blocks[c].is_empty() {
            continue;
        }
        let slot_size = func.slots[s_idx].size as usize;
        let mut wbs: FxHashSet<BlockId> = FxHashSet::default();
        for &wb in &cand_write_blocks[c] {
            if cand_load_blocks[c].contains(&wb) {
                wbs.insert(wb);
            }
        }
        for (k, &wb_opt) in byte_write_bb[c][..slot_size].iter().enumerate() {
            if (byte_multi_write[c] & (1u64 << k)) == 0
                && let Some(wb) = wb_opt
                && cand_load_blocks[c].iter().any(|&lb| lb != wb)
            {
                wbs.insert(wb);
                has_other_block_load[c] = true;
            }
        }
        for wb in wbs {
            slots_by_block.entry(wb).or_default().push(s_idx);
        }
    }
    if slots_by_block.is_empty() {
        return false;
    }

    let mut bbs: Vec<BlockId> = slots_by_block.keys().copied().collect();
    bbs.sort_unstable();

    let mut slot_to_local = vec![u32::MAX; num_slots];
    let mut replacements: Vec<(InstId, ValueId, TypeId, Vec<u8>)> = Vec::new();
    let mut folded_loads: FxHashSet<InstId> = FxHashSet::default();
    let mut multi_end_bytes: Vec<(usize, BlockId, [Option<u8>; MAX_CONST_SLOT_BYTES])> = Vec::new();

    for bb in bbs {
        let block_slots = &slots_by_block[&bb];
        let mut slot_bytes: Vec<[Option<u8>; MAX_CONST_SLOT_BYTES]> =
            vec![[None; MAX_CONST_SLOT_BYTES]; block_slots.len()];
        for (local_i, &s_idx) in block_slots.iter().enumerate() {
            slot_to_local[s_idx] = local_i as u32;
        }

        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if let Some(&s_raw) = ops.first() {
                        let s_idx = s_raw as usize;
                        if s_idx < num_slots {
                            let local_i = slot_to_local[s_idx];
                            if local_i != u32::MAX {
                                slot_bytes[local_i as usize] = [None; MAX_CONST_SLOT_BYTES];
                            }
                        }
                    }
                }
                Opcode::Memset if ops.len() >= 4 => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        let s_idx = info.slot.index();
                        let local_i = slot_to_local[s_idx];
                        if local_i != u32::MAX {
                            let slot_size = func.slots[s_idx].size as usize;
                            let bytes = &mut slot_bytes[local_i as usize];
                            if let (Some((fill_bits, _)), Some((len_bits, _))) = (
                                const_int_of(func, ValueId::new(ops[1])),
                                const_int_of(func, ValueId::new(ops[2])),
                            ) && let (Ok(off), Ok(len)) =
                                (usize::try_from(info.offset), usize::try_from(len_bits))
                                && off.saturating_add(len) <= slot_size
                            {
                                let fill = (fill_bits & 0xFF) as u8;
                                for b in &mut bytes[off..off + len] {
                                    *b = Some(fill);
                                }
                            } else {
                                *bytes = [None; MAX_CONST_SLOT_BYTES];
                            }
                        }
                    }
                }
                Opcode::Store if ops.len() >= 3 => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        let s_idx = info.slot.index();
                        let local_i = slot_to_local[s_idx];
                        if local_i != u32::MAX {
                            let slot_size = func.slots[s_idx].size as usize;
                            let bytes = &mut slot_bytes[local_i as usize];
                            let val = ValueId::new(ops[1]);
                            let sz = func
                                .value_type(val)
                                .and_then(|t| t.byte_size(ptr_bytes))
                                .unwrap_or(0) as usize;
                            if let Ok(off) = usize::try_from(info.offset)
                                && sz > 0
                                && off.saturating_add(sz) <= slot_size
                            {
                                if let Some((bits, _)) = const_int_of(func, val) {
                                    let le = bits.to_le_bytes();
                                    for i in 0..sz {
                                        bytes[off + i] = Some(le[i]);
                                    }
                                } else if let Some(vmeta) = func.value_meta(val)
                                    && !vmeta.flags.contains(ValueFlags::IS_PARAM)
                                    && let Some(vinst) = func.insts.get(vmeta.def as usize)
                                {
                                    match vinst.op {
                                        Opcode::ConstZero => {
                                            for b in &mut bytes[off..off + sz] {
                                                *b = Some(0);
                                            }
                                        }
                                        Opcode::ConstVec => {
                                            if let Some(ConstData::Vec { bytes: vb, len }) =
                                                func.aux_consts.get(vinst.ops_start as usize)
                                                && usize::from(*len) == sz
                                            {
                                                for i in 0..sz {
                                                    bytes[off + i] = Some(vb[i]);
                                                }
                                            } else {
                                                for b in &mut bytes[off..off + sz] {
                                                    *b = None;
                                                }
                                            }
                                        }
                                        _ => {
                                            for b in &mut bytes[off..off + sz] {
                                                *b = None;
                                            }
                                        }
                                    }
                                } else {
                                    for b in &mut bytes[off..off + sz] {
                                        *b = None;
                                    }
                                }
                            } else {
                                *bytes = [None; MAX_CONST_SLOT_BYTES];
                            }
                        }
                    }
                }
                Opcode::Load if ops.len() >= 2 => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        let s_idx = info.slot.index();
                        let local_i = slot_to_local[s_idx];
                        if local_i != u32::MAX {
                            let slot_size = func.slots[s_idx].size as usize;
                            let bytes = &slot_bytes[local_i as usize];
                            if inst.result.is_valid()
                                && let Some(res_ty) = func.value_type(inst.result)
                                && let Some(sz) = res_ty.byte_size(ptr_bytes)
                                && let Ok(off) = usize::try_from(info.offset)
                                && off.saturating_add(sz as usize) <= slot_size
                            {
                                let sz_u = sz as usize;
                                let can_materialize = res_ty.is_int()
                                    || (res_ty.is_vec()
                                        && sz_u == 16
                                        && res_ty.vec_info().is_some_and(|(w, _, _)| {
                                            w == wz_ir::VecWidth::V128
                                        }));
                                if can_materialize
                                    && bytes[off..off + sz_u].iter().all(Option::is_some)
                                    && folded_loads.insert(iid)
                                {
                                    let data: Vec<u8> = bytes[off..off + sz_u]
                                        .iter()
                                        .map(|b| b.unwrap())
                                        .collect();
                                    replacements.push((iid, inst.result, res_ty, data));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        for (local_i, &s_idx) in block_slots.iter().enumerate() {
            let c = slot_to_cand[s_idx] as usize;
            if has_other_block_load[c] {
                let slot_size = func.slots[s_idx].size as usize;
                let mut exported = slot_bytes[local_i];
                let mut any_some = false;
                for k in 0..slot_size {
                    if (byte_multi_write[c] & (1u64 << k)) != 0 || byte_write_bb[c][k] != Some(bb) {
                        exported[k] = None;
                    } else if exported[k].is_some() {
                        any_some = true;
                    }
                }
                if any_some {
                    multi_end_bytes.push((s_idx, bb, exported));
                }
            }
            slot_to_local[s_idx] = u32::MAX;
        }
    }

    // Cross-block folding for bytes whose sole writer across the entire function is `wb`,
    // folding constant loads in blocks strictly dominated by `wb` that cannot be reached
    // from any outside `LifetimeStart`/`LifetimeEnd` without re-executing `wb`.
    if !multi_end_bytes.is_empty() {
        let multi_slot_set: FxHashSet<usize> = multi_end_bytes.iter().map(|&(s, _, _)| s).collect();
        let mut lt_blocks_by_slot: FxHashMap<usize, Vec<BlockId>> = FxHashMap::default();
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                let ops = func.inst_raw_operands(&inst);
                if let Some(&s_raw) = ops.first() {
                    let s_idx = s_raw as usize;
                    if multi_slot_set.contains(&s_idx) {
                        let bb = func.inst_links[iid.index()].block;
                        lt_blocks_by_slot.entry(s_idx).or_default().push(bb);
                    }
                }
            }
        }

        let mut safe_loads: Vec<(usize, [Option<u8>; MAX_CONST_SLOT_BYTES], Vec<BlockId>)> =
            Vec::new();
        {
            let (cfg, dom) = analyses.cfg_and_dom(func);
            for (s_idx, wb, init_bytes) in multi_end_bytes {
                let c = slot_to_cand[s_idx] as usize;
                let mut valid: Vec<BlockId> = cand_load_blocks[c]
                    .iter()
                    .copied()
                    .filter(|&lb| lb != wb && dom.dominates(wb, lb))
                    .collect();
                if valid.is_empty() {
                    continue;
                }
                valid.sort_unstable();
                let surviving = if let Some(lt_bbs) = lt_blocks_by_slot.get(&s_idx) {
                    let mut killed_entry: FxHashSet<BlockId> = FxHashSet::default();
                    let mut stack: Vec<BlockId> = Vec::new();
                    for &lt_bb in lt_bbs {
                        if lt_bb == wb {
                            continue;
                        }
                        for &succ in cfg.succs(lt_bb) {
                            if succ != wb && killed_entry.insert(succ) {
                                stack.push(succ);
                            }
                        }
                    }
                    while let Some(cur) = stack.pop() {
                        for &succ in cfg.succs(cur) {
                            if succ != wb && killed_entry.insert(succ) {
                                stack.push(succ);
                            }
                        }
                    }
                    valid
                        .into_iter()
                        .filter(|lb| !killed_entry.contains(lb))
                        .collect::<Vec<_>>()
                } else {
                    valid
                };
                if !surviving.is_empty() {
                    safe_loads.push((s_idx, init_bytes, surviving));
                }
            }
        }

        for (s_idx, init_bytes, load_bbs) in safe_loads {
            let slot_size = func.slots[s_idx].size as usize;
            for lb in load_bbs {
                for iid in func.block_insts(lb) {
                    let inst = func.insts[iid.index()];
                    let ops = func.inst_raw_operands(&inst);
                    match inst.op {
                        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                            if ops.first().copied() == Some(s_idx as u32) {
                                break;
                            }
                        }
                        Opcode::Load if ops.len() >= 2 => {
                            if let Some(&info) = ptr_map.get(&ValueId::new(ops[0]))
                                && info.slot.index() == s_idx
                                && inst.result.is_valid()
                                && let Some(res_ty) = func.value_type(inst.result)
                                && let Some(sz) = res_ty.byte_size(ptr_bytes)
                                && let Ok(off) = usize::try_from(info.offset)
                                && off.saturating_add(sz as usize) <= slot_size
                            {
                                let sz_u = sz as usize;
                                let can_materialize = res_ty.is_int()
                                    || (res_ty.is_vec()
                                        && sz_u == 16
                                        && res_ty.vec_info().is_some_and(|(w, _, _)| {
                                            w == wz_ir::VecWidth::V128
                                        }));
                                if can_materialize
                                    && init_bytes[off..off + sz_u].iter().all(Option::is_some)
                                    && folded_loads.insert(iid)
                                {
                                    let data: Vec<u8> = init_bytes[off..off + sz_u]
                                        .iter()
                                        .map(|b| b.unwrap())
                                        .collect();
                                    replacements.push((iid, inst.result, res_ty, data));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if replacements.is_empty() {
        return false;
    }

    let mut value_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_loads: Vec<InstId> = Vec::with_capacity(replacements.len());
    for (iid, old_val, ty, data) in replacements {
        let new_val = if data.iter().all(|&b| b == 0) {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, ty, ValueFlags::NONE);
            func.insert_inst_before(
                iid,
                Inst {
                    op: Opcode::ConstZero,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
            );
            v
        } else if ty.is_vec() {
            let mut buf = [0u8; 64];
            buf[..data.len()].copy_from_slice(&data);
            let const_idx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Vec {
                bytes: buf,
                len: data.len() as u8,
            });
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, ty, ValueFlags::NONE);
            func.insert_inst_before(
                iid,
                Inst {
                    op: Opcode::ConstVec,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start: const_idx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            v
        } else {
            let mut le = [0u8; 16];
            le[..data.len()].copy_from_slice(&data);
            insert_const_int_before(func, iid, ty, u128::from_le_bytes(le))
        };
        value_map.insert(old_val, new_val);
        dead_loads.push(iid);
    }

    batch_unlink_insts_clean(func, &dead_loads);
    // Rewrite every use of replaced Load results across the function (preserving all
    // non-ValueId operands such as CleanupRet/CatchRet BlockIds and VecMaskedLoad/Store align).
    batch_replace_uses(func, &value_map);

    true
}

// ---------------------------------------------------------------------------
// Step A: Scalar Replacement of Aggregates (SROA)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct SlotAccess {
    inst_id: InstId,
    offset: u32,
    size: u32,
    align: u32,
    ty: TypeId,
    is_load: bool,
}

#[derive(Copy, Clone, Debug)]
struct WordPartition {
    off: u32,
    size: u32,
    max_align: u32,
    has_overlap: bool,
}

fn word_int_ty(bytes: u32) -> Option<TypeId> {
    match bytes {
        1 => Some(TypeId::I8),
        2 => Some(TypeId::I16),
        4 => Some(TypeId::I32),
        8 => Some(TypeId::I64),
        _ => None,
    }
}

fn is_overlapping_scalar_ty(ty: TypeId, ptr_bytes: u32) -> bool {
    matches!(
        ty,
        TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64
    ) || (ty == TypeId::PTR && ptr_bytes == 8)
}

/// Partitions overlapping `(offset, size)` slices into disjoint word-sized partitions
/// (`<= 8` bytes each, power-of-two size) suitable for little-endian bitfield SROA.
fn partition_overlapping_slices(
    func: &Function,
    slices: &[(u32, u32, u32)],
    accesses: &[SlotAccess],
    slot_size: u32,
    ptr_bytes: u32,
) -> Option<Vec<WordPartition>> {
    if slices.is_empty() {
        return None;
    }
    let mut parts: Vec<WordPartition> = Vec::new();
    let mut i = 0usize;
    while i < slices.len() {
        let start = slices[i].0;
        let mut end = start.saturating_add(slices[i].1);
        let mut max_align = slices[i].2;
        let mut count = 1usize;
        i += 1;
        while i < slices.len() && slices[i].0 < end {
            end = end.max(slices[i].0.saturating_add(slices[i].1));
            max_align = max_align.max(slices[i].2);
            count += 1;
            i += 1;
        }
        let span = end - start;
        if count == 1 {
            parts.push(WordPartition {
                off: start,
                size: span,
                max_align,
                has_overlap: false,
            });
        } else {
            if span == 0 || span > 8 {
                return None;
            }
            let p_size = span.next_power_of_two();
            if start.saturating_add(p_size) > slot_size {
                return None;
            }
            // Ensure rounding up to `p_size` does not bleed into the next slice.
            if i < slices.len() && start.saturating_add(p_size) > slices[i].0 {
                return None;
            }
            parts.push(WordPartition {
                off: start,
                size: p_size,
                max_align,
                has_overlap: true,
            });
        }
    }
    // Verify every access inside an overlapping partition has a supported scalar type
    // and that partial-word stores do not write `ConstPoison` (which would poison the whole word).
    for acc in accesses {
        let part = parts
            .iter()
            .find(|p| acc.offset >= p.off && acc.offset.saturating_add(acc.size) <= p.off.saturating_add(p.size))?;
        if part.has_overlap {
            if !is_overlapping_scalar_ty(acc.ty, ptr_bytes) {
                return None;
            }
            if !acc.is_load && acc.size < part.size {
                let inst = &func.insts[acc.inst_id.index()];
                let raw_val = ValueId::new(func.inst_raw_operands(inst)[1]);
                let is_poison = func.value_meta(raw_val).is_some_and(|m| {
                    !m.flags.contains(ValueFlags::IS_PARAM)
                        && func.insts.get(m.def as usize).map(|i| i.op) == Some(Opcode::ConstPoison)
                });
                if is_poison {
                    return None;
                }
            }
        }
    }
    Some(parts)
}

fn insert_unary_op_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    src: ValueId,
    dst_ty: TypeId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let val = func.alloc_value(next_id, dst_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[src.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

fn insert_binop_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    lhs: ValueId,
    rhs: ValueId,
    ty: TypeId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let val = func.alloc_value(next_id, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

fn cast_scalar_to_int_before(
    func: &mut Function,
    before: InstId,
    val: ValueId,
    ty: TypeId,
    int_ty: TypeId,
) -> ValueId {
    if ty == int_ty {
        return val;
    }
    match ty {
        TypeId::PTR => insert_unary_op_before(func, before, Opcode::PtrToInt, val, int_ty),
        TypeId::F32 | TypeId::F64 => {
            insert_unary_op_before(func, before, Opcode::Bitcast, val, int_ty)
        }
        _ => val,
    }
}

fn cast_int_to_scalar_before(
    func: &mut Function,
    before: InstId,
    val: ValueId,
    int_ty: TypeId,
    dst_ty: TypeId,
) -> ValueId {
    if int_ty == dst_ty {
        return val;
    }
    match dst_ty {
        TypeId::PTR => insert_unary_op_before(func, before, Opcode::IntToPtr, val, dst_ty),
        TypeId::F32 | TypeId::F64 => {
            insert_unary_op_before(func, before, Opcode::Bitcast, val, dst_ty)
        }
        _ => val,
    }
}

// ---------------------------------------------------------------------------
// Step A2: Same-block store -> sub-word load forwarding on NoEscape slots
// (e.g. `Store(slot, I64)` -> `Load(slot+0, I32)` + `Load(slot+4, I32)` even
// when full SROA rejects the slot due to wider/overlapping accesses elsewhere)
// ---------------------------------------------------------------------------

fn forward_same_block_slot_subloads(
    func: &mut Function,
    ptr_bytes: u32,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    let mut subload_dq = base_dq.to_vec();
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 {
            subload_dq[s_idx] = true;
        }
    }

    let mut slot_has_int_load = vec![false; num_slots];
    let mut slot_has_int_store = vec![false; num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if ops.len() >= 2 => {
                if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        subload_dq[s] = true;
                    } else if matches!(
                        func.value_type(inst.result),
                        Some(TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
                    ) {
                        slot_has_int_load[s] = true;
                    }
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&vinfo) = ptr_map.get(&val) {
                    subload_dq[vinfo.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        subload_dq[s] = true;
                    } else if matches!(
                        func.value_type(val),
                        Some(TypeId::I16 | TypeId::I32 | TypeId::I64)
                    ) {
                        slot_has_int_store[s] = true;
                    }
                }
            }
            Opcode::Memset if ops.len() >= 4 => {
                if let Some(&vinfo) = ptr_map.get(&ValueId::new(ops[1])) {
                    subload_dq[vinfo.slot.index()] = true;
                }
                if let Some(&vinfo) = ptr_map.get(&ValueId::new(ops[2])) {
                    subload_dq[vinfo.slot.index()] = true;
                }
                if inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&dinfo) = ptr_map.get(&ValueId::new(ops[0]))
                {
                    subload_dq[dinfo.slot.index()] = true;
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                if let Some(&vinfo) = ptr_map.get(&ValueId::new(ops[2])) {
                    subload_dq[vinfo.slot.index()] = true;
                }
                if inst.flags.contains(InstFlags::VOLATILE) {
                    if let Some(&dinfo) = ptr_map.get(&ValueId::new(ops[0])) {
                        subload_dq[dinfo.slot.index()] = true;
                    }
                    if let Some(&sinfo) = ptr_map.get(&ValueId::new(ops[1])) {
                        subload_dq[sinfo.slot.index()] = true;
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        subload_dq[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    let any_candidate = (0..num_slots)
        .any(|s| !subload_dq[s] && slot_has_int_load[s] && slot_has_int_store[s]);
    if !any_candidate {
        return false;
    }

    // `(store_off, store_sz, val, val_ty)` per slot for the current basic block.
    let mut active: FxHashMap<SlotId, Vec<(i128, u32, ValueId, TypeId)>> = FxHashMap::default();
    let mut forwards: Vec<(InstId, ValueId, ValueId, TypeId, TypeId, u32)> = Vec::new();

    for bi in 0..func.blocks.len() {
        active.clear();
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if let Some(&slot_raw) = ops.first() {
                        active.remove(&SlotId::new(slot_raw));
                    }
                }
                Opcode::Memset | Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                    if let Some(&dinfo) = ptr_map.get(&ValueId::new(ops[0])) {
                        active.remove(&dinfo.slot);
                    }
                }
                Opcode::Store if ops.len() >= 3 => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        let s = info.slot.index();
                        if subload_dq[s] || !slot_has_int_load[s] {
                            continue;
                        }
                        let val = ValueId::new(ops[1]);
                        let Some(val_ty) = func.value_type(val) else {
                            active.remove(&info.slot);
                            continue;
                        };
                        let Some(s_sz) = val_ty.byte_size(ptr_bytes) else {
                            active.remove(&info.slot);
                            continue;
                        };
                        if info.offset < 0 {
                            active.remove(&info.slot);
                            continue;
                        }
                        let Some(s_end) = info.offset.checked_add(i128::from(s_sz)) else {
                            active.remove(&info.slot);
                            continue;
                        };
                        let entries = active.entry(info.slot).or_default();
                        entries.retain(|&(e_off, e_sz, _, _)| {
                            let e_end = e_off.saturating_add(i128::from(e_sz));
                            e_end <= info.offset || s_end <= e_off
                        });
                        let is_undef_or_poison = func.value_meta(val).is_some_and(|m| {
                            !m.flags.contains(ValueFlags::IS_PARAM)
                                && matches!(
                                    func.insts.get(m.def as usize).map(|i| i.op),
                                    Some(Opcode::ConstUndef | Opcode::ConstPoison)
                                )
                        });
                        if !is_undef_or_poison
                            && matches!(val_ty, TypeId::I16 | TypeId::I32 | TypeId::I64)
                        {
                            entries.push((info.offset, s_sz, val, val_ty));
                        }
                    }
                }
                Opcode::Load if ops.len() >= 2 && inst.result.is_valid() => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        let s = info.slot.index();
                        if subload_dq[s] || !slot_has_int_store[s] {
                            continue;
                        }
                        let Some(l_ty) = func.value_type(inst.result) else {
                            continue;
                        };
                        if !matches!(l_ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
                            continue;
                        }
                        let Some(l_sz) = l_ty.byte_size(ptr_bytes) else {
                            continue;
                        };
                        if info.offset < 0 {
                            continue;
                        }
                        let Some(l_end) = info.offset.checked_add(i128::from(l_sz)) else {
                            continue;
                        };
                        if let Some(entries) = active.get(&info.slot)
                            && let Some(&(s_off, _, s_val, s_ty)) =
                                entries.iter().find(|&&(s_off, s_sz, _, _)| {
                                    s_sz >= l_sz
                                        && s_off <= info.offset
                                        && l_end <= s_off.saturating_add(i128::from(s_sz))
                                })
                        {
                            let shift_bits = ((info.offset - s_off) * 8) as u32;
                            forwards.push((iid, inst.result, s_val, s_ty, l_ty, shift_bits));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if forwards.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_loads: Vec<InstId> = Vec::with_capacity(forwards.len());
    for (iid, old_res, raw_src, src_ty, dst_ty, shift_bits) in forwards {
        let src_val = resolve_value(&replacements, raw_src);
        let shifted = if shift_bits > 0 {
            let sh_c = insert_const_int_before(func, iid, src_ty, u128::from(shift_bits));
            insert_binop_before(func, iid, Opcode::LShr, src_val, sh_c, src_ty)
        } else {
            src_val
        };
        let final_val = if dst_ty != src_ty {
            insert_unary_op_before(func, iid, Opcode::Trunc, shifted, dst_ty)
        } else {
            shifted
        };
        replacements.insert(old_res, final_val);
        dead_loads.push(iid);
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_loads);

    // If forwarding eliminated every read from a non-escaping, non-volatile slot,
    // immediately unlink its now-dead trap-free stores too.
    let mut slot_still_read = vec![false; num_slots];
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load if ops.len() >= 2 => {
                    if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                        slot_still_read[info.slot.index()] = true;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                    if let Some(&sinfo) = ptr_map.get(&ValueId::new(ops[1])) {
                        slot_still_read[sinfo.slot.index()] = true;
                    }
                }
                _ => {}
            }
        }
    }
    let mut dead_stores: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 3 {
                continue;
            }
            if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                let s = info.slot.index();
                if subload_dq[s] || !slot_has_int_load[s] || slot_still_read[s] {
                    continue;
                }
                let slot_meta = &func.slots[s];
                let Some(s_sz) = func
                    .value_type(ValueId::new(ops[1]))
                    .and_then(|t| t.byte_size(ptr_bytes))
                else {
                    continue;
                };
                let align = ops[2].max(1);
                if info.offset >= 0
                    && info
                        .offset
                        .checked_add(i128::from(s_sz))
                        .is_some_and(|end| end <= i128::from(slot_meta.size))
                    && align <= slot_meta.align.max(1)
                    && info.offset % i128::from(align) == 0
                {
                    dead_stores.push(iid);
                }
            }
        }
    }
    if !dead_stores.is_empty() {
        batch_unlink_insts_clean(func, &dead_stores);
    }
    true
}

fn insert_icmp_before(
    func: &mut Function,
    before: InstId,
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let val = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: pred as u16,
        },
    );
    val
}

fn insert_select_before(
    func: &mut Function,
    before: InstId,
    cond: ValueId,
    t_val: ValueId,
    f_val: ValueId,
    ty: TypeId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let val = func.alloc_value(next_id, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), t_val.raw(), f_val.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Select,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

/// Returns `true` if `sv` computes `x + 1` (either `Add(x, 1)` or unsigned
/// `ExtractResult(AddOverflow(x, 1), 0)`) for some `x` in `base_vals`.
fn is_step_one_of_vals(func: &Function, sv: ValueId, base_vals: &FxHashSet<ValueId>) -> bool {
    let Some(m) = func.value_meta(sv) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(si) = func.insts.get(m.def as usize) else {
        return false;
    };
    let check_pair = |ops: &[u32]| -> bool {
        ops.len() >= 2
            && ((base_vals.contains(&ValueId::new(ops[0]))
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1))
                || (base_vals.contains(&ValueId::new(ops[1]))
                    && const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c == 1)))
    };
    match si.op {
        Opcode::Add => check_pair(func.inst_raw_operands(si)),
        Opcode::ExtractResult if si.aux == 0 => {
            let Some(&pair_raw) = func.inst_raw_operands(si).first() else {
                return false;
            };
            let pair = ValueId::new(pair_raw);
            let Some(pm) = func.value_meta(pair) else {
                return false;
            };
            if pm.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let Some(pi) = func.insts.get(pm.def as usize) else {
                return false;
            };
            pi.op == Opcode::AddOverflow
                && !pi.flags.contains(InstFlags::SIGNED)
                && check_pair(func.inst_raw_operands(pi))
        }
        _ => false,
    }
}

/// Promotes read-only dynamically indexed loads from small (`<= 64B`) `NoEscape` stack slots
/// whose element index is provably bounded to `0..N` (`2 <= N <= 4`, e.g. `[a, b][idx]`,
/// `IntoIter<[T; 2]>`, `Enumerate<IntoIter<[T; 2]>>`, or `[T; 4]` with a 0..4 loop counter)
/// into constant-offset scalar `Load`s + an `ICmp`/`Select` chain whenever all `N` elements
/// are provably initialized on every path reaching the load. Eliminating the dynamic
/// `PtrOffset` unblocks full `run_sroa` + `run_mem2reg` promotion of the entire aggregate
/// (including `Enumerate::count` and `IntoIter` cursors) into SSA registers.
fn promote_small_dyn_array_loads(
    func: &mut Function,
    ptr_bytes: u32,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    let mut cand_slots: Vec<usize> = Vec::new();
    for (s, &is_dq) in base_dq.iter().enumerate().take(num_slots) {
        if is_dq
            && escapes.get(s).copied() == Some(EscapeKind::NoEscape)
            && func.slots[s].size > 0
            && func.slots[s].size <= 64
        {
            cand_slots.push(s);
        }
    }
    if cand_slots.is_empty() {
        return false;
    }

    let mut is_cand = vec![false; num_slots];
    for &s in &cand_slots {
        is_cand[s] = true;
    }

    // Trace exact constant-offset pointers and single-step dynamic pointers for candidate slots.
    let mut const_ptrs: FxHashMap<ValueId, (usize, i128)> = FxHashMap::default();
    // dyn_ptrs[v] = (slot_idx, base_off, idx_val, ptr_offset_iid)
    let mut dyn_ptrs: FxHashMap<ValueId, (usize, i128, ValueId, InstId)> = FxHashMap::default();
    let mut dq = vec![false; num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && let Some(&sraw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(sraw).index();
            if s < num_slots && is_cand[s] {
                const_ptrs.insert(inst.result, (s, 0));
            }
        }
    }
    if const_ptrs.is_empty() {
        return false;
    }
    for _ in 0..4 {
        let mut progressed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            if const_ptrs.contains_key(&inst.result) || dyn_ptrs.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let base = ValueId::new(ops[0]);
            let off_v = ValueId::new(ops[1]);
            if let Some(&(s, boff)) = const_ptrs.get(&base) {
                if let Some((c, w)) = const_int_of(func, off_v) {
                    if let Some(total) = boff.checked_add(sign_extend_bits(c, w)) {
                        const_ptrs.insert(inst.result, (s, total));
                        progressed = true;
                    } else {
                        dq[s] = true;
                    }
                } else {
                    dyn_ptrs.insert(inst.result, (s, boff, off_v, iid));
                    progressed = true;
                }
            } else if let Some(&(s, _, _, _)) = dyn_ptrs.get(&base) {
                dq[s] = true;
            }
        }
        if !progressed {
            break;
        }
    }
    if dyn_ptrs.is_empty() {
        return false;
    }

    #[derive(Copy, Clone)]
    struct DynLoadSite {
        load_iid: InstId,
        boff: u32,
        elem_ty: TypeId,
        elem_sz: u32,
        load_align: u32,
        idx_v: ValueId,
        po_iid: InstId,
    }

    // `(iid, off, size, is_load, val_if_store)`
    type ConstAccEntry = (InstId, u32, u32, bool, Option<ValueId>);
    let mut const_acc: FxHashMap<usize, Vec<ConstAccEntry>> = FxHashMap::default();
    // Constant-range `Memset` writes `(off, len)` (with `len > 0`) on candidate slots.
    let mut slot_memsets: FxHashMap<usize, Vec<(u32, u32)>> = FxHashMap::default();
    let mut dyn_loads: FxHashMap<usize, Vec<DynLoadSite>> = FxHashMap::default();
    let mut slot_has_non_entry_lifetime = vec![false; num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset => {}
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&sraw) = ops.first() {
                    let s = SlotId::new(sraw).index();
                    if s < num_slots
                        && is_cand[s]
                        && func.inst_links[iid.index()].block != BlockId::new(0)
                    {
                        slot_has_non_entry_lifetime[s] = true;
                    }
                }
            }
            Opcode::Load if ops.len() >= 2 && inst.result.is_valid() => {
                let ptr = ValueId::new(ops[0]);
                if let Some(&(s, off)) = const_ptrs.get(&ptr) {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(sz) = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(ptr_bytes))
                    else {
                        dq[s] = true;
                        continue;
                    };
                    if off < 0 || off + i128::from(sz) > i128::from(func.slots[s].size) {
                        dq[s] = true;
                        continue;
                    }
                    const_acc
                        .entry(s)
                        .or_default()
                        .push((iid, off as u32, sz, true, None));
                } else if let Some(&(s, boff, idx_v, po_iid)) = dyn_ptrs.get(&ptr) {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || boff < 0
                        || boff >= i128::from(func.slots[s].size)
                    {
                        dq[s] = true;
                        continue;
                    }
                    let Some(elem_ty) = func.value_type(inst.result) else {
                        dq[s] = true;
                        continue;
                    };
                    if !matches!(
                        elem_ty,
                        TypeId::I8
                            | TypeId::I16
                            | TypeId::I32
                            | TypeId::I64
                            | TypeId::F32
                            | TypeId::F64
                            | TypeId::PTR
                    ) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(elem_sz) = elem_ty.byte_size(ptr_bytes) else {
                        dq[s] = true;
                        continue;
                    };
                    if !matches!(elem_sz, 1 | 2 | 4 | 8) {
                        dq[s] = true;
                        continue;
                    }
                    dyn_loads.entry(s).or_default().push(DynLoadSite {
                        load_iid: iid,
                        boff: boff as u32,
                        elem_ty,
                        elem_sz,
                        load_align: ops[1].max(1),
                        idx_v,
                        po_iid,
                    });
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&(s, _)) = const_ptrs.get(&val) {
                    dq[s] = true;
                }
                if let Some(&(s, _, _, _)) = dyn_ptrs.get(&val) {
                    dq[s] = true;
                }
                if let Some(&(s, off)) = const_ptrs.get(&ptr) {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes)) else {
                        dq[s] = true;
                        continue;
                    };
                    if off < 0 || off + i128::from(sz) > i128::from(func.slots[s].size) {
                        dq[s] = true;
                        continue;
                    }
                    const_acc
                        .entry(s)
                        .or_default()
                        .push((iid, off as u32, sz, false, Some(val)));
                } else if let Some(&(s, _, _, _)) = dyn_ptrs.get(&ptr) {
                    dq[s] = true;
                }
            }
            Opcode::Memset if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let fill = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                for v in [fill, len] {
                    if let Some(&(s, _)) = const_ptrs.get(&v) {
                        dq[s] = true;
                    }
                    if let Some(&(s, _, _, _)) = dyn_ptrs.get(&v) {
                        dq[s] = true;
                    }
                }
                if let Some(&(s, off)) = const_ptrs.get(&dst) {
                    let slot_sz = i128::from(func.slots[s].size);
                    if inst.flags.contains(InstFlags::VOLATILE) || const_int_of(func, fill).is_none()
                    {
                        dq[s] = true;
                    } else if let Some((lb, _)) = const_int_of(func, len)
                        && let Ok(l) = u32::try_from(lb)
                        && off >= 0
                        && off + i128::from(l) <= slot_sz
                    {
                        if l > 0 {
                            slot_memsets.entry(s).or_default().push((off as u32, l));
                        }
                    } else {
                        dq[s] = true;
                    }
                } else if let Some(&(s, _, _, _)) = dyn_ptrs.get(&dst) {
                    dq[s] = true;
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |u| {
                    if let Some(&(s, _)) = const_ptrs.get(&u) {
                        dq[s] = true;
                    }
                    if let Some(&(s, _, _, _)) = dyn_ptrs.get(&u) {
                        dq[s] = true;
                    }
                });
            }
        }
    }

    let eligible_slots: Vec<usize> = cand_slots
        .iter()
        .copied()
        .filter(|&s| !dq[s] && dyn_loads.get(&s).is_some_and(|v| !v.is_empty()))
        .collect();
    if eligible_slots.is_empty() {
        return false;
    }

    // Build `SlotPtrInfo` map for constant pointers on eligible slots so we can query
    // `slot_bytes_dom_init_mask` / `slot_bytes_cfg_init_mask`.
    let mut const_ptr_map: FxHashMap<ValueId, SlotPtrInfo> = FxHashMap::default();
    for (&v, &(s, off)) in &const_ptrs {
        if !dq[s] {
            const_ptr_map.insert(
                v,
                SlotPtrInfo {
                    slot: SlotId::from_usize(s),
                    offset: off,
                },
            );
        }
    }

    struct PlannedDynLoad {
        slot: SlotId,
        site: DynLoadSite,
        raw_idx: ValueId,
        raw_idx_ty: TypeId,
        bound_n: u32,
    }

    let mut planned: Vec<PlannedDynLoad> = Vec::new();
    {
        let (cfg_info, dom) = analyses.cfg_and_dom(func);
        let mut loop_forest: Option<crate::analysis::LoopForest> = None;

        for &s in &eligible_slots {
            let dloads = &dyn_loads[&s];
            let caccs = const_acc.get(&s).map(Vec::as_slice).unwrap_or(&[]);
            let smemsets = slot_memsets.get(&s).map(Vec::as_slice).unwrap_or(&[]);
            let slot_size = func.slots[s].size;
            let slot_id = SlotId::from_usize(s);
            let memsets_overlap = |start: u32, len: u32| -> bool {
                let end = start.saturating_add(len);
                smemsets
                    .iter()
                    .any(|&(mo, ml)| ml > 0 && mo < end && mo.saturating_add(ml) > start)
            };

            let mut slot_plan: Vec<PlannedDynLoad> = Vec::with_capacity(dloads.len());
            let mut slot_ok = true;

            for &site in dloads {
                let tail_avail = slot_size.saturating_sub(site.boff);
                let max_elems_fit = tail_avail / site.elem_sz;
                if max_elems_fit < 2 {
                    slot_ok = false;
                    break;
                }

                // Peel `Shl(raw_idx, log2(elem_sz))` or `Mul(raw_idx, elem_sz)` when `elem_sz > 1`.
                let raw_idx = if site.elem_sz == 1 {
                    site.idx_v
                } else if let Some(im) = func.value_meta(site.idx_v)
                    && !im.flags.contains(ValueFlags::IS_PARAM)
                    && let Some(ii) = func.insts.get(im.def as usize)
                {
                    let iops = func.inst_raw_operands(ii);
                    match ii.op {
                        Opcode::Shl
                            if iops.len() >= 2
                                && const_int_of(func, ValueId::new(iops[1])).is_some_and(
                                    |(sh, _)| sh == u128::from(site.elem_sz.trailing_zeros()),
                                ) =>
                        {
                            ValueId::new(iops[0])
                        }
                        Opcode::Mul if iops.len() >= 2 => {
                            if const_int_of(func, ValueId::new(iops[1]))
                                .is_some_and(|(m, _)| m == u128::from(site.elem_sz))
                            {
                                ValueId::new(iops[0])
                            } else if const_int_of(func, ValueId::new(iops[0]))
                                .is_some_and(|(m, _)| m == u128::from(site.elem_sz))
                            {
                                ValueId::new(iops[1])
                            } else {
                                slot_ok = false;
                                break;
                            }
                        }
                        _ => {
                            slot_ok = false;
                            break;
                        }
                    }
                } else {
                    slot_ok = false;
                    break;
                };

                let Some(raw_idx_ty) = func.value_type(raw_idx) else {
                    slot_ok = false;
                    break;
                };
                if !raw_idx_ty.is_int() {
                    slot_ok = false;
                    break;
                }

                let resolve_const_bound = |v: ValueId| -> Option<u128> {
                    if let Some((c, _)) = const_int_of(func, v) {
                        return Some(c);
                    }
                    let vm = func.value_meta(v)?;
                    if vm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let v_iid = InstId::new(vm.def);
                    let &(_, bo, bsz, _, _) =
                        caccs.iter().find(|&&(ci, _, _, is_ld, _)| ci == v_iid && is_ld)?;
                    if bsz != 8 || memsets_overlap(bo, 8) {
                        return None;
                    }
                    let mut only_c: Option<u128> = None;
                    for &(_, o, sz, is_ld, sval) in caccs {
                        if is_ld || o >= bo.saturating_add(8) || o.saturating_add(sz) <= bo {
                            continue;
                        }
                        if o != bo || sz != 8 {
                            return None;
                        }
                        let (c, _) = const_int_of(func, sval?)?;
                        if only_c.is_some_and(|prev| prev != c) {
                            return None;
                        }
                        only_c = Some(c);
                    }
                    only_c
                };

                let is_loop_exit_monotonic_zero_step_one =
                    |idx: ValueId,
                     arr_end: u32,
                     pb: BlockId,
                     cur_bb: BlockId,
                     eq_target: BlockId,
                     lf: &crate::analysis::LoopForest|
                     -> bool {
                        let Some(rm) = func.value_meta(idx) else {
                            return false;
                        };
                        if rm.flags.contains(ValueFlags::IS_PARAM) {
                            return false;
                        }
                        let r_iid = InstId::new(rm.def);
                        let r_inst = func.insts[r_iid.index()];
                        let r_bb = func.inst_links[r_iid.index()].block;
                        if r_bb.is_invalid() || pb == cur_bb {
                            return false;
                        }
                        if r_inst.op == Opcode::Phi {
                            let Some(lid) = lf.block_loop.get(r_bb.index()).copied().flatten()
                            else {
                                return false;
                            };
                            let lp = lf.get(lid);
                            if lp.header != r_bb || lp.latches.len() != 1 {
                                return false;
                            }
                            let latch = lp.latches[0];
                            // The `idx == bc` branch target must strictly exit the loop AND the
                            // `idx != bc` branch must dominate the latch so execution can never
                            // increment past `bc` (e.g. via a non-exit `if i != 2` or `continue`).
                            if !lp.blocks.contains(&pb)
                                || lp.blocks.contains(&eq_target)
                                || !dom.dominates(cur_bb, latch)
                            {
                                return false;
                            }
                            let incs = func.phi_incomings(&r_inst);
                            if incs.len() != 2 {
                                return false;
                            }
                            let mut self_set = FxHashSet::default();
                            self_set.insert(idx);
                            let ((p0, v0), (p1, v1)) = (incs[0], incs[1]);
                            return (!lp.blocks.contains(&p0)
                                && p1 == latch
                                && const_int_of(func, v0).is_some_and(|(c, _)| c == 0)
                                && is_step_one_of_vals(func, v1, &self_set))
                                || (!lp.blocks.contains(&p1)
                                    && p0 == latch
                                    && const_int_of(func, v1).is_some_and(|(c, _)| c == 0)
                                    && is_step_one_of_vals(func, v0, &self_set));
                        }
                        let Some(&(_, f_off, f_sz, true, _)) =
                            caccs.iter().find(|&&(ci, _, _, is_ld, _)| ci == r_iid && is_ld)
                        else {
                            return false;
                        };
                        if f_sz != 8
                            || (f_off < arr_end && f_off.saturating_add(8) > site.boff)
                            || memsets_overlap(f_off, 8)
                        {
                            return false;
                        }
                        // Find an enclosing natural loop `L` containing both the counter load
                        // (`r_bb`) and the guard (`pb`) that `eq_target` strictly exits.
                        let mut found_lid = None;
                        let mut walk = lf.block_loop.get(pb.index()).copied().flatten();
                        while let Some(lid) = walk {
                            let lp = lf.get(lid);
                            if !lp.blocks.contains(&eq_target) && lp.blocks.contains(&r_bb) {
                                found_lid = Some(lid);
                                break;
                            }
                            walk = lp.parent;
                        }
                        let Some(lid) = found_lid else {
                            return false;
                        };
                        let mut f_init_zero = false;
                        let mut step_store: Option<(InstId, ValueId)> = None;
                        for &(st_iid, o, sz, is_ld, sval) in caccs {
                            if is_ld || o >= f_off.saturating_add(8) || o.saturating_add(sz) <= f_off
                            {
                                continue;
                            }
                            if o != f_off || sz != 8 {
                                return false;
                            }
                            let Some(sv) = sval else {
                                return false;
                            };
                            if const_int_of(func, sv).is_some_and(|(c, _)| c == 0) {
                                f_init_zero = true;
                                continue;
                            }
                            // Allow at most ONE `+1` store to the counter field so no path can
                            // step twice and skip over `bc`.
                            if step_store.is_some() {
                                return false;
                            }
                            step_store = Some((st_iid, sv));
                        }
                        if !f_init_zero {
                            return false;
                        }
                        // Ensure the counter field is initialized (necessarily to 0 on first entry)
                        // along all paths reaching the load `r_iid`.
                        let f_init_mask = if slot_has_non_entry_lifetime[s] {
                            slot_bytes_cfg_init_mask(
                                func,
                                cfg_info,
                                &const_ptr_map,
                                slot_id,
                                f_off,
                                8,
                                r_iid,
                                ptr_bytes,
                            )
                        } else {
                            let dm = slot_bytes_dom_init_mask(
                                func,
                                dom,
                                &const_ptr_map,
                                slot_id,
                                f_off,
                                8,
                                r_iid,
                                ptr_bytes,
                            );
                            if (dm & 0xFF) == 0xFF {
                                dm
                            } else {
                                slot_bytes_cfg_init_mask(
                                    func,
                                    cfg_info,
                                    &const_ptr_map,
                                    slot_id,
                                    f_off,
                                    8,
                                    r_iid,
                                    ptr_bytes,
                                )
                            }
                        };
                        if (f_init_mask & 0xFF) != 0xFF {
                            return false;
                        }
                        if let Some((step_iid, sv)) = step_store {
                            let step_bb = func.inst_links[step_iid.index()].block;
                            // The single `+1` store must execute strictly inside `L` (not inside a
                            // nested child loop) and ONLY on the `idx != bc` path (`cur_bb` dominates
                            // `step_bb`). Combined with `eq_target` exiting `L`, this maintains the
                            // global invariant `slot[f_off] <= bc`.
                            if step_bb.is_invalid()
                                || lf.block_loop.get(step_bb.index()).copied().flatten()
                                    != Some(lid)
                                || !dom.dominates(cur_bb, step_bb)
                            {
                                return false;
                            }
                            let mut valid_bases = FxHashSet::default();
                            valid_bases.insert(idx);
                            for &(ci, o, sz, is_ld, _) in caccs {
                                if is_ld
                                    && o == f_off
                                    && sz == 8
                                    && func.inst_links[ci.index()].block == step_bb
                                    && func
                                        .block_insts(step_bb)
                                        .take_while(|&x| x != step_iid)
                                        .any(|x| x == ci)
                                {
                                    valid_bases.insert(func.insts[ci.index()].result);
                                }
                            }
                            if !is_step_one_of_vals(func, sv, &valid_bases) {
                                return false;
                            }
                        }
                        true
                    };

                // Prove `raw_idx < bound_n` with `2 <= bound_n <= 4` and `bound_n <= max_elems_fit`.
                let mut bound_n: Option<u32> = None;

                // 1. Direct `value_ranges` metadata.
                if let Some(&(_, r)) = func.value_ranges.iter().find(|&&(rv, _)| rv == raw_idx)
                    && r.hi < 4
                {
                    let n = ((r.hi as u32) + 1).max(2);
                    if n <= max_elems_fit {
                        bound_n = Some(n);
                    }
                }

                // 2. Structural bitmask / `ZExt(i1)` / constant `Select`.
                if bound_n.is_none()
                    && let Some(rm) = func.value_meta(raw_idx)
                    && !rm.flags.contains(ValueFlags::IS_PARAM)
                    && let Some(ri) = func.insts.get(rm.def as usize)
                {
                    let rops = func.inst_raw_operands(ri);
                    match ri.op {
                        Opcode::ZExt if !rops.is_empty() => {
                            if func.value_type(ValueId::new(rops[0])) == Some(TypeId::I1) {
                                bound_n = Some(2);
                            }
                        }
                        Opcode::And if rops.len() >= 2 => {
                            let c = const_int_of(func, ValueId::new(rops[1]))
                                .or_else(|| const_int_of(func, ValueId::new(rops[0])));
                            if let Some((mask_c, _)) = c
                                && (1..=3).contains(&mask_c)
                            {
                                let n = (mask_c as u32 + 1).max(2);
                                if n <= max_elems_fit {
                                    bound_n = Some(n);
                                }
                            }
                        }
                        Opcode::Select if rops.len() >= 3 => {
                            if let (Some((c1, _)), Some((c2, _))) = (
                                const_int_of(func, ValueId::new(rops[1])),
                                const_int_of(func, ValueId::new(rops[2])),
                            ) && c1 < 4
                                && c2 < 4
                            {
                                let n = ((c1.max(c2) as u32) + 1).max(2);
                                if n <= max_elems_fit {
                                    bound_n = Some(n);
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // 3. Dominating branch guard along `dom.idom` chain (via unique-predecessor branch edges).
                if bound_n.is_none() {
                    let load_bb = func.inst_links[site.load_iid.index()].block;
                    if load_bb.is_valid() {
                        let mut cur = load_bb;
                        for _ in 0..8 {
                            let preds = cfg_info.preds(cur);
                            if preds.len() == 1 {
                                let pb = preds[0];
                                let p_last = func.blocks[pb.index()].last_inst;
                                if p_last.is_valid()
                                    && func.insts[p_last.index()].op == Opcode::Branch
                                {
                                    let pops = func.inst_raw_operands(&func.insts[p_last.index()]);
                                    if pops.len() >= 3 {
                                        let cond_v = ValueId::new(pops[0]);
                                        let pt = BlockId::new(pops[1]);
                                        let pf = BlockId::new(pops[2]);
                                        let taken_true = if pt == cur && pf != cur {
                                            Some(true)
                                        } else if pf == cur && pt != cur {
                                            Some(false)
                                        } else {
                                            None
                                        };
                                        if let Some(is_true) = taken_true
                                            && let Some(cm) = func.value_meta(cond_v)
                                            && !cm.flags.contains(ValueFlags::IS_PARAM)
                                            && let Some(ci) = func.insts.get(cm.def as usize)
                                            && ci.op == Opcode::ICmp
                                            && let Some(cpred) = ICmpPred::from_u16(ci.aux)
                                        {
                                            let cops = func.inst_raw_operands(ci);
                                            if cops.len() >= 2 {
                                                let (cl, cr) =
                                                    (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                                let other = if cl == raw_idx {
                                                    Some((cr, cpred))
                                                } else if cr == raw_idx {
                                                    let sw = match cpred {
                                                        ICmpPred::Eq => Some(ICmpPred::Eq),
                                                        ICmpPred::Ne => Some(ICmpPred::Ne),
                                                        ICmpPred::Ult => Some(ICmpPred::Ugt),
                                                        ICmpPred::Ule => Some(ICmpPred::Uge),
                                                        ICmpPred::Ugt => Some(ICmpPred::Ult),
                                                        ICmpPred::Uge => Some(ICmpPred::Ule),
                                                        _ => None,
                                                    };
                                                    sw.map(|p| (cl, p))
                                                } else {
                                                    None
                                                };
                                                if let Some((bval, pred)) = other
                                                    && let Some(bc) = resolve_const_bound(bval)
                                                {
                                                    let cand_n = match (pred, is_true) {
                                                        (ICmpPred::Ult, true)
                                                        | (ICmpPred::Uge, false)
                                                            if (2..=4).contains(&bc) =>
                                                        {
                                                            Some(bc as u32)
                                                        }
                                                        (ICmpPred::Ule, true)
                                                        | (ICmpPred::Ugt, false)
                                                            if (1..=3).contains(&bc) =>
                                                        {
                                                            Some((bc as u32) + 1)
                                                        }
                                                        (ICmpPred::Ne, true)
                                                        | (ICmpPred::Eq, false)
                                                            if (2..=4).contains(&bc)
                                                                && (bc as u32) <= max_elems_fit =>
                                                        {
                                                            let eq_target =
                                                                if is_true { pf } else { pt };
                                                            let lf = loop_forest.get_or_insert_with(
                                                                || {
                                                                    crate::analysis::LoopForest::compute(
                                                                        func, cfg_info, dom,
                                                                    )
                                                                },
                                                            );
                                                            if is_loop_exit_monotonic_zero_step_one(
                                                                raw_idx,
                                                                site.boff
                                                                    + (bc as u32) * site.elem_sz,
                                                                pb,
                                                                cur,
                                                                eq_target,
                                                                lf,
                                                            ) {
                                                                Some(bc as u32)
                                                            } else {
                                                                None
                                                            }
                                                        }
                                                        _ => None,
                                                    };
                                                    if let Some(n) = cand_n
                                                        && n <= max_elems_fit
                                                    {
                                                        bound_n = Some(n);
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if cur == BlockId::new(0) {
                                break;
                            }
                            let Some(idom) = dom.idom(cur) else {
                                break;
                            };
                            if idom.is_invalid() || idom == cur {
                                break;
                            }
                            cur = idom;
                        }
                    }
                }

                let Some(n) = bound_n else {
                    slot_ok = false;
                    break;
                };
                // Code-size / profitability gate: keep emitted select chains tight.
                let max_sites = match n {
                    2 => 4,
                    3 => 2,
                    4 => 1,
                    _ => 0,
                };
                if dloads.len() > max_sites {
                    slot_ok = false;
                    break;
                }

                // Soundness: every byte of `[boff .. boff + n * elem_sz)` must be provably
                // initialized along all paths to `load_iid` so speculative scalar loads
                // cannot trap on uninitialized stack memory.
                let arr_len = n * site.elem_sz;
                let need_mask: u128 = if arr_len >= 128 {
                    u128::MAX
                } else {
                    (1u128 << arr_len) - 1
                };
                let init_mask = if slot_has_non_entry_lifetime[s] {
                    slot_bytes_cfg_init_mask(
                        func,
                        cfg_info,
                        &const_ptr_map,
                        slot_id,
                        site.boff,
                        arr_len,
                        site.load_iid,
                        ptr_bytes,
                    )
                } else {
                    let dom_m = slot_bytes_dom_init_mask(
                        func,
                        dom,
                        &const_ptr_map,
                        slot_id,
                        site.boff,
                        arr_len,
                        site.load_iid,
                        ptr_bytes,
                    );
                    if (dom_m & need_mask) == need_mask {
                        dom_m
                    } else {
                        slot_bytes_cfg_init_mask(
                            func,
                            cfg_info,
                            &const_ptr_map,
                            slot_id,
                            site.boff,
                            arr_len,
                            site.load_iid,
                            ptr_bytes,
                        )
                    }
                };
                if (init_mask & need_mask) != need_mask {
                    slot_ok = false;
                    break;
                }

                slot_plan.push(PlannedDynLoad {
                    slot: slot_id,
                    site,
                    raw_idx,
                    raw_idx_ty,
                    bound_n: n,
                });
            }

            if slot_ok && !slot_plan.is_empty() {
                planned.extend(slot_plan);
            }
        }
    }

    if planned.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_loads: Vec<InstId> = Vec::with_capacity(planned.len());
    let mut candidate_po_iids: FxHashSet<InstId> = FxHashSet::default();

    for pl in planned {
        let load_iid = pl.site.load_iid;
        let old_res = func.insts[load_iid.index()].result;
        let slot_align = func.slots[pl.slot.index()].align.max(1);
        let mut elem_vals: Vec<ValueId> = Vec::with_capacity(pl.bound_n as usize);
        for k in 0..pl.bound_n {
            let elem_off = pl.site.boff + k * pl.site.elem_sz;
            let base_p = insert_addr_of_slot_before(func, load_iid, pl.slot);
            let elem_p = if elem_off == 0 {
                base_p
            } else {
                insert_ptr_offset_const_before(func, load_iid, base_p, elem_off)
            };
            let off_align = if elem_off == 0 {
                slot_align
            } else {
                1u32 << elem_off.trailing_zeros().min(4)
            };
            let align = pl.site.load_align.min(slot_align).min(off_align).max(1);
            let v_k = insert_load_before(func, load_iid, elem_p, pl.site.elem_ty, align);
            elem_vals.push(v_k);
        }

        let mut acc = *elem_vals.last().unwrap();
        for k in (0..pl.bound_n - 1).rev() {
            let c_k = insert_const_int_before(func, load_iid, pl.raw_idx_ty, u128::from(k));
            let cmp_k = insert_icmp_before(func, load_iid, ICmpPred::Eq, pl.raw_idx, c_k);
            acc = insert_select_before(
                func,
                load_iid,
                cmp_k,
                elem_vals[k as usize],
                acc,
                pl.site.elem_ty,
            );
        }

        replacements.insert(old_res, acc);
        dead_loads.push(load_iid);
        candidate_po_iids.insert(pl.site.po_iid);
    }

    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_loads);

    // Unlink any now-unused dynamic `PtrOffset` instructions so `trace_slot_pointers`
    // immediately un-disqualifies the slot for `run_sroa` + `run_mem2reg` in this pass.
    let mut po_vals: FxHashSet<ValueId> = FxHashSet::default();
    for &po_iid in &candidate_po_iids {
        let r = func.insts[po_iid.index()].result;
        if r.is_valid() {
            po_vals.insert(r);
        }
    }
    let mut still_used: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |u| {
                if po_vals.contains(&u) {
                    still_used.insert(u);
                }
            });
        }
    }
    let dead_pos: Vec<InstId> = candidate_po_iids
        .into_iter()
        .filter(|&po_iid| !still_used.contains(&func.insts[po_iid.index()].result))
        .collect();
    if !dead_pos.is_empty() {
        batch_unlink_insts_clean(func, &dead_pos);
    }

    true
}

/// Splits a `NoEscape` aggregate slot whose prefix `[0..split_off)` is accessed only at
/// constant offsets while its tail `[split_off..size)` has a read-only dynamically indexed
/// array (specifically Rust's `std::array::IntoIter<T, N>` layout: `{ start: usize, end: usize,
/// data: [T; N] }`). Separating the scalar prefix from the small array tail lets `run_sroa` +
/// `run_mem2reg` promote `start`/`end` to SSA registers and lets `fold_const_small_stack_byte_luts`
/// / `TinyConstLoopUnrollPass` eliminate the stack array and unroll the loop.
fn split_const_prefix_before_dyn_tail(
    func: &mut Function,
    ptr_bytes: u32,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    let mut cand_slots: Vec<usize> = Vec::new();
    for (s, &is_dq) in base_dq.iter().enumerate().take(num_slots) {
        if is_dq
            && escapes.get(s).copied() == Some(EscapeKind::NoEscape)
            && (17..=64).contains(&func.slots[s].size)
        {
            cand_slots.push(s);
        }
    }
    if cand_slots.is_empty() {
        return false;
    }

    let mut is_cand = vec![false; num_slots];
    for &s in &cand_slots {
        is_cand[s] = true;
    }

    // Track exact constant-offset pointers and single-step dynamic pointers for candidate slots.
    let mut const_ptrs: FxHashMap<ValueId, (usize, i128)> = FxHashMap::default();
    // dyn_ptrs[v] = (slot_idx, base_off, idx_val, ptr_offset_iid)
    let mut dyn_ptrs: FxHashMap<ValueId, (usize, i128, ValueId, InstId)> = FxHashMap::default();
    let mut dq = vec![false; num_slots];

    // Seed AddrOfSlot and propagate constant/dynamic PtrOffsets in a fixed-point pass.
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && let Some(&sraw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(sraw).index();
            if s < num_slots && is_cand[s] {
                const_ptrs.insert(inst.result, (s, 0));
            }
        }
    }
    if const_ptrs.is_empty() {
        return false;
    }
    for _ in 0..4 {
        let mut progressed = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            if const_ptrs.contains_key(&inst.result) || dyn_ptrs.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let base = ValueId::new(ops[0]);
            let off_v = ValueId::new(ops[1]);
            if let Some(&(s, boff)) = const_ptrs.get(&base) {
                if let Some((c, _)) = const_int_of(func, off_v) {
                    const_ptrs.insert(inst.result, (s, boff + (c as i64 as i128)));
                    progressed = true;
                } else {
                    dyn_ptrs.insert(inst.result, (s, boff, off_v, iid));
                    progressed = true;
                }
            } else if let Some(&(s, _, _, _)) = dyn_ptrs.get(&base) {
                // Chained dynamic pointer arithmetic disqualifies the slot.
                dq[s] = true;
            }
        }
        if !progressed {
            break;
        }
    }

    // Collect all constant-offset accesses and validate every use of `const_ptrs` and `dyn_ptrs`.
    // `(iid, off, size, is_load, val_if_store)`
    type ConstSlotAccess = (InstId, u32, u32, bool, Option<ValueId>);
    let mut const_acc: FxHashMap<usize, Vec<ConstSlotAccess>> = FxHashMap::default();
    // `(dyn_load_iid, base_off, elem_size, idx_val)`
    let mut dyn_loads: FxHashMap<usize, Vec<(InstId, u32, u32, ValueId)>> = FxHashMap::default();
    let mut dyn_ptr_insts: FxHashMap<usize, Vec<(InstId, u32)>> = FxHashMap::default();
    let mut lifetime_insts: FxHashMap<usize, Vec<InstId>> = FxHashMap::default();

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset => {}
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&sraw) = ops.first() {
                    let s = SlotId::new(sraw).index();
                    if s < num_slots && is_cand[s] {
                        lifetime_insts.entry(s).or_default().push(iid);
                    }
                }
            }
            Opcode::Load if ops.len() >= 2 && inst.result.is_valid() => {
                let ptr = ValueId::new(ops[0]);
                if let Some(&(s, off)) = const_ptrs.get(&ptr) {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(sz) = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(ptr_bytes))
                    else {
                        dq[s] = true;
                        continue;
                    };
                    if off < 0 || off + i128::from(sz) > i128::from(func.slots[s].size) {
                        dq[s] = true;
                        continue;
                    }
                    const_acc
                        .entry(s)
                        .or_default()
                        .push((iid, off as u32, sz, true, None));
                } else if let Some(&(s, boff, idx_v, po_iid)) = dyn_ptrs.get(&ptr) {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || boff <= 0
                        || boff >= i128::from(func.slots[s].size)
                    {
                        dq[s] = true;
                        continue;
                    }
                    let Some(sz) = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(ptr_bytes))
                    else {
                        dq[s] = true;
                        continue;
                    };
                    dyn_loads
                        .entry(s)
                        .or_default()
                        .push((iid, boff as u32, sz, idx_v));
                    dyn_ptr_insts
                        .entry(s)
                        .or_default()
                        .push((po_iid, boff as u32));
                }
            }
            Opcode::Store if ops.len() >= 3 => {
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&(s, _)) = const_ptrs.get(&val) {
                    dq[s] = true;
                }
                if let Some(&(s, _, _, _)) = dyn_ptrs.get(&val) {
                    dq[s] = true;
                }
                if let Some(&(s, _)) = const_ptrs.get(&ptr) {
                    let (_, off) = const_ptrs[&ptr];
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        dq[s] = true;
                        continue;
                    }
                    let Some(sz) = func.value_type(val).and_then(|t| t.byte_size(ptr_bytes)) else {
                        dq[s] = true;
                        continue;
                    };
                    if off < 0 || off + i128::from(sz) > i128::from(func.slots[s].size) {
                        dq[s] = true;
                        continue;
                    }
                    const_acc
                        .entry(s)
                        .or_default()
                        .push((iid, off as u32, sz, false, Some(val)));
                } else if let Some(&(s, _, _, _)) = dyn_ptrs.get(&ptr) {
                    // Dynamic store disqualifies (read-only tail required).
                    dq[s] = true;
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |u| {
                    if let Some(&(s, _)) = const_ptrs.get(&u) {
                        dq[s] = true;
                    }
                    if let Some(&(s, _, _, _)) = dyn_ptrs.get(&u) {
                        dq[s] = true;
                    }
                });
            }
        }
    }

    let mut changed = false;
    for &s in &cand_slots {
        if dq[s] {
            continue;
        }
        let Some(dloads) = dyn_loads.get(&s) else {
            continue;
        };
        if dloads.is_empty() {
            continue;
        }
        let Some(caccs) = const_acc.get(&s) else {
            continue;
        };
        let slot_size = func.slots[s].size;
        let split_off = dloads.iter().map(|&(_, boff, _, _)| boff).min().unwrap();
        if split_off == 0 || split_off >= slot_size {
            continue;
        }
        // Require at least one prefix access, and zero accesses straddling `split_off`.
        let mut has_prefix = false;
        let mut straddles = false;
        for &(_, off, sz, _, _) in caccs {
            let end = off.saturating_add(sz);
            if end <= split_off {
                has_prefix = true;
            } else if off < split_off {
                straddles = true;
                break;
            }
        }
        if !has_prefix || straddles {
            continue;
        }

        // Verify every dynamic byte index is provably in `[0, slot_size - boff - elem_sz]`:
        // either via `value_ranges`, or `IntoIter`'s `alive.start` monotonic `0 / +1` counter
        // loaded from a scalar prefix field guarded against a constant bound `<= max_elems`.
        let mut all_idx_bounded = true;
        for &(load_iid, boff, elem_sz, idx_v) in dloads {
            let tail_avail = u128::from(slot_size - boff);
            if tail_avail < u128::from(elem_sz) {
                all_idx_bounded = false;
                break;
            }
            let max_elems = tail_avail / u128::from(elem_sz);
            // Peel optional `Shl(raw_idx, log2(elem_sz))` when `elem_sz` is power of 2 > 1.
            let raw_idx = if elem_sz == 1 {
                idx_v
            } else if elem_sz.is_power_of_two()
                && let Some(im) = func.value_meta(idx_v)
                && !im.flags.contains(ValueFlags::IS_PARAM)
                && let Some(ii) = func.insts.get(im.def as usize)
                && ii.op == Opcode::Shl
            {
                let iops = func.inst_raw_operands(ii);
                if iops.len() >= 2
                    && const_int_of(func, ValueId::new(iops[1]))
                        .is_some_and(|(sh, _)| sh == u128::from(elem_sz.trailing_zeros()))
                {
                    ValueId::new(iops[0])
                } else {
                    all_idx_bounded = false;
                    break;
                }
            } else {
                all_idx_bounded = false;
                break;
            };

            // Fast check: `value_ranges` directly proves `raw_idx < max_elems`.
            if func
                .value_ranges
                .iter()
                .any(|&(rv, r)| rv == raw_idx && r.hi < max_elems)
            {
                continue;
            }

            // `IntoIter` check: `raw_idx` is loaded from a prefix `i64` field `f_off`
            // whose stores are exclusively `0` or `Add(load_of_f_off, 1)`, and `load_iid`'s
            // block (or its single predecessor) is guarded by `raw_idx != N` / `raw_idx < N`
            // with `N <= max_elems` (either constant or loaded from a constant-stored prefix field).
            let Some(rm) = func.value_meta(raw_idx) else {
                all_idx_bounded = false;
                break;
            };
            if rm.flags.contains(ValueFlags::IS_PARAM) {
                all_idx_bounded = false;
                break;
            }
            let r_iid = InstId::new(rm.def);
            let Some(&(_, f_off, f_sz, true, _)) =
                caccs.iter().find(|&&(ci, _, _, is_ld, _)| ci == r_iid && is_ld)
            else {
                all_idx_bounded = false;
                break;
            };
            if f_off.saturating_add(f_sz) > split_off || f_sz != 8 {
                all_idx_bounded = false;
                break;
            }
            // Check every store to `f_off` (or overlapping `f_off..f_off+8`).
            let f_loads: FxHashSet<ValueId> = caccs
                .iter()
                .filter(|&&(_, o, sz, is_ld, _)| is_ld && o == f_off && sz == 8)
                .map(|&(ci, _, _, _, _)| func.insts[ci.index()].result)
                .collect();
            let mut f_init_zero = false;
            let mut f_stores_ok = true;
            for &(_, o, sz, is_ld, sval) in caccs {
                if is_ld || o >= f_off + 8 || o + sz <= f_off {
                    continue;
                }
                if o != f_off || sz != 8 {
                    f_stores_ok = false;
                    break;
                }
                let Some(sv) = sval else {
                    f_stores_ok = false;
                    break;
                };
                if const_int_of(func, sv).is_some_and(|(c, _)| c == 0) {
                    f_init_zero = true;
                    continue;
                }
                let is_inc = func
                    .value_meta(sv)
                    .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                    .and_then(|m| func.insts.get(m.def as usize))
                    .is_some_and(|si| {
                        si.op == Opcode::Add && {
                            let sops = func.inst_raw_operands(si);
                            sops.len() >= 2
                                && ((f_loads.contains(&ValueId::new(sops[0]))
                                    && const_int_of(func, ValueId::new(sops[1]))
                                        .is_some_and(|(c, _)| c == 1))
                                    || (f_loads.contains(&ValueId::new(sops[1]))
                                        && const_int_of(func, ValueId::new(sops[0]))
                                            .is_some_and(|(c, _)| c == 1)))
                        }
                    });
                if !is_inc {
                    f_stores_ok = false;
                    break;
                }
            }
            if !f_init_zero || !f_stores_ok {
                all_idx_bounded = false;
                break;
            }

            // Helper: resolves a constant upper bound directly or from a single-const-store prefix field.
            let resolve_const_bound = |v: ValueId| -> Option<u128> {
                if let Some((c, _)) = const_int_of(func, v) {
                    return Some(c);
                }
                let vm = func.value_meta(v)?;
                if vm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let v_iid = InstId::new(vm.def);
                let &(_, bo, bsz, _, _) =
                    caccs.iter().find(|&&(ci, _, _, is_ld, _)| ci == v_iid && is_ld)?;
                if bo.saturating_add(bsz) > split_off || bsz != 8 {
                    return None;
                }
                let mut only_c: Option<u128> = None;
                for &(_, o, sz, is_ld, sval) in caccs {
                    if is_ld || o >= bo + 8 || o + sz <= bo {
                        continue;
                    }
                    if o != bo || sz != 8 {
                        return None;
                    }
                    let (c, _) = const_int_of(func, sval?)?;
                    if only_c.is_some_and(|prev| prev != c) {
                        return None;
                    }
                    only_c = Some(c);
                }
                only_c
            };

            // Verify `load_iid`'s block has a single predecessor branching on `raw_idx < bound` / `raw_idx != bound`.
            let load_bb = func.inst_links[load_iid.index()].block;
            let mut guarded = false;
            if load_bb.is_valid() {
                let mut preds = Vec::new();
                for pbi in 0..func.blocks.len() {
                    let pb = BlockId::from_usize(pbi);
                    let last = func.blocks[pbi].last_inst;
                    if last.is_valid() {
                        let term = func.insts[last.index()];
                        let mut hits = false;
                        func.for_each_terminator_succ(&term, |succ| {
                            if succ == load_bb {
                                hits = true;
                            }
                        });
                        if hits {
                            preds.push(pb);
                        }
                    }
                }
                if preds.len() == 1 {
                    let pb = preds[0];
                    let p_last = func.blocks[pb.index()].last_inst;
                    if p_last.is_valid() && func.insts[p_last.index()].op == Opcode::Branch {
                        let pops = func.inst_raw_operands(&func.insts[p_last.index()]);
                        if pops.len() >= 3 {
                            let cond_v = ValueId::new(pops[0]);
                            let pt = BlockId::new(pops[1]);
                            let pf = BlockId::new(pops[2]);
                            let taken_true = if pt == load_bb && pf != load_bb {
                                Some(true)
                            } else if pf == load_bb && pt != load_bb {
                                Some(false)
                            } else {
                                None
                            };
                            if let Some(is_true) = taken_true
                                && let Some(cm) = func.value_meta(cond_v)
                                && !cm.flags.contains(ValueFlags::IS_PARAM)
                                && let Some(ci) = func.insts.get(cm.def as usize)
                                && ci.op == Opcode::ICmp
                                && let Some(cpred) = ICmpPred::from_u16(ci.aux)
                            {
                                let cops = func.inst_raw_operands(ci);
                                if cops.len() >= 2 {
                                    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                    let other = if cl == raw_idx {
                                        Some((cr, cpred))
                                    } else if cr == raw_idx {
                                        let sw = match cpred {
                                            ICmpPred::Eq => ICmpPred::Eq,
                                            ICmpPred::Ne => ICmpPred::Ne,
                                            ICmpPred::Ult => ICmpPred::Ugt,
                                            ICmpPred::Ule => ICmpPred::Uge,
                                            ICmpPred::Ugt => ICmpPred::Ult,
                                            ICmpPred::Uge => ICmpPred::Ule,
                                            _ => continue,
                                        };
                                        Some((cl, sw))
                                    } else {
                                        None
                                    };
                                    if let Some((bval, pred)) = other
                                        && matches!(
                                            (pred, is_true),
                                            (ICmpPred::Ult | ICmpPred::Ne, true)
                                                | (ICmpPred::Uge | ICmpPred::Eq, false)
                                        )
                                        && resolve_const_bound(bval)
                                            .is_some_and(|bc| bc <= max_elems)
                                    {
                                        guarded = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !guarded {
                all_idx_bounded = false;
                break;
            }
        }
        if !all_idx_bounded {
            continue;
        }

        // Split `s` into `prefix_slot` (`[0..split_off)`) and `tail_slot` (`[split_off..slot_size)`).
        let orig = func.slots[s].clone();
        let prefix_slot = func.create_slot(wz_ir::StackSlot {
            size: split_off,
            align: orig.align,
            addr_taken: false,
            name: None,
        });
        let tail_align = orig.align.min(1u32 << split_off.trailing_zeros().min(4)).max(1);
        let tail_slot = func.create_slot(wz_ir::StackSlot {
            size: slot_size - split_off,
            align: tail_align,
            addr_taken: false,
            name: None,
        });

        // Rewrite all constant-offset accesses on `s`.
        for &(acc_iid, off, _, _, _) in caccs {
            let (target_slot, rel_off) = if off < split_off {
                (prefix_slot, off)
            } else {
                (tail_slot, off - split_off)
            };
            let new_base = insert_addr_of_slot_before(func, acc_iid, target_slot);
            let new_ptr = if rel_off == 0 {
                new_base
            } else {
                let c_off = insert_const_int_before(func, acc_iid, TypeId::I64, u128::from(rel_off));
                insert_binop_before(func, acc_iid, Opcode::PtrOffset, new_base, c_off, TypeId::PTR)
            };
            let (op_start, _) = operand_pool_span(func, &func.insts[acc_iid.index()]);
            func.operand_pool[op_start] = new_ptr.raw();
        }

        // Rewrite dynamic `PtrOffset` base pointers to `tail_slot + (boff - split_off)`.
        if let Some(dpos) = dyn_ptr_insts.get(&s) {
            let mut seen_po = FxHashSet::default();
            for &(po_iid, boff) in dpos {
                if !seen_po.insert(po_iid) {
                    continue;
                }
                let rel_off = boff - split_off;
                let new_base = insert_addr_of_slot_before(func, po_iid, tail_slot);
                let new_ptr = if rel_off == 0 {
                    new_base
                } else {
                    let c_off =
                        insert_const_int_before(func, po_iid, TypeId::I64, u128::from(rel_off));
                    insert_binop_before(func, po_iid, Opcode::PtrOffset, new_base, c_off, TypeId::PTR)
                };
                let (op_start, _) = operand_pool_span(func, &func.insts[po_iid.index()]);
                func.operand_pool[op_start] = new_ptr.raw();
            }
        }

        // Duplicate lifetime markers onto both new slots.
        if let Some(lts) = lifetime_insts.get(&s) {
            for &lt_iid in lts {
                let lt_op = func.insts[lt_iid.index()].op;
                let (s0, l0) = func.push_operands(&[prefix_slot.raw()]);
                func.insert_inst_before(
                    lt_iid,
                    Inst {
                        op: lt_op,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: s0,
                        ops_len: l0,
                        aux: 0,
                    },
                );
                let (s1, l1) = func.push_operands(&[tail_slot.raw()]);
                func.insert_inst_before(
                    lt_iid,
                    Inst {
                        op: lt_op,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: s1,
                        ops_len: l1,
                        aux: 0,
                    },
                );
            }
        }

        changed = true;
    }

    changed
}

fn run_sroa(
    func: &mut Function,
    ptr_bytes: u32,
    is_little_endian: bool,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
    scratch: &mut SroaScratch,
) -> bool {
    let num_slots = func.slots.len();
    scratch.slot_to_dense.clear();
    scratch.slot_to_dense.resize(num_slots, u32::MAX);
    scratch.active_slots.clear();
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if !base_dq[s_idx] && slot.size > 0 {
            let d = scratch.active_slots.len() as u32;
            scratch.slot_to_dense[s_idx] = d;
            scratch.active_slots.push(s_idx);
        }
    }
    let num_active = scratch.active_slots.len();
    if num_active == 0 {
        return false;
    }

    scratch.dq.clear();
    scratch.dq.resize(num_active, false);
    if scratch.sroa_accesses.len() < num_active {
        scratch.sroa_accesses.resize_with(num_active, Vec::new);
        scratch.sroa_addr_insts.resize_with(num_active, Vec::new);
        scratch.sroa_lifetime_insts.resize_with(num_active, Vec::new);
        scratch.sroa_zero_memsets.resize_with(num_active, Vec::new);
    }
    for d in 0..num_active {
        scratch.sroa_accesses[d].clear();
        scratch.sroa_addr_insts[d].clear();
        scratch.sroa_lifetime_insts[d].clear();
        scratch.sroa_zero_memsets[d].clear();
    }

    let slot_to_dense = &scratch.slot_to_dense;
    let disqualified = &mut scratch.dq;
    let slot_accesses = &mut scratch.sroa_accesses;
    let slot_addr_insts = &mut scratch.sroa_addr_insts;
    let slot_lifetime_insts = &mut scratch.sroa_lifetime_insts;
    // `(inst_id, byte_offset, byte_len)` for non-volatile constant-zero Memsets.
    let slot_zero_memsets = &mut scratch.sroa_zero_memsets;

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&slot_raw) = ops.first() {
                    let s = SlotId::new(slot_raw).index();
                    if s < num_slots {
                        let d = slot_to_dense[s];
                        if d != u32::MAX && !disqualified[d as usize] {
                            slot_addr_insts[d as usize].push(iid);
                        }
                    }
                }
            }
            Opcode::PtrOffset => {
                if let Some(&base_raw) = ops.first()
                    && let Some(info) = ptr_map.get(&ValueId::new(base_raw))
                {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        slot_addr_insts[d as usize].push(iid);
                    }
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&slot_raw) = ops.first() {
                    let s = SlotId::new(slot_raw).index();
                    if s < num_slots {
                        let d = slot_to_dense[s];
                        if d != u32::MAX {
                            slot_lifetime_insts[d as usize].push(iid);
                        }
                    }
                }
            }
            Opcode::Load => {
                if ops.len() < 2 {
                    continue;
                }
                let ptr = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[di] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let slot_sz = i128::from(func.slots[s].size);
                    if info.offset < 0 || info.offset + i128::from(sz) > slot_sz {
                        disqualified[di] = true;
                        continue;
                    }
                    slot_accesses[di].push(SlotAccess {
                        inst_id: iid,
                        offset: info.offset as u32,
                        size: sz,
                        align: ops[1],
                        ty,
                        is_load: true,
                    });
                }
            }
            Opcode::Store => {
                if ops.len() < 3 {
                    continue;
                }
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                // If a slot pointer is stored as a value, disqualify it.
                if let Some(&vinfo) = ptr_map.get(&val) {
                    let vd = slot_to_dense[vinfo.slot.index()];
                    if vd != u32::MAX {
                        disqualified[vd as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[di] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(val) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let slot_sz = i128::from(func.slots[s].size);
                    if info.offset < 0 || info.offset + i128::from(sz) > slot_sz {
                        disqualified[di] = true;
                        continue;
                    }
                    slot_accesses[di].push(SlotAccess {
                        inst_id: iid,
                        offset: info.offset as u32,
                        size: sz,
                        align: ops[2],
                        ty,
                        is_load: false,
                    });
                }
            }
            Opcode::Memset => {
                if ops.len() < 4 {
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(&info) = ptr_map.get(&v) {
                            let d = slot_to_dense[info.slot.index()];
                            if d != u32::MAX {
                                disqualified[d as usize] = true;
                            }
                        }
                    });
                    continue;
                }
                let dst = ValueId::new(ops[0]);
                let fill = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&fill) {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        disqualified[d as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&len) {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        disqualified[d as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    let slot_sz = i128::from(func.slots[s].size);
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && const_int_of(func, fill).is_some_and(|(bits, _)| bits == 0)
                        && let Some((len_bits, _)) = const_int_of(func, len)
                        && let Ok(len_u32) = u32::try_from(len_bits)
                        && info.offset >= 0
                        && info.offset + i128::from(len_u32) <= slot_sz
                    {
                        slot_zero_memsets[di].push((iid, info.offset as u32, len_u32));
                    } else {
                        disqualified[di] = true;
                    }
                }
            }
            _ => {
                // Any other instruction touching a traced slot pointer disqualifies that slot
                // (covers Memcpy, Memmove, Atomics, VecMasked*, ICmp, Phi, Select,
                // Bitcast, Calls, etc.).
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        let d = slot_to_dense[info.slot.index()];
                        if d != u32::MAX {
                            disqualified[d as usize] = true;
                        }
                    }
                });
            }
        }
    }

    let mut changed = false;
    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut load_replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for (di, &s_idx) in scratch.active_slots.iter().enumerate() {
        if disqualified[di] || slot_accesses[di].is_empty() {
            continue;
        }

        // Partition accesses by unique `(offset, size)`.
        let mut slices: Vec<(u32, u32, u32)> = Vec::new(); // (offset, size, max_align)
        for acc in &slot_accesses[di] {
            if let Some(entry) = slices
                .iter_mut()
                .find(|(o, sz, _)| *o == acc.offset && *sz == acc.size)
            {
                entry.2 = entry.2.max(acc.align);
            } else {
                slices.push((acc.offset, acc.size, acc.align));
            }
        }
        slices.sort_by_key(|&(off, sz, _)| (off, sz));

        let orig_slot = func.slots[s_idx].clone();

        // Check strict pairwise disjointness; if overlapping and little-endian, attempt
        // word-sized union/tagged-enum partitioning (`<= 8` bytes per partition).
        let mut disjoint = true;
        for pair in slices.windows(2) {
            let (o0, sz0, _) = pair[0];
            let (o1, _, _) = pair[1];
            if o0.saturating_add(sz0) > o1 {
                disjoint = false;
                break;
            }
        }
        let partitions: Vec<WordPartition> = if disjoint {
            slices
                .iter()
                .map(|&(off, size, max_align)| WordPartition {
                    off,
                    size,
                    max_align,
                    has_overlap: false,
                })
                .collect()
        } else if is_little_endian {
            let Some(parts) = partition_overlapping_slices(
                func,
                &slices,
                &slot_accesses[di],
                orig_slot.size,
                ptr_bytes,
            ) else {
                continue;
            };
            parts
        } else {
            continue;
        };

        // Verify every zero-Memset on this slot either completely covers or is completely
        // disjoint from each partition (no partial overlap).
        let memsets_ok = slot_zero_memsets[di].iter().all(|&(_, m_off, m_len)| {
            let m_end = m_off.saturating_add(m_len);
            partitions.iter().all(|p| {
                let s_end = p.off.saturating_add(p.size);
                let inside = p.off >= m_off && s_end <= m_end;
                let outside = s_end <= m_off || p.off >= m_end;
                inside || outside
            })
        });
        if !memsets_ok {
            continue;
        }

        // Only split if there are multiple partitions, an overlapping word partition,
        // or a single sub-slice smaller than the slot / non-zero offset.
        if partitions.len() == 1
            && !partitions[0].has_overlap
            && partitions[0].off == 0
            && partitions[0].size == orig_slot.size
        {
            continue;
        }

        // Allocate one fresh scalar StackSlot per partition.
        let mut new_slot_ids: Vec<SlotId> = Vec::with_capacity(partitions.len());
        for p in &partitions {
            let nat_align = if p.off == 0 {
                orig_slot.align
            } else {
                orig_slot.align.min(1u32 << p.off.trailing_zeros())
            };
            let align = nat_align.max(p.max_align).max(1);
            debug_assert!(align.is_power_of_two());
            let name = orig_slot
                .name
                .as_ref()
                .map(|base| format!("{base}.sroa.{}", p.off));
            let new_slot = func.create_slot(StackSlot {
                size: p.size,
                align,
                addr_taken: false,
                name,
            });
            new_slot_ids.push(new_slot);
        }

        // For overlapping word partitions, zero-initialize the fresh scalar slot at `bb0`
        // entry so partial-word read-modify-write loads never observe uninitialized bytes.
        // (`mem2reg` + `InstCombine` immediately folds away the zero whenever dominated by
        // a full-word store or masked away.)
        if let Some(entry_anchor) = first_non_phi_inst(func, BlockId::new(0)) {
            for (p, &child_slot) in partitions.iter().zip(&new_slot_ids) {
                if p.has_overlap
                    && let Some(wty) = word_int_ty(p.size)
                {
                    let addr = insert_addr_of_slot_before(func, entry_anchor, child_slot);
                    let zero = insert_const_int_before(func, entry_anchor, wty, 0);
                    let align = func.slots[child_slot.index()].align;
                    insert_store_before(func, entry_anchor, addr, zero, align);
                }
            }
        }

        // Rewrite every Load/Store on this slot onto its owning partition slot.
        for acc in &slot_accesses[di] {
            let p_idx = partitions
                .iter()
                .position(|p| {
                    acc.offset >= p.off
                        && acc.offset.saturating_add(acc.size) <= p.off.saturating_add(p.size)
                })
                .expect("partition covers every access");
            let p = partitions[p_idx];
            let new_slot = new_slot_ids[p_idx];
            if !p.has_overlap {
                let addr_val = insert_addr_of_slot_before(func, acc.inst_id, new_slot);
                let inst = func.insts[acc.inst_id.index()];
                let start = inst.ops_start as usize;
                func.operand_pool[start] = addr_val.raw();
                continue;
            }

            let word_ty = word_int_ty(p.size).expect("overlapping partition size is 1/2/4/8");
            let acc_int_ty = word_int_ty(acc.size).expect("scalar access size is 1/2/4/8");
            let slot_align = func.slots[new_slot.index()].align;
            let rel_off = acc.offset - p.off;
            let bit_shift = rel_off * 8;

            if acc.is_load {
                let old_res = func.insts[acc.inst_id.index()].result;
                let addr_val = insert_addr_of_slot_before(func, acc.inst_id, new_slot);
                let loaded_w = insert_load_before(func, acc.inst_id, addr_val, word_ty, slot_align);
                let shifted = if bit_shift > 0 {
                    let sh_c = insert_const_int_before(func, acc.inst_id, word_ty, u128::from(bit_shift));
                    insert_binop_before(func, acc.inst_id, Opcode::LShr, loaded_w, sh_c, word_ty)
                } else {
                    loaded_w
                };
                let narrow_int = if acc.size < p.size {
                    insert_unary_op_before(func, acc.inst_id, Opcode::Trunc, shifted, acc_int_ty)
                } else {
                    shifted
                };
                let final_val =
                    cast_int_to_scalar_before(func, acc.inst_id, narrow_int, acc_int_ty, acc.ty);
                load_replacements.insert(old_res, final_val);
                dead_insts.push(acc.inst_id);
            } else {
                let raw_val = ValueId::new(func.inst_raw_operands(&func.insts[acc.inst_id.index()])[1]);
                let val_int =
                    cast_scalar_to_int_before(func, acc.inst_id, raw_val, acc.ty, acc_int_ty);
                let addr_val = insert_addr_of_slot_before(func, acc.inst_id, new_slot);
                if acc.size == p.size {
                    insert_store_before(func, acc.inst_id, addr_val, val_int, slot_align);
                } else {
                    let old_w = insert_load_before(func, acc.inst_id, addr_val, word_ty, slot_align);
                    let word_bits = p.size * 8;
                    let word_mask = if word_bits == 64 {
                        u128::from(u64::MAX)
                    } else {
                        (1u128 << word_bits) - 1
                    };
                    let field_mask = ((1u128 << (acc.size * 8)) - 1) << bit_shift;
                    let clear_mask = (!field_mask) & word_mask;
                    let mask_c = insert_const_int_before(func, acc.inst_id, word_ty, clear_mask);
                    let cleared =
                        insert_binop_before(func, acc.inst_id, Opcode::And, old_w, mask_c, word_ty);
                    let ext = insert_unary_op_before(func, acc.inst_id, Opcode::ZExt, val_int, word_ty);
                    let placed = if bit_shift > 0 {
                        let sh_c =
                            insert_const_int_before(func, acc.inst_id, word_ty, u128::from(bit_shift));
                        insert_binop_before(func, acc.inst_id, Opcode::Shl, ext, sh_c, word_ty)
                    } else {
                        ext
                    };
                    let merged =
                        insert_binop_before(func, acc.inst_id, Opcode::Or, cleared, placed, word_ty);
                    let addr_st = insert_addr_of_slot_before(func, acc.inst_id, new_slot);
                    insert_store_before(func, acc.inst_id, addr_st, merged, slot_align);
                }
                dead_insts.push(acc.inst_id);
            }
        }

        // Split zero-Memsets onto each covered child scalar slot and unlink the original.
        for &(m_iid, m_off, m_len) in &slot_zero_memsets[di] {
            let m_end = m_off.saturating_add(m_len);
            let fill_val = ValueId::new(func.inst_raw_operands(&func.insts[m_iid.index()])[1]);
            for (p, &child_slot) in partitions.iter().zip(&new_slot_ids) {
                if p.off >= m_off && p.off.saturating_add(p.size) <= m_end {
                    let child_align = func.slots[child_slot.index()].align;
                    let addr_val = insert_addr_of_slot_before(func, m_iid, child_slot);
                    let len_val = insert_const_int_before(func, m_iid, TypeId::I64, u128::from(p.size));
                    let (ops_start, ops_len) = func.push_operands(&[
                        addr_val.raw(),
                        fill_val.raw(),
                        len_val.raw(),
                        child_align,
                    ]);
                    let new_ms = Inst {
                        op: Opcode::Memset,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    };
                    func.insert_inst_before(m_iid, new_ms);
                }
            }
            dead_insts.push(m_iid);
        }

        // Duplicate LifetimeStart/LifetimeEnd onto each child slot and unlink the original.
        for &lt_iid in &slot_lifetime_insts[di] {
            let op = func.insts[lt_iid.index()].op;
            for (p, &child_slot) in partitions.iter().zip(&new_slot_ids) {
                let (ops_start, ops_len) = func.push_operands(&[child_slot.raw()]);
                let new_lt = Inst {
                    op,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: 0,
                };
                func.insert_inst_before(lt_iid, new_lt);
                if op == Opcode::LifetimeStart
                    && p.has_overlap
                    && let Some(wty) = word_int_ty(p.size)
                {
                    let addr = insert_addr_of_slot_before(func, lt_iid, child_slot);
                    let zero = insert_const_int_before(func, lt_iid, wty, 0);
                    let align = func.slots[child_slot.index()].align;
                    insert_store_before(func, lt_iid, addr, zero, align);
                }
            }
            dead_insts.push(lt_iid);
        }

        // Unlink now-dead PtrOffsets and AddrOfSlots for the split aggregate slot.
        dead_insts.extend(slot_addr_insts[di].iter().rev().copied());

        changed = true;
    }

    if !load_replacements.is_empty() {
        batch_replace_uses(func, &load_replacements);
    }
    if !dead_insts.is_empty() {
        batch_unlink_insts_clean(func, &dead_insts);
    }

    changed
}

fn insert_addr_of_slot_before(func: &mut Function, before: InstId, slot: SlotId) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, TypeId::PTR, ValueFlags::NON_NULL);
    let (ops_start, ops_len) = func.push_operands(&[slot.raw()]);
    let inst = Inst {
        op: Opcode::AddrOfSlot,
        flags: InstFlags::NONE,
        result: val,
        ops_start,
        ops_len,
        aux: 0,
    };
    func.insert_inst_before(before, inst);
    val
}

// ---------------------------------------------------------------------------
// Step B: Minimal SSA Promotion (mem2reg)
// ---------------------------------------------------------------------------

struct PromotableSlot {
    slot_id: SlotId,
    ty: TypeId,
    has_loads: bool,
    def_blocks: Vec<BlockId>,
    addr_insts: Vec<InstId>,
    lifetime_insts: Vec<InstId>,
}

#[derive(Copy, Clone, Debug)]
enum Mem2RegAction {
    Load(usize),
    Store(usize),
    ZeroMemset(usize),
    LifetimeStart(usize),
    LifetimeEnd,
}

fn run_mem2reg(
    func: &mut Function,
    ptr_bytes: u32,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
    scratch: &mut SroaScratch,
) -> usize {
    let num_slots = func.slots.len();
    scratch.slot_to_dense.clear();
    scratch.slot_to_dense.resize(num_slots, u32::MAX);
    scratch.active_slots.clear();
    for (s_idx, &is_dq) in base_dq.iter().enumerate().take(num_slots) {
        if !is_dq {
            let d = scratch.active_slots.len() as u32;
            scratch.slot_to_dense[s_idx] = d;
            scratch.active_slots.push(s_idx);
        }
    }
    let num_active = scratch.active_slots.len();
    if num_active == 0 {
        return 0;
    }

    scratch.dq.clear();
    scratch.dq.resize(num_active, false);
    scratch.m2r_slot_ty.clear();
    scratch.m2r_slot_ty.resize(num_active, None);
    scratch.m2r_has_loads.clear();
    scratch.m2r_has_loads.resize(num_active, false);
    if scratch.m2r_loads.len() < num_active {
        scratch.m2r_loads.resize_with(num_active, Vec::new);
        scratch.m2r_stores.resize_with(num_active, Vec::new);
        scratch.m2r_zero_memsets.resize_with(num_active, Vec::new);
        scratch.m2r_lifetimes.resize_with(num_active, Vec::new);
        scratch.m2r_addrs.resize_with(num_active, Vec::new);
    }
    for d in 0..num_active {
        scratch.m2r_loads[d].clear();
        scratch.m2r_stores[d].clear();
        scratch.m2r_zero_memsets[d].clear();
        scratch.m2r_lifetimes[d].clear();
        scratch.m2r_addrs[d].clear();
    }

    let slot_to_dense = &scratch.slot_to_dense;
    let disqualified = &mut scratch.dq;
    let slot_ty = &mut scratch.m2r_slot_ty;
    let slot_has_loads = &mut scratch.m2r_has_loads;
    let slot_loads = &mut scratch.m2r_loads;
    let slot_stores = &mut scratch.m2r_stores;
    let slot_zero_memsets = &mut scratch.m2r_zero_memsets;
    let slot_lifetimes = &mut scratch.m2r_lifetimes;
    let slot_addrs = &mut scratch.m2r_addrs;

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&slot_raw) = ops.first() {
                    let s = SlotId::new(slot_raw).index();
                    if s < num_slots {
                        let d = slot_to_dense[s];
                        if d != u32::MAX && !disqualified[d as usize] {
                            slot_addrs[d as usize].push(iid);
                        }
                    }
                }
            }
            Opcode::PtrOffset => {
                if let Some(&base_raw) = ops.first()
                    && let Some(&info) = ptr_map.get(&ValueId::new(base_raw))
                {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        let di = d as usize;
                        if let Some(&res_info) = ptr_map.get(&inst.result)
                            && res_info.offset == 0
                        {
                            slot_addrs[di].push(iid);
                        } else {
                            disqualified[di] = true;
                        }
                    }
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&slot_raw) = ops.first() {
                    let s = SlotId::new(slot_raw).index();
                    if s < num_slots {
                        let d = slot_to_dense[s];
                        if d != u32::MAX {
                            slot_lifetimes[d as usize].push(iid);
                        }
                    }
                }
            }
            Opcode::Load => {
                if ops.len() < 2 {
                    continue;
                }
                let ptr = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    if info.offset != 0 || inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[di] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        disqualified[di] = true;
                        continue;
                    };
                    if !ty.is_memory_type() || sz > func.slots[s].size {
                        disqualified[di] = true;
                        continue;
                    }
                    match slot_ty[di] {
                        None => slot_ty[di] = Some(ty),
                        Some(prev) if prev == ty => {}
                        Some(prev) if can_same_size_cast(prev, ty) => {
                            if ty.is_int() && !prev.is_int() {
                                slot_ty[di] = Some(ty);
                            }
                        }
                        Some(_) => {
                            disqualified[di] = true;
                            continue;
                        }
                    }
                    slot_has_loads[di] = true;
                    slot_loads[di].push(iid);
                }
            }
            Opcode::Store => {
                if ops.len() < 3 {
                    continue;
                }
                let ptr = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&vinfo) = ptr_map.get(&val) {
                    let vd = slot_to_dense[vinfo.slot.index()];
                    if vd != u32::MAX {
                        disqualified[vd as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&ptr) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    if info.offset != 0 || inst.flags.contains(InstFlags::VOLATILE) {
                        disqualified[di] = true;
                        continue;
                    }
                    let Some(ty) = func.value_type(val) else {
                        disqualified[di] = true;
                        continue;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        disqualified[di] = true;
                        continue;
                    };
                    if !ty.is_memory_type() || sz > func.slots[s].size {
                        disqualified[di] = true;
                        continue;
                    }
                    match slot_ty[di] {
                        None => slot_ty[di] = Some(ty),
                        Some(prev) if prev == ty => {}
                        Some(prev) if can_same_size_cast(prev, ty) => {
                            if ty.is_int() && !prev.is_int() {
                                slot_ty[di] = Some(ty);
                            }
                        }
                        Some(_) => {
                            disqualified[di] = true;
                            continue;
                        }
                    }
                    slot_stores[di].push(iid);
                }
            }
            Opcode::Memset => {
                if ops.len() < 4 {
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(&info) = ptr_map.get(&v) {
                            let d = slot_to_dense[info.slot.index()];
                            if d != u32::MAX {
                                disqualified[d as usize] = true;
                            }
                        }
                    });
                    continue;
                }
                let dst = ValueId::new(ops[0]);
                let fill = ValueId::new(ops[1]);
                let len = ValueId::new(ops[2]);
                if let Some(&info) = ptr_map.get(&fill) {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        disqualified[d as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&len) {
                    let d = slot_to_dense[info.slot.index()];
                    if d != u32::MAX {
                        disqualified[d as usize] = true;
                    }
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    let d = slot_to_dense[s];
                    if d == u32::MAX {
                        continue;
                    }
                    let di = d as usize;
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && info.offset == 0
                        && const_int_of(func, fill).is_some_and(|(bits, _)| bits == 0)
                        && let Some((len_bits, _)) = const_int_of(func, len)
                        && let Ok(len_u32) = u32::try_from(len_bits)
                        && len_u32 <= func.slots[s].size
                    {
                        slot_zero_memsets[di].push((iid, len_u32));
                    } else {
                        disqualified[di] = true;
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        let d = slot_to_dense[info.slot.index()];
                        if d != u32::MAX {
                            disqualified[d as usize] = true;
                        }
                    }
                });
            }
        }
    }

    let has_any_promotable = (0..num_active).any(|di| {
        if disqualified[di] {
            return false;
        }
        let Some(ty) = slot_ty[di] else {
            return false;
        };
        if !slot_zero_memsets[di].is_empty() {
            let Some(ty_sz) = ty.byte_size(ptr_bytes) else {
                return false;
            };
            if slot_zero_memsets[di].iter().any(|&(_, len)| len < ty_sz) {
                return false;
            }
        }
        !slot_loads[di].is_empty()
            || !slot_stores[di].is_empty()
            || !slot_zero_memsets[di].is_empty()
    });
    if !has_any_promotable {
        return 0;
    }

    let (cfg, dom) = analyses.cfg_and_dom(func);

    let num_blocks = func.blocks.len();
    // Gather all promotable slots.
    let mut promoted: Vec<PromotableSlot> = Vec::new();
    let mut action_map: FxHashMap<InstId, Mem2RegAction> = FxHashMap::default();
    let mut block_has_work = vec![false; num_blocks];
    let mut unreachable_loads: Vec<(InstId, usize)> = Vec::new();
    let mut unreachable_dead: Vec<InstId> = Vec::new();

    for (di, &s_idx) in scratch.active_slots.iter().enumerate() {
        if disqualified[di] {
            continue;
        }
        let Some(ty) = slot_ty[di] else {
            continue;
        };
        if !slot_zero_memsets[di].is_empty() {
            let Some(ty_sz) = ty.byte_size(ptr_bytes) else {
                continue;
            };
            if slot_zero_memsets[di].iter().any(|&(_, len)| len < ty_sz) {
                continue;
            }
        }
        if slot_loads[di].is_empty()
            && slot_stores[di].is_empty()
            && slot_zero_memsets[di].is_empty()
        {
            continue;
        }

        let promo_idx = promoted.len();
        let mut def_block_set: FxHashSet<BlockId> = FxHashSet::default();
        let mut def_blocks: Vec<BlockId> = Vec::new();

        for &st_iid in &slot_stores[di] {
            let bb = func.inst_links[st_iid.index()].block;
            if cfg.is_reachable(bb) {
                if def_block_set.insert(bb) {
                    def_blocks.push(bb);
                }
                block_has_work[bb.index()] = true;
                action_map.insert(st_iid, Mem2RegAction::Store(promo_idx));
            } else {
                unreachable_dead.push(st_iid);
            }
        }
        for &(ms_iid, _) in &slot_zero_memsets[di] {
            let bb = func.inst_links[ms_iid.index()].block;
            if cfg.is_reachable(bb) {
                if def_block_set.insert(bb) {
                    def_blocks.push(bb);
                }
                block_has_work[bb.index()] = true;
                action_map.insert(ms_iid, Mem2RegAction::ZeroMemset(promo_idx));
            } else {
                unreachable_dead.push(ms_iid);
            }
        }
        for &lt_iid in &slot_lifetimes[di] {
            let bb = func.inst_links[lt_iid.index()].block;
            if cfg.is_reachable(bb) {
                block_has_work[bb.index()] = true;
                let op = func.insts[lt_iid.index()].op;
                if op == Opcode::LifetimeStart {
                    if def_block_set.insert(bb) {
                        def_blocks.push(bb);
                    }
                    action_map.insert(lt_iid, Mem2RegAction::LifetimeStart(promo_idx));
                } else {
                    action_map.insert(lt_iid, Mem2RegAction::LifetimeEnd);
                }
            } else {
                unreachable_dead.push(lt_iid);
            }
        }
        for &ld_iid in &slot_loads[di] {
            let bb = func.inst_links[ld_iid.index()].block;
            if cfg.is_reachable(bb) {
                block_has_work[bb.index()] = true;
                action_map.insert(ld_iid, Mem2RegAction::Load(promo_idx));
            } else {
                unreachable_loads.push((ld_iid, promo_idx));
            }
        }

        promoted.push(PromotableSlot {
            slot_id: SlotId::from_usize(s_idx),
            ty,
            has_loads: slot_has_loads[di],
            def_blocks,
            addr_insts: std::mem::take(&mut slot_addrs[di]),
            lifetime_insts: std::mem::take(&mut slot_lifetimes[di]),
        });
    }

    if promoted.is_empty() {
        return 0;
    }

    let num_promo = promoted.len();
    let needs_phis = num_blocks > 1
        && promoted
            .iter()
            .any(|ps| ps.has_loads && !ps.def_blocks.is_empty());
    let df = if needs_phis {
        Some(dom.dom_frontiers(cfg))
    } else {
        None
    };

    // Step 1: Insert minimal Phi nodes at iterated dominance frontiers using hoisted stamp arrays.
    let mut new_phis_in_block: Vec<Vec<(InstId, usize)>> = vec![Vec::new(); num_blocks];
    let mut phi_to_promo: FxHashMap<InstId, usize> = FxHashMap::default();
    let mut phi_incomings: FxHashMap<InstId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
    let mut all_new_phis: Vec<(BlockId, InstId, usize)> = Vec::new();
    let mut has_phi_stamp = vec![0u32; num_blocks];
    let mut in_wl_stamp = vec![0u32; num_blocks];
    let mut worklist: Vec<BlockId> = Vec::new();

    if let Some(df) = df.as_ref() {
        for (p_idx, ps) in promoted.iter().enumerate() {
            if !ps.has_loads {
                continue;
            }
            let stamp = (p_idx + 1) as u32;
            worklist.clear();

            for &b in &ps.def_blocks {
                if in_wl_stamp[b.index()] != stamp {
                    in_wl_stamp[b.index()] = stamp;
                    worklist.push(b);
                }
            }

            while let Some(b) = worklist.pop() {
                for &y in &df[b.index()] {
                    let yi = y.index();
                    if y == BlockId::new(0) || has_phi_stamp[yi] == stamp {
                        continue;
                    }
                    let first = func.blocks[yi].first_inst;
                    if first.is_invalid() {
                        continue;
                    }
                    has_phi_stamp[yi] = stamp;
                    block_has_work[yi] = true;
                    let next_inst_id = func.insts.len() as u32;
                    let phi_val = func.alloc_value(next_inst_id, ps.ty, ValueFlags::NONE);
                    let phi_inst = Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result: phi_val,
                        ops_start: 0,
                        ops_len: 0,
                        aux: 0,
                    };
                    let phi_id = func.insert_inst_before(first, phi_inst);
                    new_phis_in_block[yi].push((phi_id, p_idx));
                    phi_to_promo.insert(phi_id, p_idx);
                    phi_incomings.insert(phi_id, Vec::new());
                    all_new_phis.push((y, phi_id, p_idx));

                    if in_wl_stamp[yi] != stamp {
                        in_wl_stamp[yi] = stamp;
                        worklist.push(y);
                    }
                }
            }
        }
    }

    // Step 2: Iterative dominator-tree DFS renaming.
    let mut stacks: Vec<Vec<ValueId>> = vec![Vec::new(); num_promo];
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut undef_cache: FxHashMap<TypeId, ValueId> = FxHashMap::default();
    let mut zero_cache: FxHashMap<TypeId, ValueId> = FxHashMap::default();

    enum DfsStep {
        Enter(BlockId),
        Leave(Vec<usize>),
    }

    let mut dfs_stack: Vec<DfsStep> = vec![DfsStep::Enter(BlockId::new(0))];

    while let Some(step) = dfs_stack.pop() {
        match step {
            DfsStep::Leave(pushed_slots) => {
                for p_idx in pushed_slots.into_iter().rev() {
                    stacks[p_idx].pop();
                }
            }
            DfsStep::Enter(bb) => {
                let mut pushed: Vec<usize> = Vec::new();
                if block_has_work[bb.index()] {
                    let mut cur = func.blocks[bb.index()].first_inst;
                    while cur.is_valid() {
                        let iid = cur;
                        cur = func.inst_links[iid.index()].next;

                        if let Some(&p_idx) = phi_to_promo.get(&iid) {
                            let phi_res = func.insts[iid.index()].result;
                            stacks[p_idx].push(phi_res);
                            pushed.push(p_idx);
                            continue;
                        }

                        let Some(&action) = action_map.get(&iid) else {
                            continue;
                        };

                        match action {
                            Mem2RegAction::Store(p_idx) => {
                                let inst = func.insts[iid.index()];
                                let ops = func.inst_raw_operands(&inst);
                                let mut stored = resolve_value(&replacements, ValueId::new(ops[1]));
                                let slot_canon = promoted[p_idx].ty;
                                if let Some(val_ty) = func.value_type(stored)
                                    && val_ty != slot_canon
                                {
                                    stored = insert_same_size_cast_before(
                                        func,
                                        iid,
                                        stored,
                                        val_ty,
                                        slot_canon,
                                    );
                                }
                                stacks[p_idx].push(stored);
                                pushed.push(p_idx);
                                dead_insts.push(iid);
                            }
                            Mem2RegAction::ZeroMemset(p_idx) => {
                                let z =
                                    get_or_create_zero(func, &mut zero_cache, promoted[p_idx].ty);
                                stacks[p_idx].push(z);
                                pushed.push(p_idx);
                                dead_insts.push(iid);
                            }
                            Mem2RegAction::LifetimeStart(p_idx) => {
                                let u =
                                    get_or_create_undef(func, &mut undef_cache, promoted[p_idx].ty);
                                stacks[p_idx].push(u);
                                pushed.push(p_idx);
                                dead_insts.push(iid);
                            }
                            Mem2RegAction::LifetimeEnd => {
                                dead_insts.push(iid);
                            }
                            Mem2RegAction::Load(p_idx) => {
                                let load_res = func.insts[iid.index()].result;
                                let slot_canon = promoted[p_idx].ty;
                                let load_ty = func.value_type(load_res).unwrap_or(slot_canon);
                                let mut val = match stacks[p_idx].last().copied() {
                                    Some(v) => resolve_value(&replacements, v),
                                    None => {
                                        get_or_create_undef(func, &mut undef_cache, slot_canon)
                                    }
                                };
                                if load_ty != slot_canon {
                                    val = insert_same_size_cast_before(
                                        func,
                                        iid,
                                        val,
                                        slot_canon,
                                        load_ty,
                                    );
                                }
                                replacements.insert(load_res, val);
                                dead_insts.push(iid);
                            }
                        }
                    }
                }

                // Populate outgoing edge values for newly inserted Phis in CFG successors.
                for &succ in cfg.succs(bb) {
                    for &(phi_id, p_idx) in &new_phis_in_block[succ.index()] {
                        let val = match stacks[p_idx].last().copied() {
                            Some(v) => resolve_value(&replacements, v),
                            None => get_or_create_undef(func, &mut undef_cache, promoted[p_idx].ty),
                        };
                        phi_incomings
                            .get_mut(&phi_id)
                            .expect("new phi tracked")
                            .push((bb, val));
                    }
                }

                if !pushed.is_empty() {
                    dfs_stack.push(DfsStep::Leave(pushed));
                }
                for &child in dom.children(bb).iter().rev() {
                    dfs_stack.push(DfsStep::Enter(child));
                }
            }
        }
    }

    // Handle loads/stores in unreachable blocks touching promoted slots.
    for (ld_iid, p_idx) in unreachable_loads {
        let load_res = func.insts[ld_iid.index()].result;
        let load_ty = func.value_type(load_res).unwrap_or(promoted[p_idx].ty);
        let u = get_or_create_undef(func, &mut undef_cache, load_ty);
        replacements.insert(load_res, u);
        dead_insts.push(ld_iid);
    }
    dead_insts.extend(unreachable_dead);

    // Step 3: Materialize operands for all newly inserted Phis (including any unreachable preds).
    let mut pred_seen: Vec<u32> = Vec::new();
    for (phi_idx, &(phi_bb, phi_id, p_idx)) in all_new_phis.iter().enumerate() {
        let incs = phi_incomings.get_mut(&phi_id).expect("new phi tracked");
        let preds = cfg.preds(phi_bb);
        if incs.len() < preds.len() {
            if pred_seen.is_empty() {
                pred_seen.resize(num_blocks, 0);
            }
            let stamp = (phi_idx + 1) as u32;
            for &(p, _) in incs.iter() {
                pred_seen[p.index()] = stamp;
            }
            for &pred in preds {
                if pred_seen[pred.index()] != stamp {
                    pred_seen[pred.index()] = stamp;
                    let u = get_or_create_undef(func, &mut undef_cache, promoted[p_idx].ty);
                    incs.push((pred, u));
                }
            }
        }
        let mut words = Vec::with_capacity(incs.len() * 2);
        for &(p, v) in incs.iter() {
            words.push(p.raw());
            words.push(resolve_value(&replacements, v).raw());
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_id.index()].ops_start = ops_start;
        func.insts[phi_id.index()].ops_len = ops_len;
    }

    // Step 4: Simplify trivial newly-inserted Phis to fixed point.
    let mut active_new_phis: Vec<(InstId, usize)> = all_new_phis
        .iter()
        .map(|&(_, iid, p_idx)| (iid, p_idx))
        .collect();
    let mut eliminated_phis = 0usize;
    let mut phi_changed = true;
    while phi_changed {
        phi_changed = false;
        let mut next_active = Vec::with_capacity(active_new_phis.len());
        for (phi_id, p_idx) in active_new_phis {
            let inst = func.insts[phi_id.index()];
            let phi_res = inst.result;
            let mut unique: Option<ValueId> = None;
            let mut trivial = true;
            func.for_each_phi_incoming(&inst, |_, v| {
                if !trivial {
                    return;
                }
                let rv = resolve_value(&replacements, v);
                if rv == phi_res {
                    return;
                }
                match unique {
                    None => unique = Some(rv),
                    Some(prev) if prev == rv => {}
                    Some(_) => {
                        trivial = false;
                    }
                }
            });
            if trivial {
                let replacement = unique.unwrap_or_else(|| {
                    get_or_create_undef(func, &mut undef_cache, promoted[p_idx].ty)
                });
                replacements.insert(phi_res, replacement);
                dead_insts.push(phi_id);
                eliminated_phis += 1;
                phi_changed = true;
            } else {
                next_active.push((phi_id, p_idx));
            }
        }
        active_new_phis = next_active;
    }

    // Step 5: Apply all value replacements in a single O(N) sweep over live instructions.
    if !replacements.is_empty() {
        // Flatten any transitive chains produced by trivial Phi elimination so `batch_replace_uses`
        // resolves arbitrary-length chains in 1 hop.
        if eliminated_phis > 1 {
            let keys: Vec<ValueId> = replacements.keys().copied().collect();
            for k in keys {
                let cur = replacements[&k];
                if replacements.contains_key(&cur) {
                    let final_v = resolve_value(&replacements, cur);
                    replacements.insert(k, final_v);
                }
            }
        }
        batch_replace_uses(func, &replacements);
    }

    // Step 6: Unlink all dead loads, stores, trivial phis, lifetimes, and slot address derivations.
    for ps in &promoted {
        let _ = ps.slot_id;
        for &lt_iid in &ps.lifetime_insts {
            if func.inst_links[lt_iid.index()].block.is_valid() {
                dead_insts.push(lt_iid);
            }
        }
        for &addr_iid in ps.addr_insts.iter().rev() {
            dead_insts.push(addr_iid);
        }
    }

    batch_unlink_insts_clean(func, &dead_insts);

    promoted.len()
}

fn resolve_value(replacements: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let mut steps = 0usize;
    while let Some(&next) = replacements.get(&v) {
        if next == v || steps >= replacements.len() {
            break;
        }
        v = next;
        steps += 1;
    }
    v
}

fn get_or_create_zero(
    func: &mut Function,
    cache: &mut FxHashMap<TypeId, ValueId>,
    ty: TypeId,
) -> ValueId {
    if let Some(&v) = cache.get(&ty) {
        return v;
    }
    let entry = BlockId::new(0);
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::CONST);
    let inst = Inst {
        op: Opcode::ConstZero,
        flags: InstFlags::NONE,
        result: val,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    if let Some(before) = first_non_phi_inst(func, entry) {
        func.insert_inst_before(before, inst);
    } else {
        func.append_inst(entry, inst);
    }
    cache.insert(ty, val);
    val
}

fn get_or_create_undef(
    func: &mut Function,
    cache: &mut FxHashMap<TypeId, ValueId>,
    ty: TypeId,
) -> ValueId {
    if let Some(&v) = cache.get(&ty) {
        return v;
    }
    let entry = BlockId::new(0);
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::CONST);
    let inst = Inst {
        op: Opcode::ConstUndef,
        flags: InstFlags::NONE,
        result: val,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    if let Some(before) = first_non_phi_inst(func, entry) {
        func.insert_inst_before(before, inst);
    } else {
        func.append_inst(entry, inst);
    }
    cache.insert(ty, val);
    val
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec,
        TypeId,
    };

    use super::*;
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::OptPipelineConfig;
    use wz_target::OptLevel;

    #[test]
    fn sroa_splits_aggregate_and_promotes_to_ssa() {
        // Struct { a: i64 @ 0, b: i32 @ 8 } stored in bb0, modified in diamond, summed at exit.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "sroa_diamond",
            vec![TypeId::I1, TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            let bb_m = fb.create_block();
            let cond = fb.param(0);
            let x = fb.param(1);
            let y = fb.param(2);
            let slot = fb.create_slot(16, 8);

            fb.switch_to_block(bb0);
            fb.lifetime_start(slot);
            let base = fb.addr_of_slot(slot);
            let off8 = fb.const_int(TypeId::I64, 8);
            let ptr_b = fb.ptr_offset(base, off8);
            fb.store(base, x, 8);
            fb.store(ptr_b, y, 4);
            fb.branch(cond, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let c10 = fb.const_int(TypeId::I64, 10);
            let cur_a = fb.load(base, TypeId::I64, 8);
            let next_a = fb.add(cur_a, c10);
            fb.store(base, next_a, 8);
            fb.jump(bb_m);

            fb.switch_to_block(bb_f);
            let c5 = fb.const_int(TypeId::I32, 5);
            let cur_b = fb.load(ptr_b, TypeId::I32, 4);
            let next_b = fb.add(cur_b, c5);
            fb.store(ptr_b, next_b, 4);
            fb.jump(bb_m);

            fb.switch_to_block(bb_m);
            let final_a = fb.load(base, TypeId::I64, 8);
            let final_b = fb.load(ptr_b, TypeId::I32, 4);
            let final_b64 = fb.cast(Opcode::ZExt, final_b, TypeId::I64);
            let sum = fb.add(final_a, final_b64);
            fb.lifetime_end(slot);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());

        for cond_bit in [0u128, 1u128] {
            let after = diff_check_pass(
                &module,
                &SroaMem2RegPass,
                fid,
                &[
                    InterpValue::int(cond_bit, 1),
                    InterpValue::int(100, 64),
                    InterpValue::int(20, 32),
                ],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass");

            let f = after.defined_func(fid).unwrap();
            let has_mem = (0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    matches!(
                        f.insts[iid.index()].op,
                        Opcode::Load | Opcode::Store | Opcode::AddrOfSlot
                    )
                })
            });
            assert!(!has_mem, "all loads/stores/slot_addrs should be promoted");
        }
    }

    #[test]
    fn mem2reg_loop_induction_and_partial_overlap_stays_sound() {
        // Loop incrementing a stack counter + a partially overlapping slot that must NOT be split.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "loop_counter",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            let n = fb.param(0);
            let cnt = fb.create_slot(8, 8);
            let overlap = fb.create_slot(8, 8);

            fb.switch_to_block(bb0);
            let p_cnt = fb.addr_of_slot(cnt);
            let p_ov = fb.addr_of_slot(overlap);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.store(p_cnt, zero, 8);
            fb.store(p_ov, zero, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let cur = fb.load(p_cnt, TypeId::I64, 8);
            let cmp = fb.icmp(ICmpPred::Ult, cur, n);
            fb.branch(cmp, body, exit);

            fb.switch_to_block(body);
            let one = fb.const_int(TypeId::I64, 1);
            let cur2 = fb.load(p_cnt, TypeId::I64, 8);
            let nxt = fb.add(cur2, one);
            fb.store(p_cnt, nxt, 8);
            // Overlapping i32 store into lower 4 bytes of overlap slot (8-byte store + 4-byte load).
            let c1_32 = fb.const_int(TypeId::I32, 7);
            fb.store(p_ov, c1_32, 4);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            let res_cnt = fb.load(p_cnt, TypeId::I64, 8);
            let res_ov = fb.load(p_ov, TypeId::I64, 8);
            let total = fb.add(res_cnt, res_ov);
            fb.ret(&[total]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &SroaMem2RegPass,
            fid,
            &[InterpValue::int(5, 64)],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass");

        // `cnt` promoted to Phi in `hdr`, while `overlap` remained in memory safely.
        let f = after.defined_func(fid).unwrap();
        let hdr_has_phi = f
            .block_insts(BlockId::new(1))
            .any(|iid| f.insts[iid.index()].op == Opcode::Phi);
        assert!(hdr_has_phi, "loop counter slot must promote to a header Phi");
    }

    #[test]
    fn mem2reg_handles_uninitialized_branch_with_undef_and_unreachable_pred() {
        // One branch stores to slot, the other doesn't (only reads when initialized);
        // an unreachable block also jumps into the merge block.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "cond_init",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_init = fb.create_block();
            let bb_skip = fb.create_block();
            let bb_merge = fb.create_block();
            let bb_use = fb.create_block();
            let bb_ret0 = fb.create_block();
            let bb_dead = fb.create_block();
            let flag = fb.param(0);
            let x = fb.param(1);
            let slot = fb.create_slot(8, 8);

            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            fb.branch(flag, bb_init, bb_skip);

            fb.switch_to_block(bb_init);
            fb.store(p, x, 8);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_skip);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            fb.branch(flag, bb_use, bb_ret0);

            fb.switch_to_block(bb_use);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);

            fb.switch_to_block(bb_ret0);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);

            fb.switch_to_block(bb_dead);
            fb.jump(bb_merge);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        for flag_bit in [0u128, 1u128] {
            diff_check_pass(
                &module,
                &SroaMem2RegPass,
                fid,
                &[InterpValue::int(flag_bit, 1), InterpValue::int(123, 64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass with undef + unreachable pred");
        }
    }

    #[test]
    fn sroa_and_mem2reg_promote_zero_memset_initialized_slot() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "zero_memset_slot",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let x = fb.param(0);
            let slot = fb.create_slot(16, 8);

            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len16 = fb.const_int(TypeId::I64, 16);
            fb.memset(p, z8, len16, 8, false);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p_hi = fb.ptr_offset(p, off8);
            fb.store(p_hi, x, 8);
            let a = fb.load(p, TypeId::I64, 8);
            let b = fb.load(p_hi, TypeId::I64, 8);
            let sum = fb.add(a, b);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &SroaMem2RegPass,
            fid,
            &[InterpValue::int(42, 64)],
            cfg,
            InterpConfig::default(),
        )
        .expect("diff_check_pass must pass on zero-memset slot");

        let f = after.defined_func(fid).unwrap();
        let has_mem_ops = f.insts.iter().any(|i| {
            matches!(i.op, Opcode::Load | Opcode::Store | Opcode::Memset)
                && f.inst_links[0].block.is_valid()
        });
        // Check active linked instructions in bb0 contain no remaining Load/Store/Memset.
        let bb0_mem = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| {
                matches!(
                    f.insts[iid.index()].op,
                    Opcode::Load | Opcode::Store | Opcode::Memset
                )
            })
            .count();
        let _ = has_mem_ops;
        assert_eq!(bb0_mem, 0, "zero-memset split fields must promote fully to SSA");
    }

    #[test]
    fn mem2reg_promotes_mixed_i64_and_ptr_slot_and_folds_const_vec_slot() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "mixed_i64_ptr_and_const_vec",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let p_in = fb.param(0);
            let slot_ptr = fb.create_slot(8, 8);
            let slot_vec = fb.create_slot(16, 16);

            fb.switch_to_block(bb0);
            // Mixed PTR store + I64 load on same 8-byte slot.
            let sp = fb.addr_of_slot(slot_ptr);
            fb.store(sp, p_in, 8);
            let as_i64 = fb.load(sp, TypeId::I64, 8);

            // Constant-initialized 16-byte slot loaded as V128_I8.
            let sv = fb.addr_of_slot(slot_vec);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len16 = fb.const_int(TypeId::I64, 16);
            fb.memset(sv, z8, len16, 16, false);
            let v = fb.load(sv, TypeId::V128_I8, 16);
            let lane0 = fb.vec_extract_lane(v, 0);
            let lane0_64 = fb.cast(Opcode::ZExt, lane0, TypeId::I64);
            let res = fb.add(as_i64, lane0_64);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut analyses = FunctionAnalysisCache::default();
        SroaMem2RegPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
            .expect("SroaMem2RegPass must succeed");
        wz_ir::verify_module(&module).expect("module must verify after mixed i64/ptr + const vec promotion");

        let f = module.defined_func(fid).unwrap();
        let ld_st_ops = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(ld_st_ops, 0, "both mixed I64/PTR slot and constant 16B V128 slot loads/stores must promote");
    }

    #[test]
    fn sroa_and_dse_collapse_v256_and_v512_loadu_pattern_to_direct_load() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let f256 = mb.declare_function(
            "loadu_v256_pattern",
            vec![TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f256);
            let bb0 = fb.create_block();
            let src = fb.param(0);
            let slot = fb.create_slot(32, 32);
            fb.switch_to_block(bb0);
            let dst = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len32 = fb.const_int(TypeId::I64, 32);
            fb.memset(dst, z8, len32, 16, false);
            fb.memcpy(dst, src, len32, 1, false);
            let vec_v = fb.load(dst, TypeId::V256_I8, 16);
            let b0 = fb.vec_extract_lane(vec_v, 0);
            fb.ret(&[b0]);
            fb.finish();
        }
        let f512 = mb.declare_function(
            "loadu_v512_pattern",
            vec![TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f512);
            let bb0 = fb.create_block();
            let src = fb.param(0);
            let slot = fb.create_slot(64, 64);
            fb.switch_to_block(bb0);
            let dst = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let len64 = fb.const_int(TypeId::I64, 64);
            fb.memset(dst, z8, len64, 16, false);
            fb.memcpy(dst, src, len64, 1, false);
            let vec_v = fb.load(dst, TypeId::V512_I8, 16);
            let b0 = fb.vec_extract_lane(vec_v, 0);
            fb.ret(&[b0]);
            fb.finish();
        }

        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, TargetSpec::host());
        let mut analyses = FunctionAnalysisCache::default();
        for (fid, expected_ty) in [(f256, TypeId::V256_I8), (f512, TypeId::V512_I8)] {
            crate::passes::dce_dse::DseAdcePass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .expect("DseAdcePass must succeed");
            SroaMem2RegPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .expect("SroaMem2RegPass must succeed");
            wz_ir::verify_module(&module).expect("module must verify after V256/V512 loadu collapse");

            let f = module.defined_func(fid).unwrap();
            let mem_ops: Vec<(Opcode, Option<TypeId>, Option<u32>)> = f
                .block_insts(BlockId::new(0))
                .filter_map(|iid| {
                    let inst = &f.insts[iid.index()];
                    matches!(
                        inst.op,
                        Opcode::Load | Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
                    )
                    .then(|| {
                        let ty = f.value_type(inst.result);
                        let align = f.inst_raw_operands(inst).get(1).copied();
                        (inst.op, ty, align)
                    })
                })
                .collect();
            assert_eq!(
                mem_ops,
                vec![(Opcode::Load, Some(expected_ty), Some(1))],
                "expected single unaligned direct {expected_ty:?} load with zero stack roundtrip"
            );
        }
    }

    #[test]
    fn sroa_preserves_cleanup_ret_unwind_block_operand() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro = mb.add_data(
            "const_u64",
            8,
            wz_ir::DataSection::Rodata,
            42u64.to_le_bytes().to_vec(),
        );
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let may_throw = mb.declare_extern(
            "may_throw_fn",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "cleanup_ret_sroa_guard",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cont = fb.create_block();
            let bb_inner = fb.create_block();
            let bb_outer = fb.create_block();
            let _p0 = fb.param(0); // ValueId(0)
            let slot = fb.create_slot(8, 8);

            fb.switch_to_block(bb_entry);
            let _saddr = fb.addr_of_slot(slot); // ValueId(1)
            let gaddr = fb.addr_of_data(ro); // ValueId(2)
            let loaded = fb.load(gaddr, TypeId::I64, 8); // ValueId(3) == bb_outer.raw()!
            assert_eq!(loaded.raw(), bb_outer.raw());
            fb.invoke(may_throw, &[], TypeId::VOID, bb_cont, bb_inner, None, None);

            fb.switch_to_block(bb_cont);
            fb.ret(&[loaded]);

            fb.switch_to_block(bb_inner);
            let (_, inner_tok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(inner_tok, Some(bb_outer));

            fb.switch_to_block(bb_outer);
            let (_, outer_tok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(outer_tok, None);
            fb.finish();
        }
        let mut module = mb.finish();
        let module_snap = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let func = module.defined_func_mut(fid).unwrap();
        let _ = SroaMem2RegPass.run(func, Some(&module_snap), &cfg, &mut analyses);
        let encoded = wz_ir::encode_module(&module);
        let decoded = wz_ir::decode_module(&encoded)
            .expect("CleanupRet unwind BlockId must not be rewritten as a ValueId");
        wz_ir::verify_module(&decoded).expect("decoded module must verify");
    }

    #[test]
    fn sroa_preserves_vec_masked_load_store_alignment_operand() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro = mb.add_data(
            "const_align_match",
            8,
            wz_ir::DataSection::Rodata,
            99u64.to_le_bytes().to_vec(),
        );
        let fid = mb.declare_function(
            "masked_align_sroa_guard",
            vec![TypeId::PTR, TypeId::V128_I32, TypeId::V128_I32],
            vec![TypeId::V128_I32],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let ptr = fb.param(0); // 0
            let mask = fb.param(1); // 1
            let pass = fb.param(2); // 2
            fb.switch_to_block(bb0);
            let gaddr = fb.addr_of_data(ro); // 3
            let folded = fb.load(gaddr, TypeId::I64, 8); // ValueId(4) == align literal `4`!
            assert_eq!(folded.raw(), 4);
            let loaded_v = fb.vec_masked_load(ptr, mask, pass, 4);
            fb.vec_masked_store(ptr, mask, loaded_v, 4);
            let _ = fb.add(folded, folded);
            fb.ret(&[loaded_v]);
            fb.finish();
        }
        let mut module = mb.finish();
        let module_snap = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let func = module.defined_func_mut(fid).unwrap();
        let _ = SroaMem2RegPass.run(func, Some(&module_snap), &cfg, &mut analyses);

        let f = module.defined_func(fid).unwrap();
        for iid in f.block_insts(BlockId::new(0)) {
            let inst = &f.insts[iid.index()];
            if matches!(inst.op, Opcode::VecMaskedLoad | Opcode::VecMaskedStore) {
                let ops = f.inst_raw_operands(inst);
                assert_eq!(
                    ops[3], 4,
                    "{:?} alignment operand must remain literal 4, got {ops:?}",
                    inst.op
                );
            }
        }
        wz_ir::verify_module(&module).expect("module must verify after SROA with masked vec ops");
    }

    #[test]
    fn sroa_promotes_tagged_enum_overlapping_word_slices_to_ssa() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Models Result<Option<u8>, u64> in a 16-byte stack slot:
        // - Ok path writes i8 tag=0 at +0, i8 payload=b at +1
        // - Err path writes i8 tag=1 at +0, i64 err_code at +8
        // - Merge reads i64 word at +0 (overlapping i8@0 and i8@1!), checks low byte tag,
        //   and returns either extracted byte or err_code at +8.
        let fid = mb.declare_function(
            "tagged_enum_union_sroa",
            vec![TypeId::I1, TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let is_err = fb.param(0);
            let byte_v = fb.param(1);
            let err_v = fb.param(2);
            let slot = fb.create_slot(16, 8);
            let b_entry = fb.create_block();
            let b_ok = fb.create_block();
            let b_err = fb.create_block();
            let b_merge = fb.create_block();
            let b_ret_ok = fb.create_block();
            let b_ret_err = fb.create_block();

            fb.switch_to_block(b_entry);
            let base = fb.addr_of_slot(slot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(base, c1);
            let p8 = fb.ptr_offset(base, c8);
            fb.branch(is_err, b_err, b_ok);

            fb.switch_to_block(b_ok);
            let z0 = fb.const_int(TypeId::I64, 0);
            fb.store(base, z0, 8);
            let tag_ok = fb.const_int(TypeId::I8, 0);
            fb.store(base, tag_ok, 1);
            fb.store(p1, byte_v, 1);
            fb.jump(b_merge);

            fb.switch_to_block(b_err);
            let z1 = fb.const_int(TypeId::I64, 0);
            fb.store(base, z1, 8);
            let tag_err = fb.const_int(TypeId::I8, 1);
            fb.store(base, tag_err, 1);
            fb.store(p8, err_v, 8);
            fb.jump(b_merge);

            fb.switch_to_block(b_merge);
            let word0 = fb.load(base, TypeId::I64, 8);
            let tag = fb.cast(Opcode::Trunc, word0, TypeId::I8);
            let tag_zero = fb.const_int(TypeId::I8, 0);
            let is_ok = fb.icmp(wz_ir::ICmpPred::Eq, tag, tag_zero);
            fb.branch(is_ok, b_ret_ok, b_ret_err);

            fb.switch_to_block(b_ret_ok);
            let b_val = fb.load(p1, TypeId::I8, 1);
            let ext = fb.cast(Opcode::ZExt, b_val, TypeId::I64);
            fb.ret(&[ext]);

            fb.switch_to_block(b_ret_err);
            let e_val = fb.load(p8, TypeId::I64, 8);
            fb.ret(&[e_val]);
            fb.finish();
        }

        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let snap = after.clone();
        SroaMem2RegPass
            .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        // Differential check on both Ok and Err paths in the Interpreter!
        for (is_err, byte_v, err_v) in [(0u128, 0x42u128, 999u128), (1, 0x11, 0xdead_beef)] {
            crate::diff_check_module(
                &before,
                &after,
                fid,
                &[
                    wz_ir::InterpValue::bool_val(is_err != 0),
                    wz_ir::InterpValue::int(byte_v, 8),
                    wz_ir::InterpValue::i64(err_v as i64),
                ],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }

        // All Load/Store instructions on the tagged enum slot must be promoted to SSA!
        let f = after.defined_func(fid).unwrap();
        let mem_ops: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(mem_ops, 0, "expected overlapping tagged-enum slot to promote completely to SSA");
    }

    #[test]
    fn sroa_scalarizes_memcpy_with_uninitialized_enum_padding_without_trap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // 16-byte struct { tag: u8 @ +0, _pad: [u8; 7] @ +1..8 (never written!), val: u64 @ +8 }
        // Copied via 16-byte Memcpy from src_slot to dst_slot, then read from dst_slot.
        let fid = mb.declare_function(
            "padded_enum_memcpy_sroa",
            vec![TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let tag = fb.param(0);
            let val = fb.param(1);
            let src = fb.create_slot(16, 8);
            let dst = fb.create_slot(16, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(src);
            let dp = fb.addr_of_slot(dst);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let sp8 = fb.ptr_offset(sp, c8);
            let dp8 = fb.ptr_offset(dp, c8);
            fb.store(sp, tag, 1);
            fb.store(sp8, val, 8);
            fb.memcpy(dp, sp, c16, 8, false);
            let out_tag = fb.load(dp, TypeId::I8, 1);
            let out_val = fb.load(dp8, TypeId::I64, 8);
            let out_tag64 = fb.cast(Opcode::ZExt, out_tag, TypeId::I64);
            let sum = fb.add(out_tag64, out_val);
            fb.ret(&[sum]);
            fb.finish();
        }

        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let snap = after.clone();
        SroaMem2RegPass
            .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&after).unwrap();

        crate::diff_check_module(
            &before,
            &after,
            fid,
            &[wz_ir::InterpValue::int(7, 8), wz_ir::InterpValue::i64(1000)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();

        let f = after.defined_func(fid).unwrap();
        let remaining_mem: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                matches!(
                    f.insts[iid.index()].op,
                    Opcode::Memcpy | Opcode::Load | Opcode::Store
                )
            })
            .count();
        assert_eq!(
            remaining_mem, 0,
            "padded struct Memcpy + slots must scalarize and promote completely to SSA"
        );
    }

    #[test]
    fn sroa_memcpy_rejects_non_dominating_lifetime_start_reset() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // `bb0` initializes `src` completely, then branches:
        // - `bb_reset` executes `LifetimeStart(src)` (killing initialization!) without re-storing
        // - `bb_keep` does nothing
        // - `bb_merge` executes `Memcpy(dst, src, 8)`
        // A dominator-only check would falsely believe `src` is initialized at `bb_merge`!
        let fid = mb.declare_function(
            "non_dom_lifetime_reset",
            vec![TypeId::I1, TypeId::I64, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let do_reset = fb.param(0);
            let val = fb.param(1);
            let dst = fb.param(2);
            let src = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            let bb_reset = fb.create_block();
            let bb_keep = fb.create_block();
            let bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(src);
            fb.store(sp, val, 8);
            fb.branch(do_reset, bb_reset, bb_keep);

            fb.switch_to_block(bb_reset);
            fb.lifetime_start(src);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_keep);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.memcpy(dst, sp, c8, 8, false);
            fb.ret(&[]);
            fb.finish();
        }

        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::default();
        let snap = m.clone();
        SroaMem2RegPass
            .run(m.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
            .unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let memcpy_count: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(
            memcpy_count, 1,
            "Memcpy must NOT be scalarized when a non-dominating branch resets src via LifetimeStart"
        );
    }

    #[test]
    fn sroa_cfg_init_mask_converges_on_deep_chain_and_skips_partial_poison_overlap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // 1) 12-block diamond chain where both branches of each step initialize `src`:
        //    proves `slot_bytes_cfg_init_mask` converges cleanly beyond 8 iterations.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "deep_cfg_init_chain",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let val = fb.param(1);
                let src = fb.create_slot(8, 8);
                let dst = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                let mut cur = bb0;
                fb.switch_to_block(bb0);
                let sp = fb.addr_of_slot(src);
                let dp = fb.addr_of_slot(dst);
                // 10 sequential blocks before a diamond init
                for _ in 0..10 {
                    let nxt = fb.create_block();
                    fb.switch_to_block(cur);
                    fb.jump(nxt);
                    cur = nxt;
                }
                let b_left = fb.create_block();
                let b_right = fb.create_block();
                let b_merge = fb.create_block();
                fb.switch_to_block(cur);
                fb.branch(cond, b_left, b_right);
                fb.switch_to_block(b_left);
                fb.store(sp, val, 8);
                fb.jump(b_merge);
                fb.switch_to_block(b_right);
                fb.store(sp, val, 8);
                fb.jump(b_merge);
                fb.switch_to_block(b_merge);
                let c8 = fb.const_int(TypeId::I64, 8);
                fb.memcpy(dp, sp, c8, 8, false);
                let out = fb.load(dp, TypeId::I64, 8);
                fb.ret(&[out]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();
            crate::diff_check_module(
                &before,
                &after,
                fid,
                &[wz_ir::InterpValue::bool_val(true), wz_ir::InterpValue::i64(77)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let memcpys: usize = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
                .count();
            assert_eq!(memcpys, 0, "deep CFG diamond init must converge and scalarize Memcpy");
        }

        // 2) Overlapping slot with a partial `ConstPoison` store must not poison other bytes.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "partial_poison_overlap",
                vec![TypeId::I8],
                vec![TypeId::I8],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let slot = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p0 = fb.addr_of_slot(slot);
                let c1 = fb.const_int(TypeId::I64, 1);
                let p1 = fb.ptr_offset(p0, c1);
                let z = fb.const_int(TypeId::I64, 0);
                fb.store(p0, z, 8);
                fb.store(p0, x, 1);
                let poison = fb.const_poison(TypeId::I8);
                fb.store(p1, poison, 1);
                let res = fb.load(p0, TypeId::I8, 1);
                fb.ret(&[res]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();
            crate::diff_check_module(
                &before,
                &after,
                fid,
                &[wz_ir::InterpValue::int(42, 8)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn sroa_scalarizes_96_and_128_byte_slot_memcpys() {
        let target = TargetSpec::host();
        for copy_bytes in [96u32, 128u32] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "copy_large_agg",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                let a = fb.param(0);
                let b = fb.param(1);
                let src_slot = fb.create_slot(copy_bytes, 8);
                let dst_slot = fb.create_slot(copy_bytes, 8);

                fb.switch_to_block(bb0);
                let src_p = fb.addr_of_slot(src_slot);
                let dst_p = fb.addr_of_slot(dst_slot);
                let z8 = fb.const_int(TypeId::I8, 0);
                let len_v = fb.const_int(TypeId::I64, u128::from(copy_bytes));
                // Initialize entire source slot, then write first and last 8-byte fields.
                fb.memset(src_p, z8, len_v, 8, false);
                let last_off = fb.const_int(TypeId::I64, u128::from(copy_bytes - 8));
                let src_last = fb.ptr_offset(src_p, last_off);
                fb.store(src_p, a, 8);
                fb.store(src_last, b, 8);

                // Copy 96B / 128B struct from `src_slot` to `dst_slot`.
                fb.memcpy(dst_p, src_p, len_v, 8, false);

                let dst_last = fb.ptr_offset(dst_p, last_off);
                let lo = fb.load(dst_p, TypeId::I64, 8);
                let hi = fb.load(dst_last, TypeId::I64, 8);
                let sum = fb.add(lo, hi);
                fb.ret(&[sum]);
                fb.finish();
            }
            let module = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
            let after = diff_check_pass(
                &module,
                &SroaMem2RegPass,
                fid,
                &[InterpValue::i64(17), InterpValue::i64(25)],
                cfg,
                InterpConfig::default(),
            )
            .expect("96B/128B SROA memcpy scalarization must preserve semantics");

            let f = after.defined_func(fid).unwrap();
            let has_memcpy = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy);
            assert!(
                !has_memcpy,
                "{copy_bytes}-byte NoEscape Memcpy must be scalarized by SROA"
            );
        }
    }

    #[test]
    fn sroa_promotes_i64_to_i32_and_i32_to_i16_subword_roundtrips() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "split_i64_and_i32",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x64 = fb.param(0);
            let x32 = fb.param(1);
            let slot64 = fb.create_slot(8, 8);
            let slot32 = fb.create_slot(4, 4);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let p64 = fb.addr_of_slot(slot64);
            let c4 = fb.const_int(TypeId::I64, 4);
            let p64_hi = fb.ptr_offset(p64, c4);
            fb.store(p64, x64, 8);
            let lo32 = fb.load(p64, TypeId::I32, 4);
            let hi32 = fb.load(p64_hi, TypeId::I32, 4);

            let p32 = fb.addr_of_slot(slot32);
            let c2 = fb.const_int(TypeId::I64, 2);
            let p32_hi = fb.ptr_offset(p32, c2);
            fb.store(p32, x32, 4);
            let lo16 = fb.load(p32, TypeId::I16, 2);
            let hi16 = fb.load(p32_hi, TypeId::I16, 2);

            let a = fb.cast(Opcode::ZExt, lo32, TypeId::I64);
            let b = fb.cast(Opcode::ZExt, hi32, TypeId::I64);
            let c = fb.cast(Opcode::ZExt, lo16, TypeId::I64);
            let d = fb.cast(Opcode::ZExt, hi16, TypeId::I64);
            let s1 = fb.add(a, b);
            let s2 = fb.add(c, d);
            let sum = fb.add(s1, s2);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        let after = diff_check_pass(
            &module,
            &SroaMem2RegPass,
            fid,
            &[
                InterpValue::i64(0x1122_3344_5566_7788u64 as i64),
                InterpValue::int(0xAABB_CCDDu128, 32),
            ],
            cfg,
            InterpConfig::default(),
        )
        .expect("subword roundtrip promotion must preserve semantics");
        wz_ir::verify_function(&after, fid).unwrap();

        let f = after.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(
            !ops.contains(&Opcode::Store) && !ops.contains(&Opcode::Load),
            "expected 0 Store/Load ops after SROA subword promotion, got {ops:?}"
        );
        assert_eq!(
            ops.iter().filter(|&&op| op == Opcode::Trunc).count(),
            4,
            "expected 4 Trunc ops for i64->2xi32 and i32->2xi16, got {ops:?}"
        );
        assert_eq!(
            ops.iter().filter(|&&op| op == Opcode::LShr).count(),
            2,
            "expected 2 LShr ops for upper halves, got {ops:?}"
        );
    }

    #[test]
    fn sroa_overlapping_tail_chunks_for_unaligned_memcpys_and_skips_memmove() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive unit test directly on `plan_memcpy_chunks` for lengths 1..=32.
        let c31 = plan_memcpy_chunks(31, None, None);
        assert_eq!(
            c31,
            vec![
                (0, 8, TypeId::I64, TypeId::I64),
                (8, 8, TypeId::I64, TypeId::I64),
                (16, 8, TypeId::I64, TypeId::I64),
                (23, 8, TypeId::I64, TypeId::I64),
            ]
        );
        for (len, tail_off) in [(27u32, 19u32), (29, 21), (30, 22), (31, 23)] {
            let chunks = plan_memcpy_chunks(len, None, None);
            assert_eq!(chunks.len(), 4, "len={len} should use 4x8B overlapping chunks");
            assert_eq!(chunks[3], (tail_off, 8, TypeId::I64, TypeId::I64));
        }
        assert_eq!(
            plan_memcpy_chunks(7, None, None),
            vec![
                (0, 4, TypeId::I32, TypeId::I32),
                (3, 4, TypeId::I32, TypeId::I32),
            ]
        );
        // Power-of-2 tails remain non-overlapping.
        assert_eq!(
            plan_memcpy_chunks(28, None, None),
            vec![
                (0, 8, TypeId::I64, TypeId::I64),
                (8, 8, TypeId::I64, TypeId::I64),
                (16, 8, TypeId::I64, TypeId::I64),
                (24, 4, TypeId::I32, TypeId::I32),
            ]
        );
        assert_eq!(
            plan_memcpy_chunks(26, None, None)[3],
            (24, 2, TypeId::I16, TypeId::I16)
        );
        assert_eq!(
            plan_memcpy_chunks(25, None, None)[3],
            (24, 1, TypeId::I8, TypeId::I8)
        );

        // End-to-end 31-byte unaligned payload copy (at offset +1) through a NoEscape staging
        // slot from a runtime input pointer (so `slot_slices` stays empty and `plan_memcpy_chunks`
        // emits 4xI64 overlapping chunks instead of 8+8+8+4+2+1).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "copy_31_unaligned",
                vec![TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let src_param = fb.param(0);
                let dst_param = fb.param(1);
                let tmp_slot = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp_slot);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let sp1 = fb.ptr_offset(src_param, c1);
                let tp1 = fb.ptr_offset(tp, c1);
                let dp1 = fb.ptr_offset(dst_param, c1);
                fb.memcpy(tp1, sp1, c31, 1, false);
                fb.memcpy(dp1, tp1, c31, 1, false);
                fb.ret(&[]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy),
                "31-byte Memcpy touching NoEscape slot must be completely scalarized"
            );
            let load_tys: Vec<Option<TypeId>> = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .map(|iid| f.value_type(f.insts[iid.index()].result))
                .collect();
            assert!(
                !load_tys.is_empty() && load_tys.iter().all(|&t| t == Some(TypeId::I64)),
                "31-byte unaligned Memcpy must emit only I64 loads (no I32/I16/I8 tail), got {load_tys:?}"
            );

            // Verify exact byte-for-byte copy of distinct bytes in Interpreter.
            let src_bytes: Vec<u8> = (0..32u8).map(|i| 0xA0 + i).collect();
            let init = vec![0x55u8; 32];
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let bs = ib.memory_mut().alloc_external(&src_bytes, 8, false);
            let bd = ib.memory_mut().alloc_external(&init, 8, true);
            ib.run(fid, &[InterpValue::Ptr(bs), InterpValue::Ptr(bd)])
                .unwrap();
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let as_ptr = ia.memory_mut().alloc_external(&src_bytes, 8, false);
            let ad = ia.memory_mut().alloc_external(&init, 8, true);
            ia.run(fid, &[InterpValue::Ptr(as_ptr), InterpValue::Ptr(ad)])
                .unwrap();
            let b_bytes = ib.memory_mut().read_alloc_bytes(bd.alloc.unwrap()).unwrap();
            let a_bytes = ia.memory_mut().read_alloc_bytes(ad.alloc.unwrap()).unwrap();
            assert_eq!(a_bytes, b_bytes);
            assert_eq!(a_bytes[0], 0x55);
            for (i, &byte) in a_bytes.iter().enumerate().take(32).skip(1) {
                assert_eq!(byte, 0xA0 + i as u8);
            }
        }

        // Negative test: Memmove with len = 31 MUST NOT be scalarized with overlapping chunks.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "memmove_31_preserved",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let dst_param = fb.param(0);
                let src_slot = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let sp = fb.addr_of_slot(src_slot);
                let z = fb.const_int(TypeId::I8, 0);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memset(sp, z, c32, 8, false);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let sp1 = fb.ptr_offset(sp, c1);
                let dp1 = fb.ptr_offset(dst_param, c1);
                fb.memmove(dp1, sp1, c31, 1, false);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut analyses = FunctionAnalysisCache::default();
            let snap = m.clone();
            SroaMem2RegPass
                .run(m.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_memmove = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Memmove);
            assert!(has_memmove, "Memmove must NEVER be scalarized with overlapping chunks");
        }
    }

    #[test]
    fn sroa_forwards_direct_and_tag_payload_staging_slot_memcpys() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Pattern 1: direct staging copy `src_a -> slot_b -> final_dst` (32B).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "staging_direct",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let final_dst = fb.param(0);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                for w in 0..4u32 {
                    let off = fb.const_int(TypeId::I64, u128::from(w * 8));
                    let p = if w == 0 { sa } else { fb.ptr_offset(sa, off) };
                    let v = fb.const_int(TypeId::I64, 0x1111_0000_0000_0000u128 + u128::from(w));
                    fb.store(p, v, 8);
                }
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, sa, c32, 8, false);
                fb.memcpy(final_dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let before = mb.finish();
            let mut direct_after = before.clone();
            {
                let f = direct_after.defined_func_mut(fid).unwrap();
                let (escapes, live, _) = compute_escape_map_with_live(f, None);
                let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
                assert!(forward_staging_slot_memcpys(f, 8, false, &live, &traced.0, &traced.1));
                wz_ir::verify_module(&direct_after).unwrap();
                let f = direct_after.defined_func(fid).unwrap();
                let memcpys: Vec<InstId> = f
                    .block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
                    .collect();
                assert_eq!(memcpys.len(), 1, "staging copy must collapse 2 Memcpys into 1");
            }
            let mut after = before.clone();
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let init = vec![0u8; 32];
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let bp = ib.memory_mut().alloc_external(&init, 8, true);
            ib.run(fid, &[InterpValue::Ptr(bp)]).unwrap();
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let ap = ia.memory_mut().alloc_external(&init, 8, true);
            ia.run(fid, &[InterpValue::Ptr(ap)]).unwrap();
            assert_eq!(
                ia.memory_mut().read_alloc_bytes(ap.alloc.unwrap()).unwrap(),
                ib.memory_mut().read_alloc_bytes(bp.alloc.unwrap()).unwrap()
            );
        }

        // Pattern 2: `Store(slot_b+0, tag) + Memcpy(slot_b+1, src_a+1, 31) -> Memcpy(final_dst, slot_b, 32)`
        // tested in BOTH write orders!
        for memcpy_first in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "staging_tag_payload",
                vec![TypeId::I8, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let tag = fb.param(0);
                let final_dst = fb.param(1);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                for i in 0..32u32 {
                    let off = fb.const_int(TypeId::I64, u128::from(i));
                    let p = if i == 0 { sa } else { fb.ptr_offset(sa, off) };
                    let b = fb.const_int(TypeId::I8, u128::from(0x40 + i));
                    fb.store(p, b, 1);
                }
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let c32 = fb.const_int(TypeId::I64, 32);
                let sa1 = fb.ptr_offset(sa, c1);
                let sb1 = fb.ptr_offset(sb, c1);
                if memcpy_first {
                    fb.memcpy(sb1, sa1, c31, 1, false);
                    fb.store(sb, tag, 1);
                } else {
                    fb.store(sb, tag, 1);
                    fb.memcpy(sb1, sa1, c31, 1, false);
                }
                fb.memcpy(final_dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let before = mb.finish();
            let mut direct_after = before.clone();
            {
                let f = direct_after.defined_func_mut(fid).unwrap();
                let (escapes, live, _) = compute_escape_map_with_live(f, None);
                let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
                assert!(forward_staging_slot_memcpys(f, 8, false, &live, &traced.0, &traced.1));
                wz_ir::verify_module(&direct_after).unwrap();
                let f = direct_after.defined_func(fid).unwrap();
                let memcpys: Vec<u128> = f
                    .block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
                    .filter_map(|iid| {
                        let ops = f.inst_raw_operands(&f.insts[iid.index()]);
                        const_int_of(f, ValueId::new(ops[2])).map(|(c, _)| c)
                    })
                    .collect();
                assert_eq!(memcpys, vec![31], "tag+payload forwarding must emit single 31B Memcpy");
            }

            let mut after = before.clone();
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let init = vec![0x99u8; 32];
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let bp = ib.memory_mut().alloc_external(&init, 8, true);
            ib.run(fid, &[InterpValue::int(0x07, 8), InterpValue::Ptr(bp)])
                .unwrap();
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let ap = ia.memory_mut().alloc_external(&init, 8, true);
            ia.run(fid, &[InterpValue::int(0x07, 8), InterpValue::Ptr(ap)])
                .unwrap();
            let b_bytes = ib.memory_mut().read_alloc_bytes(bp.alloc.unwrap()).unwrap();
            let a_bytes = ia.memory_mut().read_alloc_bytes(ap.alloc.unwrap()).unwrap();
            assert_eq!(a_bytes, b_bytes);
            assert_eq!(a_bytes[0], 0x07);
            for (i, &byte) in a_bytes.iter().enumerate().take(32).skip(1) {
                assert_eq!(byte, 0x40 + i as u8);
            }
        }

        // Pattern 2 end-to-end with memset-initialized `src_a` (empty `slot_slices`):
        // must collapse staging slot AND scalarize the 31B payload into exactly 4xI64 loads.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "staging_tag_payload_4xi64",
                vec![TypeId::I8, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let tag = fb.param(0);
                let final_dst = fb.param(1);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let z = fb.const_int(TypeId::I8, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memset(sa, z, c32, 8, false);
                let sa1 = fb.ptr_offset(sa, c1);
                let sb1 = fb.ptr_offset(sb, c1);
                fb.store(sb, tag, 1);
                fb.memcpy(sb1, sa1, c31, 1, false);
                fb.memcpy(final_dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let mut analyses = FunctionAnalysisCache::default();
            let snap = after.clone();
            SroaMem2RegPass
                .run(after.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut analyses)
                .unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            let load_tys: Vec<Option<TypeId>> = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .map(|iid| f.value_type(f.insts[iid.index()].result))
                .collect();
            let i64_store_count = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| {
                    let inst = f.insts[iid.index()];
                    inst.op == Opcode::Store
                        && f.inst_raw_operands(&inst)
                            .get(1)
                            .and_then(|&v| f.value_type(ValueId::new(v)))
                            == Some(TypeId::I64)
                })
                .count();
            let has_memcpy = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy);
            assert!(
                !has_memcpy && load_tys.is_empty() && i64_store_count == 4,
                "tag+payload staging copy on memset-initialized 32B src must scalarize to 4xI64 const stores with zero loads/memcpys (loads={load_tys:?}, i64_stores={i64_store_count}, has_memcpy={has_memcpy})"
            );

            let init = vec![0x99u8; 32];
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let bp = ib.memory_mut().alloc_external(&init, 8, true);
            ib.run(fid, &[InterpValue::int(0x0B, 8), InterpValue::Ptr(bp)])
                .unwrap();
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let ap = ia.memory_mut().alloc_external(&init, 8, true);
            ia.run(fid, &[InterpValue::int(0x0B, 8), InterpValue::Ptr(ap)])
                .unwrap();
            assert_eq!(
                ia.memory_mut().read_alloc_bytes(ap.alloc.unwrap()).unwrap(),
                ib.memory_mut().read_alloc_bytes(bp.alloc.unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn sroa_staging_slot_forwarding_rejects_unsound_cases() {
        let assert_not_forwarded = |module: &wz_ir::Module, fid: wz_ir::FuncId, label: &str| {
            let mut m = module.clone();
            let f = m.defined_func_mut(fid).unwrap();
            let (escapes, live, _) = compute_escape_map_with_live(f, None);
            let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
            let did = forward_staging_slot_memcpys(f, 8, false, &live, &traced.0, &traced.1);
            wz_ir::verify_module(&m).unwrap();
            assert!(!did, "{label}: staging-slot forwarding must NOT fire");
        };

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1) Volatile Memcpy.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("neg_vol", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let dst = fb.param(0);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, sa, c32, 8, true);
                fb.memcpy(dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "volatile memcpy");
        }

        // 2) Intervening aliasing Store to src_a (also verified in Interpreter).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("neg_alias_store", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let dst = fb.param(0);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let z = fb.const_int(TypeId::I8, 0);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memset(sa, z, c32, 8, false);
                let old_v = fb.const_int(TypeId::I64, 11);
                fb.store(sa, old_v, 8);
                fb.memcpy(sb, sa, c32, 8, false);
                let new_v = fb.const_int(TypeId::I64, 99);
                fb.store(sa, new_v, 8);
                fb.memcpy(dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let m = mb.finish();
            assert_not_forwarded(&m, fid, "intervening aliasing write");
            let mut it = wz_ir::Interpreter::new(&m, InterpConfig::default());
            let p = it.memory_mut().alloc_external(&[0u8; 32], 8, true);
            it.run(fid, &[InterpValue::Ptr(p)]).unwrap();
            let bytes = it.memory_mut().read_alloc_bytes(p.alloc.unwrap()).unwrap();
            assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), 11);
        }

        // 3) slot_b read twice.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_read_twice",
                vec![TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let d1 = fb.param(0);
                let d2 = fb.param(1);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, sa, c32, 8, false);
                fb.memcpy(d1, sb, c32, 8, false);
                fb.memcpy(d2, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "slot_b read twice");
        }

        // 4) Non-NoEscape src_a (param pointer) -> final_dst (param pointer) that could alias.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_may_alias_params",
                vec![TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let src_p = fb.param(0);
                let dst_p = fb.param(1);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sb = fb.addr_of_slot(slot_b);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, src_p, c32, 8, false);
                fb.memcpy(dst_p, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "param->slot_b->param may alias");
        }

        // 5) Intervening Call between write and read.
        {
            let mut mb = ModuleBuilder::new(target);
            let callee = mb.declare_extern(
                "opaque_fn",
                wz_ir::Signature::new(vec![], vec![], CallingConv::C),
            );
            let fid = mb.declare_function("neg_call", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let dst = fb.param(0);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, sa, c32, 8, false);
                fb.call(callee, &[], TypeId::VOID, None, None);
                fb.memcpy(dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "intervening call");
        }

        // 6) Pattern 2 with param src_a_off -> param final_dst that could alias.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_tag_payload_param_alias",
                vec![TypeId::I8, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let tag = fb.param(0);
                let src_p = fb.param(1);
                let dst_p = fb.param(2);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sb = fb.addr_of_slot(slot_b);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c31 = fb.const_int(TypeId::I64, 31);
                let c32 = fb.const_int(TypeId::I64, 32);
                let sp1 = fb.ptr_offset(src_p, c1);
                let sb1 = fb.ptr_offset(sb, c1);
                fb.store(sb, tag, 1);
                fb.memcpy(sb1, sp1, c31, 1, false);
                fb.memcpy(dst_p, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "tag+payload param->param may alias");
        }

        // 7) LifetimeStart(slot_b) between write and read.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_lifetime_reset",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let dst = fb.param(0);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(sb, sa, c32, 8, false);
                fb.lifetime_start(slot_b);
                fb.memcpy(dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            assert_not_forwarded(&mb.finish(), fid, "intervening LifetimeStart(slot_b)");
        }
    }

    #[test]
    fn sroa_forwards_call_and_invoke_sret_staging_slots_and_padding_gap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive 1: Call `sret_tmp` -> Memcpy(caller_sret, sret_tmp, 32)
        {
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("build_value", sret_sig.clone());
            let fid = mb.declare_function_with_meta(
                "fwd_call_sret",
                sret_sig,
                wz_ir::FunctionMeta::new(target.features),
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let x = fb.param(1);
                let tmp = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.call(callee, &[tp, x], TypeId::VOID, None, None);
                fb.memcpy(out, tp, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy),
                "Call sret staging copy into caller sret must be eliminated"
            );
            let call_iid = f
                .block_insts(BlockId::new(0))
                .find(|&iid| f.insts[iid.index()].op == Opcode::Call)
                .unwrap();
            let arg0 = ValueId::new(f.inst_raw_operands(&f.insts[call_iid.index()])[0]);
            assert_eq!(arg0, f.params[0], "Call sret arg must be rewritten directly to caller sret param");
        }

        // Positive 2: Invoke `sret_tmp` -> normal_bb Memcpy(dst_slot, sret_tmp, 32), unwind_bb untouched
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("build_value_throw", sret_sig);
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "fwd_invoke_sret",
                wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let (bb_norm, bb_unwind);
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let tmp = fb.create_slot(32, 8);
                let dst = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                bb_norm = fb.create_block();
                bb_unwind = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp);
                fb.invoke(callee, &[tp, x], TypeId::VOID, bb_norm, bb_unwind, None, None);

                fb.switch_to_block(bb_norm);
                // Intentionally define `dp` AFTER the invoke to verify freshly materialized AddrOfSlot.
                let dp = fb.addr_of_slot(dst);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(dp, tp, c32, 8, false);
                let v = fb.load(dp, TypeId::I64, 8);
                fb.ret(&[v]);

                fb.switch_to_block(bb_unwind);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let (_, ex) = fb.landingpad(lpad_ty, pers, true, vec![]);
                fb.resume(ex);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(bb_norm)
                    .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy),
                "Invoke sret staging copy into NoEscape dst slot must be eliminated"
            );
            let _ = bb_unwind;
        }

        // Negative: Invoke where `unwind_bb` reads `dst_slot` MUST NOT forward!
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("build_value_throw2", sret_sig);
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "neg_invoke_sret_unwind_reads_dst",
                wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let bb_norm;
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let tmp = fb.create_slot(32, 8);
                let dst = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                bb_norm = fb.create_block();
                let bb_unwind = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp);
                let dp = fb.addr_of_slot(dst);
                fb.store(dp, x, 8);
                fb.invoke(callee, &[tp, x], TypeId::VOID, bb_norm, bb_unwind, None, None);

                fb.switch_to_block(bb_norm);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(dp, tp, c32, 8, false);
                let v = fb.load(dp, TypeId::I64, 8);
                fb.ret(&[v]);

                fb.switch_to_block(bb_unwind);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let (_, _ex) = fb.landingpad(lpad_ty, pers, true, vec![]);
                let saved = fb.load(dp, TypeId::I64, 8);
                fb.ret(&[saved]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let inv_iid = f
                .block_insts(BlockId::new(0))
                .find(|&iid| f.insts[iid.index()].op == Opcode::Invoke)
                .unwrap();
            let sret_arg = ValueId::new(f.inst_raw_operands(&f.insts[inv_iid.index()])[2]);
            let sret_def = f.insts[f.value_meta(sret_arg).unwrap().def as usize];
            assert_eq!(sret_def.op, Opcode::AddrOfSlot);
            assert_eq!(
                SlotId::new(f.inst_raw_operands(&sret_def)[0]),
                SlotId::new(0),
                "Invoke sret must NOT forward into dst_slot observed on unwind path"
            );
        }

        // Positive 3: Tag+padding+payload (tag I8 at 0, payload 24B at 8, total 32B)
        // forwards when `allow_uninit_padding_gap == true` and stays untouched when `false`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "staging_value_padding_gap",
                vec![TypeId::I8, TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let tag = fb.param(0);
                let final_dst = fb.param(1);
                let src_a = fb.create_slot(32, 8);
                let slot_b = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let sa = fb.addr_of_slot(src_a);
                let sb = fb.addr_of_slot(slot_b);
                let z = fb.const_int(TypeId::I8, 0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c24 = fb.const_int(TypeId::I64, 24);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memset(sa, z, c32, 8, false);
                let sa8 = fb.ptr_offset(sa, c8);
                let sb8 = fb.ptr_offset(sb, c8);
                fb.store(sb, tag, 1);
                fb.memcpy(sb8, sa8, c24, 8, false);
                fb.memcpy(final_dst, sb, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let base = mb.finish();

            let mut m_strict = base.clone();
            {
                let f = m_strict.defined_func_mut(fid).unwrap();
                let (escapes, live, _) = compute_escape_map_with_live(f, None);
                let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
                assert!(!forward_staging_slot_memcpys(f, 8, false, &live, &traced.0, &traced.1));
            }
            let mut m_native = base;
            {
                let f = m_native.defined_func_mut(fid).unwrap();
                let (escapes, live, _) = compute_escape_map_with_live(f, None);
                let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
                assert!(forward_staging_slot_memcpys(f, 8, true, &live, &traced.0, &traced.1));
            }
            wz_ir::verify_module(&m_native).unwrap();
        }

        // Negative 2: Intervening `Memcpy(out_param, dst_slot, 32)` (`std::mem::replace`)
        // reads `dst_slot` as `w_src` between Call and staging Memcpy -> must NOT forward!
        {
            let mut mb = ModuleBuilder::new(target);
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("build_replacement", sret_sig);
            let fid = mb.declare_function(
                "neg_mem_replace_w_src",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out_param = fb.param(0);
                let x = fb.param(1);
                let tmp = fb.create_slot(32, 8);
                let dst = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp);
                let dp = fb.addr_of_slot(dst);
                let caa = fb.const_int(TypeId::I8, 0xAA);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memset(dp, caa, c32, 8, false);
                fb.call(callee, &[tp, x], TypeId::VOID, None, None);
                fb.memcpy(out_param, dp, c32, 8, false);
                fb.memcpy(dp, tp, c32, 8, false);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            );
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let call_iid = f
                .block_insts(BlockId::new(0))
                .find(|&iid| f.insts[iid.index()].op == Opcode::Call)
                .unwrap();
            let arg0 = ValueId::new(f.inst_raw_operands(&f.insts[call_iid.index()])[0]);
            let def = f.insts[f.value_meta(arg0).unwrap().def as usize];
            assert_eq!(def.op, Opcode::AddrOfSlot);
            assert_eq!(
                SlotId::new(f.inst_raw_operands(&def)[0]),
                SlotId::new(0),
                "intervening Memcpy reading dst_slot as w_src must block sret forwarding"
            );
        }

        // Negative 3: Invoke sret into CallerSret when unwind_bb catches and returns normally.
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let sret_sig = wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            )
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN]);
            let callee = mb.declare_extern("build_may_throw_sret", sret_sig.clone());
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta("neg_caller_sret_catch_ret", sret_sig, meta);
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let x = fb.param(1);
                let tmp = fb.create_slot(32, 8);
                let bb0 = fb.create_block();
                let bb_norm = fb.create_block();
                let bb_unwind = fb.create_block();
                fb.switch_to_block(bb0);
                let tp = fb.addr_of_slot(tmp);
                fb.store(out, x, 8);
                fb.invoke(callee, &[tp, x], TypeId::VOID, bb_norm, bb_unwind, None, None);

                fb.switch_to_block(bb_norm);
                let c32 = fb.const_int(TypeId::I64, 32);
                fb.memcpy(out, tp, c32, 8, false);
                fb.ret(&[]);

                fb.switch_to_block(bb_unwind);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let (_, _) = fb.landingpad(lpad_ty, pers, true, vec![]);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            );
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let inv_iid = f
                .block_insts(BlockId::new(0))
                .find(|&iid| f.insts[iid.index()].op == Opcode::Invoke)
                .unwrap();
            let sret_arg = ValueId::new(f.inst_raw_operands(&f.insts[inv_iid.index()])[2]);
            assert_ne!(
                sret_arg, f.params[0],
                "CallerSret must NOT be forwarded across Invoke when unwind path catches and returns"
            );
        }
    }

    #[test]
    fn sroa_promotes_enumerate_into_iter_2_element_array_to_ssa() {
        // Models Rust's `for (i, v) in [a, b].into_iter().enumerate()` layout on a 32-byte slot:
        //   [0..8]  alive.start (i64, starts 0, increments +1)
        //   [8..16] alive.end   (i64, constant 2)
        //   [16..18] data       ([i8; 2] dynamic runtime values a, b)
        //   [24..32] count      (i64, starts 0, increments +1)
        // Promoting the bounded dynamic byte load to `Select(idx == 0, v0, v1)` must allow
        // SROA + mem2reg to eliminate ALL stack loads/stores on the 32-byte slot in one pass.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "iter_enum_2",
            vec![TypeId::I8, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let iter_slot = fb.create_slot(32, 8);
            let acc_slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            let bb_hdr = fb.create_block();
            let bb_body = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c17 = fb.const_int(TypeId::I64, 17);
            let c24 = fb.const_int(TypeId::I64, 24);
            fb.lifetime_start(iter_slot);
            let sp = fb.addr_of_slot(iter_slot);
            fb.store(sp, c0, 8);
            let p_end = fb.ptr_offset(sp, c8);
            fb.store(p_end, c2, 8);
            let p_d0 = fb.ptr_offset(sp, c16);
            fb.store(p_d0, a, 1);
            let p_d1 = fb.ptr_offset(sp, c17);
            fb.store(p_d1, b, 1);
            let p_cnt = fb.ptr_offset(sp, c24);
            fb.store(p_cnt, c0, 8);
            let ap = fb.addr_of_slot(acc_slot);
            fb.store(ap, c0, 8);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let sp_h = fb.addr_of_slot(iter_slot);
            let start = fb.load(sp_h, TypeId::I64, 8);
            let p_end_h = fb.ptr_offset(sp_h, c8);
            let end = fb.load(p_end_h, TypeId::I64, 8);
            let has_more = fb.icmp(ICmpPred::Ult, start, end);
            fb.branch(has_more, bb_body, bb_exit);

            fb.switch_to_block(bb_body);
            let next_start = fb.add(start, c1);
            fb.store(sp_h, next_start, 8);
            let data_base = fb.ptr_offset(sp_h, c16);
            let elem_ptr = fb.ptr_offset(data_base, start);
            let elem = fb.load(elem_ptr, TypeId::I8, 1);
            let p_cnt_b = fb.ptr_offset(sp_h, c24);
            let cnt = fb.load(p_cnt_b, TypeId::I64, 8);
            let next_cnt = fb.add(cnt, c1);
            fb.store(p_cnt_b, next_cnt, 8);
            let elem64 = fb.cast(Opcode::ZExt, elem, TypeId::I64);
            let weighted = fb.add(elem64, cnt);
            let cur_acc = fb.load(ap, TypeId::I64, 8);
            let new_acc = fb.add(cur_acc, weighted);
            fb.store(ap, new_acc, 8);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_exit);
            fb.lifetime_end(iter_slot);
            let res = fb.load(ap, TypeId::I64, 8);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        let before = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
            .run(
                fid,
                &[
                    wz_ir::interp::InterpValue::int(10, 8),
                    wz_ir::interp::InterpValue::int(20, 8),
                ],
            )
            .unwrap();
        let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            target,
        ));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let after = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
            .run(
                fid,
                &[
                    wz_ir::interp::InterpValue::int(10, 8),
                    wz_ir::interp::InterpValue::int(20, 8),
                ],
            )
            .unwrap();
        assert_eq!(before.status, after.status);
        assert_eq!(
            after.status,
            wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(31)])
        );
        let f = m.defined_func(fid).unwrap();
        let live_mem: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
            .count();
        assert_eq!(
            live_mem, 0,
            "Enumerate<IntoIter<[i8; 2]>> must promote completely to SSA with zero Load/Store"
        );
    }

    #[test]
    fn sroa_skips_small_dyn_array_promotion_when_element_uninit() {
        // Soundness test: if element [1] is uninitialized on a path reaching the dynamic load,
        // `promote_small_dyn_array_loads` must NOT speculate a load of element [1].
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "uninit_elem_neg",
            vec![TypeId::I8, TypeId::I1],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let cond = fb.param(1);
            let slot = fb.create_slot(2, 1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(slot);
            // Only initialize byte 0; byte 1 is uninitialized!
            fb.store(sp, a, 1);
            let idx = fb.cast(Opcode::ZExt, cond, TypeId::I64);
            let p = fb.ptr_offset(sp, idx);
            let v = fb.load(p, TypeId::I8, 1);
            fb.ret(&[v]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            target,
        ));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        // Executing with cond = false (index 0) must still succeed without trapping on byte 1.
        let out = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
            .run(
                fid,
                &[
                    wz_ir::interp::InterpValue::int(42, 8),
                    wz_ir::interp::InterpValue::bool_val(false),
                ],
            )
            .unwrap();
        assert_eq!(
            out.status,
            wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::int(42, 8)])
        );
        let f = m.defined_func(fid).unwrap();
        let loads: usize = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 1, "must not speculate load of uninitialized element [1]");
    }

    #[test]
    fn sroa_dyn_array_load_does_not_miscompile_non_exit_ne_guard() {
        // Soundness test for `i != bc` non-exit guard:
        //   for i in 0..4 { if i != 2 { sum += arr[i]; } }
        // `i` is `Phi(0, i + 1)` and `arr[i]` is dominated by `i != 2`, which does NOT exit
        // the loop. `promote_small_dyn_array_loads` must NOT infer `i < 2` (which would
        // silently miscompile `arr[3]` as `arr[1]`).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Case 1: Phi induction counter with inner `if i != 2 { sum += arr[i]; }`.
        let phi_fid = mb.declare_function(
            "non_exit_ne_phi",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(phi_fid);
            let a0 = fb.param(0);
            let a1 = fb.param(1);
            let a2 = fb.param(2);
            let a3 = fb.param(3);
            let slot = fb.create_slot(32, 8);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let load_bb = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            fb.store(sp, a0, 8);
            let p1 = fb.ptr_offset(sp, c8);
            fb.store(p1, a1, 8);
            let p2 = fb.ptr_offset(sp, c16);
            fb.store(p2, a2, 8);
            let p3 = fb.ptr_offset(sp, c24);
            fb.store(p3, a3, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (s_id, s_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let in_range = fb.icmp(ICmpPred::Ult, i_val, c4);
            fb.branch(in_range, body, exit);

            fb.switch_to_block(body);
            let ne2 = fb.icmp(ICmpPred::Ne, i_val, c2);
            fb.branch(ne2, load_bb, latch);

            fb.switch_to_block(load_bb);
            let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c3);
            let elem_p = fb.ptr_offset(sp, byte_off);
            let elem = fb.load(elem_p, TypeId::I64, 8);
            let s_added = fb.binop(Opcode::Add, InstFlags::NONE, s_val, elem);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, s_next) = fb.phi(TypeId::I64, &[(body, s_val), (load_bb, s_added)]);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, latch, i_next);
            fb.add_phi_incoming(s_id, latch, s_next);

            fb.switch_to_block(exit);
            fb.ret(&[s_val]);
            fb.finish();
        }

        // Case 2: `if cond { continue; } if i == 2 { break; } sum += arr[i];`
        // Even though `i == 2` exits the loop, the `continue` path bypasses it and steps `i`
        // to `3`, so `i < 2` is NOT guaranteed at `arr[i]`.
        let cont_fid = mb.declare_function(
            "continue_bypass_ne_phi",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cont_fid);
            let a0 = fb.param(0);
            let a1 = fb.param(1);
            let a2 = fb.param(2);
            let a3 = fb.param(3);
            let slot = fb.create_slot(32, 8);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let check_skip = fb.create_block();
            let check_break = fb.create_block();
            let load_bb = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            fb.store(sp, a0, 8);
            let p1 = fb.ptr_offset(sp, c8);
            fb.store(p1, a1, 8);
            let p2 = fb.ptr_offset(sp, c16);
            fb.store(p2, a2, 8);
            let p3 = fb.ptr_offset(sp, c24);
            fb.store(p3, a3, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (s_id, s_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let in_range = fb.icmp(ICmpPred::Ult, i_val, c4);
            fb.branch(in_range, check_skip, exit);

            fb.switch_to_block(check_skip);
            // Skip directly to latch when `i == 2`, bypassing `check_break`.
            let is_two = fb.icmp(ICmpPred::Eq, i_val, c2);
            fb.branch(is_two, latch, check_break);

            fb.switch_to_block(check_break);
            let ne2 = fb.icmp(ICmpPred::Ne, i_val, c2);
            fb.branch(ne2, load_bb, exit);

            fb.switch_to_block(load_bb);
            let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c3);
            let elem_p = fb.ptr_offset(sp, byte_off);
            let elem = fb.load(elem_p, TypeId::I64, 8);
            let s_added = fb.binop(Opcode::Add, InstFlags::NONE, s_val, elem);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, s_next) = fb.phi(TypeId::I64, &[(check_skip, s_val), (load_bb, s_added)]);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, latch, i_next);
            fb.add_phi_incoming(s_id, latch, s_next);

            fb.switch_to_block(exit);
            fb.ret(&[s_val]);
            fb.finish();
        }

        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let args = [
            wz_ir::interp::InterpValue::i64(10),
            wz_ir::interp::InterpValue::i64(20),
            wz_ir::interp::InterpValue::i64(300),
            wz_ir::interp::InterpValue::i64(4000),
        ];
        // Expected: arr[0] + arr[1] + arr[3] = 10 + 20 + 4000 = 4030 (NOT 10 + 20 + 20 = 50!).
        for fid in [phi_fid, cont_fid] {
            let mut m_opt = m.clone();
            let before =
                wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                    .run(fid, &args)
                    .unwrap();
            assert_eq!(
                before.status,
                wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(4030)])
            );
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m_opt, None).unwrap();
            wz_ir::verify_module(&m_opt).unwrap();
            let after =
                wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                    .run(fid, &args)
                    .unwrap();
            assert_eq!(
                before.status, after.status,
                "SROA must not miscompile non-exit `i != 2` or `continue`-bypassed guard"
            );
        }
    }

    #[test]
    fn sroa_dyn_array_load_rejects_memset_overwriting_counter_or_bound() {
        // Soundness test: `Memset` overwriting the `end` bound field (Case 1) or the `start`
        // counter field (Case 2) must invalidate `resolve_const_bound` / monotonic counter
        // proofs in `promote_small_dyn_array_loads`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Case 1: Slot layout `{ start: u64 @0, end: u64 @8, data: [i8; 4] @16 }`.
        // Store `end = 2`, then `memset(&end, 3, 1)` -> on little-endian, `end` becomes `3`!
        // Loop `while start != end` reads `data[0..3]`. If `Memset` were ignored, SROA would
        // think `end == 2` and miscompile `data[2]` as `data[1]`.
        let bound_fid = mb.declare_function(
            "memset_overwrites_bound",
            vec![TypeId::I8, TypeId::I8, TypeId::I8, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(bound_fid);
            let a0 = fb.param(0);
            let a1 = fb.param(1);
            let a2 = fb.param(2);
            let a3 = fb.param(3);
            let slot = fb.create_slot(24, 8);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c17 = fb.const_int(TypeId::I64, 17);
            let c18 = fb.const_int(TypeId::I64, 18);
            let c19 = fb.const_int(TypeId::I64, 19);
            let fill3 = fb.const_int(TypeId::I8, 3);
            fb.store(sp, c0, 8);
            let end_p = fb.ptr_offset(sp, c8);
            fb.store(end_p, c2, 8);
            // Overwrite low byte of `end` with 3 via `Memset` -> `end` becomes 3!
            fb.memset(end_p, fill3, c1, 1, false);
            let d0 = fb.ptr_offset(sp, c16);
            fb.store(d0, a0, 1);
            let d1 = fb.ptr_offset(sp, c17);
            fb.store(d1, a1, 1);
            let d2 = fb.ptr_offset(sp, c18);
            fb.store(d2, a2, 1);
            let d3 = fb.ptr_offset(sp, c19);
            fb.store(d3, a3, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let cur_s = fb.load(sp, TypeId::I64, 8);
            let cur_e = fb.load(end_p, TypeId::I64, 8);
            let done = fb.icmp(ICmpPred::Eq, cur_s, cur_e);
            fb.branch(done, exit, body);

            fb.switch_to_block(body);
            let next_s = fb.binop(Opcode::Add, InstFlags::NONE, cur_s, c1);
            fb.store(sp, next_s, 8);
            let elem_p = fb.ptr_offset(d0, cur_s);
            let b = fb.load(elem_p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc_val, b64);
            fb.jump(hdr);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc_val]);
            fb.finish();
        }

        // Case 2: `Memset` overwrites `start` with `3` before checking `start != 2` (with
        // secondary exit `start < 4`), so the loop reads `data[3]`. If `Memset` were ignored,
        // `is_loop_exit_monotonic_zero_step_one` would think `start < 2` and miscompile `data[3]`.
        let ctr_fid = mb.declare_function(
            "memset_overwrites_counter",
            vec![TypeId::I8, TypeId::I8, TypeId::I8, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(ctr_fid);
            let a0 = fb.param(0);
            let a1 = fb.param(1);
            let a2 = fb.param(2);
            let a3 = fb.param(3);
            let slot = fb.create_slot(24, 8);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let guard = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c17 = fb.const_int(TypeId::I64, 17);
            let c18 = fb.const_int(TypeId::I64, 18);
            let c19 = fb.const_int(TypeId::I64, 19);
            let fill3 = fb.const_int(TypeId::I8, 3);
            fb.store(sp, c0, 8);
            // Overwrite low byte of `start` with 3 via `Memset` -> `start` starts at 3!
            fb.memset(sp, fill3, c1, 1, false);
            let d0 = fb.ptr_offset(sp, c16);
            fb.store(d0, a0, 1);
            let d1 = fb.ptr_offset(sp, c17);
            fb.store(d1, a1, 1);
            let d2 = fb.ptr_offset(sp, c18);
            fb.store(d2, a2, 1);
            let d3 = fb.ptr_offset(sp, c19);
            fb.store(d3, a3, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let cur_s = fb.load(sp, TypeId::I64, 8);
            let in_bounds = fb.icmp(ICmpPred::Ult, cur_s, c4);
            fb.branch(in_bounds, guard, exit);

            fb.switch_to_block(guard);
            let is_two = fb.icmp(ICmpPred::Eq, cur_s, c2);
            fb.branch(is_two, exit, body);

            fb.switch_to_block(body);
            let next_s = fb.binop(Opcode::Add, InstFlags::NONE, cur_s, c1);
            fb.store(sp, next_s, 8);
            let elem_p = fb.ptr_offset(d0, cur_s);
            let b = fb.load(elem_p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc_val, b64);
            fb.jump(hdr);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc_val]);
            fb.finish();
        }

        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let args = [
            wz_ir::interp::InterpValue::int(5, 8),
            wz_ir::interp::InterpValue::int(11, 8),
            wz_ir::interp::InterpValue::int(29, 8),
            wz_ir::interp::InterpValue::int(73, 8),
        ];
        // Case 1 expected: 5 + 11 + 29 = 45. Case 2 expected: 73.
        for (fid, expected) in [(bound_fid, 45i64), (ctr_fid, 73i64)] {
            let mut m_opt = m.clone();
            let before =
                wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                    .run(fid, &args)
                    .unwrap();
            assert_eq!(
                before.status,
                wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(
                    expected
                )])
            );
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(SroaMem2RegPass);
            pipe.run_module(&mut m_opt, None).unwrap();
            wz_ir::verify_module(&m_opt).unwrap();
            let after =
                wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                    .run(fid, &args)
                    .unwrap();
            assert_eq!(
                before.status, after.status,
                "Memset overwriting counter/bound field must not cause miscompilation"
            );
        }
    }

    #[test]
    fn fold_const_init_slot_loads_handles_64_byte_slot() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "const_init_64b_slot",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let slot = fb.create_slot(64, 16);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(slot);
            let zb = fb.const_zero(TypeId::I8);
            let c64 = fb.const_int(TypeId::I64, 64);
            let off32 = fb.const_int(TypeId::I64, 32);
            let val = fb.const_int(TypeId::I8, 0x5a);
            fb.memset(sp, zb, c64, 16, false);
            let p32 = fb.ptr_offset(sp, off32);
            fb.store(p32, val, 1);
            let l0 = fb.load(sp, TypeId::I64, 8);
            let l32 = fb.load(p32, TypeId::I8, 1);
            let l32_64 = fb.cast(Opcode::ZExt, l32, TypeId::I64);
            let sum = fb.add(l0, l32_64);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            target,
        ));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 0, "64B const-init slot loads must fold to constants");
        let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
            .run(fid, &[])
            .unwrap();
        assert_eq!(
            res.status,
            wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(0x5a)])
        );
    }
}
