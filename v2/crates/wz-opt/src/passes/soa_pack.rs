//! `-O3` Co-Allocated Narrow Array SoA-to-Packed-AoS Fusion (`CoAllocatedArrayPackPass`).
//!
//! When two non-escaping local zero-initialized `i64`-strided heap buffers `A` and `B`
//! share the exact same dynamic element count `n` (`n * 8` bytes each) and every value
//! stored into `A` and `B` is provably in `0..=u32::MAX` (via constants, `ZExt` from
//! `<= 32` bits, `And` masks `<= u32::MAX`, `LShr >= 32`, `Phi`/`Select`, self-loads,
//! or dominated unsigned `<` / `<=` comparisons against a `u32`-bounded / self-loaded value),
//! this pass fuses `A` and `B` into `A`'s single `n * 8`-byte buffer as packed `(u32, u32)`
//! pairs (`A[i]` at `+0`, `B[i]` at `+4`), eliminates `B`'s allocation/deallocation, and
//! coalesces adjacent same-block `(A[i], B[i])` writes into a single 64-bit store.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, ICmpPred, InstFlags, InstId, Module, Opcode, StackSlot, TypeId,
    ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{
    AllocatorKind, CfgInfo, DomTree, EffectKind, classify_callee_allocator, classify_inst_effect,
};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::heap_buf::{
    LocalAllocRoot, call_arg_slice, collect_live_insts, extract_mul_by_8,
    find_local_i64_alloc_roots, insert_const_before, insert_val_inst_before,
    insert_void_inst_before, inst_uses_any, invert_pred, is_dealloc_only_vec_drop_glue,
    slot_and_const_offset,
};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, replace_all_uses_with, replace_use_in_inst,
    unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[cfg(test)]
#[path = "soa_pack_tests.rs"]
mod tests;

const U32_MAX: u128 = u32::MAX as u128;

/// Fuses co-allocated non-escaping `u32`-bounded `i64` heap arrays into packed `(u32, u32)` pairs.
pub struct CoAllocatedArrayPackPass;

impl FunctionPass for CoAllocatedArrayPackPass {
    fn name(&self) -> &'static str {
        "soa-array-pack"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        if func.blocks.is_empty() || func.aux_calls.len() < 2 {
            return Ok(PreservedAnalyses::ALL);
        }
        // Fast O(aux_calls) gate: need at least two AllocZeroed calls.
        let zeroed_count = func
            .aux_calls
            .iter()
            .filter(|cd| {
                matches!(
                    cd.target,
                    CallTarget::Direct(cid)
                        if classify_callee_allocator(module, cid)
                            == Some(AllocatorKind::AllocZeroed)
                )
            })
            .count();
        if zeroed_count < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut any_changed = false;
        for _ in 0..4 {
            if pack_one_pair(func, module) {
                func.recompute_cfg();
                prune_dead_blocks_and_eh_pads(func);
                func.recompute_cfg();
                any_changed = true;
            } else {
                break;
            }
        }
        if any_changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Clone)]
struct ElemAccess {
    iid: InstId,
    bb: BlockId,
    elem_ptr: ValueId,
    byte_off: ValueId,
    val: Option<ValueId>, // Some(stored_val) for Store, None for Load
}

#[derive(Clone)]
struct VecSplatStore {
    iid: InstId,
    bb: BlockId,
    ptr: ValueId,
    base_byte_off: ValueId,
    extra_const_off: u64,
    scalar_val: ValueId,
}

#[derive(Clone)]
struct ColdRefUse {
    call_iid: InstId,
    elem_ptr: ValueId,
    byte_off: ValueId,
}

struct AnalyzedBuffer {
    root: LocalAllocRoot,
    loads: Vec<ElemAccess>,
    stores: Vec<ElemAccess>,
    vec_splat_stores: Vec<VecSplatStore>,
    cold_refs: Vec<ColdRefUse>,
    dealloc_iids: Vec<InstId>,
    drop_glue_iids: Vec<InstId>,
    load_vals: FxHashSet<ValueId>,
    elem_ptrs: FxHashSet<ValueId>,
}

/// Returns `true` if `byte_off` is an 8-byte aligned element offset (`const k*8` or `idx * 8`).
fn is_8byte_element_offset(func: &Function, byte_off: ValueId) -> bool {
    if let Some((c, _)) = const_int_of(func, byte_off) {
        return c % 8 == 0;
    }
    extract_mul_by_8(func, byte_off).is_some()
}

/// Checks whether a `Call`/`Invoke` is a cold noreturn panic/assert helper that only reads
/// `arg_ptr` (never mutates or retains it).
fn is_cold_readonly_panic_call(func: &Function, module: &Module, iid: InstId) -> bool {
    let inst = func.insts[iid.index()];
    let bb = func.inst_links[iid.index()].block;
    if !func.blocks[bb.index()].cold {
        return false;
    }
    // For Invoke, normal continuation must be `Unreachable`.
    if inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&inst);
        if ops.is_empty() {
            return false;
        }
        let normal_bb = BlockId::new(ops[0]);
        let first = func.blocks[normal_bb.index()].first_inst;
        if !first.is_valid() || func.insts[first.index()].op != Opcode::Unreachable {
            return false;
        }
    } else if inst.op == Opcode::Call {
        let next = func.inst_links[iid.index()].next;
        if !next.is_valid() || func.insts[next.index()].op != Opcode::Unreachable {
            return false;
        }
    } else {
        return false;
    }
    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(cid) = cd.target else {
        return false;
    };
    let name = module
        .defined_func(cid)
        .map(|f| f.name.as_str())
        .or_else(|| module.extern_func(cid).map(|f| f.name.as_str()))
        .unwrap_or("");
    name.contains("assert_failed") || name.contains("panicking")
}

/// Checks if storing `base_ptr` into `dst_ptr` is strictly reconstructing a local 24-byte `Vec`
/// slot whose ONLY escaping uses are `is_dealloc_only_vec_drop_glue` calls.
fn match_drop_glue_slot_store(
    func: &Function,
    module: &Module,
    live: &[InstId],
    dst_ptr: ValueId,
    drop_glue_out: &mut Vec<InstId>,
) -> bool {
    let Some((slot, _)) = slot_and_const_offset(func, dst_ptr) else {
        return false;
    };
    let mut slot_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || slot_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let matched = (inst.op == Opcode::AddrOfSlot
                && ops.first().copied() == Some(slot.raw()))
                || (matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && ops
                        .first()
                        .is_some_and(|&w| slot_ptrs.contains(&ValueId::new(w))));
            if matched {
                slot_ptrs.insert(inst.result);
                progress = true;
            }
        }
    }
    if slot_ptrs.is_empty() {
        return false;
    }
    let mut found_drop = false;
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && slot_ptrs.contains(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| slot_ptrs.contains(&u)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Store if ops.len() >= 2 => {
                if !slot_ptrs.contains(&ValueId::new(ops[0]))
                    || slot_ptrs.contains(&ValueId::new(ops[1]))
                {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if !is_dealloc_only_vec_drop_glue(module, cid) {
                    return false;
                }
                found_drop = true;
                if !drop_glue_out.contains(&iid) {
                    drop_glue_out.push(iid);
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            _ => return false,
        }
    }
    found_drop
}

/// Exhaustively classifies every use of `root` and verifies non-escape and `i64`-only element ops.
fn analyze_buffer(
    func: &Function,
    module: &Module,
    live: &[InstId],
    root: LocalAllocRoot,
) -> Option<AnalyzedBuffer> {
    if !root.is_zeroed {
        return None;
    }
    // Step 1: Collect all 1-level `elem_ptr = PtrOffset(root.base_ptr, byte_off)`.
    let mut elem_ptr_off: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dealloc_iids = Vec::new();
    let mut drop_glue_iids = Vec::new();

    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && root.wrapper_vals.contains(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |v| root.wrapper_vals.contains(&v)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset if ops.len() >= 2 && ValueId::new(ops[0]) == root.base_ptr => {
                let byte_off = ValueId::new(ops[1]);
                if !is_8byte_element_offset(func, byte_off) || !inst.result.is_valid() {
                    return None;
                }
                elem_ptr_off.insert(inst.result, byte_off);
            }
            Opcode::ICmp => {
                // Allowed: null check on alloc result, or equality guard against promoted_slot.
                if ops.len() < 2 {
                    return None;
                }
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                let other = if root.wrapper_vals.contains(&a) { b } else { a };
                let ok_null = const_int_of(func, other).is_some()
                    || func
                        .value_meta(other)
                        .and_then(|m| func.insts.get(m.def as usize))
                        .is_some_and(|i| i.op == Opcode::ConstZero);
                let ok_slot = root.promoted_slot.is_some()
                    && slot_and_const_offset(func, other)
                        .is_some_and(|(s, off)| off == 0 && Some(s) == root.promoted_slot);
                if !ok_null && !ok_slot {
                    return None;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(cid) = cd.target else {
                    return None;
                };
                if classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc) {
                    let args = call_arg_slice(func, &inst);
                    if args.first().copied() == Some(root.base_ptr.raw()) {
                        dealloc_iids.push(iid);
                        continue;
                    }
                }
                return None;
            }
            Opcode::Store if ops.len() >= 2 => {
                // Allowed ONLY if storing `base_ptr` into a dealloc-only `Vec` unwind slot.
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if val != root.base_ptr || root.wrapper_vals.contains(&dst) {
                    return None;
                }
                if !match_drop_glue_slot_store(func, module, live, dst, &mut drop_glue_iids) {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if elem_ptr_off.is_empty() {
        return None;
    }

    // Step 1b: Also collect 2nd-level `ptr2 = PtrOffset(elem_ptr, const k*8)` (e.g. unrolled
    // vectorized fill stores emitted by `SimdLoopVecPass`).
    let mut sub_elem_ptr_off: FxHashMap<ValueId, (ValueId, u64)> = FxHashMap::default();
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() >= 2
            && let Some(&base_off) = elem_ptr_off.get(&ValueId::new(ops[0]))
            && let Some((c, _)) = const_int_of(func, ValueId::new(ops[1]))
            && c % 8 == 0
            && let Ok(extra) = u64::try_from(c)
        {
            sub_elem_ptr_off.insert(inst.result, (base_off, extra));
        }
    }

    // Step 2: Classify every use of every `elem_ptr` and `sub_elem_ptr`.
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut vec_splat_stores = Vec::new();
    let mut cold_refs = Vec::new();
    let mut load_vals = FxHashSet::default();

    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid()
            && (elem_ptr_off.contains_key(&inst.result)
                || sub_elem_ptr_off.contains_key(&inst.result))
        {
            continue;
        }
        if !inst_uses_any(func, &inst, |v| {
            elem_ptr_off.contains_key(&v) || sub_elem_ptr_off.contains_key(&v)
        }) {
            continue;
        }
        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load
                if !ops.is_empty()
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(inst.result) == Some(TypeId::I64) =>
            {
                let ep = ValueId::new(ops[0]);
                let byte_off = *elem_ptr_off.get(&ep)?;
                load_vals.insert(inst.result);
                loads.push(ElemAccess {
                    iid,
                    bb,
                    elem_ptr: ep,
                    byte_off,
                    val: None,
                });
            }
            Opcode::Store if ops.len() >= 2 && !inst.flags.contains(InstFlags::VOLATILE) => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if elem_ptr_off.contains_key(&val) || sub_elem_ptr_off.contains_key(&val) {
                    return None; // Storing pointer escapes it.
                }
                match func.value_type(val) {
                    Some(TypeId::I64) => {
                        let byte_off = *elem_ptr_off.get(&dst)?;
                        stores.push(ElemAccess {
                            iid,
                            bb,
                            elem_ptr: dst,
                            byte_off,
                            val: Some(val),
                        });
                    }
                    Some(TypeId::V128_I64) => {
                        let scalar_val = match_vec_splat_i64(func, val)?;
                        let (base_byte_off, extra_const_off) =
                            if let Some(&bo) = elem_ptr_off.get(&dst) {
                                (bo, 0u64)
                            } else if let Some(&(bo, ex)) = sub_elem_ptr_off.get(&dst) {
                                (bo, ex)
                            } else {
                                return None;
                            };
                        vec_splat_stores.push(VecSplatStore {
                            iid,
                            bb,
                            ptr: dst,
                            base_byte_off,
                            extra_const_off,
                            scalar_val,
                        });
                    }
                    _ => return None,
                }
            }
            Opcode::Call | Opcode::Invoke if is_cold_readonly_panic_call(func, module, iid) => {
                // Record each argument that passes an elem_ptr.
                let mut matched_any = false;
                for &raw in call_arg_slice(func, &inst) {
                    let arg = ValueId::new(raw);
                    if let Some(&byte_off) = elem_ptr_off.get(&arg) {
                        cold_refs.push(ColdRefUse {
                            call_iid: iid,
                            elem_ptr: arg,
                            byte_off,
                        });
                        matched_any = true;
                    }
                }
                if !matched_any {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if loads.is_empty() || (stores.is_empty() && vec_splat_stores.is_empty()) {
        return None;
    }

    let mut all_elem_ptrs: FxHashSet<ValueId> = elem_ptr_off.keys().copied().collect();
    all_elem_ptrs.extend(sub_elem_ptr_off.keys().copied());

    Some(AnalyzedBuffer {
        root,
        loads,
        stores,
        vec_splat_stores,
        cold_refs,
        dealloc_iids,
        drop_glue_iids,
        load_vals,
        elem_ptrs: all_elem_ptrs,
    })
}

/// If `v` is a `VecSplat` of an `i64` scalar, returns that scalar value.
fn match_vec_splat_i64(func: &Function, v: ValueId) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::VecSplat {
        return None;
    }
    let scalar = ValueId::new(*func.inst_raw_operands(inst).first()?);
    if func.value_type(scalar) == Some(TypeId::I64) {
        Some(scalar)
    } else {
        None
    }
}

/// Proves `val <= u32::MAX` using pure value properties (constants, ZExt <=32, mask <= u32::MAX,
/// LShr >= 32, Phi/Select closure, or self-load inductive hypothesis).
fn val_fits_u32_pure(
    func: &Function,
    val: ValueId,
    self_loads: &FxHashSet<ValueId>,
    visiting: &mut FxHashSet<ValueId>,
) -> bool {
    if self_loads.contains(&val) {
        return true;
    }
    if let Some((c, _)) = const_int_of(func, val) {
        return c <= U32_MAX;
    }
    if !visiting.insert(val) {
        return true; // Inductive cycle through Phi/Select.
    }
    let Some(meta) = func.value_meta(val) else {
        visiting.remove(&val);
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        visiting.remove(&val);
        return false;
    }
    if let Some(vr) = func.value_range(val)
        && vr.hi <= U32_MAX
    {
        visiting.remove(&val);
        return true;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        visiting.remove(&val);
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    let ok = match inst.op {
        Opcode::ConstZero => true,
        Opcode::ZExt if !ops.is_empty() => func
            .value_type(ValueId::new(ops[0]))
            .and_then(|t| t.int_bits())
            .is_some_and(|bits| bits <= 32),
        Opcode::And if ops.len() >= 2 => {
            const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c <= U32_MAX)
                || const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c <= U32_MAX)
                || val_fits_u32_pure(func, ValueId::new(ops[0]), self_loads, visiting)
                || val_fits_u32_pure(func, ValueId::new(ops[1]), self_loads, visiting)
        }
        Opcode::LShr if ops.len() >= 2 => {
            const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c >= 32)
        }
        Opcode::Select if ops.len() >= 3 => {
            val_fits_u32_pure(func, ValueId::new(ops[1]), self_loads, visiting)
                && val_fits_u32_pure(func, ValueId::new(ops[2]), self_loads, visiting)
        }
        Opcode::Phi => {
            let incs = func.phi_incomings(inst);
            !incs.is_empty()
                && incs
                    .into_iter()
                    .all(|(_, v)| val_fits_u32_pure(func, v, self_loads, visiting))
        }
        _ => false,
    };
    visiting.remove(&val);
    ok
}

/// Checks if a dominating branch edge proves `val <u bound` or `val <=u bound` where `bound`
/// satisfies `val_fits_u32_pure` (including loads from the same buffer).
fn dominated_by_u32_upper_bound(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    store_bb: BlockId,
    val: ValueId,
    self_loads: &FxHashSet<ValueId>,
) -> bool {
    let mut cur = store_bb;
    for _ in 0..16 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom == cur {
            break;
        }
        // Only rely on `idom -> cur` edge fact when every path into `cur` comes from `idom`
        // (or backedges dominated by `cur`).
        let single_entry_from_idom = !cfg.preds(cur).is_empty()
            && cfg
                .preds(cur)
                .iter()
                .all(|&p| p == idom || dom.dominates(cur, p));
        if single_entry_from_idom {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
                let bops = func.inst_raw_operands(&func.insts[last.index()]);
                if bops.len() >= 3 {
                    let cond = ValueId::new(bops[0]);
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb != f_bb && (cur == t_bb || cur == f_bb) {
                        let on_true = cur == t_bb;
                        if let Some(bound) = extract_unsigned_upper_bound(func, cond, val, on_true) {
                            let mut vis = FxHashSet::default();
                            if val_fits_u32_pure(func, bound, self_loads, &mut vis) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    false
}

/// If `cond == on_true` implies `val <=u bound`, returns `Some(bound)`.
fn extract_unsigned_upper_bound(
    func: &Function,
    cond: ValueId,
    val: ValueId,
    on_true: bool,
) -> Option<ValueId> {
    let meta = func
        .value_meta(cond)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let eff = if on_true { pred } else { invert_pred(pred) };
    match eff {
        ICmpPred::Ult | ICmpPred::Ule if lhs == val => Some(rhs),
        ICmpPred::Ugt | ICmpPred::Uge if rhs == val => Some(lhs),
        _ => None,
    }
}

/// Proves every value stored into `buf` is strictly in `0..=u32::MAX`.
fn all_stores_fit_u32(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    buf: &AnalyzedBuffer,
) -> bool {
    for st in &buf.stores {
        let Some(val) = st.val else {
            return false;
        };
        let mut vis = FxHashSet::default();
        if val_fits_u32_pure(func, val, &buf.load_vals, &mut vis) {
            continue;
        }
        if dominated_by_u32_upper_bound(func, cfg, dom, st.bb, val, &buf.load_vals) {
            continue;
        }
        return false;
    }
    for vs in &buf.vec_splat_stores {
        let mut vis = FxHashSet::default();
        if val_fits_u32_pure(func, vs.scalar_val, &buf.load_vals, &mut vis) {
            continue;
        }
        if dominated_by_u32_upper_bound(func, cfg, dom, vs.bb, vs.scalar_val, &buf.load_vals) {
            continue;
        }
        return false;
    }
    true
}

/// Returns `true` if `start` can reach any block in `targets` along CFG edges.
fn cfg_can_reach_any(cfg: &CfgInfo, num_blocks: usize, start: BlockId, targets: &FxHashSet<BlockId>) -> bool {
    if targets.is_empty() {
        return false;
    }
    let mut visited = vec![false; num_blocks];
    let mut q = VecDeque::new();
    visited[start.index()] = true;
    q.push_back(start);
    while let Some(bb) = q.pop_front() {
        for &s in cfg.succs(bb) {
            if targets.contains(&s) {
                return true;
            }
            if s.index() < num_blocks && !visited[s.index()] {
                visited[s.index()] = true;
                q.push_back(s);
            }
        }
    }
    false
}

/// Checks that `keeper` (`A`) is alive everywhere `victim` (`B`) is accessed.
fn keeper_outlives_victim(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    keeper: &AnalyzedBuffer,
    victim: &AnalyzedBuffer,
) -> bool {
    if !dom.dominates(keeper.root.base_def_bb, victim.root.base_def_bb) {
        return false;
    }
    // Every access to victim must be dominated by keeper's base_ptr definition.
    let mut victim_access_bbs: FxHashSet<BlockId> = FxHashSet::default();
    for acc in victim.loads.iter().chain(victim.stores.iter()) {
        if !dom.dominates(keeper.root.base_def_bb, acc.bb) {
            return false;
        }
        victim_access_bbs.insert(acc.bb);
    }
    for vs in &victim.vec_splat_stores {
        if !dom.dominates(keeper.root.base_def_bb, vs.bb) {
            return false;
        }
        victim_access_bbs.insert(vs.bb);
    }
    for cr in &victim.cold_refs {
        let bb = func.inst_links[cr.call_iid.index()].block;
        if !dom.dominates(keeper.root.base_def_bb, bb) {
            return false;
        }
        victim_access_bbs.insert(bb);
    }
    // No dealloc or drop-glue of `keeper` may precede or reach any access of `victim`.
    let mut victim_access_iids_by_bb: FxHashMap<BlockId, Vec<InstId>> = FxHashMap::default();
    for acc in victim.loads.iter().chain(victim.stores.iter()) {
        victim_access_iids_by_bb.entry(acc.bb).or_default().push(acc.iid);
    }
    for vs in &victim.vec_splat_stores {
        victim_access_iids_by_bb.entry(vs.bb).or_default().push(vs.iid);
    }
    for cr in &victim.cold_refs {
        let bb = func.inst_links[cr.call_iid.index()].block;
        victim_access_iids_by_bb.entry(bb).or_default().push(cr.call_iid);
    }
    for &iid in keeper.dealloc_iids.iter().chain(keeper.drop_glue_iids.iter()) {
        let bb = func.inst_links[iid.index()].block;
        if let Some(accs) = victim_access_iids_by_bb.get(&bb) {
            // Safe within the same block only if every victim access comes strictly before `iid`.
            let mut saw_dealloc = false;
            for cur_iid in func.block_insts(bb) {
                if cur_iid == iid {
                    saw_dealloc = true;
                } else if saw_dealloc && accs.contains(&cur_iid) {
                    return false;
                }
            }
        }
        if cfg_can_reach_any(cfg, func.blocks.len(), bb, &victim_access_bbs) {
            return false;
        }
    }
    true
}

/// Attempts to find and fuse one eligible `(A, B)` pair in `func`.
fn pack_one_pair(func: &mut Function, module: &Module) -> bool {
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let live = collect_live_insts(func);
    let roots = find_local_i64_alloc_roots(func, module, &live);
    if roots.len() < 2 {
        return false;
    }

    let mut analyzed: Vec<AnalyzedBuffer> = Vec::new();
    for root in roots {
        if let Some(buf) = analyze_buffer(func, module, &live, root)
            && all_stores_fit_u32(func, &cfg, &dom, &buf)
        {
            analyzed.push(buf);
        }
    }
    if analyzed.len() < 2 {
        return false;
    }

    // Pick first compatible `(keeper, victim)` pair with matching element count `n_val`.
    let mut chosen: Option<(usize, usize)> = None;
    'outer: for i in 0..analyzed.len() {
        for j in 0..analyzed.len() {
            if i == j {
                continue;
            }
            if analyzed[i].root.n_val != analyzed[j].root.n_val {
                continue;
            }
            if analyzed[i].root.base_ptr == analyzed[j].root.base_ptr {
                continue;
            }
            if keeper_outlives_victim(func, &cfg, &dom, &analyzed[i], &analyzed[j]) {
                chosen = Some((i, j));
                break 'outer;
            }
        }
    }
    let Some((ki, vi)) = chosen else {
        return false;
    };

    // Extract `(keeper, victim)` without aliasing borrows.
    let (keeper, victim) = if ki < vi {
        let v = analyzed.swap_remove(vi);
        let k = analyzed.swap_remove(ki);
        (k, v)
    } else {
        let k = analyzed.swap_remove(ki);
        let v = analyzed.swap_remove(vi);
        (k, v)
    };

    apply_pair_fusion(func, keeper, victim);
    true
}

/// Applies the packed `(u32, u32)` fusion of `victim` (high 32 bits, `+4`) into `keeper`
/// (low 32 bits, `+0`), coalesces paired same-block writes into single 64-bit stores, and
/// neutralizes `victim`'s allocation, deallocation, and drop glue.
fn apply_pair_fusion(func: &mut Function, keeper: AnalyzedBuffer, victim: AnalyzedBuffer) {
    let keep_base = keeper.root.base_ptr;

    // Step 1: Identify same-block same-offset `(keeper_store, victim_store)` pairs that can be
    // coalesced directly into a single 64-bit store `(victim_val << 32) | keeper_val`.
    let mut coalesced_keeper: FxHashSet<InstId> = FxHashSet::default();
    let mut coalesced_victim: FxHashSet<InstId> = FxHashSet::default();
    let mut coalesced_pairs: Vec<(ElemAccess, ElemAccess)> = Vec::new();

    for ks in &keeper.stores {
        for vs in &victim.stores {
            if ks.bb != vs.bb
                || ks.byte_off != vs.byte_off
                || coalesced_keeper.contains(&ks.iid)
                || coalesced_victim.contains(&vs.iid)
            {
                continue;
            }
            if can_coalesce_in_block(func, ks.bb, ks.iid, vs.iid) {
                coalesced_keeper.insert(ks.iid);
                coalesced_victim.insert(vs.iid);
                coalesced_pairs.push((ks.clone(), vs.clone()));
                break;
            }
        }
    }

    // Step 2: Emit coalesced 64-bit stores at the later instruction of each pair.
    for (ks, vs) in coalesced_pairs {
        let Some(k_val) = ks.val else { continue };
        let Some(v_val) = vs.val else { continue };
        let later = later_in_block(func, ks.bb, ks.iid, vs.iid);
        let c32 = insert_const_before(func, later, TypeId::I64, 32);
        let (_, hi_shl) = insert_val_inst_before(
            func,
            later,
            Opcode::Shl,
            InstFlags::NONE,
            0,
            &[v_val.raw(), c32.raw()],
            TypeId::I64,
        );
        let (_, packed) = insert_val_inst_before(
            func,
            later,
            Opcode::Or,
            InstFlags::NONE,
            0,
            &[k_val.raw(), hi_shl.raw()],
            TypeId::I64,
        );
        // `ks.elem_ptr` is `ptr_offset(keep_base, byte_off)`. Ensure it dominates `later`;
        // if `vs.iid` was earlier, `ks.elem_ptr` is defined before `ks.iid == later`.
        insert_void_inst_before(
            func,
            later,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[ks.elem_ptr.raw(), packed.raw(), 8],
        );
        unlink_inst_clean(func, ks.iid);
        unlink_inst_clean(func, vs.iid);
    }

    // Step 3: Rewrite remaining keeper loads/stores to 32-bit at offset +0.
    for ld in &keeper.loads {
        let old_res = func.insts[ld.iid.index()].result;
        let (_, lo32) = insert_val_inst_before(
            func,
            ld.iid,
            Opcode::Load,
            InstFlags::NONE,
            0,
            &[ld.elem_ptr.raw(), 4],
            TypeId::I32,
        );
        let (_, ext64) = insert_val_inst_before(
            func,
            ld.iid,
            Opcode::ZExt,
            InstFlags::NONE,
            0,
            &[lo32.raw()],
            TypeId::I64,
        );
        replace_all_uses_with(func, old_res, ext64);
        unlink_inst_clean(func, ld.iid);
    }
    for st in &keeper.stores {
        if coalesced_keeper.contains(&st.iid) {
            continue;
        }
        let Some(val) = st.val else { continue };
        let (_, tr32) = insert_val_inst_before(
            func,
            st.iid,
            Opcode::Trunc,
            InstFlags::NONE,
            0,
            &[val.raw()],
            TypeId::I32,
        );
        insert_void_inst_before(
            func,
            st.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[st.elem_ptr.raw(), tr32.raw(), 4],
        );
        unlink_inst_clean(func, st.iid);
    }
    for vs in &keeper.vec_splat_stores {
        let (_, tr32) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::Trunc,
            InstFlags::NONE,
            0,
            &[vs.scalar_val.raw()],
            TypeId::I32,
        );
        insert_void_inst_before(
            func,
            vs.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[vs.ptr.raw(), tr32.raw(), 4],
        );
        let c8 = insert_const_before(func, vs.iid, TypeId::I64, 8);
        let (_, ptr_lane1) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::PtrOffset,
            InstFlags::NONE,
            0,
            &[vs.ptr.raw(), c8.raw()],
            TypeId::PTR,
        );
        insert_void_inst_before(
            func,
            vs.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[ptr_lane1.raw(), tr32.raw(), 4],
        );
        unlink_inst_clean(func, vs.iid);
    }

    // Step 4: Rewrite remaining victim loads/stores to 32-bit on `keep_base + byte_off + 4`.
    for ld in &victim.loads {
        let old_res = func.insts[ld.iid.index()].result;
        let hi_ptr = emit_high_elem_ptr(func, ld.iid, keep_base, ld.byte_off);
        let (_, hi32) = insert_val_inst_before(
            func,
            ld.iid,
            Opcode::Load,
            InstFlags::NONE,
            0,
            &[hi_ptr.raw(), 4],
            TypeId::I32,
        );
        let (_, ext64) = insert_val_inst_before(
            func,
            ld.iid,
            Opcode::ZExt,
            InstFlags::NONE,
            0,
            &[hi32.raw()],
            TypeId::I64,
        );
        replace_all_uses_with(func, old_res, ext64);
        unlink_inst_clean(func, ld.iid);
    }
    for st in &victim.stores {
        if coalesced_victim.contains(&st.iid) {
            continue;
        }
        let Some(val) = st.val else { continue };
        let hi_ptr = emit_high_elem_ptr(func, st.iid, keep_base, st.byte_off);
        let (_, tr32) = insert_val_inst_before(
            func,
            st.iid,
            Opcode::Trunc,
            InstFlags::NONE,
            0,
            &[val.raw()],
            TypeId::I32,
        );
        insert_void_inst_before(
            func,
            st.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[hi_ptr.raw(), tr32.raw(), 4],
        );
        unlink_inst_clean(func, st.iid);
    }
    for vs in &victim.vec_splat_stores {
        let (_, base_elem) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::PtrOffset,
            InstFlags::NONE,
            0,
            &[keep_base.raw(), vs.base_byte_off.raw()],
            TypeId::PTR,
        );
        let c_lo = insert_const_before(func, vs.iid, TypeId::I64, (vs.extra_const_off + 4) as u128);
        let (_, hi_lane0) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::PtrOffset,
            InstFlags::NONE,
            0,
            &[base_elem.raw(), c_lo.raw()],
            TypeId::PTR,
        );
        let c_hi = insert_const_before(func, vs.iid, TypeId::I64, (vs.extra_const_off + 12) as u128);
        let (_, hi_lane1) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::PtrOffset,
            InstFlags::NONE,
            0,
            &[base_elem.raw(), c_hi.raw()],
            TypeId::PTR,
        );
        let (_, tr32) = insert_val_inst_before(
            func,
            vs.iid,
            Opcode::Trunc,
            InstFlags::NONE,
            0,
            &[vs.scalar_val.raw()],
            TypeId::I32,
        );
        insert_void_inst_before(
            func,
            vs.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[hi_lane0.raw(), tr32.raw(), 4],
        );
        insert_void_inst_before(
            func,
            vs.iid,
            Opcode::Store,
            InstFlags::NONE,
            0,
            &[hi_lane1.raw(), tr32.raw(), 4],
        );
        unlink_inst_clean(func, vs.iid);
    }

    // Step 5: Materialize clean 8-byte stack copies for cold readonly panic refs (e.g. assert_ne!).
    for cr in &keeper.cold_refs {
        materialize_cold_ref_copy(func, cr.call_iid, cr.elem_ptr, keep_base, cr.byte_off, false);
    }
    for cr in &victim.cold_refs {
        materialize_cold_ref_copy(func, cr.call_iid, cr.elem_ptr, keep_base, cr.byte_off, true);
    }

    // Step 6: Neutralize victim's deallocs, drop glues, promoted memsets, and allocation.
    for iid in victim.dealloc_iids {
        unlink_inst_clean(func, iid);
    }
    for iid in victim.drop_glue_iids {
        unlink_inst_clean(func, iid);
    }
    for iid in victim.root.promoted_memsets {
        unlink_inst_clean(func, iid);
    }
    // Replace victim's allocation result with dangling non-null `inttoptr(8)` so any OOM check
    // folds to `false` and the dead allocation/unwind blocks prune away cleanly.
    let old_alloc_res = func.insts[victim.root.alloc_iid.index()].result;
    let c8 = insert_const_before(func, victim.root.alloc_iid, TypeId::I64, 8);
    let (_, dangling) = insert_val_inst_before(
        func,
        victim.root.alloc_iid,
        Opcode::IntToPtr,
        InstFlags::NONE,
        0,
        &[c8.raw()],
        TypeId::PTR,
    );
    replace_all_uses_with(func, old_alloc_res, dangling);
    unlink_inst_clean(func, victim.root.alloc_iid);

    // Unlink any now-dead victim `PtrOffset` instructions.
    for ep in victim.elem_ptrs {
        if let Some(m) = func.value_meta(ep) {
            let iid = InstId::new(m.def);
            if !has_any_live_use(func, ep) {
                unlink_inst_clean(func, iid);
            }
        }
    }
}

fn emit_high_elem_ptr(
    func: &mut Function,
    before: InstId,
    keep_base: ValueId,
    byte_off: ValueId,
) -> ValueId {
    let (_, base_elem) = insert_val_inst_before(
        func,
        before,
        Opcode::PtrOffset,
        InstFlags::NONE,
        0,
        &[keep_base.raw(), byte_off.raw()],
        TypeId::PTR,
    );
    let c4 = insert_const_before(func, before, TypeId::I64, 4);
    let (_, hi_ptr) = insert_val_inst_before(
        func,
        before,
        Opcode::PtrOffset,
        InstFlags::NONE,
        0,
        &[base_elem.raw(), c4.raw()],
        TypeId::PTR,
    );
    hi_ptr
}

fn materialize_cold_ref_copy(
    func: &mut Function,
    call_iid: InstId,
    old_elem_ptr: ValueId,
    keep_base: ValueId,
    byte_off: ValueId,
    high_half: bool,
) {
    let slot = func.create_slot(StackSlot::new(8, 8));
    let src_ptr = if high_half {
        emit_high_elem_ptr(func, call_iid, keep_base, byte_off)
    } else {
        let (_, p) = insert_val_inst_before(
            func,
            call_iid,
            Opcode::PtrOffset,
            InstFlags::NONE,
            0,
            &[keep_base.raw(), byte_off.raw()],
            TypeId::PTR,
        );
        p
    };
    let (_, half32) = insert_val_inst_before(
        func,
        call_iid,
        Opcode::Load,
        InstFlags::NONE,
        0,
        &[src_ptr.raw(), 4],
        TypeId::I32,
    );
    let (_, val64) = insert_val_inst_before(
        func,
        call_iid,
        Opcode::ZExt,
        InstFlags::NONE,
        0,
        &[half32.raw()],
        TypeId::I64,
    );
    let (_, slot_ptr) = insert_val_inst_before(
        func,
        call_iid,
        Opcode::AddrOfSlot,
        InstFlags::NONE,
        0,
        &[slot.raw()],
        TypeId::PTR,
    );
    insert_void_inst_before(
        func,
        call_iid,
        Opcode::Store,
        InstFlags::NONE,
        0,
        &[slot_ptr.raw(), val64.raw(), 8],
    );
    replace_use_in_inst(func, call_iid, old_elem_ptr, slot_ptr);
}

/// Returns `true` if `a` and `b` are in `bb` with no intervening memory/side-effect instruction.
fn can_coalesce_in_block(func: &Function, bb: BlockId, a: InstId, b: InstId) -> bool {
    let mut inside = false;
    let mut first = InstId::INVALID;
    let mut second = InstId::INVALID;
    for iid in func.block_insts(bb) {
        if iid == a || iid == b {
            if !inside {
                inside = true;
                first = iid;
            } else {
                second = iid;
                break;
            }
            continue;
        }
        if inside {
            let inst = &func.insts[iid.index()];
            if classify_inst_effect(func, inst, None) > EffectKind::ReadOnly
                || matches!(inst.op, Opcode::Load | Opcode::AtomicLoad)
            {
                return false;
            }
        }
    }
    first.is_valid() && second.is_valid()
}

fn later_in_block(func: &Function, bb: BlockId, a: InstId, b: InstId) -> InstId {
    for iid in func.block_insts(bb) {
        if iid == a {
            return b;
        }
        if iid == b {
            return a;
        }
    }
    b
}

fn has_any_live_use(func: &Function, target: ValueId) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let mut found = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                if v == target {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
    }
    false
}
