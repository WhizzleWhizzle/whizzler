//! Scoped `noalias` alias-disambiguation queries for inlined `NO_ALIAS` pointer parameters.
//!
//! When `InlinePass` inlines a callee with `ValueFlags::NO_ALIAS` pointer parameters whose
//! caller arguments are loaded from structs/heaps (`BaseObj::Value`), it allocates unique
//! scope bits in `Function::alias_scopes` (recording each scope's entry block) and tags
//! cloned memory instructions with `(scope_mask, noalias_mask)`.
//!
//! - For intra-iteration / acyclic queries (`GvnPass`, `DseAdcePass`, `LoadJoinPass`):
//!   `((s1 & n2) | (s2 & n1)) != 0` proves `AliasResult::NoAlias`.
//! - For cross-iteration loop queries (`LicmPass`, `SimdLoopVecPass`): only scope bits whose
//!   entry block strictly dominates `loop_header` (meaning the inlined call encloses the loop,
//!   not the other way around) are valid across loop iterations.

use std::cell::RefCell;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, InstId, Linkage, Module, Opcode, Signature, SlotId, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{AllocatorKind, DomTree, FnEffectSummary, classify_callee_allocator};
use crate::passes::util::{const_int_of, for_each_inst_value_use, operand_pool_span};

#[path = "alias_read_bounds.rs"]
pub mod alias_read_bounds;

thread_local! {
    static SCOPED_EXTERN_EFFECTS: RefCell<Option<Arc<FxHashMap<String, FnEffectSummary>>>> =
        const { RefCell::new(None) };
}

/// RAII guard installing cross-partition verified external function effect summaries
/// on the current worker thread for [`crate::analysis::alias::compute_module_effects_with_extern_nounwind`].
pub struct ExternEffectsGuard {
    prev: Option<Arc<FxHashMap<String, FnEffectSummary>>>,
}

impl Drop for ExternEffectsGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        SCOPED_EXTERN_EFFECTS.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Installs cross-partition external function effect summaries for the duration of the
/// returned [`ExternEffectsGuard`] on the current thread, restoring any previous table on drop.
pub fn push_scoped_extern_effects(
    effects: Option<Arc<FxHashMap<String, FnEffectSummary>>>,
) -> ExternEffectsGuard {
    let prev = SCOPED_EXTERN_EFFECTS.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), effects));
    ExternEffectsGuard { prev }
}

#[inline]
pub(crate) fn with_scoped_extern_effects<R>(
    f: impl FnOnce(Option<&FxHashMap<String, FnEffectSummary>>) -> R,
) -> R {
    SCOPED_EXTERN_EFFECTS.with(|cell| f(cell.borrow().as_deref()))
}

/// Returns `true` if `iid1` and `iid2` are proven disjoint by inlined `NO_ALIAS` scopes
/// within the same dynamic invocation (sound for intra-block / acyclic dominator queries).
#[inline]
pub fn scoped_noalias(func: &Function, iid1: InstId, iid2: InstId) -> bool {
    if !func.has_alias_scopes() {
        return false;
    }
    let (s1, n1) = func.inst_alias_scope(iid1);
    let (s2, n2) = func.inst_alias_scope(iid2);
    ((s1 & n2) | (s2 & n1)) != 0
}

/// Computes the bitmask of `Function::alias_scopes` bits whose scope entry block strictly
/// dominates `loop_header`, making them sound across all iterations of that loop. A scope that
/// starts in the header itself, as after rotating the loop around an inlined call, starts anew
/// in every iteration.
#[inline]
pub fn alias_scope_valid_mask_for_loop(
    func: &Function,
    dom: &DomTree,
    loop_header: BlockId,
) -> u64 {
    let Some(tbl) = func.alias_scopes.as_deref() else {
        return 0;
    };
    if tbl.insts.is_empty() || tbl.entries.is_empty() {
        return 0;
    }
    let mut mask = 0u64;
    for (bit, &entry_bb) in tbl.entries.iter().enumerate().take(64) {
        if entry_bb.is_valid()
            && entry_bb.index() < func.blocks.len()
            && dom.strictly_dominates(entry_bb, loop_header)
        {
            mask |= 1u64 << bit;
        }
    }
    mask
}

/// Returns `true` if `iid1` and `iid2` are proven disjoint across iterations of a loop
/// whose loop-valid scope bitmask is `valid_mask` (from [`alias_scope_valid_mask_for_loop`]).
#[inline]
pub fn scoped_noalias_with_mask(
    func: &Function,
    valid_mask: u64,
    iid1: InstId,
    iid2: InstId,
) -> bool {
    if valid_mask == 0 {
        return false;
    }
    let (s1, n1) = func.inst_alias_scope(iid1);
    let (s2, n2) = func.inst_alias_scope(iid2);
    (((s1 & n2) | (s2 & n1)) & valid_mask) != 0
}

fn is_drop_or_dealloc_name(name: &str) -> bool {
    name.contains("drop_glue")
        || name.contains("drop_in_place")
        || name.ends_with("4drop")
        || name.ends_with("::drop")
}

/// Computes a per-parameter bitmask (`bit i` for `i < 8`) of `nocapture` pointer parameters
/// that access a 24-byte `Vec<T>`/`String` layout (`{0: cap, 8: ptr, 16: len}`), never call
/// `___rust_dealloc` or `drop_glue`, never leak `cap` externally, and only forward the slot
/// pointer to `RawVec` grow/reserve helpers. Propagated across ThinLTO partitions via
/// `FnEffectSummary::vec_slot_safe_params` so `HeapOptPass` can soundly hoist loop-local
/// `Vec` scratch buffers across cross-crate method calls (e.g. `Utf8Sequences::next`).
/// Recognizes standard Rust `alloc::raw_vec::{RawVec, RawVecInner}` cold growth/reserve
/// externs whose param 0 (`&mut RawVec`) is strictly non-capturing, enabling `nocapture` and
/// `vec_slot_safe_params` propagation through mutating `Vec`/`String` iterators and methods
/// (e.g. `regex_syntax::utf8::Utf8Sequences::next`).
pub(crate) fn classify_known_std_extern(name: &str, sig: &Signature) -> Option<FnEffectSummary> {
    if sig.variadic || sig.params.first().copied() != Some(TypeId::PTR) {
        return None;
    }
    if name.contains("5alloc7raw_vec")
        && (name.contains("6RawVec") || name.contains("11RawVecInner"))
        && (name.contains("8grow_one")
            || name.contains("21do_reserve_and_handle")
            || name.contains("16reserve_for_push")
            || name.contains("13reserve_exact")
            || name.contains("7reserve"))
    {
        let mut nocap = vec![false; sig.params.len()];
        nocap[0] = true;
        return Some(FnEffectSummary {
            readnone: false,
            readonly: false,
            nounwind: false,
            willreturn: false,
            cannot_panic: false,
            nocapture_params: nocap,
            param_write_end: vec![None; sig.params.len()],
            alloc_kind: None,
            vec_slot_safe_params: 1,
            prefix_summary: None,
        });
    }
    None
}

/// High bit of `FnEffectSummary::vec_slot_safe_params` reserved for 1-parameter (`PTR -> ()`)
/// buffer-only 1-byte (`String` / `Vec<u8>`) dealloc drop stubs (including cross-partition
/// Phase-0 deduplicated `__wzdedup_*` drop glues). Never overlaps parameter indices `0..7`.
pub const BYTES_DROP_GLUE_BIT: u8 = 1u8 << 7;

fn is_bytes_drop_glue_fn(module: &Module, func: &Function) -> bool {
    if func.blocks.is_empty()
        || func.sig.variadic
        || func.sig.sret_index().is_some()
        || func.sig.params.as_slice() != [TypeId::PTR]
        || !func.sig.returns.is_empty()
        || matches!(
            func.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return false;
    }
    let mut param_offs: FxHashMap<ValueId, u64> = FxHashMap::default();
    param_offs.insert(func.params[0], 0);
    let mut progress = true;
    while progress {
        progress = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || param_offs.contains_key(&inst.result) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        if let Some(&base) = param_offs.get(&ValueId::new(ops[0])) {
                            let Some((d, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                                return false;
                            };
                            let Some(no) = u64::try_from(d).ok().and_then(|v| base.checked_add(v))
                            else {
                                return false;
                            };
                            if !matches!(no, 0 | 8 | 16) {
                                return false;
                            }
                            param_offs.insert(inst.result, no);
                            progress = true;
                        }
                    }
                    Opcode::Bitcast if !ops.is_empty() => {
                        if let Some(&base) = param_offs.get(&ValueId::new(ops[0]))
                            && func.value_type(inst.result) == Some(TypeId::PTR)
                        {
                            param_offs.insert(inst.result, base);
                            progress = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut caps: FxHashSet<ValueId> = FxHashSet::default();
    let mut buf_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::Load && !ops.is_empty() && !inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
                match (param_offs.get(&ValueId::new(ops[0])), func.value_type(inst.result)) {
                    (Some(0), Some(TypeId::I64)) => { caps.insert(inst.result); }
                    (Some(8), Some(TypeId::PTR)) => { buf_ptrs.insert(inst.result); }
                    _ => {}
                }
            }
        }
    }
    let mut bp_prog = true;
    while bp_prog {
        bp_prog = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                if inst.op == Opcode::Bitcast
                    && !ops.is_empty()
                    && inst.result.is_valid()
                    && buf_ptrs.contains(&ValueId::new(ops[0]))
                    && buf_ptrs.insert(inst.result)
                {
                    bp_prog = true;
                }
            }
        }
    }
    let mut saw_dealloc = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::IndirectCall
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence => return false,
                Opcode::Load => {
                    if inst.flags.contains(wz_ir::InstFlags::VOLATILE)
                        || ops.is_empty()
                        || !matches!(param_offs.get(&ValueId::new(ops[0])), Some(0 | 8 | 16))
                    {
                        return false;
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else { return false };
                    let CallTarget::Direct(sub) = cd.target else { return false };
                    if classify_callee_allocator(module, sub) != Some(AllocatorKind::Dealloc) {
                        return false;
                    }
                    let args = if inst.op == Opcode::Invoke {
                        if ops.len() < 2 { return false; }
                        &ops[2..]
                    } else {
                        ops
                    };
                    if args.len() != 3
                        || !buf_ptrs.contains(&ValueId::new(args[0]))
                        || !caps.contains(&ValueId::new(args[1]))
                        || const_int_of(func, ValueId::new(args[2])).is_none_or(|(b, _)| b != 1)
                    {
                        return false;
                    }
                    saw_dealloc = true;
                }
                _ => {}
            }
        }
    }
    saw_dealloc
}

pub(crate) fn compute_vec_slot_safe_params(
    module: &Module,
    func: &Function,
    nocapture_params: &[bool],
) -> u8 {
    if func.blocks.is_empty()
        || func.sig.variadic
        || matches!(
            func.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return 0;
    }
    if is_bytes_drop_glue_fn(module, func) {
        return BYTES_DROP_GLUE_BIT;
    }
    let mut candidate_params: Vec<(usize, ValueId)> = Vec::new();
    for (pi, &pv) in func.params.iter().enumerate().take(7) {
        if nocapture_params.get(pi) == Some(&true) && func.value_type(pv) == Some(TypeId::PTR) {
            candidate_params.push((pi, pv));
        }
    }
    if candidate_params.is_empty() {
        return 0;
    }

    // Reject if the function directly invokes `___rust_dealloc` or any `drop_glue`.
    for cd in &func.aux_calls {
        if let CallTarget::Direct(sub_id) = cd.target {
            if classify_callee_allocator(module, sub_id) == Some(AllocatorKind::Dealloc) {
                return 0;
            }
            if let Some(name) = module.func_name(sub_id)
                && is_drop_or_dealloc_name(name)
            {
                return 0;
            }
        }
    }

    // Fast-reject: any valid 24-byte Vec header access (`+8` or `+16`) must traverse a
    // `PtrOffset` with constant delta `8` or `16` (intermediate offsets are restricted to `{0,8,16}`).
    let has_field_off = (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let inst = func.insts[iid.index()];
            inst.op == Opcode::PtrOffset
                && func.inst_raw_operands(&inst).get(1).is_some_and(|&r| {
                    matches!(const_int_of(func, ValueId::new(r)), Some((8 | 16, _)))
                })
        })
    });
    if !has_field_off {
        return 0;
    }

    let mut mask = 0u8;
    for (pi, pv) in candidate_params {
        let mut param_ptrs: FxHashMap<ValueId, u64> = FxHashMap::default();
        param_ptrs.insert(pv, 0);
        let mut cap_vals: FxHashSet<ValueId> = FxHashSet::default();
        let mut touched_offs = 0u8;
        let mut bad_offset = false;

        let mut progress = true;
        while progress {
            progress = false;
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if inst.result.is_invalid() || param_ptrs.contains_key(&inst.result) {
                        continue;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if inst.op == Opcode::PtrOffset
                        && ops.len() >= 2
                        && let Some(&boff) = param_ptrs.get(&ValueId::new(ops[0]))
                    {
                        let Some((d, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                            bad_offset = true;
                            break;
                        };
                        let Some(no) = u64::try_from(d).ok().and_then(|v| boff.checked_add(v)) else {
                            bad_offset = true;
                            break;
                        };
                        if !matches!(no, 0 | 8 | 16) {
                            bad_offset = true;
                            break;
                        }
                        param_ptrs.insert(inst.result, no);
                        progress = true;
                    } else if inst.op == Opcode::Bitcast
                        && !ops.is_empty()
                        && let Some(&boff) = param_ptrs.get(&ValueId::new(ops[0]))
                        && func.value_type(inst.result) == Some(TypeId::PTR)
                    {
                        param_ptrs.insert(inst.result, boff);
                        progress = true;
                    }
                }
                if bad_offset {
                    break;
                }
            }
            if bad_offset {
                break;
            }
        }
        if bad_offset {
            continue;
        }

        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Load if !ops.is_empty() => {
                        if let Some(&off) = param_ptrs.get(&ValueId::new(ops[0])) {
                            touched_offs |= 1u8 << (off / 8);
                            if off == 0 && inst.result.is_valid() {
                                cap_vals.insert(inst.result);
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&off) = param_ptrs.get(&ValueId::new(ops[0])) {
                            touched_offs |= 1u8 << (off / 8);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Only mark parameters that actually access a multi-field 24-byte Vec layout (`+8` or `+16`).
        if (touched_offs & 0b110) == 0 {
            continue;
        }

        let mut safe = true;
        'scan: for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                if matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall) {
                    let args = if inst.op == Opcode::Invoke {
                        ops.get(2..).unwrap_or(&[])
                    } else {
                        ops
                    };
                    let target = func.aux_calls.get(inst.aux as usize).map(|cd| &cd.target);
                    match target {
                        Some(&CallTarget::Direct(sub_id)) => {
                            let sub_name = module.func_name(sub_id).unwrap_or("");
                            let is_raw_vec_grow = (sub_name.contains("RawVec")
                                || sub_name.contains("raw_vec"))
                                && (sub_name.contains("grow") || sub_name.contains("reserve"));
                            let is_realloc = classify_callee_allocator(module, sub_id)
                                == Some(AllocatorKind::Realloc);
                            for (ai, &raw) in args.iter().enumerate() {
                                let av = ValueId::new(raw);
                                if cap_vals.contains(&av)
                                    && !sub_name.contains("RawVec")
                                    && !sub_name.contains("raw_vec")
                                    && !is_realloc
                                {
                                    safe = false;
                                    break 'scan;
                                }
                                if param_ptrs.contains_key(&av)
                                    && (param_ptrs.get(&av) != Some(&0) || ai != 0 || !is_raw_vec_grow)
                                {
                                    safe = false;
                                    break 'scan;
                                }
                            }
                        }
                        _ => {
                            let mut bad = false;
                            for_each_inst_value_use(func, &inst, |u| {
                                if param_ptrs.contains_key(&u) || cap_vals.contains(&u) {
                                    bad = true;
                                }
                            });
                            if bad {
                                safe = false;
                                break 'scan;
                            }
                        }
                    }
                } else if !cap_vals.is_empty() {
                    let mut uses_cap = false;
                    for_each_inst_value_use(func, &inst, |u| {
                        if cap_vals.contains(&u) {
                            uses_cap = true;
                        }
                    });
                    if uses_cap
                        && !matches!(
                            inst.op,
                            Opcode::ICmp | Opcode::Sub | Opcode::Add | Opcode::Shl | Opcode::Mul
                        )
                    {
                        safe = false;
                        break 'scan;
                    }
                }
            }
        }
        if safe {
            mask |= 1u8 << pi;
        }
    }
    mask
}

/// Bounded zero-allocation pointer origin verifier for `BaseObj::Value(v)` against either
/// a non-globally-escaping local `StackSlot` (`avoid_slot = Some(s)`, `allow_call_opaque = true`)
/// or a non-stored/non-captured `NO_ALIAS` parameter (`avoid_param = Some(p)`,
/// `allow_call_opaque = false`). Chases `PtrOffset`, `Bitcast`, `Select`, and up to 4 cyclic
/// `Phi` nodes (e.g., slice-iterator pointer IVs `phi(load(slice+8), ptr_offset(phi, stride))`)
/// and returns `true` iff every non-cycle leaf is provably disjoint from the avoided object.
#[allow(clippy::too_many_arguments)]
fn is_non_local_ptr_inner(
    func: &Function,
    avoid_slot: Option<SlotId>,
    avoid_param: Option<u32>,
    allow_call_opaque: bool,
    v: ValueId,
    seen_phis: &mut [ValueId; 4],
    seen_count: &mut usize,
    budget: &mut u8,
    saw_leaf: &mut bool,
) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;

    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        if avoid_slot.is_some() {
            *saw_leaf = true;
            return true;
        }
        if let Some(p) = avoid_param {
            if func.params.get(p as usize) == Some(&v) {
                return false;
            }
            *saw_leaf = true;
            return true;
        }
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Load | Opcode::AtomicLoad | Opcode::AddrOfGlobal => {
            *saw_leaf = true;
            true
        }
        Opcode::Call
        | Opcode::IndirectCall
        | Opcode::Invoke
        | Opcode::IntToPtr
        | Opcode::InlineAsm
        | Opcode::InlineAsmBr
        | Opcode::ExtractResult
        | Opcode::ConstZero => {
            if allow_call_opaque {
                *saw_leaf = true;
                true
            } else {
                false
            }
        }
        Opcode::AddrOfSlot => {
            let Some(&raw_s) = ops.first() else {
                return false;
            };
            let s = SlotId::new(raw_s);
            if avoid_slot == Some(s) {
                false
            } else {
                *saw_leaf = true;
                true
            }
        }
        Opcode::PtrOffset => {
            if ops.len() < 2 {
                return false;
            }
            is_non_local_ptr_inner(
                func,
                avoid_slot,
                avoid_param,
                allow_call_opaque,
                ValueId::new(ops[0]),
                seen_phis,
                seen_count,
                budget,
                saw_leaf,
            )
        }
        Opcode::Bitcast => {
            let Some(&raw_src) = ops.first() else {
                return false;
            };
            let src = ValueId::new(raw_src);
            if func.value_type(src) != Some(TypeId::PTR) {
                return false;
            }
            is_non_local_ptr_inner(
                func,
                avoid_slot,
                avoid_param,
                allow_call_opaque,
                src,
                seen_phis,
                seen_count,
                budget,
                saw_leaf,
            )
        }
        Opcode::Select => {
            if ops.len() < 3 {
                return false;
            }
            is_non_local_ptr_inner(
                func,
                avoid_slot,
                avoid_param,
                allow_call_opaque,
                ValueId::new(ops[1]),
                seen_phis,
                seen_count,
                budget,
                saw_leaf,
            ) && is_non_local_ptr_inner(
                func,
                avoid_slot,
                avoid_param,
                allow_call_opaque,
                ValueId::new(ops[2]),
                seen_phis,
                seen_count,
                budget,
                saw_leaf,
            )
        }
        Opcode::Phi => {
            if seen_phis[..*seen_count].contains(&v) {
                return true;
            }
            if *seen_count >= seen_phis.len() {
                return false;
            }
            seen_phis[*seen_count] = v;
            *seen_count += 1;
            let (start, len) = operand_pool_span(func, inst);
            if len < 2 {
                return false;
            }
            let mut i = 0;
            while i + 1 < len {
                let inc = ValueId::new(func.operand_pool[start + i + 1]);
                i += 2;
                if inc == v {
                    continue;
                }
                if !is_non_local_ptr_inner(
                    func,
                    avoid_slot,
                    avoid_param,
                    allow_call_opaque,
                    inc,
                    seen_phis,
                    seen_count,
                    budget,
                    saw_leaf,
                ) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Returns `true` when `v` provably cannot derive from non-globally-escaping local `slot`,
/// chasing through `PtrOffset`, `Bitcast`, `Select`, and loop-carried `Phi` pointer IVs.
pub(crate) fn is_non_local_ptr_for_slot(func: &Function, slot: SlotId, v: ValueId) -> bool {
    let mut seen_phis = [ValueId::INVALID; 4];
    let mut seen_count = 0usize;
    let mut budget = 16u8;
    let mut saw_leaf = false;
    is_non_local_ptr_inner(
        func,
        Some(slot),
        None,
        true,
        v,
        &mut seen_phis,
        &mut seen_count,
        &mut budget,
        &mut saw_leaf,
    ) && saw_leaf
}

/// Returns `true` when `v` provably derives only from non-escaping memory loads, globals,
/// local stack slots, or distinct parameters (and NOT `param_idx`), chasing through
/// `PtrOffset`, `Bitcast`, `Select`, and loop-carried `Phi` pointer IVs.
pub(crate) fn is_non_local_ptr_for_noalias_param(
    func: &Function,
    param_idx: u32,
    v: ValueId,
) -> bool {
    let mut seen_phis = [ValueId::INVALID; 4];
    let mut seen_count = 0usize;
    let mut budget = 16u8;
    let mut saw_leaf = false;
    is_non_local_ptr_inner(
        func,
        None,
        Some(param_idx),
        false,
        v,
        &mut seen_phis,
        &mut seen_count,
        &mut budget,
        &mut saw_leaf,
    ) && saw_leaf
}

/// If `v` is a pointer `Phi` whose closed `Phi`/`Select`/`Bitcast` dataflow graph derives
/// solely from `ConstZero` (null) and a single unique fresh `Alloc`/`AllocZeroed` call site
/// (e.g. a 1-slot loop-cached heap buffer created by `HeapOptPass`), returns `Some(alloc_iid)`.
pub(crate) fn unique_heap_cache_alloc(
    func: &Function,
    module: &Module,
    v: ValueId,
) -> Option<InstId> {
    let mut stack = [ValueId::INVALID; 16];
    let mut seen = [ValueId::INVALID; 16];
    let mut sp = 1usize;
    let mut seen_len = 0usize;
    stack[0] = v;
    let mut unique_alloc: Option<InstId> = None;

    while sp > 0 {
        sp -= 1;
        let cur = stack[sp];
        if !cur.is_valid() || seen[..seen_len].contains(&cur) {
            continue;
        }
        if seen_len >= seen.len() {
            return None;
        }
        seen[seen_len] = cur;
        seen_len += 1;

        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        match inst.op {
            Opcode::ConstZero => {}
            Opcode::ConstInt if module.target.arch != wz_target::Arch::Wasm32 => {
                // Page-0 dangling sentinel (e.g. `NonNull::dangling()` = `align` carried as
                // `i64` inside `IntToPtr(Phi(4, PtrToInt(__rust_alloc)))`) can never alias
                // any valid live memory object on 64-bit targets with an unmapped zero page.
                let (c, _) = crate::passes::util::const_int_of(func, cur)?;
                if c >= 4096 {
                    return None;
                }
            }
            Opcode::IntToPtr | Opcode::PtrToInt if module.target.arch != wz_target::Arch::Wasm32 => {
                let src = ValueId::new(*func.inst_raw_operands(inst).first()?);
                if sp >= stack.len() {
                    return None;
                }
                stack[sp] = src;
                sp += 1;
            }
            Opcode::Call | Opcode::Invoke => {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(callee) = cd.target else {
                    return None;
                };
                if !matches!(
                    classify_callee_allocator(module, callee),
                    Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                ) {
                    return None;
                }
                let alloc_id = InstId::new(meta.def);
                match unique_alloc {
                    None => unique_alloc = Some(alloc_id),
                    Some(prev) if prev == alloc_id => {}
                    Some(_) => return None,
                }
            }
            Opcode::Bitcast => {
                let src = ValueId::new(*func.inst_raw_operands(inst).first()?);
                if func.value_type(src) != Some(TypeId::PTR) || sp >= stack.len() {
                    return None;
                }
                stack[sp] = src;
                sp += 1;
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() < 3 || sp + 2 > stack.len() {
                    return None;
                }
                stack[sp] = ValueId::new(ops[1]);
                stack[sp + 1] = ValueId::new(ops[2]);
                sp += 2;
            }
            Opcode::Phi => {
                let (start, len) = operand_pool_span(func, inst);
                if len < 2 {
                    return None;
                }
                let mut i = 0;
                while i + 1 < len {
                    let inc = ValueId::new(func.operand_pool[start + i + 1]);
                    i += 2;
                    if inc == cur || seen[..seen_len].contains(&inc) {
                        continue;
                    }
                    if sp >= stack.len() {
                        return None;
                    }
                    stack[sp] = inc;
                    sp += 1;
                }
            }
            _ => return None,
        }
    }
    unique_alloc
}

/// Computes, for each local [`StackSlot`] in `func`, whether every use of any pointer
/// derived from `AddrOfSlot(slot)` inside the predecessor-closed block set `blocks` is
/// exclusively a non-volatile `Store(slot_ptr, _)` destination (never loaded, never
/// passed to a call/asm, never stored as a value, never cast to int, and never merged
/// through `Phi`/`Select`).
///
/// Storing a `NO_ALIAS` parameter into such a write-only slot (e.g. a Win64 SEH unwind
/// drop-slot read only inside cold `CleanupPad` / post-loop exit blocks outside `blocks`)
/// cannot create any alias readable anywhere inside `blocks`.
pub(crate) fn compute_write_only_slots_in_blocks(
    func: &Function,
    blocks: &[BlockId],
) -> Vec<bool> {
    let n_slots = func.slots.len();
    if n_slots == 0 {
        return Vec::new();
    }
    let n_vals = func.values.len();
    const UNSET: u32 = u32::MAX;
    let mut slot_of = vec![UNSET; n_vals];
    let mut tainted = vec![false; n_slots];
    for &bb in blocks {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && inst.result.is_valid()
                && inst.result.index() < n_vals
                && let Some(&s_raw) = func.inst_raw_operands(inst).first()
            {
                let si = SlotId::new(s_raw).index();
                if si < n_slots {
                    slot_of[inst.result.index()] = si as u32;
                }
            }
        }
    }
    let mut converged = false;
    for _ in 0..8 {
        let mut changed = false;
        for &bb in blocks {
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if !inst.result.is_valid()
                    || inst.result.index() >= n_vals
                    || slot_of[inst.result.index()] != UNSET
                {
                    continue;
                }
                let src = match inst.op {
                    Opcode::PtrOffset => func.inst_raw_operands(inst).first().copied(),
                    Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                        func.inst_raw_operands(inst).first().copied()
                    }
                    _ => None,
                };
                if let Some(sr) = src {
                    let sv = ValueId::new(sr);
                    if sv.index() < n_vals && slot_of[sv.index()] != UNSET {
                        slot_of[inst.result.index()] = slot_of[sv.index()];
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return vec![false; n_slots];
    }
    for &bb in blocks {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::AddrOfSlot
            ) {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            let allowed_pos0 = match inst.op {
                Opcode::PtrOffset => ops.len() >= 2,
                Opcode::Bitcast => {
                    func.value_type(inst.result) == Some(TypeId::PTR) && ops.len() == 1
                }
                Opcode::Store => {
                    !inst.flags.contains(wz_ir::InstFlags::VOLATILE) && ops.len() >= 2
                }
                _ => false,
            };
            let mut pos = 0usize;
            for_each_inst_value_use(func, inst, |v| {
                let idx = pos;
                pos += 1;
                if v.is_valid() && v.index() < n_vals {
                    let s = slot_of[v.index()];
                    if s != UNSET {
                        let ok = allowed_pos0
                            && idx == 0
                            && ops.first() == Some(&v.raw())
                            && (inst.op == Opcode::Bitcast || ops.get(1) != Some(&v.raw()));
                        if !ok {
                            tainted[s as usize] = true;
                        }
                    }
                }
            });
        }
    }
    tainted.into_iter().map(|t| !t).collect()
}

/// Returns `true` when `inst` is a non-volatile `Opcode::Store` writing into a local
/// `StackSlot` proven write-only within the predecessor-closed block set `blocks`.
pub(crate) fn store_to_write_only_slot(
    func: &Function,
    blocks: &[BlockId],
    cache: &mut Option<Vec<bool>>,
    inst: &wz_ir::Inst,
) -> bool {
    if inst.op != Opcode::Store
        || inst.flags.contains(wz_ir::InstFlags::VOLATILE)
        || func.slots.is_empty()
    {
        return false;
    }
    let Some(&dst_raw) = func.inst_raw_operands(inst).first() else {
        return false;
    };
    let Some(slot) = crate::analysis::ptr_base_slot(func, ValueId::new(dst_raw)) else {
        return false;
    };
    let write_only = cache.get_or_insert_with(|| compute_write_only_slots_in_blocks(func, blocks));
    write_only.get(slot.index()).copied() == Some(true)
}

#[cfg(test)]
#[path = "alias_scope_tests.rs"]
mod tests;
