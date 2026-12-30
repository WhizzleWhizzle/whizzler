//! Scoped-`noalias` metadata propagation across inlining (`inline_call_site`).
//!
//! When inlining a callee with `ValueFlags::NO_ALIAS` pointer parameters (whose caller arguments
//! may be loaded from structs or heap objects rather than disjoint caller parameters/slots),
//! assigns fresh scope bits in `caller.alias_scopes` (recording `callee_entry` as each bit's
//! scope entry block) and tags every cloned memory instruction with `(scope_mask, noalias_mask)`
//! based on which safe `NO_ALIAS` callee parameters can flow into its pointer operand(s).
//! Pre-existing callee scopes from nested inlines are shifted cleanly into `caller` when bit
//! budget (`<= 64` bits per caller) permits.

use rustc_hash::FxHashMap;
use wz_ir::{
    AliasScopeTable, BlockId, CallTarget, FuncId, Function, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::FnEffectSummary;
use crate::analysis::alias::compute_noalias_param_safe;

#[path = "inline/last_escape.rs"]
mod last_escape;
pub(super) use last_escape::frees_local_slot;

#[cfg(test)]
#[path = "inline/scoped_atomic_tests.rs"]
mod scoped_atomic_tests;

#[cfg(test)]
#[path = "inline/scoped_escape_tests.rs"]
mod scoped_escape_tests;

const MAX_ALIAS_SCOPE_BITS: usize = 64;

#[inline]
pub(super) fn is_scoped_mem_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Load
            | Opcode::Store
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
    )
}

/// Returns `true` if `callee` has any `NO_ALIAS` pointer parameter or pre-existing alias scopes
/// that should be tracked during instruction cloning.
pub(super) fn callee_needs_alias_scopes(callee: &Function) -> bool {
    if callee.has_alias_scopes() {
        return true;
    }
    callee.params.iter().any(|&p| {
        p.is_valid()
            && callee.value_type(p) == Some(TypeId::PTR)
            && callee
                .value_meta(p)
                .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS))
    })
}

/// Whether `callee` passes pointers on to other functions, so that only their effect summaries can
/// tell whether a `NO_ALIAS` parameter stays private to it.
pub(super) fn scopes_need_capture_facts(callee: &Function) -> bool {
    callee_needs_alias_scopes(callee)
        && callee
            .aux_calls
            .iter()
            .any(|call| matches!(call.target, CallTarget::Direct(_)))
}

/// Populates `caller.alias_scopes` for the cloned memory instructions `cloned_mem_insts`
/// (`(callee_iid, caller_iid)` pairs) from one inlined call to `callee` entering at `callee_entry`.
pub(super) fn propagate_inlined_alias_scopes(
    caller: &mut Function,
    callee: &Function,
    callee_entry: BlockId,
    block_map: &[BlockId],
    cloned_mem_insts: &[(InstId, InstId)],
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) {
    if cloned_mem_insts.is_empty() {
        return;
    }
    let existing_bits = caller
        .alias_scopes
        .as_deref()
        .map_or(0, |t| t.entries.len());
    if existing_bits >= MAX_ALIAS_SCOPE_BITS {
        return;
    }

    // 1. Identify safe (never stored/captured in `callee`) `NO_ALIAS` pointer parameters.
    //    Only materialize new scope bits when `callee` has >= 2 memory ops (otherwise no pair
    //    of callee memory ops exists to disambiguate).
    let mut param_bit: Vec<Option<u8>> = vec![None; callee.params.len()];
    let mut new_entries: Vec<BlockId> = Vec::new();
    let mut all_new_mask: u64 = 0;

    if cloned_mem_insts.len() >= 2 {
        let param_safe = compute_noalias_param_safe(callee, effects);
        for (p_idx, &is_safe) in param_safe.iter().enumerate() {
            if !is_safe {
                continue;
            }
            let bit = existing_bits + new_entries.len();
            if bit >= MAX_ALIAS_SCOPE_BITS {
                break;
            }
            param_bit[p_idx] = Some(bit as u8);
            new_entries.push(callee_entry);
            all_new_mask |= 1u64 << bit;
        }
    }

    // 2. Check if pre-existing nested callee scopes also fit in the remaining 64-bit budget.
    let nested_base = existing_bits + new_entries.len();
    let mut nested_count = 0usize;
    if let Some(ctbl) = callee.alias_scopes.as_deref()
        && !ctbl.insts.is_empty()
        && !ctbl.entries.is_empty()
        && nested_base + ctbl.entries.len() <= MAX_ALIAS_SCOPE_BITS
    {
        nested_count = ctbl.entries.len();
        for &eb in &ctbl.entries {
            let mapped = if eb.is_valid() && eb.index() < block_map.len() {
                block_map[eb.index()]
            } else {
                BlockId::INVALID
            };
            new_entries.push(mapped);
        }
    }

    if all_new_mask == 0 && nested_count == 0 {
        return;
    }

    // 3. Propagate per-value bitmask of newly-scoped safe `NO_ALIAS` params in `callee`.
    let (val_masks, val_strays) = if all_new_mask != 0 {
        compute_scoped_param_flow(callee, &param_bit)
    } else {
        (Vec::new(), Vec::new())
    };

    // 4. Commit entries and tag each cloned memory instruction.
    let tbl = caller
        .alias_scopes
        .get_or_insert_with(|| Box::new(AliasScopeTable::default()));
    tbl.entries.extend_from_slice(&new_entries);

    for &(ciid, new_iid) in cloned_mem_insts {
        let mut scope_mask = 0u64;
        let mut noalias_mask = 0u64;

        if all_new_mask != 0 {
            let cinst = callee.insts[ciid.index()];
            let ops = callee.inst_raw_operands(&cinst);
            let mut flow = 0u64;
            let mut reaches_one_scope = true;
            match cinst.op {
                Opcode::Load
                | Opcode::Store
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::Memset
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    if let Some(&p) = ops.first() {
                        let pv = ValueId::new(p);
                        if pv.is_valid() && pv.index() < val_masks.len() {
                            flow |= val_masks[pv.index()];
                            reaches_one_scope = !val_strays[pv.index()];
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    let [(dst, dst_strays), (src, src_strays)] = [0, 1].map(|i| {
                        ops.get(i)
                            .map(|&p| ValueId::new(p).index())
                            .filter(|&v| v < val_masks.len())
                            .map_or((0, true), |v| (val_masks[v], val_strays[v]))
                    });
                    flow = dst | src;
                    reaches_one_scope = dst == src && !dst_strays && !src_strays;
                }
                _ => {}
            }
            // A scope promises that the whole access stays in it, which a copy between two pointers
            // or an access through one of several pointers does not.
            if reaches_one_scope && flow.is_power_of_two() {
                scope_mask |= flow;
            }
            noalias_mask |= all_new_mask & !flow;
        }

        if nested_count > 0 {
            let (ns, nn) = callee.inst_alias_scope(ciid);
            let nested_valid = if nested_count == 64 {
                u64::MAX
            } else {
                (1u64 << nested_count) - 1
            };
            scope_mask |= (ns & nested_valid) << nested_base;
            noalias_mask |= (nn & nested_valid) << nested_base;
        }

        if scope_mask != 0 || noalias_mask != 0 {
            caller.set_inst_alias_scope(new_iid, scope_mask, noalias_mask);
        }
    }
}

/// Computes a compact `u64` bitmask per callee SSA value indicating which scoped `NO_ALIAS`
/// parameters can flow into that value through `PtrOffset`/`Bitcast`/`Select`/`Phi`, and whether
/// a `Select`/`Phi` on the way can also pick a pointer that comes from none of them.
fn compute_scoped_param_flow(
    callee: &Function,
    param_bit: &[Option<u8>],
) -> (Vec<u64>, Vec<bool>) {
    let num_vals = callee.values.len();
    let mut masks = vec![0u64; num_vals];
    for (p_idx, &bit_opt) in param_bit.iter().enumerate() {
        if let Some(bit) = bit_opt {
            let pv = callee.params[p_idx];
            if pv.is_valid() && pv.index() < num_vals {
                masks[pv.index()] = 1u64 << bit;
            }
        }
    }

    let mut prop_insts: Vec<InstId> = Vec::new();
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            match inst.op {
                Opcode::PtrOffset => prop_insts.push(iid),
                Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    if callee.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }

    let mut changed = !prop_insts.is_empty();
    while changed {
        changed = false;
        for &iid in &prop_insts {
            let inst = callee.insts[iid.index()];
            let dst = inst.result.index();
            let ops = callee.inst_raw_operands(&inst);
            let old = masks[dst];
            let mut new = old;
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&src_raw) = ops.first() {
                        let s = ValueId::new(src_raw);
                        if s.is_valid() && s.index() < num_vals {
                            new |= masks[s.index()];
                        }
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    for &raw in &ops[1..3] {
                        let s = ValueId::new(raw);
                        if s.is_valid() && s.index() < num_vals {
                            new |= masks[s.index()];
                        }
                    }
                }
                Opcode::Phi => {
                    callee.for_each_phi_incoming(&inst, |_, iv| {
                        if iv.is_valid() && iv.index() < num_vals {
                            new |= masks[iv.index()];
                        }
                    });
                }
                _ => {}
            }
            if new != old {
                masks[dst] = new;
                changed = true;
            }
        }
    }

    let is_elsewhere = |v: ValueId| {
        v.is_valid()
            && v.index() < num_vals
            && masks[v.index()] == 0
            && !callee
                .insts
                .get(callee.values[v.index()].def as usize)
                .is_some_and(|def| {
                    def.result == v && matches!(def.op, Opcode::ConstZero | Opcode::ConstUndef)
                })
    };
    let mut strays = vec![false; num_vals];
    let mut changed = !prop_insts.is_empty();
    while changed {
        changed = false;
        for &iid in &prop_insts {
            let inst = callee.insts[iid.index()];
            let dst = inst.result.index();
            if strays[dst] || masks[dst] == 0 {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            let mut found = false;
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    found = ops.first().is_some_and(|&src| {
                        strays.get(ValueId::new(src).index()) == Some(&true)
                    });
                }
                Opcode::Select if ops.len() >= 3 => {
                    found = ops[1..3].iter().map(|&raw| ValueId::new(raw)).any(|v| {
                        is_elsewhere(v) || strays.get(v.index()) == Some(&true)
                    });
                }
                Opcode::Phi => callee.for_each_phi_incoming(&inst, |_, v| {
                    found |= is_elsewhere(v) || strays.get(v.index()) == Some(&true);
                }),
                _ => {}
            }
            if found {
                strays[dst] = true;
                changed = true;
            }
        }
    }
    (masks, strays)
}

/// Tightly bounded `-O3` inline predicate for:
/// 1. Small call-free, EH-free, FP-free `Tier::Hot` leaf helpers & iterators (e.g.
///    `encode_utf8_raw_unchecked`, `url::parser::Input::next`), regardless of `caller_site_count`.
/// 2. Tiny `Tier::Hot` `sret` local-slot constructors with at most one non-cold call (e.g.
///    `Utf8Sequences::new` calling `___rust_alloc(8, 4)`), exposing the allocation to `HeapOptPass`.
/// 3. Fast-path cold-call-only no-loop local-slot helpers (e.g. `HeaderMap::try_insert_entry`
///    taking `&HeaderName`/`&HeaderValue` with only cold `grow_one` / unwind drop paths).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_hot_leaf_or_alloc_ctor(
    callee: &Function,
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    inline_hint: bool,
    is_drop_glue: bool,
    has_calls: bool,
    has_fp: bool,
    has_invoke_or_dealloc: bool,
    has_eh: bool,
    callee_has_loop: bool,
    has_sret: bool,
    has_local_slot_arg: bool,
    const_int_args: u8,
    non_cold_calls: u32,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    if !aggressive
        || tier == crate::Tier::Cold
        || caller_cold
        || caller_rec
        || same_scc
        || is_drop_glue
    {
        return false;
    }
    // Small crate-local FP `sret` array-init loop constructors called with a constant integer
    // length (e.g. `noise(seed, 512) -> Vec<f64>`): inlining exposes the constant `len` and
    // fresh `HeapAlloc` pointer to SROA, bounds-check elimination, alias analysis, and SLP.
    if has_fp
        && callee_has_loop
        && has_sret
        && has_local_slot_arg
        && const_int_args >= 1
        && matches!(
            callee.meta.linkage,
            wz_ir::Linkage::Internal | wz_ir::Linkage::Private
        )
        && callee.blocks.len() <= 28
        && non_cold_calls <= 2
        && non_cold_insts <= 180
        && callee_inst_count <= 320
        && caller_non_cold_insts <= 1200
    {
        return true;
    }
    if has_fp {
        return false;
    }
    let is_hot = tier == crate::Tier::Hot;
    if is_hot
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && non_cold_insts <= 32
        && callee_inst_count <= 42
        && caller_non_cold_insts <= 3500
    {
        return true;
    }
    if is_hot
        && !has_eh
        && has_sret
        && has_local_slot_arg
        && !callee_has_loop
        && non_cold_calls <= 1
        && non_cold_insts <= 36
        && callee_inst_count <= 72
        && caller_non_cold_insts <= 3500
    {
        return true;
    }
    // Tiny call-free `#[inline]` pure leaves (e.g. `core::str::validations::next_code_point`)
    // called inside large state machines (e.g. `chrono::StrftimeItems::parse_next_item` > 1800
    // insts): inlining eliminates per-character call/frame overhead with negligible code growth.
    if inline_hint
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && non_cold_insts <= 48
        && callee_inst_count <= 72
        && caller_non_cold_insts <= 4000
    {
        return true;
    }
    if caller_non_cold_insts > 1800 {
        return false;
    }
    let small_call_free_leaf = is_hot
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && non_cold_insts <= 64
        && callee_inst_count <= 96;
    let small_hot_cold_call_leaf = !has_eh
        && has_calls
        && !has_invoke_or_dealloc
        && non_cold_calls == 0
        && ((is_hot
            && non_cold_insts <= if callee_has_loop { 56 } else { 80 }
            && callee_inst_count <= if callee_has_loop { 130 } else { 145 })
            || (non_cold_insts <= 48 && callee_inst_count <= 130 && caller_non_cold_insts <= 900));
    let small_hint_cold_call_leaf = !has_eh
        && has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && inline_hint
        && non_cold_calls == 0
        && non_cold_insts <= 80
        && callee_inst_count <= 115
        && caller_non_cold_insts <= 900;
    let fast_path_cold_slot_helper = has_local_slot_arg
        && !callee_has_loop
        && non_cold_calls == 0
        && non_cold_insts <= 72
        && callee_inst_count <= 180
        && caller_non_cold_insts
            <= if is_hot {
                1400
            } else if non_cold_insts <= 64 && callee_inst_count <= 165 {
                950
            } else {
                420
            };
    // Tiny cold-panic / unwrap helpers with zero hot calls (e.g. `panic_if_poisoned`,
    // `Result::expect` wrappers): inlining replaces call overhead with a branch to a
    // cold panic block and exposes the unwrapped `MutexGuard`/struct to SROA.
    let tiny_cold_panic_unwrap = !callee_has_loop
        && non_cold_calls == 0
        && non_cold_insts <= 20
        && callee_inst_count <= 80
        && caller_non_cold_insts <= 2200;
    // Tiny loop-free local-slot / `sret` helpers with 1-2 calls (e.g. `Wakers::wake`,
    // `Mutex<T>::lock`, `HeaderMap::get_all<HeaderName>`, `Replacer::no_expansion`):
    // inlining exposes local stack slots to SROA/copy-elision and folds constant keys/drops.
    let tiny_slot_or_sret_helper = has_local_slot_arg
        && !callee_has_loop
        && non_cold_calls <= 2
        && non_cold_insts
            <= if is_hot && has_sret && non_cold_calls <= 1 {
                72
            } else if has_sret {
                44
            } else {
                36
            }
        && callee_inst_count
            <= if is_hot && has_sret && non_cold_calls <= 1 {
                140
            } else if has_sret {
                96
            } else {
                84
            }
        && caller_non_cold_insts
            <= if is_hot || (non_cold_calls <= 1 && non_cold_insts <= 24 && callee_inst_count <= 36) {
                1400
            } else {
                750
            };
    // Small call-free, EH-free, loop-free `#[inline]` leaves (e.g. `next_code_point`) into
    // medium-large callers (`<= 1200` non-cold insts) where `Tier::Default` `420`-inst cap
    // would otherwise keep a tiny UTF-8/byte-decode leaf out-of-line.
    let small_hint_pure_leaf = inline_hint
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && non_cold_insts <= 56
        && callee_inst_count <= 72
        && caller_non_cold_insts <= 1200
        && has_tiny_entry_fast_ret(callee);
    // Bounded hot crate-local small-loop `sret` consumer helpers (e.g. `Captures::extract<4>`):
    // inlining exposes the local `sret` output slot to SROA and copy elision.
    let local_sret_consumer = is_hot
        && !has_eh
        && has_sret
        && has_local_slot_arg
        && matches!(
            callee.meta.linkage,
            wz_ir::Linkage::Internal | wz_ir::Linkage::Private
        )
        && callee_has_loop
        && callee.blocks.len() <= 24
        && non_cold_calls <= 2
        && non_cold_insts <= 120
        && callee_inst_count <= 240
        && caller_non_cold_insts <= 1400;
    // Loop-free `sret` constructors with >= 3 constant integer arguments (e.g.
    // `RawVecInner::try_allocate_in(cap, init=0/1, align, elem_size)`): inlining constant-folds
    // overflow/zero/init branches, eliminates the `sret` slot, and exposes `___rust_alloc[_zeroed]`
    // directly to `HeapOptPass` stack promotion and loop scratch reuse.
    let const_sret_alloc_ctor = !has_eh
        && has_sret
        && has_local_slot_arg
        && !callee_has_loop
        && const_int_args >= 3
        && callee.blocks.len() <= 24
        && non_cold_calls <= 3
        && non_cold_insts <= 95
        && callee_inst_count <= 200
        && caller_non_cold_insts <= if is_hot { 2000 } else { 1500 };
    // Loop-free `#[inline]` local-slot helpers with `<= 2` non-cold calls (e.g.
    // `HeaderMap::try_insert_entry`, where the rare `MaxSizeReached` `Err` path invokes
    // `drop_glue` without being marked `#[cold]`): inlining removes 10-CSR frame setup and
    // exposes the caller's `HeaderName`/`HeaderValue` slots to SROA.
    let hint_local_slot_helper = inline_hint
        && !has_sret
        && has_calls
        && has_local_slot_arg
        && !callee_has_loop
        && non_cold_calls <= 2
        && non_cold_insts <= 115
        && callee_inst_count <= 240
        && caller_non_cold_insts <= 1100;
    // Call-free, EH-free, loop-free multi-block value-returning local-slot parser helpers
    // (e.g. `httparse::parse_version(&mut Bytes) -> u16`): inlining removes the escaping
    // cursor slot so SROA promotes all cursor fields (`pos`, `end`, `slice`) into registers.
    let call_free_local_slot_helper = has_local_slot_arg
        && !has_sret
        && !callee.sig.returns.is_empty()
        && callee.blocks.len() >= 3
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && non_cold_insts <= 150
        && callee_inst_count <= 180
        && caller_non_cold_insts <= 950;
    // Pure call-free, EH-free, loop-free leaves (e.g. `toml_parser::Source::get_raw_str`)
    // called from tiny forwarding wrappers (`SourceIndex::get`, `<= 36` non-cold insts).
    let tiny_caller_pure_leaf = !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && non_cold_insts <= 48
        && callee_inst_count <= 64
        && caller_non_cold_insts <= 36;
    small_call_free_leaf
        || small_hot_cold_call_leaf
        || small_hint_cold_call_leaf
        || fast_path_cold_slot_helper
        || tiny_cold_panic_unwrap
        || tiny_slot_or_sret_helper
        || small_hint_pure_leaf
        || local_sret_consumer
        || const_sret_alloc_ctor
        || hint_local_slot_helper
        || call_free_local_slot_helper
        || tiny_caller_pure_leaf
}

/// `-O3` size gate for single-caller internal `Tier::Default` callees (which vanish on
/// inlining, so net code size stays flat while exposing state structs/visitors to SROA & LICM,
/// e.g. `miniz_oxide::{compress_block, compress_normal}` and `toml2de::visit_map`).
#[inline]
pub(super) fn single_caller_default_ok(
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
    has_fp: bool,
    is_drop_glue: bool,
    is_cold_heavy: bool,
) -> bool {
    (non_cold_insts <= 450 && callee_inst_count <= 550 && caller_non_cold_insts <= 900)
        || (non_cold_insts <= 680 && callee_inst_count <= 1050 && caller_non_cold_insts <= 400)
        || (!has_fp
            && !is_drop_glue
            && !is_cold_heavy
            && non_cold_insts <= 950
            && callee_inst_count <= 1500
            && caller_non_cold_insts <= 180)
}

/// Fast O(42) check used to enqueue newly-exposed tiny call-free loop leaves
/// (e.g. `Iterator::position::check::call_mut`) even after ordinary caller growth saturates.
pub(super) fn is_tiny_call_free_leaf_fn(callee: &Function) -> bool {
    if callee.meta.cold || callee.meta.no_inline || callee.meta.personality.is_some() {
        return false;
    }
    let mut live = 0usize;
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let op = callee.insts[iid.index()].op;
            if op.is_eh_pad()
                || matches!(
                    op,
                    Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::Invoke
                        | Opcode::TailCall
                        | Opcode::Resume
                        | Opcode::CatchSwitch
                )
            {
                return false;
            }
            live += 1;
            if live > 42 {
                return false;
            }
        }
    }
    live > 0
}

/// Returns `true` for small guarded dealloc-only `drop_glue` / `RawVec<T>::drop` helpers
/// (`<= 24` insts, early return on entry e.g. `cap == 0`, at most 1 non-cold dealloc call,
/// no switch/EH/loop). Unblocks `RawVec<T>::drop` (`size_of::<T>() > 1`, ~17 insts) on
/// `Tier::Default` sites so empty-buffer drops inline without call overhead and `HeapOptPass`
/// observes `__rust_dealloc` directly.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_small_guarded_dealloc_drop(
    opt_default_or_aggr: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    is_drop_glue: bool,
    has_invoke_or_dealloc: bool,
    has_switch: bool,
    has_eh: bool,
    callee_has_loop: bool,
    entry_early_ret: bool,
    non_cold_calls: u32,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    opt_default_or_aggr
        && tier != crate::Tier::Cold
        && !caller_cold
        && !caller_rec
        && !same_scc
        && is_drop_glue
        && !has_switch
        && !has_eh
        && !callee_has_loop
        && entry_early_ret
        && non_cold_calls <= 1
        && callee_inst_count <= if has_invoke_or_dealloc { 24 } else { 28 }
        && caller_non_cold_insts <= if has_invoke_or_dealloc { 1400 } else { 2000 }
}

/// Returns `true` when `callee` begins with a tiny entry guard (`<= 4` non-const insts
/// ending in `Branch`) where one successor exits in `<= 4` non-const insts ending in `Return`
/// (e.g. `encode_utf8_raw_unchecked`'s ASCII `< 128 -> store; ret` fast path).
fn has_tiny_entry_fast_ret(callee: &Function) -> bool {
    if callee.blocks.len() < 2 {
        return false;
    }
    let entry = wz_ir::BlockId::new(0);
    let mut non_const = 0usize;
    let mut last = wz_ir::InstId::INVALID;
    for iid in callee.block_insts(entry) {
        let op = callee.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat | Opcode::ConstVec
        ) {
            non_const += 1;
            if non_const > 6 {
                return false;
            }
        }
        last = iid;
    }
    if !last.is_valid() {
        return false;
    }
    let term = callee.insts[last.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = callee.inst_raw_operands(&term);
    if ops.len() < 3 {
        return false;
    }
    for &raw_bb in &ops[1..3] {
        let bb = wz_ir::BlockId::new(raw_bb);
        if bb.index() < callee.blocks.len() {
            let mut n = 0usize;
            let mut b_last = wz_ir::InstId::INVALID;
            for iid in callee.block_insts(bb) {
                let op = callee.insts[iid.index()].op;
                if !matches!(op, Opcode::ConstInt | Opcode::ConstZero) {
                    n += 1;
                }
                b_last = iid;
            }
            if n <= 6 && b_last.is_valid() {
                let mut cur_last = callee.insts[b_last.index()];
                let mut reaches_ret = cur_last.op == Opcode::Return;
                let mut hops = 0usize;
                while !reaches_ret && cur_last.op == Opcode::Jump && hops < 3 {
                    let jops = callee.inst_raw_operands(&cur_last);
                    let Some(&next_raw) = jops.first() else {
                        break;
                    };
                    let next_bb = wz_ir::BlockId::new(next_raw);
                    if next_bb.index() >= callee.blocks.len() {
                        break;
                    }
                    let mut it = callee.block_insts(next_bb);
                    let Some(only) = it.next() else {
                        break;
                    };
                    if it.next().is_some() {
                        break;
                    }
                    cur_last = callee.insts[only.index()];
                    reaches_ret = cur_last.op == Opcode::Return;
                    hops += 1;
                }
                if reaches_ret {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` for small call-free, loop-free, non-FP `#[inline]` leaf helpers
/// (e.g. `core::hash::sip::u8to64_le` ~36 insts, or fast-return leaves like
/// `encode_utf8_raw_unchecked` ~66 insts) so multi-caller penalties do not keep them
/// out-of-line in `Tier::Default` callers.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_small_hint_pure_leaf(
    callee: &Function,
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    inline_hint: bool,
    is_drop_glue: bool,
    has_calls: bool,
    has_fp: bool,
    has_invoke_or_dealloc: bool,
    callee_has_loop: bool,
    is_bloat: bool,
    has_const_int_arg: bool,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    if !(aggressive
        && tier != crate::Tier::Cold
        && !caller_cold
        && !caller_rec
        && !same_scc
        && inline_hint
        && !is_drop_glue
        && !has_calls
        && !has_fp
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && !is_bloat
        && caller_non_cold_insts <= if has_tiny_entry_fast_ret(callee) { 1200 } else { 600 })
    {
        return false;
    }
    if callee_inst_count <= 48
        && (tier == crate::Tier::Hot || has_const_int_arg || callee_inst_count <= 40)
    {
        return true;
    }
    callee_inst_count <= 72 && has_tiny_entry_fast_ret(callee)
}

/// Returns `true` when a tiny wrapper (`caller_non_cold_insts <= 80`) passes a constant
/// integer argument into a dual-caller internal `#[inline]` loop-free helper
/// (e.g. `DateTime<Utc>::to_rfc3339_opts` calling `write_rfc3339<String>` with `offset = 0`),
/// exposing constant folding and eliminating wrapper/invoke overhead.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_small_wrapper_hint_callee(
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    callee_rec: bool,
    inline_hint: bool,
    is_internal_or_private: bool,
    is_drop_glue: bool,
    callee_has_loop: bool,
    has_const_int_arg: bool,
    caller_site_count: usize,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    aggressive
        && tier != crate::Tier::Cold
        && !caller_cold
        && !caller_rec
        && !same_scc
        && !callee_rec
        && inline_hint
        && is_internal_or_private
        && !is_drop_glue
        && !callee_has_loop
        && has_const_int_arg
        && caller_site_count <= 2
        && caller_non_cold_insts <= 80
        && non_cold_insts <= 360
        && callee_inst_count <= 480
}

/// Returns `true` for small call-free `#[inline]` leaf helpers allowed to inline even at
/// `Tier::Cold`: either unescaping a local stack slot (`<= 96` insts) or a tiny single-caller
/// internal leaf (`<= 32` insts, e.g. `httparse::simd::swar::match_tail` marked `#[cold] #[inline]`)
/// whose inlining deletes the standalone function and eliminates caller-saved NEON spills.
#[allow(clippy::too_many_arguments)]
pub(super) fn allow_cold_hint_leaf(
    opt_default_or_aggr: bool,
    caller_cold: bool,
    inline_hint: bool,
    is_drop_glue: bool,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    has_local_slot_arg: bool,
    is_internal_or_private: bool,
    caller_site_count: usize,
    callee_inst_count: usize,
) -> bool {
    opt_default_or_aggr
        && !caller_cold
        && inline_hint
        && !is_drop_glue
        && !has_calls
        && !has_invoke_or_dealloc
        && ((callee_inst_count <= 96 && has_local_slot_arg)
            || (is_internal_or_private && caller_site_count == 1 && callee_inst_count <= 32))
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, Linkage, ModuleBuilder, Opcode, TypeId, ValueFlags,
        verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::analysis::{CallGraph, compute_module_effects};
    use crate::passes::{DseAdcePass, GvnPass, InlinePass, LicmPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    /// Inlining `helper(src: noalias ptr, dst: noalias ptr)` called with pointers loaded from
    /// opaque memory (`BaseObj::Value`) must preserve disjointness so GVN forwards `*src` across
    /// `*dst = ...` and DSE removes redundant dead stores to `*dst` across loads from `*src`.
    /// The copy writes what was zeroed before, although it also reads through the other pointer,
    /// which the zeroing stays away from.
    #[test]
    fn a_copy_between_two_scopes_overwrites_both_kinds_of_facts() {
        let text = r#"target = "aarch64-apple-darwin"
func @fill(%dst: ptr [noalias nonnull], %src: ptr [noalias readonly nonnull]) [cc=rust linkage=internal] {
bb0:
  %zero: i64 = const.i64 0
  %eight: i64 = const.i64 8
  store %dst, %zero, align 8
  memcpy %dst, %src, %eight, align 8
  ret
}
func @caller(%places: ptr [nonnull]) -> i64 {
bb0:
  %eight: i64 = const.i64 8
  %dst: ptr = load %places, align 8
  %second: ptr = ptr_offset %places, %eight
  %src: ptr = load %second, align 8
  call @fill(%dst, %src)
  %copied: i64 = load %dst, align 8
  ret %copied
}
"#;
        let mut m = wz_ir::parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(InlinePass);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
        let loads = (0..caller.blocks.len())
            .flat_map(|block| caller.block_insts(wz_ir::BlockId::from_usize(block)))
            .filter(|id| caller.insts[id.index()].op == Opcode::Load)
            .count();

        assert!(caller.has_alias_scopes(), "the call was not inlined");
        assert_eq!(loads, 3, "the copied value was taken for the zero before it");
    }

    /// The second access may go to the parameter or to a place that has nothing to do with it, so
    /// a store to that place still counts.
    #[test]
    fn an_access_through_one_of_two_pointers_belongs_to_no_scope() {
        let text = r#"target = "aarch64-apple-darwin"
func @pick(%own: ptr [noalias nonnull], %places: ptr [nonnull], %which: i1) -> i64 [cc=rust linkage=internal] {
bb0:
  %other: ptr = load %places, align 8
  %chosen: ptr = select %which, %own, %other
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  store %chosen, %one, align 8
  store %other, %two, align 8
  %seen: i64 = load %chosen, align 8
  ret %seen
}
func @caller(%places: ptr [nonnull], %which: i1) -> i64 {
bb0:
  %eight: i64 = const.i64 8
  %second: ptr = ptr_offset %places, %eight
  %own: ptr = load %second, align 8
  %seen: i64 = call @pick(%own, %places, %which)
  ret %seen
}
"#;
        let mut m = wz_ir::parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(InlinePass);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
        let loads = (0..caller.blocks.len())
            .flat_map(|block| caller.block_insts(wz_ir::BlockId::from_usize(block)))
            .filter(|id| caller.insts[id.index()].op == Opcode::Load)
            .count();

        assert_eq!(loads, 3, "the store to the other place was ignored");
    }

    #[test]
    fn scoped_noalias_survives_inlining_for_gvn_and_dse() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let helper = mb.declare_function(
            "copy_and_sum",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(helper);
            let (src, dst) = (b.param(0), b.param(1));
            b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
            b.add_value_flags(dst, ValueFlags::NO_ALIAS);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let a = b.load(src, TypeId::I64, 8);
            b.store(dst, a, 8); // dead overwritten store!
            let b_load = b.load(src, TypeId::I64, 8); // redundant load across store to `dst`!
            let sum = b.add(a, b_load);
            b.store(dst, sum, 8);
            b.ret(&[sum]);
            b.finish();
        }

        // Caller loads `p_src` and `p_dst` from an opaque struct pointer `ctx`, so post-inline
        // both are `BaseObj::Value(Load)` — ordinary AA returns `MayAlias`!
        let caller = mb.declare_function(
            "caller_struct_ptrs",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller);
            let ctx = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c8 = b.const_int(TypeId::I64, 8);
            let p_src = b.load(ctx, TypeId::PTR, 8);
            let ctx8 = b.ptr_offset(ctx, c8);
            let p_dst = b.load(ctx8, TypeId::PTR, 8);
            let res = b.call(helper, &[p_src, p_dst], TypeId::I64, None, None).unwrap();
            b.ret(&[res]);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(helper).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let cf = m.defined_func(caller).unwrap();
        let i64_loads: usize = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&i| {
                cf.insts[i.index()].op == Opcode::Load
                    && cf.value_type(cf.insts[i.index()].result) == Some(TypeId::I64)
            })
            .count();
        let i64_stores: usize = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&i| cf.insts[i.index()].op == Opcode::Store)
            .count();
        assert_eq!(i64_loads, 1, "GVN must forward *src across noalias store to *dst");
        assert_eq!(i64_stores, 1, "DSE must eliminate overwritten store to *dst across *src load");
    }

    #[test]
    fn readonly_noalias_param_loads_survive_calls_in_licm_and_gvn() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let opaque_cb = mb.declare_extern(
            "opaque_cb",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );

        let build_case = |mb: &mut ModuleBuilder, name: &str, flags: ValueFlags| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let (p, n) = (b.param(0), b.param(1));
            b.add_value_flags(p, flags);
            let [entry, hdr, body, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let init_v = b.load(p, TypeId::I64, 8);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(entry, z)]);
            let (ap, acc) = b.phi(TypeId::I64, &[(entry, init_v)]);
            let more = b.icmp(ICmpPred::Ult, iv, n);
            b.branch(more, body, exit);

            b.switch_to_block(body);
            // Passes `p` itself to an opaque external call! Only `NO_ALIAS | READ_ONLY` proves
            // `*p` cannot be mutated by `opaque_cb(p)`.
            b.call(opaque_cb, &[p], TypeId::VOID, None, None);
            let cur = b.load(p, TypeId::I64, 8);
            let next_acc = b.add(acc, cur);
            let next_i = b.add(iv, one);
            b.add_phi_incoming(ip, body, next_i);
            b.add_phi_incoming(ap, body, next_acc);
            b.jump(hdr);

            b.switch_to_block(exit);
            b.ret(&[acc]);
            b.finish();
            fid
        };

        let f_imm = build_case(
            &mut mb,
            "imm_ro_na",
            ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY),
        );
        let f_ro_only = build_case(&mut mb, "ro_only", ValueFlags::READ_ONLY);
        let f_na_only = build_case(&mut mb, "na_only", ValueFlags::NO_ALIAS);

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LicmPass);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let count_body_loads = |fid| {
            let f = m.defined_func(fid).unwrap();
            f.block_insts(wz_ir::BlockId::new(2))
                .filter(|&i| f.insts[i.index()].op == Opcode::Load)
                .count()
        };
        assert_eq!(
            count_body_loads(f_imm),
            0,
            "NO_ALIAS | READ_ONLY param load must hoist/forward across opaque call taking p"
        );
        assert_eq!(
            count_body_loads(f_ro_only),
            1,
            "READ_ONLY without NO_ALIAS must NOT hoist across opaque call"
        );
        assert_eq!(
            count_body_loads(f_na_only),
            1,
            "NO_ALIAS without READ_ONLY must NOT hoist across opaque call taking p"
        );
    }

    /// Case A (loop INSIDE inlined callee): LICM hoists invariant `*src` load out of the loop.
    /// Case B (inlined callee INSIDE a loop): LICM must NOT hoist `*src` across iterations!
    #[test]
    fn scoped_noalias_licm_case_a_hoists_and_case_b_stays_sound() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Case A callee: loops internally while reading `*src` and writing `dst[i]`.
        let callee_loop = mb.declare_function(
            "callee_with_loop",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(callee_loop);
            let (src, dst, n) = (b.param(0), b.param(1), b.param(2));
            b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
            b.add_value_flags(dst, ValueFlags::NO_ALIAS);
            b.set_param_deref(0, 8, 8);
            let [b_pre, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b_pre);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            b.jump(b_hdr);
            b.switch_to_block(b_hdr);
            let (iphi, iv) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let cmp = b.icmp(ICmpPred::Ult, iv, n);
            b.branch(cmp, b_body, b_exit);
            b.switch_to_block(b_body);
            let v = b.load(src, TypeId::I64, 8);
            let off = b.mul(iv, c8);
            let dp = b.ptr_offset(dst, off);
            b.store(dp, v, 8);
            let next = b.add(iv, c1);
            b.add_phi_incoming(iphi, b_body, next);
            b.jump(b_hdr);
            b.switch_to_block(b_exit);
            b.ret(&[]);
            b.finish();
        }

        let caller_a = mb.declare_function(
            "caller_case_a",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller_a);
            let (ctx, n) = (b.param(0), b.param(1));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c8 = b.const_int(TypeId::I64, 8);
            let p_src = b.load(ctx, TypeId::PTR, 8);
            let ctx8 = b.ptr_offset(ctx, c8);
            let p_dst = b.load(ctx8, TypeId::PTR, 8);
            // Guarantee `p_src` is dereferenceable before loop.
            let _ = b.load(p_src, TypeId::I64, 8);
            b.call(callee_loop, &[p_src, p_dst, n], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }

        // Case B callee: single step `dst[0] = *src + 1`, called inside caller's loop where
        // `dst` of iter `i` could alias `src` of iter `i+1`.
        let step_fn = mb.declare_function(
            "step_noalias",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(step_fn);
            let (src, dst) = (b.param(0), b.param(1));
            b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
            b.add_value_flags(dst, ValueFlags::NO_ALIAS);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c1 = b.const_int(TypeId::I64, 1);
            let v = b.load(src, TypeId::I64, 8);
            let nv = b.add(v, c1);
            b.store(dst, nv, 8);
            b.ret(&[nv]);
            b.finish();
        }

        let caller_b = mb.declare_function(
            "caller_case_b",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller_b);
            let (base, out_ptr, n) = (b.param(0), b.param(1), b.param(2));
            let [b_pre, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b_pre);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let _ = b.load(base, TypeId::I64, 8);
            b.jump(b_hdr);
            b.switch_to_block(b_hdr);
            let (iphi, iv) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let (aphi, acc) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let cmp = b.icmp(ICmpPred::Ult, iv, n);
            b.branch(cmp, b_body, b_exit);
            b.switch_to_block(b_body);
            // Each iteration selects `src`/`dst` from `base`/`out_ptr` (may swap across iters!).
            let even = b.binop(Opcode::And, InstFlags::NONE, iv, c1);
            let is0 = b.icmp(ICmpPred::Eq, even, c0);
            let d = b.select(is0, out_ptr, base);
            let s = b.select(is0, base, out_ptr);
            let r = b.call(step_fn, &[s, d], TypeId::I64, None, None).unwrap();
            let nacc = b.add(acc, r);
            let next = b.add(iv, c1);
            b.add_phi_incoming(iphi, b_body, next);
            b.add_phi_incoming(aphi, b_body, nacc);
            b.jump(b_hdr);
            b.switch_to_block(b_exit);
            b.ret(&[acc]);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(callee_loop).unwrap().meta.linkage = Linkage::Internal;
        m.defined_func_mut(step_fn).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&m).unwrap();

        // Also check `cannot_panic` distinguishes loop-only functions (`cannot_panic = true`,
        // `willreturn = false`) from trapping functions (`cannot_panic = false`).
        let cg = CallGraph::compute(&m);
        let eff = compute_module_effects(&m, &cg);
        assert!(eff[&callee_loop].cannot_panic);
        assert!(!eff[&callee_loop].willreturn);
        assert!(eff[&step_fn].cannot_panic);

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.add_function_pass(LicmPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // Case A: loop body in `caller_case_a` must have ZERO `i64` loads (hoisted to preheader!).
        let fa = m.defined_func(caller_a).unwrap();
        let cfg_a = crate::analysis::CfgInfo::compute(fa);
        let dom_a = crate::analysis::DomTree::compute(fa, &cfg_a);
        let lf_a = crate::analysis::LoopForest::compute(fa, &cfg_a, &dom_a);
        assert_eq!(lf_a.loops.len(), 1);
        let loop_i64_loads: usize = lf_a.loops[0]
            .blocks
            .iter()
            .flat_map(|&bb| fa.block_insts(bb))
            .filter(|&i| {
                fa.insts[i.index()].op == Opcode::Load
                    && fa.value_type(fa.insts[i.index()].result) == Some(TypeId::I64)
            })
            .count();
        assert_eq!(
            loop_i64_loads, 0,
            "Case A: LICM must hoist `*src` out of loop enclosed by inlined NO_ALIAS scope"
        );
    }

    #[test]
    fn inlines_17inst_guarded_rawvec_drop_and_36inst_hint_pure_leaf_at_default_tier() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            wz_ir::Signature {
                params: vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                returns: vec![],
                calling_conv: CallingConv::C,
                variadic: false,
                param_attrs: vec![],
                ret_attrs: vec![],
            },
        );

        // 17-instruction `RawVec<ClassUnicodeRange>::drop` model (early ret if cap == 0,
        // shl by 3, second zero check, tail_call __rust_dealloc).
        let rawvec_drop = mb.declare_function(
            "_RNvXs4_alloc7raw_vec6RawVecDrop4drop",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(rawvec_drop);
            let p = b.param(0);
            let [b0, b1, b2, b3, b4] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let cap = b.load(p, TypeId::I64, 8);
            let is0 = b.icmp(ICmpPred::Eq, cap, c0);
            b.branch(is0, b1, b2);
            b.switch_to_block(b1);
            b.ret(&[]);
            b.switch_to_block(b2);
            let c3 = b.const_int(TypeId::I64, 3);
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, cap, c3);
            let ptr_f = b.ptr_offset(p, c8);
            let buf = b.load(ptr_f, TypeId::PTR, 8);
            let bz = b.icmp(ICmpPred::Eq, bytes, c0);
            b.branch(bz, b3, b4);
            b.switch_to_block(b3);
            b.jump(b1);
            b.switch_to_block(b4);
            b.tail_call(dealloc, &[buf, bytes, c4], None);
            b.finish();
        }

        // 36-instruction call-free `inline_hint` leaf (models `u8to64_le` after 4L.1).
        let hint_leaf = mb.declare_function(
            "u8to64_le_leaf",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(hint_leaf);
            let (mut x, n) = (b.param(0), b.param(1));
            let [b0, b1, b2, b3] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let cmp = b.icmp(ICmpPred::Ult, c3, n);
            b.branch(cmp, b1, b2);
            b.switch_to_block(b1);
            for _ in 0..14 {
                x = b.add(x, c1);
            }
            b.jump(b3);
            b.switch_to_block(b2);
            let mut y = b.param(0);
            for _ in 0..12 {
                y = b.binop(Opcode::Xor, InstFlags::NONE, y, n);
            }
            b.jump(b3);
            b.switch_to_block(b3);
            let (_, res) = b.phi(TypeId::I64, &[(b1, x), (b2, y)]);
            b.ret(&[res]);
            b.finish();
        }

        // Four callers of `hint_leaf` (triggering `caller_site_count >= 3`) + medium caller
        // (`> 40` live insts) calling `rawvec_drop`.
        let mut callers = Vec::new();
        for ci in 0..4usize {
            let cid = mb.declare_function(
                &format!("caller_{ci}"),
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut b = mb.build_function(cid);
                let (p, mut acc) = (b.param(0), b.param(1));
                let bb = b.create_block();
                b.switch_to_block(bb);
                let c1 = b.const_int(TypeId::I64, 1);
                let c2 = b.const_int(TypeId::I64, 2);
                for _ in 0..45 {
                    acc = b.add(acc, c1);
                }
                let r = b
                    .call(hint_leaf, &[acc, c2], TypeId::I64, None, None)
                    .unwrap();
                b.call(rawvec_drop, &[p], TypeId::VOID, None, None);
                b.ret(&[r]);
                b.finish();
            }
            callers.push(cid);
        }

        let mut m = mb.finish();
        m.defined_func_mut(rawvec_drop).unwrap().meta.linkage = Linkage::Internal;
        let lf = m.defined_func_mut(hint_leaf).unwrap();
        lf.meta.linkage = Linkage::Internal;
        lf.meta.inline_hint = true;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let c0 = m.defined_func(callers[0]).unwrap();
        let remaining_calls: Vec<String> = (0..c0.blocks.len())
            .flat_map(|bi| c0.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = &c0.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::TailCall)
                    .then(|| c0.aux_calls.get(inst.aux as usize))
                    .flatten()
                    .and_then(|cd| match cd.target {
                        wz_ir::CallTarget::Direct(f) => m.func_name(f).map(str::to_owned),
                        _ => None,
                    })
            })
            .collect();
        assert!(
            !remaining_calls.iter().any(|n| n.contains("u8to64_le_leaf")),
            "36-inst inline_hint leaf must inline into multi-caller Default site; calls={remaining_calls:?}"
        );
        assert!(
            !remaining_calls.iter().any(|n| n.contains("RawVecDrop4drop")),
            "17-inst guarded RawVec::drop must inline into >40-inst caller; calls={remaining_calls:?}"
        );
    }

    #[test]
    fn inlines_single_caller_cold_inline_hint_leaf_like_httparse_match_tail() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let match_tail = mb.declare_function(
            "httparse_match_tail",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(match_tail);
            let (p, n) = (b.param(0), b.param(1));
            let [b0, b1, b2, b3] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let z8 = b.const_int(TypeId::I8, 0);
            b.jump(b1);
            b.switch_to_block(b1);
            let (ip, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let done = b.icmp(ICmpPred::Eq, iv, n);
            b.branch(done, b3, b2);
            b.switch_to_block(b2);
            let ptr = b.ptr_offset(p, iv);
            let byte = b.load(ptr, TypeId::I8, 1);
            let ok = b.icmp(ICmpPred::Ne, byte, z8);
            let next = b.add(iv, c1);
            b.add_phi_incoming(ip, b2, next);
            b.branch(ok, b1, b3);
            b.switch_to_block(b3);
            let (_, out) = b.phi(TypeId::I64, &[(b1, n), (b2, iv)]);
            b.ret(&[out]);
            b.finish();
        }

        let caller = mb.declare_function(
            "parse_headers_caller",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller);
            let (p, n) = (b.param(0), b.param(1));
            let [b0, b_fast, b_cold] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c8 = b.const_int(TypeId::I64, 8);
            let big = b.icmp(ICmpPred::Uge, n, c8);
            b.branch(big, b_fast, b_cold);
            b.switch_to_block(b_fast);
            b.ret(&[n]);
            b.switch_to_block(b_cold);
            let r = b
                .call(match_tail, &[p, n], TypeId::I64, None, None)
                .unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let mut m = mb.finish();
        let mt = m.defined_func_mut(match_tail).unwrap();
        mt.meta.linkage = Linkage::Internal;
        mt.meta.cold = true;
        mt.meta.inline_hint = true;
        m.defined_func_mut(caller).unwrap().blocks[2].cold = true;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let cf = m.defined_func(caller).unwrap();
        let has_call = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| cf.insts[iid.index()].op == Opcode::Call);
        assert!(
            !has_call,
            "single-caller cold #[inline] call-free leaf (match_tail) must inline"
        );
    }

    #[test]
    fn inlines_hot_cold_call_leaf_like_put_bits_and_pure_66_inst_hint_leaf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let cold_trap = mb.declare_extern(
            "cold_flush_trap",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        // `put_bits`-shaped leaf: ~40 hot insts + 1 tiny loop + 1 cold call, called 6x in a loop.
        let put_bits = mb.declare_function(
            "put_bits_like",
            vec![TypeId::PTR, TypeId::I32, TypeId::I32],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(put_bits);
            let (p, bits, len) = (b.param(0), b.param(1), b.param(2));
            let [b0, b1, b_loop, b_exit, b_cold] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I32, 0);
            let c8 = b.const_int(TypeId::I32, 8);
            let c31 = b.const_int(TypeId::I32, 31);
            let ok = b.icmp(ICmpPred::Ule, len, c31);
            b.branch(ok, b1, b_cold);
            b.switch_to_block(b1);
            let cur = b.load(p, TypeId::I32, 4);
            let merged = b.binop(Opcode::Or, InstFlags::NONE, cur, bits);
            b.jump(b_loop);
            b.switch_to_block(b_loop);
            let (vp, vv) = b.phi(TypeId::I32, &[(b1, merged)]);
            let (np, nv) = b.phi(TypeId::I32, &[(b1, len)]);
            let nxt_v = b.binop(Opcode::LShr, InstFlags::NONE, vv, c8);
            let nxt_n = b.binop(Opcode::Sub, InstFlags::NONE, nv, c8);
            let cont = b.icmp(ICmpPred::Uge, nxt_n, c8);
            b.add_phi_incoming(vp, b_loop, nxt_v);
            b.add_phi_incoming(np, b_loop, nxt_n);
            b.branch(cont, b_loop, b_exit);
            b.switch_to_block(b_exit);
            b.store(p, nxt_v, 4);
            b.ret(&[]);
            b.switch_to_block(b_cold);
            let _ = b.call(cold_trap, &[], TypeId::VOID, None, None);
            let _ = c0;
            b.ret(&[]);
            b.finish();
        }

        // 60-inst pure `#[inline]` leaf (like `encode_utf8_raw_unchecked`), called 4x at Default.
        let encode_utf8 = mb.declare_function(
            "encode_utf8_like",
            vec![TypeId::I32, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(encode_utf8);
            let (ch, dst) = (b.param(0), b.param(1));
            let [b0, b_ascii, b_multi] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c128 = b.const_int(TypeId::I32, 128);
            let c1 = b.const_int(TypeId::I32, 1);
            let is_ascii = b.icmp(ICmpPred::Ult, ch, c128);
            b.branch(is_ascii, b_ascii, b_multi);
            b.switch_to_block(b_ascii);
            let byte = b.cast(Opcode::Trunc, ch, TypeId::I8);
            b.store(dst, byte, 1);
            b.ret(&[]);
            b.switch_to_block(b_multi);
            let mut acc = ch;
            for _ in 0..50 {
                acc = b.binop(Opcode::Xor, InstFlags::NONE, acc, c1);
            }
            let b2 = b.cast(Opcode::Trunc, acc, TypeId::I8);
            b.store(dst, b2, 1);
            b.ret(&[]);
            b.finish();
        }

        let caller = mb.declare_function(
            "hot_caller",
            vec![TypeId::PTR, TypeId::I32, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller);
            let (p, x, n) = (b.param(0), b.param(1), b.param(2));
            let [b0, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I32, 3);
            let c5 = b.const_int(TypeId::I32, 5);
            // 4 Default sites to `encode_utf8_like`
            for _ in 0..4 {
                let _ = b.call(encode_utf8, &[x, p], TypeId::VOID, None, None);
            }
            b.jump(b_hdr);
            b.switch_to_block(b_hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let cmp = b.icmp(ICmpPred::Ult, iv, n);
            b.branch(cmp, b_body, b_exit);
            b.switch_to_block(b_body);
            // 6 Hot loop sites to `put_bits_like`
            for _ in 0..6 {
                let _ = b.call(put_bits, &[p, c3, c5], TypeId::VOID, None, None);
            }
            let next = b.add(iv, c1);
            b.add_phi_incoming(ip, b_body, next);
            b.jump(b_hdr);
            b.switch_to_block(b_exit);
            b.ret(&[]);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(put_bits).unwrap().meta.linkage = Linkage::Internal;
        m.defined_func_mut(put_bits).unwrap().blocks[4].cold = true;
        let eu = m.defined_func_mut(encode_utf8).unwrap();
        eu.meta.linkage = Linkage::Internal;
        eu.meta.inline_hint = true;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let cf = m.defined_func(caller).unwrap();
        let remaining: Vec<String> = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = cf.insts[iid.index()];
                if inst.op != Opcode::Call {
                    return None;
                }
                let cd = cf.aux_calls.get(inst.aux as usize)?;
                match cd.target {
                    wz_ir::CallTarget::Direct(fid) => m
                        .defined_func(fid)
                        .map(|f| f.name.clone()),
                    _ => None,
                }
            })
            .collect();
        assert!(
            !remaining.iter().any(|n| n.contains("put_bits_like")),
            "put_bits-shaped hot cold-call leaf must inline; remaining={remaining:?}"
        );
        assert!(
            !remaining.iter().any(|n| n.contains("encode_utf8_like")),
            "60-inst pure #[inline] leaf must inline across 4 Default sites; remaining={remaining:?}"
        );
    }

    #[test]
    fn inlines_tiny_local_slot_two_call_helper_and_large_caller_hint_leaf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let wake_ext = mb.declare_extern(
            "wake_by_val",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );

        // Models `Wakers::wake(&mut local_wakers)`: 2 non-cold calls, ~24 insts, local slot arg.
        let wake_helper = mb.declare_function(
            "wakers_wake_like",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(wake_helper);
            let p = b.param(0);
            let [b0, b1, b2, b3, b4] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c0 = b.const_zero(TypeId::PTR);
            let c8 = b.const_int(TypeId::I64, 8);
            let w1 = b.load(p, TypeId::PTR, 8);
            let has1 = b.icmp(ICmpPred::Ne, w1, c0);
            b.branch(has1, b1, b2);
            b.switch_to_block(b1);
            let _ = b.call(wake_ext, &[w1], TypeId::VOID, None, None);
            b.jump(b2);
            b.switch_to_block(b2);
            let p2 = b.ptr_offset(p, c8);
            let w2 = b.load(p2, TypeId::PTR, 8);
            let has2 = b.icmp(ICmpPred::Ne, w2, c0);
            b.branch(has2, b3, b4);
            b.switch_to_block(b3);
            let _ = b.call(wake_ext, &[w2], TypeId::VOID, None, None);
            b.jump(b4);
            b.switch_to_block(b4);
            b.ret(&[]);
            b.finish();
        }

        // Models `next_code_point` (~44 insts, `#[inline]`, call-free) called from a 550-inst
        // `Tier::Default` caller (`StrftimeItems::parse_next_item`).
        let utf8_leaf = mb.declare_function(
            "next_code_point_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(utf8_leaf);
            let mut x = b.param(0);
            let [b0, b_ascii, b_multi] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let c128 = b.const_int(TypeId::I64, 128);
            let c1 = b.const_int(TypeId::I64, 1);
            let is_ascii = b.icmp(ICmpPred::Ult, x, c128);
            b.branch(is_ascii, b_ascii, b_multi);
            b.switch_to_block(b_ascii);
            b.ret(&[x]);
            b.switch_to_block(b_multi);
            for _ in 0..38 {
                x = b.binop(Opcode::Xor, InstFlags::NONE, x, c1);
            }
            b.ret(&[x]);
            b.finish();
        }

        let mut callers = Vec::new();
        for ci in 0..3usize {
            let cid = mb.declare_function(
                &format!("tokio_chrono_caller_{ci}"),
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut b = mb.build_function(cid);
                let (src, mut acc) = (b.param(0), b.param(1));
                let bb = b.create_block();
                b.switch_to_block(bb);
                let slot = b.create_slot(16, 8);
                let sp = b.addr_of_slot(slot);
                let v0 = b.load(src, TypeId::PTR, 8);
                b.store(sp, v0, 8);
                let c1 = b.const_int(TypeId::I64, 1);
                for _ in 0..520 {
                    acc = b.add(acc, c1);
                }
                let _ = b.call(wake_helper, &[sp], TypeId::VOID, None, None);
                let r = b.call(utf8_leaf, &[acc], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            callers.push(cid);
        }

        let mut m = mb.finish();
        m.defined_func_mut(wake_helper).unwrap().meta.linkage = Linkage::Internal;
        let ul = m.defined_func_mut(utf8_leaf).unwrap();
        ul.meta.linkage = Linkage::Internal;
        ul.meta.inline_hint = true;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let cf = m.defined_func(callers[0]).unwrap();
        let remaining: Vec<String> = (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = cf.insts[iid.index()];
                (inst.op == Opcode::Call)
                    .then(|| cf.aux_calls.get(inst.aux as usize))
                    .flatten()
                    .and_then(|cd| match cd.target {
                        wz_ir::CallTarget::Direct(fid) => m.func_name(fid).map(str::to_owned),
                        _ => None,
                    })
            })
            .collect();
        assert!(
            !remaining.iter().any(|n| n.contains("wakers_wake_like")),
            "tiny 2-call local-slot helper must inline across 3 Default callers; remaining={remaining:?}"
        );
        assert!(
            !remaining.iter().any(|n| n.contains("next_code_point_like")),
            "44-inst #[inline] pure leaf must inline into 520-inst Default caller; remaining={remaining:?}"
        );
    }

    #[test]
    fn accepts_local_sret_consumer_const_sret_alloc_ctor_and_tiny_leaf_fn() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sret_sig = wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        sret_sig.param_attrs = vec![wz_ir::ParamAttrs::SRET; 1];
        sret_sig.param_attrs.resize(5, wz_ir::ParamAttrs::PLAIN);
        let fid = mb.declare_function_sig("try_alloc_like", sret_sig);
        {
            let mut b = mb.build_function(fid);
            let dst = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let z = b.const_int(TypeId::I64, 0);
            b.store(dst, z, 8);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        let f = m.defined_func_mut(fid).unwrap();
        f.meta.linkage = Linkage::Internal;
        assert!(super::is_tiny_call_free_leaf_fn(f));
        // Multi-const small sret alloc ctor (e.g. `RawVecInner::try_allocate_in`).
        assert!(super::is_hot_leaf_or_alloc_ctor(
            f, true, crate::Tier::Default, false, false, false, false, false, true, false,
            false, false, false, true, true, 3, 2, 68, 110, 1100,
        ));
        assert!(!super::is_hot_leaf_or_alloc_ctor(
            f, true, crate::Tier::Default, false, false, false, false, false, true, false,
            false, false, false, true, true, 2, 2, 68, 110, 1100,
        ));
        // Hot crate-local small-loop sret consumer (e.g. `Captures::extract<4>`).
        assert!(super::is_hot_leaf_or_alloc_ctor(
            f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
            false, false, true, true, true, 0, 2, 120, 240, 1400,
        ));
        assert!(!super::is_hot_leaf_or_alloc_ctor(
            f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
            false, false, true, true, true, 0, 3, 120, 240, 1400,
        ));
        f.meta.linkage = Linkage::External;
        assert!(!super::is_hot_leaf_or_alloc_ctor(
            f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
            false, false, true, true, true, 0, 2, 120, 240, 1400,
        ));
        // Call-free loop-free multi-block value-returning local-slot cursor helper
        // (e.g. `httparse::parse_version`).
        let mut parse_mb = ModuleBuilder::new(target);
        let pid = parse_mb.declare_function(
            "parse_version_like",
            vec![TypeId::PTR],
            vec![TypeId::I16],
            CallingConv::Rust,
        );
        {
            let mut b = parse_mb.build_function(pid);
            let p = b.param(0);
            let [b0, b1, b2] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let v = b.load(p, TypeId::I16, 2);
            let z = b.const_int(TypeId::I16, 0);
            let c = b.icmp(ICmpPred::Eq, v, z);
            b.branch(c, b1, b2);
            b.switch_to_block(b1);
            b.ret(&[z]);
            b.switch_to_block(b2);
            b.ret(&[v]);
            b.finish();
        }
        let pm = parse_mb.finish();
        let pf = pm.defined_func(pid).unwrap();
        assert!(super::is_hot_leaf_or_alloc_ctor(
            pf, true, crate::Tier::Default, false, false, false, false, false, false, false,
            false, false, false, false, true, 0, 0, 125, 160, 700,
        ));
        assert!(!super::is_hot_leaf_or_alloc_ctor(
            pf, true, crate::Tier::Default, false, false, false, false, false, true, false,
            false, false, false, false, true, 0, 1, 125, 160, 700,
        ));
    }
}

#[cfg(test)]
mod single_caller_tests {
    use super::single_caller_default_ok;

    fn fits(callee: usize, caller: usize) -> bool {
        single_caller_default_ok(callee, callee, caller, false, true, true)
    }

    #[test]
    fn a_medium_callee_fits_a_medium_caller() {
        assert!(fits(680, 260));
        assert!(fits(680, 400));
    }

    #[test]
    fn a_medium_callee_stays_out_of_a_large_caller() {
        assert!(!fits(680, 401));
        assert!(!fits(681, 400));
        assert!(!fits(460, 900));
    }
}
