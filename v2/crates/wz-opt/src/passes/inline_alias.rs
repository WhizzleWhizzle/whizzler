//! Scoped-`noalias` metadata propagation across inlining (`inline_call_site`).
//!
//! When inlining a callee with `ValueFlags::NO_ALIAS` pointer parameters (whose caller arguments
//! may be loaded from structs or heap objects rather than disjoint caller parameters/slots),
//! assigns fresh scope bits in `caller.alias_scopes` (recording `callee_entry` as each bit's
//! scope entry block) and tags every cloned memory instruction with `(scope_mask, noalias_mask)`
//! based on which safe `NO_ALIAS` callee parameters can flow into its pointer operand(s).
//! Pre-existing callee scopes from nested inlines are shifted cleanly into `caller` when bit
//! budget (`<= 64` bits per caller) permits.

use wz_ir::{AliasScopeTable, BlockId, Function, InstId, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::alias::compute_noalias_param_safe;

const MAX_ALIAS_SCOPE_BITS: usize = 64;

#[inline]
pub(super) fn is_scoped_mem_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Load
            | Opcode::Store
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

/// Populates `caller.alias_scopes` for the cloned memory instructions `cloned_mem_insts`
/// (`(callee_iid, caller_iid)` pairs) from one inlined call to `callee` entering at `callee_entry`.
pub(super) fn propagate_inlined_alias_scopes(
    caller: &mut Function,
    callee: &Function,
    callee_entry: BlockId,
    block_map: &[BlockId],
    cloned_mem_insts: &[(InstId, InstId)],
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
        let param_safe = compute_noalias_param_safe(callee, None);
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
    constant_inputs: u8,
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
        && constant_inputs >= 1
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
    // Loop-free `#[inline]` local-slot helpers with `<= 2` non-cold calls (e.g.
    // `HeaderMap::{try_insert_entry, contains_key, get2}`, `Bytes::from::<Vec<u8>>`):
    // inlining removes CSR frame setup and exposes the caller's slots to SROA.
    // Callees with a tiny call-free entry fast-return (e.g. `entries.is_empty() -> None`)
    // remain eligible in larger callers up to `2400` non-cold insts.
    if inline_hint
        && !has_sret
        && has_calls
        && has_local_slot_arg
        && !callee_has_loop
        && non_cold_calls <= 2
        && non_cold_insts <= 115
        && callee_inst_count <= 240
        && (caller_non_cold_insts <= 1100
            || (caller_non_cold_insts <= 2400 && has_tiny_entry_fast_ret(callee)))
    {
        return true;
    }
    // Small internal hot-loop closures with a tiny inner loop and zero non-cold calls
    // (e.g. `aho_corasick::dfa::Builder::finish_build_both_starts::{{closure}}`).
    if is_hot
        && !has_eh
        && has_local_slot_arg
        && matches!(callee.meta.linkage, wz_ir::Linkage::Internal | wz_ir::Linkage::Private)
        && callee_has_loop
        && callee.blocks.len() <= 20
        && non_cold_calls == 0
        && non_cold_insts <= 110
        && callee_inst_count <= 160
        && caller_non_cold_insts <= 3600
    {
        return true;
    }
    // Tiny cold-panic / unwrap helpers with zero hot calls (e.g. `panic_if_poisoned`,
    // `Result::expect` wrappers): inlining replaces call overhead with a branch to a
    // cold panic block and exposes the unwrapped `MutexGuard`/struct to SROA.
    if has_calls
        && !callee_has_loop
        && non_cold_calls == 0
        && non_cold_insts <= 20
        && callee_inst_count <= 110
        && caller_non_cold_insts <= 2200
    {
        return true;
    }
    // Tiny loop-free, EH-free forwarding wrappers (e.g. `http::request::Builder::header`):
    // inlining removes wrapper frame/spill overhead and exposes constant arguments.
    if !has_eh
        && !callee_has_loop
        && non_cold_calls == 1
        && callee.blocks.len() <= 3
        && non_cold_insts <= 20
        && callee_inst_count <= 32
        && caller_non_cold_insts <= 3200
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
        && constant_inputs >= 3
        && callee.blocks.len() <= 24
        && non_cold_calls <= 3
        && non_cold_insts <= 95
        && callee_inst_count <= 200
        && caller_non_cold_insts <= if is_hot { 2000 } else { 1500 };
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
    // called from tiny forwarding wrappers (`SourceIndex::get`, `<= 36` non-cold insts)
    // or inside loops (`is_hot`, `<= 600` non-cold insts).
    let tiny_caller_pure_leaf = !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && !callee_has_loop
        && non_cold_insts <= 48
        && callee_inst_count <= if is_hot { 128 } else { 64 }
        && caller_non_cold_insts <= if is_hot { 600 } else { 36 };
    // A constant argument or a constant field controlling the entry branch
    // lets a state-update leaf specialize after inlining. Keep the existing
    // size limits for both opportunities.
    let constant_local_slot_leaf = has_local_slot_arg
        && !has_sret
        && !has_eh
        && !has_calls
        && !has_invoke_or_dealloc
        && constant_inputs >= 1
        && callee.sig.params.len() <= 3
        && callee.sig.returns.is_empty()
        && non_cold_insts <= 260
        && callee_inst_count <= 280
        && caller_non_cold_insts <= if is_hot { 1800 } else { 800 };
    small_call_free_leaf
        || small_hot_cold_call_leaf
        || small_hint_cold_call_leaf
        || fast_path_cold_slot_helper
        || tiny_slot_or_sret_helper
        || small_hint_pure_leaf
        || local_sret_consumer
        || const_sret_alloc_ctor
        || call_free_local_slot_helper
        || tiny_caller_pure_leaf
        || constant_local_slot_leaf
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
        || (non_cold_insts <= 680 && callee_inst_count <= 1050 && caller_non_cold_insts <= 260)
        || (!has_fp
            && !is_drop_glue
            && !is_cold_heavy
            && non_cold_insts <= 1700
            && callee_inst_count <= 2000
            && caller_non_cold_insts <= 180)
        || (!has_fp
            && !is_drop_glue
            && !is_cold_heavy
            && non_cold_insts <= 180
            && callee_inst_count <= 360
            && caller_non_cold_insts <= 2400)
        || (!has_fp
            && !is_drop_glue
            && non_cold_insts <= 750
            && callee_inst_count <= 2400
            && caller_non_cold_insts <= 24)
}

/// Returns `true` for a small, call-free, non-FP, non-EH leaf helper called from a `Tier::Hot`
/// site inside a medium non-recursive caller (`<= 2000` non-cold insts, e.g. `record_match` in
/// `miniz_oxide::deflate::core::compress_normal`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_hot_pure_leaf_in_medium_caller(
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    callee_cold: bool,
    caller_is_recursive: bool,
    is_same_scc: bool,
    is_drop_glue: bool,
    has_calls: bool,
    has_fp: bool,
    has_eh: bool,
    same_caller_sites: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    aggressive
        && tier == crate::Tier::Hot
        && !caller_cold
        && !callee_cold
        && !caller_is_recursive
        && !is_same_scc
        && !is_drop_glue
        && !has_calls
        && !has_fp
        && !has_eh
        && same_caller_sites <= 4
        && callee_inst_count <= 140
        && caller_non_cold_insts <= 2000
}

/// Returns `true` for compact local-slot or early-return `drop_glue` / `Drop::drop` helpers
/// (e.g. `drop_glue<BufKind<Bytes>>` with an empty-arm `Switch` or `MutexGuard<T>::drop`
/// with a single unlock tail call and cold panic check) safe to inline up to 2400 insts.
#[allow(clippy::too_many_arguments)]
pub(super) fn is_guarded_local_drop(
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    is_drop_glue: bool,
    has_local_slot_arg: bool,
    callee_has_loop: bool,
    has_eh: bool,
    entry_early_ret: bool,
    param_count: usize,
    non_cold_calls: u32,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    aggressive
        && tier != crate::Tier::Cold
        && !caller_cold
        && !caller_rec
        && !same_scc
        && is_drop_glue
        && !callee_has_loop
        && caller_non_cold_insts <= 2400
        && ((entry_early_ret
            && ((has_local_slot_arg && callee_inst_count <= 40)
                || (callee_inst_count <= 32 && non_cold_calls <= 2)))
            || (has_local_slot_arg
                && !has_eh
                && param_count == 1
                && non_cold_calls <= 1
                && non_cold_insts <= 32
                && callee_inst_count <= 64))
}

/// Returns a boosted inline threshold (`320`, or `0` if ineligible) for compact
/// loop-free non-FP `Tier::Default` helpers called from async state machines or imported
/// cross-CGU as `AvailableExternally` (e.g. `Inject::push`, `CachedDate::check`,
/// `Full<Bytes>::new`, `oneshot::Inner::complete`).
#[allow(clippy::too_many_arguments)]
pub(super) fn small_async_or_imported_threshold(
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    callee_rec: bool,
    is_drop_glue: bool,
    has_fp: bool,
    callee_has_loop: bool,
    linkage: wz_ir::Linkage,
    hot_site_count: usize,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> u32 {
    if !aggressive
        || tier != crate::Tier::Default
        || caller_cold
        || caller_rec
        || same_scc
        || callee_rec
        || is_drop_glue
        || has_fp
        || callee_has_loop
        || caller_non_cold_insts > 2600
    {
        return 0;
    }
    let is_avail = linkage == wz_ir::Linkage::AvailableExternally;
    let is_local = matches!(linkage, wz_ir::Linkage::Internal | wz_ir::Linkage::Private);
    if (is_avail || is_local)
        && non_cold_insts <= 64
        && callee_inst_count <= 145
        && (hot_site_count == 1
            || (is_avail
                && hot_site_count <= 3
                && non_cold_insts <= 58
                && callee_inst_count <= 135))
    {
        return 320;
    }
    0
}

#[allow(clippy::too_many_arguments)]
pub(super) fn is_tiny_leaf_or_fwd(
    level: wz_target::OptLevel,
    tier: crate::Tier,
    caller_cold: bool,
    is_drop_glue: bool,
    has_calls: bool,
    has_invoke_or_dealloc: bool,
    has_eh: bool,
    callee_inst_count: usize,
) -> bool {
    tier != crate::Tier::Cold
        && !caller_cold
        && matches!(level, wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive)
        && !is_drop_glue
        && !has_invoke_or_dealloc
        && ((!has_calls && callee_inst_count <= 44)
            || (level == wz_target::OptLevel::Aggressive && has_calls && !has_eh && callee_inst_count <= 28))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn is_small_non_fp_default_early(
    aggressive: bool,
    tier: crate::Tier,
    caller_cold: bool,
    caller_rec: bool,
    same_scc: bool,
    callee_rec: bool,
    is_drop_glue: bool,
    has_fp: bool,
    has_invoke_or_dealloc: bool,
    linkage: wz_ir::Linkage,
    caller_site_count: usize,
    callee_inst_count: usize,
    callee_stack_bytes: u64,
) -> bool {
    aggressive
        && tier == crate::Tier::Default
        && !caller_cold
        && !same_scc
        && !callee_rec
        && !is_drop_glue
        && !has_fp
        && ((!has_invoke_or_dealloc
            && matches!(linkage, wz_ir::Linkage::Internal | wz_ir::Linkage::Private)
            && caller_site_count == 1
            && callee_inst_count <= 130
            && (!caller_rec || callee_stack_bytes <= 64))
            || (!caller_rec
                && linkage == wz_ir::Linkage::AvailableExternally
                && ((caller_site_count == 1 && callee_inst_count <= 145)
                    || (caller_site_count <= 3 && callee_inst_count <= 135))))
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
    if !(opt_default_or_aggr
        && tier != crate::Tier::Cold
        && !caller_cold
        && !caller_rec
        && !same_scc
        && is_drop_glue
        && !has_switch
        && !has_eh
        && non_cold_calls <= 1)
    {
        return false;
    }
    if !callee_has_loop
        && entry_early_ret
        && callee_inst_count <= if has_invoke_or_dealloc { 24 } else { 28 }
        && caller_non_cold_insts <= if has_invoke_or_dealloc { 1400 } else { 2000 }
    {
        return true;
    }
    // Hot small non-EH lock-guard/refcount `Drop::drop` fast paths (e.g. `RwLockReadGuard::drop`,
    // `MutexGuard::drop` with an atomic CAS unlock loop and a cold contended tail call).
    tier == crate::Tier::Hot
        && !has_invoke_or_dealloc
        && callee_inst_count <= 64
        && caller_non_cold_insts <= 1400
}

/// Returns `true` when `callee` begins with a tiny call-free entry guard (`<= 8` non-const
/// insts ending in `Branch`) where one successor exits in `<= 12` call-free non-const insts
/// ending in `Return` (e.g. `encode_utf8_raw_unchecked`, `HeaderMap::get2`).
fn has_tiny_entry_fast_ret(callee: &Function) -> bool {
    if callee.blocks.len() < 2 {
        return false;
    }
    let entry = wz_ir::BlockId::new(0);
    let mut non_const = 0usize;
    let mut last = wz_ir::InstId::INVALID;
    for iid in callee.block_insts(entry) {
        let op = callee.insts[iid.index()].op;
        if matches!(
            op,
            Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::TailCall
        ) {
            return false;
        }
        if !matches!(
            op,
            Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat | Opcode::ConstVec
        ) {
            non_const += 1;
            if non_const > 8 {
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
            let mut has_call = false;
            for iid in callee.block_insts(bb) {
                let op = callee.insts[iid.index()].op;
                if matches!(
                    op,
                    Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::TailCall
                ) {
                    has_call = true;
                    break;
                }
                if !matches!(op, Opcode::ConstInt | Opcode::ConstZero) {
                    n += 1;
                }
                b_last = iid;
            }
            if !has_call && n <= 12 && b_last.is_valid() {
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
                    let mut only: Option<wz_ir::InstId> = None;
                    let mut too_many = false;
                    for iid in callee.block_insts(next_bb) {
                        let op = callee.insts[iid.index()].op;
                        if matches!(op, Opcode::Phi | Opcode::ConstInt | Opcode::ConstZero) {
                            continue;
                        }
                        if only.is_some() {
                            too_many = true;
                            break;
                        }
                        only = Some(iid);
                    }
                    let (false, Some(only)) = (too_many, only) else {
                        break;
                    };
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

/// A local aggregate returned by an invoke can be scalarized if the wrapper
/// immediately reads its tag. Keep the loop shared unless it has a cheap exit.
pub(super) fn reads_fast_sret_result(
    caller: &Function,
    callee: &Function,
    targets: Option<(BlockId, BlockId)>,
    args: &[u32],
) -> bool {
    let (Some((normal, _)), Some(&dst)) = (targets, args.first()) else {
        return false;
    };
    if !callee.meta.inline_hint
        || !matches!(callee.meta.linkage, wz_ir::Linkage::Internal | wz_ir::Linkage::Private)
        || crate::analysis::ptr_base_slot(caller, ValueId::new(dst)).is_none()
    {
        return false;
    }
    caller.block_insts(normal).next().is_some_and(|iid| {
        let load = &caller.insts[iid.index()];
        load.op == Opcode::Load && caller.inst_raw_operands(load).first() == Some(&dst)
    }) && has_tiny_entry_fast_ret(callee)
}

/// Returns a non-zero inline threshold override for small call-free, non-FP `#[inline]` leaf
/// helpers (e.g. `core::hash::sip::u8to64_le` ~36 insts, fast-return leaves like
/// `encode_utf8_raw_unchecked` ~66 insts, and zero-slot single-loop iterators/decoders with a
/// tiny fast-return entry guard like `<url::parser::Input as Iterator>::next`) so multi-caller
/// penalties do not keep them out-of-line.
#[allow(clippy::too_many_arguments)]
pub(super) fn small_hint_pure_leaf_threshold(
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
    callee_loop_count: u16,
    is_bloat: bool,
    has_local_slot_arg: bool,
    has_const_int_arg: bool,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> u32 {
    if !(aggressive
        && tier != crate::Tier::Cold
        && !caller_cold
        && !same_scc
        && inline_hint
        && !is_drop_glue
        && !has_calls
        && !has_fp
        && !has_invoke_or_dealloc
        && !is_bloat)
    {
        return 0;
    }
    if callee_loop_count == 0
        && !caller_rec
        && caller_non_cold_insts <= if has_tiny_entry_fast_ret(callee) { 1200 } else { 600 }
        && ((callee_inst_count <= 48
            && (tier == crate::Tier::Hot || has_const_int_arg || callee_inst_count <= 40))
            || (callee_inst_count <= 72 && has_tiny_entry_fast_ret(callee)))
    {
        return 360;
    }
    // Zero-slot pure-leaf single-loop `#[inline]` iterators/decoders with a tiny entry
    // fast-return guard (e.g. `url::parser::Input::next`): adds zero stack slots and zero
    // calls, so safe even in recursive parsers and lets SROA keep cursors in registers.
    if callee_loop_count <= 1
        && callee.slots.is_empty()
        && callee_inst_count <= 145
        && (tier == crate::Tier::Hot || has_local_slot_arg)
        && caller_non_cold_insts <= if tier == crate::Tier::Hot { 2800 } else { 1400 }
        && has_tiny_entry_fast_ret(callee)
    {
        return 600;
    }
    0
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
    if !aggressive
        || tier == crate::Tier::Cold
        || caller_cold
        || caller_rec
        || same_scc
        || callee_rec
        || !is_internal_or_private
        || is_drop_glue
    {
        return false;
    }
    let small_wrapper = inline_hint
        && !callee_has_loop
        && has_const_int_arg
        && caller_site_count <= 2
        && caller_non_cold_insts <= 80
        && non_cold_insts <= 360
        && callee_inst_count <= 480;
    // Single-caller internal loop closures (e.g. `aho_corasick::finish_build_both_starts`
    // calling `s0_0`): callee dies on inlining (zero net binary growth), so allow larger
    // builders up to `2400` non-cold insts while keeping cold-heavy >280-inst panics gated.
    let single_caller_loop_closure = tier == crate::Tier::Hot
        && caller_site_count == 1
        && non_cold_insts <= 180
        && callee_inst_count <= 360
        && !(callee_inst_count > 280 && callee_inst_count > non_cold_insts.saturating_mul(2))
        && caller_non_cold_insts <= 2400;
    small_wrapper || single_caller_loop_closure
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

pub(super) fn raw_vec_drop_tail(module: &wz_ir::Module, id: wz_ir::FuncId) -> Option<InstId> {
    let f = module.defined_func(id)?;
    if f.blocks.len() != 1 || f.sig.params.as_slice() != [TypeId::PTR]
        || !f.sig.returns.is_empty() || !super::is_drop_glue_name(&f.name)
    {
        return None;
    }
    let iid = f.blocks[0].last_inst;
    let inst = f.insts.get(iid.index())?;
    if inst.op != Opcode::TailCall || inst.result.is_valid() {
        return None;
    }
    let call = f.aux_calls.get(inst.aux as usize)?;
    let wz_ir::CallTarget::Direct(to) = call.target else { return None };
    let g = module.defined_func(to)?;
    let [ptr, size, align] = f.inst_raw_operands(inst) else { return None };
    (call.funclet.is_none() && *ptr == f.params[0].raw()
        && ((g.name.contains("11RawVecInner") && g.name.contains("10deallocate")) || g.name.ends_with("RawVecInner::deallocate"))
        && g.sig.params.as_slice() == [TypeId::PTR, TypeId::I64, TypeId::I64]
        && g.sig.returns.is_empty() && g.blocks.len() <= 8
        && (0..g.blocks.len()).map(|i| g.block_insts(BlockId::from_usize(i)).count()).sum::<usize>() <= 24
        && super::const_int_of(f, ValueId::new(*size)).is_some()
        && super::const_int_of(f, ValueId::new(*align)).is_some()).then_some(iid)
}

pub(super) fn small_buffer_drop(
    module: &wz_ir::Module, f: &Function, live: usize, tier: crate::Tier,
) -> bool {
    if live > 32 || f.sig.params.as_slice() != [TypeId::PTR] || !f.sig.returns.is_empty() {
        return false;
    }
    if live == 1 {
        return f.insts.get(f.blocks[0].last_inst.index()).is_some_and(|i| i.op == Opcode::Return);
    }
    tier == crate::Tier::Hot && crate::passes::heap_opt::check_buffer_only_drop_glue(module, None, f.id)
}

/// Counts direct call sites originating from non-cold, non-drop-glue, non-`.__wz_cold_*` callers
/// in non-cold blocks so cold/cleanup callers don't inflate multi-caller penalties for hot sites.
pub(super) fn count_non_cold_callers(
    module: &wz_ir::Module,
    cg: &crate::analysis::CallGraph,
) -> rustc_hash::FxHashMap<wz_ir::FuncId, usize> {
    let mut counts: rustc_hash::FxHashMap<wz_ir::FuncId, usize> = Default::default();
    for (&caller_fid, sites) in &cg.edges {
        let Some(caller) = module.defined_func(caller_fid) else { continue };
        if caller.meta.cold
            || super::is_drop_glue_name(&caller.name)
            || crate::passes::hot_split::cold_fragment_parent(&caller.name).is_some()
        {
            continue;
        }
        for site in sites {
            let bb = caller.inst_links.get(site.inst.index()).map(|l| l.block);
            if bb.is_some_and(|b| b.is_valid() && caller.blocks[b.index()].cold) {
                continue;
            }
            *counts.entry(site.callee).or_insert(0) += 1;
        }
    }
    counts
}

/// Returns `true` for a small direct void `TailCall` safe for `inline_call_site` (which emits a
/// void `Return` continuation block) so small post-`TailRecPass` cross-CGU helpers like
/// `Scoped::with` can inline into non-cold wrappers.
pub(super) fn is_small_void_tail_call(
    module: &wz_ir::Module,
    caller: &Function,
    call_iid: InstId,
) -> bool {
    if caller.meta.cold || !caller.sig.returns.is_empty() {
        return false;
    }
    let inst = caller.insts[call_iid.index()];
    if inst.op != Opcode::TailCall || inst.result.is_valid() {
        return false;
    }
    let Some(cd) = caller.aux_calls.get(inst.aux as usize) else { return false };
    if cd.funclet.is_some() {
        return false;
    }
    let wz_ir::CallTarget::Direct(cid) = cd.target else { return false };
    let Some(callee) = module.defined_func(cid) else { return false };
    if callee.meta.cold
        || callee.meta.no_inline
        || !callee.sig.returns.is_empty()
        || callee.meta.personality.is_some()
        || super::is_drop_glue_name(&callee.name)
    {
        return false;
    }
    let live: usize = (0..callee.blocks.len())
        .map(|bi| callee.block_insts(BlockId::from_usize(bi)).count())
        .sum();
    live <= 80
}

/// Adjusts the inline threshold for constant constructors and small void tail calls
/// (e.g. `with_scheduler` tail-calling `Scoped::with`).
#[inline]
pub(super) fn adjust_tail_or_ctor_threshold(
    mut threshold: u32,
    is_const_ctor: bool,
    call_op: Opcode,
    non_cold_insts: usize,
) -> u32 {
    if is_const_ctor {
        threshold = threshold.max(600);
    } else if call_op == Opcode::TailCall && non_cold_insts <= 60 {
        threshold = threshold.max(260);
    }
    threshold
}

/// Returns `true` when a single-caller callee is too cold-panic-heavy or multi-call-heavy to
/// take the aggressive single-caller bonus. For `Tier::Default` tiny wrappers (`<= 24` non-cold
/// insts), avoid swallowing a cold-heavy `sret` callee into a direct-called internal non-`sret`
/// wrapper (e.g. `MaybeDone<receive>::poll` wrapping `framed_io::receive`), which would erase
/// the callee's `sret` signature and prevent its own `Tier::Hot` caller from inlining it.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn is_huge_cold_panic_single_caller(
    is_single_caller_internal: bool,
    caller_is_recursive: bool,
    caller_is_internal_direct_wrapper: bool,
    caller_is_sret: bool,
    tier: crate::Tier,
    is_sret: bool,
    has_local_slot_arg: bool,
    callee_has_loop: bool,
    is_cold_heavy: bool,
    has_non_cold_calls: bool,
    non_cold_calls: u32,
    cold_panic_blocks: u16,
    non_cold_insts: usize,
    callee_inst_count: usize,
    caller_non_cold_insts: usize,
) -> bool {
    let default_tiny_wrapper_ok = tier == crate::Tier::Default
        && caller_non_cold_insts <= 24
        && non_cold_insts <= 750
        && callee_inst_count <= 2400
        && !(is_sret && !caller_is_sret && caller_is_internal_direct_wrapper);
    let exempt = is_single_caller_internal
        && !caller_is_recursive
        && ((tier == crate::Tier::Hot
            && is_sret
            && has_local_slot_arg
            && caller_non_cold_insts <= 850
            && non_cold_insts <= 1800
            && callee_inst_count <= 4000)
            || default_tiny_wrapper_ok);
    !exempt
        && ((callee_inst_count > 280
            && has_non_cold_calls
            && cold_panic_blocks >= 3
            && is_cold_heavy)
            || (tier == crate::Tier::Hot
                && non_cold_calls >= 6
                && callee_inst_count > 750
                && callee_has_loop
                && (caller_non_cold_insts > 200
                    || callee_inst_count > 1050
                    || non_cold_insts > 600)))
}

/// Count literal arguments as before. For a void leaf, a constant local field
/// feeding the entry branch is also a specialization opportunity. This is only
/// a cost estimate. GVN still has to prove forwarding after inlining.
pub(super) fn constant_inputs(
    caller: &Function,
    site: InstId,
    callee: &Function,
    allow_local_guard: bool,
) -> u8 {
    let call = &caller.insts[site.index()];
    let args = super::call_arg_operands(caller, call);
    let literals = args.iter().skip(1)
        .filter(|&&x| super::const_int_of(caller, ValueId::new(x)).is_some())
        .count().min(255) as u8;
    if literals != 0 || !allow_local_guard || call.op != Opcode::Call
        || !callee.meta.inline_hint || callee.sig.sret_index().is_some()
        || !callee.sig.returns.is_empty() || callee.sig.params.len() > 3
        || callee.sig.params.first() != Some(&TypeId::PTR)
    {
        return literals;
    }
    u8::from(local_guard_matches(caller, site, callee, args).is_some())
}

fn local_guard_matches(
    caller: &Function, site: InstId, callee: &Function, args: &[u32],
) -> Option<()> {
    use crate::analysis::alias::{BaseObj, decompose_ptr};

    fn def(f: &Function, raw: u32, op: Opcode) -> Option<&wz_ir::Inst> {
        let meta = f.value_meta(ValueId::new(raw))?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        (inst.op == op && !inst.flags.contains(wz_ir::InstFlags::VOLATILE)).then_some(inst)
    }

    let branch = callee.insts.get(callee.blocks.first()?.last_inst.index())?;
    if branch.op != Opcode::Branch {
        return None;
    }
    let cond = *callee.inst_raw_operands(branch).first()?;
    let cmp = def(callee, cond, Opcode::ICmp)?;
    let [lhs, rhs] = *callee.inst_raw_operands(cmp) else { return None };
    super::const_int_of(callee, ValueId::new(rhs))?;
    let load = def(callee, lhs, Opcode::Load)?;
    let ptr = ValueId::new(*callee.inst_raw_operands(load).first()?);
    let (BaseObj::Param(0), off) = decompose_ptr(callee, None, ptr).exact_const_offset()?
        else { return None };
    let state = ValueId::new(*args.first()?);
    let (base @ BaseObj::Slot(_), 0) = decompose_ptr(caller, None, state).exact_const_offset()?
        else { return None };

    // Only look through argument setup in this block. Stop at the first store.
    let mut prev = caller.inst_links[site.index()].prev;
    for _ in 0..8 {
        let inst = caller.insts.get(prev.index())?;
        match inst.op {
            Opcode::Store if !inst.flags.contains(wz_ir::InstFlags::VOLATILE) => {
                let [dst, val, ..] = *caller.inst_raw_operands(inst) else { return None };
                let value = ValueId::new(val);
                super::const_int_of(caller, value)?;
                let field = decompose_ptr(caller, None, ValueId::new(dst)).exact_const_offset()?;
                return (field == (base, off)
                    && caller.value_type(value) == callee.value_type(ValueId::new(lhs)))
                    .then_some(());
            }
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Load
            | Opcode::ConstInt | Opcode::ConstZero => {}
            _ => return None,
        }
        prev = caller.inst_links[prev.index()].prev;
    }
    None
}

#[cfg(test)]
#[path = "inline_alias_tests.rs"]
mod tests;
