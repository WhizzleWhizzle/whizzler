//! Escape, alias, and instruction/function effect analyses (`06-wz-opt.md` §2.3).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, ConstData, DataId, EhAux, FuncId, Function, ICmpPred,
    Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::callgraph::CallGraph;
use crate::analysis::cfg::CfgInfo;
use crate::analysis::dom::DomTree;

/// Stack-slot escape lattice (`NoEscape < ArgEscape < GlobalEscape`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EscapeKind {
    /// All uses are direct slot accesses or non-escaping pointer derivations/loads/stores.
    NoEscape = 0,
    /// Pointer escapes only as a `nocapture` argument to direct callees.
    ArgEscape = 1,
    /// Pointer escapes to memory, integer casts, return values, or capturing calls.
    GlobalEscape = 2,
}

/// Pairwise pointer aliasing classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AliasResult {
    /// The two memory ranges provably never overlap.
    NoAlias,
    /// The two pointers provably address the exact same base and offset.
    MustAlias,
    /// Aliasing cannot be disproved (sound fallback).
    MayAlias,
}

/// Ordered side-effect lattice for single instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EffectKind {
    /// Pure value computation with no memory access, trap, or divergence.
    Pure = 0,
    /// Reads non-volatile memory without writing or trapping.
    ReadOnly = 1,
    /// Writes non-volatile memory without reading or trapping.
    WriteOnly = 2,
    /// Reads and writes non-volatile memory without trapping.
    ReadWrite = 3,
    /// May trap or unwind dynamically.
    MayTrap = 4,
    /// Atomic memory operation, memory fence, volatile access, or barrier asm.
    AtomicSync = 5,
    /// May fail to terminate (or unknown external/indirect call).
    Diverges = 6,
}

/// Recognized Rust / C heap allocator runtime symbols with known aliasing and unwind contracts.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AllocatorKind {
    /// Fresh uninitialized allocation `(size, align) -> ptr`.
    Alloc,
    /// Fresh zero-initialized allocation `(size, align) -> ptr`.
    AllocZeroed,
    /// Reallocation `(ptr, old_size, align, new_size) -> ptr`.
    Realloc,
    /// Deallocation `(ptr, size, align) -> ()`.
    Dealloc,
    /// Empty link-time allocator shim marker `() -> ()` (pure no-op).
    NoAllocShimMarker,
}

/// Classifies a plain or Rust v0-mangled global/default allocator symbol name.
pub fn classify_allocator_symbol(name: &str) -> Option<AllocatorKind> {
    match name {
        "__rust_alloc" | "___rust_alloc" | "__rdl_alloc" | "___rdl_alloc" => {
            return Some(AllocatorKind::Alloc);
        }
        "__rust_alloc_zeroed"
        | "___rust_alloc_zeroed"
        | "__rdl_alloc_zeroed"
        | "___rdl_alloc_zeroed" => return Some(AllocatorKind::AllocZeroed),
        "__rust_realloc" | "___rust_realloc" | "__rdl_realloc" | "___rdl_realloc" => {
            return Some(AllocatorKind::Realloc);
        }
        "__rust_dealloc" | "___rust_dealloc" | "__rdl_dealloc" | "___rdl_dealloc" => {
            return Some(AllocatorKind::Dealloc);
        }
        "__rust_no_alloc_shim_is_unstable_v2" | "___rust_no_alloc_shim_is_unstable_v2" => {
            return Some(AllocatorKind::NoAllocShimMarker);
        }
        _ => {}
    }
    let v0 = name.strip_prefix("__R").map(|_| &name[1..]).unwrap_or(name);
    if v0.starts_with("_R") {
        if v0.ends_with("7___rustc12___rust_alloc") || v0.ends_with("7___rustc11___rdl_alloc") {
            return Some(AllocatorKind::Alloc);
        }
        if v0.ends_with("7___rustc19___rust_alloc_zeroed")
            || v0.ends_with("7___rustc18___rdl_alloc_zeroed")
        {
            return Some(AllocatorKind::AllocZeroed);
        }
        if v0.ends_with("7___rustc14___rust_realloc") || v0.ends_with("7___rustc13___rdl_realloc") {
            return Some(AllocatorKind::Realloc);
        }
        if v0.ends_with("7___rustc14___rust_dealloc") || v0.ends_with("7___rustc13___rdl_dealloc") {
            return Some(AllocatorKind::Dealloc);
        }
        if v0.ends_with("7___rustc35___rust_no_alloc_shim_is_unstable_v2") {
            return Some(AllocatorKind::NoAllocShimMarker);
        }
    }
    None
}

/// Classifies an external declaration as a known Rust global allocator runtime hook,
/// validating symbol name, non-variadic ABI, and exact parameter/return types.
/// Defined functions are intentionally excluded so local/custom definitions are analyzed
/// from their actual IR bodies rather than assumed to obey the external allocator contract.
pub fn classify_callee_allocator(module: &Module, fid: FuncId) -> Option<AllocatorKind> {
    let ext = module.extern_func(fid)?;
    let sig = &ext.sig;
    if sig.variadic {
        return None;
    }
    let kind = classify_allocator_symbol(ext.name.as_str())?;
    let is_int = |ty: TypeId| ty.int_bits().is_some();
    let sig_ok = match kind {
        AllocatorKind::Alloc | AllocatorKind::AllocZeroed => {
            sig.params.len() == 2
                && is_int(sig.params[0])
                && is_int(sig.params[1])
                && sig.returns.as_slice() == [TypeId::PTR]
        }
        AllocatorKind::Realloc => {
            sig.params.len() == 4
                && sig.params[0] == TypeId::PTR
                && is_int(sig.params[1])
                && is_int(sig.params[2])
                && is_int(sig.params[3])
                && sig.returns.as_slice() == [TypeId::PTR]
        }
        AllocatorKind::Dealloc => {
            sig.params.len() == 3
                && sig.params[0] == TypeId::PTR
                && is_int(sig.params[1])
                && is_int(sig.params[2])
                && sig.returns.is_empty()
        }
        AllocatorKind::NoAllocShimMarker => sig.params.is_empty() && sig.returns.is_empty(),
    };
    if sig_ok { Some(kind) } else { None }
}

/// Interprocedural effect summary for a module function.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FnEffectSummary {
    /// Function neither reads nor writes caller-visible memory.
    pub readnone: bool,
    /// Function does not write caller-visible memory (implies `readnone => readonly`).
    pub readonly: bool,
    /// Function cannot unwind an exception to its caller.
    pub nounwind: bool,
    /// Function is guaranteed to return normally in finite time.
    pub willreturn: bool,
    /// Per-parameter `nocapture` flags (`nocapture_params[i]` is true if param `i` never escapes).
    pub nocapture_params: Vec<bool>,
    /// Per-parameter upper bound on bytes written relative to parameter `i` (`Some(end)` means
    /// parameter `i` is `nocapture` and the callee only writes within `[0, end)`; `Some(0)` means
    /// the callee never writes through parameter `i`; `None` means unknown/unbounded).
    pub param_write_end: Vec<Option<u64>>,
    /// Optional recognized global allocator runtime role.
    pub alloc_kind: Option<AllocatorKind>,
}

/// Compact flat bitset table mapping each SSA value (`0..num_vals`) to a set of `SlotId`s
/// (`0..num_slots`). Uses 1 inline `u64` word per value when `num_slots <= 64`, and a flat
/// contiguous `Vec<u64>` (`words_per_val` words per value) when `num_slots > 64` — zero
/// per-value heap allocations and zero clones on dataflow edges.
pub(crate) struct SlotBitSets {
    words_per_val: usize,
    bits: Vec<u64>,
}

impl SlotBitSets {
    pub(crate) fn new(num_vals: usize, num_slots: usize) -> Self {
        let words_per_val = num_slots.div_ceil(64).max(1);
        Self {
            words_per_val,
            bits: vec![0u64; num_vals.saturating_mul(words_per_val)],
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, val_idx: usize, slot: SlotId) -> bool {
        let s = slot.index();
        let word = s >> 6;
        if word >= self.words_per_val {
            return false;
        }
        let idx = val_idx * self.words_per_val + word;
        if idx >= self.bits.len() {
            return false;
        }
        let mask = 1u64 << (s & 63);
        let old = self.bits[idx];
        let new = old | mask;
        self.bits[idx] = new;
        new != old
    }

    #[inline]
    pub(crate) fn contains(&self, val_idx: usize, slot: SlotId) -> bool {
        let s = slot.index();
        let word = s >> 6;
        if word >= self.words_per_val {
            return false;
        }
        let idx = val_idx * self.words_per_val + word;
        self.bits
            .get(idx)
            .is_some_and(|&w| (w & (1u64 << (s & 63))) != 0)
    }

    #[inline]
    pub(crate) fn is_empty(&self, val_idx: usize) -> bool {
        if self.words_per_val == 1 {
            return self.bits.get(val_idx).copied().unwrap_or(0) == 0;
        }
        let base = val_idx * self.words_per_val;
        if base + self.words_per_val > self.bits.len() {
            return true;
        }
        self.bits[base..base + self.words_per_val]
            .iter()
            .all(|&w| w == 0)
    }

    #[inline]
    pub(crate) fn union_into(&mut self, dst_idx: usize, src: ValueId) -> bool {
        if src.is_invalid() {
            return false;
        }
        let src_idx = src.index();
        if src_idx == dst_idx {
            return false;
        }
        if self.words_per_val == 1 {
            if src_idx >= self.bits.len() || dst_idx >= self.bits.len() {
                return false;
            }
            let old = self.bits[dst_idx];
            let new = old | self.bits[src_idx];
            self.bits[dst_idx] = new;
            return new != old;
        }
        let src_base = src_idx * self.words_per_val;
        let dst_base = dst_idx * self.words_per_val;
        if src_base + self.words_per_val > self.bits.len()
            || dst_base + self.words_per_val > self.bits.len()
        {
            return false;
        }
        let mut changed = false;
        for w in 0..self.words_per_val {
            let old = self.bits[dst_base + w];
            let new = old | self.bits[src_base + w];
            if new != old {
                self.bits[dst_base + w] = new;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    pub(crate) fn for_each_slot(&self, val_idx: usize, mut f: impl FnMut(SlotId)) {
        if self.words_per_val == 1 {
            let mut w = self.bits.get(val_idx).copied().unwrap_or(0);
            while w != 0 {
                let tz = w.trailing_zeros();
                f(SlotId::new(tz));
                w &= w - 1;
            }
            return;
        }
        let base = val_idx * self.words_per_val;
        if base + self.words_per_val > self.bits.len() {
            return;
        }
        for word_i in 0..self.words_per_val {
            let mut w = self.bits[base + word_i];
            let slot_base = (word_i as u32) << 6;
            while w != 0 {
                let tz = w.trailing_zeros();
                f(SlotId::new(slot_base + tz));
                w &= w - 1;
            }
        }
    }
}

/// Combined result of [`compute_escape_map_and_origins`] for passes (such as DSE)
/// that need both per-slot escape states and per-value slot origin bitsets in one pass.
pub(crate) struct EscapeAndOrigins {
    pub(crate) escapes: Vec<EscapeKind>,
    pub(crate) val_slots: SlotBitSets,
    /// `true` for any pointer value not provably derived exclusively from `AddrOfSlot`.
    pub(crate) may_be_non_slot: Vec<bool>,
    /// Exact zero-offset `AddrOfSlot` origin (preserving only `Bitcast` PTR->PTR).
    pub(crate) exact_slot: Vec<Option<SlotId>>,
    /// Live linked instructions in deterministic block order (populated when `func.slots` is non-empty).
    pub(crate) live_insts: Vec<InstId>,
    pub(crate) saw_addr_of_slot: bool,
    pub(crate) saw_memset: bool,
    pub(crate) saw_copy: bool,
    pub(crate) has_noescape_candidate_write: bool,
}

#[inline]
fn propagate_non_slot(may_be_non_slot: &mut [bool], src: ValueId, dst_idx: usize) -> bool {
    let src_non_slot = src.is_invalid()
        || may_be_non_slot
            .get(src.index())
            .copied()
            .unwrap_or(true);
    if src_non_slot && !may_be_non_slot[dst_idx] {
        may_be_non_slot[dst_idx] = true;
        true
    } else {
        false
    }
}

/// Computes the per-[`SlotId`] escape classification for `func`.
///
/// The returned vector has length `func.slots.len()` indexed by `slot.index()`.
pub fn compute_escape_map(
    func: &Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Vec<EscapeKind> {
    compute_escape_map_inner::<false>(func, effects).escapes
}

/// Computes per-[`SlotId`] escape classification together with live linked instructions
/// and whether any `AddrOfSlot` instruction was observed (avoiding redundant full-function
/// scans in `sroa-mem2reg` when all slots were already promoted).
pub(crate) fn compute_escape_map_with_live(
    func: &Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> (Vec<EscapeKind>, Vec<InstId>, bool) {
    let res = compute_escape_map_inner::<false>(func, effects);
    (res.escapes, res.live_insts, res.saw_addr_of_slot)
}

/// Computes per-[`SlotId`] escape classification and per-value slot origin bitsets
/// in a single fused pass.
pub(crate) fn compute_escape_map_and_origins(
    func: &Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> EscapeAndOrigins {
    compute_escape_map_inner::<true>(func, effects)
}

fn compute_escape_map_inner<const WITH_ORIGINS: bool>(
    func: &Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> EscapeAndOrigins {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return EscapeAndOrigins {
            escapes: Vec::new(),
            val_slots: SlotBitSets::new(0, 0),
            may_be_non_slot: Vec::new(),
            exact_slot: Vec::new(),
            live_insts: Vec::new(),
            saw_addr_of_slot: false,
            saw_memset: false,
            saw_copy: false,
            has_noescape_candidate_write: false,
        };
    }

    let num_vals = func.values.len();
    let mut val_slots = SlotBitSets::new(num_vals, num_slots);
    let mut may_be_non_slot = if WITH_ORIGINS {
        vec![true; num_vals]
    } else {
        Vec::new()
    };
    let mut exact_slot: Vec<Option<SlotId>> = if WITH_ORIGINS {
        vec![None; num_vals]
    } else {
        Vec::new()
    };

    // Collect live linked instructions once in deterministic block order, seeding
    // `AddrOfSlot` origins and recording pointer-propagating ops for worklist solving.
    let mut live_insts: Vec<InstId> = Vec::with_capacity(func.insts.len());
    let mut prop_insts: Vec<InstId> = Vec::new();
    let mut saw_addr_of_slot = false;
    let mut saw_memset = false;
    let mut saw_copy = false;
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        for inst_id in func.block_insts(bb) {
            live_insts.push(inst_id);
            let inst = func.insts[inst_id.index()];
            if WITH_ORIGINS {
                match inst.op {
                    Opcode::Memset => saw_memset = true,
                    Opcode::Memcpy | Opcode::Memmove => saw_copy = true,
                    _ => {}
                }
            }
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            let dst = inst.result.index();
            match inst.op {
                Opcode::AddrOfSlot => {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&slot_raw) = ops.first() {
                        let slot = SlotId::new(slot_raw);
                        if slot.index() < num_slots {
                            saw_addr_of_slot = true;
                            val_slots.insert(dst, slot);
                            if WITH_ORIGINS {
                                may_be_non_slot[dst] = false;
                                exact_slot[dst] = Some(slot);
                            }
                        }
                    }
                }
                Opcode::PtrOffset => {
                    if !func.inst_raw_operands(&inst).is_empty() {
                        if WITH_ORIGINS {
                            may_be_non_slot[dst] = false;
                        }
                        prop_insts.push(inst_id);
                    }
                }
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&src_raw) = ops.first() {
                        if WITH_ORIGINS
                            && func.value_type(ValueId::new(src_raw)) == Some(TypeId::PTR)
                        {
                            may_be_non_slot[dst] = false;
                        }
                        prop_insts.push(inst_id);
                    }
                }
                Opcode::Select
                    if inst.ops_len >= 3 && func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    if func.inst_raw_operands(&inst).len() >= 3 {
                        if WITH_ORIGINS {
                            may_be_non_slot[dst] = false;
                        }
                        prop_insts.push(inst_id);
                    }
                }
                Opcode::Phi
                    if inst.ops_len >= 2 && func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    if WITH_ORIGINS {
                        may_be_non_slot[dst] = false;
                    }
                    prop_insts.push(inst_id);
                }
                _ => {}
            }
        }
    }

    if !saw_addr_of_slot {
        return EscapeAndOrigins {
            escapes: vec![EscapeKind::NoEscape; num_slots],
            val_slots,
            may_be_non_slot,
            exact_slot,
            live_insts,
            saw_addr_of_slot: false,
            saw_memset: false,
            saw_copy: false,
            has_noescape_candidate_write: false,
        };
    }

    // Worklist propagation through non-escaping pointer derivations using compact bitsets
    // and a sparse `prop_users` map (zero allocation when `prop_insts.is_empty()`).
    if !prop_insts.is_empty() {
        let mut prop_users: FxHashMap<ValueId, Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(prop_insts.len(), Default::default());
        for (pi, &inst_id) in prop_insts.iter().enumerate() {
            let inst = func.insts[inst_id.index()];
            let ops = func.inst_raw_operands(&inst);
            let pi_u32 = pi as u32;
            let mut add_user = |v: ValueId| {
                if v.is_valid() && v.index() < num_vals {
                    let u = prop_users.entry(v).or_default();
                    if u.last().copied() != Some(pi_u32) {
                        u.push(pi_u32);
                    }
                }
            };
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&src_raw) = ops.first() {
                        add_user(ValueId::new(src_raw));
                    }
                }
                Opcode::Select => {
                    add_user(ValueId::new(ops[1]));
                    add_user(ValueId::new(ops[2]));
                }
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, inc_val| add_user(inc_val));
                }
                _ => {}
            }
        }

        let mut worklist: VecDeque<usize> = (0..prop_insts.len()).collect();
        let mut in_worklist = vec![true; prop_insts.len()];
        while let Some(pi) = worklist.pop_front() {
            in_worklist[pi] = false;
            let inst = func.insts[prop_insts[pi].index()];
            let dst = inst.result.index();
            let ops = func.inst_raw_operands(&inst);
            let mut changed = false;
            match inst.op {
                Opcode::PtrOffset => {
                    let base_v = ValueId::new(ops[0]);
                    changed |= val_slots.union_into(dst, base_v);
                    if WITH_ORIGINS {
                        changed |= propagate_non_slot(&mut may_be_non_slot, base_v, dst);
                    }
                }
                Opcode::Bitcast => {
                    let src_v = ValueId::new(ops[0]);
                    changed |= val_slots.union_into(dst, src_v);
                    if WITH_ORIGINS {
                        changed |= propagate_non_slot(&mut may_be_non_slot, src_v, dst);
                        if exact_slot[dst].is_none()
                            && src_v.is_valid()
                            && src_v.index() < num_vals
                            && let Some(s) = exact_slot[src_v.index()]
                        {
                            exact_slot[dst] = Some(s);
                            changed = true;
                        }
                    }
                }
                Opcode::Select => {
                    let t_v = ValueId::new(ops[1]);
                    let f_v = ValueId::new(ops[2]);
                    changed |= val_slots.union_into(dst, t_v);
                    changed |= val_slots.union_into(dst, f_v);
                    if WITH_ORIGINS {
                        changed |= propagate_non_slot(&mut may_be_non_slot, t_v, dst);
                        changed |= propagate_non_slot(&mut may_be_non_slot, f_v, dst);
                    }
                }
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, inc_val| {
                        changed |= val_slots.union_into(dst, inc_val);
                        if WITH_ORIGINS {
                            changed |= propagate_non_slot(&mut may_be_non_slot, inc_val, dst);
                        }
                    });
                }
                _ => {}
            }
            if changed && let Some(users) = prop_users.get(&inst.result) {
                for &u in users {
                    let ui = u as usize;
                    if !in_worklist[ui] {
                        in_worklist[ui] = true;
                        worklist.push_back(ui);
                    }
                }
            }
        }
    }

    let mut escapes = vec![EscapeKind::NoEscape; num_slots];
    let mut slot_has_candidate_write = if WITH_ORIGINS {
        vec![false; num_slots]
    } else {
        Vec::new()
    };

    let mark_value_escape = |escapes: &mut [EscapeKind], v: ValueId, kind: EscapeKind| {
        if v.is_valid() {
            val_slots.for_each_slot(v.index(), |s| {
                if escapes[s.index()] < kind {
                    escapes[s.index()] = kind;
                }
            });
        }
    };

    // Inspect all uses of slot-derived pointer values.
    for &inst_id in &live_insts {
        let inst = func.insts[inst_id.index()];
        let ops = func.inst_raw_operands(&inst);

        match inst.op {
            // Pointer derivation already tracked in `val_slots`.
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Phi | Opcode::Select => {}
            Opcode::Bitcast => {
                if func.value_type(inst.result) != Some(TypeId::PTR)
                    && let Some(&src_raw) = ops.first()
                {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(src_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
            }
            // Non-escaping memory address uses.
            Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::VecMaskedLoad
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Memset => {
                if WITH_ORIGINS
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&dst_raw) = ops.first()
                {
                    let dst = ValueId::new(dst_raw);
                    if dst.is_valid()
                        && dst.index() < num_vals
                        && !may_be_non_slot[dst.index()]
                        && !val_slots.is_empty(dst.index())
                    {
                        val_slots.for_each_slot(dst.index(), |s| {
                            slot_has_candidate_write[s.index()] = true;
                        });
                    }
                }
            }
            Opcode::Memcpy | Opcode::Memmove => {
                if WITH_ORIGINS
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&dst_raw) = ops.first()
                {
                    let dst = ValueId::new(dst_raw);
                    if dst.is_valid()
                        && dst.index() < num_vals
                        && !may_be_non_slot[dst.index()]
                        && !val_slots.is_empty(dst.index())
                    {
                        val_slots.for_each_slot(dst.index(), |s| {
                            slot_has_candidate_write[s.index()] = true;
                        });
                    }
                }
            }
            // Memory stores: address operand does not escape, stored value DOES escape.
            Opcode::Store => {
                if let Some(&val_raw) = ops.get(1) {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(val_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
                if WITH_ORIGINS
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&ptr_raw) = ops.first()
                {
                    let ptr = ValueId::new(ptr_raw);
                    if ptr.is_valid()
                        && ptr.index() < num_vals
                        && !may_be_non_slot[ptr.index()]
                        && !val_slots.is_empty(ptr.index())
                    {
                        val_slots.for_each_slot(ptr.index(), |s| {
                            slot_has_candidate_write[s.index()] = true;
                        });
                    }
                }
            }
            Opcode::AtomicStore | Opcode::AtomicRmw => {
                if let Some(&val_raw) = ops.get(1) {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(val_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
            }
            Opcode::VecMaskedStore => {
                if let Some(&val_raw) = ops.get(2) {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(val_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
            }
            Opcode::AtomicCmpXchg => {
                if let Some(&exp_raw) = ops.get(1) {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(exp_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
                if let Some(&des_raw) = ops.get(2) {
                    mark_value_escape(
                        &mut escapes,
                        ValueId::new(des_raw),
                        EscapeKind::GlobalEscape,
                    );
                }
            }
            // Direct & indirect calls.
            Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                let call_data = func.aux_calls.get(inst.aux as usize);
                match (inst.op, call_data.map(|c| &c.target)) {
                    (Opcode::Call, Some(CallTarget::Direct(callee))) => {
                        let summary = effects.and_then(|m| m.get(callee));
                        for (arg_idx, &arg_raw) in ops.iter().enumerate() {
                            let kind = if summary
                                .and_then(|s| s.nocapture_params.get(arg_idx))
                                == Some(&true)
                            {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark_value_escape(&mut escapes, ValueId::new(arg_raw), kind);
                        }
                    }
                    (Opcode::Invoke, Some(CallTarget::Direct(callee))) => {
                        let summary = effects.and_then(|m| m.get(callee));
                        // Invoke operands: [normal_bb, unwind_bb, args...]
                        for (arg_idx, &arg_raw) in ops.iter().skip(2).enumerate() {
                            let kind = if summary
                                .and_then(|s| s.nocapture_params.get(arg_idx))
                                == Some(&true)
                            {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark_value_escape(&mut escapes, ValueId::new(arg_raw), kind);
                        }
                    }
                    (Opcode::Invoke, _) => {
                        // Indirect invoke operands: [normal_bb, unwind_bb, callee_ptr, args...]
                        for &arg_raw in ops.iter().skip(2) {
                            mark_value_escape(
                                &mut escapes,
                                ValueId::new(arg_raw),
                                EscapeKind::GlobalEscape,
                            );
                        }
                    }
                    _ => {
                        // IndirectCall and TailCall conservatively escape all value operands.
                        for &arg_raw in ops {
                            mark_value_escape(
                                &mut escapes,
                                ValueId::new(arg_raw),
                                EscapeKind::GlobalEscape,
                            );
                        }
                    }
                }
            }
            Opcode::InlineAsm => {
                if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                    for op in &asm.operands {
                        match *op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } => {
                                mark_value_escape(&mut escapes, value, EscapeKind::GlobalEscape);
                            }
                            _ => {}
                        }
                    }
                }
            }
            // Constants, global addresses, fences, and EH pads do not escape stack-slot values
            // (and their raw `ops` hold non-`ValueId` indices such as `aux_consts`/`GlobalRef`).
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfGlobal
            | Opcode::Fence
            | Opcode::LandingPad
            | Opcode::CatchPad
            | Opcode::CleanupPad => {}
            // Control-flow terminators carrying only BlockIds / non-pointer scrutinees.
            Opcode::Jump | Opcode::Branch | Opcode::Switch | Opcode::Unreachable | Opcode::Trap => {
            }
            Opcode::CatchSwitch | Opcode::CatchRet | Opcode::CleanupRet => {}
            // Return, PtrToInt, Resume, EH pads, and any other instruction conservatively escape.
            _ => {
                for &raw in ops {
                    mark_value_escape(&mut escapes, ValueId::new(raw), EscapeKind::GlobalEscape);
                }
            }
        }
    }

    let has_noescape_candidate_write = if WITH_ORIGINS {
        escapes
            .iter()
            .zip(slot_has_candidate_write.iter())
            .any(|(&esc, &has_w)| esc == EscapeKind::NoEscape && has_w)
    } else {
        false
    };

    EscapeAndOrigins {
        escapes,
        val_slots,
        may_be_non_slot,
        exact_slot,
        live_insts,
        saw_addr_of_slot: true,
        saw_memset,
        saw_copy,
        has_noescape_candidate_write,
    }
}

/// Returns `Some(slot)` if `ptr` decomposes cleanly to a local `StackSlot` (zero-alloc chase).
pub fn ptr_base_slot(func: &Function, mut ptr: ValueId) -> Option<SlotId> {
    for _ in 0..32 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let &inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => return ops.first().map(|&raw| SlotId::new(raw)),
            Opcode::PtrOffset => {
                if ops.len() < 2 {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast => {
                let &src_raw = ops.first()?;
                let src = ValueId::new(src_raw);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Returns `Some(slot)` if `ptr` decomposes cleanly to a `NoEscape` local `StackSlot`.
pub fn ptr_base_noescape_slot(
    func: &Function,
    escapes: &[EscapeKind],
    ptr: ValueId,
) -> Option<SlotId> {
    let s = ptr_base_slot(func, ptr)?;
    if escapes.get(s.index()).copied() == Some(EscapeKind::NoEscape) {
        Some(s)
    } else {
        None
    }
}

/// Returns `Some(param_idx)` if `ptr` decomposes cleanly to a function parameter (zero-alloc chase).
pub(crate) fn ptr_base_param(func: &Function, mut ptr: ValueId) -> Option<u32> {
    for _ in 0..32 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return Some(meta.def);
        }
        let &inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset => {
                if ops.len() < 2 {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast => {
                let &src_raw = ops.first()?;
                let src = ValueId::new(src_raw);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Returns `Some(param_idx)` if `ptr` decomposes cleanly to a `NO_ALIAS` pointer parameter
/// whose entry in `param_safe` proves it is never stored into memory or captured in `func`.
pub(crate) fn ptr_base_safe_noalias_param(
    func: &Function,
    param_safe: &[bool],
    ptr: ValueId,
) -> Option<u32> {
    let p = ptr_base_param(func, ptr)?;
    if param_safe.get(p as usize).copied() == Some(true) {
        Some(p)
    } else {
        None
    }
}

/// Computes a per-parameter safety mask indexed by `param_idx`, where `out[p] == true` iff:
/// 1. Parameter `p` has pointer type and carries `ValueFlags::NO_ALIAS` (or `ParamKind::SRet`); and
/// 2. Neither parameter `p` nor any pointer derived from it (`PtrOffset`, PTR `Bitcast`, PTR
///    `Select`, PTR `Phi`) is ever stored into memory, converted to an integer / non-pointer,
///    returned, passed to `InlineAsm`, or passed to any call whose effect summary does not
///    prove `nocapture` on that argument.
pub(crate) fn compute_noalias_param_safe(
    func: &Function,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Vec<bool> {
    let num_params = func.params.len();
    if num_params == 0 || func.blocks.is_empty() {
        return vec![false; num_params];
    }
    let mut safe = vec![false; num_params];
    let mut any_candidate = false;
    for (p_idx, &p_vid) in func.params.iter().enumerate() {
        if p_vid.is_valid()
            && func.value_type(p_vid) == Some(TypeId::PTR)
            && param_is_noalias(func, p_idx as u32)
        {
            safe[p_idx] = true;
            any_candidate = true;
        }
    }
    if !any_candidate {
        return safe;
    }

    let all_blocks: Vec<BlockId> = (0..func.blocks.len()).map(BlockId::from_usize).collect();
    let param_flow = compute_param_flow(func, &all_blocks);

    let mark_captured = |safe: &mut [bool], v: ValueId| {
        if !v.is_valid() || param_flow.is_empty_for(v) {
            return;
        }
        param_flow.for_each(v, |p_idx| {
            if p_idx < safe.len() {
                safe[p_idx] = false;
            }
        });
    };

    for &bb in &all_blocks {
        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::Fence
                | Opcode::LandingPad
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::PtrOffset
                | Opcode::Phi
                | Opcode::Select
                | Opcode::Load
                | Opcode::AtomicLoad
                | Opcode::VecMaskedLoad
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::ICmp
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::Switch
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet => {}
                Opcode::Bitcast => {
                    if func.value_type(inst.result) != Some(TypeId::PTR)
                        && let Some(&src_raw) = ops.first()
                    {
                        mark_captured(&mut safe, ValueId::new(src_raw));
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    if let Some(&val_raw) = ops.get(1) {
                        mark_captured(&mut safe, ValueId::new(val_raw));
                    }
                }
                Opcode::VecMaskedStore => {
                    if let Some(&val_raw) = ops.get(2) {
                        mark_captured(&mut safe, ValueId::new(val_raw));
                    }
                }
                Opcode::AtomicCmpXchg => {
                    if let Some(&exp_raw) = ops.get(1) {
                        mark_captured(&mut safe, ValueId::new(exp_raw));
                    }
                    if let Some(&des_raw) = ops.get(2) {
                        mark_captured(&mut safe, ValueId::new(des_raw));
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                    let call_data = func.aux_calls.get(inst.aux as usize);
                    match (inst.op, call_data.map(|c| &c.target)) {
                        (Opcode::Call, Some(CallTarget::Direct(callee))) => {
                            let csum = effects.and_then(|m| m.get(callee));
                            for (arg_idx, &arg_raw) in ops.iter().enumerate() {
                                if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                    != Some(&true)
                                {
                                    mark_captured(&mut safe, ValueId::new(arg_raw));
                                }
                            }
                        }
                        (Opcode::Invoke, Some(CallTarget::Direct(callee))) => {
                            let csum = effects.and_then(|m| m.get(callee));
                            for (arg_idx, &arg_raw) in ops.iter().skip(2).enumerate() {
                                if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                    != Some(&true)
                                {
                                    mark_captured(&mut safe, ValueId::new(arg_raw));
                                }
                            }
                        }
                        (Opcode::Invoke, _) => {
                            for &arg_raw in ops.iter().skip(2) {
                                mark_captured(&mut safe, ValueId::new(arg_raw));
                            }
                        }
                        _ => {
                            for &arg_raw in ops {
                                mark_captured(&mut safe, ValueId::new(arg_raw));
                            }
                        }
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match *op {
                                AsmOperandKind::In { value, .. }
                                | AsmOperandKind::InOut {
                                    in_value: value, ..
                                }
                                | AsmOperandKind::InLateOut {
                                    in_value: value, ..
                                } => {
                                    mark_captured(&mut safe, value);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Return, PtrToInt, Resume, and any other instruction conservatively capture.
                _ => {
                    for &raw in ops {
                        mark_captured(&mut safe, ValueId::new(raw));
                    }
                }
            }
        }
    }

    safe
}

/// Returns `true` if `ptr` decomposes cleanly to any local `StackSlot`.
pub fn ptr_is_stack_slot(func: &Function, ptr: ValueId) -> bool {
    ptr_base_slot(func, ptr).is_some()
}

/// Returns `true` if `ptr` decomposes cleanly to a fresh `BaseObj::HeapAlloc`.
pub fn ptr_is_heap_alloc(func: &Function, module: Option<&Module>, ptr: ValueId) -> bool {
    matches!(decompose_ptr(func, module, ptr).base, BaseObj::HeapAlloc(_))
}

/// Queries whether `[p1, p1 + size1)` and `[p2, p2 + size2)` may, must, or cannot alias.
pub fn alias(
    func: &Function,
    escapes: &[EscapeKind],
    p1: ValueId,
    size1: u64,
    p2: ValueId,
    size2: u64,
) -> AliasResult {
    alias_with_module(func, None, escapes, p1, size1, p2, size2)
}

/// Queries whether `[p1, p1 + size1)` and `[p2, p2 + size2)` may, must, or cannot alias,
/// additionally recognizing fresh disjoint heap allocations when `module` is provided.
pub fn alias_with_module(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    p1: ValueId,
    size1: u64,
    p2: ValueId,
    size2: u64,
) -> AliasResult {
    if p1 == p2 {
        return AliasResult::MustAlias;
    }

    let d1 = decompose_ptr(func, module, p1);
    let d2 = decompose_ptr(func, module, p2);
    alias_decomposed(func, escapes, &d1, size1, &d2, size2)
}

/// Queries aliasing with precomputed `NO_ALIAS` non-captured parameter safety flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn alias_with_module_and_param_safe(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    p1: ValueId,
    size1: u64,
    p2: ValueId,
    size2: u64,
) -> AliasResult {
    if p1 == p2 {
        return AliasResult::MustAlias;
    }

    let d1 = decompose_ptr(func, module, p1);
    let d2 = decompose_ptr(func, module, p2);
    alias_decomposed_inner(func, escapes, Some(param_safe), &d1, size1, &d2, size2)
}

/// Queries aliasing given pre-decomposed pointers `d1` and `d2` (for callers that memoize
/// [`PtrDecomp`] per SSA value).
pub(crate) fn alias_decomposed(
    func: &Function,
    escapes: &[EscapeKind],
    d1: &PtrDecomp,
    size1: u64,
    d2: &PtrDecomp,
    size2: u64,
) -> AliasResult {
    alias_decomposed_inner(func, escapes, None, d1, size1, d2, size2)
}

/// Inclusive unsigned value range `[min, max]` for an integer SSA value of width `<= 64`,
/// representing its unsigned bit-value in `[0, 2^width - 1]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UnsignedRange {
    pub min: u64,
    pub max: u64,
}

impl UnsignedRange {
    /// Creates an inclusive unsigned range `[min, max]`, returning `None` if `min > max`.
    #[inline]
    pub const fn new(min: u64, max: u64) -> Option<Self> {
        if min <= max {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// Full unsigned range `[0, 2^width - 1]` for an integer width in `1..=64`.
    #[inline]
    pub const fn full_for_width(width: u8) -> Option<Self> {
        if width == 0 || width > 64 {
            None
        } else if width == 64 {
            Some(Self {
                min: 0,
                max: u64::MAX,
            })
        } else {
            Some(Self {
                min: 0,
                max: (1u64 << width) - 1,
            })
        }
    }

    /// Maximum non-negative signed value `2^(width - 1) - 1` for `width` in `2..=64`.
    #[inline]
    pub const fn signed_max_for_width(width: u8) -> Option<u64> {
        if width < 2 || width > 64 {
            None
        } else {
            Some((1u64 << (width - 1)) - 1)
        }
    }

    /// Returns the intersection `[max(min), min(max)]`, or `None` if empty.
    #[inline]
    pub const fn intersect(self, other: Self) -> Option<Self> {
        let min = if self.min > other.min {
            self.min
        } else {
            other.min
        };
        let max = if self.max < other.max {
            self.max
        } else {
            other.max
        };
        Self::new(min, max)
    }

    /// Returns the convex hull `[min(min), max(max)]` of two ranges.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        let min = if self.min < other.min {
            self.min
        } else {
            other.min
        };
        let max = if self.max > other.max {
            self.max
        } else {
            other.max
        };
        Self { min, max }
    }
}

/// Dominating-guard unsigned range facts collected for a specific program point (basic block).
#[derive(Clone, Debug, Default)]
pub struct KnownUnsignedBounds {
    bounds: FxHashMap<ValueId, UnsignedRange>,
    /// Values whose dominating guards contradicted each other (unreachable path);
    /// querying them conservatively yields `None`.
    contradictory: FxHashSet<ValueId>,
}

impl KnownUnsignedBounds {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bounds.is_empty()
    }

    /// Narrows the known unsigned range for `v` by intersecting with `range`.
    pub fn tighten(&mut self, v: ValueId, range: UnsignedRange) {
        if self.contradictory.contains(&v) {
            return;
        }
        if let Some(&prev) = self.bounds.get(&v) {
            if let Some(inter) = prev.intersect(range) {
                self.bounds.insert(v, inter);
            } else {
                self.bounds.remove(&v);
                self.contradictory.insert(v);
            }
        } else {
            self.bounds.insert(v, range);
        }
    }

    /// Returns the dominating-guard range recorded directly for `v`, if any.
    #[inline]
    pub fn get(&self, v: ValueId) -> Option<UnsignedRange> {
        if self.contradictory.contains(&v) {
            None
        } else {
            self.bounds.get(&v).copied()
        }
    }
}

/// Collects sound unsigned range facts guaranteed to hold at entry to `target_bb`
/// from dominating `Branch` guards (`ICmp::Ult`/`Ule`/`Ugt`/`Uge`/`Eq`/`Sge`/`Sgt`,
/// non-negative-guarded `Slt`/`Sle`, and `And`/`Or`/`Xor(x, 1)` boolean guards).
pub fn collect_dominating_unsigned_bounds(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    target_bb: BlockId,
) -> KnownUnsignedBounds {
    let mut out = KnownUnsignedBounds::default();
    if target_bb.is_invalid() || target_bb.index() >= func.blocks.len() {
        return out;
    }

    // Collect dominating guard edges `(cond_val, taken_true)` along the dominator chain
    // from `target_bb` up to entry, then apply them top-down so non-negativity guards
    // (`Sge(x, 0)`) are recorded before signed upper-bound guards (`Slt(x, c)`).
    let mut guards: Vec<(ValueId, bool)> = Vec::new();
    let mut cur = target_bb;
    let mut steps = 0usize;
    let max_steps = func.blocks.len().min(512);
    while steps < max_steps {
        steps += 1;
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom.is_invalid() || idom == cur {
            break;
        }
        let term_id = func.blocks[idom.index()].last_inst;
        if term_id.is_valid() {
            let term = func.insts[term_id.index()];
            if term.op == Opcode::Branch {
                let ops = func.inst_raw_operands(&term);
                if ops.len() >= 3 {
                    let cond = ValueId::new(ops[0]);
                    let t_bb = BlockId::new(ops[1]);
                    let f_bb = BlockId::new(ops[2]);
                    if t_bb != f_bb {
                        // A branch target `b` guarantees the branch outcome at `target_bb`
                        // iff `b` dominates `target_bb` AND every predecessor of `b` is either
                        // `idom` itself or a backedge dominated by `b`.
                        let edge_unique = |b: BlockId| -> bool {
                            dom.dominates(b, target_bb)
                                && cfg
                                    .preds(b)
                                    .iter()
                                    .all(|&p| p == idom || dom.dominates(b, p))
                        };
                        if edge_unique(t_bb) {
                            guards.push((cond, true));
                        } else if edge_unique(f_bb) {
                            guards.push((cond, false));
                        }
                    }
                }
            }
        }
        cur = idom;
    }

    // Apply top-down (entry -> target_bb).
    for &(cond, truth) in guards.iter().rev() {
        apply_guard_fact(func, cond, truth, &mut out, 0);
    }
    // Second pass so signed upper bounds (`Slt`/`Sle`) benefit from any non-negativity
    // guard regardless of branch order along the dominator chain.
    if guards.len() > 1 {
        for &(cond, truth) in guards.iter().rev() {
            apply_guard_fact(func, cond, truth, &mut out, 0);
        }
    }
    out
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
    }
}

fn swap_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
    }
}

fn apply_guard_fact(
    func: &Function,
    cond: ValueId,
    truth: bool,
    out: &mut KnownUnsignedBounds,
    depth: u32,
) {
    if depth >= 4 {
        return;
    }
    let Some(meta) = func.value_meta(cond) else {
        return;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return;
    }
    let Some(&inst) = func.insts.get(meta.def as usize) else {
        return;
    };
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::And if truth && ops.len() >= 2 => {
            apply_guard_fact(func, ValueId::new(ops[0]), true, out, depth + 1);
            apply_guard_fact(func, ValueId::new(ops[1]), true, out, depth + 1);
        }
        Opcode::Or if !truth && ops.len() >= 2 => {
            apply_guard_fact(func, ValueId::new(ops[0]), false, out, depth + 1);
            apply_guard_fact(func, ValueId::new(ops[1]), false, out, depth + 1);
        }
        Opcode::Xor if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_bits(func, b).is_some_and(|(bits, w)| w == 1 && (bits & 1) == 1) {
                apply_guard_fact(func, a, !truth, out, depth + 1);
            } else if const_int_bits(func, a).is_some_and(|(bits, w)| w == 1 && (bits & 1) == 1) {
                apply_guard_fact(func, b, !truth, out, depth + 1);
            }
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let Some(raw_pred) = ICmpPred::from_u16(inst.aux) else {
                return;
            };
            let pred = if truth {
                raw_pred
            } else {
                invert_icmp_pred(raw_pred)
            };
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            if let Some((bits, w)) = const_int_bits(func, rhs) {
                apply_icmp_const_bound(func, lhs, pred, bits, w, out);
            } else if let Some((bits, w)) = const_int_bits(func, lhs) {
                apply_icmp_const_bound(func, rhs, swap_icmp_pred(pred), bits, w, out);
            }
        }
        _ => {}
    }
}

fn apply_icmp_const_bound(
    func: &Function,
    val: ValueId,
    pred: ICmpPred,
    raw_bits: u128,
    width: u8,
    out: &mut KnownUnsignedBounds,
) {
    let Some(full) = UnsignedRange::full_for_width(width) else {
        return;
    };
    let mask = full.max;
    let c = (raw_bits as u64) & mask;
    let c_signed = sext_bits(u128::from(c), width);
    let smax = UnsignedRange::signed_max_for_width(width);

    let bound = match pred {
        ICmpPred::Ult => {
            if c == 0 {
                // Contradictory unsigned `< 0`.
                out.bounds.remove(&val);
                out.contradictory.insert(val);
                return;
            }
            UnsignedRange::new(0, c - 1)
        }
        ICmpPred::Ule => UnsignedRange::new(0, c),
        ICmpPred::Ugt => {
            if c >= mask {
                out.bounds.remove(&val);
                out.contradictory.insert(val);
                return;
            }
            UnsignedRange::new(c + 1, mask)
        }
        ICmpPred::Uge => UnsignedRange::new(c, mask),
        ICmpPred::Eq => UnsignedRange::new(c, c),
        ICmpPred::Ne => {
            if c == 0 && mask > 0 {
                UnsignedRange::new(1, mask)
            } else if c == mask && mask > 0 {
                UnsignedRange::new(0, mask - 1)
            } else {
                None
            }
        }
        ICmpPred::Sge => {
            if c_signed >= 0
                && let Some(sm) = smax
            {
                UnsignedRange::new(c_signed as u64, sm)
            } else {
                None
            }
        }
        ICmpPred::Sgt => {
            if c_signed >= -1
                && let Some(sm) = smax
                && (c_signed + 1) <= i128::from(sm)
            {
                UnsignedRange::new((c_signed + 1) as u64, sm)
            } else {
                None
            }
        }
        ICmpPred::Slt => {
            // Only narrows the unsigned upper bound when `val` is already proven non-negative
            // (otherwise negative values wrap to `>= 2^(width - 1)` in unsigned representation).
            if c_signed > 0
                && let Some(sm) = smax
                && query_unsigned_range_inner(func, Some(out), val, 0)
                    .is_some_and(|r| r.max <= sm)
            {
                UnsignedRange::new(0, (c_signed - 1) as u64)
            } else {
                None
            }
        }
        ICmpPred::Sle => {
            if c_signed >= 0
                && let Some(sm) = smax
                && query_unsigned_range_inner(func, Some(out), val, 0)
                    .is_some_and(|r| r.max <= sm)
            {
                UnsignedRange::new(0, c_signed as u64)
            } else {
                None
            }
        }
    };
    if let Some(r) = bound {
        out.tighten(val, r);
    }
}

/// Computes the tightest known unsigned range `[min, max]` for integer SSA value `v`,
/// combining intrinsic definition bounds (`ConstInt`, `ZExt`, `And`, `LShr`, `URem`,
/// `Ctz`/`Clz`/`Popcnt`, `Select`, non-negative `SExt`) with dominating-guard `bounds`.
pub fn query_unsigned_range(
    func: &Function,
    bounds: Option<&KnownUnsignedBounds>,
    v: ValueId,
) -> Option<UnsignedRange> {
    query_unsigned_range_inner(func, bounds, v, 0)
}

fn query_unsigned_range_inner(
    func: &Function,
    bounds: Option<&KnownUnsignedBounds>,
    v: ValueId,
    depth: u32,
) -> Option<UnsignedRange> {
    let meta = func.value_meta(v)?;
    let width = meta.ty.int_bits()?;
    let full = UnsignedRange::full_for_width(width)?;

    let mut cur = full;
    if let Some(b) = bounds {
        if b.contradictory.contains(&v) {
            return None;
        }
        if let Some(gr) = b.get(v) {
            cur = cur.intersect(gr)?;
        }
    }

    if depth >= 4 || meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some(cur);
    }
    let Some(&inst) = func.insts.get(meta.def as usize) else {
        return Some(cur);
    };
    let ops = func.inst_raw_operands(&inst);
    let intrinsic = match inst.op {
        Opcode::ConstInt => {
            if let Some(ConstData::Int(bits)) = func.aux_consts.get(inst.ops_start as usize) {
                let c = (*bits as u64) & full.max;
                UnsignedRange::new(c, c)
            } else {
                None
            }
        }
        Opcode::ConstZero => UnsignedRange::new(0, 0),
        Opcode::ZExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            let sw = func.value_type(src).and_then(TypeId::int_bits)?;
            let src_full = UnsignedRange::full_for_width(sw)?;
            if let Some(sr) = query_unsigned_range_inner(func, bounds, src, depth + 1) {
                sr.intersect(src_full)
            } else {
                Some(src_full)
            }
        }
        Opcode::SExt if !ops.is_empty() => {
            // `SExt` preserves the non-negative unsigned range ONLY when the source is
            // provably non-negative (`max <= signed_max(src_width)`).
            let src = ValueId::new(ops[0]);
            let sw = func.value_type(src).and_then(TypeId::int_bits)?;
            let sm = UnsignedRange::signed_max_for_width(sw)?;
            if let Some(sr) = query_unsigned_range_inner(func, bounds, src, depth + 1)
                && sr.max <= sm
            {
                Some(sr)
            } else {
                None
            }
        }
        Opcode::And if ops.len() >= 2 => {
            let ra = query_unsigned_range_inner(func, bounds, ValueId::new(ops[0]), depth + 1);
            let rb = query_unsigned_range_inner(func, bounds, ValueId::new(ops[1]), depth + 1);
            let max_v = match (ra, rb) {
                (Some(a), Some(b)) => a.max.min(b.max),
                (Some(a), None) => a.max,
                (None, Some(b)) => b.max,
                (None, None) => full.max,
            };
            UnsignedRange::new(0, max_v)
        }
        Opcode::LShr if ops.len() >= 2 => {
            if let Some((bits, _)) = const_int_bits(func, ValueId::new(ops[1]))
                && bits < u128::from(width)
            {
                let sh = bits as u32;
                let ra = query_unsigned_range_inner(func, bounds, ValueId::new(ops[0]), depth + 1)
                    .unwrap_or(full);
                UnsignedRange::new(ra.min >> sh, ra.max >> sh)
            } else {
                None
            }
        }
        Opcode::URem if ops.len() >= 2 => {
            if let Some((bits, _)) = const_int_bits(func, ValueId::new(ops[1])) {
                let d = (bits as u64) & full.max;
                if d > 0 {
                    let ra = query_unsigned_range_inner(
                        func,
                        bounds,
                        ValueId::new(ops[0]),
                        depth + 1,
                    )
                    .unwrap_or(full);
                    UnsignedRange::new(0, (d - 1).min(ra.max))
                } else {
                    None
                }
            } else {
                None
            }
        }
        Opcode::Ctz | Opcode::Clz | Opcode::Popcnt if !ops.is_empty() => {
            let op_w = func
                .value_type(ValueId::new(ops[0]))
                .and_then(TypeId::int_bits)
                .unwrap_or(width);
            UnsignedRange::new(0, u64::from(op_w).min(full.max))
        }
        Opcode::Select if ops.len() >= 3 => {
            let ra = query_unsigned_range_inner(func, bounds, ValueId::new(ops[1]), depth + 1)?;
            let rb = query_unsigned_range_inner(func, bounds, ValueId::new(ops[2]), depth + 1)?;
            Some(ra.union(rb))
        }
        _ => None,
    };

    if let Some(ir) = intrinsic {
        cur = cur.intersect(ir)?;
    }
    Some(cur)
}

/// Queries aliasing given pre-decomposed pointers `d1` and `d2`, optional `NO_ALIAS`
/// non-captured parameter safety flags, and optional dominating-guard [`KnownUnsignedBounds`].
///
/// For same-base pointers where standard constant/modular checks return `MayAlias`, applies
/// a wrap-safe `u128` interval disjointness proof (`c + sum(idx_i * stride_i) + size <= u64::MAX`,
/// with sign-extension safety enforced on any index narrower than 64 bits).
#[allow(clippy::too_many_arguments)]
pub(crate) fn alias_decomposed_with_bounds(
    func: &Function,
    escapes: &[EscapeKind],
    param_safe: Option<&[bool]>,
    bounds: Option<&KnownUnsignedBounds>,
    d1: &PtrDecomp,
    size1: u64,
    d2: &PtrDecomp,
    size2: u64,
) -> AliasResult {
    let base_res = alias_decomposed_inner(func, escapes, param_safe, d1, size1, d2, size2);
    if base_res != AliasResult::MayAlias {
        return base_res;
    }
    if d1.base != d2.base || !d1.exact_terms || !d2.exact_terms || size1 == 0 || size2 == 0 {
        return AliasResult::MayAlias;
    }

    // Cancel identical variable terms present in both `d1.terms` and `d2.terms` (adding the
    // same `base + common_terms` modulo 2^64 is a bijection on `Z / 2^64 Z`).
    let (rem1, rem2) = strip_common_terms(&d1.terms, &d2.terms);
    if let Some((lo1, end1)) =
        decomposed_offset_interval(func, bounds, d1.const_off, &rem1, size1)
        && let Some((lo2, end2)) =
            decomposed_offset_interval(func, bounds, d2.const_off, &rem2, size2)
        && (end1 <= lo2 || end2 <= lo1)
    {
        return AliasResult::NoAlias;
    }
    AliasResult::MayAlias
}

/// Queries aliasing between `[p1, p1 + size1)` and `[p2, p2 + size2)` using optional
/// dominating-guard [`KnownUnsignedBounds`] for wrap-safe same-base interval disambiguation.
#[allow(clippy::too_many_arguments)]
pub fn alias_with_bounds(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    bounds: Option<&KnownUnsignedBounds>,
    p1: ValueId,
    size1: u64,
    p2: ValueId,
    size2: u64,
) -> AliasResult {
    if p1 == p2 {
        return AliasResult::MustAlias;
    }
    let d1 = decompose_ptr(func, module, p1);
    let d2 = decompose_ptr(func, module, p2);
    alias_decomposed_with_bounds(func, escapes, None, bounds, &d1, size1, &d2, size2)
}

type TermList = Vec<(ValueId, i128)>;
fn strip_common_terms(t1: &[(ValueId, i128)], t2: &[(ValueId, i128)]) -> (TermList, TermList) {
    let mut r1 = Vec::with_capacity(t1.len());
    let mut r2 = Vec::with_capacity(t2.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < t1.len() && j < t2.len() {
        if t1[i].0 < t2[j].0 {
            r1.push(t1[i]);
            i += 1;
        } else if t2[j].0 < t1[i].0 {
            r2.push(t2[j]);
            j += 1;
        } else {
            if t1[i].1 != t2[j].1 {
                r1.push(t1[i]);
                r2.push(t2[j]);
            }
            i += 1;
            j += 1;
        }
    }
    r1.extend_from_slice(&t1[i..]);
    r2.extend_from_slice(&t2[j..]);
    (r1, r2)
}

/// Computes a wrap-free half-open byte-offset interval `[lo, end)` in `u128` for
/// `const_off + sum(v_i * coeff_i)` with access width `size`, verifying:
/// 1. `const_off >= 0`, `size > 0`, and every `coeff_i > 0`.
/// 2. Every variable `v_i` has a known `UnsignedRange [min_i, max_i]` and, if narrower
///    than 64 bits, is provably non-negative under `PtrOffset` sign-extension
///    (`max_i <= 2^(w-1) - 1` and `hi <= 2^(w-1) - 1`).
/// 3. `end <= u64::MAX as u128` (strictly `< 2^64`), guaranteeing zero 64-bit pointer
///    wraparound despite WzIR `PtrOffset` carrying no `inbounds` flag.
fn decomposed_offset_interval(
    func: &Function,
    bounds: Option<&KnownUnsignedBounds>,
    const_off: i128,
    terms: &[(ValueId, i128)],
    size: u64,
) -> Option<(u128, u128)> {
    if const_off < 0 || size == 0 {
        return None;
    }
    let mut lo = u128::try_from(const_off).ok()?;
    let mut hi = lo;
    let u64_max = u128::from(u64::MAX);

    for &(v, coeff) in terms {
        if coeff <= 0 {
            return None;
        }
        let stride = u128::try_from(coeff).ok()?;
        let width = func.value_type(v)?.int_bits()?;
        let range = query_unsigned_range(func, bounds, v)?;

        if width == 64 {
            // Full 64-bit unsigned value; no sign-extension occurs.
        } else if (2..64).contains(&width) {
            // Narrower `PtrOffset` indices are sign-extended to 64 bits; require proven
            // non-negative (`sign bit == 0`) so sign-extension equals zero-extension.
            let smax = UnsignedRange::signed_max_for_width(width)?;
            if range.max > smax {
                return None;
            }
            let max_scaled = u128::from(range.max).checked_mul(stride)?;
            if max_scaled > u128::from(smax) {
                return None;
            }
        } else {
            return None;
        }

        let term_lo = u128::from(range.min).checked_mul(stride)?;
        let term_hi = u128::from(range.max).checked_mul(stride)?;
        lo = lo.checked_add(term_lo)?;
        hi = hi.checked_add(term_hi)?;
        if hi > u64_max {
            return None;
        }
    }

    let end = hi.checked_add(u128::from(size))?;
    if end > u64_max {
        return None;
    }
    Some((lo, end))
}

/// Queries aliasing given pre-decomposed pointers `d1` and `d2` plus precomputed `NO_ALIAS`
/// non-captured parameter safety flags.
pub(crate) fn alias_decomposed_with_param_safe(
    func: &Function,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    d1: &PtrDecomp,
    size1: u64,
    d2: &PtrDecomp,
    size2: u64,
) -> AliasResult {
    alias_decomposed_inner(func, escapes, Some(param_safe), d1, size1, d2, size2)
}

fn alias_decomposed_inner(
    func: &Function,
    escapes: &[EscapeKind],
    param_safe: Option<&[bool]>,
    d1: &PtrDecomp,
    size1: u64,
    d2: &PtrDecomp,
    size2: u64,
) -> AliasResult {
    if d1.base == d2.base {
        if d1.exact_terms && d2.exact_terms && d1.terms == d2.terms {
            // Wrap-safe mod-2^64 comparison: offsets congruent mod 2^64 must alias.
            let delta = d2.const_off.wrapping_sub(d1.const_off) as u64;
            if delta == 0 {
                return AliasResult::MustAlias;
            }
            if size1 > 0 && size2 > 0 {
                // Wrap-safe mod-2^64 disjointness check: [0, size1) and [delta, delta + size2)
                // are disjoint modulo 2^64 iff delta >= size1 and delta + size2 <= 2^64.
                let d = u128::from(delta);
                let s1 = u128::from(size1);
                let s2 = u128::from(size2);
                if d >= s1 && d + s2 <= (1u128 << 64) {
                    return AliasResult::NoAlias;
                }
            }
            return AliasResult::MayAlias;
        }

        // Modular stride disjointness check: if every variable term difference is a multiple of `g`,
        // check whether the constant offset remainder keeps the two ranges disjoint mod `g_mod`.
        // Because `PtrOffset` wraps modulo 2^64, only power-of-2 divisors of `g` (`gcd(g, 2^64)`)
        // are preserved across 64-bit pointer wraparound.
        if size1 > 0
            && size2 > 0
            && d1.exact_terms
            && d2.exact_terms
            && let Some(g) = diff_terms_gcd(&d1.terms, &d2.terms)
        {
            let g_mod = 1i128 << g.trailing_zeros().min(64);
            if g_mod > 1 {
                let rem = (d1.const_off - d2.const_off).rem_euclid(g_mod);
                if rem >= i128::from(size2) && (g_mod - rem) >= i128::from(size1) {
                    return AliasResult::NoAlias;
                }
            }
        }

        return AliasResult::MayAlias;
    }

    // Distinct underlying base objects.
    match (d1.base, d2.base) {
        // Distinct stack slots never alias.
        (BaseObj::Slot(_), BaseObj::Slot(_)) => AliasResult::NoAlias,
        // Distinct globals / functions never alias.
        (BaseObj::GlobalData(_), BaseObj::GlobalData(_))
        | (BaseObj::GlobalFunc(_), BaseObj::GlobalFunc(_))
        | (BaseObj::GlobalData(_), BaseObj::GlobalFunc(_))
        | (BaseObj::GlobalFunc(_), BaseObj::GlobalData(_)) => AliasResult::NoAlias,
        // Local stack slots cannot alias globals or incoming function parameters.
        (BaseObj::Slot(_), BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_) | BaseObj::Param(_))
        | (BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_) | BaseObj::Param(_), BaseObj::Slot(_)) => {
            AliasResult::NoAlias
        }
        // A non-globally-escaping stack slot cannot alias an external/memory-loaded opaque pointer,
        // but MAY alias a `Phi`, `Select`, or depth-truncated pointer derivation that carries `s`.
        (BaseObj::Slot(s), BaseObj::Value(v)) | (BaseObj::Value(v), BaseObj::Slot(s)) => {
            let esc = escapes
                .get(s.index())
                .copied()
                .unwrap_or(EscapeKind::GlobalEscape);
            if esc != EscapeKind::GlobalEscape && is_non_local_opaque_ptr(func, v) {
                AliasResult::NoAlias
            } else {
                AliasResult::MayAlias
            }
        }
        // Distinct function parameters: `NoAlias` if either carries `ValueFlags::NO_ALIAS`.
        (BaseObj::Param(i1), BaseObj::Param(i2)) => {
            if param_is_noalias(func, i1) || param_is_noalias(func, i2) {
                AliasResult::NoAlias
            } else {
                AliasResult::MayAlias
            }
        }
        // Function parameter vs global: `NoAlias` if parameter carries `ValueFlags::NO_ALIAS`.
        (BaseObj::Param(idx), BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_))
        | (BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_), BaseObj::Param(idx)) => {
            if param_is_noalias(func, idx) {
                AliasResult::NoAlias
            } else {
                AliasResult::MayAlias
            }
        }
        // Distinct fresh heap allocations cannot simultaneously alias live objects,
        // nor can a local heap allocation alias a stack slot, global, or incoming parameter.
        (BaseObj::HeapAlloc(_), BaseObj::HeapAlloc(_))
        | (
            BaseObj::HeapAlloc(_),
            BaseObj::Slot(_) | BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_) | BaseObj::Param(_),
        )
        | (
            BaseObj::Slot(_) | BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_) | BaseObj::Param(_),
            BaseObj::HeapAlloc(_),
        ) => AliasResult::NoAlias,
        (BaseObj::HeapAlloc(_), BaseObj::Value(_))
        | (BaseObj::Value(_), BaseObj::HeapAlloc(_)) => AliasResult::MayAlias,
        // A `NO_ALIAS` parameter that is never stored into memory or captured inside `func`
        // cannot alias a pointer loaded directly from memory (`Load` / `AtomicLoad`);
        // `Select`, `Phi`, `Call`, `IntToPtr`, and depth-truncated chains remain `MayAlias`.
        (BaseObj::Param(p), BaseObj::Value(v)) | (BaseObj::Value(v), BaseObj::Param(p)) => {
            if is_load_defined_ptr(func, v)
                && param_is_noalias(func, p)
                && match param_safe {
                    Some(mask) => mask.get(p as usize).copied() == Some(true),
                    None => param_never_stored_or_captured(func, p, None),
                }
            {
                AliasResult::NoAlias
            } else {
                AliasResult::MayAlias
            }
        }
        (BaseObj::Value(_), BaseObj::Value(_)) => AliasResult::MayAlias,
        (BaseObj::Value(v), BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_))
        | (BaseObj::GlobalData(_) | BaseObj::GlobalFunc(_), BaseObj::Value(v)) => {
            if is_non_local_opaque_ptr(func, v) && value_is_noalias(func, v) {
                AliasResult::NoAlias
            } else {
                AliasResult::MayAlias
            }
        }
    }
}

/// Classifies the memory, trapping, synchronization, and termination effects of `inst`.
pub fn classify_inst_effect(
    func: &Function,
    inst: &Inst,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> EffectKind {
    match inst.op {
        // Pure SSA, constants, arithmetic, bitwise, comparisons, casts, floats, SIMD, addressing,
        // and non-trapping control flow.
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Phi
        | Opcode::ExtractResult
        | Opcode::Jump
        | Opcode::Branch
        | Opcode::Switch
        | Opcode::Return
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
        | Opcode::VecSelect => EffectKind::Pure,

        // Integer division/remainder may trap on zero (or INT_MIN / -1 for signed).
        Opcode::UDiv | Opcode::URem => {
            let ops = func.inst_raw_operands(inst);
            if let Some(&rhs_raw) = ops.get(1)
                && let Some((c, _)) = const_int_bits(func, ValueId::new(rhs_raw))
                && c != 0
            {
                return EffectKind::Pure;
            }
            EffectKind::MayTrap
        }
        Opcode::SDiv | Opcode::SRem => {
            let ops = func.inst_raw_operands(inst);
            if let Some(&rhs_raw) = ops.get(1)
                && let Some((c, width)) = const_int_bits(func, ValueId::new(rhs_raw))
            {
                let all_ones = if width >= 128 {
                    u128::MAX
                } else {
                    (1u128 << width) - 1
                };
                if c != 0 && c != all_ones {
                    return EffectKind::Pure;
                }
            }
            EffectKind::MayTrap
        }

        // Memory operations.
        Opcode::Load => {
            if inst.flags.contains(InstFlags::VOLATILE) {
                EffectKind::AtomicSync
            } else {
                EffectKind::ReadOnly
            }
        }
        Opcode::VecMaskedLoad => EffectKind::ReadOnly,
        Opcode::Store | Opcode::Memset => {
            if inst.flags.contains(InstFlags::VOLATILE) {
                EffectKind::AtomicSync
            } else {
                EffectKind::WriteOnly
            }
        }
        Opcode::VecMaskedStore | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            EffectKind::WriteOnly
        }
        Opcode::Memcpy | Opcode::Memmove => {
            if inst.flags.contains(InstFlags::VOLATILE) {
                EffectKind::AtomicSync
            } else {
                EffectKind::ReadWrite
            }
        }

        // Atomics & fences.
        Opcode::AtomicLoad
        | Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::Fence => EffectKind::AtomicSync,

        // Unchecked float-to-int conversions may trap on NaN / out-of-range inputs,
        // along with traps, unreachable, and EH control flow.
        Opcode::FPToSI
        | Opcode::FPToUI
        | Opcode::Trap
        | Opcode::Unreachable
        | Opcode::LandingPad
        | Opcode::Resume
        | Opcode::CatchSwitch
        | Opcode::CatchPad
        | Opcode::CleanupPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => EffectKind::MayTrap,

        // Calls.
        Opcode::Call | Opcode::TailCall | Opcode::Invoke | Opcode::IndirectCall => {
            if let Some(call_data) = func.aux_calls.get(inst.aux as usize)
                && let CallTarget::Direct(callee) = call_data.target
                && let Some(summary) = effects.and_then(|m| m.get(&callee))
            {
                if !summary.willreturn {
                    return EffectKind::Diverges;
                }
                if !summary.nounwind {
                    return EffectKind::MayTrap;
                }
                if summary.readnone {
                    return EffectKind::Pure;
                }
                if summary.readonly {
                    return EffectKind::ReadOnly;
                }
                return EffectKind::ReadWrite;
            }
            EffectKind::Diverges
        }

        // Inline assembly.
        Opcode::InlineAsm => {
            let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
                return EffectKind::Diverges;
            };
            if asm.options.noreturn {
                EffectKind::Diverges
            } else if asm.options.may_unwind {
                EffectKind::MayTrap
            } else if asm.options.pure_asm && asm.options.nomem {
                EffectKind::Pure
            } else if asm.options.readonly {
                EffectKind::ReadOnly
            } else if asm.options.nomem {
                EffectKind::MayTrap
            } else {
                EffectKind::AtomicSync
            }
        }
    }
}

/// Propagates [`FnEffectSummary`] bottom-up over the module's call-graph SCCs.
pub fn compute_module_effects(
    module: &Module,
    cg: &CallGraph,
) -> FxHashMap<FuncId, FnEffectSummary> {
    compute_module_effects_with_extern_nounwind(module, cg, None)
}

/// Propagates [`FnEffectSummary`] bottom-up over the module's call-graph SCCs, seeding
/// `nounwind = true` on non-interposable external declarations listed in `extern_nounwind`
/// (e.g. globally verified cross-partition ThinLTO summaries) before fixed-point propagation.
pub fn compute_module_effects_with_extern_nounwind(
    module: &Module,
    cg: &CallGraph,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> FxHashMap<FuncId, FnEffectSummary> {
    let mut summaries: FxHashMap<FuncId, FnEffectSummary> = FxHashMap::default();

    // External declarations receive strictly conservative summaries, except recognized
    // Rust global allocator runtime hooks, readonly C libcalls, and non-interposable
    // cross-partition symbols proven `nounwind` via `extern_nounwind`.
    for ext in &module.extern_funcs {
        let mut summary = match classify_callee_allocator(module, ext.id) {
            Some(AllocatorKind::NoAllocShimMarker) => FnEffectSummary {
                readnone: true,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: Vec::new(),
                param_write_end: Vec::new(),
                alloc_kind: Some(AllocatorKind::NoAllocShimMarker),
            },
            Some(kind @ (AllocatorKind::Alloc | AllocatorKind::AllocZeroed)) => FnEffectSummary {
                readnone: false,
                readonly: false,
                // Rust declares `__rust_alloc` / `__rust_alloc_zeroed` with `#[rustc_nounwind]`.
                nounwind: true,
                willreturn: false,
                nocapture_params: vec![false; ext.sig.params.len()],
                param_write_end: vec![None; ext.sig.params.len()],
                alloc_kind: Some(kind),
            },
            Some(kind @ (AllocatorKind::Dealloc | AllocatorKind::Realloc)) => {
                let mut nocap = vec![false; ext.sig.params.len()];
                if !nocap.is_empty() {
                    nocap[0] = true;
                }
                FnEffectSummary {
                    readnone: false,
                    readonly: false,
                    // Rust declares `__rust_dealloc` / `__rust_realloc` with `#[rustc_nounwind]`.
                    nounwind: true,
                    willreturn: false,
                    nocapture_params: nocap,
                    param_write_end: vec![None; ext.sig.params.len()],
                    alloc_kind: Some(kind),
                }
            }
            None => classify_readonly_c_libcall(ext.name.as_str(), &ext.sig).unwrap_or_else(|| {
                FnEffectSummary {
                    readnone: false,
                    readonly: false,
                    nounwind: false,
                    willreturn: false,
                    nocapture_params: vec![false; ext.sig.params.len()],
                    param_write_end: vec![None; ext.sig.params.len()],
                    alloc_kind: None,
                }
            }),
        };
        if !matches!(
            ext.linkage,
            wz_ir::Linkage::WeakAny | wz_ir::Linkage::LinkOnceAny | wz_ir::Linkage::Common
        ) && extern_nounwind.is_some_and(|set| set.contains(ext.name.as_str()))
        {
            summary.nounwind = true;
        }
        summaries.insert(ext.id, summary);
    }

    // Bottom-up SCC traversal: callees are summarized before callers.
    for scc in &cg.sccs {
        let is_recursive = scc.len() > 1
            || scc.first().is_some_and(|&fid| {
                cg.edges
                    .get(&fid)
                    .is_some_and(|sites| sites.iter().any(|s| s.callee == fid))
            });

        // Precompute reachable blocks, CFG cycle presence, and parameter-flow sets per SCC member.
        let mut scc_info: Vec<(FuncId, Vec<BlockId>, ParamFlow)> =
            Vec::with_capacity(scc.len());

        for &fid in scc {
            let Some(func) = module.defined_func(fid) else {
                continue;
            };
            if func.blocks.is_empty() {
                summaries.insert(
                    fid,
                    FnEffectSummary {
                        readnone: false,
                        readonly: false,
                        nounwind: false,
                        willreturn: false,
                        nocapture_params: vec![false; func.params.len()],
                        param_write_end: vec![None; func.params.len()],
                        alloc_kind: None,
                    },
                );
                continue;
            }
            let (reachable, has_cycle) = reachable_blocks_and_cycle(func);
            let param_flow = compute_param_flow(func, &reachable);
            let interposable = matches!(
                func.meta.linkage,
                wz_ir::Linkage::WeakAny | wz_ir::Linkage::LinkOnceAny
            );
            summaries.insert(
                fid,
                FnEffectSummary {
                    readnone: true,
                    readonly: true,
                    nounwind: true,
                    willreturn: !is_recursive && !has_cycle,
                    nocapture_params: vec![true; func.params.len()],
                    param_write_end: if interposable {
                        vec![None; func.params.len()]
                    } else {
                        vec![Some(0); func.params.len()]
                    },
                    alloc_kind: None,
                },
            );
            scc_info.push((fid, reachable, param_flow));
        }

        let ptr_bytes = module.target.pointer_bytes() as u32;
        if !is_recursive && scc_info.len() == 1 {
            // Non-recursive singleton SCC: all callees are already finalized, so a single
            // in-place scan computes the exact fixed point with zero cloning.
            let (fid, ref reachable, ref param_flow) = scc_info[0];
            if let Some(func) = module.defined_func(fid)
                && let Some(mut cur) = summaries.remove(&fid)
            {
                refine_func_summary_in_place(
                    func,
                    ptr_bytes,
                    reachable,
                    param_flow,
                    &mut cur,
                    &summaries,
                );
                summaries.insert(fid, cur);
            }
        } else if !scc_info.is_empty() {
            // Worklist fixed-point refinement for multi-node or self-recursive SCCs.
            let k = scc_info.len();
            let mut fid_to_local: FxHashMap<FuncId, usize> = FxHashMap::default();
            for (idx, (fid, _, _)) in scc_info.iter().enumerate() {
                fid_to_local.insert(*fid, idx);
            }
            let mut intra_callers: Vec<Vec<usize>> = vec![Vec::new(); k];
            for (caller_idx, (fid, _, _)) in scc_info.iter().enumerate() {
                if let Some(sites) = cg.edges.get(fid) {
                    for site in sites {
                        if let Some(&callee_idx) = fid_to_local.get(&site.callee)
                            && !intra_callers[callee_idx].contains(&caller_idx)
                        {
                            intra_callers[callee_idx].push(caller_idx);
                        }
                    }
                }
            }

            let mut worklist: VecDeque<usize> = (0..k).collect();
            let mut in_worklist = vec![true; k];
            while let Some(idx) = worklist.pop_front() {
                in_worklist[idx] = false;
                let (fid, ref reachable, ref param_flow) = scc_info[idx];
                let Some(func) = module.defined_func(fid) else {
                    continue;
                };
                if summary_is_bottom(&summaries[&fid]) {
                    continue;
                }
                let mut next = summaries[&fid].clone();
                refine_func_summary_in_place(
                    func,
                    ptr_bytes,
                    reachable,
                    param_flow,
                    &mut next,
                    &summaries,
                );
                if next != summaries[&fid] {
                    summaries.insert(fid, next);
                    for &caller_idx in &intra_callers[idx] {
                        if !in_worklist[caller_idx] {
                            in_worklist[caller_idx] = true;
                            worklist.push_back(caller_idx);
                        }
                    }
                }
            }
        }
    }

    summaries
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BaseObj {
    Slot(SlotId),
    GlobalData(DataId),
    GlobalFunc(FuncId),
    Param(u32),
    HeapAlloc(InstId),
    Value(ValueId),
}

#[derive(Clone, Debug)]
pub(crate) struct PtrDecomp {
    pub(crate) base: BaseObj,
    pub(crate) const_off: i128,
    pub(crate) terms: Vec<(ValueId, i128)>,
    pub(crate) exact_terms: bool,
}

impl PtrDecomp {
    /// Returns `Some((base, const_off_u64))` when this pointer decomposes cleanly to an
    /// exact constant byte offset modulo `2^64` with zero variable terms.
    #[inline]
    pub(crate) fn exact_const_offset(&self) -> Option<(BaseObj, u64)> {
        if self.exact_terms && self.terms.is_empty() {
            Some((self.base, self.const_off as u64))
        } else {
            None
        }
    }
}

pub(crate) fn decompose_ptr(
    func: &Function,
    module: Option<&Module>,
    mut ptr: ValueId,
) -> PtrDecomp {
    let mut const_off: i128 = 0;
    let mut terms: Vec<(ValueId, i128)> = Vec::new();
    let mut exact_terms = true;

    for _ in 0..32 {
        let Some(meta) = func.value_meta(ptr) else {
            return PtrDecomp {
                base: BaseObj::Value(ptr),
                const_off,
                terms,
                exact_terms,
            };
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            exact_terms &= normalize_terms(&mut terms);
            return PtrDecomp {
                base: BaseObj::Param(meta.def),
                const_off,
                terms,
                exact_terms,
            };
        }
        let Some(&inst) = func.insts.get(meta.def as usize) else {
            exact_terms &= normalize_terms(&mut terms);
            return PtrDecomp {
                base: BaseObj::Value(ptr),
                const_off,
                terms,
                exact_terms,
            };
        };
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&slot_raw) = ops.first() {
                    exact_terms &= normalize_terms(&mut terms);
                    return PtrDecomp {
                        base: BaseObj::Slot(SlotId::new(slot_raw)),
                        const_off,
                        terms,
                        exact_terms,
                    };
                }
                break;
            }
            Opcode::AddrOfGlobal => {
                if let Some(&id_raw) = ops.first() {
                    exact_terms &= normalize_terms(&mut terms);
                    let base = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        BaseObj::GlobalFunc(FuncId::new(id_raw))
                    } else {
                        BaseObj::GlobalData(DataId::new(id_raw))
                    };
                    return PtrDecomp {
                        base,
                        const_off,
                        terms,
                        exact_terms,
                    };
                }
                break;
            }
            Opcode::PtrOffset => {
                if ops.len() < 2 {
                    break;
                }
                let base_ptr = ValueId::new(ops[0]);
                let off_val = ValueId::new(ops[1]);
                let mut budget = 32u32;
                let mut step_const: i128 = 0;
                let exact = decompose_offset(
                    func,
                    off_val,
                    1,
                    &mut step_const,
                    &mut terms,
                    0,
                    &mut budget,
                );
                if let Some(sum) = const_off.checked_add(step_const)
                    && const_off_in_i64(sum)
                {
                    const_off = sum;
                    exact_terms &= exact;
                } else {
                    exact_terms = false;
                }
                ptr = base_ptr;
            }
            Opcode::Call | Opcode::Invoke => {
                if let Some(m) = module
                    && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(callee) = cd.target
                    && matches!(
                        classify_callee_allocator(m, callee),
                        Some(
                            AllocatorKind::Alloc
                                | AllocatorKind::AllocZeroed
                                | AllocatorKind::Realloc
                        )
                    )
                {
                    exact_terms &= normalize_terms(&mut terms);
                    return PtrDecomp {
                        base: BaseObj::HeapAlloc(InstId::new(meta.def)),
                        const_off,
                        terms,
                        exact_terms,
                    };
                }
                break;
            }
            Opcode::Bitcast => {
                if let Some(&src_raw) = ops.first() {
                    let src = ValueId::new(src_raw);
                    if func.value_type(src) == Some(TypeId::PTR) {
                        ptr = src;
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }

    exact_terms &= normalize_terms(&mut terms);
    PtrDecomp {
        base: BaseObj::Value(ptr),
        const_off,
        terms,
        exact_terms,
    }
}

/// Decomposes an integer offset expression into `const_off + sum(scale_i * var_i)`.
/// Returns `true` if no narrowing/wrapping or node-budget bailout prevented exact affine
/// decomposition.
fn decompose_offset(
    func: &Function,
    val: ValueId,
    scale: i128,
    const_off: &mut i128,
    terms: &mut Vec<(ValueId, i128)>,
    depth: u32,
    budget: &mut u32,
) -> bool {
    if scale == 0 {
        return true;
    }
    if depth >= 16 || *budget == 0 {
        terms.push((val, scale));
        return false;
    }
    *budget -= 1;
    let Some(meta) = func.value_meta(val) else {
        terms.push((val, scale));
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        terms.push((val, scale));
        return true;
    }
    let Some(&inst) = func.insts.get(meta.def as usize) else {
        terms.push((val, scale));
        return false;
    };
    let width = meta.ty.int_bits().unwrap_or(64);
    let wrap64 = width == 64;
    // 64-bit pointer offsets wrap modulo 2^64, so 64-bit Add/Sub/Mul/Shl/Neg are exact
    // ring operations in Z / 2^64 Z even without NSW. Narrower integer offsets are
    // sign-extended by `PtrOffset`, so they still require NSW.
    let safe_arith = inst.flags.contains(InstFlags::NSW) || wrap64;
    let ops = func.inst_raw_operands(&inst);

    match inst.op {
        Opcode::ConstInt => {
            if let Some(ConstData::Int(bits)) = func.aux_consts.get(inst.ops_start as usize) {
                if wrap64 {
                    let c = *bits as i64;
                    let prod = c.wrapping_mul(scale as i64);
                    *const_off = (*const_off as i64).wrapping_add(prod) as i128;
                    return true;
                }
                let c = sext_bits(*bits, width);
                if let Some(prod) = c.checked_mul(scale)
                    && let Some(sum) = const_off.checked_add(prod)
                    && const_off_in_i64(sum)
                {
                    *const_off = sum;
                    return true;
                }
            }
            terms.push((val, scale));
            false
        }
        Opcode::ConstZero => true,
        Opcode::Add if safe_arith && ops.len() >= 2 => {
            let a = decompose_offset(
                func,
                ValueId::new(ops[0]),
                scale,
                const_off,
                terms,
                depth + 1,
                budget,
            );
            let b = decompose_offset(
                func,
                ValueId::new(ops[1]),
                scale,
                const_off,
                terms,
                depth + 1,
                budget,
            );
            a && b && (wrap64 || const_off_in_i64(*const_off))
        }
        Opcode::Sub if safe_arith && ops.len() >= 2 => {
            let neg_scale = if wrap64 {
                (scale as i64).wrapping_neg() as i128
            } else {
                let Some(ns) = scale.checked_neg() else {
                    terms.push((val, scale));
                    return false;
                };
                ns
            };
            let a = decompose_offset(
                func,
                ValueId::new(ops[0]),
                scale,
                const_off,
                terms,
                depth + 1,
                budget,
            );
            let b = decompose_offset(
                func,
                ValueId::new(ops[1]),
                neg_scale,
                const_off,
                terms,
                depth + 1,
                budget,
            );
            a && b && (wrap64 || const_off_in_i64(*const_off))
        }
        Opcode::Neg if safe_arith && !ops.is_empty() => {
            let neg_scale = if wrap64 {
                (scale as i64).wrapping_neg() as i128
            } else {
                let Some(ns) = scale.checked_neg() else {
                    terms.push((val, scale));
                    return false;
                };
                ns
            };
            decompose_offset(
                func,
                ValueId::new(ops[0]),
                neg_scale,
                const_off,
                terms,
                depth + 1,
                budget,
            ) && (wrap64 || const_off_in_i64(*const_off))
        }
        Opcode::Mul if safe_arith && ops.len() >= 2 => {
            let v0 = ValueId::new(ops[0]);
            let v1 = ValueId::new(ops[1]);
            if wrap64 {
                if let Some((bits, _)) = const_int_bits(func, v1) {
                    let new_scale = (scale as i64).wrapping_mul(bits as i64) as i128;
                    return decompose_offset(
                        func, v0, new_scale, const_off, terms, depth + 1, budget,
                    );
                }
                if let Some((bits, _)) = const_int_bits(func, v0) {
                    let new_scale = (scale as i64).wrapping_mul(bits as i64) as i128;
                    return decompose_offset(
                        func, v1, new_scale, const_off, terms, depth + 1, budget,
                    );
                }
                terms.push((val, scale));
                return true;
            }
            if let Some(c) = const_int_signed(func, v1)
                && let Some(new_scale) = scale.checked_mul(c)
            {
                return decompose_offset(func, v0, new_scale, const_off, terms, depth + 1, budget);
            }
            if let Some(c) = const_int_signed(func, v0)
                && let Some(new_scale) = scale.checked_mul(c)
            {
                return decompose_offset(func, v1, new_scale, const_off, terms, depth + 1, budget);
            }
            terms.push((val, scale));
            true
        }
        Opcode::Shl if safe_arith && ops.len() >= 2 => {
            let v0 = ValueId::new(ops[0]);
            let v1 = ValueId::new(ops[1]);
            if let Some(c) = const_int_signed(func, v1)
                && c >= 0
                && (c as u32) < u32::from(width)
            {
                if wrap64 {
                    let factor = (1u64 << (c as u32)) as i64;
                    let new_scale = (scale as i64).wrapping_mul(factor) as i128;
                    return decompose_offset(
                        func, v0, new_scale, const_off, terms, depth + 1, budget,
                    );
                }
                if let Some(new_scale) = scale.checked_mul(1i128 << (c as u32)) {
                    return decompose_offset(
                        func, v0, new_scale, const_off, terms, depth + 1, budget,
                    );
                }
            }
            terms.push((val, scale));
            true
        }
        Opcode::SExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if let Some(c) = const_int_signed(func, src) {
                if wrap64 {
                    let prod = (c as i64).wrapping_mul(scale as i64);
                    *const_off = (*const_off as i64).wrapping_add(prod) as i128;
                    return true;
                }
                if let Some(prod) = c.checked_mul(scale)
                    && let Some(sum) = const_off.checked_add(prod)
                    && const_off_in_i64(sum)
                {
                    *const_off = sum;
                    return true;
                }
                terms.push((val, scale));
                return false;
            }
            terms.push((val, scale));
            true
        }
        Opcode::ZExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if let Some((bits, src_w)) = const_int_bits(func, src) {
                let masked = if src_w >= 128 {
                    bits
                } else if src_w == 0 {
                    0
                } else {
                    bits & ((1u128 << src_w) - 1)
                };
                if wrap64 {
                    let prod = (masked as i64).wrapping_mul(scale as i64);
                    *const_off = (*const_off as i64).wrapping_add(prod) as i128;
                    return true;
                }
                if let Ok(c) = i128::try_from(masked)
                    && let Some(prod) = c.checked_mul(scale)
                    && let Some(sum) = const_off.checked_add(prod)
                    && const_off_in_i64(sum)
                {
                    *const_off = sum;
                    return true;
                }
                terms.push((val, scale));
                return false;
            }
            terms.push((val, scale));
            true
        }
        _ => {
            terms.push((val, scale));
            true
        }
    }
}

#[inline]
fn const_off_in_i64(off: i128) -> bool {
    (i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&off)
}

fn normalize_terms(terms: &mut Vec<(ValueId, i128)>) -> bool {
    if terms.is_empty() {
        return true;
    }
    terms.sort_unstable_by_key(|&(v, _)| v);
    let mut write = 0usize;
    for read in 0..terms.len() {
        let (v, c) = terms[read];
        let c_mod = c as i64;
        if write > 0 && terms[write - 1].0 == v {
            let sum = (terms[write - 1].1 as i64).wrapping_add(c_mod);
            terms[write - 1].1 = i128::from(sum);
        } else {
            terms[write] = (v, i128::from(c_mod));
            write += 1;
        }
    }
    terms.truncate(write);
    terms.retain(|&(_, c)| c != 0);
    true
}

fn diff_terms_gcd(t1: &[(ValueId, i128)], t2: &[(ValueId, i128)]) -> Option<i128> {
    let mut i = 0;
    let mut j = 0;
    let mut g: u128 = 0;
    while i < t1.len() || j < t2.len() {
        let coeff = if i < t1.len() && (j >= t2.len() || t1[i].0 < t2[j].0) {
            let c = t1[i].1;
            i += 1;
            c
        } else if j < t2.len() && (i >= t1.len() || t2[j].0 < t1[i].0) {
            let c = t2[j].1.wrapping_neg();
            j += 1;
            c
        } else {
            let c = t1[i].1.wrapping_sub(t2[j].1);
            i += 1;
            j += 1;
            c
        };
        if coeff != 0 {
            g = gcd_u128(g, coeff.unsigned_abs());
            if g == 1 {
                return Some(1);
            }
        }
    }
    if g == 0 || g > i128::MAX as u128 {
        None
    } else {
        Some(g as i128)
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn const_int_bits(func: &Function, v: ValueId) -> Option<(u128, u8)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let width = meta.ty.int_bits()?;
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(bits) => Some((*bits, width)),
            _ => None,
        },
        Opcode::ConstZero => Some((0, width)),
        _ => None,
    }
}

fn const_int_signed(func: &Function, v: ValueId) -> Option<i128> {
    let (bits, width) = const_int_bits(func, v)?;
    Some(sext_bits(bits, width))
}

#[inline]
fn sext_bits(bits: u128, width: u8) -> i128 {
    if width >= 128 || width == 0 {
        bits as i128
    } else if width == 1 {
        (bits & 1) as i128
    } else {
        let shift = 128 - u32::from(width);
        ((bits as i128) << shift) >> shift
    }
}

pub(crate) fn param_is_noalias(func: &Function, param_idx: u32) -> bool {
    if func
        .sig
        .param_attrs
        .get(param_idx as usize)
        .is_some_and(|a| a.kind == wz_ir::ParamKind::SRet)
    {
        return true;
    }
    func.params
        .get(param_idx as usize)
        .is_some_and(|&vid| value_is_noalias(func, vid))
}

/// Returns `true` iff `param_idx` is a `NO_ALIAS` pointer parameter that is never stored into
/// memory, converted to a non-pointer, returned, passed to `InlineAsm`, or passed to a call
/// not proven `nocapture` under `effects`.
pub(crate) fn param_never_stored_or_captured(
    func: &Function,
    param_idx: u32,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    compute_noalias_param_safe(func, effects)
        .get(param_idx as usize)
        .copied()
        .unwrap_or(false)
}

fn value_is_noalias(func: &Function, v: ValueId) -> bool {
    func.value_meta(v)
        .is_some_and(|m| m.flags.contains(ValueFlags::NO_ALIAS))
}

fn is_load_defined_ptr(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    matches!(
        func.insts.get(meta.def as usize).map(|i| i.op),
        Some(Opcode::Load | Opcode::AtomicLoad)
    )
}

/// Summarizes well-known C standard read-only memory/string library calls.
/// `memchr`/`memrchr` return a pointer into parameter 0, so parameter 0 is conservatively
/// marked captured (`nocapture_params[0] = false`) while keeping `readonly = true`.
fn classify_readonly_c_libcall(name: &str, sig: &wz_ir::Signature) -> Option<FnEffectSummary> {
    if sig.variadic {
        return None;
    }
    let canon = name.strip_prefix('_').unwrap_or(name);
    // Pure IEEE-754 libm math functions (no memory reads or writes; Rust `f32`/`f64`
    // math methods lower to these without inspecting `errno`).
    let is_unary_f32 = sig.params.as_slice() == [TypeId::F32] && sig.returns.as_slice() == [TypeId::F32];
    let is_unary_f64 = sig.params.as_slice() == [TypeId::F64] && sig.returns.as_slice() == [TypeId::F64];
    let is_binary_f32 = sig.params.as_slice() == [TypeId::F32, TypeId::F32]
        && sig.returns.as_slice() == [TypeId::F32];
    let is_binary_f64 = sig.params.as_slice() == [TypeId::F64, TypeId::F64]
        && sig.returns.as_slice() == [TypeId::F64];
    let is_pure_math = match canon {
        "logf" | "log2f" | "log10f" | "log1pf" | "expf" | "exp2f" | "expm1f" | "sinf"
        | "cosf" | "tanf" | "asinf" | "acosf" | "atanf" | "sinhf" | "coshf" | "tanhf"
        | "cbrtf" | "sqrtf" => is_unary_f32,
        "log" | "log2" | "log10" | "log1p" | "exp" | "exp2" | "expm1" | "sin" | "cos"
        | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "cbrt" | "sqrt" => {
            is_unary_f64
        }
        "powf" | "atan2f" | "hypotf" | "copysignf" | "fmodf" => is_binary_f32,
        "pow" | "atan2" | "hypot" | "copysign" | "fmod" => is_binary_f64,
        _ => false,
    };
    if is_pure_math {
        let n = sig.params.len();
        return Some(FnEffectSummary {
            readnone: true,
            readonly: true,
            nounwind: true,
            willreturn: true,
            nocapture_params: vec![true; n],
            param_write_end: vec![Some(0); n],
            alloc_kind: None,
        });
    }
    let is_int = |ty: TypeId| ty.int_bits().is_some();
    let returns_ptr_from_arg0 = match canon {
        "memcmp" | "bcmp" => {
            if sig.params.len() != 3
                || sig.params[0] != TypeId::PTR
                || sig.params[1] != TypeId::PTR
                || !is_int(sig.params[2])
                || sig.returns.len() != 1
                || !is_int(sig.returns[0])
            {
                return None;
            }
            false
        }
        "memchr" | "memrchr" => {
            if sig.params.len() != 3
                || sig.params[0] != TypeId::PTR
                || !is_int(sig.params[1])
                || !is_int(sig.params[2])
                || sig.returns.as_slice() != [TypeId::PTR]
            {
                return None;
            }
            true
        }
        "strlen" => {
            if sig.params.len() != 1
                || sig.params[0] != TypeId::PTR
                || sig.returns.len() != 1
                || !is_int(sig.returns[0])
            {
                return None;
            }
            false
        }
        "strnlen" => {
            if sig.params.len() != 2
                || sig.params[0] != TypeId::PTR
                || !is_int(sig.params[1])
                || sig.returns.len() != 1
                || !is_int(sig.returns[0])
            {
                return None;
            }
            false
        }
        "strcmp" => {
            if sig.params.len() != 2
                || sig.params[0] != TypeId::PTR
                || sig.params[1] != TypeId::PTR
                || sig.returns.len() != 1
                || !is_int(sig.returns[0])
            {
                return None;
            }
            false
        }
        "strncmp" => {
            if sig.params.len() != 3
                || sig.params[0] != TypeId::PTR
                || sig.params[1] != TypeId::PTR
                || !is_int(sig.params[2])
                || sig.returns.len() != 1
                || !is_int(sig.returns[0])
            {
                return None;
            }
            false
        }
        _ => return None,
    };

    let n = sig.params.len();
    let mut nocapture_params = vec![true; n];
    let mut param_write_end = vec![Some(0); n];
    if returns_ptr_from_arg0 && n > 0 {
        nocapture_params[0] = false;
        param_write_end[0] = None;
    }
    Some(FnEffectSummary {
        readnone: false,
        readonly: true,
        nounwind: true,
        willreturn: true,
        nocapture_params,
        param_write_end,
        alloc_kind: None,
    })
}

/// Returns `true` when `v` is directly produced by an external/memory-yielding opcode
/// (and NOT a `Phi`, `Select`, or truncated `PtrOffset`/`Bitcast` chain) so a
/// non-globally-escaping local stack slot cannot flow into `v`.
fn is_non_local_opaque_ptr(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    matches!(
        inst.op,
        Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::IntToPtr
            | Opcode::InlineAsm
            | Opcode::ExtractResult
    )
}

fn insert_unique<T: Copy + PartialEq>(vec: &mut Vec<T>, item: T) -> bool {
    if vec.contains(&item) {
        false
    } else {
        vec.push(item);
        true
    }
}

fn propagate_vec<T: Copy + PartialEq>(table: &mut [Vec<T>], src: ValueId, dst: usize) -> bool {
    if src.is_invalid() || src.index() >= table.len() || src.index() == dst {
        return false;
    }
    let items: Vec<T> = table[src.index()].clone();
    let mut changed = false;
    for item in items {
        changed |= insert_unique(&mut table[dst], item);
    }
    changed
}

/// Computes all blocks reachable from `bb0` and whether any CFG cycle exists among them,
/// using a single reusable flat successor buffer (zero per-block `Vec` allocations).
fn reachable_blocks_and_cycle(func: &Function) -> (Vec<BlockId>, bool) {
    let n = func.blocks.len();
    if n == 0 {
        return (Vec::new(), false);
    }
    // 0 = unvisited, 1 = on DFS stack, 2 = finished
    let mut color = vec![0u8; n];
    let mut reachable = Vec::with_capacity(n.min(64));
    let mut has_cycle = false;

    let mut succ_buf: Vec<BlockId> = Vec::with_capacity(n.min(64) * 2);
    // Stack frames: (bb, succ_start, succ_cur, succ_end)
    let mut stack: Vec<(BlockId, usize, usize, usize)> = Vec::with_capacity(n.min(64));

    let entry = BlockId::new(0);
    color[0] = 1;
    reachable.push(entry);
    push_block_succs(func, entry, &mut succ_buf);
    let end = succ_buf.len();
    stack.push((entry, 0, 0, end));

    while let Some((bb, start, cur, end)) = stack.last_mut() {
        if *cur < *end {
            let succ = succ_buf[*cur];
            *cur += 1;
            if succ.is_invalid() || succ.index() >= n {
                continue;
            }
            match color[succ.index()] {
                0 => {
                    color[succ.index()] = 1;
                    reachable.push(succ);
                    let c_start = succ_buf.len();
                    push_block_succs(func, succ, &mut succ_buf);
                    let c_end = succ_buf.len();
                    stack.push((succ, c_start, c_start, c_end));
                }
                1 => {
                    has_cycle = true;
                }
                _ => {}
            }
        } else {
            let bb = *bb;
            let start = *start;
            color[bb.index()] = 2;
            stack.pop();
            succ_buf.truncate(start);
        }
    }

    (reachable, has_cycle)
}

#[inline]
fn push_block_succs(func: &Function, bb: BlockId, buf: &mut Vec<BlockId>) {
    let Some(blk) = func.blocks.get(bb.index()) else {
        return;
    };
    if blk.last_inst.is_invalid() {
        return;
    }
    if let Some(term) = func.insts.get(blk.last_inst.index()) {
        func.for_each_terminator_succ(term, |succ| buf.push(succ));
    }
}

/// Compact representation of pointer-parameter flow into SSA values.
enum ParamFlow {
    /// Function has zero `TypeId::PTR` parameters.
    Empty,
    /// Fast path for `func.params.len() <= 64`: 1 `u64` bitmask per SSA value.
    Small(Vec<u64>),
    /// Fallback for functions with `> 64` parameters.
    Large(Vec<Vec<usize>>),
}

impl ParamFlow {
    #[inline]
    fn is_empty_for(&self, v: ValueId) -> bool {
        if v.is_invalid() {
            return true;
        }
        match self {
            Self::Empty => true,
            Self::Small(masks) => masks.get(v.index()).copied().unwrap_or(0) == 0,
            Self::Large(vecs) => vecs.get(v.index()).is_none_or(Vec::is_empty),
        }
    }

    #[inline]
    fn for_each(&self, v: ValueId, mut f: impl FnMut(usize)) {
        if v.is_invalid() {
            return;
        }
        match self {
            Self::Empty => {}
            Self::Small(masks) => {
                let mut m = masks.get(v.index()).copied().unwrap_or(0);
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    f(tz);
                    m &= m - 1;
                }
            }
            Self::Large(vecs) => {
                if let Some(params) = vecs.get(v.index()) {
                    for &p_idx in params {
                        f(p_idx);
                    }
                }
            }
        }
    }

    #[inline]
    fn single_param(&self, v: ValueId) -> Option<usize> {
        if v.is_invalid() {
            return None;
        }
        match self {
            Self::Empty => None,
            Self::Small(masks) => {
                let m = masks.get(v.index()).copied().unwrap_or(0);
                if m != 0 && (m & (m - 1)) == 0 {
                    Some(m.trailing_zeros() as usize)
                } else {
                    None
                }
            }
            Self::Large(vecs) => {
                let params = vecs.get(v.index())?;
                if params.len() == 1 {
                    Some(params[0])
                } else {
                    None
                }
            }
        }
    }
}

/// Tracks which pointer parameters flow into each SSA value via non-escaping pointer derivations.
fn compute_param_flow(func: &Function, reachable: &[BlockId]) -> ParamFlow {
    let num_vals = func.values.len();
    let has_ptr_param = func.params.iter().any(|&p_vid| {
        p_vid.is_valid() && p_vid.index() < num_vals && func.value_type(p_vid) == Some(TypeId::PTR)
    });
    if !has_ptr_param {
        return ParamFlow::Empty;
    }

    let mut prop_insts: Vec<InstId> = Vec::new();
    for &bb in reachable {
        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            match inst.op {
                Opcode::PtrOffset => prop_insts.push(inst_id),
                Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    if func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(inst_id);
                }
                _ => {}
            }
        }
    }

    if func.params.len() <= 64 {
        let mut masks: Vec<u64> = vec![0u64; num_vals];
        for (p_idx, &p_vid) in func.params.iter().enumerate() {
            if p_vid.is_valid()
                && p_vid.index() < num_vals
                && func.value_type(p_vid) == Some(TypeId::PTR)
            {
                masks[p_vid.index()] = 1u64 << p_idx;
            }
        }

        let mut changed = !prop_insts.is_empty();
        while changed {
            changed = false;
            for &inst_id in &prop_insts {
                let inst = func.insts[inst_id.index()];
                let dst = inst.result.index();
                let ops = func.inst_raw_operands(&inst);
                let old = masks[dst];
                let mut new = old;
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        if let Some(&src_raw) = ops.first() {
                            let src = ValueId::new(src_raw);
                            if src.is_valid() && src.index() < num_vals {
                                new |= masks[src.index()];
                            }
                        }
                    }
                    Opcode::Select => {
                        if ops.len() >= 3 {
                            let v1 = ValueId::new(ops[1]);
                            let v2 = ValueId::new(ops[2]);
                            if v1.is_valid() && v1.index() < num_vals {
                                new |= masks[v1.index()];
                            }
                            if v2.is_valid() && v2.index() < num_vals {
                                new |= masks[v2.index()];
                            }
                        }
                    }
                    Opcode::Phi => {
                        func.for_each_phi_incoming(&inst, |_, inc_val| {
                            if inc_val.is_valid() && inc_val.index() < num_vals {
                                new |= masks[inc_val.index()];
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
        return ParamFlow::Small(masks);
    }

    let mut val_params: Vec<Vec<usize>> = vec![Vec::new(); num_vals];
    for (p_idx, &p_vid) in func.params.iter().enumerate() {
        if p_vid.is_valid()
            && p_vid.index() < num_vals
            && func.value_type(p_vid) == Some(TypeId::PTR)
        {
            val_params[p_vid.index()].push(p_idx);
        }
    }

    let mut changed = !prop_insts.is_empty();
    while changed {
        changed = false;
        for &inst_id in &prop_insts {
            let inst = func.insts[inst_id.index()];
            let dst = inst.result.index();
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&src_raw) = ops.first() {
                        changed |= propagate_vec(&mut val_params, ValueId::new(src_raw), dst);
                    }
                }
                Opcode::Select => {
                    if ops.len() >= 3 {
                        changed |= propagate_vec(&mut val_params, ValueId::new(ops[1]), dst);
                        changed |= propagate_vec(&mut val_params, ValueId::new(ops[2]), dst);
                    }
                }
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, inc_val| {
                        changed |= propagate_vec(&mut val_params, inc_val, dst);
                    });
                }
                _ => {}
            }
        }
    }

    ParamFlow::Large(val_params)
}

#[inline]
fn is_local_slot_ptr(func: &Function, ptr: ValueId) -> bool {
    ptr_base_slot(func, ptr).is_some()
}

#[inline]
fn summary_is_bottom(s: &FnEffectSummary) -> bool {
    !s.readnone
        && !s.readonly
        && !s.nounwind
        && !s.willreturn
        && s.nocapture_params.iter().all(|&b| !b)
        && s.param_write_end.iter().all(Option::is_none)
}

fn refine_func_summary_in_place(
    func: &Function,
    ptr_bytes: u32,
    reachable: &[BlockId],
    param_flow: &ParamFlow,
    out: &mut FnEffectSummary,
    summaries: &FxHashMap<FuncId, FnEffectSummary>,
) {
    let capture_value = |nocap: &mut [bool], wend: &mut [Option<u64>], v: ValueId| {
        if !v.is_valid() || param_flow.is_empty_for(v) {
            return;
        }
        param_flow.for_each(v, |p_idx| {
            if p_idx < nocap.len() {
                nocap[p_idx] = false;
            }
            if p_idx < wend.len() {
                wend[p_idx] = None;
            }
        });
    };

    let record_param_write = |wend: &mut [Option<u64>], ptr: ValueId, size: Option<u64>| {
        if !ptr.is_valid() || param_flow.is_empty_for(ptr) {
            return;
        }
        let mut any_bounded = false;
        param_flow.for_each(ptr, |p_idx| {
            if wend.get(p_idx).copied().flatten().is_some() {
                any_bounded = true;
            }
        });
        if !any_bounded {
            return;
        }
        if let Some(sz) = size
            && let Some(only_p) = param_flow.single_param(ptr)
        {
            let d = decompose_ptr(func, None, ptr);
            if let BaseObj::Param(p_raw) = d.base
                && p_raw as usize == only_p
                && d.exact_terms
                && d.terms.is_empty()
                && d.const_off >= 0
                && let Ok(off_u64) = u64::try_from(d.const_off)
                && let Some(end) = off_u64.checked_add(sz)
            {
                if let Some(slot) = wend.get_mut(only_p)
                    && let Some(cur_end) = *slot
                {
                    *slot = Some(cur_end.max(end));
                }
                return;
            }
        }
        param_flow.for_each(ptr, |p_idx| {
            if p_idx < wend.len() {
                wend[p_idx] = None;
            }
        });
    };

    for &bb in reachable {
        if summary_is_bottom(out) {
            break;
        }
        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            let ops = func.inst_raw_operands(&inst);

            // 1. Update readnone / readonly / nounwind / willreturn.
            match inst.op {
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        out.readnone = false;
                        out.readonly = false;
                    } else if ops
                        .first()
                        .is_none_or(|&p| !is_local_slot_ptr(func, ValueId::new(p)))
                    {
                        out.readnone = false;
                    }
                }
                Opcode::VecMaskedLoad => {
                    if ops
                        .first()
                        .is_none_or(|&p| !is_local_slot_ptr(func, ValueId::new(p)))
                    {
                        out.readnone = false;
                    }
                }
                Opcode::Store | Opcode::Memset => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || ops
                            .first()
                            .is_none_or(|&p| !is_local_slot_ptr(func, ValueId::new(p)))
                    {
                        out.readnone = false;
                        out.readonly = false;
                    }
                }
                Opcode::VecMaskedStore => {
                    if ops
                        .first()
                        .is_none_or(|&p| !is_local_slot_ptr(func, ValueId::new(p)))
                    {
                        out.readnone = false;
                        out.readonly = false;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        out.readnone = false;
                        out.readonly = false;
                    } else {
                        let dst_local = ops
                            .first()
                            .is_some_and(|&p| is_local_slot_ptr(func, ValueId::new(p)));
                        let src_local = ops
                            .get(1)
                            .is_some_and(|&p| is_local_slot_ptr(func, ValueId::new(p)));
                        if !dst_local {
                            out.readnone = false;
                            out.readonly = false;
                        } else if !src_local {
                            out.readnone = false;
                        }
                    }
                }
                Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence => {
                    out.readnone = false;
                    out.readonly = false;
                }
                Opcode::Resume => {
                    out.nounwind = false;
                    out.willreturn = false;
                }
                Opcode::CleanupRet => {
                    if !inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        out.nounwind = false;
                        out.willreturn = false;
                    }
                }
                Opcode::CatchSwitch => {
                    let unwinds_to_caller = match func.aux_eh.get(inst.aux as usize) {
                        Some(EhAux::CatchSwitch { unwind_dest, .. }) => unwind_dest.is_none(),
                        _ => true,
                    };
                    if unwinds_to_caller {
                        out.nounwind = false;
                        out.willreturn = false;
                    }
                }
                Opcode::Trap | Opcode::Unreachable | Opcode::FPToSI | Opcode::FPToUI => {
                    out.willreturn = false;
                }
                Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem => {
                    if classify_inst_effect(func, &inst, Some(summaries)) == EffectKind::MayTrap {
                        out.willreturn = false;
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::Invoke | Opcode::IndirectCall => {
                    let call_data = func.aux_calls.get(inst.aux as usize);
                    match call_data.map(|c| &c.target) {
                        Some(CallTarget::Direct(callee)) => {
                            if let Some(csum) = summaries.get(callee) {
                                out.readnone &= csum.readnone;
                                out.readonly &= csum.readonly;
                                if inst.op != Opcode::Invoke {
                                    out.nounwind &= csum.nounwind;
                                }
                                out.willreturn &= csum.willreturn;
                            } else {
                                out.readnone = false;
                                out.readonly = false;
                                if inst.op != Opcode::Invoke {
                                    out.nounwind = false;
                                }
                                out.willreturn = false;
                            }
                        }
                        _ => {
                            out.readnone = false;
                            out.readonly = false;
                            if inst.op != Opcode::Invoke {
                                out.nounwind = false;
                            }
                            out.willreturn = false;
                        }
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        if asm.options.may_unwind {
                            out.nounwind = false;
                        }
                        if asm.options.noreturn {
                            out.willreturn = false;
                        }
                        if asm.options.pure_asm && asm.options.nomem {
                            // No memory effects.
                        } else if asm.options.readonly {
                            out.readnone = false;
                        } else {
                            out.readnone = false;
                            out.readonly = false;
                        }
                    } else {
                        out.readnone = false;
                        out.readonly = false;
                        out.nounwind = false;
                        out.willreturn = false;
                    }
                }
                _ => {}
            }

            // 2. Update nocapture_params.
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::Fence
                | Opcode::LandingPad
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::PtrOffset
                | Opcode::Phi
                | Opcode::Select
                | Opcode::Load
                | Opcode::AtomicLoad
                | Opcode::VecMaskedLoad
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::ICmp
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Jump
                | Opcode::Branch
                | Opcode::Switch
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet => {}
                Opcode::Bitcast => {
                    if func.value_type(inst.result) != Some(TypeId::PTR)
                        && let Some(&src_raw) = ops.first()
                    {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(src_raw),
                        );
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    if let Some(&val_raw) = ops.get(1) {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(val_raw),
                        );
                    }
                }
                Opcode::VecMaskedStore => {
                    if let Some(&val_raw) = ops.get(2) {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(val_raw),
                        );
                    }
                }
                Opcode::AtomicCmpXchg => {
                    if let Some(&exp_raw) = ops.get(1) {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(exp_raw),
                        );
                    }
                    if let Some(&des_raw) = ops.get(2) {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(des_raw),
                        );
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                    let call_data = func.aux_calls.get(inst.aux as usize);
                    match (inst.op, call_data.map(|c| &c.target)) {
                        (Opcode::Call, Some(CallTarget::Direct(callee))) => {
                            let csum = summaries.get(callee);
                            for (arg_idx, &arg_raw) in ops.iter().enumerate() {
                                if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                    != Some(&true)
                                {
                                    capture_value(
                                        &mut out.nocapture_params,
                                        &mut out.param_write_end,
                                        ValueId::new(arg_raw),
                                    );
                                }
                            }
                        }
                        (Opcode::Invoke, Some(CallTarget::Direct(callee))) => {
                            let csum = summaries.get(callee);
                            for (arg_idx, &arg_raw) in ops.iter().skip(2).enumerate() {
                                if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                    != Some(&true)
                                {
                                    capture_value(
                                        &mut out.nocapture_params,
                                        &mut out.param_write_end,
                                        ValueId::new(arg_raw),
                                    );
                                }
                            }
                        }
                        (Opcode::Invoke, _) => {
                            for &arg_raw in ops.iter().skip(2) {
                                capture_value(
                                    &mut out.nocapture_params,
                                    &mut out.param_write_end,
                                    ValueId::new(arg_raw),
                                );
                            }
                        }
                        _ => {
                            for &arg_raw in ops {
                                capture_value(
                                    &mut out.nocapture_params,
                                    &mut out.param_write_end,
                                    ValueId::new(arg_raw),
                                );
                            }
                        }
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match *op {
                                AsmOperandKind::In { value, .. }
                                | AsmOperandKind::InOut {
                                    in_value: value, ..
                                }
                                | AsmOperandKind::InLateOut {
                                    in_value: value, ..
                                } => {
                                    capture_value(
                                        &mut out.nocapture_params,
                                        &mut out.param_write_end,
                                        value,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {
                    for &raw in ops {
                        capture_value(
                            &mut out.nocapture_params,
                            &mut out.param_write_end,
                            ValueId::new(raw),
                        );
                    }
                }
            }

            // 3. Update bounded per-parameter write ranges (`param_write_end`).
            match inst.op {
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    if let (Some(&ptr_raw), Some(&val_raw)) = (ops.first(), ops.get(1)) {
                        let sz = func
                            .value_type(ValueId::new(val_raw))
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map(u64::from);
                        record_param_write(&mut out.param_write_end, ValueId::new(ptr_raw), sz);
                    }
                }
                Opcode::AtomicCmpXchg => {
                    if let (Some(&ptr_raw), Some(&des_raw)) = (ops.first(), ops.get(2)) {
                        let sz = func
                            .value_type(ValueId::new(des_raw))
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map(u64::from);
                        record_param_write(&mut out.param_write_end, ValueId::new(ptr_raw), sz);
                    }
                }
                Opcode::VecMaskedStore => {
                    if let (Some(&ptr_raw), Some(&val_raw)) = (ops.first(), ops.get(2)) {
                        let sz = func
                            .value_type(ValueId::new(val_raw))
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map(u64::from);
                        record_param_write(&mut out.param_write_end, ValueId::new(ptr_raw), sz);
                    }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    if let Some(&dst_raw) = ops.first() {
                        let sz = ops
                            .get(2)
                            .and_then(|&w| const_int_bits(func, ValueId::new(w)))
                            .and_then(|(c, _)| u64::try_from(c).ok());
                        record_param_write(&mut out.param_write_end, ValueId::new(dst_raw), sz);
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                    let call_data = func.aux_calls.get(inst.aux as usize);
                    let args = if inst.op == Opcode::Invoke {
                        ops.get(2..).unwrap_or(&[])
                    } else {
                        ops
                    };
                    match call_data.map(|c| &c.target) {
                        Some(CallTarget::Direct(callee)) => {
                            let csum = summaries.get(callee);
                            for (arg_idx, &arg_raw) in args.iter().enumerate() {
                                let arg_v = ValueId::new(arg_raw);
                                if let Some(sum) = csum {
                                    if sum.readonly {
                                        continue;
                                    }
                                    match sum.param_write_end.get(arg_idx).copied().flatten() {
                                        Some(0) => {}
                                        Some(c_end) => {
                                            record_param_write(
                                                &mut out.param_write_end,
                                                arg_v,
                                                Some(c_end),
                                            );
                                        }
                                        None => {
                                            record_param_write(
                                                &mut out.param_write_end,
                                                arg_v,
                                                None,
                                            );
                                        }
                                    }
                                } else {
                                    record_param_write(&mut out.param_write_end, arg_v, None);
                                }
                            }
                        }
                        _ => {
                            for &arg_raw in args {
                                record_param_write(
                                    &mut out.param_write_end,
                                    ValueId::new(arg_raw),
                                    None,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !out.readonly {
        out.readnone = false;
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        AtomicOrder, DataSection, ModuleBuilder, Signature, TypeId, ValueFlags, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    use super::*;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    #[test]
    fn escape_alias_and_effects_interprocedural() {
        let mut mb = ModuleBuilder::new(test_target());
        let g1 = mb.add_data("g1", 8, DataSection::Data, vec![0; 16]);
        let g2 = mb.add_data("g2", 8, DataSection::Data, vec![0; 16]);

        // Pure leaf: `fn pure_add(x: i64, y: i64) -> i64`
        let pure_fn = mb.declare_function(
            "pure_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(pure_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.param(0);
            let y = fb.param(1);
            let s = fb.add(x, y);
            fb.ret(&[s]);
            fb.finish();
        }

        // Readonly nocapture helper: `fn read_ptr(p: ptr) -> i64`
        let read_fn = mb.declare_function(
            "read_ptr",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(read_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        // Capturing helper: `fn capture_ptr(p: ptr) -> ptr`
        let cap_fn = mb.declare_function(
            "capture_ptr",
            vec![TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cap_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            fb.ret(&[p]);
            fb.finish();
        }

        // External unknown function.
        let ext_fn = mb.declare_extern(
            "unknown_ext",
            Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], CallingConv::SysV64),
        );

        // Main caller exercising escape kinds, alias cases, and effect classification.
        let caller = mb.declare_function(
            "caller",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (
            p_noalias,
            p_plain,
            s0_ptr,
            s0_off4,
            s1_ptr,
            s2_ptr,
            g1_ptr,
            g2_ptr,
            ext_ptr,
            stride_a,
            stride_b,
        );
        let (s0, s1, s2);
        {
            let mut fb = mb.build_function(caller);
            p_noalias = fb.param(0);
            p_plain = fb.param(1);
            let idx = fb.param(2);
            fb.add_value_flags(p_noalias, ValueFlags::NO_ALIAS);

            s0 = fb.create_slot(16, 8);
            s1 = fb.create_slot(16, 8);
            s2 = fb.create_slot(16, 8);

            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let zero = fb.const_int(TypeId::I64, 0);

            s0_ptr = fb.addr_of_slot(s0);
            s0_off4 = fb.ptr_offset(s0_ptr, c4);
            s1_ptr = fb.addr_of_slot(s1);
            s2_ptr = fb.addr_of_slot(s2);
            g1_ptr = fb.addr_of_data(g1);
            g2_ptr = fb.addr_of_data(g2);

            // s0: only local store/load => NoEscape
            fb.store(s0_ptr, zero, 8);
            let v0 = fb.load(s0_ptr, TypeId::I64, 8);

            // s1: passed only to nocapture `read_ptr` => ArgEscape
            let v1 = fb.call(read_fn, &[s1_ptr], TypeId::I64, None, None).unwrap();

            // s2: passed to capturing `capture_ptr` => GlobalEscape
            let _cap = fb.call(cap_fn, &[s2_ptr], TypeId::PTR, None, None).unwrap();

            // Opaque pointer returned by external call
            ext_ptr = fb
                .call(ext_fn, &[p_plain], TypeId::PTR, None, None)
                .unwrap();

            // Modular stride pointers: `p_plain + 8*idx + 0` vs `p_plain + 8*idx + 4`
            let scaled = fb.mul(idx, c8);
            stride_a = fb.ptr_offset(p_plain, scaled);
            stride_b = fb.ptr_offset(stride_a, c4);

            // Atomic load for effect check
            let _at = fb.atomic_load(g1_ptr, TypeId::I64, 8, AtomicOrder::Acquire);

            let sum = fb
                .call(pure_fn, &[v0, v1], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[sum]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();

        let cg = CallGraph::compute(&module);
        let effects = compute_module_effects(&module, &cg);

        assert_eq!(
            effects[&pure_fn],
            FnEffectSummary {
                readnone: true,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![true, true],
                param_write_end: vec![Some(0), Some(0)],
                alloc_kind: None,
            }
        );
        assert_eq!(
            effects[&read_fn],
            FnEffectSummary {
                readnone: false,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![true],
                param_write_end: vec![Some(0)],
                alloc_kind: None,
            }
        );
        assert_eq!(
            effects[&cap_fn],
            FnEffectSummary {
                readnone: true,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![false],
                param_write_end: vec![None],
                alloc_kind: None,
            }
        );

        let caller_fn = module.defined_func(caller).unwrap();
        let escapes = compute_escape_map(caller_fn, Some(&effects));
        assert_eq!(escapes[s0.index()], EscapeKind::NoEscape);
        assert_eq!(escapes[s1.index()], EscapeKind::ArgEscape);
        assert_eq!(escapes[s2.index()], EscapeKind::GlobalEscape);

        // Alias checks.
        assert_eq!(
            alias(caller_fn, &escapes, s0_ptr, 8, s0_ptr, 8),
            AliasResult::MustAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, s0_ptr, 4, s0_off4, 4),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, s0_ptr, 8, s0_off4, 4),
            AliasResult::MayAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, s0_ptr, 8, s1_ptr, 8),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, s0_ptr, 8, ext_ptr, 8),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, s2_ptr, 8, ext_ptr, 8),
            AliasResult::MayAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, p_noalias, 8, p_plain, 8),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, g1_ptr, 8, g2_ptr, 8),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias(caller_fn, &escapes, stride_a, 4, stride_b, 4),
            AliasResult::NoAlias
        );

        // Instruction effect checks.
        let mut saw_pure_call = false;
        let mut saw_readonly_call = false;
        let mut saw_atomic = false;
        let mut saw_diverges = false;
        for inst_id in caller_fn.block_insts(BlockId::new(0)) {
            let inst = caller_fn.insts[inst_id.index()];
            let eff = classify_inst_effect(caller_fn, &inst, Some(&effects));
            if inst.op == Opcode::AtomicLoad {
                assert_eq!(eff, EffectKind::AtomicSync);
                saw_atomic = true;
            }
            if inst.op == Opcode::Call {
                match eff {
                    EffectKind::Pure => saw_pure_call = true,
                    EffectKind::ReadOnly => saw_readonly_call = true,
                    EffectKind::Diverges => saw_diverges = true,
                    _ => {}
                }
            }
        }
        assert!(saw_pure_call && saw_readonly_call && saw_atomic && saw_diverges);
    }

    #[test]
    fn allocator_symbol_effects_and_heap_alloc_noalias() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let alloc_fn = mb.declare_extern(
            "_RNvCsc4aNUjb6LIV_7___rustc12___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
        );
        let dealloc_fn = mb.declare_extern(
            "_RNvCsc4aNUjb6LIV_7___rustc14___rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::Rust,
            ),
        );
        let shim_fn = mb.declare_extern(
            "_RNvCsc4aNUjb6LIV_7___rustc35___rust_no_alloc_shim_is_unstable_v2",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        let caller = mb.declare_function(
            "alloc_caller",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p1, p2, s_ptr, p_in);
        {
            let mut fb = mb.build_function(caller);
            p_in = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            s_ptr = fb.addr_of_slot(slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.call(shim_fn, &[], TypeId::VOID, None, None);
            p1 = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
            p2 = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
            fb.call(dealloc_fn, &[p1, c8, c8], TypeId::VOID, None, None);
            fb.call(dealloc_fn, &[p2, c8, c8], TypeId::VOID, None, None);
            fb.ret(&[c8]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cg = CallGraph::compute(&module);
        let effects = compute_module_effects(&module, &cg);

        assert_eq!(effects[&shim_fn].alloc_kind, Some(AllocatorKind::NoAllocShimMarker));
        assert!(effects[&shim_fn].readnone && effects[&shim_fn].nounwind && effects[&shim_fn].willreturn);
        assert_eq!(effects[&alloc_fn].alloc_kind, Some(AllocatorKind::Alloc));
        assert!(effects[&alloc_fn].nounwind && !effects[&alloc_fn].willreturn && !effects[&alloc_fn].readonly);
        assert_eq!(effects[&dealloc_fn].alloc_kind, Some(AllocatorKind::Dealloc));
        assert!(effects[&dealloc_fn].nounwind);
        assert_eq!(effects[&dealloc_fn].nocapture_params, vec![true, false, false]);

        let func = module.defined_func(caller).unwrap();
        let escapes = compute_escape_map(func, Some(&effects));
        assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, p2, 8), AliasResult::NoAlias);
        assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, s_ptr, 8), AliasResult::NoAlias);
        assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, p_in, 8), AliasResult::NoAlias);
    }

    #[test]
    fn classify_rdl_default_allocator_symbols() {
        assert_eq!(classify_allocator_symbol("__rdl_alloc"), Some(AllocatorKind::Alloc));
        assert_eq!(classify_allocator_symbol("___rdl_alloc"), Some(AllocatorKind::Alloc));
        assert_eq!(
            classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc11___rdl_alloc"),
            Some(AllocatorKind::Alloc)
        );
        assert_eq!(
            classify_allocator_symbol("__RNvCsc4aNUjb6LIV_7___rustc11___rdl_alloc"),
            Some(AllocatorKind::Alloc)
        );

        assert_eq!(
            classify_allocator_symbol("__rdl_alloc_zeroed"),
            Some(AllocatorKind::AllocZeroed)
        );
        assert_eq!(
            classify_allocator_symbol("___rdl_alloc_zeroed"),
            Some(AllocatorKind::AllocZeroed)
        );
        assert_eq!(
            classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc18___rdl_alloc_zeroed"),
            Some(AllocatorKind::AllocZeroed)
        );

        assert_eq!(classify_allocator_symbol("__rdl_realloc"), Some(AllocatorKind::Realloc));
        assert_eq!(classify_allocator_symbol("___rdl_realloc"), Some(AllocatorKind::Realloc));
        assert_eq!(
            classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc13___rdl_realloc"),
            Some(AllocatorKind::Realloc)
        );

        assert_eq!(classify_allocator_symbol("__rdl_dealloc"), Some(AllocatorKind::Dealloc));
        assert_eq!(classify_allocator_symbol("___rdl_dealloc"), Some(AllocatorKind::Dealloc));
        assert_eq!(
            classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc13___rdl_dealloc"),
            Some(AllocatorKind::Dealloc)
        );

        // OOM handlers and high-level `Global as Allocator` methods have different ABIs/contracts
        // and must NOT be classified as raw `AllocatorKind` hooks.
        assert_eq!(classify_allocator_symbol("__rdl_oom"), None);
        assert_eq!(classify_allocator_symbol("___rdl_oom"), None);
        assert_eq!(
            classify_allocator_symbol(
                "_RNvXs1_NtCs0Y9qVIp3Wl0_5alloc5allocNtB5_6GlobalNtNtCsjccnkZYuDsx_4core5alloc9Allocator4grow"
            ),
            None
        );
    }

    #[test]
    fn decompose_offset_diamond_dag_respects_node_budget_soundly() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "diamond_dag",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p1, p2);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let mut cur = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            // Depth-20 diamond DAG: without a visited-node budget, decomposing `cur`
            // would visit 2^20 > 1M nodes!
            for _ in 0..20 {
                cur = fb.binop(Opcode::Add, InstFlags::NSW, cur, cur);
            }
            p1 = fb.ptr_offset(base, cur);
            let c8 = fb.const_int(TypeId::I64, 8);
            let off2 = fb.binop(Opcode::Add, InstFlags::NSW, cur, c8);
            p2 = fb.ptr_offset(base, off2);
            let v = fb.load(p1, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let func = module.defined_func(fid).unwrap();
        let d1 = decompose_ptr(func, Some(&module), p1);
        assert!(!d1.exact_terms, "diamond DAG must bail out cleanly on node budget");
        let escapes = compute_escape_map(func, None);
        // Conservative sound fallback when budget is exhausted.
        assert_eq!(
            alias_with_module(func, Some(&module), &escapes, p1, 8, p2, 8),
            AliasResult::MayAlias
        );
    }

    #[test]
    fn param_flow_bitmask_and_non_recursive_single_pass_effects() {
        let mut mb = ModuleBuilder::new(test_target());
        // Leaf with 0 PTR params (tests ParamFlow::Empty fast path + non-recursive singleton SCC).
        let pure_leaf = mb.declare_function(
            "pure_leaf",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(pure_leaf);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sum = fb.add(a, b);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Non-recursive function with 2 PTR params: p0 is written at [0, 8) (nocapture),
        // p1 is returned (captured).
        let writer = mb.declare_function(
            "writer",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(writer);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let cond = fb.param(2);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let p0_off = fb.ptr_offset(p0, c0);
            let v42 = fb.const_int(TypeId::I64, 42);
            fb.store(p0_off, v42, 8);
            fb.branch(cond, bb1, bb2);

            fb.switch_to_block(bb1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let _ = fb.call(pure_leaf, &[v42, c1], TypeId::I64, None, None);
            fb.ret(&[p1]);

            fb.switch_to_block(bb2);
            fb.ret(&[p1]);
            fb.finish();
        }

        // Function with 70 parameters (> 64) to exercise ParamFlow::Large fallback.
        let mut big_params = vec![TypeId::I64; 68];
        big_params.push(TypeId::PTR); // index 68 (nocapture, written [0, 8))
        big_params.push(TypeId::PTR); // index 69 (captured via return)
        let big_fn = mb.declare_function("big_params_fn", big_params, vec![TypeId::PTR], CallingConv::Rust);
        {
            let mut fb = mb.build_function(big_fn);
            let p68 = fb.param(68);
            let p69 = fb.param(69);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.const_int(TypeId::I64, 7);
            fb.store(p68, v, 8);
            fb.ret(&[p69]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cg = CallGraph::compute(&module);
        let effects = compute_module_effects(&module, &cg);

        let leaf_s = &effects[&pure_leaf];
        assert!(leaf_s.readnone && leaf_s.readonly && leaf_s.nounwind && leaf_s.willreturn);

        let writer_s = &effects[&writer];
        assert!(!writer_s.readnone && !writer_s.readonly && writer_s.nounwind && writer_s.willreturn);
        assert_eq!(writer_s.nocapture_params, vec![true, false, true]);
        assert_eq!(writer_s.param_write_end, vec![Some(8), None, Some(0)]);

        let big_s = &effects[&big_fn];
        assert!(big_s.nocapture_params[68]);
        assert!(!big_s.nocapture_params[69]);
        assert_eq!(big_s.param_write_end[68], Some(8));
        assert_eq!(big_s.param_write_end[69], None);
    }

    #[test]
    fn noalias_param_vs_load_respects_capture_and_store_soundness() {
        let mut mb = ModuleBuilder::new(test_target());
        let nocap_helper = mb.declare_function(
            "nocap_reader",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(nocap_helper);
            let p = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        // Case 1: unescaped NO_ALIAS param vs Load -> NoAlias (even when passed to nocap_helper
        // with effects, and without any calls even without effects).
        let f_clean = mb.declare_function(
            "clean_noalias_load",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (clean_p, clean_loaded, clean_sel);
        {
            let mut fb = mb.build_function(f_clean);
            clean_p = fb.param(0);
            let other = fb.param(1);
            fb.add_value_flags(clean_p, ValueFlags::NO_ALIAS);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            clean_loaded = fb.load(clean_p, TypeId::PTR, 8);
            let c1 = fb.const_int(TypeId::I1, 1);
            clean_sel = fb.select(c1, clean_p, other);
            let v = fb.load(clean_loaded, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        // Case 2: NO_ALIAS param stored into local slot -> Load may alias param!
        let f_stored = mb.declare_function(
            "stored_noalias_load",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (stored_p, stored_loaded);
        {
            let mut fb = mb.build_function(f_stored);
            stored_p = fb.param(0);
            fb.add_value_flags(stored_p, ValueFlags::NO_ALIAS);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(slot);
            fb.store(sp, stored_p, 8);
            stored_loaded = fb.load(sp, TypeId::PTR, 8);
            let v = fb.load(stored_loaded, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        // Case 3: NO_ALIAS param passed to nocapture helper -> safe with effects, conservative without.
        let f_call = mb.declare_function(
            "nocap_call_noalias_load",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (call_p, call_loaded);
        {
            let mut fb = mb.build_function(f_call);
            call_p = fb.param(0);
            fb.add_value_flags(call_p, ValueFlags::NO_ALIAS);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let _ = fb.call(nocap_helper, &[call_p], TypeId::I64, None, None);
            call_loaded = fb.load(call_p, TypeId::PTR, 8);
            let v = fb.load(call_loaded, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cg = CallGraph::compute(&module);
        let effects = compute_module_effects(&module, &cg);

        let fc = module.defined_func(f_clean).unwrap();
        let esc_c = compute_escape_map(fc, Some(&effects));
        assert_eq!(alias(fc, &esc_c, clean_p, 8, clean_loaded, 8), AliasResult::NoAlias);
        assert_eq!(alias(fc, &esc_c, clean_loaded, 8, clean_p, 8), AliasResult::NoAlias);
        assert_eq!(alias(fc, &esc_c, clean_p, 8, clean_sel, 8), AliasResult::MayAlias);

        let fs = module.defined_func(f_stored).unwrap();
        let esc_s = compute_escape_map(fs, Some(&effects));
        assert_eq!(alias(fs, &esc_s, stored_p, 8, stored_loaded, 8), AliasResult::MayAlias);

        let fk = module.defined_func(f_call).unwrap();
        let esc_k = compute_escape_map(fk, Some(&effects));
        assert_eq!(alias(fk, &esc_k, call_p, 8, call_loaded, 8), AliasResult::MayAlias);
        let ps_k = compute_noalias_param_safe(fk, Some(&effects));
        assert_eq!(
            alias_with_module_and_param_safe(fk, Some(&module), &esc_k, &ps_k, call_p, 8, call_loaded, 8),
            AliasResult::NoAlias
        );
    }

    #[test]
    fn decompose_offset_64bit_wrapping_is_exact_mod_2_64() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "wrap64_offset_alias",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p_x, p_wrap_zero, p_x_plus_1, p_scaled_0, p_scaled_1);
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let x = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let half = fb.const_int(TypeId::I64, 1u128 << 63);
            let t1 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, x, half);
            let t2 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, t1, half);
            p_x = fb.ptr_offset(base, x);
            p_wrap_zero = fb.ptr_offset(base, t2);

            let one = fb.const_int(TypeId::I64, 1);
            let three = fb.const_int(TypeId::I64, 3);
            let x_plus_1 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, x, one);
            p_x_plus_1 = fb.ptr_offset(base, x_plus_1);
            let off0 = fb.binop(wz_ir::Opcode::Shl, InstFlags::NONE, x, three);
            let off1 = fb.binop(wz_ir::Opcode::Shl, InstFlags::NONE, x_plus_1, three);
            p_scaled_0 = fb.ptr_offset(base, off0);
            p_scaled_1 = fb.ptr_offset(base, off1);

            let v = fb.load(p_x, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let func = module.defined_func(fid).unwrap();
        let escapes = compute_escape_map(func, None);

        // `(x + (1<<63)) + (1<<63)` wraps cleanly to `x` mod 2^64 => MustAlias (never NoAlias!).
        assert_eq!(alias(func, &escapes, p_x, 8, p_wrap_zero, 8), AliasResult::MustAlias);
        // `base + x` vs `base + (x + 1)` with size 1 => NoAlias; with size 2 => MayAlias.
        assert_eq!(alias(func, &escapes, p_x, 1, p_x_plus_1, 1), AliasResult::NoAlias);
        assert_eq!(alias(func, &escapes, p_x, 2, p_x_plus_1, 1), AliasResult::MayAlias);
        // `base + (x << 3)` vs `base + ((x + 1) << 3)` (Rust slice indexing without NSW) => NoAlias.
        assert_eq!(alias(func, &escapes, p_scaled_0, 8, p_scaled_1, 8), AliasResult::NoAlias);
    }

    #[test]
    fn readonly_c_libcall_effect_summaries() {
        let mut mb = ModuleBuilder::new(test_target());
        let memcmp_fn = mb.declare_extern(
            "_memcmp",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let strlen_fn = mb.declare_extern(
            "strlen",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
        );
        let memchr_fn = mb.declare_extern(
            "memchr",
            Signature::new(
                vec![TypeId::PTR, TypeId::I32, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let unknown_fn = mb.declare_extern(
            "custom_ext",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
        );

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cg = CallGraph::compute(&module);
        let effects = compute_module_effects(&module, &cg);

        assert_eq!(
            effects[&memcmp_fn],
            FnEffectSummary {
                readnone: false,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![true, true, true],
                param_write_end: vec![Some(0), Some(0), Some(0)],
                alloc_kind: None,
            }
        );
        assert_eq!(
            effects[&strlen_fn],
            FnEffectSummary {
                readnone: false,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![true],
                param_write_end: vec![Some(0)],
                alloc_kind: None,
            }
        );
        // `memchr` returns a pointer derived from arg 0, so arg 0 must remain captured while
        // the call is still summarized as `readonly + nounwind + willreturn`.
        assert_eq!(
            effects[&memchr_fn],
            FnEffectSummary {
                readnone: false,
                readonly: true,
                nounwind: true,
                willreturn: true,
                nocapture_params: vec![false, true, true],
                param_write_end: vec![None, Some(0), Some(0)],
                alloc_kind: None,
            }
        );
        assert!(!effects[&unknown_fn].readonly);
        assert!(!effects[&unknown_fn].nounwind);
        assert!(!effects[&unknown_fn].willreturn);
    }

    #[test]
    fn extern_nounwind_propagates_transitively_and_ignores_interposable_externs() {
        let mut mb = ModuleBuilder::new(test_target());
        let void_sig = Signature::new(vec![], vec![], CallingConv::C);
        let ext_nw = mb.declare_extern("cross_part_nw", void_sig.clone());
        let ext_weak = mb.declare_extern("cross_part_weak", void_sig.clone());
        let ext_linkonce = mb.declare_extern("cross_part_linkonce_any", void_sig.clone());
        let ext_common = mb.declare_extern("cross_part_common", void_sig.clone());
        let ext_absent = mb.declare_extern("cross_part_absent", void_sig);

        let caller_nw = mb.declare_function("caller_nw", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_nw);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(ext_nw, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let caller_top = mb.declare_function("caller_top", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_top);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(caller_nw, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let caller_weak = mb.declare_function("caller_weak", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_weak);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(ext_weak, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        for ext in &mut module.extern_funcs {
            if ext.id == ext_weak {
                ext.linkage = wz_ir::Linkage::WeakAny;
            } else if ext.id == ext_linkonce {
                ext.linkage = wz_ir::Linkage::LinkOnceAny;
            } else if ext.id == ext_common {
                ext.linkage = wz_ir::Linkage::Common;
            }
        }
        verify_module(&module).unwrap();

        let cg = CallGraph::compute(&module);
        let mut ext_set: FxHashSet<String> = FxHashSet::default();
        for name in [
            "cross_part_nw",
            "cross_part_weak",
            "cross_part_linkonce_any",
            "cross_part_common",
        ] {
            ext_set.insert(name.to_owned());
        }
        let effects = compute_module_effects_with_extern_nounwind(&module, &cg, Some(&ext_set));
        assert!(effects[&ext_nw].nounwind);
        assert!(effects[&caller_nw].nounwind);
        assert!(effects[&caller_top].nounwind);
        assert!(!effects[&ext_weak].nounwind);
        assert!(!effects[&ext_linkonce].nounwind);
        assert!(!effects[&ext_common].nounwind);
        assert!(!effects[&ext_absent].nounwind);
        assert!(!effects[&caller_weak].nounwind);

        let effects_none = compute_module_effects(&module, &cg);
        assert!(!effects_none[&ext_nw].nounwind);
        assert!(!effects_none[&caller_nw].nounwind);
    }

    #[test]
    fn guarded_range_alias_disambiguates_movelist_and_rejects_overlap_wrap_and_signed_i32() {
        use wz_ir::{ICmpPred, ModuleBuilder};
        use wz_target::{CallingConv, TargetSpec};

        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "test_guarded_alias",
            vec![TypeId::PTR, TypeId::I64, TypeId::I32, TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (
            bb_ult_256,
            bb_ule_body,
            bb_wrap_body,
            bb_sneg_body,
            bb_signed_pos,
            bb_low_disjoint,
            p_len,
            p_arr_ult,
            p_arr_ule,
            p_arr_wrap,
            p_arr_i32_neg,
            p_arr_i32_pos,
            p_arr_mask,
            p_arr_zext_u8,
            p_arr_ctz,
            p_arr_low,
            p_base0,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let bb_case_ult = fb.create_block();
            bb_ult_256 = fb.create_block();
            let bb_case_ule = fb.create_block();
            bb_ule_body = fb.create_block();
            let bb_case_wrap = fb.create_block();
            bb_wrap_body = fb.create_block();
            let bb_case_sneg = fb.create_block();
            bb_sneg_body = fb.create_block();
            let bb_case_spos = fb.create_block();
            let bb_spos_mid = fb.create_block();
            bb_signed_pos = fb.create_block();
            let bb_case_low = fb.create_block();
            let bb_low_mid = fb.create_block();
            bb_low_disjoint = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.param(0);
            let idx64 = fb.param(1);
            let idx32 = fb.param(2);
            let idx8 = fb.param(3);
            let sel = fb.param(4);

            let c512 = fb.const_int(TypeId::I64, 512);
            let c256 = fb.const_int(TypeId::I64, 256);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c256_32 = fb.const_int(TypeId::I32, 256);
            let c0_32 = fb.const_int(TypeId::I32, 0);
            p_len = fb.ptr_offset(base, c512);
            p_base0 = fb.ptr_offset(base, c0);

            // Intrinsic bounds: `and(idx64, 63)` -> `[0, 63]` -> `[0, 128)` disjoint from `512`.
            let c63 = fb.const_int(TypeId::I64, 63);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, idx64, c63);
            let masked_off = fb.binop(Opcode::Shl, InstFlags::NONE, masked, c1);
            p_arr_mask = fb.ptr_offset(base, masked_off);

            // Intrinsic bounds: `zext(i8 -> i64)` -> `[0, 255]` -> `idx*2` in `[0, 512)` disjoint from `512`.
            let z8 = fb.cast(Opcode::ZExt, idx8, TypeId::I64);
            let z8_off = fb.binop(Opcode::Shl, InstFlags::NONE, z8, c1);
            p_arr_zext_u8 = fb.ptr_offset(base, z8_off);

            // Intrinsic bounds: `ctz(i64)` -> `[0, 64]` -> `ctz*2` in `[0, 130)` disjoint from `512`.
            let ctz_v = fb.unop(Opcode::Ctz, InstFlags::NONE, idx64);
            let ctz_off = fb.binop(Opcode::Shl, InstFlags::NONE, ctz_v, c1);
            p_arr_ctz = fb.ptr_offset(base, ctz_off);

            fb.switch(
                sel,
                bb_exit,
                vec![
                    (0, bb_case_ult),
                    (1, bb_case_ule),
                    (2, bb_case_wrap),
                    (3, bb_case_sneg),
                    (4, bb_case_spos),
                    (5, bb_case_low),
                ],
            );

            // Case 0: `idx64 < 256` -> `idx64 * 2 + 2 <= 512` -> NoAlias with `base + 512`.
            fb.switch_to_block(bb_case_ult);
            let cond_ult = fb.icmp(ICmpPred::Ult, idx64, c256);
            fb.branch(cond_ult, bb_ult_256, bb_exit);
            fb.switch_to_block(bb_ult_256);
            let off_ult = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
            p_arr_ult = fb.ptr_offset(base, off_ult);
            fb.jump(bb_exit);

            // Case 1 (Negative): `idx64 <= 256` -> `256 * 2 = 512` overlaps `base + 512`.
            fb.switch_to_block(bb_case_ule);
            let cond_ule = fb.icmp(ICmpPred::Ule, idx64, c256);
            fb.branch(cond_ule, bb_ule_body, bb_exit);
            fb.switch_to_block(bb_ule_body);
            let off_ule = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
            p_arr_ule = fb.ptr_offset(base, off_ule);
            fb.jump(bb_exit);

            // Case 2 (Negative): 64-bit wraparound (`idx64 < (1 << 63) + 1`, stride 2 -> wraps past 2^64).
            fb.switch_to_block(bb_case_wrap);
            let wrap_lim = fb.const_int(TypeId::I64, (1u128 << 63) + 1);
            let cond_wrap = fb.icmp(ICmpPred::Ult, idx64, wrap_lim);
            fb.branch(cond_wrap, bb_wrap_body, bb_exit);
            fb.switch_to_block(bb_wrap_body);
            let off_wrap = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
            p_arr_wrap = fb.ptr_offset(base, off_wrap);
            fb.jump(bb_exit);

            // Case 3 (Negative): signed `i32` with `slt idx32, 256` only (can be negative `-1`!).
            fb.switch_to_block(bb_case_sneg);
            let cond_slt = fb.icmp(ICmpPred::Slt, idx32, c256_32);
            fb.branch(cond_slt, bb_sneg_body, bb_exit);
            fb.switch_to_block(bb_sneg_body);
            p_arr_i32_neg = fb.ptr_offset(base, idx32);
            fb.jump(bb_exit);

            // Case 4 (Positive): signed `i32` with `sge idx32, 0` AND `slt idx32, 256` -> `[0, 255]`.
            fb.switch_to_block(bb_case_spos);
            let cond_sge0 = fb.icmp(ICmpPred::Sge, idx32, c0_32);
            fb.branch(cond_sge0, bb_spos_mid, bb_exit);
            fb.switch_to_block(bb_spos_mid);
            let cond_slt2 = fb.icmp(ICmpPred::Slt, idx32, c256_32);
            fb.branch(cond_slt2, bb_signed_pos, bb_exit);
            fb.switch_to_block(bb_signed_pos);
            p_arr_i32_pos = fb.ptr_offset(base, idx32);
            fb.jump(bb_exit);

            // Case 5 (Positive): lower-bound disjointness (`260 <= idx64 < 512`, `idx64*2 >= 520 >= 512`).
            fb.switch_to_block(bb_case_low);
            let c260 = fb.const_int(TypeId::I64, 260);
            let cond_uge260 = fb.icmp(ICmpPred::Uge, idx64, c260);
            fb.branch(cond_uge260, bb_low_mid, bb_exit);
            fb.switch_to_block(bb_low_mid);
            let cond_ult512 = fb.icmp(ICmpPred::Ult, idx64, c512);
            fb.branch(cond_ult512, bb_low_disjoint, bb_exit);
            fb.switch_to_block(bb_low_disjoint);
            let off_low = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
            p_arr_low = fb.ptr_offset(base, off_low);
            fb.jump(bb_exit);

            fb.switch_to_block(bb_exit);
            fb.ret(&[c0]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let func = &module.functions[0];
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let escapes = compute_escape_map(func, None);

        // 1. `idx64 < 256` -> `base + idx64*2` (size 2) vs `base + 512` (size 8) => NoAlias.
        let b_ult = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_ult_256);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_ult), p_len, 8, p_arr_ult, 2),
            AliasResult::NoAlias
        );
        // Without bounds, it remains MayAlias (wrapping PtrOffset).
        assert_eq!(
            alias(func, &escapes, p_len, 8, p_arr_ult, 2),
            AliasResult::MayAlias
        );

        // 2. Intrinsic bounds (entry block, empty dominating guard map): And/ZExt/Ctz => NoAlias.
        let empty = KnownUnsignedBounds::default();
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_mask, 2),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_zext_u8, 2),
            AliasResult::NoAlias
        );
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_ctz, 2),
            AliasResult::NoAlias
        );

        // 3. Negative: `idx64 <= 256` overlaps `base + 512` => MayAlias.
        let b_ule = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_ule_body);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_ule), p_len, 8, p_arr_ule, 2),
            AliasResult::MayAlias
        );

        // 4. Negative: 64-bit wraparound overflow (`idx64 < 2^63 + 1`, stride 2) => MayAlias.
        let b_wrap = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_wrap_body);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_wrap), p_len, 8, p_arr_wrap, 2),
            AliasResult::MayAlias
        );

        // 5. Negative: signed `i32` with only `slt 256` (could be negative!) => MayAlias.
        let b_sneg = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_sneg_body);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_sneg), p_len, 8, p_arr_i32_neg, 2),
            AliasResult::MayAlias
        );

        // 6. Positive: signed `i32` with `sge 0` AND `slt 256` => `[0, 255]` => NoAlias with `512`.
        let b_spos = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_signed_pos);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_spos), p_len, 8, p_arr_i32_pos, 2),
            AliasResult::NoAlias
        );

        // 7. Positive: lower-bound disjointness (`260 <= idx64 < 512`, `idx64*2 >= 520` vs `[0, 512)`).
        let b_low = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_low_disjoint);
        assert_eq!(
            alias_with_bounds(func, Some(&module), &escapes, Some(&b_low), p_base0, 512, p_arr_low, 2),
            AliasResult::NoAlias
        );
    }
}
