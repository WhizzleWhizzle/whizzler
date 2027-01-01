//! Affine-Sum Copy Narrowing (`06-wz-opt.md` §5.7).
//!
//! Narrows wide non-volatile `Memcpy(dst, src, const_len, align)` instructions
//! and single-use wide `Load` + `Store` aggregate copies into at most `4`
//! aligned typed scalar/vector `Load` + `Store` pairs covering ONLY the
//! provably live destination byte intervals:
//!
//! - **Case 1 (Dead Padding / Partial Read Narrowing)**: On non-escaping local
//!   stack-slot destinations (`NoEscape`), intersects the copied destination
//!   range with exact live/read byte intervals prior to `LifetimeEnd` / return /
//!   function-wide slot reads, dropping dead padding and unread fields.
//! - **Case 2 (Overwritten Prefix/Suffix Sub-Range Narrowing)**: Tracks
//!   subsequent non-volatile stores/memsets/memcpys in the block that overwrite
//!   sub-ranges of the copied destination via exact affine pointer differences
//!   with no intervening aliasing read/call/barrier.
//! - **Safety Invariants**:
//!   - NEVER drops or narrows `VOLATILE` or atomic operations.
//!   - Proves `NoAlias` against intervening writes between source read and
//!     destination write for wide `Load` + `Store` pairs.
//!   - Preserves exact alignment via `Align::min(ptr_align, Align::from_offset(sub_off))`.
//!   - Rejects any narrowing requiring more than `4` typed `Load` + `Store` pairs.

use wz_ir::{
    Align, BlockId, DataId, DataSection, FuncId, Function, Inst, InstFlags, InstId, Linkage,
    Module, Opcode, OptLevel, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{
    AliasResult, CfgInfo, EffectKind, EscapeKind, alias, classify_inst_effect, compute_escape_map,
};
use crate::passes::util::{
    const_int_of, insert_const_int_before, sign_extend_bits, unlink_inst_clean, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Strict maximum number of typed `(Load, Store)` pairs emitted per narrowed copy.
const MAX_NARROWED_OPS: usize = 4;

/// Maximum constant copy byte length considered for narrowing.
const MAX_COPY_LEN: u64 = 65_536;

/// Affine-Sum Copy Narrowing pass (`06-wz-opt.md` §5.7).
#[derive(Copy, Clone, Debug, Default)]
pub struct NarrowCopiesPass;

impl FunctionPass for NarrowCopiesPass {
    fn name(&self) -> &'static str {
        "narrow-copies"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level == OptLevel::None || func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast zero-allocation pre-scan: narrow-copies only shrinks a non-volatile Memcpy
        // (const len 1..=65536) or non-volatile Store of a same-block non-volatile Load (>= 2 B)
        // when EITHER its `dst` traces through `PtrOffset`/`Bitcast` to a local `AddrOfSlot`
        // (Case 1: NoEscape slot dead-padding/partial-read) OR a subsequent non-volatile
        // Store/Memcpy/Memset follows in the same block before any barrier (Case 2: overwrite).
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let has_slots = !func.slots.is_empty();
        let mut has_candidate = false;
        'scan: for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            let mut seen_copy_in_block = false;
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.flags.contains(InstFlags::VOLATILE) {
                    seen_copy_in_block = false;
                    continue;
                }
                match inst.op {
                    Opcode::Memcpy => {
                        if seen_copy_in_block {
                            has_candidate = true;
                            break 'scan;
                        }
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 4
                            && let Some((l, _)) = const_int_of(func, ValueId::new(ops[2]))
                            && l >= 1
                        {
                            if has_slots && ptr_traces_to_slot(func, ValueId::new(ops[0])) {
                                has_candidate = true;
                                break 'scan;
                            }
                            if l <= u128::from(MAX_COPY_LEN) {
                                seen_copy_in_block = true;
                            }
                        }
                    }
                    Opcode::Memset if seen_copy_in_block => {
                        has_candidate = true;
                        break 'scan;
                    }
                    Opcode::Store => {
                        if seen_copy_in_block {
                            has_candidate = true;
                            break 'scan;
                        }
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() < 3 {
                            continue;
                        }
                        let val = ValueId::new(ops[1]);
                        let Some(meta) = func.value_meta(val) else {
                            continue;
                        };
                        if meta.flags.contains(ValueFlags::IS_PARAM) {
                            continue;
                        }
                        let def_iid = meta.def as usize;
                        if func.inst_links.get(def_iid).is_some_and(|l| l.block == bb)
                            && func.insts.get(def_iid).is_some_and(|def| {
                                def.op == Opcode::Load && !def.flags.contains(InstFlags::VOLATILE)
                            })
                            && meta.ty.byte_size(ptr_bytes).is_some_and(|sz| sz >= 2)
                        {
                            if has_slots && ptr_traces_to_slot(func, ValueId::new(ops[0])) {
                                has_candidate = true;
                                break 'scan;
                            }
                            seen_copy_in_block = true;
                        }
                    }
                    Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::Memmove
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::VecMaskedLoad
                    | Opcode::VecMaskedStore
                    | Opcode::Fence => {
                        seen_copy_in_block = false;
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr
                        if classify_inst_effect(func, &inst, None) != EffectKind::Pure =>
                    {
                        seen_copy_in_block = false;
                    }
                    _ => {}
                }
            }
        }
        let widen_changed =
            super::widen_copies::widen_adjacent_scalar_copies(func, module, cfg.target.target);
        if !has_candidate {
            return Ok(if widen_changed {
                PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH).union(PreservedAnalyses::COLD_TIER).union(PreservedAnalyses::EFFECTS)
            } else {
                PreservedAnalyses::ALL
            });
        }

        let rodata_changed = eliminate_rodata_stack_memcpys(func, module, analyses, ptr_bytes);

        let cfg_info = analyses.cfg(func);
        if cfg_info.rpo().is_empty() {
            return Ok(if rodata_changed || widen_changed {
                PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH).union(PreservedAnalyses::COLD_TIER).union(PreservedAnalyses::EFFECTS)
            } else {
                PreservedAnalyses::ALL
            });
        }

        let changed = run_narrow_copies(func, module, cfg_info, ptr_bytes) || rodata_changed || widen_changed;
        if changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH).union(PreservedAnalyses::COLD_TIER).union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Zero-allocation mirror of [`decompose_affine_ptr`]'s base check: returns `true` iff
/// `ptr` traces through `PtrOffset`/`Bitcast` (up to 32 steps) to an `AddrOfSlot`.
#[inline]
fn ptr_traces_to_slot(func: &Function, mut ptr: ValueId) -> bool {
    for _ in 0..32 {
        let Some(meta) = func.value_meta(ptr) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(&inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => return !ops.is_empty(),
            Opcode::PtrOffset if ops.len() >= 2 => {
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() && func.value_type(ptr) == Some(TypeId::PTR) => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Byte Interval Set (`[lo, hi)` sorted, disjoint, coalesced)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ByteIntervalSet {
    ranges: Vec<(u64, u64)>,
}

impl ByteIntervalSet {
    fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    fn from_range(lo: u64, hi: u64) -> Self {
        let mut set = Self::new();
        set.insert(lo, hi);
        set
    }

    fn total_bytes(&self) -> u64 {
        self.ranges.iter().map(|&(lo, hi)| hi - lo).sum()
    }

    fn insert(&mut self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        self.ranges.push((lo, hi));
        self.normalize();
    }

    fn union_with(&mut self, other: &Self) {
        if other.ranges.is_empty() {
            return;
        }
        self.ranges.extend_from_slice(&other.ranges);
        self.normalize();
    }

    fn normalize(&mut self) {
        if self.ranges.len() <= 1 {
            return;
        }
        self.ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.ranges.len());
        for &(lo, hi) in &self.ranges {
            if let Some(last) = merged.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        self.ranges = merged;
    }

    fn difference(&self, sub: &Self) -> Self {
        if self.ranges.is_empty() || sub.ranges.is_empty() {
            return self.clone();
        }
        let mut out = Vec::new();
        let mut j = 0usize;
        for &(mut lo, hi) in &self.ranges {
            while j < sub.ranges.len() && sub.ranges[j].1 <= lo {
                j += 1;
            }
            let mut k = j;
            while k < sub.ranges.len() && sub.ranges[k].0 < hi {
                let (slo, shi) = sub.ranges[k];
                if slo > lo {
                    out.push((lo, slo));
                }
                lo = lo.max(shi);
                if lo >= hi {
                    break;
                }
                k += 1;
            }
            if lo < hi {
                out.push((lo, hi));
            }
        }
        Self { ranges: out }
    }

    /// Shifts every interval down by `base_off` and clips to `[0, len)`.
    fn shift_and_clip(&self, base_off: u64, len: u64) -> Self {
        let clip_hi = base_off.saturating_add(len);
        let mut out = Vec::new();
        for &(lo, hi) in &self.ranges {
            let clo = lo.max(base_off);
            let chi = hi.min(clip_hi);
            if clo < chi {
                out.push((clo - base_off, chi - base_off));
            }
        }
        Self { ranges: out }
    }
}

// ---------------------------------------------------------------------------
// Affine Base + Offset Pointer Decomposition
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BaseObj {
    Slot(SlotId),
    GlobalData(DataId),
    GlobalFunc(FuncId),
    Param(u32),
    Value(ValueId),
}

#[derive(Clone, Debug)]
struct AffinePtr {
    base: BaseObj,
    const_off: i128,
    terms: Vec<(ValueId, i128)>,
    exact: bool,
}

#[inline]
fn fits_i64(v: i128) -> bool {
    (i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&v)
}

impl AffinePtr {
    fn diff(&self, other: &Self) -> Option<i128> {
        if self.base == other.base && self.exact && other.exact && self.terms == other.terms {
            let delta = self.const_off.checked_sub(other.const_off)?;
            fits_i64(delta).then_some(delta)
        } else {
            None
        }
    }
}

fn decompose_affine_ptr(func: &Function, mut ptr: ValueId) -> AffinePtr {
    let mut const_off: i128 = 0;
    let mut terms: Vec<(ValueId, i128)> = Vec::new();
    let mut exact = true;

    for _ in 0..32 {
        let Some(meta) = func.value_meta(ptr) else {
            return AffinePtr {
                base: BaseObj::Value(ptr),
                const_off,
                terms,
                exact: false,
            };
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            exact &= normalize_terms(&mut terms);
            return AffinePtr {
                base: BaseObj::Param(meta.def),
                const_off,
                terms,
                exact,
            };
        }
        let Some(&inst) = func.insts.get(meta.def as usize) else {
            let _ = normalize_terms(&mut terms);
            return AffinePtr {
                base: BaseObj::Value(ptr),
                const_off,
                terms,
                exact: false,
            };
        };
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&slot_raw) = ops.first() {
                    exact &= normalize_terms(&mut terms);
                    return AffinePtr {
                        base: BaseObj::Slot(SlotId::new(slot_raw)),
                        const_off,
                        terms,
                        exact,
                    };
                }
                break;
            }
            Opcode::AddrOfGlobal => {
                if let Some(&id_raw) = ops.first() {
                    exact &= normalize_terms(&mut terms);
                    let base = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        BaseObj::GlobalFunc(FuncId::new(id_raw))
                    } else {
                        BaseObj::GlobalData(DataId::new(id_raw))
                    };
                    return AffinePtr {
                        base,
                        const_off,
                        terms,
                        exact,
                    };
                }
                break;
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let off_val = ValueId::new(ops[1]);
                let mut off_exact = true;
                collect_affine_int(func, off_val, 1, &mut const_off, &mut terms, &mut off_exact, 0);
                exact &= off_exact;
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() && func.value_type(ptr) == Some(TypeId::PTR) => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    exact &= normalize_terms(&mut terms);
    AffinePtr {
        base: BaseObj::Value(ptr),
        const_off,
        terms,
        exact,
    }
}

fn collect_affine_int(
    func: &Function,
    v: ValueId,
    scale: i128,
    const_off: &mut i128,
    terms: &mut Vec<(ValueId, i128)>,
    exact: &mut bool,
    depth: u32,
) {
    if scale == 0 {
        return;
    }
    if let Some((bits, width)) = const_int_of(func, v) {
        let signed = sign_extend_bits(bits, width);
        if let Some(prod) = signed.checked_mul(scale)
            && let Some(sum) = const_off.checked_add(prod)
            && fits_i64(sum)
        {
            *const_off = sum;
        } else {
            *exact = false;
        }
        return;
    }
    if depth >= 16 {
        terms.push((v, scale));
        return;
    }
    let Some(meta) = func.value_meta(v) else {
        terms.push((v, scale));
        return;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        terms.push((v, scale));
        return;
    }
    let Some(&inst) = func.insts.get(meta.def as usize) else {
        terms.push((v, scale));
        return;
    };
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if inst.flags.contains(InstFlags::NSW) && ops.len() >= 2 => {
            collect_affine_int(
                func,
                ValueId::new(ops[0]),
                scale,
                const_off,
                terms,
                exact,
                depth + 1,
            );
            collect_affine_int(
                func,
                ValueId::new(ops[1]),
                scale,
                const_off,
                terms,
                exact,
                depth + 1,
            );
        }
        Opcode::Sub if inst.flags.contains(InstFlags::NSW) && ops.len() >= 2 => {
            collect_affine_int(
                func,
                ValueId::new(ops[0]),
                scale,
                const_off,
                terms,
                exact,
                depth + 1,
            );
            if let Some(neg_scale) = scale.checked_neg() {
                collect_affine_int(
                    func,
                    ValueId::new(ops[1]),
                    neg_scale,
                    const_off,
                    terms,
                    exact,
                    depth + 1,
                );
            } else {
                *exact = false;
            }
        }
        Opcode::Neg if inst.flags.contains(InstFlags::NSW) && !ops.is_empty() => {
            if let Some(neg_scale) = scale.checked_neg() {
                collect_affine_int(
                    func,
                    ValueId::new(ops[0]),
                    neg_scale,
                    const_off,
                    terms,
                    exact,
                    depth + 1,
                );
            } else {
                *exact = false;
            }
        }
        Opcode::Mul if inst.flags.contains(InstFlags::NSW) && ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some((bits, w)) = const_int_of(func, b) {
                let c = sign_extend_bits(bits, w);
                if let Some(ns) = scale.checked_mul(c) {
                    collect_affine_int(func, a, ns, const_off, terms, exact, depth + 1);
                    return;
                }
            } else if let Some((bits, w)) = const_int_of(func, a) {
                let c = sign_extend_bits(bits, w);
                if let Some(ns) = scale.checked_mul(c) {
                    collect_affine_int(func, b, ns, const_off, terms, exact, depth + 1);
                    return;
                }
            }
            terms.push((v, scale));
        }
        Opcode::Shl if inst.flags.contains(InstFlags::NSW) && ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some(width) = meta.ty.int_bits()
                && let Some((sh, _)) = const_int_of(func, b)
                && sh < u128::from(width)
                && sh < 63
                && let Some(ns) = scale.checked_mul(1i128 << (sh as u32))
            {
                collect_affine_int(func, a, ns, const_off, terms, exact, depth + 1);
                return;
            }
            terms.push((v, scale));
        }
        _ => terms.push((v, scale)),
    }
}

fn normalize_terms(terms: &mut Vec<(ValueId, i128)>) -> bool {
    if terms.is_empty() {
        return true;
    }
    terms.sort_unstable_by_key(|&(v, _)| v.raw());
    let mut out: Vec<(ValueId, i128)> = Vec::with_capacity(terms.len());
    for &(v, c) in terms.iter() {
        if let Some(last) = out.last_mut()
            && last.0 == v
        {
            match last.1.checked_add(c) {
                Some(sum) => last.1 = sum,
                None => return false,
            }
        } else {
            out.push((v, c));
        }
    }
    out.retain(|&(_, c)| c != 0);
    *terms = out;
    true
}

// ---------------------------------------------------------------------------
// Whole-Function Read Intervals for `NoEscape` Local Stack Slots
// ---------------------------------------------------------------------------

fn compute_slot_read_intervals(
    func: &Function,
    escapes: &[EscapeKind],
    ptr_bytes: u32,
) -> Vec<ByteIntervalSet> {
    let num_slots = func.slots.len();
    let mut reads = vec![ByteIntervalSet::new(); num_slots];
    if num_slots == 0 {
        return reads;
    }

    let num_vals = func.values.len();
    let mut val_slots: Vec<Vec<SlotId>> = vec![Vec::new(); num_vals];

    let mut live_insts: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        live_insts.extend(func.block_insts(BlockId::from_usize(bi)));
    }

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(raw);
            if s.index() < num_slots {
                push_unique_slot(&mut val_slots[inst.result.index()], s);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            let dst = inst.result.index();
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset => {
                    if let Some(&base) = ops.first() {
                        changed |= propagate_slots(&mut val_slots, ValueId::new(base), dst);
                    }
                }
                Opcode::Bitcast => {
                    if func.value_type(inst.result) == Some(TypeId::PTR)
                        && let Some(&src) = ops.first()
                    {
                        changed |= propagate_slots(&mut val_slots, ValueId::new(src), dst);
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    changed |= propagate_slots(&mut val_slots, ValueId::new(ops[1]), dst);
                    changed |= propagate_slots(&mut val_slots, ValueId::new(ops[2]), dst);
                }
                Opcode::Phi => {
                    for (_, inc_v) in func.phi_incomings(&inst) {
                        changed |= propagate_slots(&mut val_slots, inc_v, dst);
                    }
                }
                _ => {}
            }
        }
    }

    let mut record_read = |ptr_val: ValueId, access_len: Option<u64>| {
        if ptr_val.is_invalid() || ptr_val.index() >= val_slots.len() {
            return;
        }
        if val_slots[ptr_val.index()].is_empty() {
            return;
        }
        let aff = decompose_affine_ptr(func, ptr_val);
        for &sid in &val_slots[ptr_val.index()] {
            if escapes.get(sid.index()) != Some(&EscapeKind::NoEscape) {
                continue;
            }
            let slot_sz = u64::from(func.slots[sid.index()].size);
            if let Some(len) = access_len
                && aff.base == BaseObj::Slot(sid)
                && aff.exact
                && aff.terms.is_empty()
                && aff.const_off >= 0
                && fits_i64(aff.const_off)
            {
                let lo = (aff.const_off as u64).min(slot_sz);
                let hi = lo.saturating_add(len).min(slot_sz);
                reads[sid.index()].insert(lo, hi);
            } else {
                reads[sid.index()].insert(0, slot_sz);
            }
        }
    };

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                let sz = func
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .map(u64::from);
                record_read(ValueId::new(ops[0]), sz);
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 3 => {
                let len = const_int_of(func, ValueId::new(ops[2]))
                    .and_then(|(l, _)| u64::try_from(l).ok());
                record_read(ValueId::new(ops[1]), len);
            }
            Opcode::AtomicLoad
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
                if !ops.is_empty() =>
            {
                record_read(ValueId::new(ops[0]), None);
            }
            Opcode::Store
            | Opcode::Memset
            | Opcode::AtomicStore
            | Opcode::VecMaskedStore
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::Select
            | Opcode::Phi
            | Opcode::ICmp => {}
            _ => {
                // Any other instruction referencing a slot pointer conservatively reads all bytes.
                for &raw in ops {
                    record_read(ValueId::new(raw), None);
                }
            }
        }
    }

    reads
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
    let src_idx = src.index();
    let (src_slice, dst_vec) = if src_idx < dst {
        let (lo, hi) = val_slots.split_at_mut(dst);
        (lo[src_idx].as_slice(), &mut hi[0])
    } else {
        let (lo, hi) = val_slots.split_at_mut(src_idx);
        (hi[0].as_slice(), &mut lo[dst])
    };
    let mut changed = false;
    for &s in src_slice {
        changed |= push_unique_slot(dst_vec, s);
    }
    changed
}

// ---------------------------------------------------------------------------
// Core Narrowing Driver
// ---------------------------------------------------------------------------

struct CopyCandidate {
    copy_iid: InstId,
    /// For a wide `Load` + `Store` copy, the source `Load` instruction to remove.
    src_load_iid: Option<InstId>,
    dst: ValueId,
    src: ValueId,
    len: u64,
    src_align: Align,
    dst_align: Align,
}

fn is_immutable_rodata_for_len(
    module: &Module,
    did: DataId,
    copy_len: u64,
) -> Option<&wz_ir::DataObject> {
    let obj = module.data_object(did)?;
    if obj.section != DataSection::Rodata || obj.writable {
        return None;
    }
    if matches!(
        obj.linkage,
        Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
    ) {
        return None;
    }
    if (obj.bytes.len() as u64) < copy_len {
        return None;
    }
    Some(obj)
}

#[derive(Copy, Clone)]
struct RodataReadUse {
    iid: InstId,
    req_align: u32,
    off_opt: Option<u64>,
    len_opt: Option<u64>,
}

/// Eliminates read-only `.rodata` -> local stack-slot `Memcpy` copies of ANY length
/// (including tables larger than `MAX_COPY_LEN`, e.g. `pulldown_cmark::scanners::scan_entity`'s
/// 68,000 B `ENTITIES` array) when the stack slot is initialized by one single non-volatile
/// `Memcpy(AddrOfSlot(S), AddrOfGlobal(data_id), const_N)` that strictly dominates every read
/// use, and every transitive pointer derived from `AddrOfSlot(S)` via `PtrOffset`/`Bitcast`
/// flows solely into non-volatile `Load`s or `Memcpy`/`Memmove` `src` operands (never escaping
/// or mutating `S`).
fn eliminate_rodata_stack_memcpys(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    ptr_bytes: u32,
) -> bool {
    let Some(module) = module else {
        return false;
    };
    if func.slots.is_empty() {
        return false;
    }

    // Fast pre-scan: find candidate single-slot initializers `(slot -> (init_iid, data_id, len))`.
    let num_slots = func.slots.len();
    let mut init_for_slot: Vec<Option<(InstId, DataId, u64)>> = vec![None; num_slots];
    let mut slot_disqualified: Vec<bool> = vec![false; num_slots];
    let mut found_any = false;

    let mut live_insts: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live_insts.push(iid);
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
            let Some((len_u128, _)) = const_int_of(func, ValueId::new(ops[2])) else {
                continue;
            };
            let Ok(len) = u64::try_from(len_u128) else {
                continue;
            };
            if len == 0 {
                continue;
            }
            let dst_aff = decompose_affine_ptr(func, dst);
            let BaseObj::Slot(sid) = dst_aff.base else {
                continue;
            };
            if sid.index() >= num_slots
                || !dst_aff.exact
                || !dst_aff.terms.is_empty()
                || dst_aff.const_off != 0
            {
                continue;
            }
            let src_aff = decompose_affine_ptr(func, src);
            let BaseObj::GlobalData(did) = src_aff.base else {
                continue;
            };
            if !src_aff.exact || !src_aff.terms.is_empty() || src_aff.const_off != 0 {
                continue;
            }
            if is_immutable_rodata_for_len(module, did, len).is_none() {
                continue;
            }
            if init_for_slot[sid.index()].is_some() {
                // More than one initializer writes to this slot: disqualify it.
                slot_disqualified[sid.index()] = true;
            } else {
                init_for_slot[sid.index()] = Some((iid, did, len));
                found_any = true;
            }
        }
    }

    if !found_any {
        return false;
    }

    let cand_slots: Vec<(SlotId, InstId, DataId, u64)> = init_for_slot
        .into_iter()
        .enumerate()
        .filter_map(|(si, opt)| {
            if slot_disqualified[si] {
                None
            } else {
                opt.map(|(iid, did, len)| (SlotId::from_usize(si), iid, did, len))
            }
        })
        .collect();
    if cand_slots.is_empty() {
        return false;
    }

    let num_vals = func.values.len();
    let mut is_cand_slot = vec![false; num_slots];
    let mut slot_cand_idx = vec![usize::MAX; num_slots];
    for (ci, &(sid, _, _, _)) in cand_slots.iter().enumerate() {
        is_cand_slot[sid.index()] = true;
        slot_cand_idx[sid.index()] = ci;
    }

    // Track `val -> (slot_idx, exact_const_offset_or_none)` for all transitive `PtrOffset`
    // and ptr->ptr `Bitcast` derivations from each candidate slot's `AddrOfSlot`.
    let mut val_slot: Vec<u32> = vec![u32::MAX; num_vals];
    let mut val_off: Vec<Option<u64>> = vec![None; num_vals];
    let mut addr_insts: Vec<Vec<InstId>> = vec![Vec::new(); cand_slots.len()];
    let mut lifetime_insts: Vec<Vec<InstId>> = vec![Vec::new(); cand_slots.len()];
    let mut reads: Vec<Vec<RodataReadUse>> = vec![Vec::new(); cand_slots.len()];
    let mut has_dyn_off: Vec<bool> = vec![false; cand_slots.len()];
    let mut bad: Vec<bool> = vec![false; cand_slots.len()];

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && inst.result.index() < num_vals
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let si = SlotId::new(raw).index();
            if si < num_slots && is_cand_slot[si] {
                let ci = slot_cand_idx[si];
                val_slot[inst.result.index()] = si as u32;
                val_off[inst.result.index()] = Some(0);
                addr_insts[ci].push(iid);
            }
        } else if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let si = SlotId::new(raw).index();
            if si < num_slots && is_cand_slot[si] {
                lifetime_insts[slot_cand_idx[si]].push(iid);
            }
        }
    }

    // Fixed-point propagate through `PtrOffset` (base operand only) and ptr->ptr `Bitcast`.
    let mut prop_changed = true;
    while prop_changed {
        prop_changed = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            let dst = inst.result.index();
            if val_slot[dst] != u32::MAX {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let base = ValueId::new(ops[0]).index();
                    if base < num_vals && val_slot[base] != u32::MAX {
                        let si = val_slot[base] as usize;
                        let ci = slot_cand_idx[si];
                        let off_v = ValueId::new(ops[1]);
                        let new_off = match (val_off[base], const_int_of(func, off_v)) {
                            (Some(bo), Some((bits, width))) => {
                                let signed = sign_extend_bits(bits, width);
                                i128::from(bo)
                                    .checked_add(signed)
                                    .and_then(|s| u64::try_from(s).ok())
                            }
                            _ => None,
                        };
                        if new_off.is_none() {
                            has_dyn_off[ci] = true;
                        }
                        val_slot[dst] = si as u32;
                        val_off[dst] = new_off;
                        prop_changed = true;
                    }
                }
                Opcode::Bitcast
                    if !ops.is_empty() && func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    let src_v = ValueId::new(ops[0]);
                    let src = src_v.index();
                    if src < num_vals
                        && val_slot[src] != u32::MAX
                        && func.value_type(src_v) == Some(TypeId::PTR)
                    {
                        val_slot[dst] = val_slot[src];
                        val_off[dst] = val_off[src];
                        prop_changed = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Verify strict whitelist on EVERY live instruction referencing any derived pointer.
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        let mark_bad = |v: ValueId, bad: &mut [bool]| {
            let vi = v.index();
            if v.is_valid() && vi < num_vals && val_slot[vi] != u32::MAX {
                bad[slot_cand_idx[val_slot[vi] as usize]] = true;
            }
        };
        match inst.op {
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::PtrOffset if ops.len() >= 2 => {
                // Base operand is allowed; offset operand must not be a slot pointer.
                mark_bad(ValueId::new(ops[1]), &mut bad);
            }
            Opcode::Bitcast if !ops.is_empty() => {
                let src_v = ValueId::new(ops[0]);
                if func.value_type(inst.result) != Some(TypeId::PTR)
                    || func.value_type(src_v) != Some(TypeId::PTR)
                {
                    mark_bad(src_v, &mut bad);
                }
            }
            Opcode::Load if ops.len() >= 2 => {
                let ptr = ValueId::new(ops[0]);
                let pi = ptr.index();
                if ptr.is_valid() && pi < num_vals && val_slot[pi] != u32::MAX {
                    let ci = slot_cand_idx[val_slot[pi] as usize];
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        bad[ci] = true;
                    } else {
                        let req_align = ops[1].max(1);
                        let len_opt = func
                            .value_type(inst.result)
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map(u64::from);
                        reads[ci].push(RodataReadUse {
                            iid,
                            req_align,
                            off_opt: val_off[pi],
                            len_opt,
                        });
                    }
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let req_align = ops[3].max(1);
                mark_bad(len_v, &mut bad);

                let dst_i = dst.index();
                if dst.is_valid() && dst_i < num_vals && val_slot[dst_i] != u32::MAX {
                    let ci = slot_cand_idx[val_slot[dst_i] as usize];
                    let is_init = inst.op == Opcode::Memcpy
                        && cand_slots[ci].1 == iid
                        && !inst.flags.contains(InstFlags::VOLATILE);
                    if !is_init {
                        bad[ci] = true;
                    }
                }

                let src_i = src.index();
                if src.is_valid() && src_i < num_vals && val_slot[src_i] != u32::MAX {
                    let ci = slot_cand_idx[val_slot[src_i] as usize];
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        bad[ci] = true;
                    } else {
                        let len_opt = const_int_of(func, len_v)
                            .and_then(|(l, _)| u64::try_from(l).ok());
                        reads[ci].push(RodataReadUse {
                            iid,
                            req_align,
                            off_opt: val_off[src_i],
                            len_opt,
                        });
                    }
                }
            }
            _ => {
                crate::passes::util::for_each_inst_value_use(func, &inst, |v| {
                    mark_bad(v, &mut bad);
                });
            }
        }
    }

    // Filter to candidates passing alignment and size checks before touching DomTree.
    let mut ready: Vec<usize> = Vec::new();
    for (ci, &(sid, _, did, init_len)) in cand_slots.iter().enumerate() {
        if bad[ci] || addr_insts[ci].is_empty() {
            continue;
        }
        let slot = &func.slots[sid.index()];
        let Some(data) = is_immutable_rodata_for_len(module, did, init_len) else {
            continue;
        };
        if has_dyn_off[ci] && data.align < slot.align {
            continue;
        }
        let align_ok = reads[ci].iter().all(|r| {
            if data.align < r.req_align {
                return false;
            }
            match r.off_opt {
                Some(off) => off.is_multiple_of(u64::from(r.req_align)),
                None => data.align >= slot.align,
            }
        });
        if !align_ok {
            continue;
        }
        let size_ok = init_len >= u64::from(slot.size)
            || reads[ci].iter().all(|r| {
                if let (Some(off), Some(len)) = (r.off_opt, r.len_opt) {
                    off.checked_add(len).is_some_and(|end| end <= init_len)
                } else {
                    false
                }
            });
        if !size_ok {
            continue;
        }
        ready.push(ci);
    }

    if ready.is_empty() {
        return false;
    }

    let (_, dom) = analyses.cfg_and_dom(func);
    let mut changed = false;
    for ci in ready {
        let (_, init_iid, did, _) = cand_slots[ci];
        let init_bb = func.inst_links[init_iid.index()].block;
        if init_bb.is_invalid() {
            continue;
        }
        let dom_ok = reads[ci].iter().all(|r| {
            let read_bb = func.inst_links[r.iid.index()].block;
            if read_bb.is_invalid() {
                return false;
            }
            if read_bb == init_bb {
                // Verify `r.iid` appears strictly after `init_iid` in `init_bb`.
                let mut cur = func.inst_links[init_iid.index()].next;
                while cur.is_valid() {
                    if cur == r.iid {
                        return true;
                    }
                    cur = func.inst_links[cur.index()].next;
                }
                false
            } else {
                dom.strictly_dominates(init_bb, read_bb)
            }
        });
        if !dom_ok {
            continue;
        }

        // Rewrite every `AddrOfSlot(S)` in place to `AddrOfGlobal(data_id)` (preserving its
        // `result` `ValueId` and SSA dominance even when derived `PtrOffset`s precede `init_iid`).
        for &addr_iid in &addr_insts[ci] {
            if func.inst_links[addr_iid.index()].block.is_invalid() {
                continue;
            }
            let (ops_start, ops_len) = func.push_operands(&[did.raw()]);
            let slot_inst = &mut func.insts[addr_iid.index()];
            slot_inst.op = Opcode::AddrOfGlobal;
            slot_inst.flags = InstFlags::NONE;
            slot_inst.aux = 0;
            slot_inst.ops_start = ops_start;
            slot_inst.ops_len = ops_len;
        }
        unlink_inst_clean(func, init_iid);
        for &lt_iid in &lifetime_insts[ci] {
            if func.inst_links[lt_iid.index()].block.is_valid() {
                unlink_inst_clean(func, lt_iid);
            }
        }
        changed = true;
    }

    changed
}

fn run_narrow_copies(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    ptr_bytes: u32,
) -> bool {
    let escapes = compute_escape_map(func, None);
    let mut slot_reads: Option<Vec<ByteIntervalSet>> = None;
    let use_counts = value_use_counts(func);

    let mut changed = false;

    for &bb in cfg.rpo() {
        let block_insts: Vec<InstId> = func.block_insts(bb).collect();

        for (pos, &iid) in block_insts.iter().enumerate() {
            // Skip if already unlinked by an earlier rewrite in this block.
            if func.inst_links[iid.index()].block != bb {
                continue;
            }
            let inst = func.insts[iid.index()];
            let Some(cand) = match_copy_candidate(
                func,
                bb,
                iid,
                &inst,
                &escapes,
                &use_counts,
                ptr_bytes,
            ) else {
                continue;
            };

            let live = compute_live_copy_intervals(
                func,
                &block_insts[pos + 1..],
                cand.dst,
                cand.len,
                &escapes,
                &mut slot_reads,
                ptr_bytes,
            );

            // Only transform when the live byte count strictly shrinks.
            if live.total_bytes() >= cand.len {
                continue;
            }

            let emit_typed = cand.src_load_iid.is_some()
                || is_provably_init_rodata_source(func, module, cand.src, cand.len);

            if emit_typed {
                if let Some(chunks) = tile_intervals(&live) {
                    emit_narrowed_copy(func, &cand, &chunks);
                } else if cand.src_load_iid.is_none() && live.ranges.len() <= MAX_NARROWED_OPS {
                    emit_narrowed_memcpy(func, &cand, &live.ranges);
                } else {
                    // Requires > MAX_NARROWED_OPS (4) operations: reject cleanly.
                    continue;
                }
            } else {
                if live.ranges.len() > MAX_NARROWED_OPS {
                    // Requires > MAX_NARROWED_OPS (4) narrowed memcpys: reject cleanly.
                    continue;
                }
                emit_narrowed_memcpy(func, &cand, &live.ranges);
            }

            unlink_inst_clean(func, cand.copy_iid);
            if let Some(load_iid) = cand.src_load_iid {
                unlink_inst_clean(func, load_iid);
            }
            changed = true;
        }
    }

    changed
}

fn is_provably_init_rodata_source(
    func: &Function,
    module: Option<&Module>,
    src: ValueId,
    copy_len: u64,
) -> bool {
    let Some(module) = module else {
        return false;
    };
    let src_aff = decompose_affine_ptr(func, src);
    let BaseObj::GlobalData(did) = src_aff.base else {
        return false;
    };
    if !src_aff.exact
        || !src_aff.terms.is_empty()
        || src_aff.const_off < 0
        || !fits_i64(src_aff.const_off)
    {
        return false;
    }
    let Some(obj) = module.data_object(did) else {
        return false;
    };
    if obj.section != DataSection::Rodata || obj.writable || !obj.relocs.is_empty() {
        return false;
    }
    let start = src_aff.const_off as u64;
    start
        .checked_add(copy_len)
        .is_some_and(|end| end <= obj.bytes.len() as u64)
}

fn match_copy_candidate(
    func: &Function,
    bb: BlockId,
    iid: InstId,
    inst: &Inst,
    escapes: &[EscapeKind],
    use_counts: &[u32],
    ptr_bytes: u32,
) -> Option<CopyCandidate> {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Memcpy if ops.len() >= 4 => {
            // NEVER drop or narrow VOLATILE copies.
            if inst.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let dst = ValueId::new(ops[0]);
            let src = ValueId::new(ops[1]);
            let len_v = ValueId::new(ops[2]);
            let align = Align::new(ops[3])?;
            let (len_u128, _) = const_int_of(func, len_v)?;
            let len = u64::try_from(len_u128).ok()?;
            if len == 0 || len > MAX_COPY_LEN {
                return None;
            }
            Some(CopyCandidate {
                copy_iid: iid,
                src_load_iid: None,
                dst,
                src,
                len,
                src_align: align,
                dst_align: align,
            })
        }
        Opcode::Store if ops.len() >= 3 => {
            // Wide non-volatile aggregate Load + Store copy narrowing.
            if inst.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let dst = ValueId::new(ops[0]);
            let val = ValueId::new(ops[1]);
            let dst_align = Align::new(ops[2])?;
            if val.is_invalid()
                || val.index() >= use_counts.len()
                || use_counts[val.index()] != 1
            {
                return None;
            }
            let val_meta = func.value_meta(val)?;
            if val_meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let len = u64::from(val_meta.ty.byte_size(ptr_bytes)?);
            if !(2..=MAX_COPY_LEN).contains(&len) {
                return None;
            }
            let load_iid = InstId::new(val_meta.def);
            if func.inst_links.get(load_iid.index())?.block != bb {
                return None;
            }
            let load_inst = func.insts[load_iid.index()];
            if load_inst.op != Opcode::Load || load_inst.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let load_ops = func.inst_raw_operands(&load_inst);
            if load_ops.len() < 2 {
                return None;
            }
            let src = ValueId::new(load_ops[0]);
            let src_align = Align::new(load_ops[1])?;

            // Prove NO intervening aliasing write/call/barrier exists between `load_iid` and `iid`
            // by walking the LIVE intrusive instruction list (so newly inserted stores/memcpys
            // from earlier narrowed copies in this block are always checked).
            let mut cur = func.inst_links[load_iid.index()].next;
            let mut remaining = func.insts.len();
            let mut reached = false;
            while cur.is_valid() && remaining > 0 {
                if cur == iid {
                    reached = true;
                    break;
                }
                let link = *func.inst_links.get(cur.index())?;
                if link.block != bb {
                    return None;
                }
                let mid = func.insts[cur.index()];
                if !intervening_inst_preserves_src(func, &mid, src, len, escapes, ptr_bytes) {
                    return None;
                }
                cur = link.next;
                remaining -= 1;
            }
            if !reached {
                return None;
            }

            Some(CopyCandidate {
                copy_iid: iid,
                src_load_iid: Some(load_iid),
                dst,
                src,
                len,
                src_align,
                dst_align,
            })
        }
        _ => None,
    }
}

fn intervening_inst_preserves_src(
    func: &Function,
    inst: &Inst,
    src: ValueId,
    len: u64,
    escapes: &[EscapeKind],
    ptr_bytes: u32,
) -> bool {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
            let p = ValueId::new(ops[0]);
            let sz = func
                .value_type(ValueId::new(ops[1]))
                .and_then(|t| t.byte_size(ptr_bytes))
                .map_or(u64::MAX, u64::from);
            alias(func, escapes, p, sz.max(1), src, len) == AliasResult::NoAlias
        }
        Opcode::Memset | Opcode::Memcpy | Opcode::Memmove
            if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 =>
        {
            let p = ValueId::new(ops[0]);
            let mlen = const_int_of(func, ValueId::new(ops[2]))
                .and_then(|(l, _)| u64::try_from(l).ok())
                .unwrap_or(u64::MAX);
            alias(func, escapes, p, mlen.max(1), src, len) == AliasResult::NoAlias
        }
        _ => matches!(
            classify_inst_effect(func, inst, None),
            EffectKind::Pure | EffectKind::ReadOnly
        ),
    }
}

/// Computes the exact live byte sub-intervals within `[0, copy_len)` of `dst`
/// that must be preserved by the copy.
fn compute_live_copy_intervals(
    func: &Function,
    tail_insts: &[InstId],
    dst: ValueId,
    copy_len: u64,
    escapes: &[EscapeKind],
    slot_reads: &mut Option<Vec<ByteIntervalSet>>,
    ptr_bytes: u32,
) -> ByteIntervalSet {
    let dst_aff = decompose_affine_ptr(func, dst);
    let dst_slot_info: Option<(SlotId, u64)> = match dst_aff.base {
        BaseObj::Slot(sid)
            if escapes.get(sid.index()) == Some(&EscapeKind::NoEscape)
                && dst_aff.exact
                && dst_aff.terms.is_empty()
                && dst_aff.const_off >= 0
                && fits_i64(dst_aff.const_off) =>
        {
            Some((sid, dst_aff.const_off as u64))
        }
        _ => None,
    };

    let full = ByteIntervalSet::from_range(0, copy_len);
    let mut known_read = ByteIntervalSet::new();
    let mut overwritten = ByteIntervalSet::new();

    let mut finalize_remaining = |known_read: &ByteIntervalSet, overwritten: &ByteIntervalSet| {
        let mut live = known_read.clone();
        if let Some((sid, dst_off)) = dst_slot_info {
            let reads = slot_reads
                .get_or_insert_with(|| compute_slot_read_intervals(func, escapes, ptr_bytes));
            let func_reads_rel = reads[sid.index()].shift_and_clip(dst_off, copy_len);
            let rem = func_reads_rel.difference(overwritten);
            live.union_with(&rem);
        } else {
            let rem = full.difference(overwritten);
            live.union_with(&rem);
        }
        live
    };

    for &iid in tail_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);

        match inst.op {
            Opcode::Store if ops.len() >= 2 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return finalize_remaining(&known_read, &overwritten);
                }
                let p = ValueId::new(ops[0]);
                let val_sz = func
                    .value_type(ValueId::new(ops[1]))
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .unwrap_or(0);
                let p_aff = decompose_affine_ptr(func, p);
                if let Some(d) = p_aff.diff(&dst_aff)
                    && let Some((lo, hi)) = clip_signed_range(d, u64::from(val_sz), copy_len)
                {
                    let ow = ByteIntervalSet::from_range(lo, hi).difference(&known_read);
                    overwritten.union_with(&ow);
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return finalize_remaining(&known_read, &overwritten);
                }
                let p = ValueId::new(ops[0]);
                let p_aff = decompose_affine_ptr(func, p);
                if let Some(d) = p_aff.diff(&dst_aff)
                    && let Some((mlen, _)) = const_int_of(func, ValueId::new(ops[2]))
                    && let Ok(mlen_u64) = u64::try_from(mlen)
                    && let Some((lo, hi)) = clip_signed_range(d, mlen_u64, copy_len)
                {
                    let ow = ByteIntervalSet::from_range(lo, hi).difference(&known_read);
                    overwritten.union_with(&ow);
                }
            }
            Opcode::Memcpy if ops.len() >= 3 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return finalize_remaining(&known_read, &overwritten);
                }
                let p = ValueId::new(ops[0]);
                let s_p = ValueId::new(ops[1]);
                let mlen_opt = const_int_of(func, ValueId::new(ops[2]))
                    .and_then(|(l, _)| u64::try_from(l).ok());

                // First account for any read from `dst` via `s_p`.
                let s_aff = decompose_affine_ptr(func, s_p);
                if let (Some(sd), Some(mlen)) = (s_aff.diff(&dst_aff), mlen_opt) {
                    if let Some((lo, hi)) = clip_signed_range(sd, mlen, copy_len) {
                        let rd = ByteIntervalSet::from_range(lo, hi).difference(&overwritten);
                        known_read.union_with(&rd);
                    }
                } else if alias(func, escapes, s_p, mlen_opt.unwrap_or(u64::MAX).max(1), dst, copy_len)
                    != AliasResult::NoAlias
                {
                    return finalize_remaining(&known_read, &overwritten);
                }

                // Then account for any overwrite to `dst` via `p`.
                let p_aff = decompose_affine_ptr(func, p);
                if let (Some(d), Some(mlen)) = (p_aff.diff(&dst_aff), mlen_opt)
                    && let Some((lo, hi)) = clip_signed_range(d, mlen, copy_len)
                {
                    let ow = ByteIntervalSet::from_range(lo, hi).difference(&known_read);
                    overwritten.union_with(&ow);
                }
            }
            Opcode::Load if !ops.is_empty() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return finalize_remaining(&known_read, &overwritten);
                }
                let p = ValueId::new(ops[0]);
                let l_sz = func
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(ptr_bytes))
                    .map_or(0, u64::from);
                let p_aff = decompose_affine_ptr(func, p);
                if let Some(d) = p_aff.diff(&dst_aff) {
                    if let Some((lo, hi)) = clip_signed_range(d, l_sz, copy_len) {
                        let rd = ByteIntervalSet::from_range(lo, hi).difference(&overwritten);
                        known_read.union_with(&rd);
                    }
                } else if alias(func, escapes, p, l_sz.max(1), dst, copy_len)
                    != AliasResult::NoAlias
                {
                    return finalize_remaining(&known_read, &overwritten);
                }
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some((dst_s, _)) = dst_slot_info
                    && let Some(&raw) = ops.first()
                    && SlotId::new(raw) == dst_s
                {
                    // Local destination slot ends/restarts here: unread bytes are provably dead.
                    return known_read;
                }
            }
            Opcode::Return => {
                if dst_slot_info.is_some() {
                    // Non-escaping stack slot dies on return: only bytes already read are live.
                    return known_read;
                }
                return finalize_remaining(&known_read, &overwritten);
            }
            Opcode::Jump | Opcode::Branch | Opcode::Switch => {
                return finalize_remaining(&known_read, &overwritten);
            }
            _ => {
                if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                    return finalize_remaining(&known_read, &overwritten);
                }
            }
        }
    }

    finalize_remaining(&known_read, &overwritten)
}

#[inline]
fn clip_signed_range(start: i128, len: u64, limit: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let end = start.checked_add(i128::from(len))?;
    let lim = i128::from(limit);
    let lo = start.clamp(0, lim) as u64;
    let hi = end.clamp(0, lim) as u64;
    if lo < hi { Some((lo, hi)) } else { None }
}

// ---------------------------------------------------------------------------
// Typed Sub-Interval Tiling & IR Emission (`<= 4` Typed Ops)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct CopyChunk {
    offset: u64,
    ty: TypeId,
}

fn tile_intervals(live: &ByteIntervalSet) -> Option<Vec<CopyChunk>> {
    let mut chunks = Vec::new();
    for &(lo, hi) in &live.ranges {
        let mut cur = lo;
        while cur < hi {
            if chunks.len() >= MAX_NARROWED_OPS {
                return None;
            }
            let rem = hi - cur;
            let (sz, ty) = if rem >= 16 {
                (16u64, TypeId::V128_I8)
            } else if rem >= 8 {
                (8u64, TypeId::I64)
            } else if rem >= 4 {
                (4u64, TypeId::I32)
            } else if rem >= 2 {
                (2u64, TypeId::I16)
            } else {
                (1u64, TypeId::I8)
            };
            chunks.push(CopyChunk { offset: cur, ty });
            cur += sz;
        }
    }
    Some(chunks)
}

fn emit_narrowed_copy(func: &mut Function, cand: &CopyCandidate, chunks: &[CopyChunk]) {
    if chunks.is_empty() {
        return;
    }
    let anchor = cand.copy_iid;

    // Emit all source loads first so every source byte is read before any destination write.
    let mut loaded: Vec<(ValueId, ValueId, u32)> = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        let off_align = Align::from_offset(chunk.offset);
        let load_align = cand.src_align.min(off_align).bytes();
        let store_align = cand.dst_align.min(off_align).bytes();

        let (src_ptr, dst_ptr) = if chunk.offset == 0 {
            (cand.src, cand.dst)
        } else {
            let off_val = insert_const_int_before(func, anchor, TypeId::I64, u128::from(chunk.offset));
            let sp = insert_ptr_offset_before(func, anchor, cand.src, off_val);
            let dp = insert_ptr_offset_before(func, anchor, cand.dst, off_val);
            (sp, dp)
        };

        let val = insert_load_before(func, anchor, src_ptr, chunk.ty, load_align);
        loaded.push((dst_ptr, val, store_align));
    }

    for (dst_ptr, val, store_align) in loaded {
        insert_store_before(func, anchor, dst_ptr, val, store_align);
    }
}

fn emit_narrowed_memcpy(func: &mut Function, cand: &CopyCandidate, ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    let anchor = cand.copy_iid;
    let base_align = cand.src_align.min(cand.dst_align);

    for &(lo, hi) in ranges {
        let sub_len = hi - lo;
        if sub_len == 0 {
            continue;
        }
        let off_align = Align::from_offset(lo);
        let align = base_align.min(off_align).bytes();

        let (src_ptr, dst_ptr) = if lo == 0 {
            (cand.src, cand.dst)
        } else {
            let off_val = insert_const_int_before(func, anchor, TypeId::I64, u128::from(lo));
            let sp = insert_ptr_offset_before(func, anchor, cand.src, off_val);
            let dp = insert_ptr_offset_before(func, anchor, cand.dst, off_val);
            (sp, dp)
        };
        let len_val = insert_const_int_before(func, anchor, TypeId::I64, u128::from(sub_len));
        insert_memcpy_before(func, anchor, dst_ptr, src_ptr, len_val, align);
    }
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

pub(super) fn insert_ptr_offset_before(
    func: &mut Function,
    before: InstId,
    base: ValueId,
    byte_off: ValueId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, TypeId::PTR, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[base.raw(), byte_off.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
}

fn insert_load_before(
    func: &mut Function,
    before: InstId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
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

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};

    fn default_cfg() -> OptPipelineConfig {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        cfg.verify_each = true;
        cfg
    }

    fn run_with_module_and_diff_check(
        module: &Module,
        fid: FuncId,
        args: &[InterpValue],
    ) -> Module {
        let mut after = module.clone();
        let mut func_copy = after.defined_func(fid).unwrap().clone();
        let mut fcache = FunctionAnalysisCache::new();
        let cfg = default_cfg();
        NarrowCopiesPass
            .run(&mut func_copy, Some(module), &cfg, &mut fcache)
            .expect("NarrowCopiesPass with Some(module) must succeed");
        *after.defined_func_mut(fid).unwrap() = func_copy;
        verify_module(&after).expect("optimized module must verify");
        diff_check_module(module, &after, fid, args, InterpConfig::default())
            .expect("optimized module must pass diff_check_module");
        after
    }

    fn block_memcpy_lens_and_aligns(f: &Function, bb: BlockId) -> Vec<(u64, u32)> {
        f.block_insts(bb)
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::Memcpy {
                    let ops = f.inst_raw_operands(&inst);
                    let len = const_int_of(f, ValueId::new(ops[2]))
                        .and_then(|(l, _)| u64::try_from(l).ok())?;
                    Some((len, ops[3]))
                } else {
                    None
                }
            })
            .collect()
    }

    #[test]
    fn case1_32b_local_struct_copy_narrows_to_single_i64() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        // Source global: 32 bytes with 0x1122334455667788 at offset 0..8 and padding after.
        let mut src_bytes = vec![0xAAu8; 32];
        src_bytes[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let src_data = mb.add_data("src_struct", 8, DataSection::Rodata, src_bytes.clone());

        let fid = mb.declare_function("case1", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let dst_slot = fb.create_slot(32, 8);
            let dst = fb.addr_of_slot(dst_slot);
            let src = fb.addr_of_data(src_data);
            let len = fb.const_int(TypeId::I64, 32);

            fb.lifetime_start(dst_slot);
            fb.memcpy(dst, src, len, 8, false);
            let field0 = fb.load(dst, TypeId::I64, 8);
            fb.lifetime_end(dst_slot);

            fb.ret(&[field0]);
            fb.finish();
        }
        let module = mb.finish();

        // Without module context (`module = None`), source cannot be proved rodata/provenance-free,
        // so the 32B memcpy narrows safely to a single 8B memcpy with alignment 8.
        let after_no_mod = diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("Case 1 narrowing must pass diff_check_pass");
        let f_no_mod = after_no_mod.defined_func(fid).unwrap();
        assert_eq!(
            block_memcpy_lens_and_aligns(f_no_mod, BlockId::new(0)),
            vec![(8, 8)],
            "32B memcpy without module context must narrow to an 8B memcpy preserving align 8"
        );

        // With `Some(&module)`, the read-only `.rodata` -> stack memcpy is eliminated completely
        // (loads forward straight to immutable `.rodata` with 0 stack stores).
        let after_ro = run_with_module_and_diff_check(&module, fid, &[]);
        let f = after_ro.defined_func(fid).unwrap();
        let has_memcpy = f
            .block_insts(BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy);
        assert!(
            !has_memcpy,
            "32B rodata memcpy with module context should be eliminated"
        );
        let stores: Vec<_> = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .collect();
        assert_eq!(stores.len(), 0, "read-only rodata slot forwarding leaves 0 stack stores");

        // When the stack slot IS mutated (e.g. a second field is written after the memcpy),
        // read-only forwarding cannot eliminate the slot, so Case 1 narrows the 32B rodata
        // memcpy to a single typed i64 load+store preserving align 8.
        let mut mb_mut = ModuleBuilder::new(TargetSpec::host());
        let src_data_mut = mb_mut.add_data("src32_mut", 8, DataSection::Rodata, src_bytes.clone());
        let fid_mut = mb_mut.declare_function(
            "case1_narrow_mut",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_mut.build_function(fid_mut);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let dst_slot = fb.create_slot(32, 8);
            let dst = fb.addr_of_slot(dst_slot);
            let src = fb.addr_of_data(src_data_mut);
            let len = fb.const_int(TypeId::I64, 32);
            let off8 = fb.const_int(TypeId::I64, 8);
            let dst_f1 = fb.ptr_offset(dst, off8);
            let one = fb.const_int(TypeId::I64, 1);
            fb.lifetime_start(dst_slot);
            fb.memcpy(dst, src, len, 8, false);
            fb.store(dst_f1, one, 8);
            let field0 = fb.load(dst, TypeId::I64, 8);
            let field1 = fb.load(dst_f1, TypeId::I64, 8);
            let sum = fb.add(field0, field1);
            fb.lifetime_end(dst_slot);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module_mut = mb_mut.finish();
        let after_mut = run_with_module_and_diff_check(&module_mut, fid_mut, &[]);
        let fm = after_mut.defined_func(fid_mut).unwrap();
        assert!(
            !fm.block_insts(BlockId::new(0))
                .any(|iid| fm.insts[iid.index()].op == Opcode::Memcpy),
            "mutated 32B rodata memcpy should still narrow to single i64 load+store"
        );
        let mut_stores: Vec<_> = fm
            .block_insts(BlockId::new(0))
            .filter(|&iid| fm.insts[iid.index()].op == Opcode::Store)
            .collect();
        assert_eq!(mut_stores.len(), 2, "expected 1 narrowed i64 store + 1 explicit store");
        let st_ops = fm.inst_raw_operands(&fm.insts[mut_stores[0].index()]);
        assert_eq!(fm.value_type(ValueId::new(st_ops[1])), Some(TypeId::I64));
        assert_eq!(st_ops[2], 8, "alignment 8 must be preserved");
    }

    #[test]
    fn case2_overwritten_prefix_narrows_memcpy_to_suffix() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let mut src_bytes = vec![0u8; 16];
        src_bytes[0..8].copy_from_slice(&0xDEAD_BEEF_0000_0001u64.to_le_bytes());
        src_bytes[8..16].copy_from_slice(&0xCAFE_BABE_1234_5678u64.to_le_bytes());
        let src_data = mb.add_data("src16", 8, DataSection::Rodata, src_bytes);
        let dst_data = mb.add_data("dst16", 8, DataSection::Data, vec![0u8; 16]);

        let fid = mb.declare_function(
            "case2",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let replacement = fb.param(0);

            let dst = fb.addr_of_data(dst_data);
            let src = fb.addr_of_data(src_data);
            let len = fb.const_int(TypeId::I64, 16);

            // Copy 16 bytes, then immediately overwrite bytes [0..8).
            fb.memcpy(dst, src, len, 8, false);
            fb.store(dst, replacement, 8);

            let c8 = fb.const_int(TypeId::I64, 8);
            let dst_hi = fb.ptr_offset(dst, c8);
            let hi = fb.load(dst_hi, TypeId::I64, 8);
            let lo = fb.load(dst, TypeId::I64, 8);
            let sum = fb.add(lo, hi);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();

        let after_no_mod = diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[InterpValue::i64(42)],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("Case 2 overwritten prefix narrowing must pass diff_check_pass");
        let f_no_mod = after_no_mod.defined_func(fid).unwrap();
        assert_eq!(
            block_memcpy_lens_and_aligns(f_no_mod, BlockId::new(0)),
            vec![(8, 8)],
            "16B memcpy without module context should narrow to an 8B suffix memcpy"
        );

        let after_ro = run_with_module_and_diff_check(&module, fid, &[InterpValue::i64(42)]);
        let f = after_ro.defined_func(fid).unwrap();
        let has_memcpy = f
            .block_insts(BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy);
        assert!(
            !has_memcpy,
            "16B rodata memcpy with overwritten 8B prefix should narrow to single 8B suffix load+store"
        );
    }

    #[test]
    fn volatile_memcpy_is_never_narrowed() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let src_data = mb.add_data("vsrc", 8, DataSection::Rodata, vec![7u8; 32]);
        let fid = mb.declare_function("vol", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let dst_slot = fb.create_slot(32, 8);
            let dst = fb.addr_of_slot(dst_slot);
            let src = fb.addr_of_data(src_data);
            let len = fb.const_int(TypeId::I64, 32);

            fb.memcpy(dst, src, len, 8, true);
            let v = fb.load(dst, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("volatile memcpy must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        let has_volatile_memcpy = f.block_insts(BlockId::new(0)).any(|iid| {
            let inst = f.insts[iid.index()];
            inst.op == Opcode::Memcpy && inst.flags.contains(InstFlags::VOLATILE)
        });
        assert!(
            has_volatile_memcpy,
            "VOLATILE memcpy must NEVER be narrowed or dropped"
        );
    }

    #[test]
    fn more_than_four_live_chunks_rejects_narrowing() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let mut src_bytes = vec![0u8; 64];
        for (i, b) in src_bytes.iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(1);
        }
        let src_data = mb.add_data("src64", 8, DataSection::Rodata, src_bytes);

        let fid = mb.declare_function("reject5", vec![], vec![TypeId::I8], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let dst_slot = fb.create_slot(64, 8);
            let dst = fb.addr_of_slot(dst_slot);
            let src = fb.addr_of_data(src_data);
            let len = fb.const_int(TypeId::I64, 64);

            fb.memcpy(dst, src, len, 8, false);

            // Read 5 disjoint 1-byte offsets (0, 10, 20, 30, 40) -> would require 5 ops (> 4).
            let mut acc = fb.load(dst, TypeId::I8, 1);
            for off in [10u128, 20, 30, 40] {
                let c = fb.const_int(TypeId::I64, off);
                let p = fb.ptr_offset(dst, c);
                let b = fb.load(p, TypeId::I8, 1);
                acc = fb.add(acc, b);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect(">4-op rejection must pass diff_check_pass");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            block_memcpy_lens_and_aligns(f, BlockId::new(0)),
            vec![(64, 8)],
            "narrowing requiring > 4 ops must be rejected cleanly"
        );
    }

    #[test]
    fn b1_wrapping_i32_add_without_nsw_preserves_copied_suffix() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let mut src_bytes = vec![0u8; 16];
        src_bytes[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        src_bytes[8..16].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());
        let src_data = mb.add_data("b1_src", 8, DataSection::Rodata, src_bytes);

        let fid = mb.declare_function("b1_wrap", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let dst_slot = fb.create_slot(16, 8);
            let dst = fb.addr_of_slot(dst_slot);
            let src = fb.addr_of_data(src_data);
            let len = fb.const_int(TypeId::I64, 16);

            fb.lifetime_start(dst_slot);
            fb.memcpy(dst, src, len, 8, false);
            let lo = fb.load(dst, TypeId::I64, 8);

            // Wrapping i32 adds (NO NSW!): 0x7FFF_FFF0 + 0x7FFF_FFF0 + 0x28 wraps in i32
            // to +8 (reading [8..16)), whereas unbounded i128 expansion sums to 2^32 + 8.
            let c1 = fb.const_int(TypeId::I32, 0x7FFF_FFF0);
            let c2 = fb.const_int(TypeId::I32, 0x7FFF_FFF0);
            let c3 = fb.const_int(TypeId::I32, 0x0000_0028);
            let t = fb.add(c1, c2);
            let off = fb.add(t, c3);
            let p_hi = fb.ptr_offset(dst, off);
            let hi = fb.load(p_hi, TypeId::I64, 8);
            fb.lifetime_end(dst_slot);

            let sum = fb.add(lo, hi);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();

        diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("wrapping i32 add without NSW must preserve copy of [8..16)");
        run_with_module_and_diff_check(&module, fid, &[]);
    }

    #[test]
    fn b2_same_block_wide_load_narrowed_memcpy_wide_store_checks_live_links() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let mut src_bytes = vec![0u8; 16];
        src_bytes[0..8].copy_from_slice(&0xAAAA_AAAA_AAAA_AAAAu64.to_le_bytes());
        src_bytes[8..16].copy_from_slice(&0xBBBB_BBBB_BBBB_BBBBu64.to_le_bytes());
        let src_data = mb.add_data("b2_src", 8, DataSection::Rodata, src_bytes);

        let fid = mb.declare_function("b2_live_walk", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let slot_a = fb.create_slot(16, 16);
            let slot_b = fb.create_slot(16, 16);
            let ptr_a = fb.addr_of_slot(slot_a);
            let ptr_b = fb.addr_of_slot(slot_b);
            let src = fb.addr_of_data(src_data);

            let c8 = fb.const_int(TypeId::I64, 8);
            let ptr_a_hi = fb.ptr_offset(ptr_a, c8);
            let init_lo = fb.const_int(TypeId::I64, 0x1111_1111_1111_1111);
            let init_hi = fb.const_int(TypeId::I64, 0x2222_2222_2222_2222);
            fb.store(ptr_a, init_lo, 8);
            fb.store(ptr_a_hi, init_hi, 8);

            // 1. Wide 16B load snapshots `slot_a` BEFORE the memcpy overwrites `slot_a`.
            let wide_val = fb.load(ptr_a, TypeId::V128_I8, 16);
            // 2. Narrowable 16B memcpy overwrites `slot_a` (only [0..8) of `slot_a` is read after).
            let len16 = fb.const_int(TypeId::I64, 16);
            fb.memcpy(ptr_a, src, len16, 8, false);
            // 3. Wide 16B store writes the pre-memcpy snapshot to `slot_b` (only [0..8) read).
            fb.store(ptr_b, wide_val, 16);

            let a0 = fb.load(ptr_a, TypeId::I64, 8);
            let b0 = fb.load(ptr_b, TypeId::I64, 8);
            let sum = fb.add(a0, b0);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();

        // Checks both narrowed-Memcpy insertion (`module = None`) and typed-Store insertion (`Some(&module)`).
        diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("B2: wide Load+Store must not miss newly inserted narrowed Memcpy");
        run_with_module_and_diff_check(&module, fid, &[]);
    }

    #[test]
    fn b3_stack_slot_memcpy_with_uninit_padding_narrows_to_memcpy_without_trap() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let dst_data = mb.add_data("b3_dst", 8, DataSection::Data, vec![0u8; 16]);

        let fid = mb.declare_function("b3_uninit", vec![], vec![TypeId::I8], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            let src_slot = fb.create_slot(16, 8);
            let src = fb.addr_of_slot(src_slot);
            let dst = fb.addr_of_data(dst_data);
            let c8 = fb.const_int(TypeId::I64, 8);
            let src_hi = fb.ptr_offset(src, c8);
            let dst_hi = fb.ptr_offset(dst, c8);

            // Initialize byte 0 and bytes [8..16), leaving padding bytes [1..8) UNINITIALIZED.
            fb.lifetime_start(src_slot);
            let b_val = fb.const_int(TypeId::I8, 0x42);
            let hi_val = fb.const_int(TypeId::I64, 0xCAFE_BABE_1234_5678);
            fb.store(src, b_val, 1);
            fb.store(src_hi, hi_val, 8);

            // Copy all 16 bytes (including uninit padding [1..8)), then overwrite dst[8..16)
            // and load only initialized byte 0.
            let len16 = fb.const_int(TypeId::I64, 16);
            fb.memcpy(dst, src, len16, 8, false);
            let overwrite = fb.const_int(TypeId::I64, 0x9999_8888_7777_6666);
            fb.store(dst_hi, overwrite, 8);
            let out_b = fb.load(dst, TypeId::I8, 1);
            fb.lifetime_end(src_slot);

            fb.ret(&[out_b]);
            fb.finish();
        }
        let module = mb.finish();

        let after = diff_check_pass(
            &module,
            &NarrowCopiesPass,
            fid,
            &[],
            default_cfg(),
            InterpConfig::default(),
        )
        .expect("B3: stack-slot memcpy with uninit padding must remain 100% defined");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            block_memcpy_lens_and_aligns(f, BlockId::new(0)),
            vec![(8, 8)],
            "stack-slot memcpy must narrow to an 8B memcpy (never typed i64 load over uninit padding)"
        );

        // Even with `Some(&module)`, a stack-slot source must STILL emit narrowed Memcpy.
        let after_with_mod = run_with_module_and_diff_check(&module, fid, &[]);
        let f_mod = after_with_mod.defined_func(fid).unwrap();
        assert_eq!(
            block_memcpy_lens_and_aligns(f_mod, BlockId::new(0)),
            vec![(8, 8)],
            "stack-slot memcpy with Some(&module) must still emit narrowed 8B memcpy"
        );
    }

    #[test]
    fn fast_skips_dynamic_len_memcpy_and_slotless_lone_load_store() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let dyn_mc = mb.declare_function(
            "dyn_mc",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(dyn_mc);
            let dst = fb.param(0);
            let src = fb.param(1);
            let len = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.memcpy(dst, src, len, 8, false);
            fb.ret(&[]);
            fb.finish();
        }
        let lone_ls = mb.declare_function(
            "lone_ls",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(lone_ls);
            let dst = fb.param(0);
            let src = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.load(src, TypeId::I64, 8);
            fb.store(dst, v, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = default_cfg();
        for fid in [dyn_mc, lone_ls] {
            let mut fcache = FunctionAnalysisCache::new();
            let preserved = NarrowCopiesPass
                .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut fcache)
                .unwrap();
            assert_eq!(preserved, PreservedAnalyses::ALL);
        }
    }

    #[test]
    fn propagate_slots_split_borrow_merges_both_directions() {
        let mut val_slots = vec![
            vec![SlotId::new(1), SlotId::new(3)],
            vec![SlotId::new(2), SlotId::new(3)],
        ];
        assert!(propagate_slots(&mut val_slots, ValueId::new(0), 1));
        assert_eq!(val_slots[1], vec![SlotId::new(2), SlotId::new(3), SlotId::new(1)]);
        assert!(!propagate_slots(&mut val_slots, ValueId::new(0), 1));
        assert!(propagate_slots(&mut val_slots, ValueId::new(1), 0));
        assert_eq!(val_slots[0], vec![SlotId::new(1), SlotId::new(3), SlotId::new(2)]);
    }

    #[test]
    fn eliminates_large_rodata_to_stack_memcpy_over_64kb_and_relro() {
        const BIG_LEN: usize = 68_000;
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let mut bytes = vec![0u8; BIG_LEN];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        let ro_big = mb.add_data("ENTITIES", 8, DataSection::Rodata, bytes);
        let fid = mb.declare_function(
            "scan_entity_like",
            vec![TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let idx = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let slot = fb.create_slot(BIG_LEN as u32, 8);
            let dst = fb.addr_of_slot(slot);
            let src = fb.addr_of_data(ro_big);
            let len = fb.const_int(TypeId::I64, BIG_LEN as u128);
            fb.lifetime_start(slot);
            fb.memcpy(dst, src, len, 8, false);
            let p = fb.ptr_offset(dst, idx);
            let out = fb.load(p, TypeId::I8, 1);
            fb.lifetime_end(slot);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        let after = run_with_module_and_diff_check(&module, fid, &[InterpValue::i64(12345)]);
        let f = after.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Memcpy | Opcode::AddrOfSlot)),
            "68KB rodata->stack memcpy and AddrOfSlot must be eliminated"
        );
        assert!(
            f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::AddrOfGlobal),
            "reads must be rewritten directly to AddrOfGlobal"
        );

        // Relocated immutable `.rodata` (DataRelRo equivalent) must also be eliminated.
        let mut mb2 = ModuleBuilder::new(TargetSpec::host());
        let target_ro = mb2.add_data("target_str", 1, DataSection::Rodata, b"hello".to_vec());
        let rel_ro = mb2.add_data("relro_tbl", 8, DataSection::Rodata, vec![0u8; 16]);
        mb2.add_data_reloc(rel_ro, 0, wz_ir::GlobalRef::Data(target_ro), 0);
        let fid2 = mb2.declare_function("relro_copy", vec![], vec![TypeId::I8], CallingConv::Rust);
        {
            let mut fb = mb2.build_function(fid2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let slot = fb.create_slot(16, 8);
            let dst = fb.addr_of_slot(slot);
            let src = fb.addr_of_data(rel_ro);
            let len = fb.const_int(TypeId::I64, 16);
            fb.memcpy(dst, src, len, 8, false);
            let p = fb.load(dst, TypeId::PTR, 8);
            let v = fb.load(p, TypeId::I8, 1);
            fb.ret(&[v]);
            fb.finish();
        }
        let mod2 = mb2.finish();
        let after2 = run_with_module_and_diff_check(&mod2, fid2, &[]);
        let f2 = after2.defined_func(fid2).unwrap();
        assert!(
            !f2.block_insts(BlockId::new(0))
                .any(|iid| f2.insts[iid.index()].op == Opcode::Memcpy),
            "relocated immutable .rodata->stack memcpy must be eliminated"
        );
    }

    #[test]
    fn rodata_stack_memcpy_elimination_rejects_mutated_before_init_or_underaligned() {
        // 1. Slot mutated by Store must NOT forward to rodata.
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let ro = mb.add_data("ro_mut", 8, DataSection::Rodata, vec![1u8; 16]);
        let fid = mb.declare_function("mut_slot", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let slot = fb.create_slot(16, 8);
            let dst = fb.addr_of_slot(slot);
            let src = fb.addr_of_data(ro);
            let len = fb.const_int(TypeId::I64, 16);
            fb.memcpy(dst, src, len, 8, false);
            fb.store(dst, x, 8);
            let v = fb.load(dst, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let mod1 = mb.finish();
        let after1 = run_with_module_and_diff_check(&mod1, fid, &[InterpValue::i64(77)]);
        assert!(
            after1
                .defined_func(fid)
                .unwrap()
                .block_insts(BlockId::new(0))
                .any(|iid| after1.defined_func(fid).unwrap().insts[iid.index()].op == Opcode::AddrOfSlot),
            "mutated stack slot must NOT be rewritten to AddrOfGlobal"
        );

        // 2. Under-aligned rodata (`data.align = 4 < load align = 8`) must NOT be forwarded.
        let mut mb2 = ModuleBuilder::new(TargetSpec::host());
        let ro_align4 = mb2.add_data("ro_a4", 4, DataSection::Rodata, vec![2u8; 16]);
        let fid2 = mb2.declare_function("underalign", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb2.build_function(fid2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let slot = fb.create_slot(16, 8);
            let dst = fb.addr_of_slot(slot);
            let src = fb.addr_of_data(ro_align4);
            let len = fb.const_int(TypeId::I64, 16);
            fb.memcpy(dst, src, len, 4, false);
            let v = fb.load(dst, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let mod2 = mb2.finish();
        let after2 = run_with_module_and_diff_check(&mod2, fid2, &[]);
        assert!(
            after2
                .defined_func(fid2)
                .unwrap()
                .block_insts(BlockId::new(0))
                .any(|iid| after2.defined_func(fid2).unwrap().insts[iid.index()].op == Opcode::AddrOfSlot),
            "under-aligned .rodata must NOT replace an 8B-aligned Load on a stack slot"
        );
    }
}
