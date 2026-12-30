//! Folds `Box::new`/`Arc::new`-style zero-initialized stack-to-heap copies into `___rust_alloc_zeroed`.
//!
//! Recognizes `alloc_ptr = ___rust_alloc(alloc_sz, al)` followed by
//! `Memcpy(alloc_ptr + dst_off, slot_addr(%s), copy_len)` (`copy_len >= 64`,
//! `0 <= dst_off <= 64`, `dst_off + copy_len <= alloc_sz`) where `%s` (and any local helper slots copied
//! into `%s`) starts freshly uninitialized in the local window, is dead immediately after the
//! copy (via `LifetimeEnd(%s)` or whole-function deadness), receives zero `Memset`s / zero
//! `Store`s / zero-covered intra- or sub-slot `Memcpy`s totaling `>= const_N / 2` bytes, and
//! has at most 32 surviving non-zero scalar/vector `Store`s.
//!
//! Rewrites `___rust_alloc` -> `___rust_alloc_zeroed`, emits only the surviving non-zero
//! `Store`s directly onto `alloc_ptr + off`, and deletes the `Memcpy` and all dead writes
//! into the staging slot(s).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode,
    SlotId, TypeId, ValueFlags, ValueId,
};

use super::path_is_clean_for_zeroed_fold;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, for_each_inst_value_use, insert_const_int_before,
    mask_bits, sign_extend_bits,
};

/// Minimum constant payload copy size (in bytes) to fold a staging-slot copy into `alloc_zeroed`.
const MIN_BOX_ZERO_BYTES: u64 = 64;
/// Maximum constant destination byte offset from `alloc_ptr` (e.g. `ArcInner` 16B header).
const MAX_DST_PAYLOAD_OFF: u64 = 64;
/// Maximum number of surviving non-zero scalar/vector stores replayed directly into `alloc_ptr`.
const MAX_NONZERO_STORES: usize = 32;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SlotOrigin {
    Exact(SlotId, i64),
    Unknown(SlotId),
    Multiple,
}

impl SlotOrigin {
    fn slot(self) -> Option<SlotId> {
        match self {
            Self::Exact(s, _) | Self::Unknown(s) => Some(s),
            Self::Multiple => None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct NonZeroWrite {
    off: u64,
    size: u64,
    val: ValueId,
    align: u32,
}

#[derive(Default)]
struct SlotTrack {
    fresh: bool,
    tainted: bool,
    /// Block and instruction index where `fresh` began (`LifetimeStart`), if any.
    lifetime_start: Option<(usize, usize)>,
    /// Sorted, merged, non-overlapping `[lo, hi)` ranges proven to hold all-zero bytes.
    zero_ranges: Vec<(u64, u64)>,
    /// Surviving non-zero scalar/vector stores in program order.
    nonzero: Vec<NonZeroWrite>,
    /// Void write instructions into this slot inside the current window to delete on fold.
    ops_to_delete: Vec<InstId>,
    /// Helper slots whose bytes were copied into this slot inside the current window.
    deps: Vec<SlotId>,
}

impl SlotTrack {
    fn reset_fresh(&mut self, bidx: usize, pos: usize) {
        self.fresh = true;
        self.tainted = false;
        self.lifetime_start = Some((bidx, pos));
        self.zero_ranges.clear();
        self.nonzero.clear();
        self.ops_to_delete.clear();
        self.deps.clear();
    }

    fn add_zero_range(&mut self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        self.zero_ranges.push((lo, hi));
        self.zero_ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.zero_ranges.len());
        for (a, b) in self.zero_ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && a <= last.1
            {
                if b > last.1 {
                    last.1 = b;
                }
            } else {
                merged.push((a, b));
            }
        }
        self.zero_ranges = merged;
    }

    fn subtract_zero_range(&mut self, lo: u64, hi: u64) {
        if lo >= hi || self.zero_ranges.is_empty() {
            return;
        }
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(self.zero_ranges.len() + 1);
        for &(a, b) in &self.zero_ranges {
            if b <= lo || a >= hi {
                out.push((a, b));
            } else {
                if a < lo {
                    out.push((a, lo));
                }
                if hi < b {
                    out.push((hi, b));
                }
            }
        }
        self.zero_ranges = out;
    }

    /// Removes any prior non-zero writes completely covered by `[lo, hi)`.
    /// Returns `false` if a partial overlap occurs (caller should taint the slot).
    fn kill_covered_nonzero(&mut self, lo: u64, hi: u64) -> bool {
        for w in &self.nonzero {
            let w_hi = w.off.saturating_add(w.size);
            let overlaps = w.off < hi && lo < w_hi;
            let covered = lo <= w.off && w_hi <= hi;
            if overlaps && !covered {
                return false;
            }
        }
        self.nonzero
            .retain(|w| !(lo <= w.off && w.off.saturating_add(w.size) <= hi));
        true
    }

    fn has_nonzero_overlap(&self, lo: u64, hi: u64) -> bool {
        self.nonzero
            .iter()
            .any(|w| w.off < hi && lo < w.off.saturating_add(w.size))
    }

    /// Copies proven-zero sub-intervals of `src_ranges` intersecting `[src_lo, src_lo + len)`
    /// into `[dst_lo, dst_lo + len)`.
    fn copy_zero_subranges(&mut self, src_ranges: &[(u64, u64)], src_lo: u64, dst_lo: u64, len: u64) {
        let src_hi = src_lo.saturating_add(len);
        for &(a, b) in src_ranges {
            let ilo = a.max(src_lo);
            let ihi = b.min(src_hi);
            if ilo < ihi {
                let d_lo = dst_lo + (ilo - src_lo);
                let d_hi = dst_lo + (ihi - src_lo);
                self.add_zero_range(d_lo, d_hi);
            }
        }
    }

    fn zero_bytes_in(&self, limit: u64) -> u64 {
        let mut total = 0u64;
        for &(a, b) in &self.zero_ranges {
            let lo = a.min(limit);
            let hi = b.min(limit);
            total = total.saturating_add(hi.saturating_sub(lo));
        }
        total
    }
}

/// Verified stack-to-heap zeroed-box fold ready to apply to `module.functions[func_idx]`.
pub(super) struct BoxZeroFold {
    pub(super) func_idx: usize,
    pub(super) alloc_iid: InstId,
    pub(super) alloc_fid: FuncId,
    alloc_ptr: ValueId,
    alloc_align: u32,
    dst_off: u64,
    copy_iid: InstId,
    nonzero: Vec<NonZeroWrite>,
    dead_insts: Vec<InstId>,
}

fn is_known_zero_value(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstInt => {
            let Some(bits) = meta.ty.int_bits() else {
                return false;
            };
            matches!(
                func.aux_consts.get(inst.ops_start as usize),
                Some(ConstData::Int(c)) if mask_bits(*c, bits) == 0
            )
        }
        Opcode::ConstFloat => matches!(
            func.aux_consts.get(inst.ops_start as usize),
            Some(ConstData::Float(bits)) if *bits == 0
        ),
        Opcode::ConstVec => matches!(
            func.aux_consts.get(inst.ops_start as usize),
            Some(ConstData::Vec { bytes, len })
                if (*len as usize) <= bytes.len()
                    && bytes[..(*len as usize)].iter().all(|&b| b == 0)
        ),
        _ => false,
    }
}

/// Computes `SlotOrigin` for every `ValueId` in `func` via a small bounded fixpoint.
fn trace_slot_origins(func: &Function) -> Vec<Option<SlotOrigin>> {
    let mut origins: Vec<Option<SlotOrigin>> = vec![None; func.values.len()];
    let mut inst_order: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::AddrOfSlot {
                if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                    let s = SlotId::new(raw);
                    if s.index() < func.slots.len() {
                        origins[inst.result.index()] = Some(SlotOrigin::Exact(s, 0));
                    }
                }
            } else if matches!(
                inst.op,
                Opcode::Bitcast
                    | Opcode::PtrOffset
                    | Opcode::PtrToInt
                    | Opcode::IntToPtr
                    | Opcode::Select
                    | Opcode::Phi
            ) {
                inst_order.push(iid);
            }
        }
    }

    let merge = |a: Option<SlotOrigin>, b: Option<SlotOrigin>| -> Option<SlotOrigin> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) if x == y => Some(x),
            (Some(x), Some(y)) => match (x.slot(), y.slot()) {
                (Some(sx), Some(sy)) if sx == sy => Some(SlotOrigin::Unknown(sx)),
                _ => Some(SlotOrigin::Multiple),
            },
        }
    };

    for _ in 0..8 {
        let mut changed = false;
        for &iid in &inst_order {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            let next = match inst.op {
                Opcode::Bitcast => ops.first().and_then(|&w| origins[ValueId::new(w).index()]),
                Opcode::PtrOffset if ops.len() >= 2 => {
                    match origins[ValueId::new(ops[0]).index()] {
                        Some(SlotOrigin::Exact(s, base)) => {
                            if let Some((bits, width)) = const_int_of(func, ValueId::new(ops[1])) {
                                let delta = sign_extend_bits(bits, width);
                                let sum = i128::from(base) + delta;
                                match i64::try_from(sum) {
                                    Ok(off) => Some(SlotOrigin::Exact(s, off)),
                                    Err(_) => Some(SlotOrigin::Unknown(s)),
                                }
                            } else {
                                Some(SlotOrigin::Unknown(s))
                            }
                        }
                        other => other,
                    }
                }
                Opcode::PtrToInt | Opcode::IntToPtr => ops
                    .first()
                    .and_then(|&w| origins[ValueId::new(w).index()])
                    .map(|o| match o.slot() {
                        Some(s) => SlotOrigin::Unknown(s),
                        None => SlotOrigin::Multiple,
                    }),
                Opcode::Select if ops.len() >= 3 => {
                    let m = merge(
                        origins[ValueId::new(ops[1]).index()],
                        origins[ValueId::new(ops[2]).index()],
                    );
                    m.map(|o| match o.slot() {
                        Some(s) => SlotOrigin::Unknown(s),
                        None => SlotOrigin::Multiple,
                    })
                }
                Opcode::Phi => {
                    let mut acc = None;
                    func.for_each_phi_incoming(&inst, |_, v| {
                        acc = merge(acc, origins[v.index()]);
                    });
                    acc.map(|o| match o.slot() {
                        Some(s) => SlotOrigin::Unknown(s),
                        None => SlotOrigin::Multiple,
                    })
                }
                _ => None,
            };
            if next != origins[inst.result.index()] {
                origins[inst.result.index()] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    origins
}

/// Returns `true` if `inst` is a pure address calculation (no memory access or side effect).
#[inline]
fn is_pure_addr_op(op: Opcode) -> bool {
    matches!(op, Opcode::AddrOfSlot | Opcode::Bitcast | Opcode::PtrOffset)
}

/// Returns `true` if `bb` terminates in `Unreachable` (or a single-succ chain to `Unreachable`)
/// without reading/escaping any slot in `slots`.
fn oom_branch_is_clean(
    func: &Function,
    cfg: &CfgInfo,
    start: BlockId,
    origins: &[Option<SlotOrigin>],
    slots: &FxHashSet<SlotId>,
) -> bool {
    let mut seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut stack = vec![start];
    while let Some(bb) = stack.pop() {
        if !seen.insert(bb) || seen.len() > 8 {
            return false;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut touches = false;
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                if let Some(&raw) = func.inst_raw_operands(&inst).first()
                    && slots.contains(&SlotId::new(raw))
                {
                    touches = true;
                }
            } else if !is_pure_addr_op(inst.op) {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(o) = origins[v.index()] {
                        match o.slot() {
                            Some(s) if slots.contains(&s) => touches = true,
                            None => touches = true,
                            _ => {}
                        }
                    }
                });
            }
            if touches {
                return false;
            }
        }
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        match func.insts[last.index()].op {
            Opcode::Unreachable | Opcode::Trap => {}
            Opcode::Jump | Opcode::Branch => {
                for &s in cfg.succs(bb) {
                    stack.push(s);
                }
            }
            _ => return false,
        }
    }
    true
}

/// Peels `Bitcast` and constant-offset `PtrOffset` chains from `v`, returning
/// `(base_ptr, non_negative_byte_offset)`.
fn peel_ptr_const_offset(func: &Function, mut v: ValueId) -> Option<(ValueId, u64)> {
    let mut off: i128 = 0;
    for _ in 0..6 {
        let Some(meta) = func.value_meta(v) else { break };
        if meta.flags.contains(ValueFlags::IS_PARAM) { break; }
        let Some(def) = func.insts.get(meta.def as usize) else { break };
        let ops = func.inst_raw_operands(def);
        match def.op {
            Opcode::Bitcast
                if !ops.is_empty() && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) =>
            {
                v = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let Some((bits, width)) = const_int_of(func, ValueId::new(ops[1])) else { break };
                off = off.checked_add(sign_extend_bits(bits, width))?;
                v = ValueId::new(ops[0]);
            }
            _ => break,
        }
    }
    u64::try_from(off).ok().map(|u| (v, u))
}

fn is_null_or_zero(func: &Function, v: ValueId) -> bool {
    if is_known_zero_value(func, v) { return true; }
    let Some(meta) = func.value_meta(v) else { return false };
    !meta.flags.contains(ValueFlags::IS_PARAM)
        && func.insts.get(meta.def as usize).is_some_and(|inst| {
            inst.op == Opcode::IntToPtr
                && func.inst_raw_operands(inst).first()
                    .is_some_and(|&raw| is_known_zero_value(func, ValueId::new(raw)))
        })
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AllocPtrDerive { Exact(i64), NullCheckInt, Unknown }

/// Strict soundness check for offset-payload (`Arc::new`) and partial-copy folds:
/// allows only null-check `ICmp`s, pure address derivations, and non-volatile scalar/vector
/// `Store`s to `alloc_ptr + off` strictly disjoint from `[dst_off, copy_end)`.
#[allow(clippy::too_many_arguments)]
fn path_is_clean_for_offset_box_fold(
    func: &Function,
    ptr_bytes: u32,
    alloc_loc: (BlockId, InstId),
    copy_loc: (BlockId, InstId),
    alloc_ptr: ValueId,
    alloc_sz: u64,
    copy_range: (u64, u64),
    between: &FxHashSet<BlockId>,
    shim_markers: &FxHashSet<FuncId>,
) -> bool {
    let ((alloc_bb, alloc_iid), (copy_bb, copy_iid), (dst_off, copy_end)) =
        (alloc_loc, copy_loc, copy_range);
    let mut derived: FxHashMap<ValueId, AllocPtrDerive> = FxHashMap::default();
    derived.insert(alloc_ptr, AllocPtrDerive::Exact(0));
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in between {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || inst.op == Opcode::ICmp { continue; }
                let mut uses_d = false;
                for_each_inst_value_use(func, &inst, |v| uses_d |= derived.contains_key(&v));
                if !uses_d { continue; }
                let ops = func.inst_raw_operands(&inst);
                let next = match inst.op {
                    Opcode::Bitcast
                        if !ops.is_empty()
                            && func.value_type(inst.result) == Some(TypeId::PTR)
                            && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) =>
                    {
                        match derived.get(&ValueId::new(ops[0])) {
                            Some(&AllocPtrDerive::Exact(off)) => AllocPtrDerive::Exact(off),
                            _ => AllocPtrDerive::Unknown,
                        }
                    }
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        let (base, off_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                        if !derived.contains_key(&off_v)
                            && let Some(&AllocPtrDerive::Exact(base_off)) = derived.get(&base)
                            && let Some((bits, width)) = const_int_of(func, off_v)
                        {
                            let sum = i128::from(base_off) + sign_extend_bits(bits, width);
                            i64::try_from(sum).map_or(AllocPtrDerive::Unknown, AllocPtrDerive::Exact)
                        } else {
                            AllocPtrDerive::Unknown
                        }
                    }
                    Opcode::PtrToInt
                        if !ops.is_empty()
                            && derived.get(&ValueId::new(ops[0])) == Some(&AllocPtrDerive::Exact(0)) =>
                    {
                        AllocPtrDerive::NullCheckInt
                    }
                    _ => AllocPtrDerive::Unknown,
                };
                if derived.get(&inst.result) != Some(&next) {
                    derived.insert(inst.result, next);
                    changed = true;
                }
            }
        }
    }
    for &bb in between {
        let mut active = bb != alloc_bb;
        for iid in func.block_insts(bb) {
            if bb == alloc_bb && iid == alloc_iid { active = true; continue; }
            if bb == copy_bb && iid == copy_iid { break; }
            if !active { continue; }
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            let mut uses_d = false;
            for_each_inst_value_use(func, &inst, |v| uses_d |= derived.contains_key(&v));
            match inst.op {
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall => {
                    let is_shim = !uses_d
                        && matches!(inst.op, Opcode::Call | Opcode::Invoke)
                        && func.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                            matches!(cd.target, CallTarget::Direct(cid) if shim_markers.contains(&cid))
                        });
                    if !is_shim { return false; }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::AtomicLoad
                | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::Fence => return false,
                _ if !uses_d => {}
                Opcode::Bitcast if !ops.is_empty()
                    && func.value_type(inst.result) == Some(TypeId::PTR)
                    && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) => {}
                Opcode::PtrOffset if ops.len() >= 2 && !derived.contains_key(&ValueId::new(ops[1])) => {}
                Opcode::PtrToInt if !ops.is_empty()
                    && derived.get(&ValueId::new(ops[0])) == Some(&AllocPtrDerive::Exact(0)) => {}
                Opcode::ICmp => {
                    if ops.len() < 2
                        || !matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                    { return false; }
                    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    let ok = |a: ValueId, b: ValueId| {
                        matches!(derived.get(&a), Some(AllocPtrDerive::Exact(0) | AllocPtrDerive::NullCheckInt))
                            && !derived.contains_key(&b) && is_null_or_zero(func, b)
                    };
                    if !ok(lhs, rhs) && !ok(rhs, lhs) { return false; }
                }
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 { return false; }
                    let (dst_p, val) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if derived.contains_key(&val) { return false; }
                    let Some(&AllocPtrDerive::Exact(off)) = derived.get(&dst_p) else { return false };
                    let Some(ty_sz) = func.value_type(val)
                        .and_then(|t| t.byte_size(ptr_bytes)).map(u64::from).filter(|&s| s > 0)
                    else { return false };
                    let Ok(lo) = u64::try_from(off) else { return false };
                    let Some(hi) = lo.checked_add(ty_sz) else { return false };
                    if hi > alloc_sz || (lo < copy_end && dst_off < hi) { return false; }
                }
                _ => return false,
            }
        }
    }
    true
}

struct BoxCopyCand {
    copy_bb: BlockId,
    copy_iid: InstId,
    alloc_iid: InstId,
    alloc_fid: FuncId,
    alloc_ptr: ValueId,
    alloc_sz: u64,
    alloc_align: u32,
    dst_off: u64,
    copy_len: u64,
    copy_src: ValueId,
}

/// Scans `func` for `___rust_alloc(alloc_sz, al)` + `Memcpy(alloc_ptr + dst_off, &slot, copy_len)`
/// folds where `slot` is zero-initialized on the stack with `<= MAX_NONZERO_STORES` non-zero writes.
pub(super) fn find_box_zero_folds(
    func_idx: usize,
    func: &Function,
    ptr_bytes: u32,
    alloc_fids: &FxHashMap<FuncId, String>,
    shim_markers: &FxHashSet<FuncId>,
    used_allocs: &mut FxHashSet<InstId>,
) -> Vec<BoxZeroFold> {
    if func.slots.is_empty() || func.blocks.is_empty() || func.aux_calls.is_empty() {
        return Vec::new();
    }

    // Fast pre-scan: collect candidate `Memcpy(alloc_ptr + dst_off, src, const_N)` instructions.
    let mut candidates: Vec<BoxCopyCand> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 4 {
                continue;
            }
            let Some(len) =
                const_int_of(func, ValueId::new(ops[2])).and_then(|(c, _)| u64::try_from(c).ok())
            else {
                continue;
            };
            if len < MIN_BOX_ZERO_BYTES {
                continue;
            }
            let Some((dst, dst_off)) = peel_ptr_const_offset(func, ValueId::new(ops[0])) else {
                continue;
            };
            if dst_off > MAX_DST_PAYLOAD_OFF {
                continue;
            }
            let Some(meta) = func.value_meta(dst) else {
                continue;
            };
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let alloc_iid = InstId::new(meta.def);
            if used_allocs.contains(&alloc_iid) || alloc_iid.index() >= func.insts.len() {
                continue;
            }
            let alloc_inst = func.insts[alloc_iid.index()];
            if !matches!(alloc_inst.op, Opcode::Call | Opcode::Invoke)
                || alloc_inst.result != dst
            {
                continue;
            }
            let Some(cd) = func.aux_calls.get(alloc_inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(alloc_fid) = cd.target else {
                continue;
            };
            if !alloc_fids.contains_key(&alloc_fid) {
                continue;
            }
            let aops = func.inst_raw_operands(&alloc_inst);
            let arg_start = if alloc_inst.op == Opcode::Invoke { 2 } else { 0 };
            let Some(args) = aops.get(arg_start..) else {
                continue;
            };
            if args.len() != 2 {
                continue;
            }
            let Some(alloc_sz) =
                const_int_of(func, ValueId::new(args[0])).and_then(|(c, _)| u64::try_from(c).ok())
            else {
                continue;
            };
            if dst_off.checked_add(len).is_none_or(|end| end > alloc_sz) {
                continue;
            }
            let alloc_align = const_int_of(func, ValueId::new(args[1]))
                .and_then(|(c, _)| u32::try_from(c).ok())
                .filter(|&a| a.is_power_of_two())
                .unwrap_or(1);
            candidates.push(BoxCopyCand {
                copy_bb: bb,
                copy_iid: iid,
                alloc_iid,
                alloc_fid,
                alloc_ptr: dst,
                alloc_sz,
                alloc_align,
                dst_off,
                copy_len: len,
                copy_src: ValueId::new(ops[1]),
            });
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let origins = trace_slot_origins(func);

    // Precompute non-pure-addr use locations per slot across the whole function so we can
    // check whole-function deadness / pre-window writes in O(uses_of_slot).
    let mut slot_non_pure_uses: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); func.slots.len()];
    let mut has_multiple_origin_use = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if is_pure_addr_op(inst.op) {
                continue;
            }
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                continue;
            }
            let mut touched: Vec<SlotId> = Vec::new();
            for_each_inst_value_use(func, &inst, |v| {
                if let Some(o) = origins[v.index()] {
                    match o.slot() {
                        Some(s) => {
                            if !touched.contains(&s) {
                                touched.push(s);
                            }
                        }
                        None => has_multiple_origin_use = true,
                    }
                }
            });
            for s in touched {
                slot_non_pure_uses[s.index()].push((bb, iid));
            }
        }
    }

    let mut out = Vec::new();
    let mut used_copies: FxHashSet<InstId> = FxHashSet::default();

    for BoxCopyCand {
        copy_bb,
        copy_iid,
        alloc_iid,
        alloc_fid,
        alloc_ptr,
        alloc_sz,
        alloc_align,
        dst_off,
        copy_len,
        copy_src,
    } in candidates
    {
        if used_allocs.contains(&alloc_iid) || used_copies.contains(&copy_iid) {
            continue;
        }
        let Some(SlotOrigin::Exact(dst_slot, 0)) = origins[copy_src.index()] else {
            continue;
        };
        if func.slots[dst_slot.index()].scalable
            || u64::from(func.slots[dst_slot.index()].size) < copy_len
        {
            continue;
        }

        let alloc_bb = func.inst_links[alloc_iid.index()].block;
        if !alloc_bb.is_valid() {
            continue;
        }
        let alloc_inst = func.insts[alloc_iid.index()];
        let dom_bb = if alloc_inst.op == Opcode::Invoke {
            let aops = func.inst_raw_operands(&alloc_inst);
            let normal_bb = BlockId::new(aops[0]);
            let unwind_bb = BlockId::new(aops[1]);
            if normal_bb == alloc_bb
                || normal_bb == unwind_bb
                || cfg.preds(normal_bb) != [alloc_bb]
            {
                continue;
            }
            normal_bb
        } else {
            alloc_bb
        };
        if !dom.dominates(dom_bb, copy_bb) {
            continue;
        }
        if alloc_bb == copy_bb {
            let mut seen = false;
            let mut ok = false;
            for id in func.block_insts(alloc_bb) {
                if id == alloc_iid {
                    seen = true;
                } else if id == copy_iid {
                    ok = seen;
                    break;
                }
            }
            if !ok {
                continue;
            }
        }
        let Some(between) = super::collect_between_blocks(func, &cfg, alloc_bb, copy_bb) else {
            continue;
        };
        let copy_end = dst_off + copy_len;
        let path_clean = if dst_off == 0 && copy_len == alloc_sz {
            path_is_clean_for_zeroed_fold(
                func, alloc_bb, alloc_iid, copy_bb, copy_iid, alloc_ptr, &between, shim_markers,
            )
        } else {
            path_is_clean_for_offset_box_fold(
                func,
                ptr_bytes,
                (alloc_bb, alloc_iid),
                (copy_bb, copy_iid),
                alloc_ptr,
                alloc_sz,
                (dst_off, copy_end),
                &between,
                shim_markers,
            )
        };
        if !path_clean {
            continue;
        }

        // Build straight-line window ending at `copy_iid` in `copy_bb`, including `alloc_bb`
        // (and any single-pred/single-succ bridge blocks) to capture pre-alloc slot init.
        let mut window_blocks: Vec<BlockId> = vec![copy_bb];
        let mut include_alloc_bb = false;
        if alloc_bb != copy_bb {
            let mut chain = vec![copy_bb];
            let mut cur = copy_bb;
            while chain.len() < 4 && cfg.preds(cur).len() == 1 {
                let pred = cfg.preds(cur)[0];
                if pred == alloc_bb {
                    chain.push(alloc_bb);
                    chain.reverse();
                    window_blocks = chain;
                    include_alloc_bb = true;
                    break;
                }
                if cfg.succs(pred) != [cur] || chain.contains(&pred) { break; }
                chain.push(pred);
                cur = pred;
            }
        }
        let window_insts: Vec<Vec<InstId>> = window_blocks
            .iter()
            .map(|&bb| func.block_insts(bb).collect())
            .collect();
        let copy_bidx = window_blocks.len() - 1;
        let Some(copy_pos) = window_insts[copy_bidx].iter().position(|&id| id == copy_iid) else {
            continue;
        };

        // Precompute set of instruction IDs inside the window up through `copy_iid` for fast
        // whole-function exclusivity checks.
        let mut in_window_insts: FxHashSet<InstId> = FxHashSet::default();
        for (bidx, list) in window_insts.iter().enumerate() {
            let limit = if bidx == copy_bidx {
                copy_pos + 1
            } else {
                list.len()
            };
            for &id in &list[..limit] {
                in_window_insts.insert(id);
            }
        }

        // Track per-slot state across the window.
        let mut tracks: FxHashMap<SlotId, SlotTrack> = FxHashMap::default();
        let init_fresh = |s: SlotId| -> bool {
            !has_multiple_origin_use
                && !func.slots[s.index()].scalable
                && slot_non_pure_uses[s.index()]
                    .iter()
                    .all(|&(_, use_iid)| in_window_insts.contains(&use_iid))
        };
        let taint_slot = |tracks: &mut FxHashMap<SlotId, SlotTrack>, s: SlotId| {
            let tr = tracks.entry(s).or_default();
            tr.tainted = true;
            tr.fresh = false;
        };

        for (bidx, list) in window_insts.iter().enumerate() {
            let limit = if bidx == copy_bidx {
                copy_pos
            } else {
                list.len()
            };
            for (pos, &iid) in list[..limit].iter().enumerate() {
                let inst = func.insts[iid.index()];
                if is_pure_addr_op(inst.op) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::LifetimeStart => {
                        if let Some(&raw) = ops.first() {
                            let s = SlotId::new(raw);
                            if s.index() < func.slots.len() && !func.slots[s.index()].scalable {
                                tracks.entry(s).or_default().reset_fresh(bidx, pos);
                            }
                        }
                    }
                    Opcode::LifetimeEnd => {
                        if let Some(&raw) = ops.first() {
                            let s = SlotId::new(raw);
                            if s.index() < func.slots.len() {
                                taint_slot(&mut tracks, s);
                            }
                        }
                    }
                    Opcode::Memset if ops.len() >= 3 => {
                        let dst_o = origins[ValueId::new(ops[0]).index()];
                        if let Some(SlotOrigin::Exact(s, off)) = dst_o {
                            let tr = tracks.entry(s).or_insert_with(|| SlotTrack {
                                fresh: init_fresh(s),
                                ..Default::default()
                            });
                            let slot_sz = u64::from(func.slots[s.index()].size);
                            let ok = !inst.flags.contains(InstFlags::VOLATILE)
                                && tr.fresh
                                && !tr.tainted
                                && off >= 0
                                && const_int_of(func, ValueId::new(ops[1]))
                                    .is_some_and(|(c, _)| c == 0)
                                && const_int_of(func, ValueId::new(ops[2]))
                                    .and_then(|(c, _)| u64::try_from(c).ok())
                                    .is_some_and(|len| {
                                        let lo = off as u64;
                                        let Some(hi) = lo.checked_add(len) else {
                                            return false;
                                        };
                                        if hi > slot_sz || !tr.kill_covered_nonzero(lo, hi) {
                                            return false;
                                        }
                                        tr.add_zero_range(lo, hi);
                                        tr.ops_to_delete.push(iid);
                                        true
                                    });
                            if !ok {
                                taint_slot(&mut tracks, s);
                            }
                        } else if let Some(o) = dst_o
                            && let Some(s) = o.slot()
                        {
                            taint_slot(&mut tracks, s);
                        }
                    }
                    Opcode::Store if ops.len() >= 3 => {
                        let dst_o = origins[ValueId::new(ops[0]).index()];
                        let val = ValueId::new(ops[1]);
                        let val_o = origins[val.index()];
                        // Storing a slot address as a value escapes that slot.
                        if let Some(o) = val_o
                            && let Some(vs) = o.slot()
                        {
                            taint_slot(&mut tracks, vs);
                        }
                        if let Some(SlotOrigin::Exact(s, off)) = dst_o {
                            let tr = tracks.entry(s).or_insert_with(|| SlotTrack {
                                fresh: init_fresh(s),
                                ..Default::default()
                            });
                            let slot_sz = u64::from(func.slots[s.index()].size);
                            let ty_sz = func
                                .value_type(val)
                                .and_then(|t| t.byte_size(ptr_bytes))
                                .map(u64::from)
                                .unwrap_or(0);
                            let ok = !inst.flags.contains(InstFlags::VOLATILE)
                                && val_o.is_none()
                                && tr.fresh
                                && !tr.tainted
                                && off >= 0
                                && ty_sz > 0
                                && (off as u64).checked_add(ty_sz).is_some_and(|hi| {
                                    let lo = off as u64;
                                    if hi > slot_sz {
                                        return false;
                                    }
                                    if is_known_zero_value(func, val) {
                                        if !tr.kill_covered_nonzero(lo, hi) {
                                            return false;
                                        }
                                        tr.add_zero_range(lo, hi);
                                        tr.ops_to_delete.push(iid);
                                        true
                                    } else {
                                        if !tr.kill_covered_nonzero(lo, hi)
                                            || tr.nonzero.len() >= MAX_NONZERO_STORES
                                        {
                                            return false;
                                        }
                                        tr.subtract_zero_range(lo, hi);
                                        tr.nonzero.push(NonZeroWrite {
                                            off: lo,
                                            size: ty_sz,
                                            val,
                                            align: ops[2].max(1),
                                        });
                                        tr.ops_to_delete.push(iid);
                                        true
                                    }
                                });
                            if !ok {
                                taint_slot(&mut tracks, s);
                            }
                        } else if let Some(o) = dst_o
                            && let Some(s) = o.slot()
                        {
                            taint_slot(&mut tracks, s);
                        }
                    }
                    Opcode::Memcpy if ops.len() >= 4 => {
                        let dst_o = origins[ValueId::new(ops[0]).index()];
                        let src_o = origins[ValueId::new(ops[1]).index()];
                        match (dst_o, src_o) {
                            (Some(SlotOrigin::Exact(ds, doff)), Some(SlotOrigin::Exact(ss, soff))) => {
                                let len_opt = const_int_of(func, ValueId::new(ops[2]))
                                    .and_then(|(c, _)| u64::try_from(c).ok());
                                let d_slot_sz = u64::from(func.slots[ds.index()].size);
                                let s_slot_sz = u64::from(func.slots[ss.index()].size);
                                tracks.entry(ss).or_insert_with(|| SlotTrack {
                                    fresh: init_fresh(ss),
                                    ..Default::default()
                                });
                                tracks.entry(ds).or_insert_with(|| SlotTrack {
                                    fresh: init_fresh(ds),
                                    ..Default::default()
                                });
                                let src_snapshot = {
                                    let strack = &tracks[&ss];
                                    if !inst.flags.contains(InstFlags::VOLATILE)
                                        && strack.fresh
                                        && !strack.tainted
                                        && doff >= 0
                                        && soff >= 0
                                        && let Some(len) = len_opt
                                        && let Some(dhi) = (doff as u64).checked_add(len)
                                        && let Some(shi) = (soff as u64).checked_add(len)
                                        && dhi <= d_slot_sz
                                        && shi <= s_slot_sz
                                        && !strack.has_nonzero_overlap(soff as u64, shi)
                                        && (ds != ss
                                            || dhi <= soff as u64
                                            || shi <= doff as u64)
                                    {
                                        Some((len, strack.zero_ranges.clone()))
                                    } else {
                                        None
                                    }
                                };
                                let mut ok = false;
                                if let Some((len, src_zeros)) = src_snapshot {
                                    let dlo = doff as u64;
                                    let dhi = dlo + len;
                                    let dtrack = tracks.get_mut(&ds).unwrap();
                                    if dtrack.fresh
                                        && !dtrack.tainted
                                        && dtrack.kill_covered_nonzero(dlo, dhi)
                                    {
                                        dtrack.subtract_zero_range(dlo, dhi);
                                        dtrack.copy_zero_subranges(&src_zeros, soff as u64, dlo, len);
                                        dtrack.ops_to_delete.push(iid);
                                        if ss != ds && !dtrack.deps.contains(&ss) {
                                            dtrack.deps.push(ss);
                                        }
                                        ok = true;
                                    }
                                }
                                if !ok {
                                    taint_slot(&mut tracks, ds);
                                    taint_slot(&mut tracks, ss);
                                }
                            }
                            _ => {
                                if let Some(o) = dst_o
                                    && let Some(s) = o.slot()
                                {
                                    taint_slot(&mut tracks, s);
                                }
                                if let Some(o) = src_o
                                    && let Some(s) = o.slot()
                                {
                                    taint_slot(&mut tracks, s);
                                }
                            }
                        }
                    }
                    _ => {
                        // Any other instruction using a slot value (Load, Call, Memmove, etc.)
                        // taints that slot.
                        for_each_inst_value_use(func, &inst, |v| {
                            if let Some(o) = origins[v.index()]
                                && let Some(s) = o.slot()
                            {
                                taint_slot(&mut tracks, s);
                            }
                        });
                    }
                }
            }
        }

        // Verify `dst_slot` and all transitively depended helper slots are fresh, untainted,
        // have enough proven zero bytes, and are provably dead after `copy_iid`.
        let Some(dst_tr) = tracks.get(&dst_slot) else {
            continue;
        };
        if !dst_tr.fresh
            || dst_tr.tainted
            || dst_tr.zero_bytes_in(copy_len) < copy_len / 2
            || dst_tr
                .nonzero
                .iter()
                .any(|w| w.off.saturating_add(w.size) > copy_len)
        {
            continue;
        }

        // Collect transitive helper slot dependencies.
        let mut all_slots: FxHashSet<SlotId> = FxHashSet::default();
        let mut work = vec![dst_slot];
        let mut deps_ok = true;
        while let Some(s) = work.pop() {
            if !all_slots.insert(s) {
                continue;
            }
            let Some(tr) = tracks.get(&s) else {
                deps_ok = false;
                break;
            };
            if !tr.fresh || tr.tainted {
                deps_ok = false;
                break;
            }
            for &dep in &tr.deps {
                work.push(dep);
            }
        }
        if !deps_ok {
            continue;
        }

        // Verify every slot in `all_slots` is provably dead after `copy_iid`, and if any
        // slot's writes began in `alloc_bb`, the OOM path from `alloc_bb` does not use it.
        let mut needs_oom_check: FxHashSet<SlotId> = FxHashSet::default();
        let mut dead_after_copy = true;
        for &s in &all_slots {
            let tr = &tracks[&s];
            let whole_fn_dead = !has_multiple_origin_use
                && slot_non_pure_uses[s.index()]
                    .iter()
                    .all(|&(_, use_iid)| in_window_insts.contains(&use_iid));
            if whole_fn_dead {
                continue;
            }
            // Otherwise require an explicit `LifetimeStart(s)` in the window AND a matching
            // `LifetimeEnd(s)` in `copy_bb` after `copy_iid` with no intervening use/call.
            let Some((ls_bidx, _)) = tr.lifetime_start else {
                dead_after_copy = false;
                break;
            };
            if include_alloc_bb && ls_bidx == 0 {
                needs_oom_check.insert(s);
            }
            let mut found_le = false;
            for &after_iid in &window_insts[copy_bidx][copy_pos + 1..] {
                let ainst = func.insts[after_iid.index()];
                if ainst.op == Opcode::LifetimeEnd
                    && func
                        .inst_raw_operands(&ainst)
                        .first()
                        .is_some_and(|&raw| SlotId::new(raw) == s)
                {
                    found_le = true;
                    break;
                }
                if is_pure_addr_op(ainst.op) {
                    continue;
                }
                if matches!(
                    ainst.op,
                    Opcode::Call
                        | Opcode::Invoke
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::InlineAsm
                        | Opcode::AtomicLoad
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                ) {
                    break;
                }
                let mut touches = false;
                for_each_inst_value_use(func, &ainst, |v| {
                    if let Some(o) = origins[v.index()] {
                        match o.slot() {
                            Some(us) if us == s => touches = true,
                            None => touches = true,
                            _ => {}
                        }
                    }
                });
                if touches {
                    break;
                }
            }
            if !found_le {
                dead_after_copy = false;
                break;
            }
        }
        if !dead_after_copy {
            continue;
        }

        if !needs_oom_check.is_empty() {
            let oom_ok = cfg
                .succs(alloc_bb)
                .iter()
                .filter(|&&succ| succ != window_blocks[1])
                .all(|&succ| oom_branch_is_clean(func, &cfg, succ, &origins, &needs_oom_check));
            if !oom_ok {
                continue;
            }
        }

        // Collect all dead write instructions across `dst_slot` and dead helper slots.
        let mut dead_insts: Vec<InstId> = vec![copy_iid];
        for &s in &all_slots {
            dead_insts.extend_from_slice(&tracks[&s].ops_to_delete);
        }
        let nonzero = tracks[&dst_slot].nonzero.clone();

        used_allocs.insert(alloc_iid);
        used_copies.insert(copy_iid);
        out.push(BoxZeroFold {
            func_idx,
            alloc_iid,
            alloc_fid,
            alloc_ptr,
            alloc_align,
            dst_off,
            copy_iid,
            nonzero,
            dead_insts,
        });
    }

    out
}

/// Applies a verified [`BoxZeroFold`] to `func`, rewriting `alloc_iid` to `zeroed_fid`,
/// replaying surviving non-zero stores directly into `alloc_ptr + off`, and unlinking the
/// staging writes and `copy_iid`.
pub(super) fn apply_box_zero_fold(func: &mut Function, fold: BoxZeroFold, zeroed_fid: FuncId) -> bool {
    let aux = func.insts[fold.alloc_iid.index()].aux as usize;
    let Some(cd) = func.aux_calls.get_mut(aux) else {
        return false;
    };
    cd.target = CallTarget::Direct(zeroed_fid);

    for nz in &fold.nonzero {
        let total_off = fold.dst_off + nz.off;
        let off_align = if total_off == 0 {
            fold.alloc_align
        } else {
            let low_bit = total_off.isolate_lowest_one();
            low_bit.min(u64::from(fold.alloc_align)) as u32
        };
        let safe_align = fold.alloc_align.min(off_align).min(nz.align).max(1);
        let dst_ptr = if total_off == 0 {
            fold.alloc_ptr
        } else {
            let off_val =
                insert_const_int_before(func, fold.copy_iid, TypeId::I64, u128::from(total_off));
            let next_id = func.insts.len() as u32;
            let ptr_val = func.alloc_value(next_id, TypeId::PTR, ValueFlags::NONE);
            let (ops_start, ops_len) =
                func.push_operands(&[fold.alloc_ptr.raw(), off_val.raw()]);
            let ptr_iid = func.insert_inst_before(
                fold.copy_iid,
                Inst {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    result: ptr_val,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            func.values[ptr_val.index()].def = ptr_iid.raw();
            ptr_val
        };
        let (ops_start, ops_len) = func.push_operands(&[dst_ptr.raw(), nz.val.raw(), safe_align]);
        func.insert_inst_before(
            fold.copy_iid,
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

    batch_unlink_insts_clean(func, &fold.dead_insts);
    true
}

#[cfg(test)]
mod tests {
    use super::super::AllocZeroedFoldPass;
    use super::*;
    use crate::analysis::{AllocatorKind, classify_callee_allocator};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, ExternAction, InterpConfig, InterpError, InterpStatus, InterpValue,
        Interpreter, Module, ModuleBuilder, ShadowMemory, Signature, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    #[derive(Copy, Clone)]
    enum ArcCase { Clean, OverlapStore, PreLoad }

    fn mock_alloc_fill(mem: &mut ShadowMemory, args: &[InterpValue], fill: u8) -> Result<ExternAction, InterpError> {
        let (sz, al) = (args[0].as_u64().unwrap() as usize, args[1].as_u64().unwrap() as u32);
        Ok(ExternAction::Return(vec![InterpValue::Ptr(mem.alloc_external(&vec![fill; sz], al, true))]))
    }
    fn mock_alloc_uninit(m: &mut ShadowMemory, a: &[InterpValue]) -> Result<ExternAction, InterpError> { mock_alloc_fill(m, a, 0xA5) }
    fn mock_alloc_zeroed(m: &mut ShadowMemory, a: &[InterpValue]) -> Result<ExternAction, InterpError> { mock_alloc_fill(m, a, 0x00) }

    fn build_arc_module(case: ArcCase) -> (Module, FuncId, TargetSpec) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let oom_fid = mb.declare_extern(
            "handle_alloc_error",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let fid = mb.declare_function("arc_new_shared", vec![], vec![TypeId::PTR], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let s_data = b.create_slot(168, 8);
            let (bb0, bb_oom, bb_ok) = (b.create_block(), b.create_block(), b.create_block());
            b.switch_to_block(bb0);
            let (sz, al) = (b.const_int(TypeId::I64, 184), b.const_int(TypeId::I64, 8));
            let ptr = b.call(alloc_fid, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, ptr, null);
            b.branch(is_null, bb_oom, bb_ok);
            b.switch_to_block(bb_oom);
            b.call(oom_fid, &[al, sz], TypeId::VOID, None, None);
            b.unreachable();
            b.switch_to_block(bb_ok);
            let (c1, c8) = (b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 8));
            let (c16, c40) = (b.const_int(TypeId::I64, 16), b.const_int(TypeId::I64, 40));
            let (c160, c168) = (b.const_int(TypeId::I64, 160), b.const_int(TypeId::I64, 168));
            b.store(ptr, c1, 8);
            let p_weak = b.ptr_offset(ptr, c8);
            b.store(p_weak, c1, 8);
            match case {
                ArcCase::Clean => {}
                ArcCase::OverlapStore => {
                    let c20 = b.const_int(TypeId::I64, 20);
                    let p20 = b.ptr_offset(ptr, c20);
                    let v99 = b.const_int(TypeId::I32, 99);
                    b.store(p20, v99, 4);
                }
                ArcCase::PreLoad => { let _ = b.load(ptr, TypeId::I64, 8); }
            }
            let (p_slot, z8) = (b.addr_of_slot(s_data), b.const_int(TypeId::I8, 0));
            b.memset(p_slot, z8, c168, 8, false);
            let v0 = b.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            let v1 = b.const_int(TypeId::I32, 0x5A5A_1234);
            let v2 = b.const_int(TypeId::I64, 0xDEAD_BEEF_CAFE_BABE);
            b.store(p_slot, v0, 8);
            let ps40 = b.ptr_offset(p_slot, c40);
            b.store(ps40, v1, 4);
            let ps160 = b.ptr_offset(p_slot, c160);
            b.store(ps160, v2, 8);
            let p_data = b.ptr_offset(ptr, c16);
            b.memcpy(p_data, p_slot, c168, 8, false);
            b.ret(&[ptr]);
            b.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid, target)
    }

    fn run_fold(m: &mut Module, target: TargetSpec) {
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.run_module(m, None).unwrap();
        verify_module(m).unwrap();
    }

    fn eval_arc_bytes(m: &Module, fid: FuncId) -> Vec<u8> {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        vm.register_extern("___rust_alloc", mock_alloc_uninit);
        vm.register_extern("___rust_alloc_zeroed", mock_alloc_zeroed);
        let InterpStatus::Returned(vals) = vm.run(fid, &[]).unwrap().status else { panic!() };
        let [InterpValue::Ptr(ptr)] = vals.as_slice() else { panic!() };
        assert_eq!(ptr.offset, 0);
        vm.memory().read_alloc_bytes(ptr.alloc.unwrap()).unwrap().to_vec()
    }

    fn calls_alloc_zeroed(m: &Module, fid: FuncId) -> bool {
        m.defined_func(fid).unwrap().aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid)
                if classify_callee_allocator(m, cid) == Some(AllocatorKind::AllocZeroed))
        })
    }

    #[test]
    fn folds_arc_new_offset_payload_with_interpreter_parity() {
        let (mut m, fid, target) = build_arc_module(ArcCase::Clean);
        let orig = m.clone();
        run_fold(&mut m, target);
        let f = m.defined_func(fid).unwrap();
        let has_bulk = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Memcpy | Opcode::Memset))
        });
        assert!(!has_bulk, "Arc::new staging Memset/Memcpy must be eliminated");
        assert!(calls_alloc_zeroed(&m, fid), "___rust_alloc must rewrite to ___rust_alloc_zeroed");
        let before = eval_arc_bytes(&orig, fid);
        let after = eval_arc_bytes(&m, fid);
        assert_eq!(before.len(), 184);
        assert_eq!(after, before, "184B ArcInner bytes must match bit-for-bit");
        assert_eq!(u64::from_le_bytes(after[0..8].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(after[8..16].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(after[16..24].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(u32::from_le_bytes(after[56..60].try_into().unwrap()), 0x5A5A_1234);
        assert_eq!(u64::from_le_bytes(after[176..184].try_into().unwrap()), 0xDEAD_BEEF_CAFE_BABE);
    }

    #[test]
    fn rejects_offset_payload_on_overlapping_store_or_pre_memcpy_load() {
        for case in [ArcCase::OverlapStore, ArcCase::PreLoad] {
            let (mut m, fid, target) = build_arc_module(case);
            run_fold(&mut m, target);
            let f = m.defined_func(fid).unwrap();
            let has_memcpy = (0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Memcpy)
            });
            assert!(has_memcpy, "unsafe Arc::new pattern must preserve Memcpy");
            assert!(!calls_alloc_zeroed(&m, fid), "unsafe Arc::new pattern must not fold");
        }
    }
}
