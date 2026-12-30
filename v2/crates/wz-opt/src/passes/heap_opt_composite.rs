//! Composite-struct `drop_glue` `cap = 0` stack-promotion support (`heap_opt_ext`).
//!
//! Recognizes Rust `drop_glue(&mut S)` callees (including multi-field structs such as
//! `Captures`, `PatternSet`, `Url`, `HeaderMap`, `Cow::Owned`, and `Map<Zip<...>>`) where
//! an embedded `Vec`/`String`/`RawVec` pointer field at `param0 + ptr_off` is ONLY read
//! inside a `*(param0 + cap_off) != 0` guard leading to `___rust_dealloc(ptr, ...)` (with
//! zero element reads/drops).
//!
//! Rewriting `*(slot + cap_off) = 0` (Mode A) or branchlessly
//! `*(slot + cap_off) = select(*(slot + ptr_off) == &promoted_slot, 0, old_cap)` (Mode B)
//! right before `drop_glue(&mut slot)` cleanly skips freeing the stack-promoted buffer
//! while preserving sibling-field drops and zero-CFG-split unwind safety.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Linkage, Module,
    Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use super::super::{
    call_arg_slice, collect_live_insts, insert_const_int_before, insert_slot_addr_before,
    inst_uses_any,
};
use crate::analysis::{AllocatorKind, CfgInfo, DomTree, classify_callee_allocator};
use crate::passes::util::{const_int_of, sign_extend_bits};

const MAX_COMPOSITE_DROP_INSTS: usize = 240;
const MAX_COMPOSITE_DROP_DEPTH: u8 = 4;

fn collect_param0_offsets(func: &Function) -> Option<FxHashMap<ValueId, u64>> {
    let p0 = *func.params.first()?;
    let mut map: FxHashMap<ValueId, u64> = FxHashMap::default();
    map.insert(p0, 0);
    let live = collect_live_insts(func);
    let mut changed = true;
    while changed {
        changed = false;
        for &iid in &live {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || map.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&o) = map.get(&ValueId::new(ops[0])) {
                        map.insert(inst.result, o);
                        changed = true;
                    }
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base) = map.get(&ValueId::new(ops[0]))
                        && let Some((bits, w)) = const_int_of(func, ValueId::new(ops[1]))
                        && let Ok(delta) = u64::try_from(sign_extend_bits(bits, w))
                        && let Some(sum) = base.checked_add(delta)
                    {
                        map.insert(inst.result, sum);
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    Some(map)
}

fn value_depends_only_on_cap(
    func: &Function,
    v: ValueId,
    cap_vals: &FxHashSet<ValueId>,
    depth: u8,
) -> bool {
    if cap_vals.contains(&v) {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Mul | Opcode::Shl if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (value_depends_only_on_cap(func, a, cap_vals, depth + 1)
                && const_int_of(func, b).is_some())
                || (value_depends_only_on_cap(func, b, cap_vals, depth + 1)
                    && const_int_of(func, a).is_some())
        }
        Opcode::ZExt | Opcode::Bitcast if !ops.is_empty() => {
            value_depends_only_on_cap(func, ValueId::new(ops[0]), cap_vals, depth + 1)
        }
        _ => false,
    }
}

/// Checks if `dealloc_bb` is only reachable from `entry` when `cap_val != 0` via a dominating
/// `Branch(ICmp(Eq/Ne, expr(cap_val), 0), ...)`.
fn dealloc_guarded_by_cap_nonzero(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    dealloc_bb: BlockId,
    cap_vals: &FxHashSet<ValueId>,
) -> bool {
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == dealloc_bb || !dom.dominates(bb, dealloc_bb) {
            continue;
        }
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
        let cond = ValueId::new(tops[0]);
        let (t_bb, f_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
        if t_bb == f_bb {
            continue;
        }
        let Some(cmeta) = func.value_meta(cond) else {
            continue;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            continue;
        }
        let Some(pred @ (ICmpPred::Eq | ICmpPred::Ne)) = ICmpPred::from_u16(cinst.aux) else {
            continue;
        };
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            continue;
        }
        let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let tests_cap_zero = (value_depends_only_on_cap(func, a, cap_vals, 0)
            && const_int_of(func, b).is_some_and(|(c, _)| c == 0))
            || (value_depends_only_on_cap(func, b, cap_vals, 0)
                && const_int_of(func, a).is_some_and(|(c, _)| c == 0));
        if !tests_cap_zero {
            continue;
        }
        // When `cap == 0`, execution goes to `zero_bb`; the non-zero edge goes to `nz_bb`.
        let nz_bb = if pred == ICmpPred::Ne { t_bb } else { f_bb };
        if nz_bb == dealloc_bb || (cfg.preds(nz_bb) == [bb] && dom.dominates(nz_bb, dealloc_bb)) {
            return true;
        }
    }
    false
}

/// Checks whether `callee_id(&slot + base_off)` only reads the pointer at `slot + ptr_off`
/// to pass it to `___rust_dealloc` under a `*(slot + cap_off) != 0` guard (without reading
/// buffer elements or aliasing `cap_off` in other drop logic). Returns `Some(cap_off)` (relative
/// to `slot` start) when setting `*(slot + cap_off) = 0` soundly skips freeing `ptr_off`.
pub(super) fn find_composite_drop_cap_offset(
    module: &Module,
    callee_id: FuncId,
    base_off: u64,
    ptr_off: u64,
    slot_size: u64,
) -> Option<u64> {
    let rel_ptr = ptr_off.checked_sub(base_off)?;
    let rel_cap = find_rel_cap_offset(module, callee_id, rel_ptr, 0)?;
    let cap_off = base_off.checked_add(rel_cap)?;
    if cap_off == ptr_off || cap_off.checked_add(8)? > slot_size {
        return None;
    }
    Some(cap_off)
}

fn find_rel_cap_offset(
    module: &Module,
    callee_id: FuncId,
    rel_ptr: u64,
    depth: u8,
) -> Option<u64> {
    if depth >= MAX_COMPOSITE_DROP_DEPTH {
        return None;
    }
    let func = module.defined_func(callee_id)?;
    if func.blocks.is_empty()
        || func.sig.variadic
        || func.sig.params.as_slice() != [TypeId::PTR]
        || !func.sig.returns.is_empty()
        || matches!(
            func.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return None;
    }
    let live = collect_live_insts(func);
    if live.len() > MAX_COMPOSITE_DROP_INSTS {
        return None;
    }
    let cfg = CfgInfo::compute(func);
    if crate::pipeline::cfg_has_rpo_back_edge(&cfg) {
        return None;
    }
    let dom = DomTree::compute(func, &cfg);
    let poff = collect_param0_offsets(func)?;

    // Track pointer loads from `param0 + rel_ptr`, candidate `I64` cap loads from `param0 + off`,
    // and any 1-arg nested drop_glue calls taking `param0 + sub_off` (`sub_off <= rel_ptr`).
    let mut loaded_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut cap_loads_by_off: FxHashMap<u64, FxHashSet<ValueId>> = FxHashMap::default();
    let mut nested_cap: Option<u64> = None;
    let mut direct_ptr_load_seen = false;

    for &iid in &live {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
            && inst.result.is_valid()
            && poff.contains_key(&inst.result)
        {
            continue;
        }
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| poff.contains_key(&u)) {
            continue;
        }
        match inst.op {
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let &lo = poff.get(&ValueId::new(ops[0]))?;
                let sz = func
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(8))
                    .map(u64::from)
                    .unwrap_or(0);
                let overlaps_ptr = sz == 0 || (lo < rel_ptr + 8 && lo + sz > rel_ptr);
                if overlaps_ptr {
                    if lo == rel_ptr && func.value_type(inst.result) == Some(TypeId::PTR) {
                        loaded_ptrs.insert(inst.result);
                        direct_ptr_load_seen = true;
                    } else {
                        return None;
                    }
                } else if func.value_type(inst.result) == Some(TypeId::I64) {
                    cap_loads_by_off.entry(lo).or_default().insert(inst.result);
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(sub_cid) = cd.target else {
                    return None;
                };
                let cargs = call_arg_slice(func, &inst);
                if cargs.len() != 1 {
                    return None;
                }
                let &sub_off = poff.get(&ValueId::new(cargs[0]))?;
                if sub_off <= rel_ptr
                    && let Some(sub_cap) =
                        find_rel_cap_offset(module, sub_cid, rel_ptr - sub_off, depth + 1)
                {
                    let abs_cap = sub_off.checked_add(sub_cap)?;
                    if nested_cap.is_some_and(|prev| prev != abs_cap) {
                        return None;
                    }
                    nested_cap = Some(abs_cap);
                } else if sub_off <= rel_ptr + 8 {
                    // Could touch `rel_ptr` if it starts at or before `rel_ptr + 8` and wasn't verified.
                    // Allow sibling calls only when they are strictly disjoint or read-only/non-aliasing.
                    // To stay 100% sound without type layouts, allow only when `sub_off >= rel_ptr + 8`
                    // (a later field) OR when `sub_cid` is verified not to read `rel_ptr - sub_off`.
                    if sub_off < rel_ptr + 8
                        && callee_may_touch_offset(module, sub_cid, rel_ptr.saturating_sub(sub_off))
                    {
                        return None;
                    }
                }
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if poff.contains_key(&val) {
                    return None;
                }
                let &so = poff.get(&dst)?;
                let sz = func
                    .value_type(val)
                    .and_then(|t| t.byte_size(8))
                    .map(u64::from)
                    .unwrap_or(0);
                if sz == 0 || (so < rel_ptr + 8 && so + sz > rel_ptr) {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if let Some(ncap) = nested_cap {
        if direct_ptr_load_seen {
            return None;
        }
        // Ensure `param0 + ncap` is not directly read/written by unrelated instructions in `func`.
        if cap_loads_by_off.contains_key(&ncap) {
            return None;
        }
        return Some(ncap);
    }

    if loaded_ptrs.is_empty() {
        return None;
    }

    // Propagate `loaded_ptrs` through Bitcast/PtrToInt/IntToPtr only, and verify EVERY use is
    // strictly `___rust_dealloc(p, sz, al)` (never reading/writing elements!).
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            if matches!(inst.op, Opcode::Bitcast | Opcode::PtrToInt | Opcode::IntToPtr)
                && inst.result.is_valid()
                && !ops.is_empty()
                && loaded_ptrs.contains(&ValueId::new(ops[0]))
                && loaded_ptrs.insert(inst.result)
            {
                progress = true;
            }
        }
    }

    let mut dealloc_sites: Vec<(BlockId, ValueId)> = Vec::new();
    for &iid in &live {
        let inst = func.insts[iid.index()];
        if !inst_uses_any(func, &inst, |u| loaded_ptrs.contains(&u)) {
            continue;
        }
        if matches!(inst.op, Opcode::Bitcast | Opcode::PtrToInt | Opcode::IntToPtr)
            && inst.result.is_valid()
            && loaded_ptrs.contains(&inst.result)
        {
            continue;
        }
        match inst.op {
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(cid) = cd.target else {
                    return None;
                };
                let cargs = call_arg_slice(func, &inst);
                if classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc)
                    || cargs.len() != 3
                    || !loaded_ptrs.contains(&ValueId::new(cargs[0]))
                    || loaded_ptrs.contains(&ValueId::new(cargs[1]))
                    || loaded_ptrs.contains(&ValueId::new(cargs[2]))
                {
                    return None;
                }
                dealloc_sites.push((func.inst_links[iid.index()].block, ValueId::new(cargs[1])));
            }
            _ => return None,
        }
    }
    if dealloc_sites.is_empty() {
        return None;
    }

    // Find a unique `cap_off` whose loaded `I64` values guard EVERY `dealloc_site` via `cap != 0`
    // and feed ONLY zero-checks + `dealloc` size computation (no unrelated field uses).
    for (&cap_off, cap_vals) in &cap_loads_by_off {
        if cap_off == rel_ptr {
            continue;
        }
        if !dealloc_sites.iter().all(|&(dbb, sz_v)| {
            value_depends_only_on_cap(func, sz_v, cap_vals, 0)
                && dealloc_guarded_by_cap_nonzero(func, &cfg, &dom, dbb, cap_vals)
        }) {
            continue;
        }
        // Verify every transitive use of `cap_vals` is purely zero-check or dealloc size calc.
        let mut derived = cap_vals.clone();
        let mut p = true;
        while p {
            p = false;
            for &iid in &live {
                let inst = func.insts[iid.index()];
                if inst.result.is_valid()
                    && !derived.contains(&inst.result)
                    && value_depends_only_on_cap(func, inst.result, cap_vals, 0)
                {
                    derived.insert(inst.result);
                    p = true;
                }
            }
        }
        let mut cap_clean = true;
        for &iid in &live {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| derived.contains(&u)) {
                continue;
            }
            if inst.result.is_valid() && derived.contains(&inst.result) {
                continue;
            }
            let ok_use = match inst.op {
                Opcode::ICmp => {
                    let cops = func.inst_raw_operands(&inst);
                    matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                        && cops.len() >= 2
                        && (const_int_of(func, ValueId::new(cops[0])).is_some_and(|(c, _)| c == 0)
                            || const_int_of(func, ValueId::new(cops[1]))
                                .is_some_and(|(c, _)| c == 0))
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                    let cargs = call_arg_slice(func, &inst);
                    func.aux_calls
                        .get(inst.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(cid) => classify_callee_allocator(module, cid),
                            CallTarget::Indirect(_) => None,
                        })
                        == Some(AllocatorKind::Dealloc)
                        && cargs.len() == 3
                        && derived.contains(&ValueId::new(cargs[1]))
                }
                _ => false,
            };
            if !ok_use {
                cap_clean = false;
                break;
            }
        }
        if cap_clean {
            return Some(cap_off);
        }
    }
    None
}

/// Conservative helper: returns `true` if `callee_id(param0)` might read or write `param0 + off`.
fn callee_may_touch_offset(module: &Module, callee_id: FuncId, off: u64) -> bool {
    let Some(func) = module.defined_func(callee_id) else {
        return true;
    };
    if func.blocks.is_empty() || func.sig.params.as_slice() != [TypeId::PTR] {
        return true;
    }
    let Some(poff) = collect_param0_offsets(func) else {
        return true;
    };
    for iid in collect_live_insts(func) {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
            && inst.result.is_valid()
            && poff.contains_key(&inst.result)
        {
            continue;
        }
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| poff.contains_key(&u)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                let Some(&lo) = poff.get(&ValueId::new(ops[0])) else {
                    return true;
                };
                let sz = func
                    .value_type(inst.result)
                    .and_then(|t| t.byte_size(8))
                    .map(u64::from)
                    .unwrap_or(0);
                if sz == 0 || (lo < off + 8 && lo + sz > off) {
                    return true;
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                if poff.contains_key(&ValueId::new(ops[1])) {
                    return true;
                }
                let Some(&so) = poff.get(&ValueId::new(ops[0])) else {
                    return true;
                };
                let sz = func
                    .value_type(ValueId::new(ops[1]))
                    .and_then(|t| t.byte_size(8))
                    .map(u64::from)
                    .unwrap_or(0);
                if sz == 0 || (so < off + 8 && so + sz > off) {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

fn insert_slot_field_ptr_before(
    func: &mut Function,
    before: InstId,
    slot: SlotId,
    off: u64,
) -> ValueId {
    let base = insert_slot_addr_before(func, before, slot);
    if off == 0 {
        return base;
    }
    let oc = insert_const_int_before(func, before, TypeId::I64, u128::from(off));
    let pv = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[base.raw(), oc.raw()]);
    let piid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: pv,
        },
    );
    func.values[pv.index()].def = piid.raw();
    pv
}

/// Mode A: unconditionally stores `0i64` to `backed_slot + cap_off` right before composite
/// `drop_glue` so `RawVec::drop` skips `___rust_dealloc` while sibling fields still drop.
pub(super) fn zero_cap_before_drop(
    func: &mut Function,
    dg_iid: InstId,
    backed_slot: SlotId,
    cap_off: u64,
) {
    let cap_p = insert_slot_field_ptr_before(func, dg_iid, backed_slot, cap_off);
    let z = insert_const_int_before(func, dg_iid, TypeId::I64, 0);
    let (os, ol) = func.push_operands(&[cap_p.raw(), z.raw(), 8]);
    func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

/// Mode B: branchlessly zeroes `backed_slot + cap_off` right before composite `drop_glue`
/// whenever `*(backed_slot + ptr_off) == &promoted_slot` (zero CFG split, Invoke-safe!).
pub(super) fn guard_cap_zero_before_drop(
    func: &mut Function,
    dg_iid: InstId,
    backed_slot: SlotId,
    ptr_off: u64,
    cap_off: u64,
    promoted_slot: SlotId,
) {
    let ptr_p = insert_slot_field_ptr_before(func, dg_iid, backed_slot, ptr_off);
    let cap_p = insert_slot_field_ptr_before(func, dg_iid, backed_slot, cap_off);
    let sp = insert_slot_addr_before(func, dg_iid, promoted_slot);
    let z = insert_const_int_before(func, dg_iid, TypeId::I64, 0);

    let d_ptr = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
    let (los, lol) = func.push_operands(&[ptr_p.raw(), 8]);
    let liid = func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: los,
            ops_len: lol,
            result: d_ptr,
        },
    );
    func.values[d_ptr.index()].def = liid.raw();

    let old_cap = func.alloc_value(func.insts.len() as u32, TypeId::I64, ValueFlags::NONE);
    let (cos, col) = func.push_operands(&[cap_p.raw(), 8]);
    let ciid = func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cos,
            ops_len: col,
            result: old_cap,
        },
    );
    func.values[old_cap.index()].def = ciid.raw();

    let is_stk = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let (ios, iol) = func.push_operands(&[d_ptr.raw(), sp.raw()]);
    let iiid = func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            aux: ICmpPred::Eq as u16,
            ops_start: ios,
            ops_len: iol,
            result: is_stk,
        },
    );
    func.values[is_stk.index()].def = iiid.raw();

    let new_cap = func.alloc_value(func.insts.len() as u32, TypeId::I64, ValueFlags::NONE);
    let (sos, sol) = func.push_operands(&[is_stk.raw(), z.raw(), old_cap.raw()]);
    let siid = func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::Select,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: sos,
            ops_len: sol,
            result: new_cap,
        },
    );
    func.values[new_cap.index()].def = siid.raw();

    let (wos, wol) = func.push_operands(&[cap_p.raw(), new_cap.raw(), 8]);
    func.insert_inst_before(
        dg_iid,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: wos,
            ops_len: wol,
            result: ValueId::INVALID,
        },
    );
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallTarget, CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_module;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, HeapOptPass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn promotes_composite_drop_glue_buffer_via_cap_zeroing_and_preserves_sibling_drop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern("___rust_alloc", Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C));
        let dealloc = mb.declare_extern("___rust_dealloc", Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C));
        // Composite drop_glue(s): decrements sibling counter at *(s+0) and frees buffer at (s+16, cap=s+24).
        let drop_comp = mb.declare_function("drop_glue_composite", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(drop_comp);
            let [entry, b_free, b_ret] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let s = b.param(0);
            let (c0, c1, c8, c16, c24) = (
                b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16), b.const_int(TypeId::I64, 24),
            );
            let sib_p = b.load(s, TypeId::PTR, 8);
            let sib_v = b.load(sib_p, TypeId::I64, 8);
            let sib_n = b.add(sib_v, c1);
            b.store(sib_p, sib_n, 8);
            let ptr_f = b.ptr_offset(s, c16);
            let cap_f = b.ptr_offset(s, c24);
            let p = b.load(ptr_f, TypeId::PTR, 8);
            let cap = b.load(cap_f, TypeId::I64, 8);
            let nz = b.icmp(ICmpPred::Ne, cap, c0);
            b.branch(nz, b_free, b_ret);
            b.switch_to_block(b_free);
            let c3 = b.const_int(TypeId::I64, 3);
            let bytes = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, cap, c3);
            b.call(dealloc, &[p, bytes, c8], TypeId::VOID, None, None);
            b.jump(b_ret);
            b.switch_to_block(b_ret);
            b.ret(&[]);
            b.finish();
        }
        let fid = mb.declare_function("use_composite", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let [bb, cold_free] = [b.create_block(), b.create_block()];
            b.switch_to_block(bb);
            let v = b.param(0);
            let sib = b.create_slot(8, 8);
            let comp = b.create_slot(32, 8);
            let (c0, c8, c16, c24, c624, c78) = (
                b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 8),
                b.const_int(TypeId::I64, 16), b.const_int(TypeId::I64, 24),
                b.const_int(TypeId::I64, 624), b.const_int(TypeId::I64, 78),
            );
            let sp = b.addr_of_slot(sib);
            b.store(sp, c0, 8);
            let cp = b.addr_of_slot(comp);
            let buf = b.call(alloc, &[c624, c8], TypeId::PTR, None, None).unwrap();
            b.store(buf, v, 8);
            b.store(cp, sp, 8);
            let pf = b.ptr_offset(cp, c16);
            let cf = b.ptr_offset(cp, c24);
            b.store(pf, buf, 8);
            b.store(cf, c78, 8);
            let r = b.load(buf, TypeId::I64, 8);
            b.call(drop_comp, &[cp], TypeId::VOID, None, None);
            let sib_after = b.load(sp, TypeId::I64, 8);
            let out = b.add(r, sib_after);
            let never = b.const_int(TypeId::I1, 0);
            let ret_bb = b.create_block();
            b.branch(never, cold_free, ret_bb);
            b.switch_to_block(cold_free);
            let dummy_p = b.const_zero(TypeId::PTR);
            b.call(dealloc, &[dummy_p, c8, c8], TypeId::VOID, None, None);
            b.jump(ret_bb);
            b.switch_to_block(ret_bb);
            b.ret(&[out]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let before = m.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let live_targets: Vec<wz_ir::FuncId> = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|i| {
                let inst = f.insts[i.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    .then(|| f.aux_calls.get(inst.aux as usize))
                    .flatten()
                    .and_then(|cd| match cd.target { CallTarget::Direct(id) => Some(id), CallTarget::Indirect(_) => None })
            })
            .collect();
        assert!(!live_targets.contains(&alloc), "624B composite alloc must promote to stack");
        assert!(live_targets.contains(&drop_comp), "sibling drop_glue must remain intact");
        // Verify bit-identical execution (including sibling side-effect `sib_after == 1`)!
        let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
        ib.register_extern("___rust_alloc", |mem, args| {
            let sz = args[0].as_u64().unwrap() as usize;
            let al = args[1].as_u64().unwrap() as u32;
            Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(mem.alloc_external(&vec![0u8; sz], al, true))]))
        });
        ib.register_extern("___rust_dealloc", |_mem, _args| Ok(wz_ir::ExternAction::Return(vec![])));
        let ob = ib.run(fid, &[InterpValue::i64(41)]).unwrap();
        let mut ia = wz_ir::Interpreter::new(&m, InterpConfig::default());
        ia.register_extern("___rust_dealloc", |_mem, _args| panic!("promoted buffer must never be freed"));
        let oa = ia.run(fid, &[InterpValue::i64(41)]).unwrap();
        assert_eq!(ob.status, wz_ir::InterpStatus::Returned(vec![InterpValue::i64(42)]));
        assert_eq!(oa.status, ob.status);
        let _ = diff_check_module;
    }
}
