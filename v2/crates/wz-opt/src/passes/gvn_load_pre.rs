//! Acyclic merge-block Load Partial Redundancy Elimination (Load PRE) & Phi-forwarding.
//!
//! Runs inside `GvnPass` at acyclic merge blocks (`2 <= preds.len() <= 12`) while
//! predecessor exit memory forwarding tables (`mem_states[p]`) are still live:
//! 1. **Full redundancy with distinct SSA values**: when every predecessor provides a live
//!    SSA value for `(ptr, size, ty)` (e.g. a store in one branch and a load in another),
//!    inserts a `Phi` at the merge block and removes the redundant load without inserting
//!    any new loads.
//! 2. **Partial redundancy (Load PRE)**: when some predecessors provide the value,
//!    issue the load only on the missing paths and merge the results with a `Phi`.
//!    A jump can take the load directly. A cold branch or a state dispatch may
//!    need a separate block so the load runs only on the edge to the merge.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, ConstData, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::alias::{AliasResult, BaseObj, EscapeKind, PtrDecomp, decompose_ptr};
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::gvn::{
    MemConst, MemEntry, alias_cached, ensure_decomp, val_dominates_block,
    value_strictly_dominates_block,
};
use crate::passes::util::const_int_of;

const MAX_PRE_PREDS: usize = 12;
const MAX_PRE_SCAN_INSTS: usize = 24;
const MAX_PRE_MISSING_PREDS: usize = 2;
const MAX_PRE_LOADS_PER_BLOCK: usize = 4;
const MAX_SUCC_CHAIN_HOPS: usize = 2;

fn resolve_val(replacements: &[Option<ValueId>], mut v: ValueId) -> ValueId {
    let mut hops = 0usize;
    while v.is_valid() && v.index() < replacements.len() && hops < 16 {
        if let Some(next) = replacements[v.index()]
            && next != v
        {
            v = next;
            hops += 1;
        } else {
            break;
        }
    }
    v
}

fn is_pure_non_trapping(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Phi
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Neg
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Bitcast
            | Opcode::PtrToInt
            | Opcode::IntToPtr
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::Select
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

fn same_exact_addr(
    a_ptr: ValueId,
    d_a: &PtrDecomp,
    b_ptr: ValueId,
    d_b: Option<&PtrDecomp>,
) -> bool {
    if a_ptr == b_ptr {
        return true;
    }
    let Some(d_b) = d_b else {
        return false;
    };
    d_a.exact_terms
        && d_b.exact_terms
        && d_a.terms.is_empty()
        && d_b.terms.is_empty()
        && d_a.base == d_b.base
        && d_a.const_off == d_b.const_off
}

fn is_ptr_statically_deref(func: &Function, decomp: &PtrDecomp, size: u64) -> bool {
    if !decomp.exact_terms || !decomp.terms.is_empty() || decomp.const_off < 0 {
        return false;
    }
    let off = decomp.const_off as u64;
    let Some(end) = off.checked_add(size) else {
        return false;
    };
    match decomp.base {
        BaseObj::Slot(sid) => func
            .slots
            .get(sid.index())
            .is_some_and(|s| end <= u64::from(s.size)),
        BaseObj::Param(param_idx) => func
            .param_dereferenceable(param_idx)
            .is_some_and(|(deref_bytes, _)| end <= u64::from(deref_bytes)),
        _ => false,
    }
}

fn is_pred_cold_or_cold_call(func: &Function, module: Option<&Module>, bb: BlockId) -> bool {
    if func.blocks[bb.index()].cold {
        return true;
    }
    let Some(m) = module else {
        return false;
    };
    for iid in func.block_insts(bb) {
        let inst = &func.insts[iid.index()];
        if matches!(inst.op, Opcode::Call | Opcode::Invoke)
            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
            && let CallTarget::Direct(fid) = cd.target
            && let Some(callee) = m.functions.get(fid.index())
            && callee.meta.cold
        {
            return true;
        }
    }
    false
}

/// How to materialize `ptr` inside a missing predecessor `mp`.
#[derive(Clone, Copy)]
enum HoistPtrPlan {
    /// `ptr` strictly dominates the merge, so it is available in every predecessor.
    Reuse(ValueId),
    /// Rebuild a merge-local offset from a base that strictly dominates the merge.
    OffsetFrom {
        base: ValueId,
        off_ty: TypeId,
        off_bits: u128,
    },
}

fn plan_hoist_ptr(
    func: &Function,
    dom: &DomTree,
    replacements: &[Option<ValueId>],
    ptr: ValueId,
    bb: BlockId,
) -> Option<HoistPtrPlan> {
    if value_strictly_dominates_block(func, dom, ptr, bb) {
        return Some(HoistPtrPlan::Reuse(ptr));
    }
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || (meta.def as usize) >= func.insts.len() {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = resolve_val(replacements, ValueId::new(ops[0]));
    let off_v = resolve_val(replacements, ValueId::new(ops[1]));
    if !value_strictly_dominates_block(func, dom, base, bb) {
        return None;
    }
    let (off_bits, _) = const_int_of(func, off_v)?;
    let off_ty = func.value_type(off_v)?;
    Some(HoistPtrPlan::OffsetFrom {
        base,
        off_ty,
        off_bits,
    })
}

fn insert_const_int_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    val: u128,
) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    ty: TypeId,
    vflags: ValueFlags,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, vflags);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    vflags: ValueFlags,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(p, v) in incomings {
        words.push(p.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, vflags);
    let first = func.blocks[bb.index()].first_inst;
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let iid = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    };
    func.values[vid.index()].def = iid.raw();
    vid
}

/// Splits a conditional edge `mp -> bb` into `mp -> split_bb -> bb`,
/// rewriting `mp`'s branch target and all existing `Phi` incoming labels in `bb`.
fn split_load_edge(func: &mut Function, mp: BlockId, bb: BlockId) -> BlockId {
    let split_bb = func.create_block();
    func.blocks[split_bb.index()].region = func.blocks[mp.index()].region;
    let term_iid = func.blocks[mp.index()].last_inst;
    let switch = func.insts[term_iid.index()].op == Opcode::Switch;
    func.blocks[split_bb.index()].cold = !switch || func.blocks[mp.index()].cold;
    let (j_start, j_len) = func.push_operands(&[bb.raw()]);
    func.append_inst(
        split_bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_start,
            ops_len: j_len,
            aux: 0,
        },
    );
    // The default target of a switch is stored in operand 1. A case
    // sharing that target would also require rewriting the case table.
    let mut term_ops = func.inst_raw_operands(&func.insts[term_iid.index()]).to_vec();
    if switch || term_ops.len() >= 3 {
        if term_ops[1] == bb.raw() {
            term_ops[1] = split_bb.raw();
        } else if term_ops[2] == bb.raw() {
            term_ops[2] = split_bb.raw();
        }
        let (os, ol) = func.push_operands(&term_ops);
        func.insts[term_iid.index()].ops_start = os;
        func.insts[term_iid.index()].ops_len = ol;
    }
    // Rewrite every existing `Phi` at the top of `bb` from `mp -> split_bb`.
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in phis {
        let mut ops = func.inst_raw_operands(&func.insts[phi_iid.index()]).to_vec();
        let mut changed = false;
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == mp {
                ops[i] = split_bb.raw();
                changed = true;
            }
            i += 2;
        }
        if changed {
            let (os, ol) = func.push_operands(&ops);
            func.insts[phi_iid.index()].ops_start = os;
            func.insts[phi_iid.index()].ops_len = ol;
        }
    }
    split_bb
}

// A state dispatch can join an initialization path that has just written
// the fields. Split only the default edge, never speculate a load on a
// different state, and require distinct cold exits to bound code growth.
fn dispatch_default(func: &Function, mp: BlockId, bb: BlockId) -> bool {
    let term = &func.insts[func.blocks[mp.index()].last_inst.index()];
    if term.op != Opcode::Switch || func.inst_raw_operands(term).get(1) != Some(&bb.raw()) {
        return false;
    }
    let cases = &func.aux_switches[term.aux as usize].cases;
    if !(2..=8).contains(&cases.len()) || cases.iter().any(|&(_, dst)| dst == bb) {
        return false;
    }
    let mut cold = cases.iter().map(|&(_, dst)| dst).filter(|b| func.blocks[b.index()].cold);
    cold.next().is_some_and(|first| cold.any(|dst| dst != first))
}

/// Checks whether a missing predecessor `mp -> bb` can accept hoisted loads either
/// directly or by splitting a cold branch or the unique default edge of a switch.
fn missing_pred_hoist_kind(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    mp: BlockId,
    bb: BlockId,
    flag_edge: bool,
    branches_to_fold: &[(BlockId, InstId, BlockId, BlockId)],
) -> Option<bool> {
    let last = func.blocks[mp.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op == Opcode::Jump && cfg_info.succs(mp) == [bb] {
        return Some(false); // direct insert before Jump
    }
    if dispatch_default(func, mp, bb) {
        return Some(true);
    }
    if term.op == Opcode::Branch
        && (flag_edge || is_pred_cold_or_cold_call(func, module, mp))
        && !branches_to_fold.iter().any(|&(b, _, _, _)| b == mp)
    {
        let ops = func.inst_raw_operands(&term);
        if ops.len() >= 3 {
            let t = BlockId::new(ops[1]);
            let f = BlockId::new(ops[2]);
            if (t == bb) ^ (f == bb) {
                return Some(true); // split cold Branch edge
            }
        }
    }
    None
}

/// Attempts acyclic merge-block Load PRE and distinct-value Phi forwarding at `bb`.
///
/// Must be called **before** `intersect_pred_mem_states` consumes `mem_states[p]`.
/// Returns any newly synthesized `MemEntry` values to seed into `bb`'s entry `mem_state`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_merge_load_pre(
    func: &mut Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    ptr_bytes: u32,
    bb: BlockId,
    preds: &[BlockId],
    mem_states: &[Option<Vec<MemEntry>>],
    replacements: &mut Vec<Option<ValueId>>,
    dead_insts: &mut Vec<InstId>,
    branches_to_fold: &[(BlockId, InstId, BlockId, BlockId)],
    cfg_changed: &mut bool,
) -> Vec<MemEntry> {
    if func.blocks[bb.index()].cold || !(2..=MAX_PRE_PREDS).contains(&preds.len()) {
        return Vec::new();
    }
    let first_bb = func.blocks[bb.index()].first_inst;
    if first_bb.is_valid() && func.insts[first_bb.index()].op.is_eh_pad() {
        return Vec::new();
    }
    // Fast reject: at least one predecessor must have a non-empty memory forwarding state.
    if !preds
        .iter()
        .any(|&p| mem_states[p.index()].as_ref().is_some_and(|v| !v.is_empty()))
    {
        return Vec::new();
    }

    // Collect candidate non-volatile scalar/pointer loads in the leading side-effect-free
    // prefix of `bb`, plus statically dereferenceable loads along a pure single-pred
    // non-cold successor chain (up to 2 hops) so post-bounds-check hot reloads also hoist.
    struct PreCand {
        iid: InstId,
        old_res: ValueId,
        ptr: ValueId,
        res_ty: TypeId,
        size_u64: u64,
        align: u32,
        from_succ: bool,
    }
    let mut candidates: Vec<PreCand> = Vec::new();
    let mut bb_pure_to_term = true;
    let mut scanned = 0usize;
    let bb_last = func.blocks[bb.index()].last_inst;
    for iid in func.block_insts(bb) {
        if iid == bb_last {
            break;
        }
        if scanned >= MAX_PRE_SCAN_INSTS || candidates.len() >= MAX_PRE_LOADS_PER_BLOCK {
            bb_pure_to_term = false;
            break;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            continue;
        }
        scanned += 1;
        if inst.op == Opcode::Load {
            if inst.flags.contains(InstFlags::VOLATILE) || inst.result.is_invalid() {
                bb_pure_to_term = false;
                break;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2
                && let Some(res_ty) = func.value_type(inst.result)
                && let Some(sz) = res_ty.byte_size(ptr_bytes)
                && matches!(sz, 1 | 2 | 4 | 8)
                && !res_ty.is_vec()
            {
                let ptr = resolve_val(replacements, ValueId::new(ops[0]));
                let align = ops[1].max(1);
                candidates.push(PreCand {
                    iid,
                    old_res: inst.result,
                    ptr,
                    res_ty,
                    size_u64: u64::from(sz),
                    align,
                    from_succ: false,
                });
            }
            continue;
        }
        if !is_pure_non_trapping(inst.op) {
            bb_pure_to_term = false;
            break;
        }
    }

    // Walk up to `MAX_SUCC_CHAIN_HOPS` unique non-cold single-pred successors of `bb`
    // when `bb` itself has no memory writes/calls before its branch terminator.
    if bb_pure_to_term && candidates.len() < MAX_PRE_LOADS_PER_BLOCK {
        let mut cur = bb;
        for _ in 0..MAX_SUCC_CHAIN_HOPS {
            let term_id = func.blocks[cur.index()].last_inst;
            if term_id.is_invalid() {
                break;
            }
            let term = func.insts[term_id.index()];
            let next_hot = match term.op {
                Opcode::Jump => {
                    let ops = func.inst_raw_operands(&term);
                    ops.first().map(|&w| BlockId::new(w))
                }
                Opcode::Branch => {
                    let ops = func.inst_raw_operands(&term);
                    if ops.len() >= 3 {
                        let t = BlockId::new(ops[1]);
                        let f = BlockId::new(ops[2]);
                        let t_ok = t != cur
                            && t != bb
                            && !func.blocks[t.index()].cold
                            && cfg_info.preds(t) == [cur];
                        let f_ok = f != cur
                            && f != bb
                            && !func.blocks[f.index()].cold
                            && cfg_info.preds(f) == [cur];
                        if t_ok && !f_ok {
                            Some(t)
                        } else if f_ok && !t_ok {
                            Some(f)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(succ) = next_hot else { break };
            if succ == bb || func.blocks[succ.index()].cold || cfg_info.preds(succ) != [cur] {
                break;
            }
            let sf = func.blocks[succ.index()].first_inst;
            if sf.is_valid() && func.insts[sf.index()].op.is_eh_pad() {
                break;
            }
            let slast = func.blocks[succ.index()].last_inst;
            let mut succ_pure = true;
            for iid in func.block_insts(succ) {
                if iid == slast {
                    break;
                }
                if scanned >= MAX_PRE_SCAN_INSTS || candidates.len() >= MAX_PRE_LOADS_PER_BLOCK {
                    succ_pure = false;
                    break;
                }
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    continue;
                }
                scanned += 1;
                if inst.op == Opcode::Load {
                    if inst.flags.contains(InstFlags::VOLATILE) || inst.result.is_invalid() {
                        succ_pure = false;
                        break;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2
                        && let Some(res_ty) = func.value_type(inst.result)
                        && let Some(sz) = res_ty.byte_size(ptr_bytes)
                        && matches!(sz, 1 | 2 | 4 | 8)
                        && !res_ty.is_vec()
                    {
                        let ptr = resolve_val(replacements, ValueId::new(ops[0]));
                        let align = ops[1].max(1);
                        candidates.push(PreCand {
                            iid,
                            old_res: inst.result,
                            ptr,
                            res_ty,
                            size_u64: u64::from(sz),
                            align,
                            from_succ: true,
                        });
                    }
                    continue;
                }
                if !is_pure_non_trapping(inst.op) {
                    succ_pure = false;
                    break;
                }
            }
            if !succ_pure {
                break;
            }
            cur = succ;
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Share the split block between loads moved to the same edge.
    let mut split_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut saw_remaining_trapping = false;
    let mut seeded: Vec<MemEntry> = Vec::new();
    for cand in candidates {
        let PreCand {
            iid,
            old_res,
            ptr,
            res_ty,
            size_u64,
            align,
            from_succ,
        } = cand;
        let d_load = decomp_cache
            .entry(ptr)
            .or_insert_with(|| decompose_ptr(func, module, ptr))
            .clone();

        let mut avail: Vec<(BlockId, ValueId)> = Vec::with_capacity(preds.len());
        let mut avail_const_mem: Vec<Option<MemConst>> = Vec::with_capacity(preds.len());
        let mut missing: Vec<BlockId> = Vec::new();
        let mut saw_memset_const = false;
        let mut direct_ptrs = !from_succ && res_ty == TypeId::PTR;
        for &p in preds {
            let mut found_val: Option<(ValueId, Option<MemConst>)> = None;
            if let Some(entries) = mem_states[p.index()].as_deref() {
                for entry in entries.iter().rev() {
                    // Scalarization often stores a pointer via a pointer-sized
                    // integer. Recover only the original pointer of a lossless cast.
                    let stored_ptr = if res_ty == TypeId::PTR && entry.size == size_u64
                        && entry.ty.int_bits() == Some((size_u64 * 8) as u8)
                        && entry.val.is_valid()
                    {
                        func.value_meta(entry.val)
                            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                            .and_then(|m| func.insts.get(m.def as usize))
                            .filter(|i| i.op == Opcode::PtrToInt)
                            .map(|i| ValueId::new(func.inst_raw_operands(i)[0]))
                    } else {
                        None
                    };
                    if entry.size == size_u64
                        && (entry.ty == res_ty || stored_ptr.is_some()
                            || (entry.val.is_invalid() && entry.const_mem.is_some()))
                    {
                        let d_e = decomp_cache.get(&entry.ptr);
                        let matched = if d_e.is_some() {
                            same_exact_addr(ptr, &d_load, entry.ptr, d_e)
                        } else {
                            let d_tmp = decompose_ptr(func, module, entry.ptr);
                            let ok = same_exact_addr(ptr, &d_load, entry.ptr, Some(&d_tmp));
                            decomp_cache.insert(entry.ptr, d_tmp);
                            ok
                        };
                        if matched {
                            if entry.val.is_invalid() && entry.const_mem.is_some() {
                                saw_memset_const = true;
                                break;
                            }
                            if (entry.ty == res_ty || stored_ptr.is_some()) && entry.val.is_valid() {
                                let rv = resolve_val(replacements, stored_ptr.unwrap_or(entry.val));
                                if val_dominates_block(func, dom, rv, p) {
                                    direct_ptrs &= entry.ptr == ptr && entry.ty == TypeId::PTR;
                                    found_val = Some((rv, if stored_ptr.is_some() { None } else { entry.const_mem }));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if saw_memset_const {
                break;
            }
            if let Some((v, cm)) = found_val {
                avail.push((p, v));
                avail_const_mem.push(cm);
            } else {
                missing.push(p);
            }
        }

        if saw_memset_const || avail.is_empty() {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        }

        if missing.is_empty() {
            // If all predecessors agree on one dominating value or one identical constant
            // memory value, let normal GVN / `intersect_pred_mem_states` fold it without a Phi.
            // For two hot paths, only merge direct pointer values at the same SSA
            // address on dedicated edges. Let GVN reuse a previously seeded load.
            let first_v = avail[0].1;
            let same_const = avail_const_mem[0].is_some()
                && avail_const_mem.iter().all(|&cm| cm == avail_const_mem[0]);
            if (preds.len() == 2
                && (!direct_ptrs
                    || avail[1].1 == first_v
                    || preds.iter().any(|&p| cfg_info.succs(p) != [bb])
                    || seeded.iter().any(|e| e.ptr == ptr && e.ty == res_ty)))
                || same_const
                || (avail.iter().all(|&(_, v)| v == first_v)
                    && val_dominates_block(func, dom, first_v, bb))
            {
                if !from_succ {
                    saw_remaining_trapping = true;
                }
                continue;
            }
            let eff_avail: Vec<(BlockId, ValueId)> = avail
                .iter()
                .map(|&(p, v)| (split_map.get(&p).copied().unwrap_or(p), v))
                .collect();
            let preserve_nn = if res_ty == TypeId::PTR
                && (func
                    .value_meta(old_res)
                    .is_some_and(|m| m.flags.contains(ValueFlags::NON_NULL))
                    || eff_avail.iter().all(|&(_, v)| {
                        func.value_meta(v)
                            .is_some_and(|m| m.flags.contains(ValueFlags::NON_NULL))
                    }))
            {
                ValueFlags::NON_NULL
            } else {
                ValueFlags::NONE
            };
            let phi = insert_phi_at_top(func, bb, res_ty, preserve_nn, &eff_avail);
            replacements.resize(func.values.len(), None);
            replacements[old_res.index()] = Some(phi);
            dead_insts.push(iid);
            seeded.push(MemEntry {
                ptr,
                size: size_u64,
                ty: res_ty,
                val: phi,
                const_mem: None,
                iid: InstId::INVALID,
            });
            continue;
        }

        // Partial redundancy (Load PRE): hoist `Load` onto each missing edge.
        if missing.len() > MAX_PRE_MISSING_PREDS {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        }
        let statically_deref = is_ptr_statically_deref(func, &d_load, size_u64);
        if (from_succ || saw_remaining_trapping) && !statically_deref {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        }
        let Some(hoist_plan) = plan_hoist_ptr(func, dom, replacements, ptr, bb) else {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        };
        // A known flag makes the following test constant on the storing edge.
        // Match both a diamond and a triangle after an empty arm was bypassed.
        let flag = !from_succ && preds.len() == 2 && avail.len() == 1 && res_ty == TypeId::I8
            && cfg_info.succs(avail[0].0) == [bb]
            && const_int_of(func, avail[0].1).is_some()
            && {
                let next = func.inst_links[iid.index()].next;
                let term = &func.insts[bb_last.index()];
                next.is_valid() && term.op == Opcode::Branch && {
                    let trunc = &func.insts[next.index()];
                    trunc.op == Opcode::Trunc && func.inst_links[next.index()].next == bb_last
                        && func.inst_raw_operands(trunc).first() == Some(&old_res.raw())
                        && func.inst_raw_operands(term).first() == Some(&trunc.result.raw())
                }
            };
        let mut missing_kinds: Vec<(BlockId, bool)> = Vec::with_capacity(missing.len());
        let mut all_hoistable = true;
        for &mp in &missing {
            if split_map.contains_key(&mp) {
                missing_kinds.push((mp, true));
            } else if let Some(needs_split) =
                missing_pred_hoist_kind(func, module, cfg_info, mp, bb,
                    flag && cfg_info.succs(mp).contains(&avail[0].0), branches_to_fold)
            {
                missing_kinds.push((mp, needs_split));
            } else {
                all_hoistable = false;
                break;
            }
        }
        if !all_hoistable {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        }
        let any_missing_cold = missing
            .iter()
            .any(|&mp| is_pred_cold_or_cold_call(func, module, mp));
        let init_path = !from_succ && preds.len() == 2 && missing.len() == 1
            && (split_map.contains_key(&missing[0]) || dispatch_default(func, missing[0], bb))
            && cfg_info.succs(avail[0].0) == [bb];
        if !any_missing_cold && !flag && (from_succ || (!init_path && avail.len() <= missing.len())) {
            if !from_succ {
                saw_remaining_trapping = true;
            }
            continue;
        }

        // Materialize any needed edge splits before building `incomings` so all
        // existing Phis in `bb` (including earlier Load PRE Phis) stay synchronized.
        let mut hoisted_targets: Vec<BlockId> = Vec::with_capacity(missing_kinds.len());
        for &(mp, needs_split) in &missing_kinds {
            let target_bb = if needs_split {
                if let Some(&sb) = split_map.get(&mp) {
                    sb
                } else {
                    let sb = split_load_edge(func, mp, bb);
                    if flag && !any_missing_cold {
                        func.blocks[sb.index()].cold = false;
                    }
                    split_map.insert(mp, sb);
                    *cfg_changed = true;
                    sb
                }
            } else {
                mp
            };
            hoisted_targets.push(target_bb);
        }

        let load_nn = if res_ty == TypeId::PTR
            && func
                .value_meta(old_res)
                .is_some_and(|m| m.flags.contains(ValueFlags::NON_NULL))
        {
            ValueFlags::NON_NULL
        } else {
            ValueFlags::NONE
        };
        let mut incomings: Vec<(BlockId, ValueId)> = Vec::with_capacity(preds.len());
        for &(p, v) in &avail {
            incomings.push((split_map.get(&p).copied().unwrap_or(p), v));
        }
        for &target_bb in &hoisted_targets {
            let term = func.blocks[target_bb.index()].last_inst;
            let mp_ptr = match hoist_plan {
                HoistPtrPlan::Reuse(p) => p,
                HoistPtrPlan::OffsetFrom {
                    base,
                    off_ty,
                    off_bits,
                } => {
                    let c_off = insert_const_int_before(func, term, off_ty, off_bits);
                    insert_val_before(
                        func,
                        term,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[base.raw(), c_off.raw()],
                        0,
                    )
                }
            };
            // Only attach `NON_NULL` on the hoisted load when `bb` itself executed the load
            // unconditionally (`!from_succ`) or all available predecessors also proved `NON_NULL`.
            let hoisted_nn = if !from_succ { load_nn } else { ValueFlags::NONE };
            let hoisted_v = insert_val_before(
                func,
                term,
                Opcode::Load,
                res_ty,
                hoisted_nn,
                &[mp_ptr.raw(), align],
                0,
            );
            incomings.push((target_bb, hoisted_v));
        }
        let phi_nn = if load_nn.contains(ValueFlags::NON_NULL)
            || (res_ty == TypeId::PTR
                && incomings.iter().all(|&(_, v)| {
                    func.value_meta(v)
                        .is_some_and(|m| m.flags.contains(ValueFlags::NON_NULL))
                }))
        {
            ValueFlags::NON_NULL
        } else {
            ValueFlags::NONE
        };
        let phi = insert_phi_at_top(func, bb, res_ty, phi_nn, &incomings);
        replacements.resize(func.values.len(), None);
        replacements[old_res.index()] = Some(phi);
        dead_insts.push(iid);
        seeded.push(MemEntry {
            ptr,
            size: size_u64,
            ty: res_ty,
            val: phi,
            const_mem: None,
            iid: InstId::INVALID,
        });
    }

    seeded
}

/// If `load_ptr` is defined by `Opcode::Select(cond, p1, p2)` and BOTH `p1` and `p2`
/// have live, matching `(ty == res_ty, size == load_size)` entries in `mem_state`
/// (with no intervening clobber), emits `Select(cond, v1, v2)` right before `load_iid`
/// (or returns `v1` directly if `v1 == v2`) so branchless swaps like
/// `core::slice::sort::shared::smallsort::swap_if_less` avoid redundant dependent reloads
/// and keep sorting networks in registers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward_select_load(
    func: &mut Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    replacements: &[Option<ValueId>],
    load_iid: InstId,
    load_ptr: ValueId,
    res_ty: TypeId,
    load_size: u64,
    mem_state: &[MemEntry],
) -> Option<ValueId> {
    if mem_state.is_empty() || !load_ptr.is_valid() || res_ty.is_void() {
        return None;
    }
    let meta = func.value_meta(load_ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_idx = meta.def as usize;
    if !func.inst_links.get(def_idx)?.block.is_valid() {
        return None;
    }
    let def_inst = func.insts[def_idx];
    if def_inst.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(&def_inst);
    if ops.len() < 3 {
        return None;
    }
    let cond = resolve_val(replacements, ValueId::new(ops[0]));
    if func.value_type(cond) != Some(TypeId::I1) {
        return None;
    }
    let p1 = resolve_val(replacements, ValueId::new(ops[1]));
    let p2 = resolve_val(replacements, ValueId::new(ops[2]));
    ensure_decomp(decomp_cache, func, module, p1);
    ensure_decomp(decomp_cache, func, module, p2);
    let lookup = |p: ValueId, decomp: &FxHashMap<ValueId, PtrDecomp>| -> Option<ValueId> {
        let e = mem_state.iter().rev().find(|e| {
            e.val.is_valid()
                && e.ty == res_ty
                && ((e.ptr == p && e.size == load_size)
                    || alias_cached(func, module, escapes, param_safe, decomp, p, load_size, e.ptr, e.size)
                        == AliasResult::MustAlias)
        })?;
        let v = resolve_val(replacements, e.val);
        (v.is_valid() && func.value_type(v) == Some(res_ty)).then_some(v)
    };
    let v1 = lookup(p1, decomp_cache)?;
    let v2 = lookup(p2, decomp_cache)?;
    if v1 == v2 {
        return Some(v1);
    }
    let next_id = func.insts.len() as u32;
    let sel_v = func.alloc_value(next_id, res_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), v1.raw(), v2.raw()]);
    func.insert_inst_before(
        load_iid,
        Inst {
            op: Opcode::Select,
            flags: InstFlags::NONE,
            result: sel_v,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Some(sel_v)
}

/// If a non-volatile scalar `Memcpy`/`Memmove` of size `1 | 2 | 4 | 8` reads from either
/// a direct pointer or `Select(cond, p1, p2)` whose source location(s) have live matching
/// scalar `MustAlias` entries in `mem_state`, replaces the copy with an explicit `Select`
/// (when needed) + `Store(dst, val, align)` emitted right before `copy_iid` and returns
/// `(val, ty, store_iid)` so GVN can mark the copy dead and keep `dst` live in `mem_state`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_forward_scalar_memcpy(
    func: &mut Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    replacements: &mut Vec<Option<ValueId>>,
    copy_iid: InstId,
    dst: ValueId,
    src: ValueId,
    len_u64: u64,
    align: u32,
    mem_state: &[MemEntry],
) -> Option<(ValueId, TypeId, InstId)> {
    if mem_state.is_empty()
        || !src.is_valid()
        || !dst.is_valid()
        || !matches!(len_u64, 1 | 2 | 4 | 8)
    {
        return None;
    }
    let ptr_bytes = module.map_or(8, |m| m.target.pointer_bytes()) as u32;
    let lookup_scalar = |p: ValueId, decomp: &FxHashMap<ValueId, PtrDecomp>| -> Option<(ValueId, TypeId)> {
        let e = mem_state.iter().rev().find(|e| {
            e.val.is_valid()
                && !e.ty.is_void()
                && !e.ty.is_vec()
                && e.ty.pair_elements().is_none()
                && e.ty.byte_size(ptr_bytes) == Some(len_u64 as u32)
                && ((e.ptr == p && e.size == len_u64)
                    || alias_cached(func, module, escapes, param_safe, decomp, p, len_u64, e.ptr, e.size)
                        == AliasResult::MustAlias)
        })?;
        let v = resolve_val(replacements, e.val);
        (v.is_valid() && func.value_type(v) == Some(e.ty)).then_some((v, e.ty))
    };

    let (val, val_ty) = if let Some(meta) = func.value_meta(src)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
        && func
            .inst_links
            .get(meta.def as usize)
            .is_some_and(|l| l.block.is_valid())
        && func.insts[meta.def as usize].op == Opcode::Select
    {
        let def_inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&def_inst);
        if ops.len() < 3 {
            return None;
        }
        let cond = resolve_val(replacements, ValueId::new(ops[0]));
        if func.value_type(cond) != Some(TypeId::I1) {
            return None;
        }
        let p1 = resolve_val(replacements, ValueId::new(ops[1]));
        let p2 = resolve_val(replacements, ValueId::new(ops[2]));
        ensure_decomp(decomp_cache, func, module, p1);
        ensure_decomp(decomp_cache, func, module, p2);
        let (v1, ty1) = lookup_scalar(p1, decomp_cache)?;
        let (v2, ty2) = lookup_scalar(p2, decomp_cache)?;
        if ty1 != ty2 {
            return None;
        }
        if v1 == v2 {
            (v1, ty1)
        } else {
            let next_id = func.insts.len() as u32;
            let sel_v = func.alloc_value(next_id, ty1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[cond.raw(), v1.raw(), v2.raw()]);
            let sel_iid = func.insert_inst_before(
                copy_iid,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: sel_v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            func.values[sel_v.index()].def = sel_iid.raw();
            if replacements.len() < func.values.len() {
                replacements.resize(func.values.len(), None);
            }
            (sel_v, ty1)
        }
    } else {
        ensure_decomp(decomp_cache, func, module, src);
        lookup_scalar(src, decomp_cache)?
    };

    let (ops_start, ops_len) = func.push_operands(&[dst.raw(), val.raw(), align.max(1)]);
    let store_iid = func.insert_inst_before(
        copy_iid,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Some((val, val_ty, store_iid))
}

#[cfg(test)]
mod tests {
    use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        Opcode, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn full_pointer_join_uses_both_edges_without_inserting_loads() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Case {
            Distinct,
            Same,
            Volatile,
            Clobber,
            Cast,
        }
        use Case::{Cast, Clobber, Distinct, Same, Volatile};

        for case in [Distinct, Same, Volatile, Clobber, Cast] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "pointer_join",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I1],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let (base, x, other, cond) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let entry = b.create_block();
            let join = b.create_block();
            let keep = b.create_block();
            let update = b.create_block();
            b.switch_to_block(entry);
            let off = b.const_int(TypeId::I64, 16);
            let field = b.ptr_offset(base, off);
            b.store(field, x, 8);
            b.store(base, x, 8);
            b.branch(cond, keep, update);
            b.switch_to_block(keep);
            b.jump(join);
            b.switch_to_block(update);
            let one = b.const_int(TypeId::I64, 1);
            let y = b.ptr_offset(x, one);
            let stored = match case {
                Same => x,
                Cast => b.cast(Opcode::PtrToInt, y, TypeId::I64),
                _ => y,
            };
            b.store(field, stored, 8);
            b.store(base, y, 8);
            if case == Clobber {
                b.store(other, x, 8);
            }
            b.jump(join);
            b.switch_to_block(join);
            let flags = if case == Volatile { InstFlags::VOLATILE } else { InstFlags::NONE };
            let result = b.load_with_flags(field, TypeId::PTR, 8, flags);
            b.ret(&[result]);
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();

            let f = &m.functions[fid.index()];
            assert_eq!(f.blocks.len(), 4);
            for bb in [entry, keep, update, join] {
                let count = |op| f.block_insts(bb).filter(|i| f.insts[i.index()].op == op).count();
                let reload = bb == join && matches!(case, Volatile | Clobber | Cast);
                assert_eq!(count(Opcode::Load), usize::from(reload), "{case:?}");
                assert_eq!(count(Opcode::Phi), usize::from(bb == join && case == Distinct), "{case:?}");
            }
            if case == Distinct {
                let phi = &f.insts[f.blocks[join.index()].first_inst.index()];
                let inputs = f.phi_incomings(phi);
                assert!(inputs.contains(&(keep, x)) && inputs.contains(&(update, y)));
            }
        }
    }

    #[test]
    fn forward_byte_flag_on_storing_arm_only() {
        for (triangle, volatile) in [(true, false), (false, false), (true, true)] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function("flag", vec![TypeId::PTR, TypeId::I1],
                vec![TypeId::I1], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let (p, cond) = (b.param(0), b.param(1));
            let entry = b.create_block();
            let clear = b.create_block();
            let join = b.create_block();
            let skip = if triangle { join } else { b.create_block() };
            let yes = b.create_block();
            let no = b.create_block();
            b.switch_to_block(entry);
            b.branch(cond, clear, skip);
            b.switch_to_block(clear);
            let zero = b.const_int(TypeId::I8, 0);
            b.store(p, zero, 1);
            b.jump(join);
            if !triangle {
                b.switch_to_block(skip);
                b.jump(join);
            }
            b.switch_to_block(join);
            let flags = if volatile { InstFlags::VOLATILE } else { InstFlags::NONE };
            let byte = b.load_with_flags(p, TypeId::I8, 1, flags);
            let bit = b.cast(Opcode::Trunc, byte, TypeId::I1);
            b.branch(bit, yes, no);
            for (bb, n) in [(yes, 1), (no, 0)] {
                b.switch_to_block(bb);
                let result = b.const_int(TypeId::I1, n);
                b.ret(&[result]);
            }
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            let f = &m.functions[fid.index()];
            let has = |bb, op| f.block_insts(bb).any(|i| f.insts[i.index()].op == op);
            assert_eq!(has(join, Opcode::Load), volatile);
            assert_eq!(has(join, Opcode::Phi), !volatile);
            assert!(!has(entry, Opcode::Load) && !has(clear, Opcode::Load));
            let term = &f.insts[f.blocks[entry.index()].last_inst.index()];
            let other = wz_ir::BlockId::new(f.inst_raw_operands(term)[2]);
            assert!(has(other, Opcode::Load));
            assert!(!f.blocks[other.index()].cold);
        }
    }

    #[test]
    fn forward_initial_pointer_only_on_unique_dispatch_default() {
        for shared in [false, true] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "init_or_resume",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I1, TypeId::I32],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let (slot, value, init, state) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let entry = b.create_block();
            let fresh = b.create_block();
            let resume = b.create_block();
            let done = b.create_block();
            let failed = b.create_block();
            let join = b.create_block();
            b.switch_to_block(entry);
            b.branch(init, fresh, resume);
            b.switch_to_block(fresh);
            let bits = b.cast(Opcode::PtrToInt, value, TypeId::I64);
            b.store(slot, bits, 8);
            b.jump(join);
            b.switch_to_block(resume);
            let mut cases = vec![(1, done), (2, failed)];
            if shared {
                cases.push((3, join));
            }
            b.switch(state, join, cases);
            for bb in [done, failed] {
                b.switch_to_block(bb);
                b.ret(&[value]);
            }
            b.switch_to_block(join);
            let result = b.load(slot, TypeId::PTR, 8);
            b.ret(&[result]);
            b.finish();
            let mut m = mb.finish();
            for bb in [done, failed] {
                m.functions[fid.index()].blocks[bb.index()].cold = true;
            }
            verify_module(&m).unwrap();
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            let f = &m.functions[fid.index()];
            let has = |bb, op| f.block_insts(bb).any(|i| f.insts[i.index()].op == op);
            assert_eq!(has(join, Opcode::Load), shared);
            assert_eq!(has(join, Opcode::Phi), !shared);
            assert!(!has(resume, Opcode::Load));
            let switch = &f.insts[f.blocks[resume.index()].last_inst.index()];
            let default = wz_ir::BlockId::new(f.inst_raw_operands(switch)[1]);
            assert!(has(default, Opcode::Load));
            assert_eq!(default == join, shared);
        }
    }

    #[test]
    fn gvn_load_pre_rematerializes_merge_local_offset_in_cold_pred() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "field",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I8, TypeId::PTR],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let (p, cond) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let hot = fb.create_block();
        let cold = fb.create_block();
        let merge = fb.create_block();
        fb.switch_to_block(entry);
        let off = fb.const_int(TypeId::I64, 1);
        fb.branch(cond, hot, cold);

        fb.switch_to_block(hot);
        let addr = fb.ptr_offset(p, off);
        let one = fb.const_int(TypeId::I8, 1);
        fb.store(addr, one, 1);
        fb.jump(merge);
        fb.switch_to_block(cold);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let addr = fb.ptr_offset(p, off);
        let val = fb.load(addr, TypeId::I8, 1);
        fb.ret(&[val, addr]);
        fb.finish();

        let mut module = mb.finish();
        module.functions[fid.index()].blocks[cold.index()].cold = true;
        verify_module(&module).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // PRE must still forward the hot store and rebuild the address on the cold path.
        let f = &module.functions[fid.index()];
        let has = |bb, op| f.block_insts(bb).any(|i| f.insts[i.index()].op == op);
        assert!(has(cold, Opcode::PtrOffset) && has(cold, Opcode::Load));
        assert!(!has(merge, Opcode::Load));
    }

    #[test]
    fn gvn_load_pre_eliminates_hot_merge_loads_across_cold_slow_call_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Cold slow helper: increments `self.index` ([p + 16]) by 3.
        let slow_fid = mb.declare_function(
            "slow_advance",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(slow_fid);
            let p = fb.param(0);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c3 = fb.const_int(TypeId::I64, 3);
            let pidx = fb.ptr_offset(p, c16);
            let cur = fb.load(pidx, TypeId::I64, 8);
            let nxt = fb.binop(Opcode::Add, InstFlags::NONE, cur, c3);
            fb.store(pidx, nxt, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // Caller: `param_deref 0: 24, 8` (`{ ptr, len, index }`).
        // Fast path stores `index + 5`; slow path calls cold `slow_advance(p)`;
        // merge reloads `index` ([p + 16]) and `len` ([p + 8]) and returns `index + len`.
        let caller_fid = mb.declare_function(
            "parse_like",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_fid);
            let (p, take_fast) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let fast = fb.create_block();
            let slow = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let plen0 = fb.ptr_offset(p, c8);
            let _len0 = fb.load(plen0, TypeId::I64, 8);
            let pidx0 = fb.ptr_offset(p, c16);
            let idx0 = fb.load(pidx0, TypeId::I64, 8);
            fb.branch(take_fast, fast, slow);

            fb.switch_to_block(fast);
            let c5 = fb.const_int(TypeId::I64, 5);
            let idx_fast = fb.binop(Opcode::Add, InstFlags::NONE, idx0, c5);
            fb.store(pidx0, idx_fast, 8);
            fb.jump(merge);

            fb.switch_to_block(slow);
            fb.call(slow_fid, &[p], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            // Use fresh `ptr_offset` inside `merge` to verify `OffsetFrom` pointer materialization!
            let c16_m = fb.const_int(TypeId::I64, 16);
            let c8_m = fb.const_int(TypeId::I64, 8);
            let pidx_m = fb.ptr_offset(p, c16_m);
            let idx_m = fb.load(pidx_m, TypeId::I64, 8);
            let plen_m = fb.ptr_offset(p, c8_m);
            let len_m = fb.load(plen_m, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, idx_m, len_m);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut orig = mb.finish();
        orig.functions[slow_fid.index()].meta.cold = true;
        orig.functions[caller_fid.index()].set_param_deref(0, 24, 8);
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        // Merge block (last block with `Return`) must have ZERO loads remaining.
        let caller = &opt.functions[caller_fid.index()];
        let ret_bb = (0..caller.blocks.len())
            .find(|&bi| {
                let last = caller.blocks[bi].last_inst;
                last.is_valid() && caller.insts[last.index()].op == Opcode::Return
            })
            .unwrap();
        let merge_loads = caller
            .block_insts(wz_ir::BlockId::from_usize(ret_bb))
            .filter(|iid| caller.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(merge_loads, 0, "expected Load PRE to eliminate both hot merge loads");

        for take_fast in [0i64, 1i64] {
            let run_one = |m: &wz_ir::Module| -> i64 {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let mut buf = [0u8; 24];
                buf[8..16].copy_from_slice(&100u64.to_le_bytes());
                buf[16..24].copy_from_slice(&10u64.to_le_bytes());
                let p = interp.memory_mut().alloc_external(&buf, 8, true);
                let out = interp
                    .run(caller_fid, &[InterpValue::Ptr(p), InterpValue::bool_val(take_fast != 0)])
                    .unwrap();
                match out.status {
                    InterpStatus::Returned(vs) => match vs[0] {
                        InterpValue::Int { bits, .. } => bits as i64,
                        _ => panic!("expected int"),
                    },
                    other => panic!("unexpected: {other:?}"),
                }
            };
            assert_eq!(run_one(&orig), run_one(&opt), "mismatch for take_fast={take_fast}");
        }
    }

    #[test]
    fn gvn_load_pre_respects_trap_safety_for_unverified_second_load() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let slow_fid = mb.declare_function("clobber", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(slow_fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            fb.ret(&[]);
            fb.finish();
        }
        let fid = mb.declare_function(
            "trap_guard",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (p0, p1, flag) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let fast = fb.create_block();
            let slow = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let cmp = fb.icmp(ICmpPred::Ne, c1, c1);
            let _ = cmp;
            fb.branch(flag, fast, slow);

            fb.switch_to_block(fast);
            fb.store(p1, c1, 8);
            fb.jump(merge);

            fb.switch_to_block(slow);
            fb.call(slow_fid, &[p0], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            // `p0` is NOT available on any pred so `v0` stays in `merge`; `p1` has NO
            // `param_deref` and MUST NOT hoist past un-eliminated trapping `v0`.
            let v0 = fb.load(p0, TypeId::I64, 8);
            let v1 = fb.load(p1, TypeId::I64, 8);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, v0, v1);
            fb.ret(&[s]);
            fb.finish();
        }
        let mut orig = mb.finish();
        orig.functions[slow_fid.index()].meta.cold = true;
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = &opt.functions[fid.index()];
        let merge_bb = wz_ir::BlockId::new(3);
        let remaining_loads = f
            .block_insts(merge_bb)
            .filter(|iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(remaining_loads, 2, "unverified second load must not hoist past un-hoisted first load");
    }

    #[test]
    fn gvn_load_pre_splits_cold_branch_edge_and_hoists_succ_deref_load_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let err_fid = mb.declare_function(
            "cold_err_check",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(err_fid);
            let p = fb.param(0);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c1 = fb.const_int(TypeId::I64, 1);
            let pidx = fb.ptr_offset(p, c16);
            let cur = fb.load(pidx, TypeId::I64, 8);
            let nxt = fb.binop(Opcode::Add, InstFlags::NONE, cur, c1);
            fb.store(pidx, nxt, 8);
            // Return 0 (fall back to merge) when cur == 10, else return 1 (error).
            let c10 = fb.const_int(TypeId::I64, 10);
            let is_ok = fb.icmp(ICmpPred::Eq, cur, c10);
            let c0 = fb.const_int(TypeId::I64, 0);
            let res = fb.select(is_ok, c0, c1);
            fb.ret(&[res]);
            fb.finish();
        }

        let caller_fid = mb.declare_function(
            "colon_merge_like",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_fid);
            let (p, take_fast) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let fast = fb.create_block();
            let cold_err = fb.create_block();
            let err_ret = fb.create_block();
            let merge = fb.create_block();
            let eof_ret = fb.create_block();
            let hot_succ = fb.create_block();

            fb.switch_to_block(entry);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let _base0 = fb.load(p, TypeId::I64, 8);
            let plen0 = fb.ptr_offset(p, c8);
            let _len0 = fb.load(plen0, TypeId::I64, 8);
            let pidx0 = fb.ptr_offset(p, c16);
            let idx0 = fb.load(pidx0, TypeId::I64, 8);
            fb.branch(take_fast, fast, cold_err);

            fb.switch_to_block(fast);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.binop(Opcode::Add, InstFlags::NONE, idx0, c1);
            fb.store(pidx0, idx1, 8);
            fb.jump(merge);

            fb.switch_to_block(cold_err);
            let rc = fb.call(err_fid, &[p], TypeId::I64, None, None).unwrap();
            let c0 = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, rc, c0);
            fb.branch(is_zero, merge, err_ret);

            fb.switch_to_block(err_ret);
            let cerr = fb.const_int(TypeId::I64, 999);
            fb.ret(&[cerr]);

            fb.switch_to_block(merge);
            let len_m = fb.load(plen0, TypeId::I64, 8);
            let idx_m = fb.load(pidx0, TypeId::I64, 8);
            let in_b = fb.icmp(ICmpPred::Ult, idx_m, len_m);
            fb.branch(in_b, hot_succ, eof_ret);

            fb.switch_to_block(eof_ret);
            let ceof = fb.const_int(TypeId::I64, 777);
            fb.ret(&[ceof]);

            fb.switch_to_block(hot_succ);
            let base_m = fb.load(p, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, base_m, idx_m);
            let sum2 = fb.binop(Opcode::Add, InstFlags::NONE, sum, len_m);
            fb.ret(&[sum2]);
            fb.finish();
        }
        let mut orig = mb.finish();
        orig.functions[err_fid.index()].meta.cold = true;
        orig.functions[caller_fid.index()].set_param_deref(0, 24, 8);
        orig.functions[caller_fid.index()].blocks[5].cold = true; // eof_ret
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        // Both `merge` (block 4) and `hot_succ` (block 6) must have ZERO loads remaining.
        let f = &opt.functions[caller_fid.index()];
        for &bi in &[4usize, 6usize] {
            let nloads = f
                .block_insts(wz_ir::BlockId::from_usize(bi))
                .filter(|iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(nloads, 0, "expected 0 loads in hot block {bi}");
        }

        for (take_fast, init_idx) in [(1, 10u64), (0, 10u64), (0, 50u64), (1, 100u64)] {
            let run_one = |m: &wz_ir::Module| -> i64 {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let mut buf = [0u8; 24];
                buf[0..8].copy_from_slice(&1000u64.to_le_bytes());
                buf[8..16].copy_from_slice(&100u64.to_le_bytes());
                buf[16..24].copy_from_slice(&init_idx.to_le_bytes());
                let p = interp.memory_mut().alloc_external(&buf, 8, true);
                let out = interp
                    .run(caller_fid, &[InterpValue::Ptr(p), InterpValue::bool_val(take_fast != 0)])
                    .unwrap();
                match out.status {
                    InterpStatus::Returned(vs) => match vs[0] {
                        InterpValue::Int { bits, .. } => bits as i64,
                        _ => panic!("expected int"),
                    },
                    other => panic!("unexpected: {other:?}"),
                }
            };
            assert_eq!(
                run_one(&orig),
                run_one(&opt),
                "mismatch for take_fast={take_fast} init_idx={init_idx}"
            );
        }
    }

    #[test]
    fn gvn_forwards_load_of_select_ptr_in_branchless_swap() {
        use crate::passes::{DseAdcePass, GvnPass};
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{
            BlockId, CallingConv, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
            Module, ModuleBuilder, Opcode, TypeId, verify_module,
        };
        use wz_target::{OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swap_if_less",
            vec![TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb0 = b.create_block();
            b.switch_to_block(bb0);
            let base = b.param(0);
            let c4 = b.const_int(TypeId::I64, 4);
            let p0 = base;
            let p1 = b.ptr_offset(base, c4);
            let v0 = b.load(p0, TypeId::I32, 4);
            let v1 = b.load(p1, TypeId::I32, 4);
            let is_less = b.icmp(ICmpPred::Ult, v1, v0);
            let q_lo = b.select(is_less, p1, p0);
            let q_hi = b.select(is_less, p0, p1);
            let lo = b.load(q_lo, TypeId::I32, 4);
            let hi = b.load(q_hi, TypeId::I32, 4);
            b.store(p0, lo, 4);
            b.store(p1, hi, 4);
            let r0 = b.load(p0, TypeId::I32, 4);
            b.ret(&[r0]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = &opt.functions[fid.index()];
        let nloads = f
            .block_insts(BlockId::from_usize(0))
            .filter(|iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(nloads, 2, "expected only the 2 initial loads, got {nloads}");

        for (a, b_val) in [(10u32, 3u32), (3, 10), (7, 7)] {
            let run_one = |m: &Module| -> (u32, u32, u32) {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let mut buf = [0u8; 8];
                buf[0..4].copy_from_slice(&a.to_le_bytes());
                buf[4..8].copy_from_slice(&b_val.to_le_bytes());
                let p = interp.memory_mut().alloc_external(&buf, 4, true);
                let out = interp.run(fid, &[InterpValue::Ptr(p)]).unwrap();
                let ret = match out.status {
                    InterpStatus::Returned(vs) => vs[0].as_u64().unwrap() as u32,
                    other => panic!("unexpected: {other:?}"),
                };
                let bytes = interp.memory().read_alloc_bytes(p.alloc.unwrap()).unwrap();
                let o0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
                let o1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
                (ret, o0, o1)
            };
            assert_eq!(run_one(&orig), run_one(&opt));
            assert_eq!(run_one(&opt), (a.min(b_val), a.min(b_val), a.max(b_val)));
        }
    }

    #[test]
    fn gvn_forwards_scalar_memcpy_of_select_ptr_in_small_sort_network() {
        use crate::passes::{DseAdcePass, GvnPass};
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{
            BlockId, CallingConv, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
            Module, ModuleBuilder, Opcode, TypeId, verify_module,
        };
        use wz_target::{OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sort3_memcpy",
            vec![TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb0 = b.create_block();
            b.switch_to_block(bb0);
            let base = b.param(0);
            let tmp_slot = b.create_slot(4, 4);
            let tmp_ptr = b.addr_of_slot(tmp_slot);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let p0 = base;
            let p1 = b.ptr_offset(base, c4);
            let p2 = b.ptr_offset(base, c8);
            for (pa, pb) in [(p0, p1), (p1, p2), (p0, p1)] {
                let va = b.load(pa, TypeId::I32, 4);
                let vb = b.load(pb, TypeId::I32, 4);
                b.store(tmp_ptr, va, 4);
                let lt = b.icmp(ICmpPred::Ult, vb, va);
                let q_lo = b.select(lt, pb, pa);
                let q_hi = b.select(lt, tmp_ptr, pb);
                b.memmove(pa, q_lo, c4, 4, false);
                b.memmove(pb, q_hi, c4, 4, false);
            }
            let mid = b.load(p1, TypeId::I32, 4);
            b.ret(&[mid]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = &opt.functions[fid.index()];
        let n_memmove = f
            .block_insts(BlockId::from_usize(0))
            .filter(|iid| matches!(f.insts[iid.index()].op, Opcode::Memcpy | Opcode::Memmove))
            .count();
        let n_loads = f
            .block_insts(BlockId::from_usize(0))
            .filter(|iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(n_memmove, 0, "expected all scalar select Memcpys/Memmoves forwarded");
        assert_eq!(n_loads, 3, "expected only the 3 initial array loads, got {n_loads}");

        for vals in [[9u32, 3, 6], [1, 2, 3], [5, 5, 2], [8, 4, 1], [2, 9, 4]] {
            let run_one = |m: &Module| -> (u32, [u32; 3]) {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let mut buf = [0u8; 12];
                for (i, v) in vals.iter().enumerate() {
                    buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
                let p = interp.memory_mut().alloc_external(&buf, 4, true);
                let out = interp.run(fid, &[InterpValue::Ptr(p)]).unwrap();
                let ret = match out.status {
                    InterpStatus::Returned(vs) => vs[0].as_u64().unwrap() as u32,
                    other => panic!("unexpected: {other:?}"),
                };
                let bytes = interp.memory().read_alloc_bytes(p.alloc.unwrap()).unwrap();
                let arr = [
                    u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                    u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
                    u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                ];
                (ret, arr)
            };
            let mut want = vals;
            want.sort_unstable();
            assert_eq!(run_one(&orig), run_one(&opt));
            assert_eq!(run_one(&opt), (want[1], want));
        }
    }
}
