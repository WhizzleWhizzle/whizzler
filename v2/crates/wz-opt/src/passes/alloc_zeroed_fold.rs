//! Folds fresh uninitialized Rust heap allocations followed by a zeroing `Memset`,
//! a zero-initialized `Box::new` staging-slot `Memcpy`, or a `SpecFromElem`-style
//! correlated-phi zero `Memset` into `___rust_alloc_zeroed` (`calloc`), eliminating
//! redundant zero-fill passes and staging copies.

#[path = "alloc_zeroed_box.rs"]
mod box_fold;

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    ValueFlags, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::OptLevel;

use crate::analysis::{AllocatorKind, CfgInfo, DomTree, classify_callee_allocator};
use crate::passes::util::{const_int_of, remove_phi_incoming, unlink_inst_clean};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Release-only module pass folding `___rust_alloc(sz, al)` + `Memset(ptr, 0, sz, _)`
/// into `___rust_alloc_zeroed(sz, al)` + removing the redundant `Memset`.
#[derive(Copy, Clone, Debug, Default)]
pub struct AllocZeroedFoldPass;

fn derive_alloc_zeroed_symbol(alloc_name: &str) -> Option<String> {
    match alloc_name {
        "__rust_alloc" => return Some("__rust_alloc_zeroed".to_string()),
        "___rust_alloc" => return Some("___rust_alloc_zeroed".to_string()),
        "__rdl_alloc" => return Some("__rdl_alloc_zeroed".to_string()),
        "___rdl_alloc" => return Some("___rdl_alloc_zeroed".to_string()),
        _ => {}
    }
    if let Some(prefix) = alloc_name.strip_suffix("7___rustc12___rust_alloc") {
        return Some(format!("{prefix}7___rustc19___rust_alloc_zeroed"));
    }
    if let Some(prefix) = alloc_name.strip_suffix("7___rustc11___rdl_alloc") {
        return Some(format!("{prefix}7___rustc18___rdl_alloc_zeroed"));
    }
    None
}

fn peel_ptr_identity(func: &Function, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        let Some(meta) = func.value_meta(v) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(def) = func.insts.get(meta.def as usize) else {
            break;
        };
        match def.op {
            Opcode::Bitcast => {
                if let Some(&raw) = func.inst_raw_operands(def).first() {
                    v = ValueId::new(raw);
                } else {
                    break;
                }
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(def);
                if ops.len() >= 2
                    && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0)
                {
                    v = ValueId::new(ops[0]);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    v
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScaledSize {
    Const(u128),
    Scaled(ValueId, u128),
}

fn canonical_size_expr(func: &Function, v: ValueId) -> ScaledSize {
    if let Some((c, _)) = const_int_of(func, v) {
        return ScaledSize::Const(c);
    }
    let Some(meta) = func.value_meta(v) else {
        return ScaledSize::Scaled(v, 1);
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return ScaledSize::Scaled(v, 1);
    }
    let Some(def) = func.insts.get(meta.def as usize) else {
        return ScaledSize::Scaled(v, 1);
    };
    let ops = func.inst_raw_operands(def);
    match def.op {
        Opcode::Shl if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < 64
            {
                return ScaledSize::Scaled(ValueId::new(ops[0]), 1u128 << sh);
            }
        }
        Opcode::Mul if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some((c, _)) = const_int_of(func, b) {
                return ScaledSize::Scaled(a, c);
            }
            if let Some((c, _)) = const_int_of(func, a) {
                return ScaledSize::Scaled(b, c);
            }
        }
        Opcode::ExtractResult if def.aux == 0 && !ops.is_empty() => {
            let tup = ValueId::new(ops[0]);
            if let Some(tmeta) = func.value_meta(tup)
                && !tmeta.flags.contains(ValueFlags::IS_PARAM)
                && let Some(mdef) = func.insts.get(tmeta.def as usize)
                && mdef.op == Opcode::MulOverflow
                && !mdef.flags.contains(InstFlags::SIGNED)
            {
                let mops = func.inst_raw_operands(mdef);
                if mops.len() >= 2 {
                    let a = ValueId::new(mops[0]);
                    let b = ValueId::new(mops[1]);
                    if let Some((c, _)) = const_int_of(func, b) {
                        return ScaledSize::Scaled(a, c);
                    }
                    if let Some((c, _)) = const_int_of(func, a) {
                        return ScaledSize::Scaled(b, c);
                    }
                }
            }
        }
        _ => {}
    }
    ScaledSize::Scaled(v, 1)
}

fn sizes_equivalent(func: &Function, alloc_sz: ValueId, memset_len: ValueId) -> bool {
    alloc_sz == memset_len || canonical_size_expr(func, alloc_sz) == canonical_size_expr(func, memset_len)
}

/// Collects all blocks lying on any path from `src` to `dst` (inclusive) without crossing
/// back through `src`. Returns `None` if the region exceeds 24 blocks or if `dst` can loop
/// back to `dst` without passing through `src` (which would mean a loop-carried Memset).
fn collect_between_blocks(
    func: &Function,
    cfg: &CfgInfo,
    src: BlockId,
    dst: BlockId,
) -> Option<FxHashSet<BlockId>> {
    if src == dst {
        let mut s = FxHashSet::default();
        s.insert(src);
        return Some(s);
    }
    // Backward BFS from `dst` stopping at `src`.
    let mut back: FxHashSet<BlockId> = FxHashSet::default();
    let mut q = VecDeque::new();
    back.insert(dst);
    q.push_back(dst);
    while let Some(bb) = q.pop_front() {
        for &p in cfg.preds(bb) {
            if p == dst {
                // `dst` reaches itself without passing through `src`: reject loop reuse.
                return None;
            }
            if back.insert(p) {
                if back.len() > 24 {
                    return None;
                }
                if p != src {
                    q.push_back(p);
                }
            }
        }
    }
    if !back.contains(&src) {
        return None;
    }
    // Check if any successor of `dst` can reach `dst` without going through `src`.
    let mut fwd_seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut fq = VecDeque::new();
    for &s in cfg.succs(dst) {
        if s == dst {
            return None;
        }
        if s != src && fwd_seen.insert(s) {
            fq.push_back(s);
        }
    }
    while let Some(bb) = fq.pop_front() {
        if back.contains(&bb) {
            return None;
        }
        if fwd_seen.len() > 64 {
            // Conservatively check only when small; bail if huge CFG loop.
            break;
        }
        for &s in cfg.succs(bb) {
            if s == dst {
                return None;
            }
            if s != src && fwd_seen.insert(s) {
                fq.push_back(s);
            }
        }
    }
    // Forward intersect from `src` restricted to `back` so unreachable preds aren't included.
    let mut between: FxHashSet<BlockId> = FxHashSet::default();
    between.insert(src);
    let mut iq = VecDeque::new();
    iq.push_back(src);
    while let Some(bb) = iq.pop_front() {
        if bb == dst {
            continue;
        }
        for &s in cfg.succs(bb) {
            if back.contains(&s) && between.insert(s) {
                iq.push_back(s);
            }
        }
    }
    if !between.contains(&dst) {
        return None;
    }
    let _ = func;
    Some(between)
}

/// Checks that no instruction between `alloc_iid` and `memset_iid` in `between` can
/// read, write, or escape memory reachable via `alloc_ptr`.
#[allow(clippy::too_many_arguments)]
fn path_is_clean_for_zeroed_fold(
    func: &Function,
    alloc_bb: BlockId,
    alloc_iid: InstId,
    memset_bb: BlockId,
    memset_iid: InstId,
    alloc_ptr: ValueId,
    between: &FxHashSet<BlockId>,
    shim_markers: &FxHashSet<FuncId>,
) -> bool {
    let mut ptr_derived: FxHashSet<ValueId> = FxHashSet::default();
    ptr_derived.insert(alloc_ptr);

    // Propagate pointer derivations inside `between` (small bounded fixpoint).
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in between {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                let derives = match inst.op {
                    Opcode::Bitcast | Opcode::PtrOffset | Opcode::PtrToInt | Opcode::IntToPtr => {
                        ops.first()
                            .is_some_and(|&w| ptr_derived.contains(&ValueId::new(w)))
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        ptr_derived.contains(&ValueId::new(ops[1]))
                            || ptr_derived.contains(&ValueId::new(ops[2]))
                    }
                    Opcode::Phi => func
                        .phi_incomings(&inst)
                        .iter()
                        .any(|&(_, v)| ptr_derived.contains(&v)),
                    _ => false,
                };
                if derives && ptr_derived.insert(inst.result) {
                    changed = true;
                }
            }
        }
    }

    for &bb in between {
        let mut active = bb != alloc_bb;
        for iid in func.block_insts(bb) {
            if bb == alloc_bb && iid == alloc_iid {
                active = true;
                continue;
            }
            if bb == memset_bb && iid == memset_iid {
                break;
            }
            if !active {
                continue;
            }
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall => {
                    let is_shim = matches!(inst.op, Opcode::Call | Opcode::Invoke)
                        && func.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                            matches!(cd.target, CallTarget::Direct(cid) if shim_markers.contains(&cid))
                        });
                    if !is_shim {
                        return false;
                    }
                }
                Opcode::InlineAsm
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg => return false,
                Opcode::Load if !ops.is_empty() => {
                    if ptr_derived.contains(&ValueId::new(ops[0])) {
                        return false;
                    }
                }
                Opcode::Store if ops.len() >= 2 => {
                    // Writing `alloc_ptr` as the stored value into a separate slot/field
                    // (e.g. `Vec { ptr, cap, len }`) is safe because `alloc_ptr` is fresh
                    // and no call runs before `memset_iid`; writing THROUGH `alloc_ptr` is not.
                    if ptr_derived.contains(&ValueId::new(ops[0])) {
                        return false;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                    if ops.len() >= 2
                        && (ptr_derived.contains(&ValueId::new(ops[0]))
                            || (inst.op != Opcode::Memset
                                && ptr_derived.contains(&ValueId::new(ops[1])))) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

/// Matches a `Branch` terminator on `branch_bb` checking `val == 0` / `val != 0`.
/// Returns `(val, zero_target, nonzero_target)` when both targets differ.
fn match_zero_check_branch(func: &Function, branch_bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[branch_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb {
        return None;
    }
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(cmeta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let val = if const_int_of(func, rhs).is_some_and(|(c, _)| c == 0) {
        lhs
    } else if const_int_of(func, lhs).is_some_and(|(c, _)| c == 0) {
        rhs
    } else {
        return None;
    };
    match pred {
        ICmpPred::Eq => Some((val, t_bb, f_bb)),
        ICmpPred::Ne => Some((val, f_bb, t_bb)),
        _ => None,
    }
}

/// Matches a `Branch` terminator on `branch_bb` where taking `target_bb` proves
/// unsigned `val <= max_inclusive`.
fn match_upper_bound_branch(
    func: &Function,
    branch_bb: BlockId,
    target_bb: BlockId,
) -> Option<(ValueId, u128)> {
    let last = func.blocks[branch_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb || (target_bb != t_bb && target_bb != f_bb) {
        return None;
    }
    let is_true = target_bb == t_bb;
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(cmeta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    if let Some((c, _)) = const_int_of(func, rhs) {
        match (pred, is_true) {
            (ICmpPred::Ule, true) | (ICmpPred::Ugt, false) => Some((lhs, c)),
            (ICmpPred::Ult, true) | (ICmpPred::Uge, false) if c > 0 => Some((lhs, c - 1)),
            _ => None,
        }
    } else if let Some((c, _)) = const_int_of(func, lhs) {
        match (pred, is_true) {
            (ICmpPred::Uge, true) | (ICmpPred::Ult, false) => Some((rhs, c)),
            (ICmpPred::Ugt, true) | (ICmpPred::Ule, false) if c > 0 => Some((rhs, c - 1)),
            _ => None,
        }
    } else {
        None
    }
}

/// Returns `Some(not_taken_bb)` if `branch_bb` ends in `Branch(icmp(pred, a, b), t, f)`
/// that unconditionally jumps to `want_bb` whenever `a == b`.
fn branch_folds_to_when_equal(
    func: &Function,
    branch_bb: BlockId,
    a: ValueId,
    b: ValueId,
    want_bb: BlockId,
) -> Option<BlockId> {
    let last = func.blocks[branch_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb {
        return None;
    }
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(cmeta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    if !((lhs == a && rhs == b) || (lhs == b && rhs == a)) {
        return None;
    }
    let (taken, not_taken) = match pred {
        ICmpPred::Eq | ICmpPred::Ule | ICmpPred::Uge | ICmpPred::Sle | ICmpPred::Sge => {
            (t_bb, f_bb)
        }
        ICmpPred::Ne | ICmpPred::Ult | ICmpPred::Ugt | ICmpPred::Slt | ICmpPred::Sgt => {
            (f_bb, t_bb)
        }
    };
    (taken == want_bb).then_some(not_taken)
}

/// Proves that on every path reaching `zero_chk_bb`, `alloc_sz == elem_sz * n` without
/// unsigned overflow (`elem_sz >= 1`), and returns `Some(proven_max_n)` if a dominating
/// upper-bound check constrains `alloc_sz <= max_bytes` (so `n <= max_bytes / elem_sz`).
fn prove_alloc_size_relation(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    alloc_sz: ValueId,
    n: ValueId,
    zero_chk_bb: BlockId,
) -> Option<Option<u128>> {
    // 1. Determine `(elem_sz, ovf_tuple_vid)` relating `alloc_sz` to `n`.
    let (elem_sz, needs_ovf_check): (u128, Option<ValueId>) = if alloc_sz == n {
        (1, None)
    } else {
        let meta = func.value_meta(alloc_sz)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let def = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(def);
        match def.op {
            Opcode::Shl if def.flags.contains(InstFlags::NUW) && ops.len() >= 2 => {
                if ValueId::new(ops[0]) != n {
                    return None;
                }
                let (sh, _) = const_int_of(func, ValueId::new(ops[1]))?;
                if sh >= 64 {
                    return None;
                }
                (1u128 << sh, None)
            }
            Opcode::Mul if def.flags.contains(InstFlags::NUW) && ops.len() >= 2 => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if a == n {
                    let (c, _) = const_int_of(func, b)?;
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                } else if b == n {
                    let (c, _) = const_int_of(func, a)?;
                    if c == 0 {
                        return None;
                    }
                    (c, None)
                } else {
                    return None;
                }
            }
            Opcode::ExtractResult if def.aux == 0 && !ops.is_empty() => {
                let tup = ValueId::new(ops[0]);
                let tmeta = func.value_meta(tup)?;
                if tmeta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let mdef = func.insts.get(tmeta.def as usize)?;
                if mdef.op != Opcode::MulOverflow || mdef.flags.contains(InstFlags::SIGNED) {
                    return None;
                }
                let mops = func.inst_raw_operands(mdef);
                if mops.len() < 2 {
                    return None;
                }
                let a = ValueId::new(mops[0]);
                let b = ValueId::new(mops[1]);
                let c = if a == n {
                    const_int_of(func, b)?.0
                } else if b == n {
                    const_int_of(func, a)?.0
                } else {
                    return None;
                };
                if c == 0 {
                    return None;
                }
                (c, Some(tup))
            }
            _ => return None,
        }
    };

    // 2. Walk the strict single-predecessor immediate-dominator chain upward from `zero_chk_bb`
    // to verify `!ovf` (if `MulOverflow`) and gather any unsigned upper bound on `alloc_sz`.
    let mut no_ovf_proven = needs_ovf_check.is_none();
    let mut max_alloc_bytes: Option<u128> = None;
    let mut cur = zero_chk_bb;
    for _ in 0..8 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if cfg.preds(cur) == [idom] {
            if let Some(tup) = needs_ovf_check
                && !no_ovf_proven
            {
                let last = func.blocks[idom.index()].last_inst;
                if last.is_valid() {
                    let term = func.insts[last.index()];
                    let tops = func.inst_raw_operands(&term);
                    if term.op == Opcode::Branch && tops.len() >= 3 && BlockId::new(tops[2]) == cur
                    {
                        let cond = ValueId::new(tops[0]);
                        if let Some(cmeta) = func.value_meta(cond)
                            && !cmeta.flags.contains(ValueFlags::IS_PARAM)
                            && let Some(cinst) = func.insts.get(cmeta.def as usize)
                            && cinst.op == Opcode::ExtractResult
                            && cinst.aux == 1
                            && func
                                .inst_raw_operands(cinst)
                                .first()
                                .is_some_and(|&w| ValueId::new(w) == tup)
                        {
                            no_ovf_proven = true;
                        }
                    }
                }
            }
            if let Some((bval, bound)) = match_upper_bound_branch(func, idom, cur)
                && bval == alloc_sz
            {
                max_alloc_bytes = Some(max_alloc_bytes.map_or(bound, |m| m.min(bound)));
            }
        }
        cur = idom;
    }

    if !no_ovf_proven {
        return None;
    }
    Some(max_alloc_bytes.map(|b| b / elem_sz))
}

struct CorrelatedZeroFold {
    func_idx: usize,
    alloc_iid: InstId,
    alloc_fid: FuncId,
    ms_iid: InstId,
    /// Branches proven constant on the active path: `(branch_bb, taken_bb, not_taken_bb)`.
    fold_branches: Vec<(BlockId, BlockId, BlockId)>,
}

/// Attempts to match a `SpecFromElem`-style correlated zero-length diamond:
/// `zero_chk_bb (sz == 0 -> zero_arm_bb | alloc_bb -> ok_bb) -> merge_bb (phi ptr, cap; n == 0 -> ret | nonzero_bb) -> [optional dead n > cap reserve] -> [optional dead n <= max_elems scalar loop] -> ms_bb (memset 0)`.
#[allow(clippy::too_many_arguments)]
fn try_match_correlated_zero_alloc(
    func_idx: usize,
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    alloc_fids: &FxHashMap<FuncId, String>,
    shim_markers: &FxHashSet<FuncId>,
    used_allocs: &FxHashSet<InstId>,
    ms_bb: BlockId,
    ms_iid: InstId,
    ms_dst: ValueId,
    ms_len: ValueId,
) -> Option<CorrelatedZeroFold> {
    // 1. Optional `guard_bb -> ms_bb` upper-bound guard (`n <= isize::MAX / elem_sz`).
    let (guard_bb, guard_bound): (BlockId, Option<(ValueId, u128, BlockId)>) =
        if cfg.preds(ms_bb).len() == 1 {
            let pred = cfg.preds(ms_bb)[0];
            if let Some((n_b, max_inc)) = match_upper_bound_branch(func, pred, ms_bb) {
                let last = func.blocks[pred.index()].last_inst;
                let tops = func.inst_raw_operands(&func.insts[last.index()]);
                let other = if BlockId::new(tops[1]) == ms_bb {
                    BlockId::new(tops[2])
                } else {
                    BlockId::new(tops[1])
                };
                (pred, Some((n_b, max_inc, other)))
            } else {
                (ms_bb, None)
            }
        } else {
            (ms_bb, None)
        };

    // 2. Optional dead `nonzero_bb -> cold_reserve -> cold_ret -> guard_bb` phi on `ms_dst`.
    let (nonzero_bb, ptr_after_merge, has_cap_guard): (BlockId, ValueId, bool) = {
        let mut matched_case_b = None;
        if let Some(meta) = func.value_meta(ms_dst)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && let Some(phi_inst) = func.insts.get(meta.def as usize)
            && phi_inst.op == Opcode::Phi
            && func.inst_links[meta.def as usize].block == guard_bb
            && cfg.preds(guard_bb).len() == 2
        {
            let incs = func.phi_incomings(phi_inst);
            if incs.len() == 2 {
                for &(idx_direct, idx_cold) in &[(0usize, 1usize), (1usize, 0usize)] {
                    let (cand_nz, cand_ptr) = incs[idx_direct];
                    let (cold_ret_bb, _) = incs[idx_cold];
                    if cand_nz == cold_ret_bb || cand_nz == guard_bb {
                        continue;
                    }
                    let cold_ok = if cfg.preds(cold_ret_bb) == [cand_nz] {
                        true
                    } else if cfg.preds(cold_ret_bb).len() == 1 {
                        let cold_call_bb = cfg.preds(cold_ret_bb)[0];
                        cold_call_bb != guard_bb && cfg.preds(cold_call_bb) == [cand_nz]
                    } else {
                        false
                    };
                    if cold_ok {
                        matched_case_b = Some((cand_nz, peel_ptr_identity(func, cand_ptr), true));
                        break;
                    }
                }
            }
        }
        matched_case_b.unwrap_or((guard_bb, ms_dst, false))
    };

    // 3. `nonzero_bb` must be the single-predecessor `n != 0` arm of `merge_bb`.
    if cfg.preds(nonzero_bb).len() != 1 {
        return None;
    }
    let merge_bb = cfg.preds(nonzero_bb)[0];
    let (n_val, _zero_ret_bb, nz_tgt) = match_zero_check_branch(func, merge_bb)?;
    if nz_tgt != nonzero_bb || cfg.preds(merge_bb).len() != 2 {
        return None;
    }

    // 4. Peel optional `IntToPtr` to find the pointer `Phi` in `merge_bb`.
    let ptr_phi_val = {
        let v = peel_ptr_identity(func, ptr_after_merge);
        if let Some(meta) = func.value_meta(v)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && let Some(def) = func.insts.get(meta.def as usize)
            && def.op == Opcode::IntToPtr
            && let Some(&raw) = func.inst_raw_operands(def).first()
        {
            ValueId::new(raw)
        } else {
            v
        }
    };
    let pmeta = func.value_meta(ptr_phi_val)?;
    if pmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let pdef = func.insts.get(pmeta.def as usize)?;
    if pdef.op != Opcode::Phi || func.inst_links[pmeta.def as usize].block != merge_bb {
        return None;
    }
    let ptr_incs = func.phi_incomings(pdef);
    if ptr_incs.len() != 2 {
        return None;
    }

    // 5. Try both orderings of `ptr_incs` as `(zero_arm_bb, ok_bb)`.
    for &(idx_zero, idx_ok) in &[(0usize, 1usize), (1usize, 0usize)] {
        let (zero_arm_bb, _) = ptr_incs[idx_zero];
        let (ok_bb, ok_val) = ptr_incs[idx_ok];
        if zero_arm_bb == ok_bb {
            continue;
        }

        // Peel optional `PtrToInt` / `Bitcast` from `ok_val` to find `___rust_alloc`.
        let alloc_ptr = {
            let mut cur = ok_val;
            for _ in 0..4 {
                let Some(m) = func.value_meta(cur) else {
                    break;
                };
                if m.flags.contains(ValueFlags::IS_PARAM) {
                    break;
                }
                let Some(d) = func.insts.get(m.def as usize) else {
                    break;
                };
                if matches!(d.op, Opcode::PtrToInt | Opcode::Bitcast)
                    && let Some(&w) = func.inst_raw_operands(d).first()
                {
                    cur = ValueId::new(w);
                } else {
                    break;
                }
            }
            cur
        };
        let Some(ameta) = func.value_meta(alloc_ptr) else {
            continue;
        };
        if ameta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let alloc_iid = InstId::new(ameta.def);
        if used_allocs.contains(&alloc_iid) || alloc_iid.index() >= func.insts.len() {
            continue;
        }
        let alloc_inst = func.insts[alloc_iid.index()];
        if !matches!(alloc_inst.op, Opcode::Call | Opcode::Invoke)
            || alloc_inst.result != alloc_ptr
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
        let alloc_sz = ValueId::new(args[0]);
        if !sizes_equivalent(func, alloc_sz, ms_len) {
            continue;
        }

        let alloc_bb = func.inst_links[alloc_iid.index()].block;
        if !alloc_bb.is_valid() {
            continue;
        }
        let alloc_to_ok_valid = if ok_bb == alloc_bb {
            alloc_inst.op == Opcode::Call
        } else if alloc_inst.op == Opcode::Invoke {
            let normal_bb = BlockId::new(aops[0]);
            let unwind_bb = BlockId::new(aops[1]);
            ok_bb == normal_bb && normal_bb != unwind_bb && cfg.preds(ok_bb) == [alloc_bb]
        } else {
            cfg.preds(ok_bb) == [alloc_bb]
        };
        if !alloc_to_ok_valid {
            continue;
        }

        // Verify `zero_chk_bb` splits `zero_arm_bb` (sz == 0) and `alloc_bb` (sz != 0).
        if cfg.preds(alloc_bb).len() != 1 {
            continue;
        }
        let zero_chk_bb = cfg.preds(alloc_bb)[0];
        let Some((chk_val, z_tgt, nz_alloc_tgt)) = match_zero_check_branch(func, zero_chk_bb)
        else {
            continue;
        };
        if nz_alloc_tgt != alloc_bb {
            continue;
        }
        let zero_arm_matches = (z_tgt == zero_arm_bb && cfg.preds(zero_arm_bb) == [zero_chk_bb])
            || (zero_arm_bb == zero_chk_bb && z_tgt == merge_bb);
        if !zero_arm_matches {
            continue;
        }

        // Prove `chk_val == 0 => n_val == 0` and compute `proven_max_n`.
        let Some(proven_max_n) =
            prove_alloc_size_relation(func, cfg, dom, alloc_sz, n_val, zero_chk_bb)
        else {
            continue;
        };
        if chk_val != alloc_sz && chk_val != n_val {
            continue;
        }

        // If `has_cap_guard`, verify `nonzero_bb` branches on `n_val` vs `cap_phi` (where
        // `cap_phi` takes `n_val` on `ok_bb`), folding unconditionally to `guard_bb`.
        let mut fold_branches: Vec<(BlockId, BlockId, BlockId)> = Vec::new();
        if has_cap_guard {
            let nz_last = func.blocks[nonzero_bb.index()].last_inst;
            if !nz_last.is_valid() {
                continue;
            }
            let nz_term = func.insts[nz_last.index()];
            let nz_tops = func.inst_raw_operands(&nz_term);
            if nz_term.op != Opcode::Branch || nz_tops.len() < 3 {
                continue;
            }
            let cond = ValueId::new(nz_tops[0]);
            let Some(cmeta) = func.value_meta(cond) else {
                continue;
            };
            if cmeta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let Some(cinst) = func.insts.get(cmeta.def as usize) else {
                continue;
            };
            if cinst.op != Opcode::ICmp {
                continue;
            }
            let cops = func.inst_raw_operands(cinst);
            if cops.len() < 2 {
                continue;
            }
            let cap_phi = if ValueId::new(cops[0]) == n_val {
                ValueId::new(cops[1])
            } else if ValueId::new(cops[1]) == n_val {
                ValueId::new(cops[0])
            } else {
                continue;
            };
            let Some(cap_meta) = func.value_meta(cap_phi) else {
                continue;
            };
            if cap_meta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let Some(cap_def) = func.insts.get(cap_meta.def as usize) else {
                continue;
            };
            if cap_def.op != Opcode::Phi
                || func.inst_links[cap_meta.def as usize].block != merge_bb
            {
                continue;
            }
            let cap_ok = func
                .phi_incomings(cap_def)
                .iter()
                .any(|&(p, v)| p == ok_bb && v == n_val);
            if !cap_ok {
                continue;
            }
            let Some(not_taken) =
                branch_folds_to_when_equal(func, nonzero_bb, n_val, cap_phi, guard_bb)
            else {
                continue;
            };
            fold_branches.push((nonzero_bb, guard_bb, not_taken));
        }

        // If `guard_bound` is present, verify `proven_max_n <= max_inc` so `guard_bb -> ms_bb`
        // is unconditionally taken and the scalar-zero fallback loop is dead.
        if let Some((n_b, max_inc, not_taken)) = guard_bound {
            if n_b != n_val || !proven_max_n.is_some_and(|m| m <= max_inc) {
                continue;
            }
            fold_branches.push((guard_bb, ms_bb, not_taken));
        }

        // Build exact active block set and verify no loop back from `ms_bb` without passing
        // through `alloc_bb`, and that no memory/call ops touch `alloc_ptr` along the path.
        let mut active: FxHashSet<BlockId> = FxHashSet::default();
        active.insert(alloc_bb);
        active.insert(ok_bb);
        active.insert(merge_bb);
        active.insert(nonzero_bb);
        active.insert(guard_bb);
        active.insert(ms_bb);

        let mut fwd_seen: FxHashSet<BlockId> = FxHashSet::default();
        let mut fq = VecDeque::new();
        let mut loop_safe = true;
        for &s in cfg.succs(ms_bb) {
            if s != alloc_bb && fwd_seen.insert(s) {
                fq.push_back(s);
            }
        }
        while let Some(bb) = fq.pop_front() {
            if active.contains(&bb) && bb != alloc_bb {
                loop_safe = false;
                break;
            }
            if fwd_seen.len() > 64 {
                break;
            }
            for &s in cfg.succs(bb) {
                if s != alloc_bb && fwd_seen.insert(s) {
                    fq.push_back(s);
                }
            }
        }
        if !loop_safe {
            continue;
        }

        if !path_is_clean_for_zeroed_fold(
            func,
            alloc_bb,
            alloc_iid,
            ms_bb,
            ms_iid,
            alloc_ptr,
            &active,
            shim_markers,
        ) {
            continue;
        }

        return Some(CorrelatedZeroFold {
            func_idx,
            alloc_iid,
            alloc_fid,
            ms_iid,
            fold_branches,
        });
    }

    None
}

impl ModulePass for AllocZeroedFoldPass {
    fn name(&self) -> &'static str {
        "alloc-zeroed-fold"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        _analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() || module.extern_funcs.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut alloc_fids: FxHashMap<FuncId, String> = FxHashMap::default();
        let mut existing_zeroed: FxHashMap<String, FuncId> = FxHashMap::default();
        let mut shim_markers: FxHashSet<FuncId> = FxHashSet::default();
        let mut alloc_or_zeroed: FxHashSet<FuncId> = FxHashSet::default();
        let mut dealloc_fids: FxHashSet<FuncId> = FxHashSet::default();
        for ext in &module.extern_funcs {
            match classify_callee_allocator(module, ext.id) {
                Some(AllocatorKind::Alloc) => {
                    alloc_fids.insert(ext.id, ext.name.clone());
                    alloc_or_zeroed.insert(ext.id);
                }
                Some(AllocatorKind::AllocZeroed) => {
                    existing_zeroed.insert(ext.name.clone(), ext.id);
                    alloc_or_zeroed.insert(ext.id);
                }
                Some(AllocatorKind::Dealloc) => {
                    dealloc_fids.insert(ext.id);
                }
                Some(AllocatorKind::NoAllocShimMarker) => {
                    shim_markers.insert(ext.id);
                }
                _ => {}
            }
        }
        if alloc_fids.is_empty() && existing_zeroed.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // First scan: collect direct Memset folds, correlated-phi Memset folds (`SpecFromElem`),
        // and zero-initialized `Box::new` stack-to-heap Memcpy folds.
        let ptr_bytes = module.target.pointer_bytes() as u32;
        let mut folds: Vec<(usize, InstId, FuncId, InstId)> = Vec::new();
        let mut corr_folds: Vec<CorrelatedZeroFold> = Vec::new();
        let mut box_folds: Vec<box_fold::BoxZeroFold> = Vec::new();
        for (fi, func) in module.functions.iter().enumerate() {
            if func.blocks.is_empty() || func.aux_calls.is_empty() {
                continue;
            }
            let has_alloc = func.aux_calls.iter().any(|cd| {
                matches!(cd.target, CallTarget::Direct(cid) if alloc_fids.contains_key(&cid))
            });
            if !has_alloc {
                continue;
            }
            let mut memsets: Vec<(BlockId, InstId, ValueId, ValueId)> = Vec::new();
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::Memset && !inst.flags.contains(InstFlags::VOLATILE) {
                        let ops = func.inst_raw_operands(&inst);
                        if ops.len() >= 3
                            && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0)
                        {
                            memsets.push((
                                bb,
                                iid,
                                peel_ptr_identity(func, ValueId::new(ops[0])),
                                ValueId::new(ops[2]),
                            ));
                        }
                    }
                }
            }

            let mut used_allocs: FxHashSet<InstId> = FxHashSet::default();
            let mut used_memsets: FxHashSet<InstId> = FxHashSet::default();

            if !memsets.is_empty() {
                let cfg_info = CfgInfo::compute(func);
                let dom = DomTree::compute(func, &cfg_info);

                for (ms_bb, ms_iid, ms_dst, ms_len) in memsets {
                    if used_memsets.contains(&ms_iid) {
                        continue;
                    }
                    let mut matched_direct = false;
                    if let Some(meta) = func.value_meta(ms_dst)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                    {
                        let alloc_iid = InstId::new(meta.def);
                        if !used_allocs.contains(&alloc_iid) && alloc_iid.index() < func.insts.len()
                        {
                            let alloc_inst = func.insts[alloc_iid.index()];
                            if matches!(alloc_inst.op, Opcode::Call | Opcode::Invoke)
                                && alloc_inst.result == ms_dst
                                && let Some(cd) = func.aux_calls.get(alloc_inst.aux as usize)
                                && let CallTarget::Direct(alloc_fid) = cd.target
                                && alloc_fids.contains_key(&alloc_fid)
                            {
                                let ops = func.inst_raw_operands(&alloc_inst);
                                let arg_start = if alloc_inst.op == Opcode::Invoke { 2 } else { 0 };
                                if let Some(args) = ops.get(arg_start..)
                                    && args.len() == 2
                                    && sizes_equivalent(func, ValueId::new(args[0]), ms_len)
                                {
                                    let alloc_bb = func.inst_links[alloc_iid.index()].block;
                                    let dom_bb_opt = if !alloc_bb.is_valid() {
                                        None
                                    } else if alloc_inst.op == Opcode::Invoke {
                                        let normal_bb = BlockId::new(ops[0]);
                                        let unwind_bb = BlockId::new(ops[1]);
                                        (normal_bb != alloc_bb
                                            && normal_bb != unwind_bb
                                            && cfg_info.preds(normal_bb) == [alloc_bb])
                                        .then_some(normal_bb)
                                    } else {
                                        Some(alloc_bb)
                                    };
                                    let order_ok = if alloc_bb == ms_bb {
                                        let mut seen_alloc = false;
                                        let mut ok_order = false;
                                        for id in func.block_insts(alloc_bb) {
                                            if id == alloc_iid {
                                                seen_alloc = true;
                                            } else if id == ms_iid {
                                                ok_order = seen_alloc;
                                                break;
                                            }
                                        }
                                        ok_order
                                    } else {
                                        true
                                    };
                                    if let Some(dom_bb) = dom_bb_opt
                                        && dom.dominates(dom_bb, ms_bb)
                                        && order_ok
                                        && let Some(between) =
                                            collect_between_blocks(func, &cfg_info, alloc_bb, ms_bb)
                                        && path_is_clean_for_zeroed_fold(
                                            func,
                                            alloc_bb,
                                            alloc_iid,
                                            ms_bb,
                                            ms_iid,
                                            ms_dst,
                                            &between,
                                            &shim_markers,
                                        )
                                    {
                                        used_allocs.insert(alloc_iid);
                                        used_memsets.insert(ms_iid);
                                        folds.push((fi, alloc_iid, alloc_fid, ms_iid));
                                        matched_direct = true;
                                    }
                                }
                            }
                        }
                    }

                    if !matched_direct
                        && let Some(cf) = try_match_correlated_zero_alloc(
                            fi,
                            func,
                            &cfg_info,
                            &dom,
                            &alloc_fids,
                            &shim_markers,
                            &used_allocs,
                            ms_bb,
                            ms_iid,
                            ms_dst,
                            ms_len,
                        )
                    {
                        used_allocs.insert(cf.alloc_iid);
                        used_memsets.insert(ms_iid);
                        corr_folds.push(cf);
                    }
                }
            }

            let found_box = box_fold::find_box_zero_folds(
                fi,
                func,
                ptr_bytes,
                &alloc_fids,
                &shim_markers,
                &mut used_allocs,
            );
            box_folds.extend(found_box);
        }

        let mut any_changed = false;
        if !(folds.is_empty() && corr_folds.is_empty() && box_folds.is_empty()) {
            // Resolve/declare `___rust_alloc_zeroed` externs for each matched `Alloc` callee.
            let mut alloc_to_zeroed: FxHashMap<FuncId, FuncId> = FxHashMap::default();
            let all_alloc_fids = folds
                .iter()
                .map(|&(_, _, fid, _)| fid)
                .chain(corr_folds.iter().map(|c| c.alloc_fid))
                .chain(box_folds.iter().map(|b| b.alloc_fid));
            for alloc_fid in all_alloc_fids {
                if alloc_to_zeroed.contains_key(&alloc_fid) {
                    continue;
                }
                let Some(alloc_name) = alloc_fids.get(&alloc_fid) else {
                    continue;
                };
                let Some(zeroed_name) = derive_alloc_zeroed_symbol(alloc_name) else {
                    continue;
                };
                let zeroed_fid = if let Some(&fid) = existing_zeroed.get(&zeroed_name) {
                    fid
                } else {
                    let Some(ext) = module.extern_func(alloc_fid) else {
                        continue;
                    };
                    let sig = ext.sig.clone();
                    let fid = module.declare_extern_func(zeroed_name.clone(), sig);
                    existing_zeroed.insert(zeroed_name, fid);
                    alloc_or_zeroed.insert(fid);
                    fid
                };
                alloc_to_zeroed.insert(alloc_fid, zeroed_fid);
            }

            for (fi, alloc_iid, alloc_fid, ms_iid) in folds {
                let Some(&zeroed_fid) = alloc_to_zeroed.get(&alloc_fid) else {
                    continue;
                };
                let func = &mut module.functions[fi];
                let aux = func.insts[alloc_iid.index()].aux as usize;
                if let Some(cd) = func.aux_calls.get_mut(aux) {
                    cd.target = CallTarget::Direct(zeroed_fid);
                    unlink_inst_clean(func, ms_iid);
                    any_changed = true;
                }
            }
            for cf in corr_folds {
                let Some(&zeroed_fid) = alloc_to_zeroed.get(&cf.alloc_fid) else {
                    continue;
                };
                let func = &mut module.functions[cf.func_idx];
                let aux = func.insts[cf.alloc_iid.index()].aux as usize;
                if let Some(cd) = func.aux_calls.get_mut(aux) {
                    cd.target = CallTarget::Direct(zeroed_fid);
                    unlink_inst_clean(func, cf.ms_iid);
                    let mut cfg_modified = false;
                    for (branch_bb, taken_bb, not_taken_bb) in cf.fold_branches {
                        let last = func.blocks[branch_bb.index()].last_inst;
                        if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
                            let (ops_start, ops_len) = func.push_operands(&[taken_bb.raw()]);
                            func.insts[last.index()] = Inst {
                                op: Opcode::Jump,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start,
                                ops_len,
                                aux: 0,
                            };
                            if !func.branch_weights.is_empty() {
                                func.branch_weights.retain(|&(b, _, _)| b != branch_bb);
                            }
                            if not_taken_bb != taken_bb {
                                remove_phi_incoming(func, not_taken_bb, branch_bb);
                            }
                            cfg_modified = true;
                        }
                    }
                    if cfg_modified {
                        func.recompute_cfg();
                    }
                    any_changed = true;
                }
            }
            for bf in box_folds {
                let Some(&zeroed_fid) = alloc_to_zeroed.get(&bf.alloc_fid) else {
                    continue;
                };
                let func = &mut module.functions[bf.func_idx];
                if box_fold::apply_box_zero_fold(func, bf, zeroed_fid) {
                    any_changed = true;
                }
            }
        }

        // Sweep dead constant-size SSA heap allocations exposed after post-BCE CFG/SROA cleanup
        // (for example, an unused `vec![0.0; N]` whose SEH unwind cleanup vanished once loop BCE
        // eliminated panic edges).
        if cfg.level == OptLevel::Aggressive
            && !alloc_or_zeroed.is_empty()
            && !dealloc_fids.is_empty()
        {
            for func in &mut module.functions {
                if func.blocks.is_empty() || func.aux_calls.is_empty() {
                    continue;
                }
                let has_pair = func.aux_calls.iter().any(|cd| {
                    matches!(cd.target, CallTarget::Direct(cid) if alloc_or_zeroed.contains(&cid))
                }) && func.aux_calls.iter().any(|cd| {
                    matches!(cd.target, CallTarget::Direct(cid) if dealloc_fids.contains(&cid))
                });
                if !has_pair {
                    continue;
                }
                if crate::passes::heap_opt::heap_opt_dead::eliminate_dead_ssa_allocs_with(
                    func,
                    |cid| {
                        if alloc_or_zeroed.contains(&cid) {
                            Some(AllocatorKind::Alloc)
                        } else if dealloc_fids.contains(&cid) {
                            Some(AllocatorKind::Dealloc)
                        } else {
                            None
                        }
                    },
                ) {
                    func.recompute_cfg();
                    any_changed = true;
                }
            }
        }

        Ok(if any_changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId, verify_module};
    use wz_target::TargetSpec;

    use crate::pipeline::OptPipeline;

    #[test]
    fn folds_rust_alloc_plus_zero_memset_to_alloc_zeroed() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let oom_fid = mb.declare_extern(
            "handle_alloc_error",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
        );
        let f_id = mb.declare_function(
            "alloc_zero_vec",
            vec![TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let bb0 = b.create_block();
            let bb_oom = b.create_block();
            let bb_ok = b.create_block();
            let n = b.param(0);
            b.switch_to_block(bb0);
            let sh = b.const_int(TypeId::I64, 2);
            let sz = b.binop(Opcode::Shl, InstFlags::NONE, n, sh);
            let al = b.const_int(TypeId::I64, 4);
            let ptr = b.call(alloc_fid, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(wz_ir::ICmpPred::Eq, ptr, null);
            b.branch(is_null, bb_oom, bb_ok);

            b.switch_to_block(bb_oom);
            b.call(oom_fid, &[sz], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ok);
            let sh2 = b.const_int(TypeId::I64, 2);
            let ms_len = b.binop(Opcode::Shl, InstFlags::NONE, n, sh2);
            let z8 = b.const_int(TypeId::I8, 0);
            b.memset(ptr, z8, ms_len, 4, false);
            b.ret(&[ptr]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_memset = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Memset)
        });
        assert!(!has_memset, "redundant zero Memset must be removed");
        let calls_zeroed = f.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid)
                if classify_callee_allocator(&m, cid) == Some(AllocatorKind::AllocZeroed))
        });
        assert!(calls_zeroed, "___rust_alloc must be rewritten to ___rust_alloc_zeroed");
    }

    #[test]
    fn folds_box_new_zeroed_staging_slot_with_subslot_and_nonzero_stores() {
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
        // Models `InflateState::default`: 512-byte struct, 256-byte helper sub-slot copied
        // twice into main slot + memset + 2 non-zero scalar stores, then memcpy into alloc_ptr.
        let f_id = mb.declare_function(
            "inflate_like_default",
            vec![],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let s_main = b.create_slot(512, 8);
            let s_helper = b.create_slot(256, 2);
            let bb0 = b.create_block();
            let bb_oom = b.create_block();
            let bb_ok = b.create_block();
            b.switch_to_block(bb0);
            let sz = b.const_int(TypeId::I64, 512);
            let al = b.const_int(TypeId::I64, 8);
            let ptr = b.call(alloc_fid, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, ptr, null);
            b.branch(is_null, bb_oom, bb_ok);

            b.switch_to_block(bb_oom);
            b.call(oom_fid, &[al, sz], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ok);
            let p_main = b.addr_of_slot(s_main);
            let p_help = b.addr_of_slot(s_helper);
            let z8 = b.const_int(TypeId::I8, 0);
            let c128 = b.const_int(TypeId::I64, 128);
            let c256 = b.const_int(TypeId::I64, 256);
            let c508 = b.const_int(TypeId::I64, 508);
            let c510 = b.const_int(TypeId::I64, 510);
            // Zero second half of helper, intra-copy to first half, then copy 256 B into main.
            let p_help_hi = b.ptr_offset(p_help, c128);
            b.memset(p_help_hi, z8, c128, 2, false);
            b.memcpy(p_help, p_help_hi, c128, 2, false);
            b.memcpy(p_main, p_help, c256, 2, false);
            let p_main_hi = b.ptr_offset(p_main, c256);
            b.memset(p_main_hi, z8, c256, 8, false);
            // Two non-zero stores at 508 (i16=1) and 510 (i8=2).
            let p_f1 = b.ptr_offset(p_main, c508);
            let v1 = b.const_int(TypeId::I16, 1);
            b.store(p_f1, v1, 2);
            let p_f2 = b.ptr_offset(p_main, c510);
            let v2 = b.const_int(TypeId::I8, 2);
            b.store(p_f2, v2, 1);
            b.memcpy(ptr, p_main, sz, 8, false);
            b.ret(&[ptr]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_mem_bulk = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                matches!(f.insts[iid.index()].op, Opcode::Memset | Opcode::Memcpy)
            })
        });
        assert!(!has_mem_bulk, "all staging memsets/memcpys must be eliminated");
        let store_count: usize = (0..f.blocks.len())
            .map(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
                    .count()
            })
            .sum();
        assert_eq!(store_count, 2, "only the 2 non-zero stores should remain");
        let calls_zeroed = f.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid)
                if classify_callee_allocator(&m, cid) == Some(AllocatorKind::AllocZeroed))
        });
        assert!(calls_zeroed, "___rust_alloc must be rewritten to ___rust_alloc_zeroed");
    }

    #[test]
    fn folds_box_new_reused_stack_colored_slot_with_lifetime_markers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let use_slot_fid = mb.declare_extern(
            "reuse_slot_callee",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        // Models `CompressorOxide::with_params` / `compress_to_vec_inner`:
        // `%s0` is initialized via intra-slot memcpys between `lifetime_start`/`lifetime_end`,
        // copied to `alloc_ptr`, and then reused for `reuse_slot_callee(&%s0)` in a second lifetime.
        let f_id = mb.declare_function(
            "huffman_like_reused_slot",
            vec![],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let s0 = b.create_slot(512, 2);
            let bb0 = b.create_block();
            let bb_ok = b.create_block();
            let bb_oom = b.create_block();
            b.switch_to_block(bb0);
            let sz = b.const_int(TypeId::I64, 512);
            let al = b.const_int(TypeId::I64, 2);
            let ptr = b.call(alloc_fid, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, ptr, null);
            b.branch(is_null, bb_oom, bb_ok);

            b.switch_to_block(bb_oom);
            b.unreachable();

            b.switch_to_block(bb_ok);
            let p0 = b.addr_of_slot(s0);
            let c256 = b.const_int(TypeId::I64, 256);
            let p_hi = b.ptr_offset(p0, c256);
            let z8 = b.const_int(TypeId::I8, 0);
            b.lifetime_start(s0);
            b.memset(p_hi, z8, c256, 2, false);
            b.memcpy(p0, p_hi, c256, 2, false);
            b.memcpy(ptr, p0, sz, 2, false);
            b.lifetime_end(s0);
            // Second disjoint lifetime escaping to an external call.
            b.lifetime_start(s0);
            let p1 = b.addr_of_slot(s0);
            b.call(use_slot_fid, &[p1], TypeId::VOID, None, None);
            b.lifetime_end(s0);
            b.ret(&[ptr]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_mem_bulk = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                matches!(f.insts[iid.index()].op, Opcode::Memset | Opcode::Memcpy)
            })
        });
        assert!(!has_mem_bulk, "reused lifetime staging ops must be eliminated");
        let calls_zeroed = f.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid)
                if classify_callee_allocator(&m, cid) == Some(AllocatorKind::AllocZeroed))
        });
        assert!(calls_zeroed, "___rust_alloc must be rewritten to ___rust_alloc_zeroed");
    }

    #[test]
    fn folds_spec_from_elem_correlated_phi_zero_alloc_and_kills_dead_branches() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fid = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let err_fid = mb.declare_extern(
            "handle_error",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let reserve_fid = mb.declare_extern(
            "do_reserve_and_handle",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::C),
        );
        // Models `SpecFromElem<Option<NonMaxUsize>>::from_elem.__wz_spec_5`.
        let f_id = mb.declare_function(
            "spec_from_elem_zero",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let sret = b.param(0);
            let n = b.param(1);
            let bb0 = b.create_block();
            let bb_ovf = b.create_block();
            let bb_ule = b.create_block();
            let bb_zchk = b.create_block();
            let bb_zarm = b.create_block();
            let bb_alloc = b.create_block();
            let bb_oom = b.create_block();
            let bb_ok = b.create_block();
            let bb_merge = b.create_block();
            let bb_empty = b.create_block();
            let bb_nz = b.create_block();
            let bb_cold = b.create_block();
            let bb_guard = b.create_block();
            let bb_ms = b.create_block();
            let bb_loop = b.create_block();
            let bb_done = b.create_block();

            b.switch_to_block(bb0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c3 = b.const_int(TypeId::I64, 3);
            let mul = b.int_overflow(Opcode::MulOverflow, false, n, c8);
            let sz = b.extract_result(mul, 0);
            let ovf = b.extract_result(mul, 1);
            b.branch(ovf, bb_ovf, bb_ule);

            b.switch_to_block(bb_ovf);
            b.call(err_fid, &[c8, c0], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ule);
            let max_b = b.const_int(TypeId::I64, 9223372036854775800);
            let ule_ok = b.icmp(ICmpPred::Ule, sz, max_b);
            b.branch(ule_ok, bb_zchk, bb_ovf);

            b.switch_to_block(bb_zchk);
            let is_z = b.icmp(ICmpPred::Eq, sz, c0);
            b.branch(is_z, bb_zarm, bb_alloc);

            b.switch_to_block(bb_zarm);
            b.jump(bb_merge);

            b.switch_to_block(bb_alloc);
            let aptr = b.call(alloc_fid, &[sz, c8], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, aptr, null);
            b.branch(is_null, bb_oom, bb_ok);

            b.switch_to_block(bb_oom);
            b.call(err_fid, &[c8, sz], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ok);
            let pint = b.cast(Opcode::PtrToInt, aptr, TypeId::I64);
            b.jump(bb_merge);

            b.switch_to_block(bb_merge);
            let (_, cap_phi) = b.phi(TypeId::I64, &[(bb_zarm, c0), (bb_ok, n)]);
            let (_, ptr_int) = b.phi(TypeId::I64, &[(bb_zarm, c8), (bb_ok, pint)]);
            let vptr = b.cast(Opcode::IntToPtr, ptr_int, TypeId::PTR);
            b.store(sret, cap_phi, 8);
            let p_ptr = b.ptr_offset(sret, c8);
            b.store(p_ptr, vptr, 8);
            let p_len = b.ptr_offset(sret, c16);
            b.store(p_len, c0, 8);
            let n_is_z = b.icmp(ICmpPred::Eq, n, c0);
            b.branch(n_is_z, bb_empty, bb_nz);

            b.switch_to_block(bb_empty);
            b.ret(&[]);

            b.switch_to_block(bb_nz);
            let need_res = b.icmp(ICmpPred::Ugt, n, cap_phi);
            b.branch(need_res, bb_cold, bb_guard);

            b.switch_to_block(bb_cold);
            b.call(reserve_fid, &[sret, n], TypeId::VOID, None, None);
            let rptr = b.load(p_ptr, TypeId::PTR, 8);
            b.jump(bb_guard);

            b.switch_to_block(bb_guard);
            let (_, dst) = b.phi(TypeId::PTR, &[(bb_nz, vptr), (bb_cold, rptr)]);
            let dst0 = b.ptr_offset(dst, c0);
            let max_e = b.const_int(TypeId::I64, 1152921504606846975);
            let le_ok = b.icmp(ICmpPred::Ule, n, max_e);
            b.branch(le_ok, bb_ms, bb_loop);

            b.switch_to_block(bb_ms);
            let mlen = b.binop(Opcode::Shl, InstFlags::NUW, n, c3);
            let z8 = b.const_zero(TypeId::I8);
            b.memset(dst0, z8, mlen, 8, false);
            b.jump(bb_done);

            b.switch_to_block(bb_loop);
            b.jump(bb_done);

            b.switch_to_block(bb_done);
            b.store(p_len, n, 8);
            b.ret(&[]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.add_function_pass(crate::passes::CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_memset = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Memset)
        });
        assert!(!has_memset, "SpecFromElem zero Memset must be eliminated");
        let calls_zeroed = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = f.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && f.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        matches!(cd.target, CallTarget::Direct(cid)
                            if classify_callee_allocator(&m, cid) == Some(AllocatorKind::AllocZeroed))
                    })
            })
        });
        assert!(calls_zeroed, "___rust_alloc must be rewritten to ___rust_alloc_zeroed");
        let calls_reserve = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = f.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && f.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        matches!(cd.target, CallTarget::Direct(cid) if cid == reserve_fid)
                    })
            })
        });
        assert!(
            !calls_reserve,
            "dead do_reserve_and_handle cold branch must be eliminated"
        );
    }

    #[test]
    fn folds_box_new_pre_alloc_memset_like_params_oxide() {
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
        let f_id = mb.declare_function(
            "params_oxide_like",
            vec![],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let s0 = b.create_slot(1024, 1);
            let bb0 = b.create_block();
            let bb_oom = b.create_block();
            let bb_ok = b.create_block();
            b.switch_to_block(bb0);
            let p0 = b.addr_of_slot(s0);
            let z8 = b.const_int(TypeId::I8, 0);
            let sz = b.const_int(TypeId::I64, 1024);
            let al = b.const_int(TypeId::I64, 1);
            b.memset(p0, z8, sz, 1, false);
            let ptr = b.call(alloc_fid, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, ptr, null);
            b.branch(is_null, bb_oom, bb_ok);

            b.switch_to_block(bb_oom);
            b.call(oom_fid, &[al, sz], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ok);
            b.memcpy(ptr, p0, sz, 1, false);
            b.ret(&[ptr]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(AllocZeroedFoldPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_mem_bulk = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                matches!(f.insts[iid.index()].op, Opcode::Memset | Opcode::Memcpy)
            })
        });
        assert!(!has_mem_bulk, "pre-alloc memset and post-alloc memcpy must be eliminated");
        let calls_zeroed = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = f.insts[iid.index()];
                matches!(inst.op, Opcode::Call | Opcode::Invoke)
                    && f.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        matches!(cd.target, CallTarget::Direct(cid)
                            if classify_callee_allocator(&m, cid) == Some(AllocatorKind::AllocZeroed))
                    })
            })
        });
        assert!(calls_zeroed, "___rust_alloc must be rewritten to ___rust_alloc_zeroed");
    }
}
