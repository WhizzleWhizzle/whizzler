//! Helper routines for `FuseProducerConsumerPass`:
//! - Exact reachability-to-return analysis (`compute_blocks_reaching_return`) so returning `.cold`
//!   blocks are never skipped during side-effect or alias analysis.
//! - Rotated AND unrotated Rust `RangeInclusive` loop classification (`verify_uadd_ovf_exits_loop`
//!   and `match_sync_loop_bound`).
//! - Sound per-parameter `READ_ONLY` / `NO_ALIAS` propagation and cache key computation
//!   (`HelperParamAliasKey`, `compute_direct_helper_param_flags`,
//!   `compute_sync_inner_helper_param_flags`, `early_guard_loads_safe`).
//! - Writable-global disjointness helper (`ptr_disjoint_from_writable_globals`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, DataId, FuncId, Function, ICmpPred, InstFlags, InstId, Module, Opcode, SlotId, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::alias::{alias_with_module_and_param_safe, compute_noalias_param_safe};
use crate::analysis::{
    AliasResult, CfgInfo, DomTree, EffectKind, EscapeKind, FnEffectSummary, classify_inst_effect,
    compute_escape_map, ptr_base_slot,
};
use crate::passes::util::const_int_of;

use super::{
    DirectPair, ProducerInfo, SyncPair, SyncWrapperInfo, callee_only_touches_args_or_alloc,
    decompose_ptr_const_offset, invert_icmp_pred, is_cold_term, swap_icmp_pred,
};

const FLAG_READ_ONLY: u8 = 1;
const FLAG_NO_ALIAS: u8 = 2;

/// Per-parameter `(READ_ONLY, NO_ALIAS)` contract valid for a synthesized `{P}_{C}.__wz_fused`
/// helper under a specific caller's aliasing guarantees. Included in `DirectHelperKey` and
/// `SyncHelperKey` so aliasing callers never reuse a `NO_ALIAS` / `READ_ONLY` cached helper.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct HelperParamAliasKey(Vec<u8>);

impl HelperParamAliasKey {
    #[inline]
    pub(super) fn is_read_only(&self, idx: usize) -> bool {
        self.0.get(idx).is_some_and(|&b| (b & FLAG_READ_ONLY) != 0)
    }

    #[inline]
    pub(super) fn is_no_alias(&self, idx: usize) -> bool {
        self.0.get(idx).is_some_and(|&b| (b & FLAG_NO_ALIAS) != 0)
    }
}

/// Computes, for every block `bi` in `func`, whether `bi` is reachable from `bb0` AND can reach a
/// function-exiting terminator (`Return`, `TailCall`, `Resume`, `CleanupRet`, or invalid/missing).
/// Non-returning panic/abort stubs ending in `Unreachable` / `Trap` return `false`; returning
/// `.cold` blocks (e.g. `#[cold]` functions or `Vec::grow` slow paths) return `true`.
pub(super) fn compute_blocks_reaching_return(func: &Function) -> Vec<bool> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut can_reach_exit = vec![false; n];
    let mut back_work: Vec<BlockId> = Vec::new();

    for bi in 0..n {
        let last = func.blocks[bi].last_inst;
        if !last.is_valid() || last.index() >= func.insts.len() {
            can_reach_exit[bi] = true;
            back_work.push(BlockId::from_usize(bi));
            continue;
        }
        let inst = &func.insts[last.index()];
        if matches!(
            inst.op,
            Opcode::Return | Opcode::TailCall | Opcode::Resume | Opcode::CleanupRet
        ) {
            can_reach_exit[bi] = true;
            back_work.push(BlockId::from_usize(bi));
        }
        let src = BlockId::from_usize(bi);
        func.for_each_terminator_succ(inst, |succ| {
            if succ.is_valid() && succ.index() < n {
                preds[succ.index()].push(src);
            }
        });
    }
    while let Some(bb) = back_work.pop() {
        for &p in &preds[bb.index()] {
            if !can_reach_exit[p.index()] {
                can_reach_exit[p.index()] = true;
                back_work.push(p);
            }
        }
    }

    let mut reachable = vec![false; n];
    reachable[0] = true;
    let mut fwd_work = vec![BlockId::from_usize(0)];
    while let Some(bb) = fwd_work.pop() {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() || last.index() >= func.insts.len() {
            continue;
        }
        func.for_each_terminator_succ(&func.insts[last.index()], |succ| {
            if succ.is_valid() && succ.index() < n && !reachable[succ.index()] {
                reachable[succ.index()] = true;
                fwd_work.push(succ);
            }
        });
    }
    (0..n).map(|bi| reachable[bi] && can_reach_exit[bi]).collect()
}

// =========================================================================
// Rotated & Unrotated Rust `RangeInclusive` Sync-Loop Verification
// =========================================================================

/// Shape by which an unsigned `AddOverflow(p_iv, 1)` overflow flag exits a sync loop.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum UAddOvfExitKind {
    /// Rotated `RangeInclusive`: `latch` branches directly on `ovf = ExtractResult(pair, 1)`.
    RotatedLatch,
    /// Unrotated `RangeInclusive`: `latch` jumps back to `hdr`; `hdr` tests `exhausted_phi`
    /// (`0` from outside loop, `ovf` / `zext(ovf)` from `latch`), exiting when exhausted and
    /// branching to single-predecessor `check_bb` inside `loop_set` otherwise.
    UnrotatedHeader { check_bb: BlockId },
    /// Unrotated `RangeInclusive` whose `exhausted_phi` test and bound check were folded into a
    /// single `And` / `Or` branch in `hdr`.
    UnrotatedHeaderFolded { cmp_cond: ValueId, cont_on_true: bool },
}

fn is_ovf_extract(func: &Function, v: ValueId, pair: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else { return false };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    inst.op == Opcode::ExtractResult
        && inst.aux == 1
        && func.inst_raw_operands(&inst).first().is_some_and(|&w| ValueId::new(w) == pair)
}

fn is_ovf_bool_value(func: &Function, v: ValueId, pair: ValueId) -> bool {
    if is_ovf_extract(func, v, pair) {
        return true;
    }
    let Some(m) = func.value_meta(v) else { return false };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => is_ovf_extract(func, ValueId::new(ops[0]), pair),
        Opcode::Select if ops.len() >= 3 => {
            is_ovf_extract(func, ValueId::new(ops[0]), pair)
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
                && const_int_of(func, ValueId::new(ops[2])).is_some_and(|(c, _)| c == 0)
        }
        _ => false,
    }
}

fn block_is_pure_header_or_check(func: &Function, bb: BlockId) -> bool {
    func.block_insts(bb).all(|iid| {
        let inst = func.insts[iid.index()];
        matches!(
            inst.op,
            Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
        ) || classify_inst_effect(func, &inst, None) == EffectKind::Pure
    })
}

fn is_valid_exhausted_phi(
    func: &Function,
    hdr: BlockId,
    latch: BlockId,
    loop_set: &FxHashSet<BlockId>,
    pair: ValueId,
    v: ValueId,
) -> bool {
    let Some(m) = func.value_meta(v) else { return false };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let def_iid = InstId::new(m.def);
    let inst = func.insts[def_iid.index()];
    if inst.op != Opcode::Phi
        || !func
            .block_insts(hdr)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .any(|iid| iid == def_iid)
    {
        return false;
    }
    let incs = func.phi_incomings(&inst);
    if incs.len() < 2 {
        return false;
    }
    let (mut saw_latch, mut saw_pre) = (false, false);
    for (pred, val) in incs {
        if pred == latch {
            if !is_ovf_bool_value(func, val, pair) {
                return false;
            }
            saw_latch = true;
        } else {
            if loop_set.contains(&pred) || !const_int_of(func, val).is_some_and(|(c, _)| c == 0) {
                return false;
            }
            saw_pre = true;
        }
    }
    saw_latch && saw_pre
}

/// Returns `Some(true)` iff `cond` is true when `exhausted_phi != 0`, `Some(false)` iff `== 0`.
fn match_exhausted_phi_test(
    func: &Function,
    hdr: BlockId,
    latch: BlockId,
    loop_set: &FxHashSet<BlockId>,
    pair: ValueId,
    cond: ValueId,
    depth: u8,
) -> Option<bool> {
    if depth > 3 {
        return None;
    }
    if is_valid_exhausted_phi(func, hdr, latch, loop_set, pair, cond) {
        return Some(true);
    }
    let m = func.value_meta(cond)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Trunc if !ops.is_empty() => {
            is_valid_exhausted_phi(func, hdr, latch, loop_set, pair, ValueId::new(ops[0]))
                .then_some(true)
        }
        Opcode::Not if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
            match_exhausted_phi_test(func, hdr, latch, loop_set, pair, ValueId::new(ops[0]), depth + 1)
                .map(|b| !b)
        }
        Opcode::Xor if ops.len() >= 2 && func.value_type(cond) == Some(TypeId::I1) => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let inner = if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                a
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                b
            } else {
                return None;
            };
            match_exhausted_phi_test(func, hdr, latch, loop_set, pair, inner, depth + 1).map(|v| !v)
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (lhs, rhs_c, npred) = if let Some((c, _)) = const_int_of(func, r) {
                (l, c, pred)
            } else if let Some((c, _)) = const_int_of(func, l) {
                (r, c, swap_icmp_pred(pred))
            } else {
                return None;
            };
            let is_ex = is_valid_exhausted_phi(func, hdr, latch, loop_set, pair, lhs)
                || func.value_meta(lhs).is_some_and(|lm| {
                    !lm.flags.contains(ValueFlags::IS_PARAM)
                        && func.insts[lm.def as usize].op == Opcode::Trunc
                        && func.inst_raw_operands(&func.insts[lm.def as usize]).first().is_some_and(
                            |&w| is_valid_exhausted_phi(func, hdr, latch, loop_set, pair, ValueId::new(w)),
                        )
                });
            if !is_ex {
                return None;
            }
            match (npred, rhs_c) {
                (ICmpPred::Ne | ICmpPred::Ugt, 0) | (ICmpPred::Eq, 1) => Some(true),
                (ICmpPred::Eq | ICmpPred::Ule, 0) | (ICmpPred::Ne, 1) => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Verifies `UAddOverflow(p_iv, 1)` overflow exits cleanly without wrapping back into the body:
/// supports BOTH rotated `RangeInclusive` (`latch: Branch(ovf, exit, hdr)`) AND unrotated
/// `RangeInclusive` (`latch: Jump(hdr)`, `hdr` tests `exhausted_phi` -> `check_bb`).
pub(super) fn verify_uadd_ovf_exits_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    hdr: BlockId,
    latch: BlockId,
    loop_set: &FxHashSet<BlockId>,
    pair: ValueId,
) -> Option<UAddOvfExitKind> {
    let latch_term = func.blocks[latch.index()].last_inst;
    if !latch_term.is_valid() {
        return None;
    }
    let lti = func.insts[latch_term.index()];

    // Case 1: Rotated `RangeInclusive` (`latch` branches directly on `ovf` or `!ovf`).
    if lti.op == Opcode::Branch {
        let bops = func.inst_raw_operands(&lti);
        let (cond, bt, bf) = (ValueId::new(bops[0]), BlockId::new(bops[1]), BlockId::new(bops[2]));
        if is_ovf_extract(func, cond, pair) {
            return (!loop_set.contains(&bt) && !is_cold_term(func, bt) && loop_set.contains(&bf))
                .then_some(UAddOvfExitKind::RotatedLatch);
        }
        let cond_is_not_ovf = func.value_meta(cond).is_some_and(|cm| {
            !cm.flags.contains(ValueFlags::IS_PARAM) && {
                let ci = func.insts[cm.def as usize];
                let cops = func.inst_raw_operands(&ci);
                (ci.op == Opcode::Not
                    && !cops.is_empty()
                    && is_ovf_extract(func, ValueId::new(cops[0]), pair))
                    || (ci.op == Opcode::Xor
                        && cops.len() >= 2
                        && ((is_ovf_extract(func, ValueId::new(cops[0]), pair)
                            && const_int_of(func, ValueId::new(cops[1])).is_some_and(|(c, _)| c == 1))
                            || (is_ovf_extract(func, ValueId::new(cops[1]), pair)
                                && const_int_of(func, ValueId::new(cops[0])).is_some_and(|(c, _)| c == 1))))
            }
        });
        if cond_is_not_ovf {
            return (!loop_set.contains(&bf) && !is_cold_term(func, bf) && loop_set.contains(&bt))
                .then_some(UAddOvfExitKind::RotatedLatch);
        }
    }

    // Case 2: Unrotated `RangeInclusive` (`latch` jumps to `hdr`, `hdr` tests `exhausted_phi`).
    let latch_to_hdr = match lti.op {
        Opcode::Jump => BlockId::new(func.inst_raw_operands(&lti)[0]) == hdr,
        Opcode::Branch => {
            let bops = func.inst_raw_operands(&lti);
            let (bt, bf) = (BlockId::new(bops[1]), BlockId::new(bops[2]));
            (bt == hdr && is_cold_term(func, bf)) || (bf == hdr && is_cold_term(func, bt))
        }
        _ => false,
    };
    if !latch_to_hdr || !block_is_pure_header_or_check(func, hdr) {
        return None;
    }
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() || func.insts[hdr_term.index()].op != Opcode::Branch {
        return None;
    }
    let hops = func.inst_raw_operands(&func.insts[hdr_term.index()]);
    let (hcond, hbt, hbf) = (ValueId::new(hops[0]), BlockId::new(hops[1]), BlockId::new(hops[2]));

    // Subcase 2a: Separate `hdr` (exhausted test) -> single-pred `check_bb` (bound test).
    if let Some(true_means_ex) = match_exhausted_phi_test(func, hdr, latch, loop_set, pair, hcond, 0)
    {
        let (ex_exit, check_bb) = if true_means_ex { (hbt, hbf) } else { (hbf, hbt) };
        if !loop_set.contains(&ex_exit)
            && !is_cold_term(func, ex_exit)
            && loop_set.contains(&check_bb)
            && check_bb != hdr
            && cfg_info.preds(check_bb) == [hdr]
            && block_is_pure_header_or_check(func, check_bb)
        {
            return Some(UAddOvfExitKind::UnrotatedHeader { check_bb });
        }
        return None;
    }

    // Subcase 2b: Folded `And(!exhausted, p_iv <= idx)` or `Or(exhausted, p_iv > idx)` in `hdr`.
    let cont_on_true =
        if loop_set.contains(&hbt) && !loop_set.contains(&hbf) && !is_cold_term(func, hbf) {
            true
        } else if loop_set.contains(&hbf) && !loop_set.contains(&hbt) && !is_cold_term(func, hbt) {
            false
        } else {
            return None;
        };
    let hm = func.value_meta(hcond)?;
    if hm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let hi = func.insts[hm.def as usize];
    let hi_ops = func.inst_raw_operands(&hi);
    if hi_ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(hi_ops[0]), ValueId::new(hi_ops[1]));
    if cont_on_true && hi.op == Opcode::And {
        if match_exhausted_phi_test(func, hdr, latch, loop_set, pair, a, 0) == Some(false) {
            return Some(UAddOvfExitKind::UnrotatedHeaderFolded { cmp_cond: b, cont_on_true: true });
        }
        if match_exhausted_phi_test(func, hdr, latch, loop_set, pair, b, 0) == Some(false) {
            return Some(UAddOvfExitKind::UnrotatedHeaderFolded { cmp_cond: a, cont_on_true: true });
        }
    } else if !cont_on_true && hi.op == Opcode::Or {
        if match_exhausted_phi_test(func, hdr, latch, loop_set, pair, a, 0) == Some(true) {
            return Some(UAddOvfExitKind::UnrotatedHeaderFolded { cmp_cond: b, cont_on_true: false });
        }
        if match_exhausted_phi_test(func, hdr, latch, loop_set, pair, b, 0) == Some(true) {
            return Some(UAddOvfExitKind::UnrotatedHeaderFolded { cmp_cond: a, cont_on_true: false });
        }
    }
    None
}

fn match_bound_cmp(
    func: &Function,
    cond: ValueId,
    cont_on_true: bool,
    is_top_check: bool,
    p_iv: ValueId,
    p_next: ValueId,
    unsigned_only: bool,
) -> Option<(usize, bool)> {
    let cm = func.value_meta(cond)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(ci.aux)?;
    let cont_pred = if cont_on_true { raw_pred } else { invert_icmp_pred(raw_pred) };
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (lhs, rhs, eff_pred) = if cl == p_iv || cl == p_next {
        (cl, cr, cont_pred)
    } else if cr == p_iv || cr == p_next {
        (cr, cl, swap_icmp_pred(cont_pred))
    } else {
        return None;
    };

    let match_idx_plus_one_nuw = |v: ValueId| -> Option<usize> {
        let vm = func.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let vi = func.insts[vm.def as usize];
        if vi.op != Opcode::Add || !vi.flags.contains(InstFlags::NUW) {
            return None;
        }
        let vops = func.inst_raw_operands(&vi);
        if vops.len() < 2 {
            return None;
        }
        let (x, y) = (ValueId::new(vops[0]), ValueId::new(vops[1]));
        if let Some(pidx) = func.params.iter().position(|&p| p == x)
            && const_int_of(func, y).is_some_and(|(c, _)| c == 1)
        {
            return Some(pidx);
        }
        if let Some(pidx) = func.params.iter().position(|&p| p == y)
            && const_int_of(func, x).is_some_and(|(c, _)| c == 1)
        {
            return Some(pidx);
        }
        None
    };

    if is_top_check {
        if lhs == p_iv {
            if let Some(pidx) = func.params.iter().position(|&p| p == rhs)
                && (eff_pred == ICmpPred::Ule || (!unsigned_only && eff_pred == ICmpPred::Sle))
            {
                return Some((pidx, true));
            }
            if eff_pred == ICmpPred::Ult
                && let Some(pidx) = match_idx_plus_one_nuw(rhs)
            {
                return Some((pidx, true));
            }
        }
    } else {
        if lhs == p_iv
            && let Some(pidx) = func.params.iter().position(|&p| p == rhs)
            && (matches!(eff_pred, ICmpPred::Ult | ICmpPred::Ne)
                || (!unsigned_only && eff_pred == ICmpPred::Slt))
        {
            return Some((pidx, true));
        }
        if lhs == p_next {
            if let Some(pidx) = func.params.iter().position(|&p| p == rhs)
                && (eff_pred == ICmpPred::Ule || (!unsigned_only && eff_pred == ICmpPred::Sle))
            {
                return Some((pidx, true));
            }
            if eff_pred == ICmpPred::Ult
                && let Some(pidx) = match_idx_plus_one_nuw(rhs)
            {
                return Some((pidx, true));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn match_sync_loop_bound(
    func: &Function,
    dom: &DomTree,
    loop_blocks: &[BlockId],
    loop_set: &FxHashSet<BlockId>,
    loop_hdr: BlockId,
    loop_latch: BlockId,
    call_p_bb: BlockId,
    p_iv: ValueId,
    p_next: ValueId,
    ovf_exit: Option<UAddOvfExitKind>,
) -> Option<(usize, bool)> {
    let unsigned_only = ovf_exit.is_some();
    match ovf_exit {
        Some(UAddOvfExitKind::UnrotatedHeader { check_bb }) => {
            if call_p_bb == loop_hdr || call_p_bb == check_bb || !dom.dominates(check_bb, call_p_bb)
            {
                return None;
            }
            let term = func.blocks[check_bb.index()].last_inst;
            if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
                return None;
            }
            let ops = func.inst_raw_operands(&func.insts[term.index()]);
            let (bt, bf) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
            let cont_on_true =
                if loop_set.contains(&bt) && !loop_set.contains(&bf) && !is_cold_term(func, bf) {
                    true
                } else if loop_set.contains(&bf) && !loop_set.contains(&bt) && !is_cold_term(func, bt)
                {
                    false
                } else {
                    return None;
                };
            return match_bound_cmp(
                func,
                ValueId::new(ops[0]),
                cont_on_true,
                true,
                p_iv,
                p_next,
                true,
            );
        }
        Some(UAddOvfExitKind::UnrotatedHeaderFolded { cmp_cond, cont_on_true }) => {
            if call_p_bb == loop_hdr {
                return None;
            }
            return match_bound_cmp(func, cmp_cond, cont_on_true, true, p_iv, p_next, true);
        }
        None | Some(UAddOvfExitKind::RotatedLatch) => {}
    }

    for &bb in loop_blocks {
        let is_top_check = bb == loop_hdr && call_p_bb != loop_hdr;
        let is_bottom_check = bb == loop_latch && (bb != loop_hdr || call_p_bb == loop_hdr);
        if !is_top_check && !is_bottom_check {
            continue;
        }
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        let (bt, bf) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        let cont_on_true =
            if loop_set.contains(&bt) && !loop_set.contains(&bf) && !is_cold_term(func, bf) {
                true
            } else if loop_set.contains(&bf) && !loop_set.contains(&bt) && !is_cold_term(func, bt) {
                false
            } else {
                continue;
            };
        if let Some(res) = match_bound_cmp(
            func,
            ValueId::new(ops[0]),
            cont_on_true,
            is_top_check,
            p_iv,
            p_next,
            unsigned_only,
        ) {
            return Some(res);
        }
    }
    None
}

// =========================================================================
// Sound Writable-Global Disjointness & Helper `READ_ONLY`/`NO_ALIAS` Propagation
// =========================================================================

/// Returns `true` iff `ptr` in `func` is provably disjoint from all writable globals:
/// direct offset of a `NO_ALIAS` parameter, a `NoEscape` local slot, or a `.rodata` global.
pub(super) fn ptr_disjoint_from_writable_globals(
    module: &Module,
    func: &Function,
    escapes: &[EscapeKind],
    ptr: ValueId,
) -> bool {
    let (root, _) = decompose_ptr_const_offset(func, ptr);
    let Some(meta) = func.value_meta(root) else { return false };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return meta.flags.contains(ValueFlags::NO_ALIAS);
    }
    let inst = func.insts[meta.def as usize];
    match inst.op {
        Opcode::AddrOfSlot => func
            .inst_raw_operands(&inst)
            .first()
            .and_then(|&s| escapes.get(SlotId::new(s).index()))
            .is_some_and(|&ek| ek == EscapeKind::NoEscape),
        Opcode::AddrOfGlobal => {
            !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                && func
                    .inst_raw_operands(&inst)
                    .first()
                    .and_then(|&raw| module.data_objects.get(DataId::new(raw).index()))
                    .is_some_and(|d| !d.writable)
        }
        _ => false,
    }
}

fn ptr_is_readonly_global(module: &Module, func: &Function, ptr: ValueId) -> bool {
    let (root, _) = decompose_ptr_const_offset(func, ptr);
    let Some(meta) = func.value_meta(root) else { return false };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    inst.op == Opcode::AddrOfGlobal
        && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        && func
            .inst_raw_operands(&inst)
            .first()
            .and_then(|&raw| module.data_objects.get(DataId::new(raw).index()))
            .is_some_and(|d| !d.writable)
}

fn ptr_is_immutable_noalias_param(func: &Function, ptr: ValueId) -> Option<usize> {
    let (root, _) = decompose_ptr_const_offset(func, ptr);
    let meta = func.value_meta(root)?;
    if meta.flags.contains(ValueFlags::IS_PARAM)
        && meta.flags.contains(ValueFlags::READ_ONLY)
        && meta.flags.contains(ValueFlags::NO_ALIAS)
    {
        func.params.iter().position(|&p| p == root)
    } else {
        None
    }
}

fn fn_may_write_globals(
    module: &Module,
    fid: FuncId,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    let mut visited = FxHashSet::default();
    !callee_only_touches_args_or_alloc(module, fid, effects, &mut visited)
}

#[allow(clippy::too_many_arguments)]
fn finalize_helper_param_alias_key(
    module: &Module,
    prod_fn: &Function,
    cons_fn: &Function,
    pinfo: &ProducerInfo,
    dp: &DirectPair,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cross_noalias: impl Fn(usize, usize, bool, bool) -> bool,
    arg_disjoint_from_writable_globals: impl Fn(usize) -> bool,
) -> HelperParamAliasKey {
    let num_p = prod_fn.params.len();
    let cons_is_readonly = effects
        .and_then(|e| e.get(&dp.cons_fid))
        .is_some_and(|s| s.readnone || s.readonly);
    let (mut is_ptr, mut p_na, mut c_writes_param) = (Vec::new(), Vec::new(), Vec::new());
    let (mut all_c_na, mut has_c_mapping, mut callee_ro, mut callee_na) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for pi in 0..num_p {
        let ptr = prod_fn.sig.params.get(pi) == Some(&TypeId::PTR);
        is_ptr.push(ptr);
        let pf = prod_fn.value_meta(prod_fn.params[pi]).map(|m| m.flags).unwrap_or(ValueFlags::NONE);
        let pro = ptr && pi != pinfo.dst.param_idx && pf.contains(ValueFlags::READ_ONLY);
        let pna = ptr && pf.contains(ValueFlags::NO_ALIAS);
        p_na.push(pna);

        let (mut any_c, mut c_ro_all, mut c_na_all) = (false, true, true);
        for (ci, slot) in dp.c_arg_to_p_param.iter().enumerate() {
            if *slot == Some(pi) {
                any_c = true;
                let cf = cons_fn
                    .params
                    .get(ci)
                    .and_then(|&v| cons_fn.value_meta(v))
                    .map(|m| m.flags)
                    .unwrap_or(ValueFlags::NONE);
                c_ro_all &= cons_is_readonly || cf.contains(ValueFlags::READ_ONLY);
                c_na_all &= cf.contains(ValueFlags::NO_ALIAS);
            }
        }
        has_c_mapping.push(any_c);
        c_writes_param.push(any_c && !c_ro_all);
        all_c_na.push(!any_c || c_na_all);
        callee_ro.push(ptr && pro && (!any_c || c_ro_all));
        callee_na.push(ptr && pna && (!any_c || c_na_all));
    }

    for (ci, slot) in dp.c_arg_to_p_param.iter().enumerate() {
        if slot.is_some() {
            continue;
        }
        let ptr = cons_fn.sig.params.get(ci) == Some(&TypeId::PTR);
        is_ptr.push(ptr);
        let cf = cons_fn
            .params
            .get(ci)
            .and_then(|&v| cons_fn.value_meta(v))
            .map(|m| m.flags)
            .unwrap_or(ValueFlags::NONE);
        let (cro, cna) = (
            ptr && (cons_is_readonly || cf.contains(ValueFlags::READ_ONLY)),
            ptr && cf.contains(ValueFlags::NO_ALIAS),
        );
        p_na.push(false);
        has_c_mapping.push(true);
        c_writes_param.push(ptr && !cro);
        all_c_na.push(cna);
        callee_ro.push(cro);
        callee_na.push(cna);
    }

    let num_h = is_ptr.len();
    let p_may_write_globals = fn_may_write_globals(module, dp.prod_fid, effects);
    let c_may_write_globals = fn_may_write_globals(module, dp.cons_fid, effects);

    let pair_noalias = |hi: usize, hj: usize| -> bool {
        if cross_noalias(hi, hj, callee_ro[hi], callee_ro[hj]) {
            return true;
        }
        if hi < num_p && hj < num_p {
            return !c_writes_param[hi] && !c_writes_param[hj] && (p_na[hi] || p_na[hj]);
        }
        if hi >= num_p && hj >= num_p {
            return callee_na[hi] || callee_na[hj];
        }
        false
    };

    let mut out = vec![0u8; num_h];
    for hi in 0..num_h {
        if !is_ptr[hi] {
            continue;
        }
        let p_haz = p_may_write_globals && (hi >= num_p || !p_na[hi]);
        let c_haz = c_may_write_globals && (!has_c_mapping[hi] || !all_c_na[hi]);
        let ghaz = (p_haz || c_haz) && !arg_disjoint_from_writable_globals(hi);
        let ro = callee_ro[hi]
            && !ghaz
            && (0..num_h).all(|hj| {
                if hj == hi || !is_ptr[hj] || callee_ro[hj] {
                    return true;
                }
                pair_noalias(hi, hj)
            });
        let na = callee_na[hi]
            && !ghaz
            && (0..num_h).all(|hj| {
                hj == hi || !is_ptr[hj] || (callee_ro[hi] && callee_ro[hj]) || pair_noalias(hi, hj)
            });
        out[hi] = if ro { FLAG_READ_ONLY } else { 0 } | if na { FLAG_NO_ALIAS } else { 0 };
    }
    HelperParamAliasKey(out)
}

pub(super) fn compute_direct_helper_param_flags(
    module: &Module,
    caller_id: FuncId,
    dp: &DirectPair,
    pinfo: &ProducerInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Option<HelperParamAliasKey> {
    let caller_fn = module.defined_func(caller_id)?;
    let prod_fn = module.defined_func(dp.prod_fid)?;
    let cons_fn = module.defined_func(dp.cons_fid)?;
    let p_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[dp.call_p_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[dp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    if p_args.len() != prod_fn.params.len() || c_args.len() != cons_fn.params.len() {
        return None;
    }

    let mut helper_caller_args = p_args;
    for (ci, slot) in dp.c_arg_to_p_param.iter().enumerate() {
        if slot.is_none() {
            helper_caller_args.push(c_args[ci]);
        }
    }
    let caller_escapes = compute_escape_map(caller_fn, None);
    let caller_param_safe = compute_noalias_param_safe(caller_fn, effects);

    let cross_noalias = |hi: usize, hj: usize, ro_i: bool, ro_j: bool| -> bool {
        let (a, b) = (helper_caller_args[hi], helper_caller_args[hj]);
        if alias_with_module_and_param_safe(
            caller_fn, Some(module), &caller_escapes, &caller_param_safe, a, 0, b, 0,
        ) == AliasResult::NoAlias
        {
            return true;
        }
        (ro_i
            && !ro_j
            && (ptr_is_immutable_noalias_param(caller_fn, a).is_some()
                || ptr_is_readonly_global(module, caller_fn, a)))
            || (ro_j
                && !ro_i
                && (ptr_is_immutable_noalias_param(caller_fn, b).is_some()
                    || ptr_is_readonly_global(module, caller_fn, b)))
    };

    Some(finalize_helper_param_alias_key(
        module,
        prod_fn,
        cons_fn,
        pinfo,
        dp,
        effects,
        cross_noalias,
        |hi| ptr_disjoint_from_writable_globals(module, caller_fn, &caller_escapes, helper_caller_args[hi]),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_sync_inner_helper_param_flags(
    module: &Module,
    caller_id: FuncId,
    sinfo: &SyncWrapperInfo,
    pinfo: &ProducerInfo,
    sp: &SyncPair,
    inner_dp: &DirectPair,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Option<HelperParamAliasKey> {
    let caller_fn = module.defined_func(caller_id)?;
    let sync_fn = module.defined_func(sp.sync_fid)?;
    let prod_fn = module.defined_func(inner_dp.prod_fid)?;
    let cons_fn = module.defined_func(inner_dp.cons_fid)?;

    let s_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_s_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let c_call_args: Vec<ValueId> = caller_fn
        .inst_raw_operands(&caller_fn.insts[sp.call_c_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    let p_call_args: Vec<ValueId> = sync_fn
        .inst_raw_operands(&sync_fn.insts[sinfo.call_p_iid.index()])
        .iter()
        .map(|&w| ValueId::new(w))
        .collect();
    if p_call_args.len() != prod_fn.params.len() || c_call_args.len() != cons_fn.params.len() {
        return None;
    }

    let num_p = prod_fn.params.len();
    let c_extra_caller_args: Vec<ValueId> = inner_dp
        .c_arg_to_p_param
        .iter()
        .enumerate()
        .filter_map(|(ci, slot)| slot.is_none().then_some(c_call_args[ci]))
        .collect();

    let caller_escapes = compute_escape_map(caller_fn, None);
    let caller_param_safe = compute_noalias_param_safe(caller_fn, effects);
    let sync_escapes = compute_escape_map(sync_fn, None);
    let sync_param_safe = compute_noalias_param_safe(sync_fn, effects);
    let noalias_all_s_args = |ptr: ValueId| -> bool {
        s_call_args
            .iter()
            .filter(|&&sa| caller_fn.value_type(sa) == Some(TypeId::PTR))
            .all(|&sa| {
                alias_with_module_and_param_safe(
                    caller_fn,
                    Some(module),
                    &caller_escapes,
                    &caller_param_safe,
                    ptr,
                    0,
                    sa,
                    0,
                ) == AliasResult::NoAlias
            })
    };

    let cross_noalias = |hi: usize, hj: usize, ro_i: bool, ro_j: bool| -> bool {
        if hi < num_p && hj < num_p {
            return alias_with_module_and_param_safe(
                sync_fn, Some(module), &sync_escapes, &sync_param_safe, p_call_args[hi], 0,
                p_call_args[hj], 0,
            ) == AliasResult::NoAlias;
        }
        if hi >= num_p && hj >= num_p {
            return alias_with_module_and_param_safe(
                caller_fn, Some(module), &caller_escapes, &caller_param_safe,
                c_extra_caller_args[hi - num_p], 0, c_extra_caller_args[hj - num_p], 0,
            ) == AliasResult::NoAlias;
        }
        let (p_hi, c_ex_idx, p_is_ro, c_is_ro) = if hi < num_p {
            (hi, hj - num_p, ro_i, ro_j)
        } else {
            (hj, hi - num_p, ro_j, ro_i)
        };
        let (sync_p_arg, caller_c_arg) = (p_call_args[p_hi], c_extra_caller_args[c_ex_idx]);

        if ptr_base_slot(sync_fn, sync_p_arg).is_some() {
            return true;
        }
        if c_is_ro
            && !p_is_ro
            && ptr_is_immutable_noalias_param(caller_fn, caller_c_arg).is_some()
            && noalias_all_s_args(caller_c_arg)
        {
            return true;
        }
        let (c_root, _) = decompose_ptr_const_offset(caller_fn, caller_c_arg);
        if let Some(cpidx) = caller_fn.params.iter().position(|&p| p == c_root)
            && caller_param_safe.get(cpidx).copied() == Some(true)
            && noalias_all_s_args(caller_c_arg)
        {
            return true;
        }
        if let Some(slot) = ptr_base_slot(caller_fn, caller_c_arg)
            && caller_escapes.get(slot.index()).is_some_and(|&ek| ek != EscapeKind::GlobalEscape)
            && noalias_all_s_args(caller_c_arg)
        {
            return true;
        }
        if (c_is_ro && !p_is_ro && ptr_is_readonly_global(module, caller_fn, caller_c_arg))
            || (p_is_ro && !c_is_ro && ptr_is_readonly_global(module, sync_fn, sync_p_arg))
        {
            return true;
        }
        let (p_root, _) = decompose_ptr_const_offset(sync_fn, sync_p_arg);
        if let Some(sk) = sync_fn.params.iter().position(|&p| p == p_root)
            && let Some(&s_arg) = s_call_args.get(sk)
            && alias_with_module_and_param_safe(
                caller_fn, Some(module), &caller_escapes, &caller_param_safe, s_arg, 0,
                caller_c_arg, 0,
            ) == AliasResult::NoAlias
        {
            return true;
        }
        false
    };

    Some(finalize_helper_param_alias_key(
        module,
        prod_fn,
        cons_fn,
        pinfo,
        inner_dp,
        effects,
        cross_noalias,
        |hi| {
            if hi < num_p {
                ptr_disjoint_from_writable_globals(module, sync_fn, &sync_escapes, p_call_args[hi])
            } else {
                ptr_disjoint_from_writable_globals(
                    module, caller_fn, &caller_escapes, c_extra_caller_args[hi - num_p],
                )
            }
        },
    ))
}

/// Verifies every load in `detect_consumer_early_fast_guard`'s hoisted slice reads exclusively
/// from a parameter remaining `READ_ONLY` in `helper` or from a non-writable `.rodata` global.
pub(super) fn early_guard_loads_safe(
    module: &Module,
    cons: &Function,
    slice: &[InstId],
    c_param_to_helper: &[usize],
    param_alias_key: &HelperParamAliasKey,
) -> bool {
    for &iid in slice {
        let inst = cons.insts[iid.index()];
        if matches!(inst.op, Opcode::Load | Opcode::AtomicLoad) {
            let Some(&ptr_raw) = cons.inst_raw_operands(&inst).first() else { return false };
            let (root, _) = decompose_ptr_const_offset(cons, ValueId::new(ptr_raw));
            if let Some(ci) = cons.params.iter().position(|&p| p == root) {
                if !c_param_to_helper.get(ci).is_some_and(|&hi| param_alias_key.is_read_only(hi)) {
                    return false;
                }
            } else if !ptr_is_readonly_global(module, cons, root) {
                return false;
            }
        }
    }
    true
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallTarget, CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpStatus,
        Interpreter, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId, ValueFlags,
        verify_module,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::passes::{
        CfgSimplifyPass, DseAdcePass, FuseProducerConsumerPass, GvnPass, InstCombinePass,
        SimdLoopVecPass, SroaMem2RegPass, TinyConstLoopUnrollPass,
    };
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn ro_na() -> ValueFlags {
        ValueFlags::READ_ONLY.union(ValueFlags::NO_ALIAS)
    }

    fn set_param_flags(m: &mut Module, fid: FuncId, pidx: usize, flags: ValueFlags) {
        let f = m.defined_func_mut(fid).unwrap();
        let pv = f.params[pidx];
        f.values[pv.index()].flags = f.values[pv.index()].flags.union(flags);
    }

    fn run_interp(m: &Module, entry: FuncId) -> i64 {
        let mut interp = Interpreter::new(
            m,
            InterpConfig { step_fuel: 10_000_000, ..InterpConfig::default() },
        );
        match interp.run(entry, &[]).expect("interpreter must succeed").status {
            InterpStatus::Returned(vals) if vals.len() == 1 => match vals[0] {
                wz_ir::InterpValue::Int { bits, .. } => bits as i64,
                ref other => panic!("unexpected non-int return: {other:?}"),
            },
            other => panic!("unexpected interpreter status: {other:?}"),
        }
    }

    fn run_fuse_pipeline(m: &mut Module, target: TargetSpec) {
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(FuseProducerConsumerPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(TinyConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SimdLoopVecPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(m, None).expect("opt pipeline must succeed");
        verify_module(m).expect("module must verify after opt pipeline");
    }

    fn build_simple_prod(mb: &mut ModuleBuilder, name: &str) -> FuncId {
        let fid = mb.declare_function(
            name,
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let (dst, src, delta, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let (ph, hdr, body, exit) = (
            fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
        );
        fb.switch_to_block(ph);
        let (c0, c1) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let ps = fb.ptr_offset(src, off);
        let vs = fb.load(ps, TypeId::I16, 2);
        let pd = fb.ptr_offset(delta, off);
        let vd = fb.load(pd, TypeId::I16, 2);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, vs, vd);
        let po = fb.ptr_offset(dst, off);
        fb.store(po, sum, 2);
        let next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
        fid
    }

    fn build_cons_with_extra(mb: &mut ModuleBuilder, name: &str, with_early_guard: bool) -> FuncId {
        let fid = mb.declare_function(
            name,
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let (src, w, extra, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let (entry, alt_bb, fast, hdr, body, exit) = (
            fb.create_block(), fb.create_block(), fb.create_block(),
            fb.create_block(), fb.create_block(), fb.create_block(),
        );
        fb.switch_to_block(entry);
        let (c0, c1) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
        let z32 = fb.const_int(TypeId::I32, 0);
        let z16 = fb.const_int(TypeId::I16, 0);
        if with_early_guard {
            let ex0 = fb.load(extra, TypeId::I16, 2);
            let is_zero = fb.icmp(ICmpPred::Eq, ex0, z16);
            fb.branch(is_zero, alt_bb, fast);
        } else {
            fb.jump(fast);
        }
        fb.switch_to_block(alt_bb);
        let c999 = fb.const_int(TypeId::I64, 999);
        fb.ret(&[c999]);
        fb.switch_to_block(fast);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(fast, c0)]);
        let (acc_id, acc) = fb.phi(TypeId::I32, &[(fast, z32)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let ps = fb.ptr_offset(src, off);
        let vs = fb.load(ps, TypeId::I16, 2);
        let pw = fb.ptr_offset(w, off);
        let vw = fb.load(pw, TypeId::I16, 2);
        let vs32 = fb.cast(Opcode::SExt, vs, TypeId::I32);
        let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, vs32, vw32);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.add_phi_incoming(acc_id, body, acc_next);
        fb.switch_to_block(exit);
        let acc64 = fb.cast(Opcode::SExt, acc, TypeId::I64);
        let ex_end = fb.load(extra, TypeId::I16, 2);
        let ex64 = fb.cast(Opcode::SExt, ex_end, TypeId::I64);
        let res = fb.binop(Opcode::Add, InstFlags::NONE, acc64, ex64);
        fb.ret(&[res]);
        fb.finish();
        fid
    }

    /// Item 1: Unrotated Rust `RangeInclusive` sync wrapper (`latch: Jump(hdr)`, `i8`/`i1`
    /// `exhausted` phi, `hdr` -> `check_bb` `icmp.ule`) fuses cleanly and matches interpreter
    /// semantics across 0-trip, 1-trip, multi-trip, both header polarities, and `i1`/`i8` phis.
    #[test]
    fn unrotated_range_inclusive_sync_wrapper_fuses_and_preserves_semantics() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let len = 32usize;
        let stride_bytes = (len * 2) as i64;

        for &(start_val, target_ply, invert_hdr, use_i1_ex) in &[
            (3u64, 2u64, false, false), // 0-trip (start > ply)
            (2u64, 2u64, false, false), // 1-trip (start == ply)
            (1u64, 3u64, false, false), // multi-trip, i8 exhausted phi
            (1u64, 3u64, true, false),  // multi-trip, inverted header polarity (`icmp.eq ex, 0`)
            (1u64, 3u64, false, true),  // multi-trip, direct i1 exhausted phi
        ] {
            let mut mb = ModuleBuilder::new(target.clone());
            let delta: Vec<i16> = (0..len).map(|i| (i as i16) + 1).collect();
            let weights: Vec<i16> = (0..len).map(|i| ((i % 7) as i16) - 3).collect();
            let d_delta = mb.add_data("delta", 2, DataSection::Rodata, i16_bytes(&delta));
            let d_w = mb.add_data("weights", 2, DataSection::Rodata, i16_bytes(&weights));
            let prod = build_simple_prod(&mut mb, "prod_step");
            let cons = build_cons_with_extra(&mut mb, "cons_eval", false);

            let sync = mb.declare_function(
                "sync_unrot",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let (ctx, ply) = (fb.param(0), fb.param(1));
                let (entry, hdr, check_bb, body_bb, latch_bb, exit_ex, exit_bnd, ret_bb) = (
                    fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
                    fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
                );
                fb.switch_to_block(entry);
                let (c1, c8) = (fb.const_int(TypeId::I64, 1), fb.const_int(TypeId::I64, 8));
                let c_stride = fb.const_int(TypeId::I64, stride_bytes as u128);
                let c_len = fb.const_int(TypeId::I64, len as u128);
                let c_start = fb.const_int(TypeId::I64, u128::from(start_val));
                let ex_ty = if use_i1_ex { TypeId::I1 } else { TypeId::I8 };
                let ex_init = fb.const_int(ex_ty, 0);
                let c1_8 = fb.const_int(TypeId::I8, 1);
                let delta_p = fb.addr_of_data(d_delta);
                let arr_ptr = fb.load(ctx, TypeId::PTR, 8);
                let ready_f = fb.ptr_offset(ctx, c8);
                let ready_ptr = fb.load(ready_f, TypeId::PTR, 8);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (ex_id, ex_phi) = fb.phi(ex_ty, &[(entry, ex_init)]);
                let (iv_id, p_iv) = fb.phi(TypeId::I64, &[(entry, c_start)]);
                if invert_hdr {
                    let z8 = fb.const_int(TypeId::I8, 0);
                    let not_ex = fb.icmp(ICmpPred::Eq, ex_phi, z8);
                    fb.branch(not_ex, check_bb, exit_ex);
                } else if use_i1_ex {
                    fb.branch(ex_phi, exit_ex, check_bb);
                } else {
                    let ex_b = fb.cast(Opcode::Trunc, ex_phi, TypeId::I1);
                    fb.branch(ex_b, exit_ex, check_bb);
                }

                fb.switch_to_block(check_bb);
                let in_bnd = fb.icmp(ICmpPred::Ule, p_iv, ply);
                fb.branch(in_bnd, body_bb, exit_bnd);

                fb.switch_to_block(body_bb);
                let ovf_pair = fb.int_overflow(Opcode::AddOverflow, false, p_iv, c1);
                let next_iv = fb.extract_result(ovf_pair, 0);
                let ovf_bit = fb.extract_result(ovf_pair, 1);
                let prev_iv = fb.binop(Opcode::Sub, InstFlags::NONE, p_iv, c1);
                let prev_off = fb.binop(Opcode::Mul, InstFlags::NONE, prev_iv, c_stride);
                let src_elem = fb.ptr_offset(arr_ptr, prev_off);
                let cur_off = fb.binop(Opcode::Mul, InstFlags::NONE, p_iv, c_stride);
                let dst_elem = fb.ptr_offset(arr_ptr, cur_off);
                fb.call(prod, &[dst_elem, src_elem, delta_p, c_len], TypeId::VOID, None, None);
                fb.jump(latch_bb);

                fb.switch_to_block(latch_bb);
                let r_elem = fb.ptr_offset(ready_ptr, p_iv);
                fb.store(r_elem, c1_8, 1);
                let ex_next = if use_i1_ex { ovf_bit } else { fb.cast(Opcode::ZExt, ovf_bit, TypeId::I8) };
                fb.jump(hdr);
                fb.add_phi_incoming(ex_id, latch_bb, ex_next);
                fb.add_phi_incoming(iv_id, latch_bb, next_iv);

                fb.switch_to_block(exit_ex);
                fb.jump(ret_bb);
                fb.switch_to_block(exit_bnd);
                fb.jump(ret_bb);
                fb.switch_to_block(ret_bb);
                fb.ret(&[]);
                fb.finish();
            }

            let caller = mb.declare_function(
                "search_eval",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let (ctx, extra, ply) = (fb.param(0), fb.param(1), fb.param(2));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let c_stride = fb.const_int(TypeId::I64, stride_bytes as u128);
                let c_len = fb.const_int(TypeId::I64, len as u128);
                let w_p = fb.addr_of_data(d_w);
                fb.call(sync, &[ctx, ply], TypeId::VOID, None, None);
                let arr_ptr = fb.load(ctx, TypeId::PTR, 8);
                let off = fb.binop(Opcode::Mul, InstFlags::NONE, ply, c_stride);
                let elem = fb.ptr_offset(arr_ptr, off);
                let r = fb.call(cons, &[elem, w_p, extra, c_len], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }

            let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let s_ctx = fb.create_slot(16, 8);
                let s_arr = fb.create_slot((stride_bytes * 4) as u32, 8);
                let s_ready = fb.create_slot(8, 8);
                let s_extra = fb.create_slot(4, 2);
                let (p_ctx, p_arr, p_ready, p_extra) = (
                    fb.addr_of_slot(s_ctx), fb.addr_of_slot(s_arr),
                    fb.addr_of_slot(s_ready), fb.addr_of_slot(s_extra),
                );
                let z8 = fb.const_int(TypeId::I8, 0);
                let c_arr_sz = fb.const_int(TypeId::I64, (stride_bytes * 4) as u128);
                let c8 = fb.const_int(TypeId::I64, 8);
                fb.memset(p_arr, z8, c_arr_sz, 2, false);
                fb.memset(p_ready, z8, c8, 1, false);
                let c5 = fb.const_int(TypeId::I16, 5);
                fb.store(p_arr, c5, 2);
                let c2s = fb.const_int(TypeId::I64, (stride_bytes * 2) as u128);
                let p_arr2 = fb.ptr_offset(p_arr, c2s);
                let c7 = fb.const_int(TypeId::I16, 7);
                fb.store(p_arr2, c7, 2);
                let c11 = fb.const_int(TypeId::I16, 11);
                fb.store(p_extra, c11, 2);
                fb.store(p_ctx, p_arr, 8);
                let p_ctx_r = fb.ptr_offset(p_ctx, c8);
                fb.store(p_ctx_r, p_ready, 8);
                let c_ply = fb.const_int(TypeId::I64, u128::from(target_ply));
                let score = fb.call(caller, &[p_ctx, p_extra, c_ply], TypeId::I64, None, None).unwrap();
                let p_rply = fb.ptr_offset(p_ready, c_ply);
                let rbyte = fb.load(p_rply, TypeId::I8, 1);
                let r64 = fb.cast(Opcode::ZExt, rbyte, TypeId::I64);
                let c10k = fb.const_int(TypeId::I64, 10000);
                let scaled = fb.binop(Opcode::Mul, InstFlags::NONE, r64, c10k);
                let total = fb.binop(Opcode::Add, InstFlags::NONE, score, scaled);
                fb.ret(&[total]);
                fb.finish();
            }

            let mut m = mb.finish();
            set_param_flags(&mut m, prod, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, prod, 1, ro_na());
            set_param_flags(&mut m, prod, 2, ro_na());
            set_param_flags(&mut m, cons, 0, ro_na());
            set_param_flags(&mut m, cons, 1, ro_na());
            set_param_flags(&mut m, cons, 2, ro_na());
            set_param_flags(&mut m, sync, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, caller, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, caller, 1, ro_na());
            verify_module(&m).unwrap();

            let before = run_interp(&m, entry);
            run_fuse_pipeline(&mut m, target.clone());
            let after = run_interp(&m, entry);
            assert_eq!(before, after, "unrotated RangeInclusive semantics mismatch");
            assert!(m.functions.iter().any(|f| f.name.contains(".__wz_sync_fused_")));
            let inner = m.functions.iter().find(|f| f.name.contains(".__wz_fused_")).unwrap();
            let ex_flags = inner.value_meta(inner.params[5]).unwrap().flags;
            assert!(ex_flags.contains(ValueFlags::READ_ONLY) && ex_flags.contains(ValueFlags::NO_ALIAS));
        }
    }

    /// Soundness Fix 1: Returning `.cold` blocks mutating globals or `ctx` are NEVER skipped in
    /// `callee_only_touches_args_or_alloc`, `intervening_loads_safe_across_sync`, or
    /// `rewrite_caller_direct_pair`, while non-returning panic `.cold` blocks ARE skipped.
    #[test]
    fn soundness_fix1_returning_cold_blocks_never_skipped() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Part A: `callee_only_touches_args_or_alloc`
        for &cold_returns in &[true, false] {
            let mut mb = ModuleBuilder::new(target.clone());
            let g_wr = mb.add_data("g_mut", 8, DataSection::Data, vec![0u8; 8]);
            let abort_ext =
                mb.declare_extern("abort_stub", Signature::new(vec![], vec![], CallingConv::C));
            let helper =
                mb.declare_function("helper_cold", vec![TypeId::I64], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(helper);
                let x = fb.param(0);
                let (b0, b_cold, b_ret) = (fb.create_block(), fb.create_block(), fb.create_block());
                fb.switch_to_block(b0);
                let z = fb.const_int(TypeId::I64, 0);
                let c = fb.icmp(ICmpPred::Eq, x, z);
                fb.branch(c, b_cold, b_ret);
                fb.switch_to_block(b_cold);
                if cold_returns {
                    let gp = fb.addr_of_data(g_wr);
                    let c1 = fb.const_int(TypeId::I64, 1);
                    fb.store(gp, c1, 8);
                    fb.jump(b_ret);
                } else {
                    fb.call(abort_ext, &[], TypeId::VOID, None, None);
                    fb.unreachable();
                }
                fb.switch_to_block(b_ret);
                fb.ret(&[]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(helper).unwrap().blocks[1].cold = true;
            verify_module(&m).unwrap();
            let mut vis = FxHashSet::default();
            assert_eq!(callee_only_touches_args_or_alloc(&m, helper, None, &mut vis), !cold_returns);
        }

        // Part B: `intervening_loads_safe_across_sync` with returning `.cold` block mutating `ctx+8`
        {
            let mut mb = ModuleBuilder::new(target.clone());
            let sync = mb.declare_function(
                "sync_cold_store",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let (ctx, idx) = (fb.param(0), fb.param(1));
                let (b0, b_cold, b_ret) = (fb.create_block(), fb.create_block(), fb.create_block());
                fb.switch_to_block(b0);
                let z = fb.const_int(TypeId::I64, 0);
                let c = fb.icmp(ICmpPred::Eq, idx, z);
                fb.branch(c, b_cold, b_ret);
                fb.switch_to_block(b_cold);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(ctx, c8);
                let c42 = fb.const_int(TypeId::I64, 42);
                fb.store(p8, c42, 8);
                fb.jump(b_ret);
                fb.switch_to_block(b_ret);
                fb.ret(&[]);
                fb.finish();
            }
            let cons = mb.declare_function(
                "dummy_cons",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let v = fb.param(1);
                fb.ret(&[v]);
                fb.finish();
            }
            let caller = mb.declare_function(
                "caller_reads_ctx8",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let (ctx, idx) = (fb.param(0), fb.param(1));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(ctx, c8);
                let v = fb.load(p8, TypeId::I64, 8);
                let r = fb.call(cons, &[ctx, v], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(sync).unwrap().blocks[1].cold = true;
            set_param_flags(&mut m, caller, 0, ValueFlags::NO_ALIAS);
            verify_module(&m).unwrap();
            let cfn = m.defined_func(caller).unwrap();
            let calls: Vec<InstId> = cfn
                .block_insts(BlockId::new(0))
                .filter(|&iid| cfn.insts[iid.index()].op == Opcode::Call)
                .collect();
            let sp = SyncPair {
                sync_fid: sync, cons_fid: cons, call_s_bb: BlockId::new(0), call_s_iid: calls[0],
                call_c_bb: BlockId::new(0), call_c_iid: calls[1], intervening_blocks: Vec::new(),
                c_src_param_idx: 0,
            };
            let sinfo = SyncWrapperInfo {
                prod_fid: sync, ctx_param_idx: 0, idx_param_idx: 1, arr_ptr_field_off: None,
                arr_elem_stride: 24, call_p_bb: BlockId::new(0), call_p_iid: InstId::new(0),
                loop_hdr: BlockId::new(0), loop_blocks: vec![BlockId::new(0)],
                p_iv_val: ValueId::INVALID, inclusive_end: true, entry_noop_guard: None,
            };
            assert!(!super::super::intervening_loads_safe_across_sync(
                &m, cfn, &sp, &sinfo, cfn.params[0], &[cfn.params[0], cfn.params[1]], None,
            ));
        }

        // Part C: `rewrite_caller_direct_pair` with returning `.cold` block in `P` mutating global
        {
            let mut mb = ModuleBuilder::new(target.clone());
            let len = 16usize;
            let src_data: Vec<i16> = vec![1; len];
            let d_src = mb.add_data("src", 2, DataSection::Rodata, i16_bytes(&src_data));
            let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&src_data));
            let g_flag = mb.add_data("g_flag", 8, DataSection::Data, vec![0u8; 8]);
            let cold_mut = mb.declare_function("cold_mut", vec![], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(cold_mut);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let gp = fb.addr_of_data(g_flag);
                let c77 = fb.const_int(TypeId::I64, 77);
                fb.store(gp, c77, 8);
                fb.ret(&[]);
                fb.finish();
            }
            let prod = mb.declare_function(
                "prod_cold_call",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(prod);
                let (dst, src, delta, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
                let (entry, b_cold, hdr, body, exit) = (
                    fb.create_block(), fb.create_block(), fb.create_block(),
                    fb.create_block(), fb.create_block(),
                );
                fb.switch_to_block(entry);
                let (c0, c1) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
                let c_nz = fb.icmp(ICmpPred::Ne, n, c0);
                fb.branch(c_nz, b_cold, hdr);
                fb.switch_to_block(b_cold);
                fb.call(cold_mut, &[], TypeId::VOID, None, None);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, c0), (b_cold, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, n);
                fb.branch(cond, body, exit);
                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let ps = fb.ptr_offset(src, off);
                let vs = fb.load(ps, TypeId::I16, 2);
                let pd = fb.ptr_offset(delta, off);
                let vd = fb.load(pd, TypeId::I16, 2);
                let sum = fb.binop(Opcode::Add, InstFlags::NONE, vs, vd);
                let po = fb.ptr_offset(dst, off);
                fb.store(po, sum, 2);
                let next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, next);
                fb.switch_to_block(exit);
                fb.ret(&[]);
                fb.finish();
            }
            let cons = build_cons_with_extra(&mut mb, "cons_plain", false);
            let caller = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let (s_buf, s_ex) = (fb.create_slot((len * 2) as u32, 2), fb.create_slot(2, 2));
                let (p_buf, p_ex) = (fb.addr_of_slot(s_buf), fb.addr_of_slot(s_ex));
                let z16 = fb.const_int(TypeId::I16, 0);
                fb.store(p_ex, z16, 2);
                let (ps, pw) = (fb.addr_of_data(d_src), fb.addr_of_data(d_w));
                let cn = fb.const_int(TypeId::I64, len as u128);
                fb.call(prod, &[p_buf, ps, ps, cn], TypeId::VOID, None, None);
                let gp = fb.addr_of_data(g_flag);
                let gval = fb.load(gp, TypeId::I64, 8);
                let r = fb.call(cons, &[p_buf, pw, p_ex, cn], TypeId::I64, None, None).unwrap();
                let total = fb.binop(Opcode::Add, InstFlags::NONE, r, gval);
                fb.ret(&[total]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(prod).unwrap().blocks[1].cold = true;
            set_param_flags(&mut m, prod, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, prod, 1, ro_na());
            set_param_flags(&mut m, prod, 2, ro_na());
            set_param_flags(&mut m, cons, 0, ro_na());
            set_param_flags(&mut m, cons, 1, ro_na());
            set_param_flags(&mut m, cons, 2, ro_na());
            verify_module(&m).unwrap();

            let before = run_interp(&m, caller);
            run_fuse_pipeline(&mut m, target);
            assert_eq!(before, run_interp(&m, caller));
            let cfn = m.defined_func(caller).unwrap();
            assert!((0..cfn.blocks.len()).any(|bi| {
                cfn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    let i = cfn.insts[iid.index()];
                    i.op == Opcode::Call && cfn.aux_calls[i.aux as usize].target == CallTarget::Direct(prod)
                })
            }));
        }
    }

    /// Soundness Fix 2: Direct caller `P(&mut buf); C(&buf, &buf[1])` strips `NO_ALIAS` and
    /// `READ_ONLY` on aliasing `c_extra` (and `NO_ALIAS` on `p0`), blocks early-guard hoisting
    /// above `P`'s writes, and never reuses a `NO_ALIAS` helper cached by a safe caller.
    #[test]
    fn soundness_fix2_aliasing_direct_caller_strips_flags_and_separates_cache() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let len = 16usize;
        let mut mb = ModuleBuilder::new(target.clone());
        let d_src = mb.add_data("src", 2, DataSection::Rodata, i16_bytes(&vec![3; len]));
        let d_delta = mb.add_data("delta", 2, DataSection::Rodata, i16_bytes(&vec![4; len]));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&vec![2; len]));
        let prod = build_simple_prod(&mut mb, "prod_fill");
        let cons = build_cons_with_extra(&mut mb, "cons_guarded", true);

        let caller_safe = mb.declare_function("caller_safe", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_safe);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (s_buf, s_ex) = (fb.create_slot((len * 2) as u32, 2), fb.create_slot(2, 2));
            let (p_buf, p_ex) = (fb.addr_of_slot(s_buf), fb.addr_of_slot(s_ex));
            let z8 = fb.const_int(TypeId::I8, 0);
            let c_sz = fb.const_int(TypeId::I64, (len * 2) as u128);
            fb.memset(p_buf, z8, c_sz, 2, false);
            let c5 = fb.const_int(TypeId::I16, 5);
            fb.store(p_ex, c5, 2);
            let (ps, pd, pw) = (fb.addr_of_data(d_src), fb.addr_of_data(d_delta), fb.addr_of_data(d_w));
            let cn = fb.const_int(TypeId::I64, len as u128);
            fb.call(prod, &[p_buf, ps, pd, cn], TypeId::VOID, None, None);
            let r = fb.call(cons, &[p_buf, pw, p_ex, cn], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let caller_alias = mb.declare_function("caller_alias", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_alias);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let s_buf = fb.create_slot((len * 2) as u32, 2);
            let p_buf = fb.addr_of_slot(s_buf);
            let z8 = fb.const_int(TypeId::I8, 0);
            let c_sz = fb.const_int(TypeId::I64, (len * 2) as u128);
            fb.memset(p_buf, z8, c_sz, 2, false);
            let (ps, pd, pw) = (fb.addr_of_data(d_src), fb.addr_of_data(d_delta), fb.addr_of_data(d_w));
            let cn = fb.const_int(TypeId::I64, len as u128);
            fb.call(prod, &[p_buf, ps, pd, cn], TypeId::VOID, None, None);
            let c2 = fb.const_int(TypeId::I64, 2);
            let p_buf1 = fb.ptr_offset(p_buf, c2);
            let r = fb.call(cons, &[p_buf, pw, p_buf1, cn], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let mut m = mb.finish();
        set_param_flags(&mut m, prod, 0, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m, prod, 1, ro_na());
        set_param_flags(&mut m, prod, 2, ro_na());
        set_param_flags(&mut m, cons, 0, ro_na());
        set_param_flags(&mut m, cons, 1, ro_na());
        set_param_flags(&mut m, cons, 2, ro_na());
        verify_module(&m).unwrap();

        let (safe_before, alias_before) = (run_interp(&m, caller_safe), run_interp(&m, caller_alias));
        assert_eq!(alias_before, (len as i64) * 7 * 2 + 7);
        run_fuse_pipeline(&mut m, target);
        assert_eq!(safe_before, run_interp(&m, caller_safe));
        assert_eq!(alias_before, run_interp(&m, caller_alias));

        let find_callee = |cfid: FuncId| -> FuncId {
            let cf = m.defined_func(cfid).unwrap();
            (0..cf.blocks.len())
                .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
                .find_map(|iid| {
                    let i = cf.insts[iid.index()];
                    (i.op == Opcode::Call)
                        .then_some(&cf.aux_calls[i.aux as usize].target)
                        .and_then(|t| match *t { CallTarget::Direct(f) => Some(f), _ => None })
                })
                .expect("expected direct call")
        };
        let (safe_h_fid, alias_h_fid) = (find_callee(caller_safe), find_callee(caller_alias));
        assert_ne!(safe_h_fid, alias_h_fid, "aliasing caller must never reuse safe cached helper");
        let (safe_h, alias_h) = (m.defined_func(safe_h_fid).unwrap(), m.defined_func(alias_h_fid).unwrap());
        assert!(safe_h.value_meta(safe_h.params[0]).unwrap().flags.contains(ValueFlags::NO_ALIAS));
        let safe_ex = safe_h.value_meta(safe_h.params[5]).unwrap().flags;
        assert!(safe_ex.contains(ValueFlags::READ_ONLY) && safe_ex.contains(ValueFlags::NO_ALIAS));
        assert!(!alias_h.value_meta(alias_h.params[0]).unwrap().flags.contains(ValueFlags::NO_ALIAS));
        let alias_ex = alias_h.value_meta(alias_h.params[5]).unwrap().flags;
        assert!(!alias_ex.contains(ValueFlags::READ_ONLY) && !alias_ex.contains(ValueFlags::NO_ALIAS));

        // Shared param `READ_ONLY` in `P` (`pi != dst`) but writable in `C` MUST intersect
        // `READ_ONLY` (so `helper` marks that shared param writable!).
        let mut mb2 = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let p2 = build_simple_prod(&mut mb2, "p_sh");
        let c2 = mb2.declare_function(
            "c_writes_shared",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(c2);
            let (src, shared_mut, _n) = (fb.param(0), fb.param(1), fb.param(2));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(src, TypeId::I16, 2);
            fb.store(shared_mut, v, 2);
            let r = fb.cast(Opcode::SExt, v, TypeId::I64);
            fb.ret(&[r]);
            fb.finish();
        }
        let caller2 = mb2.declare_function(
            "caller_shared_rw",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(caller2);
            let (dst, sh, d, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(p2, &[dst, sh, d, n], TypeId::VOID, None, None);
            let r = fb.call(c2, &[dst, sh, n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m2 = mb2.finish();
        set_param_flags(&mut m2, p2, 0, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m2, p2, 1, ro_na());
        set_param_flags(&mut m2, p2, 2, ro_na());
        set_param_flags(&mut m2, c2, 0, ro_na());
        set_param_flags(&mut m2, c2, 1, ValueFlags::NO_ALIAS); // writable in C!
        set_param_flags(&mut m2, caller2, 0, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m2, caller2, 1, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m2, caller2, 2, ValueFlags::NO_ALIAS);
        let cf2 = m2.defined_func(caller2).unwrap();
        let calls2: Vec<InstId> = cf2
            .block_insts(BlockId::new(0))
            .filter(|&iid| cf2.insts[iid.index()].op == Opcode::Call)
            .collect();
        let dp2 = DirectPair {
            prod_fid: p2, cons_fid: c2, call_p_bb: BlockId::new(0), call_p_iid: calls2[0],
            call_c_bb: BlockId::new(0), call_c_iid: calls2[1], intervening_blocks: Vec::new(),
            c_arg_to_p_param: vec![Some(0), Some(1), Some(3)], c_src_param_idx: 0,
        };
        let pinfo2 = ProducerInfo {
            dst: super::super::ParamBufAccess { param_idx: 0, field_off: None },
        };
        let key2 = compute_direct_helper_param_flags(&m2, caller2, &dp2, &pinfo2, None).unwrap();
        assert!(!key2.is_read_only(1), "shared param RO in P but writable in C MUST drop READ_ONLY!");
        assert!(key2.is_read_only(2), "disjoint P-only RO param keeps READ_ONLY");
    }

    /// Soundness Fix 3: Indirect non-`ctx` post-call store `*(*(other + 8)) = 1` is rejected, and
    /// intervening writable-global loads across a global-writing call in `sync_fn` are rejected.
    #[test]
    fn soundness_fix3_indirect_non_ctx_store_and_callee_global_writes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Part A: Indirect non-`ctx` post-call store
        {
            let mut mb = ModuleBuilder::new(target.clone());
            let prod = mb.declare_function("p_noop", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(prod);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.ret(&[]);
                fb.finish();
            }
            let sync = mb.declare_function(
                "sync_ind_other",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let (ctx, other, idx) = (fb.param(0), fb.param(1), fb.param(2));
                let (hdr, exit) = (fb.create_block(), fb.create_block());
                fb.switch_to_block(hdr);
                fb.call(prod, &[ctx], TypeId::VOID, None, None);
                let c8 = fb.const_int(TypeId::I64, 8);
                let fp = fb.ptr_offset(other, c8);
                let inner_p = fb.load(fp, TypeId::PTR, 8);
                let dst_p = fb.ptr_offset(inner_p, idx);
                let c1 = fb.const_int(TypeId::I8, 1);
                fb.store(dst_p, c1, 1);
                fb.jump(exit);
                fb.switch_to_block(exit);
                fb.ret(&[]);
                fb.finish();
            }
            let cons = mb.declare_function(
                "cons_reads_g",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let p = fb.param(1);
                let v = fb.load(p, TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            let g_wr = mb.add_data("g_wr", 8, DataSection::Data, vec![0u8; 8]);
            let caller = mb.declare_function(
                "caller_ind_other",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let (ctx, other, idx) = (fb.param(0), fb.param(1), fb.param(2));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(sync, &[ctx, other, idx], TypeId::VOID, None, None);
                let gp = fb.addr_of_data(g_wr);
                let r = fb.call(cons, &[ctx, gp], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            set_param_flags(&mut m, sync, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, sync, 1, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, caller, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, caller, 1, ValueFlags::NO_ALIAS);
            verify_module(&m).unwrap();

            let sfn = m.defined_func(sync).unwrap();
            let call_p_iid = sfn
                .block_insts(BlockId::new(0))
                .find(|&iid| sfn.insts[iid.index()].op == Opcode::Call)
                .unwrap();
            let cfn = m.defined_func(caller).unwrap();
            let calls: Vec<InstId> = cfn
                .block_insts(BlockId::new(0))
                .filter(|&iid| cfn.insts[iid.index()].op == Opcode::Call)
                .collect();
            let sp = SyncPair {
                sync_fid: sync, cons_fid: cons, call_s_bb: BlockId::new(0), call_s_iid: calls[0],
                call_c_bb: BlockId::new(0), call_c_iid: calls[1], intervening_blocks: Vec::new(),
                c_src_param_idx: 0,
            };
            let sinfo = SyncWrapperInfo {
                prod_fid: prod, ctx_param_idx: 0, idx_param_idx: 2, arr_ptr_field_off: None,
                arr_elem_stride: 24, call_p_bb: BlockId::new(0), call_p_iid,
                loop_hdr: BlockId::new(0), loop_blocks: vec![BlockId::new(0)],
                p_iv_val: ValueId::INVALID, inclusive_end: true, entry_noop_guard: None,
            };
            assert!(!super::super::verify_sync_post_call_noalias_with_consumer(
                &m, sfn, cfn, m.defined_func(cons).unwrap(), &sinfo, &sp, &[None, None],
            ));
        }

        // Part B: Intervening writable-global load across a global-writing call in `sync_fn`
        for &(load_wr, callee_wr) in &[(true, true), (false, true), (true, false)] {
            let mut mb = ModuleBuilder::new(target.clone());
            let g_wr = mb.add_data("g_wr_b", 8, DataSection::Data, vec![0u8; 8]);
            let g_ro = mb.add_data("g_ro_b", 8, DataSection::Rodata, vec![5u8; 8]);
            let sub_p = mb.declare_function("sub_p", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut fb = mb.build_function(sub_p);
                let dst = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(dst, c1, 8);
                if callee_wr {
                    let gp = fb.addr_of_data(g_wr);
                    fb.store(gp, c1, 8);
                }
                fb.ret(&[]);
                fb.finish();
            }
            let sync = mb.declare_function(
                "sync_sub", vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(sync);
                let ctx = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let arr_p = fb.load(ctx, TypeId::PTR, 8);
                fb.call(sub_p, &[arr_p], TypeId::VOID, None, None);
                fb.ret(&[]);
                fb.finish();
            }
            let cons = mb.declare_function(
                "cons_b", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(cons);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let v = fb.param(1);
                fb.ret(&[v]);
                fb.finish();
            }
            let caller = mb.declare_function(
                "caller_b", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                let (ctx, idx) = (fb.param(0), fb.param(1));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
                let gp = fb.addr_of_data(if load_wr { g_wr } else { g_ro });
                let gv = fb.load(gp, TypeId::I64, 8);
                let r = fb.call(cons, &[ctx, gv], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            set_param_flags(&mut m, sub_p, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, sync, 0, ValueFlags::NO_ALIAS);
            set_param_flags(&mut m, caller, 0, ValueFlags::NO_ALIAS);
            verify_module(&m).unwrap();
            let cfn = m.defined_func(caller).unwrap();
            let calls: Vec<InstId> = cfn
                .block_insts(BlockId::new(0))
                .filter(|&iid| cfn.insts[iid.index()].op == Opcode::Call)
                .collect();
            let sp = SyncPair {
                sync_fid: sync, cons_fid: cons, call_s_bb: BlockId::new(0), call_s_iid: calls[0],
                call_c_bb: BlockId::new(0), call_c_iid: calls[1], intervening_blocks: Vec::new(),
                c_src_param_idx: 0,
            };
            let sinfo = SyncWrapperInfo {
                prod_fid: sub_p, ctx_param_idx: 0, idx_param_idx: 1, arr_ptr_field_off: Some(0),
                arr_elem_stride: 8, call_p_bb: BlockId::new(0), call_p_iid: InstId::new(0),
                loop_hdr: BlockId::new(0), loop_blocks: vec![BlockId::new(0)],
                p_iv_val: ValueId::INVALID, inclusive_end: true, entry_noop_guard: None,
            };
            let safe = super::super::intervening_loads_safe_across_sync(
                &m, cfn, &sp, &sinfo, cfn.params[0], &[cfn.params[0], cfn.params[1]], None,
            );
            assert_eq!(safe, !(load_wr && callee_wr));
        }
    }
}

#[cfg(test)]
#[path = "fuse_pc_tests.rs"]
mod extra_tests;
