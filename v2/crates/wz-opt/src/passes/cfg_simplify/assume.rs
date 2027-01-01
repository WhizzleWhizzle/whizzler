//! Extracts sound value-range, `NON_NULL`, and path-sensitive dominated comparison facts
//! from `Branch(cond, kept_bb, unreach_bb)` (including dynamic `assume(cond)` / `assert_unchecked`)
//! immediately before `prune_unreachable_branch` folds the terminator to `Jump(kept_bb)`.

#[path = "byte_cmp_fold.rs"]
mod byte_cmp_fold;
#[path = "range_fold.rs"]
mod range_fold;
#[path = "range_prove.rs"]
pub(super) mod range_prove;
pub(super) use range_fold::fold_dominated_const_range_icmps;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId, ValueRange,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{const_int_of, remove_phi_incoming};

#[derive(Clone, Debug)]
struct AssumeFacts {
    /// Boolean values proven `true`/`false` on `kept_bb`'s dominated subtree.
    bools: Vec<(ValueId, bool)>,
    /// Integer unsigned ranges proven for values (`lo <= hi <= max_val`).
    ranges: Vec<(ValueId, ValueRange)>,
    /// Pointer values proven non-null (`p != null` or `PtrToInt(p) != 0`).
    nonnull_ptrs: Vec<ValueId>,
    /// General relational integer comparisons `pred(lhs, rhs)` proven true.
    cmps: Vec<(ICmpPred, ValueId, ValueId)>,
}

/// Harvests facts from `Branch(cond, kept_bb, unreach_bb)` where `cond == assumed_truth`
/// is guaranteed along the `bb -> kept_bb` edge:
/// 1. Stamps global `func.value_ranges` / `ValueFlags::NON_NULL` ONLY when `bb` unconditionally
///    executes the assume after the value's definition (same block or entry block `bb0` with
///    no intervening potentially-diverging/exiting/side-effecting ops).
/// 2. Folds dominated `ICmp`s and boolean uses in `kept_bb`'s dominated subtree (when `bb`
///    is `kept_bb`'s sole non-backedge predecessor) without polluting sibling paths.
pub(super) fn harvest_assume_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    kept_bb: BlockId,
    assumed_truth: bool,
) {
    if !cond.is_valid() || bb == kept_bb {
        return;
    }
    let mut facts = AssumeFacts {
        bools: Vec::new(),
        ranges: Vec::new(),
        nonnull_ptrs: Vec::new(),
        cmps: Vec::new(),
    };
    collect_facts(func, cond, assumed_truth, &mut facts, 0);
    if facts.bools.is_empty()
        && facts.ranges.is_empty()
        && facts.nonnull_ptrs.is_empty()
        && facts.cmps.is_empty()
    {
        return;
    }

    // 1. Stamp definition-global metadata (`value_ranges` / `NON_NULL`) when strictly sound.
    for &(vid, vr) in &facts.ranges {
        if can_stamp_globally_at_branch(func, bb, vid)
            && let Some(bits) = func.value_type(vid).and_then(TypeId::int_bits)
        {
            let max_val = if bits == 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            let merged = match func.value_range(vid) {
                Some(prev) => ValueRange::new(prev.lo.max(vr.lo), prev.hi.min(vr.hi)),
                None => vr,
            };
            if merged.lo <= merged.hi
                && merged.hi <= max_val
                && (merged.lo > 0 || merged.hi < max_val)
            {
                func.set_value_range(vid, merged);
            }
        }
    }
    for &ptr in &facts.nonnull_ptrs {
        if can_stamp_globally_at_branch(func, bb, ptr)
            && let Some(meta) = func.values.get_mut(ptr.index())
            && meta.ty == TypeId::PTR
        {
            meta.flags = meta.flags.union(ValueFlags::NON_NULL);
        }
    }

    // 2. Path-sensitive folding across `kept_bb`'s strictly dominated subtree.
    if func.blocks.len() > 2048 || func.blocks.len() < 2 {
        return;
    }
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let edge_dominates_kept = cfg
        .preds(kept_bb)
        .iter()
        .all(|&p| p == bb || dom.dominates(kept_bb, p));
    if !edge_dominates_kept {
        return;
    }

    let dom_blocks: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&b| dom.dominates(kept_bb, b))
        .collect();
    if dom_blocks.is_empty() {
        return;
    }

    // Merge ranges per value for fast lookup.
    let mut range_map: FxHashMap<ValueId, ValueRange> = FxHashMap::default();
    for &(v, vr) in &facts.ranges {
        range_map
            .entry(v)
            .and_modify(|cur| {
                cur.lo = cur.lo.max(vr.lo);
                cur.hi = cur.hi.min(vr.hi);
            })
            .or_insert(vr);
    }

    // Fold implied `ICmp` instructions inside `dom_blocks` in-place to `ConstInt(I1, 0/1)`.
    for &dbb in &dom_blocks {
        let insts: Vec<InstId> = func.block_insts(dbb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || inst.result.is_invalid() {
                continue;
            }
            if func.value_type(inst.result) != Some(TypeId::I1) {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let folded = eval_implied_icmp(func, pred, lhs, rhs, &facts, &range_map);
            if let Some(val) = folded {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(ConstData::Int(u128::from(val)));
                func.insts[iid.index()] = Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: inst.result,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                };
            }
        }
    }

    // Replace dominated direct uses of assumed boolean SSA values (e.g. `Branch(cond, ...)`).
    if !facts.bools.is_empty() {
        let mut const_cache: [Option<ValueId>; 2] = [None; 2];
        let mut get_const = |func: &mut Function, b: bool| -> ValueId {
            let slot = usize::from(b);
            if let Some(v) = const_cache[slot] {
                return v;
            }
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(u128::from(b)));
            let next_iid = func.insts.len() as u32;
            let vid = func.alloc_value(next_iid, TypeId::I1, ValueFlags::NONE);
            let cinst = Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: vid,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            };
            // Insert after any leading Phis in `kept_bb`.
            let insert_before = func
                .block_insts(kept_bb)
                .find(|&i| func.insts[i.index()].op != Opcode::Phi);
            let actual = if let Some(before) = insert_before {
                func.insert_inst_before(before, cinst)
            } else {
                func.append_inst(kept_bb, cinst)
            };
            func.values[vid.index()].def = actual.raw();
            const_cache[slot] = Some(vid);
            vid
        };

        let mut bool_map: FxHashMap<ValueId, bool> = FxHashMap::default();
        for &(v, b) in &facts.bools {
            bool_map.entry(v).or_insert(b);
        }

        for &dbb in &dom_blocks {
            let insts: Vec<InstId> = func.block_insts(dbb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Branch => {
                        let start = inst.ops_start as usize;
                        if inst.ops_len >= 1 {
                            let cv = ValueId::new(func.operand_pool[start]);
                            if let Some(&b) = bool_map.get(&cv) {
                                let repl = get_const(func, b);
                                func.operand_pool[start] = repl.raw();
                            }
                        }
                    }
                    Opcode::Select => {
                        let start = inst.ops_start as usize;
                        if inst.ops_len >= 3 {
                            let cv = ValueId::new(func.operand_pool[start]);
                            if let Some(&b) = bool_map.get(&cv) {
                                let repl = get_const(func, b);
                                func.operand_pool[start] = repl.raw();
                            }
                        }
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor => {
                        let start = inst.ops_start as usize;
                        let len = inst.ops_len as usize;
                        for k in 0..len.min(2) {
                            let ov = ValueId::new(func.operand_pool[start + k]);
                            if let Some(&b) = bool_map.get(&ov) {
                                let repl = get_const(func, b);
                                func.operand_pool[start + k] = repl.raw();
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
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

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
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

fn collect_facts(
    func: &Function,
    cond: ValueId,
    truth: bool,
    out: &mut AssumeFacts,
    depth: u8,
) {
    if depth >= 4 || !cond.is_valid() {
        return;
    }
    if func.value_type(cond) == Some(TypeId::I1) {
        out.bools.push((cond, truth));
    }
    let Some(meta) = func.value_meta(cond) else {
        return;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::And if truth && ops.len() >= 2 => {
            collect_facts(func, ValueId::new(ops[0]), true, out, depth + 1);
            collect_facts(func, ValueId::new(ops[1]), true, out, depth + 1);
        }
        Opcode::Or if !truth && ops.len() >= 2 => {
            collect_facts(func, ValueId::new(ops[0]), false, out, depth + 1);
            collect_facts(func, ValueId::new(ops[1]), false, out, depth + 1);
        }
        Opcode::Not if !ops.is_empty() => {
            collect_facts(func, ValueId::new(ops[0]), !truth, out, depth + 1);
        }
        Opcode::Xor if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).is_some_and(|(c, w)| w == 1 && (c & 1) == 1) {
                collect_facts(func, a, !truth, out, depth + 1);
            } else if const_int_of(func, a).is_some_and(|(c, w)| w == 1 && (c & 1) == 1) {
                collect_facts(func, b, !truth, out, depth + 1);
            }
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let Some(raw_pred) = ICmpPred::from_u16(inst.aux) else {
                return;
            };
            let pred = if truth {
                raw_pred
            } else {
                invert_pred(raw_pred)
            };
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            out.cmps.push((pred, lhs, rhs));

            // Pointer non-null extraction (`p != null` or `PtrToInt(p) != 0`).
            if pred == ICmpPred::Ne
                && let Some(p) = extract_null_compared_ptr(func, lhs, rhs)
            {
                out.nonnull_ptrs.push(p);
            }

            // Integer range extraction.
            if let Some((bits, w)) = const_int_of(func, rhs) {
                if let Some(vr) = range_from_icmp_const(pred, bits, u32::from(w)) {
                    out.ranges.push((lhs, vr));
                }
            } else if let Some((bits, w)) = const_int_of(func, lhs)
                && let Some(vr) = range_from_icmp_const(swap_pred(pred), bits, u32::from(w))
            {
                out.ranges.push((rhs, vr));
            }
        }
        _ => {}
    }
}

fn is_const_zero_ptr_or_int(func: &Function, v: ValueId) -> bool {
    if const_int_of(func, v).is_some_and(|(c, _)| c == 0) {
        return true;
    }
    func.value_meta(v).is_some_and(|m| {
        !m.flags.contains(ValueFlags::IS_PARAM)
            && func
                .insts
                .get(m.def as usize)
                .is_some_and(|i| i.op == Opcode::ConstZero)
    })
}

fn unwrap_ptr_from_ptrtoint(func: &Function, v: ValueId) -> Option<ValueId> {
    if func.value_type(v) == Some(TypeId::PTR) {
        return Some(v);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op == Opcode::PtrToInt {
        let src = ValueId::new(*func.inst_raw_operands(inst).first()?);
        if func.value_type(src) == Some(TypeId::PTR) {
            return Some(src);
        }
    }
    None
}

fn extract_null_compared_ptr(func: &Function, lhs: ValueId, rhs: ValueId) -> Option<ValueId> {
    if is_const_zero_ptr_or_int(func, rhs) {
        return unwrap_ptr_from_ptrtoint(func, lhs);
    }
    if is_const_zero_ptr_or_int(func, lhs) {
        return unwrap_ptr_from_ptrtoint(func, rhs);
    }
    None
}

fn range_from_icmp_const(pred: ICmpPred, raw: u128, width: u32) -> Option<ValueRange> {
    if width == 0 || width > 128 {
        return None;
    }
    let max_val = if width == 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    };
    let c = raw & max_val;
    let smax = if width >= 2 {
        (1u128 << (width - 1)) - 1
    } else {
        0
    };
    let (lo, hi) = match pred {
        ICmpPred::Eq => (c, c),
        ICmpPred::Ne if c == 0 && max_val > 0 => (1, max_val),
        ICmpPred::Ne if c == max_val && max_val > 0 => (0, max_val - 1),
        ICmpPred::Ult if c > 0 => (0, c - 1),
        ICmpPred::Ule => (0, c),
        ICmpPred::Ugt if c < max_val => (c + 1, max_val),
        ICmpPred::Uge => (c, max_val),
        ICmpPred::Sge if width >= 2 && c <= smax => (c, smax),
        ICmpPred::Sgt if width >= 2 && c == max_val => (0, smax), // x >s -1 => x in [0, smax]
        ICmpPred::Sgt if width >= 2 && c < smax => (c + 1, smax),
        _ => return None,
    };
    if lo <= hi && (lo > 0 || hi < max_val) {
        Some(ValueRange::new(lo, hi))
    } else {
        None
    }
}

fn op_may_exit_or_trap_in_block(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::TailCall
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr
            | Opcode::SDiv
            | Opcode::UDiv
            | Opcode::SRem
            | Opcode::URem
            | Opcode::FPToSI
            | Opcode::FPToUI
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::SveOp
    )
}

fn can_stamp_globally_at_branch(func: &Function, bb: BlockId, vid: ValueId) -> bool {
    let Some(meta) = func.value_meta(vid) else {
        return false;
    };
    let term_id = func.blocks[bb.index()].last_inst;
    if term_id.is_invalid() {
        return false;
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        if bb != BlockId::new(0) {
            return false;
        }
        // Entry block: require zero observable side effects / potential exits before the assume.
        for iid in func.block_insts(bb) {
            if iid == term_id {
                return true;
            }
            let op = func.insts[iid.index()].op;
            if op_may_exit_or_trap_in_block(op)
                || matches!(
                    op,
                    Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                )
            {
                return false;
            }
        }
        return false;
    }

    let def_iid = InstId::new(meta.def);
    if def_iid.index() >= func.inst_links.len() || func.inst_links[def_iid.index()].block != bb {
        return false;
    }
    // Same-block definition: walk forward from `def_iid` to `term_id` and ensure nothing can
    // exit/unwind/trap before the assume fires.
    let mut cur = func.inst_links[def_iid.index()].next;
    while cur.is_valid() && cur != term_id {
        if op_may_exit_or_trap_in_block(func.insts[cur.index()].op) {
            return false;
        }
        cur = func.inst_links[cur.index()].next;
    }
    cur == term_id
}

fn icmp_implies(assumed: ICmpPred, target: ICmpPred) -> Option<bool> {
    if assumed == target {
        return Some(true);
    }
    if assumed == invert_pred(target) {
        return Some(false);
    }
    match (assumed, target) {
        (ICmpPred::Eq, ICmpPred::Ule | ICmpPred::Uge | ICmpPred::Sle | ICmpPred::Sge) => Some(true),
        (ICmpPred::Eq, ICmpPred::Ult | ICmpPred::Ugt | ICmpPred::Slt | ICmpPred::Sgt) => Some(false),
        (ICmpPred::Ult, ICmpPred::Ule | ICmpPred::Ne) => Some(true),
        (ICmpPred::Ult, ICmpPred::Eq | ICmpPred::Ugt) => Some(false),
        (ICmpPred::Ugt, ICmpPred::Uge | ICmpPred::Ne) => Some(true),
        (ICmpPred::Ugt, ICmpPred::Eq | ICmpPred::Ult) => Some(false),
        (ICmpPred::Slt, ICmpPred::Sle | ICmpPred::Ne) => Some(true),
        (ICmpPred::Slt, ICmpPred::Eq | ICmpPred::Sgt) => Some(false),
        (ICmpPred::Sgt, ICmpPred::Sge | ICmpPred::Ne) => Some(true),
        (ICmpPred::Sgt, ICmpPred::Eq | ICmpPred::Slt) => Some(false),
        _ => None,
    }
}

fn eval_range_icmp_const(vr: ValueRange, pred: ICmpPred, raw: u128, width: u32) -> Option<bool> {
    if vr.lo > vr.hi || width == 0 || width > 128 {
        return None;
    }
    let max_val = if width == 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    };
    let c = raw & max_val;
    match pred {
        ICmpPred::Eq => {
            if vr.lo == c && vr.hi == c {
                Some(true)
            } else if c < vr.lo || c > vr.hi {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ne => {
            if c < vr.lo || c > vr.hi {
                Some(true)
            } else if vr.lo == c && vr.hi == c {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ult => {
            if vr.hi < c {
                Some(true)
            } else if vr.lo >= c {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ule => {
            if vr.hi <= c {
                Some(true)
            } else if vr.lo > c {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ugt => {
            if vr.lo > c {
                Some(true)
            } else if vr.hi <= c {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Uge => {
            if vr.lo >= c {
                Some(true)
            } else if vr.hi < c {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge if width >= 2 => {
            let smax = (1u128 << (width - 1)) - 1;
            // Only fold signed comparisons when both `[vr.lo, vr.hi]` and `c` are non-negative.
            if vr.hi <= smax && c <= smax {
                let upred = match pred {
                    ICmpPred::Slt => ICmpPred::Ult,
                    ICmpPred::Sle => ICmpPred::Ule,
                    ICmpPred::Sgt => ICmpPred::Ugt,
                    ICmpPred::Sge => ICmpPred::Uge,
                    _ => unreachable!(),
                };
                eval_range_icmp_const(vr, upred, c, width)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_implied_icmp(
    func: &Function,
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
    facts: &AssumeFacts,
    range_map: &FxHashMap<ValueId, ValueRange>,
) -> Option<bool> {
    // 1. Direct relational match against assumed ICmps.
    for &(ap, al, ar) in &facts.cmps {
        if al == lhs && ar == rhs {
            if let Some(res) = icmp_implies(ap, pred) {
                return Some(res);
            }
        } else if al == rhs && ar == lhs
            && let Some(res) = icmp_implies(swap_pred(ap), pred)
        {
            return Some(res);
        }
    }
    // 2. Non-null pointer check.
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
        && let Some(p) = extract_null_compared_ptr(func, lhs, rhs)
        && facts.nonnull_ptrs.contains(&p)
    {
        return Some(pred == ICmpPred::Ne);
    }
    // 3. Range check against constant.
    if let Some((bits, w)) = const_int_of(func, rhs)
        && let Some(&vr) = range_map.get(&lhs)
        && let Some(res) = eval_range_icmp_const(vr, pred, bits, u32::from(w))
    {
        return Some(res);
    }
    if let Some((bits, w)) = const_int_of(func, lhs)
        && let Some(&vr) = range_map.get(&rhs)
        && let Some(res) = eval_range_icmp_const(vr, swap_pred(pred), bits, u32::from(w))
    {
        return Some(res);
    }
    None
}

/// Prunes guaranteed null-pointer dereferences (UB for non-volatile `Load`/`Store`):
/// 1. `Load(null)` / `Store(null, _)` -> truncates the block at that instruction to `Unreachable`.
/// 2. `Load(Select(cond, null, p))` / `Store(Select(cond, null, p), _)` (and symmetric) ->
///    rewrites the pointer operand to `p` and propagates `cond == false/true` across the
///    enclosing pure region of the same block (folding adjacent `Select(cond, cur, cur + 1)`
///    guards such as `core::str::validations::next_code_point`) and dominated successor blocks.
/// 3. `Load(Phi(..., pred: null, ...))` / `Store(Phi(...), _)` (with no prior exiting/trapping
///    or side-effecting op in `bb`) -> prunes the `pred -> bb` edge (`Branch` -> `Jump` +
///    `harvest_assume_branch`, or `Jump` -> `Unreachable`).
pub(super) fn prune_null_deref_ub(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let mut changed = false;
    let num_blocks = func.blocks.len();
    let mut insts: Vec<InstId> = Vec::new();

    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].first_inst.is_invalid() {
            continue;
        }
        // Fast cursor walk with zero heap allocations on blocks with no null-deref hit.
        let mut saw_effect_before = false;
        let mut pure_region_start = 0usize;
        let mut idx = 0usize;
        let mut cur = func.blocks[bi].first_inst;
        let mut hit_direct_null = false;
        let mut hit_select = false;
        while cur.is_valid() {
            let iid = cur;
            cur = func.inst_links[iid.index()].next;
            let inst = func.insts[iid.index()];
            let is_nonvol_deref = matches!(inst.op, Opcode::Load | Opcode::Store)
                && !inst.flags.contains(InstFlags::VOLATILE);
            if is_nonvol_deref
                && let Some(&raw_ptr) = func.inst_raw_operands(&inst).first()
            {
                let ptr = ValueId::new(raw_ptr);
                if is_const_zero_ptr_or_int(func, ptr) {
                    hit_direct_null = true;
                    break;
                }
                if match_null_select_ptr(func, ptr).is_some() {
                    hit_select = true;
                    break;
                }
                if !saw_effect_before
                    && let Some(meta) = func.value_meta(ptr)
                    && !meta.flags.contains(ValueFlags::IS_PARAM)
                    && (meta.def as usize) < func.insts.len()
                    && func.inst_links[meta.def as usize].block == bb
                    && func.insts[meta.def as usize].op == Opcode::Phi
                {
                    let phi_inst = func.insts[meta.def as usize];
                    let mut null_preds: Vec<BlockId> = Vec::new();
                    func.for_each_phi_incoming(&phi_inst, |pred, inc_v| {
                        if pred != bb
                            && is_const_zero_ptr_or_int(func, inc_v)
                            && !null_preds.contains(&pred)
                        {
                            null_preds.push(pred);
                        }
                    });
                    if !null_preds.is_empty() {
                        let mut pruned_any_edge = false;
                        for pred in null_preds {
                            if prune_null_phi_edge(func, pred, bb, dirty_bw) {
                                pruned_any_edge = true;
                            }
                        }
                        if pruned_any_edge {
                            return true;
                        }
                    }
                }
            }
            if op_may_exit_or_trap_in_block(inst.op)
                || inst.flags.contains(InstFlags::VOLATILE)
                || matches!(
                    inst.op,
                    Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                )
            {
                saw_effect_before = true;
                pure_region_start = idx + 1;
            }
            idx += 1;
        }
        if !hit_direct_null && !hit_select {
            continue;
        }
        insts.clear();
        insts.extend(func.block_insts(bb));
        if hit_direct_null {
            truncate_block_to_unreachable(func, bb, &insts[idx..], dirty_bw);
            return true;
        }
        // Resume from `idx` with the full block snapshot so select-fold + any later hits
        // in `bb` preserve exact original order and `pure_region_start`.
        for k in idx..insts.len() {
            let iid = insts[k];
            let inst = func.insts[iid.index()];
            let is_nonvol_deref = matches!(inst.op, Opcode::Load | Opcode::Store)
                && !inst.flags.contains(InstFlags::VOLATILE);
            if is_nonvol_deref
                && let Some(&raw_ptr) = func.inst_raw_operands(&inst).first()
            {
                let ptr = ValueId::new(raw_ptr);
                if is_const_zero_ptr_or_int(func, ptr) {
                    truncate_block_to_unreachable(func, bb, &insts[k..], dirty_bw);
                    return true;
                }
                if let Some((cond, keep_ptr, assumed_truth)) = match_null_select_ptr(func, ptr) {
                    let op_pos = func.insts[iid.index()].ops_start as usize;
                    func.operand_pool[op_pos] = keep_ptr.raw();
                    changed = true;
                    fold_same_block_selects_and_cmps(
                        func, bb, &insts, pure_region_start, k, cond, assumed_truth,
                    );
                    propagate_fact_to_dominated_subtree(func, bb, cond, assumed_truth);
                    continue;
                }
                if !saw_effect_before
                    && let Some(meta) = func.value_meta(ptr)
                    && !meta.flags.contains(ValueFlags::IS_PARAM)
                    && (meta.def as usize) < func.insts.len()
                    && func.inst_links[meta.def as usize].block == bb
                    && func.insts[meta.def as usize].op == Opcode::Phi
                {
                    let phi_inst = func.insts[meta.def as usize];
                    let mut null_preds: Vec<BlockId> = Vec::new();
                    func.for_each_phi_incoming(&phi_inst, |pred, inc_v| {
                        if pred != bb
                            && is_const_zero_ptr_or_int(func, inc_v)
                            && !null_preds.contains(&pred)
                        {
                            null_preds.push(pred);
                        }
                    });
                    if !null_preds.is_empty() {
                        let mut pruned_any_edge = false;
                        for pred in null_preds {
                            if prune_null_phi_edge(func, pred, bb, dirty_bw) {
                                pruned_any_edge = true;
                            }
                        }
                        if pruned_any_edge {
                            return true;
                        }
                    }
                }
            }
            if op_may_exit_or_trap_in_block(inst.op)
                || inst.flags.contains(InstFlags::VOLATILE)
                || matches!(
                    inst.op,
                    Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                )
            {
                saw_effect_before = true;
                pure_region_start = k + 1;
            }
        }
    }

    changed
}

fn match_null_select_ptr(func: &Function, ptr: ValueId) -> Option<(ValueId, ValueId, bool)> {
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let tv = ValueId::new(ops[1]);
    let fv = ValueId::new(ops[2]);
    let t_null = is_const_zero_ptr_or_int(func, tv);
    let f_null = is_const_zero_ptr_or_int(func, fv);
    if t_null && !f_null {
        Some((cond, fv, false))
    } else if f_null && !t_null {
        Some((cond, tv, true))
    } else {
        None
    }
}

fn truncate_block_to_unreachable(
    func: &mut Function,
    bb: BlockId,
    tail: &[InstId],
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    let last = func.blocks[bb.index()].last_inst;
    let mut old_succs: Vec<BlockId> = Vec::new();
    if last.is_valid() {
        let term = func.insts[last.index()];
        for s in func.terminator_succs(&term) {
            if !old_succs.contains(&s) {
                old_succs.push(s);
            }
        }
    }
    // Drop metadata for discarded definitions along with the block suffix.
    crate::passes::util::batch_unlink_insts_clean(func, tail);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    dirty_bw.insert(bb);
    for s in old_succs {
        remove_phi_incoming(func, s, bb);
    }
}

fn cond_matches_assumed(func: &Function, c: ValueId, assumed_cond: ValueId, truth: bool) -> Option<bool> {
    if c == assumed_cond {
        return Some(truth);
    }
    let meta = func.value_meta(c)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Not && ops.first().copied() == Some(assumed_cond.raw()) {
        return Some(!truth);
    }
    if inst.op == Opcode::Xor && ops.len() >= 2 {
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if a == assumed_cond && const_int_of(func, b).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
            return Some(!truth);
        }
        if b == assumed_cond && const_int_of(func, a).is_some_and(|(k, w)| w == 1 && (k & 1) == 1) {
            return Some(!truth);
        }
    }
    None
}

fn fold_same_block_selects_and_cmps(
    func: &mut Function,
    bb: BlockId,
    insts: &[InstId],
    pure_region_start: usize,
    deref_idx: usize,
    cond: ValueId,
    assumed_truth: bool,
) {
    let mut facts = AssumeFacts {
        bools: Vec::new(),
        ranges: Vec::new(),
        nonnull_ptrs: Vec::new(),
        cmps: Vec::new(),
    };
    collect_facts(func, cond, assumed_truth, &mut facts, 0);
    let mut range_map: FxHashMap<ValueId, ValueRange> = FxHashMap::default();
    for &(v, vr) in &facts.ranges {
        range_map
            .entry(v)
            .and_modify(|cur| {
                cur.lo = cur.lo.max(vr.lo);
                cur.hi = cur.hi.min(vr.hi);
            })
            .or_insert(vr);
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &iid in &insts[pure_region_start..] {
        if func.inst_links[iid.index()].block != bb {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Select && inst.result.is_valid() {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 3 {
                let sc = ValueId::new(ops[0]);
                let tv = ValueId::new(ops[1]);
                let fv = ValueId::new(ops[2]);
                if let Some(sel_truth) = cond_matches_assumed(func, sc, cond, assumed_truth) {
                    let repl = if sel_truth { tv } else { fv };
                    if repl != inst.result {
                        replacements.insert(inst.result, repl);
                    }
                }
            }
        }
    }
    if !replacements.is_empty() {
        crate::passes::util::batch_replace_uses(func, &replacements);
    }

    // Fold implied `ICmp`s strictly after `deref_idx` in `bb`.
    for &iid in &insts[(deref_idx + 1)..] {
        if func.inst_links[iid.index()].block != bb {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::ICmp || inst.result.is_invalid() {
            continue;
        }
        if func.value_type(inst.result) != Some(TypeId::I1) {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(inst.aux) else {
            continue;
        };
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        if let Some(val) = eval_implied_icmp(
            func,
            pred,
            ValueId::new(ops[0]),
            ValueId::new(ops[1]),
            &facts,
            &range_map,
        ) {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(u128::from(val)));
            func.insts[iid.index()] = Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: inst.result,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            };
        }
    }

    // Fold `bb`'s own `Branch(cond, t, e)` if it uses an assumed boolean.
    let last = func.blocks[bb.index()].last_inst;
    if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
        let start = func.insts[last.index()].ops_start as usize;
        if func.insts[last.index()].ops_len >= 1 {
            let cv = ValueId::new(func.operand_pool[start]);
            if let Some(b) = facts.bools.iter().find_map(|&(v, truth)| (v == cv).then_some(truth)) {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(ConstData::Int(u128::from(b)));
                let vid = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
                let ciid = func.insert_inst_before(
                    last,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        result: vid,
                        ops_start: cidx,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                func.values[vid.index()].def = ciid.raw();
                func.operand_pool[start] = vid.raw();
            }
        }
    }
}

fn propagate_fact_to_dominated_subtree(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    assumed_truth: bool,
) {
    if func.blocks.len() > 2048 || func.blocks.len() < 2 {
        return;
    }
    let mut facts = AssumeFacts {
        bools: Vec::new(),
        ranges: Vec::new(),
        nonnull_ptrs: Vec::new(),
        cmps: Vec::new(),
    };
    collect_facts(func, cond, assumed_truth, &mut facts, 0);
    if facts.bools.is_empty()
        && facts.ranges.is_empty()
        && facts.nonnull_ptrs.is_empty()
        && facts.cmps.is_empty()
    {
        return;
    }
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let dom_blocks: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&b| b != bb && dom.dominates(bb, b))
        .collect();
    if dom_blocks.is_empty() {
        return;
    }
    let mut range_map: FxHashMap<ValueId, ValueRange> = FxHashMap::default();
    for &(v, vr) in &facts.ranges {
        range_map
            .entry(v)
            .and_modify(|cur| {
                cur.lo = cur.lo.max(vr.lo);
                cur.hi = cur.hi.min(vr.hi);
            })
            .or_insert(vr);
    }
    for &dbb in &dom_blocks {
        let insts: Vec<InstId> = func.block_insts(dbb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || inst.result.is_invalid() {
                continue;
            }
            if func.value_type(inst.result) != Some(TypeId::I1) {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            if let Some(val) = eval_implied_icmp(
                func,
                pred,
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                &facts,
                &range_map,
            ) {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(ConstData::Int(u128::from(val)));
                func.insts[iid.index()] = Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: inst.result,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                };
            }
        }
    }
    if !facts.bools.is_empty() {
        let mut bool_map: FxHashMap<ValueId, bool> = FxHashMap::default();
        for &(v, b) in &facts.bools {
            bool_map.entry(v).or_insert(b);
        }
        let mut const_cache: [Option<ValueId>; 2] = [None; 2];
        let mut get_const = |func: &mut Function, b: bool| -> ValueId {
            let slot = usize::from(b);
            if let Some(v) = const_cache[slot] {
                return v;
            }
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(u128::from(b)));
            let vid = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
            let last = func.blocks[bb.index()].last_inst;
            let ciid = func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: vid,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            func.values[vid.index()].def = ciid.raw();
            const_cache[slot] = Some(vid);
            vid
        };
        for &dbb in &dom_blocks {
            let insts: Vec<InstId> = func.block_insts(dbb).collect();
            for iid in insts {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Branch | Opcode::Select if inst.ops_len >= 1 => {
                        let start = inst.ops_start as usize;
                        let cv = ValueId::new(func.operand_pool[start]);
                        if let Some(&b) = bool_map.get(&cv) {
                            let repl = get_const(func, b);
                            func.operand_pool[start] = repl.raw();
                        }
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor => {
                        let start = inst.ops_start as usize;
                        let len = (inst.ops_len as usize).min(2);
                        for k in 0..len {
                            let ov = ValueId::new(func.operand_pool[start + k]);
                            if let Some(&b) = bool_map.get(&ov) {
                                let repl = get_const(func, b);
                                func.operand_pool[start + k] = repl.raw();
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn prune_null_phi_edge(
    func: &mut Function,
    pred: BlockId,
    bb: BlockId,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let last = func.blocks[pred.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Branch => {
            let ops = func.inst_raw_operands(&term);
            if ops.len() < 3 {
                return false;
            }
            let cond = ValueId::new(ops[0]);
            let t = BlockId::new(ops[1]);
            let e = BlockId::new(ops[2]);
            if t == bb && e != bb {
                harvest_assume_branch(func, pred, cond, e, false);
                let (ns, nl) = func.push_operands(&[e.raw()]);
                func.insts[last.index()] = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: ns,
                    ops_len: nl,
                    aux: 0,
                };
                dirty_bw.insert(pred);
                remove_phi_incoming(func, bb, pred);
                true
            } else if e == bb && t != bb {
                harvest_assume_branch(func, pred, cond, t, true);
                let (ns, nl) = func.push_operands(&[t.raw()]);
                func.insts[last.index()] = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: ns,
                    ops_len: nl,
                    aux: 0,
                };
                dirty_bw.insert(pred);
                remove_phi_incoming(func, bb, pred);
                true
            } else {
                false
            }
        }
        Opcode::Jump => {
            let ops = func.inst_raw_operands(&term);
            if ops.first().copied() != Some(bb.raw()) {
                return false;
            }
            func.insts[last.index()] = Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            };
            dirty_bw.insert(pred);
            remove_phi_incoming(func, bb, pred);
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, ValueFlags, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn harvests_assume_branch_range_nonnull_and_preserves_sibling_path() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // fn f(flag: i1, x: i64, len: i64, p: ptr) -> i64
        // if flag { assume(x < len && p != null); return if x < len && p != null { 1 } else { 2 }; }
        // else { return if x < len { 3 } else { 4 }; }
        let f_id = mb.declare_function(
            "assume_path_sensitive",
            vec![TypeId::I1, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (flag, x, len, p) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let b_entry = b.create_block();
            let b_then = b.create_block();
            let b_unreach = b.create_block();
            let b_cont = b.create_block();
            let b_ok = b.create_block();
            let b_bad = b.create_block();
            let b_else = b.create_block();
            let b_e1 = b.create_block();
            let b_e2 = b.create_block();

            b.switch_to_block(b_entry);
            b.branch(flag, b_then, b_else);

            b.switch_to_block(b_then);
            let c_lt = b.icmp(ICmpPred::Ult, x, len);
            let nullp = b.const_zero(TypeId::PTR);
            let c_nn = b.icmp(ICmpPred::Ne, p, nullp);
            let c_both = b.binop(Opcode::And, InstFlags::NONE, c_lt, c_nn);
            b.branch(c_both, b_cont, b_unreach);

            b.switch_to_block(b_unreach);
            b.unreachable();

            b.switch_to_block(b_cont);
            // Redundant recomputed bounds & null checks inside dominated path -> MUST fold to 1!
            let chk_lt = b.icmp(ICmpPred::Ult, x, len);
            let chk_nn = b.icmp(ICmpPred::Ne, p, nullp);
            let chk_both = b.binop(Opcode::And, InstFlags::NONE, chk_lt, chk_nn);
            b.branch(chk_both, b_ok, b_bad);

            b.switch_to_block(b_ok);
            let c1 = b.const_int(TypeId::I64, 1);
            b.ret(&[c1]);
            b.switch_to_block(b_bad);
            let c2 = b.const_int(TypeId::I64, 2);
            b.ret(&[c2]);

            // Sibling `else` path: MUST NOT be polluted by the `then`-only assume!
            b.switch_to_block(b_else);
            let e_lt = b.icmp(ICmpPred::Ult, x, len);
            b.branch(e_lt, b_e1, b_e2);
            b.switch_to_block(b_e1);
            let c3 = b.const_int(TypeId::I64, 3);
            b.ret(&[c3]);
            b.switch_to_block(b_e2);
            let c4 = b.const_int(TypeId::I64, 4);
            b.ret(&[c4]);
            b.finish();
        }

        // Also test entry-block assume(x <= 100 && p != null) -> stamps global value_ranges + NON_NULL.
        let g_id = mb.declare_function(
            "assume_entry_global",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(g_id);
            let (x, p) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            let b1 = b.create_block();
            let bu = b.create_block();
            b.switch_to_block(b0);
            let c100 = b.const_int(TypeId::I64, 100);
            let c_le = b.icmp(ICmpPred::Ule, x, c100);
            let nullp = b.const_zero(TypeId::PTR);
            let c_nn = b.icmp(ICmpPred::Ne, p, nullp);
            let cond = b.binop(Opcode::And, InstFlags::NONE, c_le, c_nn);
            b.branch(cond, b1, bu);
            b.switch_to_block(bu);
            b.unreachable();
            b.switch_to_block(b1);
            b.ret(&[x]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let before = m.clone();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // `g_id` entry assume must stamp `x in [0, 100]` and `p: NON_NULL`.
        let gf = m.defined_func(g_id).unwrap();
        assert_eq!(gf.value_range(gf.params[0]), Some(wz_ir::ValueRange::new(0, 100)));
        assert!(gf.values[gf.params[1].index()].flags.contains(ValueFlags::NON_NULL));

        // `f_id` must NOT stamp `p: NON_NULL` globally (since assume is conditional),
        // must preserve exact semantics on the `else` branch (even when `x >= len`),
        // and must eliminate `c2` (the dead `b_bad` branch) on the `then` path!
        let ff = m.defined_func(f_id).unwrap();
        assert!(!ff.values[ff.params[3].index()].flags.contains(ValueFlags::NON_NULL));
        let has_const_2 = (0..ff.blocks.len()).any(|bi| {
            ff.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                let inst = ff.insts[iid.index()];
                inst.op == Opcode::ConstInt
                    && ff.aux_consts.get(inst.ops_start as usize) == Some(&wz_ir::ConstData::Int(2))
            })
        });
        assert!(!has_const_2, "dominated redundant bounds+null check must fold away");

        for (flag, x, len) in [(false, 10, 5), (false, 2, 5), (true, 2, 5)] {
            crate::fuzz::diff_check_module(
                &before,
                &m,
                f_id,
                &[
                    wz_ir::InterpValue::bool_val(flag),
                    wz_ir::InterpValue::i64(x),
                    wz_ir::InterpValue::i64(len),
                    wz_ir::InterpValue::Ptr(wz_ir::Pointer {
                        alloc: Some(wz_ir::AllocId(1)),
                        offset: 0,
                    }),
                ],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn null_deref_select_eliminates_next_code_point_guards() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Models `core::str::validations::next_code_point()`:
        //   eq = ICmp::Eq(cur, end)
        //   ptr_sel = Select(eq, null, cur)
        //   next_cur = Select(eq, cur, PtrOffset(cur, 1))
        //   byte = Load(ptr_sel)   // unconditional non-volatile load -> proves `eq == false`!
        //   return (byte, next_cur)
        let f_id = mb.declare_function(
            "next_code_point_guard",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (cur, end) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let eq = b.icmp(ICmpPred::Eq, cur, end);
            let nullp = b.const_zero(TypeId::PTR);
            let one = b.const_int(TypeId::I64, 1);
            let cur_p1 = b.ptr_offset(cur, one);
            let ptr_sel = b.select(eq, nullp, cur);
            let next_cur = b.select(eq, cur, cur_p1);
            let byte = b.load(ptr_sel, TypeId::I8, 1);
            let b64 = b.cast(Opcode::ZExt, byte, TypeId::I64);
            let next_b = b.load(next_cur, TypeId::I8, 1);
            let nb64 = b.cast(Opcode::ZExt, next_b, TypeId::I64);
            let sum = b.add(b64, nb64);
            b.ret(&[sum]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let selects: usize = f
            .block_insts(wz_ir::BlockId::new(0))
            .filter(|&i| f.insts[i.index()].op == Opcode::Select)
            .count();
        assert_eq!(
            selects, 0,
            "unconditional Load(Select(eq, null, cur)) must fold BOTH Selects away"
        );
    }

    #[test]
    fn null_deref_phi_prunes_null_edge_and_direct_truncates() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // `if flag { p = null; goto join } else { p = arg; goto join }`
        // `join: v = Load(p); return v`
        // -> must prune `then -> join` edge, fold branch to `Jump(else)`, and eliminate `flag`!
        let f_id = mb.declare_function(
            "null_phi_deref",
            vec![TypeId::I1, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (flag, arg) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            let b_null = b.create_block();
            let b_ok = b.create_block();
            let b_join = b.create_block();
            b.switch_to_block(b0);
            b.branch(flag, b_null, b_ok);
            b.switch_to_block(b_null);
            let nullp = b.const_zero(TypeId::PTR);
            b.jump(b_join);
            b.switch_to_block(b_ok);
            b.jump(b_join);
            b.switch_to_block(b_join);
            let (_, p) = b.phi(TypeId::PTR, &[(b_null, nullp), (b_ok, arg)]);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }
        // Also test direct `Load(ConstZero)` in a branch arm truncates that arm to `Unreachable`
        // so the enclosing branch folds away.
        let g_id = mb.declare_function(
            "direct_null_deref",
            vec![TypeId::I1, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(g_id);
            let (flag, arg) = (b.param(0), b.param(1));
            let b0 = b.create_block();
            let b_bad = b.create_block();
            let b_good = b.create_block();
            b.switch_to_block(b0);
            b.branch(flag, b_bad, b_good);
            b.switch_to_block(b_bad);
            let nullp = b.const_zero(TypeId::PTR);
            let v = b.load(nullp, TypeId::I64, 8);
            b.func_mut().set_value_range(v, wz_ir::ValueRange { lo: 1, hi: 10 });
            b.ret(&[v]);
            b.switch_to_block(b_good);
            let v2 = b.load(arg, TypeId::I64, 8);
            b.ret(&[v2]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        assert_eq!(m.defined_func(f_id).unwrap().blocks.len(), 1);
        assert_eq!(m.defined_func(g_id).unwrap().blocks.len(), 1);
    }
}
