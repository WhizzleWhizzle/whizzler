//! Conditional bit-RMW triangle if-conversion (`if cond { *p <op>= delta; }` → branchless).
//!
//! Converts a triangle `A -> {B, M}` (or `{M, B}`) where `B` executes a single non-volatile
//! integer load-modify-store (`Or`, `Xor`, or `And`) on a pointer `p` into a branchless RMW:
//! ```text
//! masked = select(cond, delta, identity)   // identity = 0 for Or/Xor, !0 for And
//! *p = (*p) <op> masked
//! ```
//!
//! Soundness is enforced strictly before any rewrite:
//! 1. **No data race**: `p` must derive from a local private allocation created in this function
//!    (`AddrOfSlot` or a direct allocator call such as `__rust_alloc` / `__rust_alloc_zeroed` /
//!    `malloc` / `calloc`) whose address never escapes in any block that can reach `A` (so no
//!    other thread can observe the allocation during `A`).
//! 2. **No out-of-bounds or null trap**: `p` must be provably in-bounds of that allocation and
//!    non-null **strictly at `A`** (independent of `A`'s branch condition!), either via constant
//!    stack-slot bounds or via `range_prove::prove_ult_queries` + overflow-free byte scaling +
//!    dominating non-null check.
//! 3. **Exact CFG/Phi semantics**: `B` has single predecessor `A`, defines no values escaping
//!    `B`, and any `Phi` in `M` receives identical values from `A` and `B`.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallTarget, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use super::{
    hoist_inst_before, insert_select_before, is_safe_to_speculate, replace_block_with_unreachable,
    rewrite_to_jump,
};
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, mask_bits, remove_phi_incoming,
    rename_phi_pred, sign_extend_bits,
};

const MAX_BODY_INSTS: usize = 14;

/// Unwraps `Xor(cond, 1)` boolean negation chains.
fn unwrap_bool_neg(func: &Function, mut v: ValueId) -> (ValueId, bool) {
    let mut inv = false;
    for _ in 0..4 {
        let Some((_, inst)) = def_inst(func, v) else {
            break;
        };
        if inst.op == Opcode::Xor {
            let ops = func.inst_raw_operands(inst);
            if ops.len() >= 2 {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b) == Some((1, 1)) {
                    v = a;
                    inv = !inv;
                    continue;
                }
                if const_int_of(func, a) == Some((1, 1)) {
                    v = b;
                    inv = !inv;
                    continue;
                }
            }
        }
        break;
    }
    (v, inv)
}

#[inline]
fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

#[inline]
fn def_inst(func: &Function, v: ValueId) -> Option<(InstId, &Inst)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    func.insts.get(iid.index()).map(|inst| (iid, inst))
}

fn is_allocator_name(name: &str) -> bool {
    let bare = name.strip_prefix('_').unwrap_or(name);
    matches!(
        bare,
        "malloc" | "calloc" | "aligned_alloc" | "__rust_alloc" | "__rust_alloc_zeroed"
    ) || name.contains("__rust_alloc_zeroed")
        || name.contains("19___rust_alloc_zeroed")
        || name.contains("12___rust_alloc")
        || name.ends_with("__rust_alloc")
}

/// Extracts `(alloc_bytes, is_calloc_zeroed)` from a direct allocator call.
fn allocator_call_bytes(func: &Function, module: &Module, inst: &Inst) -> Option<ValueId> {
    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || !inst.result.is_valid() {
        return None;
    }
    let cd = func.aux_calls.get(inst.aux as usize)?;
    let CallTarget::Direct(fid) = cd.target else {
        return None;
    };
    let name = module.func_name(fid)?;
    if !is_allocator_name(name) {
        return None;
    }
    let raw_ops = func.inst_raw_operands(inst);
    let args = match inst.op {
        Opcode::Call => raw_ops,
        Opcode::Invoke => raw_ops.get(2..)?,
        _ => return None,
    };
    // `__rust_alloc(size, align)`, `__rust_alloc_zeroed(size, align)`, `malloc(size)`.
    // Reject `calloc(nmemb, size)` unless `nmemb == 1` to avoid overflow ambiguity.
    let bare = name.strip_prefix('_').unwrap_or(name);
    if bare == "calloc" {
        if args.len() < 2 {
            return None;
        }
        let n = ValueId::new(args[0]);
        let sz = ValueId::new(args[1]);
        if const_int_of(func, n).is_some_and(|(c, _)| c == 1) {
            return Some(sz);
        }
        if const_int_of(func, sz).is_some_and(|(c, _)| c == 1) {
            return Some(n);
        }
        return None;
    }
    if bare == "aligned_alloc" {
        return args.get(1).copied().map(ValueId::new);
    }
    args.first().copied().map(ValueId::new)
}

fn is_const_dangling_ptr(func: &Function, mut v: ValueId) -> bool {
    for _ in 0..4 {
        let Some((_, inst)) = def_inst(func, v) else {
            return false;
        };
        match inst.op {
            Opcode::Bitcast => {
                let Some(&raw) = func.inst_raw_operands(inst).first() else {
                    return false;
                };
                v = ValueId::new(raw);
            }
            Opcode::ConstInt | Opcode::ConstZero => return true,
            Opcode::IntToPtr => {
                return func
                    .inst_raw_operands(inst)
                    .first()
                    .is_some_and(|&raw| const_int_of(func, ValueId::new(raw)).is_some());
            }
            _ => return false,
        }
    }
    false
}

/// Checks if the outgoing branch edge `pred -> dest` directly guarantees `v != 0`.
fn edge_guarantees_non_zero(func: &Function, pred: BlockId, dest: BlockId, v: ValueId) -> bool {
    let last = func.blocks[pred.index()].last_inst;
    if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
        return false;
    }
    let tops = func.inst_raw_operands(&func.insts[last.index()]);
    if tops.len() < 3 {
        return false;
    }
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    let on_true = dest == t_bb && dest != f_bb;
    let on_false = dest == f_bb && dest != t_bb;
    if !(on_true || on_false) {
        return false;
    }
    let (raw_cond, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
    let eff_true = on_true ^ inv;
    let Some((_, cinst)) = def_inst(func, raw_cond) else {
        return false;
    };
    if cinst.op != Opcode::ICmp {
        return false;
    }
    let Some(pred_op) = ICmpPred::from_u16(cinst.aux) else {
        return false;
    };
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let matches_v_zero = |lhs: ValueId, rhs: ValueId| -> bool {
        let lhs_matches = lhs == v
            || def_inst(func, lhs).is_some_and(|(_, d)| {
                matches!(d.op, Opcode::PtrToInt | Opcode::Bitcast)
                    && func.inst_raw_operands(d).first() == Some(&v.raw())
            });
        let rhs_zero = const_int_of(func, rhs).is_some_and(|(c, _)| c == 0)
            || def_inst(func, rhs).is_some_and(|(_, d)| d.op == Opcode::ConstZero);
        lhs_matches && rhs_zero
    };
    if matches_v_zero(a, b) || matches_v_zero(b, a) {
        match pred_op {
            ICmpPred::Ne => eff_true,
            ICmpPred::Eq => !eff_true,
            _ => false,
        }
    } else {
        false
    }
}

/// Checks if a dominating non-critical branch guarantees `v != 0` (pointer or integer) at `bb`.
fn has_dom_non_zero_guard(func: &Function, cfg: &CfgInfo, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    if func.value_meta(v).is_some_and(|m| m.ty == TypeId::PTR && m.flags.contains(ValueFlags::NON_NULL)) {
        return true;
    }
    let mut cur = bb;
    for _ in 0..32 {
        let Some(parent) = dom.idom(cur) else {
            break;
        };
        if cfg.preds(cur) == [parent] && edge_guarantees_non_zero(func, parent, cur, v) {
            return true;
        }
        cur = parent;
    }
    false
}

/// Checks that `words * (1 << shift)` cannot overflow `u64` at `a`.
fn shift_scale_no_overflow(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    scale_inst: &Inst,
    words: ValueId,
    shift: u32,
    a: BlockId,
) -> bool {
    if shift == 0 || scale_inst.flags.contains(InstFlags::NUW) {
        return true;
    }
    let mo_val = (scale_inst.op == Opcode::MulOverflow && !scale_inst.flags.contains(InstFlags::SIGNED))
        .then_some(scale_inst.result);
    let high_mask = !((1u128 << (64 - shift)) - 1) & u128::from(u64::MAX);
    let max_exclusive = 1u128 << (64 - shift);
    let mut cur = a;
    for _ in 0..32 {
        let Some(parent) = dom.idom(cur) else {
            break;
        };
        if cfg.preds(cur) == [parent] {
            let last = func.blocks[parent.index()].last_inst;
            if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
                let tops = func.inst_raw_operands(&func.insts[last.index()]);
                if tops.len() >= 3 {
                    let t_bb = BlockId::new(tops[1]);
                    let f_bb = BlockId::new(tops[2]);
                    let on_true = cur == t_bb && cur != f_bb;
                    let on_false = cur == f_bb && cur != t_bb;
                    if on_true || on_false {
                        let (cond, inv) = unwrap_bool_neg(func, ValueId::new(tops[0]));
                        let eff_true = on_true ^ inv;
                        if let Some(mov) = mo_val
                            && !eff_true
                            && let Some((_, cinst)) = def_inst(func, cond)
                            && cinst.op == Opcode::ExtractResult
                            && cinst.aux == 1
                            && func.inst_raw_operands(cinst).first() == Some(&mov.raw())
                        {
                            return true;
                        }
                        if let Some((_, cinst)) = def_inst(func, cond)
                            && cinst.op == Opcode::ICmp
                            && let Some(raw_pred) = ICmpPred::from_u16(cinst.aux)
                        {
                            let eff_pred = if eff_true {
                                raw_pred
                            } else {
                                invert_pred(raw_pred)
                            };
                            let cops = func.inst_raw_operands(cinst);
                            if cops.len() >= 2 {
                                let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                // Check `(words & mask) == 0` where `mask` covers all top `shift` bits.
                                if eff_pred == ICmpPred::Eq {
                                    for (x, z) in [(lhs, rhs), (rhs, lhs)] {
                                        if const_int_of(func, z).is_some_and(|(c, _)| c == 0)
                                            && let Some((_, xinst)) = def_inst(func, x)
                                            && xinst.op == Opcode::And
                                        {
                                            let xops = func.inst_raw_operands(xinst);
                                            if xops.len() >= 2 {
                                                let (xa, xb) = (
                                                    ValueId::new(xops[0]),
                                                    ValueId::new(xops[1]),
                                                );
                                                if (xa == words
                                                    && const_int_of(func, xb).is_some_and(|(m, _)| {
                                                        (m & high_mask) == high_mask
                                                    }))
                                                    || (xb == words
                                                        && const_int_of(func, xa).is_some_and(
                                                            |(m, _)| (m & high_mask) == high_mask,
                                                        ))
                                                {
                                                    return true;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Check `words <= C` / `words < C` or `words >> (64 - shift) == 0`.
                                if lhs == words
                                    && let Some((c, _)) = const_int_of(func, rhs)
                                    && ((eff_pred == ICmpPred::Ult && c <= max_exclusive)
                                        || (eff_pred == ICmpPred::Ule && c < max_exclusive))
                                {
                                    return true;
                                }
                                if rhs == words
                                    && let Some((c, _)) = const_int_of(func, lhs)
                                    && ((eff_pred == ICmpPred::Ugt && c <= max_exclusive)
                                        || (eff_pred == ICmpPred::Uge && c < max_exclusive))
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = parent;
    }
    false
}

/// Checks if every use of a `PtrToInt` result across the whole function is a null-check `ICmp`
/// against constant `0` (so the address cannot leak).
fn ptr_to_int_only_null_checks(func: &Function, pti_val: ValueId) -> bool {
    let mut saw_use = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            let mut uses_it = false;
            for_each_inst_value_use(func, inst, |v| {
                if v == pti_val {
                    uses_it = true;
                }
            });
            if !uses_it {
                continue;
            }
            saw_use = true;
            if inst.op != Opcode::ICmp {
                return false;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                return false;
            };
            if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                return false;
            }
            let ops = func.inst_raw_operands(inst);
            if ops.len() < 2 {
                return false;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if a == pti_val {
                b
            } else if b == pti_val {
                a
            } else {
                return false;
            };
            if !const_int_of(func, other).is_some_and(|(c, _)| c == 0) {
                return false;
            }
        }
    }
    saw_use
}

/// Verifies that no pointer derived from `roots` escapes in any block that can reach `a`
/// (including `a` and `b_bb`), guaranteeing thread-privacy at every execution of `a`.
fn alloc_is_private_at(
    func: &Function,
    cfg: &CfgInfo,
    a: BlockId,
    b_bb: BlockId,
    roots: &[ValueId],
) -> bool {
    let n_blocks = func.blocks.len();
    let mut can_reach = vec![false; n_blocks];
    let mut work = vec![a, b_bb];
    can_reach[a.index()] = true;
    can_reach[b_bb.index()] = true;
    while let Some(bb) = work.pop() {
        for &p in cfg.preds(bb) {
            if !can_reach[p.index()] {
                can_reach[p.index()] = true;
                work.push(p);
            }
        }
    }

    // Collect all derived pointer/address values from `roots` (fixed point, bounded by 6 passes).
    let mut derived: FxHashSet<ValueId> = roots.iter().copied().collect();
    for _ in 0..6 {
        let before = derived.len();
        for (bi, &reach) in can_reach.iter().enumerate() {
            if !reach {
                continue;
            }
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if !inst.result.is_valid() {
                    continue;
                }
                let ops = func.inst_raw_operands(inst);
                let derives = match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast | Opcode::PtrToInt | Opcode::IntToPtr => {
                        ops.first().is_some_and(|&r| derived.contains(&ValueId::new(r)))
                    }
                    Opcode::Phi => {
                        let mut any = false;
                        func.for_each_phi_incoming(inst, |_, v| {
                            if derived.contains(&v) {
                                any = true;
                            }
                        });
                        any
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        derived.contains(&ValueId::new(ops[1]))
                            || derived.contains(&ValueId::new(ops[2]))
                    }
                    _ => false,
                };
                if derives {
                    derived.insert(inst.result);
                }
            }
        }
        if derived.len() == before {
            break;
        }
    }

    // Inspect every use of any derived pointer inside `can_reach`.
    for (bi, &reach) in can_reach.iter().enumerate() {
        if !reach {
            continue;
        }
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            let mut uses_derived = false;
            for_each_inst_value_use(func, inst, |v| {
                if derived.contains(&v) {
                    uses_derived = true;
                }
            });
            if !uses_derived {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            let safe = match inst.op {
                Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
                Opcode::Store => {
                    !inst.flags.contains(InstFlags::VOLATILE)
                        && ops.get(1).is_none_or(|&val| !derived.contains(&ValueId::new(val)))
                }
                Opcode::Memset => {
                    !inst.flags.contains(InstFlags::VOLATILE)
                        && ops.get(1).is_none_or(|&v| !derived.contains(&ValueId::new(v)))
                        && ops.get(2).is_none_or(|&v| !derived.contains(&ValueId::new(v)))
                }
                Opcode::PtrOffset => {
                    ops.get(1).is_none_or(|&off| !derived.contains(&ValueId::new(off)))
                }
                Opcode::PtrToInt | Opcode::IntToPtr => {
                    // Safe because the result is tracked in `derived` and every downstream use is
                    // inspected; also allow external null-check-only PtrToInt if unused downstream.
                    inst.result.is_valid()
                        && (derived.contains(&inst.result)
                            || (inst.op == Opcode::PtrToInt
                                && ptr_to_int_only_null_checks(func, inst.result)))
                }
                Opcode::Bitcast | Opcode::ICmp | Opcode::Phi | Opcode::Select => true,
                _ => false,
            };
            if !safe {
                return false;
            }
        }
    }
    true
}

/// Decomposes `val` as `idx * elem_sz` (`elem_sz = 1 << shift`) -> `(idx, scale_inst)`.
fn match_scaled_elem(func: &Function, val: ValueId, shift: u32) -> Option<(ValueId, Option<InstId>)> {
    if shift == 0 {
        return Some((val, None));
    }
    let elem_sz = 1u128 << shift;
    let (iid, inst) = def_inst(func, val)?;
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::ExtractResult && inst.aux == 0 && !ops.is_empty() {
        let (mo_iid, mo_inst) = def_inst(func, ValueId::new(ops[0]))?;
        if mo_inst.op == Opcode::MulOverflow && !mo_inst.flags.contains(InstFlags::SIGNED) {
            let mops = func.inst_raw_operands(mo_inst);
            if mops.len() >= 2 {
                let (a, b) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| c == elem_sz) {
                    return Some((a, Some(mo_iid)));
                }
                if const_int_of(func, a).is_some_and(|(c, _)| c == elem_sz) {
                    return Some((b, Some(mo_iid)));
                }
            }
        }
        return None;
    }
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Shl if const_int_of(func, b).is_some_and(|(c, _)| c == u128::from(shift)) => {
            Some((a, Some(iid)))
        }
        Opcode::Mul if const_int_of(func, b).is_some_and(|(c, _)| c == elem_sz) => {
            Some((a, Some(iid)))
        }
        Opcode::Mul if const_int_of(func, a).is_some_and(|(c, _)| c == elem_sz) => {
            Some((b, Some(iid)))
        }
        _ => None,
    }
}

struct RmwCand {
    a: BlockId,
    a_last: InstId,
    cond: ValueId,
    b_bb: BlockId,
    b_jump: InstId,
    empty_bb: Option<(BlockId, InstId)>,
    m_bb: BlockId,
    b_on_true: bool,
    body: Vec<InstId>,
    rmw_iid: InstId,
    rmw_op: Opcode,
    rmw_ty: TypeId,
    old_val: ValueId,
    delta_val: ValueId,
    /// `Some((idx, words))` when heap bounds still need `prove_ult_queries(a, idx, words, 64)`.
    heap_ult_query: Option<(ValueId, ValueId)>,
}

/// Accepts pure speculatable instructions plus shifts with statically in-range shift amounts.
fn is_safe_rmw_body_pure(func: &Function, inst: &Inst) -> bool {
    if is_safe_to_speculate(func, inst) {
        return true;
    }
    if matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr)
        && inst.flags == InstFlags::NONE
        && inst.result.is_valid()
        && let Some(bits) = func.value_type(inst.result).and_then(|t| t.int_bits())
    {
        let ops = func.inst_raw_operands(inst);
        if ops.len() >= 2 {
            let amt = ValueId::new(ops[1]);
            if const_int_of(func, amt).is_some_and(|(c, _)| c < u128::from(bits)) {
                return true;
            }
            if let Some((_, ainst)) = def_inst(func, amt)
                && ainst.op == Opcode::And
                && func.inst_raw_operands(ainst).len() >= 2
            {
                let aops = func.inst_raw_operands(ainst);
                if const_int_of(func, ValueId::new(aops[0])).is_some_and(|(m, _)| m < u128::from(bits))
                    || const_int_of(func, ValueId::new(aops[1]))
                        .is_some_and(|(m, _)| m < u128::from(bits))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Converts conditional bit-RMW triangles (`if cond { *p <or|xor|and>= delta; }`) on private,
/// provably in-bounds local allocations into branchless `Select` + RMW.
pub(super) fn run(
    func: &mut Function,
    module: Option<&Module>,
    shared_cfg: &mut Option<CfgInfo>,
    ptr_bytes: u32,
    dirty_vr: &mut FxHashSet<ValueId>,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 3 {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut dom_cache: Option<DomTree> = None;
    let mut raw_cands: Vec<RmwCand> = Vec::new();
    let mut touched = vec![false; num_blocks];

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) || func.blocks[ai].cold {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if !a_last.is_valid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&a_term);
        if tops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        if t_bb == f_bb || t_bb == a || f_bb == a {
            continue;
        }
        if crate::passes::pgo_util::is_pgo_skewed_branch(func, a, t_bb, f_bb) {
            continue;
        }

        // Check triangle (`A -> {B, M}`) OR empty-arm diamond (`A -> {B, E}` with `E: jmp M`).
        let mut match_shape = None;
        for (b_bb, other_bb, b_on_true) in [(t_bb, f_bb, true), (f_bb, t_bb, false)] {
            if b_bb.index() == 0
                || other_bb.index() == 0
                || touched[b_bb.index()]
                || func.blocks[b_bb.index()].cold
                || cfg.preds(b_bb) != [a]
            {
                continue;
            }
            let b_last = func.blocks[b_bb.index()].last_inst;
            if !b_last.is_valid() || func.insts[b_last.index()].op != Opcode::Jump {
                continue;
            }
            let Some(&m_raw) = func.inst_raw_operands(&func.insts[b_last.index()]).first() else {
                continue;
            };
            let m_bb = BlockId::new(m_raw);
            if m_bb.index() == 0 || m_bb == a || m_bb == b_bb {
                continue;
            }
            if other_bb == m_bb {
                match_shape = Some((b_bb, b_last, None, m_bb, b_on_true));
                break;
            }
            // Empty-arm diamond: `other_bb` has single pred `a` and contains only `Jump(m_bb)`.
            if !touched[other_bb.index()]
                && !func.blocks[other_bb.index()].cold
                && cfg.preds(other_bb) == [a]
                && !cfg.preds(m_bb).contains(&a)
            {
                let e_first = func.blocks[other_bb.index()].first_inst;
                let e_last = func.blocks[other_bb.index()].last_inst;
                if e_first.is_valid()
                    && e_first == e_last
                    && func.insts[e_last.index()].op == Opcode::Jump
                    && func.inst_raw_operands(&func.insts[e_last.index()]).first() == Some(&m_bb.raw())
                {
                    match_shape = Some((b_bb, b_last, Some((other_bb, e_last)), m_bb, b_on_true));
                    break;
                }
            }
        }
        let Some((b_bb, b_jump, empty_bb, m_bb, b_on_true)) = match_shape else {
            continue;
        };

        // Check `M`'s Phis receive identical incoming values from the two arms (`A`/`E` and `B`).
        let other_pred_in_m = empty_bb.map_or(a, |(e, _)| e);
        let mut m_phis_ok = true;
        for piid in func.block_insts(m_bb) {
            let pinst = &func.insts[piid.index()];
            if pinst.op != Opcode::Phi {
                break;
            }
            let mut from_other = ValueId::INVALID;
            let mut from_b = ValueId::INVALID;
            func.for_each_phi_incoming(pinst, |p, v| {
                if p == other_pred_in_m {
                    from_other = v;
                } else if p == b_bb {
                    from_b = v;
                }
            });
            if !from_other.is_valid() || from_other != from_b {
                m_phis_ok = false;
                break;
            }
        }
        if !m_phis_ok {
            continue;
        }

        // Inspect `B`'s body: pure speculatable ops + 1 non-volatile Load + 1 Or/Xor/And + 1 Store.
        let insts: Vec<InstId> = func.block_insts(b_bb).collect();
        if insts.len() < 4 || insts.len() - 1 > MAX_BODY_INSTS {
            continue;
        }
        let body = &insts[..insts.len() - 1];
        let mut load_info: Option<(InstId, ValueId, ValueId, TypeId)> = None;
        let mut store_info: Option<(InstId, ValueId, ValueId)> = None;
        let mut rmw_info: Option<(InstId, Opcode, ValueId, ValueId, ValueId)> = None;
        let mut local_defs: FxHashSet<ValueId> = FxHashSet::default();
        let mut ok = true;

        for &iid in body {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
                ok = false;
                break;
            }
            if inst.result.is_valid() {
                local_defs.insert(inst.result);
            }
            match inst.op {
                Opcode::Load => {
                    if load_info.is_some()
                        || inst.flags.contains(InstFlags::VOLATILE)
                        || !inst.result.is_valid()
                    {
                        ok = false;
                        break;
                    }
                    let Some(ty) = func.value_type(inst.result) else {
                        ok = false;
                        break;
                    };
                    if !matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
                        ok = false;
                        break;
                    }
                    let Some(&raw_p) = func.inst_raw_operands(&inst).first() else {
                        ok = false;
                        break;
                    };
                    load_info = Some((iid, ValueId::new(raw_p), inst.result, ty));
                }
                Opcode::Store => {
                    if store_info.is_some() || inst.flags.contains(InstFlags::VOLATILE) {
                        ok = false;
                        break;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 {
                        ok = false;
                        break;
                    }
                    store_info = Some((iid, ValueId::new(ops[0]), ValueId::new(ops[1])));
                }
                op if matches!(op, Opcode::Or | Opcode::Xor | Opcode::And)
                    && inst.flags == InstFlags::NONE
                    && let Some((_, _, old_v, ty)) = load_info
                    && rmw_info.is_none()
                    && func.value_type(inst.result) == Some(ty) =>
                {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 {
                        let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                        if x == old_v && y != old_v {
                            rmw_info = Some((iid, op, old_v, y, inst.result));
                        } else if y == old_v && x != old_v {
                            rmw_info = Some((iid, op, old_v, x, inst.result));
                        }
                    }
                }
                _ => {
                    if !is_safe_rmw_body_pure(func, &inst) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        let (Some((load_iid, lp, old_val, rmw_ty)), Some((rmw_iid, rmw_op, _, delta_val, new_val)), Some((store_iid, sp, sval))) =
            (load_info, rmw_info, store_info)
        else {
            continue;
        };
        if lp != sp || sval != new_val {
            continue;
        }
        // Require Load before RMW before Store in program order.
        let pos_of = |target: InstId| body.iter().position(|&id| id == target);
        if !(pos_of(load_iid) < pos_of(rmw_iid) && pos_of(rmw_iid) < pos_of(store_iid)) {
            continue;
        }

        // Verify zero values defined in `B` escape outside `B` (and `old_val` is used only by RMW).
        let mut escapes = false;
        let mut old_uses = 0u32;
        for bi in 0..num_blocks {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                for_each_inst_value_use(func, inst, |v| {
                    if v == old_val {
                        old_uses += 1;
                    }
                    if bb != b_bb && local_defs.contains(&v) {
                        escapes = true;
                    }
                });
                if escapes {
                    break;
                }
            }
            if escapes {
                break;
            }
        }
        if escapes || old_uses != 1 {
            continue;
        }

        let Some(elem_sz) = rmw_ty.byte_size(ptr_bytes) else {
            continue;
        };
        if !elem_sz.is_power_of_two() || elem_sz > 8 {
            continue;
        }
        let shift = elem_sz.trailing_zeros();

        // Decompose `lp` into `(base, opt_byte_off)`.
        let (base, off_val) = if let Some((_, pinst)) = def_inst(func, lp)
            && pinst.op == Opcode::PtrOffset
            && func.inst_raw_operands(pinst).len() >= 2
        {
            let pops = func.inst_raw_operands(pinst);
            (ValueId::new(pops[0]), Some(ValueId::new(pops[1])))
        } else {
            (lp, None)
        };

        // Prove privacy & bounds strictly at `A`.
        let Some((_, binst)) = def_inst(func, base) else {
            continue;
        };
        let heap_ult_query = if binst.op == Opcode::AddrOfSlot {
            let Some(&sid) = func.inst_raw_operands(binst).first() else {
                continue;
            };
            let Some(slot) = func.slots.get(sid as usize) else {
                continue;
            };
            let off_s = match off_val {
                None => 0i128,
                Some(ov) => {
                    let Some((bits, w)) = const_int_of(func, ov) else {
                        continue;
                    };
                    sign_extend_bits(bits, w)
                }
            };
            if off_s < 0 || (off_s as u128) + u128::from(elem_sz) > u128::from(slot.size) {
                continue;
            }
            if !alloc_is_private_at(func, cfg, a, b_bb, &[base]) {
                continue;
            }
            None
        } else {
            let Some(m) = module else {
                continue;
            };
            // Match direct allocator call, `Phi(alloc_val, dangling)`, or Rust RawVec's
            // SROA-promoted `IntToPtr(Phi(PtrToInt(alloc_val), dangling_const))`.
            let (phi_val, unwrapped_binst) = if binst.op == Opcode::IntToPtr
                && let Some(&raw) = func.inst_raw_operands(binst).first()
                && let Some((_, pinst)) = def_inst(func, ValueId::new(raw))
                && pinst.op == Opcode::Phi
            {
                (ValueId::new(raw), pinst)
            } else {
                (base, binst)
            };
            let (alloc_val, alloc_bytes, roots, nz_checked) =
                if let Some(bytes) = allocator_call_bytes(func, m, binst) {
                    (base, bytes, vec![base], false)
                } else if unwrapped_binst.op == Opcode::Phi {
                    let pops = func.inst_raw_operands(unwrapped_binst);
                    if pops.len() != 4 {
                        continue;
                    }
                    let (p0, v0, p1, v1) = (
                        BlockId::new(pops[0]),
                        ValueId::new(pops[1]),
                        BlockId::new(pops[2]),
                        ValueId::new(pops[3]),
                    );
                    let mut found = None;
                    for (cand_p, cand_v, other_p, other_v) in [(p0, v0, p1, v1), (p1, v1, p0, v0)] {
                        let Some((_, raw_cinst)) = def_inst(func, cand_v) else {
                            continue;
                        };
                        let (av, cinst) = if matches!(raw_cinst.op, Opcode::PtrToInt | Opcode::Bitcast)
                            && let Some(&inner_raw) = func.inst_raw_operands(raw_cinst).first()
                            && let Some((_, inner_inst)) = def_inst(func, ValueId::new(inner_raw))
                        {
                            (ValueId::new(inner_raw), inner_inst)
                        } else {
                            (cand_v, raw_cinst)
                        };
                        if let Some(bytes) = allocator_call_bytes(func, m, cinst)
                            && is_const_dangling_ptr(func, other_v)
                        {
                            found = Some((cand_p, cand_v, av, bytes, other_p));
                            break;
                        }
                    }
                    let Some((cand_p, cand_v, av, bytes, dangling_bb)) = found else {
                        continue;
                    };
                    let phi_bb =
                        func.inst_links[func.value_meta(phi_val).unwrap().def as usize].block;
                    // Check `branch_bb` branches to `target_on_zero` iff `bytes == 0` / `words == 0`.
                    let edge_requires_zero = |branch_bb: BlockId, target_on_zero: BlockId| -> bool {
                        let blast = func.blocks[branch_bb.index()].last_inst;
                        if !blast.is_valid() || func.insts[blast.index()].op != Opcode::Branch {
                            return false;
                        }
                        let t = func.inst_raw_operands(&func.insts[blast.index()]);
                        if t.len() < 3 {
                            return false;
                        }
                        let on_t = BlockId::new(t[1]) == target_on_zero
                            && BlockId::new(t[2]) != target_on_zero;
                        let on_f = BlockId::new(t[2]) == target_on_zero
                            && BlockId::new(t[1]) != target_on_zero;
                        if !(on_t || on_f) {
                            return false;
                        }
                        let (raw_cond, inv) = unwrap_bool_neg(func, ValueId::new(t[0]));
                        let eff_t = on_t ^ inv;
                        let Some((_, ci)) = def_inst(func, raw_cond) else {
                            return false;
                        };
                        if ci.op != Opcode::ICmp {
                            return false;
                        }
                        let Some(pr) = ICmpPred::from_u16(ci.aux) else {
                            return false;
                        };
                        if !((eff_t && pr == ICmpPred::Eq) || (!eff_t && pr == ICmpPred::Ne)) {
                            return false;
                        }
                        let cops = func.inst_raw_operands(ci);
                        if cops.len() < 2 {
                            return false;
                        }
                        let (ca, cb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                        let is_bytes_or_words = |v: ValueId| {
                            v == bytes
                                || match_scaled_elem(func, bytes, shift)
                                    .is_some_and(|(w, _)| w == v)
                        };
                        (is_bytes_or_words(ca)
                            && const_int_of(func, cb).is_some_and(|(c, _)| c == 0))
                            || (is_bytes_or_words(cb)
                                && const_int_of(func, ca).is_some_and(|(c, _)| c == 0))
                    };
                    // Handle both direct `b_zero -> phi_bb` and 1-hop `b_zero -> dangling_bb -> phi_bb`.
                    let zero_only = edge_requires_zero(dangling_bb, phi_bb)
                        || (cfg.preds(dangling_bb).len() == 1
                            && edge_requires_zero(cfg.preds(dangling_bb)[0], dangling_bb));
                    let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
                    let av_non_null = edge_guarantees_non_zero(func, cand_p, phi_bb, av)
                        || has_dom_non_zero_guard(func, cfg, dom, av, cand_p);
                    if !zero_only || !av_non_null {
                        continue;
                    }
                    let mut r = vec![base, av];
                    if phi_val != base {
                        r.push(phi_val);
                    }
                    if cand_v != av {
                        r.push(cand_v);
                    }
                    (av, bytes, r, true)
                } else {
                    continue;
                };

            let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
            if !nz_checked && !has_dom_non_zero_guard(func, cfg, dom, alloc_val, a) {
                continue;
            }
            let Some((words, words_scale_iid)) = match_scaled_elem(func, alloc_bytes, shift) else {
                continue;
            };
            if func.value_type(words) != Some(TypeId::I64) {
                continue;
            }
            if let Some(siid) = words_scale_iid
                && !shift_scale_no_overflow(func, cfg, dom, &func.insts[siid.index()], words, shift, a)
            {
                continue;
            }
            let idx = match off_val {
                None => continue,
                Some(ov) => match match_scaled_elem(func, ov, shift) {
                    Some((idx, _)) if func.value_type(idx) == Some(TypeId::I64) => idx,
                    _ => continue,
                },
            };
            if !alloc_is_private_at(func, cfg, a, b_bb, &roots) {
                continue;
            }
            Some((idx, words))
        };

        touched[ai] = true;
        touched[b_bb.index()] = true;
        if let Some((e_bb, _)) = empty_bb {
            touched[e_bb.index()] = true;
        }
        raw_cands.push(RmwCand {
            a,
            a_last,
            cond,
            b_bb,
            b_jump,
            empty_bb,
            m_bb,
            b_on_true,
            body: body.to_vec(),
            rmw_iid,
            rmw_op,
            rmw_ty,
            old_val,
            delta_val,
            heap_ult_query,
        });
    }

    if raw_cands.is_empty() {
        return false;
    }

    // Batch-evaluate all heap `idx <u words` queries strictly at `a` using `DiffProver`.
    let mut query_indices: Vec<usize> = Vec::new();
    let mut queries: Vec<(BlockId, ValueId, ValueId, u8)> = Vec::new();
    for (ci, c) in raw_cands.iter().enumerate() {
        if let Some((idx, words)) = c.heap_ult_query {
            query_indices.push(ci);
            queries.push((c.a, idx, words, 64));
        }
    }
    let mut approved = vec![true; raw_cands.len()];
    if !queries.is_empty() {
        let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
        let results = super::assume::range_prove::prove_ult_queries(func, cfg, dom, &queries);
        for (qi, &ci) in query_indices.iter().enumerate() {
            approved[ci] = results[qi];
        }
    }

    let mut changed = false;
    for (ci, c) in raw_cands.into_iter().enumerate() {
        if !approved[ci] {
            continue;
        }
        let bits = c.rmw_ty.int_bits().unwrap_or(64);
        let identity = if c.rmw_op == Opcode::And {
            mask_bits(u128::MAX, bits)
        } else {
            0
        };

        // Hoist every instruction of `B` before `A`'s branch in original order, inserting
        // `masked_delta = select(cond, delta, identity)` right before the RMW op.
        for &iid in &c.body {
            if iid == c.rmw_iid {
                let id_val = insert_const_int_before(func, c.a_last, c.rmw_ty, identity);
                let (t_val, f_val) = if c.b_on_true {
                    (c.delta_val, id_val)
                } else {
                    (id_val, c.delta_val)
                };
                let masked = insert_select_before(func, c.a_last, c.rmw_ty, c.cond, t_val, f_val);
                let (os, ol) = func.push_operands(&[c.old_val.raw(), masked.raw()]);
                let rslot = &mut func.insts[c.rmw_iid.index()];
                rslot.ops_start = os;
                rslot.ops_len = ol;
                dirty_vr.insert(rslot.result);
            }
            hoist_inst_before(func, iid, c.a_last, dirty_vr);
        }

        // Remove `B` from `M`'s Phis, rewrite `A -> Jump(M)`, and mark `B` (and optional `E`) unreachable.
        remove_phi_incoming(func, c.m_bb, c.b_bb);
        if let Some((e_bb, e_jump)) = c.empty_bb {
            rename_phi_pred(func, c.m_bb, e_bb, c.a);
            replace_block_with_unreachable(func, e_bb, e_jump, dirty_bw);
        }
        rewrite_to_jump(func, c.a, c.a_last, c.m_bb, dirty_bw);
        replace_block_with_unreachable(func, c.b_bb, c.b_jump, dirty_bw);
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use crate::passes::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId,
        verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn converts_private_slot_cond_bit_or_triangle_to_branchless_select() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cond_bit_or",
            vec![TypeId::I64, TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let init = fb.param(0);
            let bit = fb.param(1);
            let lat = fb.param(2);
            let slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let set_bb = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let p = fb.addr_of_slot(slot);
            fb.store(p, init, 8);
            let c500 = fb.const_int(TypeId::I32, 500);
            let cond = fb.icmp(ICmpPred::Ugt, lat, c500);
            fb.branch(cond, set_bb, merge);

            fb.switch_to_block(set_bb);
            let old = fb.load(p, TypeId::I64, 8);
            let new = fb.binop(Opcode::Or, InstFlags::NONE, old, bit);
            fb.store(p, new, 8);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let res = fb.load(p, TypeId::I64, 8);
            fb.ret(&[res]);
            fb.finish();
        }
        let orig = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        for (init, bit, lat) in [(0u128, 8, 501), (0, 8, 500), (0x11, 0x20, 999), (0x11, 0x20, 0)] {
            let args = [
                InterpValue::int(init, 64),
                InterpValue::int(bit, 64),
                InterpValue::int(lat, 32),
            ];
            let opt = crate::fuzz::diff_check_pipeline(
                &orig,
                &pipe,
                fid,
                &args,
                InterpConfig::default(),
            )
            .unwrap();
            let f = opt.defined_func(fid).unwrap();
            let has_select = f.blocks.iter().enumerate().any(|(bi, _)| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Select)
            });
            assert!(has_select, "private slot conditional bit-OR must become branchless Select");
        }
    }

    #[test]
    fn skips_external_pointer_param_to_prevent_data_race() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "shared_ptr_or",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let bit = fb.param(1);
            let cond = fb.param(2);
            let entry = fb.create_block();
            let set_bb = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(cond, set_bb, merge);

            fb.switch_to_block(set_bb);
            let old = fb.load(p, TypeId::I64, 8);
            let new = fb.binop(Opcode::Or, InstFlags::NONE, old, bit);
            fb.store(p, new, 8);
            fb.jump(merge);

            fb.switch_to_block(merge);
            fb.ret(&[]);
            fb.finish();
        }
        let mut opt = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let has_select = f.blocks.iter().enumerate().any(|(bi, _)| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select)
        });
        assert!(
            !has_select,
            "external pointer parameter must NOT be speculatively written (data race / trap safety)"
        );
    }

    #[test]
    fn converts_rawvec_heap_bitmap_cond_bit_or_loop_with_div_ceil_bounds() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc_zeroed",
            wz_ir::Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let oom_fn = mb.declare_extern(
            "handle_alloc_error",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "heap_bitmap",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let lat_arr = fb.param(1);

            let entry = fb.create_block();
            let check_zero = fb.create_block();
            let do_alloc = fb.create_block();
            let oom = fb.create_block();
            let dangling = fb.create_block();
            let merge_ptr = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let set_bb = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c63 = fb.const_int(TypeId::I64, 63);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c8 = fb.const_int(TypeId::I64, 8);
            let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
            let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
            let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
            let rem_z = fb.cast(Opcode::ZExt, has_rem, TypeId::I64);
            let words = fb.binop(Opcode::Add, InstFlags::NONE, q, rem_z);
            let bytes = fb.binop(Opcode::Shl, InstFlags::NONE, words, c3);
            let hi_mask = fb.const_int(TypeId::I64, 0xe000_0000_0000_0000);
            let ov_bits = fb.binop(Opcode::And, InstFlags::NONE, words, hi_mask);
            let ov_zero = fb.icmp(ICmpPred::Eq, ov_bits, c0);
            fb.branch(ov_zero, check_zero, oom);

            fb.switch_to_block(check_zero);
            let is_zero = fb.icmp(ICmpPred::Eq, bytes, c0);
            fb.branch(is_zero, dangling, do_alloc);

            fb.switch_to_block(do_alloc);
            let raw_p = fb.call(alloc_fn, &[bytes, c8], TypeId::PTR, None, None).unwrap();
            let p_int = fb.cast(Opcode::PtrToInt, raw_p, TypeId::I64);
            let p_nz = fb.icmp(ICmpPred::Ne, p_int, c0);
            fb.branch(p_nz, merge_ptr, oom);

            fb.switch_to_block(dangling);
            let dang_p = fb.cast(Opcode::IntToPtr, c8, TypeId::PTR);
            fb.jump(merge_ptr);

            fb.switch_to_block(oom);
            fb.call(oom_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(merge_ptr);
            let (_, base_p) = fb.phi(TypeId::PTR, &[(do_alloc, raw_p), (dangling, dang_p)]);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_iid, i_val) = fb.phi(TypeId::I64, &[(merge_ptr, c0)]);
            let in_loop = fb.icmp(ICmpPred::Ult, i_val, n);
            fb.branch(in_loop, body, exit);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let bit_idx = fb.binop(Opcode::And, InstFlags::NONE, i_val, c63);
            let bit = fb.binop(Opcode::Shl, InstFlags::NONE, c1, bit_idx);
            let c2 = fb.const_int(TypeId::I64, 2);
            let lat_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c2);
            let lat_p = fb.ptr_offset(lat_arr, lat_off);
            let lat = fb.load(lat_p, TypeId::I32, 4);
            let c500 = fb.const_int(TypeId::I32, 500);
            let is_slow = fb.icmp(ICmpPred::Ugt, lat, c500);
            fb.branch(is_slow, set_bb, latch);

            fb.switch_to_block(set_bb);
            let w_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i_val, c6);
            let w_off = fb.binop(Opcode::Shl, InstFlags::NONE, w_idx, c3);
            let wp = fb.ptr_offset(base_p, w_off);
            let old = fb.load(wp, TypeId::I64, 8);
            let new = fb.binop(Opcode::Or, InstFlags::NONE, old, bit);
            fb.store(wp, new, 8);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.add_phi_incoming(i_phi_iid, latch, i_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[words]);
            fb.finish();
        }
        let mut opt = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let has_select = f.blocks.iter().enumerate().any(|(bi, _)| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select)
        });
        assert!(
            has_select,
            "RawVec heap bitmap conditional bit-OR loop must convert to branchless Select"
        );
    }

    #[test]
    fn converts_inttoptr_phi_ptrtoint_rawvec_empty_arm_diamond_bitmap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc_zeroed",
            wz_ir::Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let oom_fn = mb.declare_extern(
            "handle_alloc_error",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "sroa_rawvec_bitmap",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let lat_arr = fb.param(1);

            let entry = fb.create_block();
            let check_zero = fb.create_block();
            let do_alloc = fb.create_block();
            let post_alloc = fb.create_block();
            let oom = fb.create_block();
            let dangling = fb.create_block();
            let merge_ptr = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let set_bb = fb.create_block();
            let empty_arm = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c63 = fb.const_int(TypeId::I64, 63);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1 = fb.const_int(TypeId::I64, 1);
            let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
            let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
            let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
            let q1 = fb.binop(Opcode::Add, InstFlags::NONE, q, c1);
            let words = fb.select(has_rem, q1, q);
            let mo = fb.int_overflow(Opcode::MulOverflow, false, c8, words);
            let bytes = fb.extract_result(mo, 0);
            let ov = fb.extract_result(mo, 1);
            fb.branch(ov, oom, check_zero);

            fb.switch_to_block(check_zero);
            let is_zero = fb.icmp(ICmpPred::Eq, bytes, c0);
            fb.branch(is_zero, dangling, do_alloc);

            fb.switch_to_block(do_alloc);
            let raw_p = fb.call(alloc_fn, &[bytes, c8], TypeId::PTR, None, None).unwrap();
            let null_p = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, raw_p, null_p);
            fb.branch(is_null, oom, post_alloc);

            fb.switch_to_block(post_alloc);
            let raw_int = fb.cast(Opcode::PtrToInt, raw_p, TypeId::I64);
            fb.jump(merge_ptr);

            fb.switch_to_block(dangling);
            fb.jump(merge_ptr);

            fb.switch_to_block(oom);
            fb.call(oom_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(merge_ptr);
            let (_, base_int) = fb.phi(TypeId::I64, &[(post_alloc, raw_int), (dangling, c8)]);
            let base_p = fb.cast(Opcode::IntToPtr, base_int, TypeId::PTR);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_iid, i_val) = fb.phi(TypeId::I64, &[(merge_ptr, c0)]);
            let in_loop = fb.icmp(ICmpPred::Ult, i_val, n);
            fb.branch(in_loop, body, exit);

            fb.switch_to_block(body);
            let bit_idx = fb.binop(Opcode::And, InstFlags::NONE, i_val, c63);
            let bit = fb.binop(Opcode::Shl, InstFlags::NONE, c1, bit_idx);
            let c2 = fb.const_int(TypeId::I64, 2);
            let lat_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c2);
            let lat_p = fb.ptr_offset(lat_arr, lat_off);
            let lat = fb.load(lat_p, TypeId::I32, 4);
            let c500 = fb.const_int(TypeId::I32, 500);
            let is_slow = fb.icmp(ICmpPred::Ugt, lat, c500);
            fb.branch(is_slow, set_bb, empty_arm);

            fb.switch_to_block(empty_arm);
            fb.jump(latch);

            fb.switch_to_block(set_bb);
            let w_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i_val, c6);
            let w_off = fb.binop(Opcode::Shl, InstFlags::NONE, w_idx, c3);
            let wp = fb.ptr_offset(base_p, w_off);
            let old = fb.load(wp, TypeId::I64, 8);
            let new = fb.binop(Opcode::Or, InstFlags::NONE, old, bit);
            fb.store(wp, new, 8);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.add_phi_incoming(i_phi_iid, latch, i_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[words]);
            fb.finish();
        }
        let mut opt = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let has_rmw_select = f.blocks.iter().enumerate().any(|(bi, _)| {
            f.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
                let inst = &f.insts[iid.index()];
                inst.op == Opcode::Select
                    && f.inst_raw_operands(inst)
                        .get(2)
                        .is_some_and(|&r| crate::passes::util::const_int_of(f, wz_ir::ValueId::new(r)) == Some((0, 64)))
            })
        });
        assert!(
            has_rmw_select,
            "SROA IntToPtr(Phi(PtrToInt(alloc), 8)) + empty-arm diamond bitmap must become branchless Select"
        );
    }
}
