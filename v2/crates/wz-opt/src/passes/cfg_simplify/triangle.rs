//! Pure 3-block short-circuit triangle if-conversion (`A -> {T, M}`, `T -> M`).
//!
//! Converts `A: br cond, T, M` (or `br cond, M, T`) with `cfg.preds(T) == [A]` and
//! `T: <tiny pure / provably in-bounds StackSlot load body>; jmp M` into straight-line
//! code in `A`:
//! - Boolean `I1` short-circuit merges (`a && b`, `a || b`, `!a && b`, `!a || b`) lower
//!   directly to `Opcode::And` / `Opcode::Or` with inverted `ICmp` when needed, unlocking
//!   ARM64 `ccmp` chains and eliminating mispredicting short-circuit branches.
//! - General selectable `Phi` merges lower to `Opcode::Select`.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, SlotId, TypeId, ValueFlags,
    ValueId,
};

use super::{
    LazyValUses, hoist_inst_before, insert_select_before, is_cheap_pure_int_alu,
    is_safe_to_speculate, replace_block_with_unreachable, rewrite_to_jump,
};
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, sign_extend_bits};

/// Returns `true` if `slot` has no `LifetimeStart`/`LifetimeEnd` markers in `func`.
fn slot_has_no_lifetime_markers(func: &Function, slot: SlotId) -> bool {
    let raw = slot.raw();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && func.inst_raw_operands(inst).first().copied() == Some(raw)
            {
                return false;
            }
        }
    }
    true
}

/// Checks whether a non-volatile `Load` reads strictly in-bounds from a non-scalable
/// local `StackSlot` that has no lifetime markers restricting speculation.
fn is_safe_speculative_slot_load(func: &Function, inst: &Inst) -> bool {
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) || !inst.result.is_valid()
    {
        return false;
    }
    let Some(ty) = func.value_type(inst.result) else {
        return false;
    };
    let Some(load_bytes_u32) = ty.byte_size(8) else {
        return false;
    };
    let load_bytes = i128::from(load_bytes_u32);
    if load_bytes <= 0 || load_bytes > 16 {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    let Some(&raw_ptr) = ops.first() else {
        return false;
    };
    let mut cur = ValueId::new(raw_ptr);
    let mut total_off: i128 = 0;
    for _ in 0..4 {
        let Some(meta) = func.value_meta(cur) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(def) = func.insts.get(meta.def as usize) else {
            return false;
        };
        match def.op {
            Opcode::AddrOfSlot => {
                let Some(&sraw) = func.inst_raw_operands(def).first() else {
                    return false;
                };
                let slot_id = SlotId::new(sraw);
                let Some(slot) = func.slots.get(slot_id.index()) else {
                    return false;
                };
                if slot.scalable || slot.size == 0 {
                    return false;
                }
                return total_off >= 0
                    && total_off + load_bytes <= i128::from(slot.size)
                    && slot_has_no_lifetime_markers(func, slot_id);
            }
            Opcode::PtrOffset => {
                let pops = func.inst_raw_operands(def);
                if pops.len() < 2 {
                    return false;
                }
                let Some((c, w)) = const_int_of(func, ValueId::new(pops[1])) else {
                    return false;
                };
                let Some(next_off) = total_off.checked_add(sign_extend_bits(c, w)) else {
                    return false;
                };
                total_off = next_off;
                cur = ValueId::new(pops[0]);
            }
            Opcode::Bitcast => {
                let bops = func.inst_raw_operands(def);
                if bops.is_empty() {
                    return false;
                }
                cur = ValueId::new(bops[0]);
            }
            _ => return false,
        }
    }
    false
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

/// Inserts an inverted `I1` condition before `before`. When `cond` is a same-block
/// `Opcode::ICmp`, emits the inverted `ICmp` directly so ARM64 `match_ccmp_inst`
/// recognizes `And(ICmp, ICmp)` / `Or(ICmp, ICmp)` without waiting for `InstCombine`.
fn insert_inverted_i1_before(func: &mut Function, a_bb: BlockId, before: InstId, cond: ValueId) -> ValueId {
    if let Some(meta) = func.value_meta(cond)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
    {
        let def_idx = meta.def as usize;
        if def_idx < func.insts.len()
            && func.inst_links[def_idx].block == a_bb
            && func.insts[def_idx].op == Opcode::ICmp
            && let Some(pred) = ICmpPred::from_u16(func.insts[def_idx].aux)
        {
            let ops: Vec<u32> = func.inst_raw_operands(&func.insts[def_idx]).to_vec();
            if ops.len() >= 2 {
                let next_id = func.insts.len() as u32;
                let res = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
                let (ops_start, ops_len) = func.push_operands(&ops[..2]);
                func.insert_inst_before(
                    before,
                    Inst {
                        op: Opcode::ICmp,
                        flags: InstFlags::NONE,
                        result: res,
                        ops_start,
                        ops_len,
                        aux: invert_icmp_pred(pred) as u16,
                    },
                );
                return res;
            }
        }
    }
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[cond.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Not,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
}

fn insert_i1_binop_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
}

fn insert_zext_before(func: &mut Function, before: InstId, src: ValueId, dst_ty: TypeId) -> ValueId {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, dst_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[src.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ZExt,
            flags: InstFlags::NONE,
            result: res,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    res
}

/// If `val` is `ZExt(i1_val)` (from `TypeId::I1`), returns `Some(i1_val)`.
fn unwrap_zext_i1(func: &Function, val: ValueId) -> Option<ValueId> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def = func.insts.get(meta.def as usize)?;
    if def.op != Opcode::ZExt {
        return None;
    }
    let inner = ValueId::new(*func.inst_raw_operands(def).first()?);
    (func.value_type(inner) == Some(TypeId::I1)).then_some(inner)
}

/// Counts the number of leaf scalar `ICmp`s in a same-block `I1` `ICmp`/`And`/`Or` chain
/// (bounded by `<= 4`, matching ARM64 `match_ccmp_inst`).
fn ccmp_chain_len(func: &Function, bb: BlockId, val: ValueId, depth: u8) -> Option<usize> {
    if depth >= 4 {
        return None;
    }
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_idx = meta.def as usize;
    if def_idx >= func.insts.len() || func.inst_links[def_idx].block != bb {
        return None;
    }
    let def = &func.insts[def_idx];
    let ops = func.inst_raw_operands(def);
    match def.op {
        Opcode::ICmp if ops.len() >= 2 => {
            let bits = func.value_type(ValueId::new(ops[0]))?.int_bits()?;
            (bits <= 64).then_some(1)
        }
        Opcode::And | Opcode::Or if ops.len() >= 2 && meta.ty == TypeId::I1 => {
            let l = ccmp_chain_len(func, bb, ValueId::new(ops[0]), depth + 1)?;
            let r = ccmp_chain_len(func, bb, ValueId::new(ops[1]), depth + 1)?;
            let tot = l + r;
            (tot <= 4).then_some(tot)
        }
        _ => None,
    }
}

fn combine_bool_short_circuit(
    func: &mut Function,
    a: BlockId,
    a_last: InstId,
    cond: ValueId,
    t_val_i1: ValueId,
    a_bool: bool,
    t_on_true: bool,
) -> ValueId {
    if let Some((tc, _)) = const_int_of(func, t_val_i1) {
        let t_bool = (tc & 1) != 0;
        return match (a_bool, t_on_true, t_bool) {
            (false, true, false) | (false, false, false) => t_val_i1,
            (true, false, true) | (true, true, true) => t_val_i1,
            (false, true, true) | (true, false, false) => cond,
            (false, false, true) | (true, true, false) => {
                insert_inverted_i1_before(func, a, a_last, cond)
            }
        };
    }
    match (a_bool, t_on_true) {
        // `if cond { t_val } else { false }` == `cond && t_val`
        (false, true) => insert_i1_binop_before(func, a_last, Opcode::And, cond, t_val_i1),
        // `if cond { false } else { t_val }` == `!cond && t_val`
        (false, false) => {
            let inv = insert_inverted_i1_before(func, a, a_last, cond);
            insert_i1_binop_before(func, a_last, Opcode::And, inv, t_val_i1)
        }
        // `if cond { true } else { t_val }` == `cond || t_val`
        (true, false) => insert_i1_binop_before(func, a_last, Opcode::Or, cond, t_val_i1),
        // `if cond { t_val } else { true }` == `!cond || t_val`
        (true, true) => {
            let inv = insert_inverted_i1_before(func, a, a_last, cond);
            insert_i1_binop_before(func, a_last, Opcode::Or, inv, t_val_i1)
        }
    }
}

struct TriangleArm {
    body: Vec<InstId>,
    jump_id: InstId,
    has_load: bool,
    all_cheap_int: bool,
    non_cast_ops: usize,
}

fn inspect_triangle_arm(func: &Function, t_bb: BlockId, m_bb: BlockId) -> Option<TriangleArm> {
    let insts: Vec<InstId> = func.block_insts(t_bb).collect();
    let &jump_id = insts.last()?;
    let term = func.insts[jump_id.index()];
    if term.op != Opcode::Jump {
        return None;
    }
    if func.inst_raw_operands(&term).first().copied() != Some(m_bb.raw()) {
        return None;
    }
    let body = &insts[..insts.len() - 1];
    if body.len() > 6 {
        return None;
    }

    let mut has_load = false;
    let mut all_cheap_int = true;
    let mut non_cast_ops = 0usize;

    for &iid in body {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
            return None;
        }
        if inst.op == Opcode::Load {
            if has_load || !is_safe_speculative_slot_load(func, &inst) {
                return None;
            }
            has_load = true;
            non_cast_ops += 1;
            continue;
        }
        if !is_safe_to_speculate(func, &inst) {
            return None;
        }
        // Keep FP operations out of triangle speculation to preserve guarded NaN/trap semantics.
        if matches!(
            inst.op,
            Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FCmp
        ) {
            return None;
        }
        if !is_cheap_pure_int_alu(inst.op)
            && !matches!(inst.op, Opcode::AddrOfSlot | Opcode::AddrOfGlobal | Opcode::PtrOffset)
        {
            all_cheap_int = false;
        }
        if !matches!(
            inst.op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Bitcast
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
        ) {
            non_cast_ops += 1;
        }
    }

    if body.len() > 2 && (!all_cheap_int || non_cast_ops > 4) {
        return None;
    }
    if has_load && non_cast_ops > 3 {
        return None;
    }

    Some(TriangleArm {
        body: body.to_vec(),
        jump_id,
        has_load,
        all_cheap_int,
        non_cast_ops,
    })
}

/// Converts pure 3-block short-circuit triangles (`A -> {T, M}`, `T -> M`) into
/// same-block `And`/`Or`/`Select` instructions in `A`.
pub(super) fn convert_tiny_triangles_to_select(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 3 {
        return false;
    }

    // Fast O(B) pre-check: require at least one Branch where one arm Jumps directly to the other.
    let has_triangle = (0..num_blocks).any(|ai| {
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            return false;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            return false;
        }
        let ops = func.inst_raw_operands(&a_term);
        if ops.len() < 3 {
            return false;
        }
        let b1 = BlockId::new(ops[1]);
        let b2 = BlockId::new(ops[2]);
        if b1 == b2
            || b1.index() == ai
            || b2.index() == ai
            || b1.index() >= num_blocks
            || b2.index() >= num_blocks
        {
            return false;
        }
        let jumps_to = |src: BlockId, dst: BlockId| {
            let l = func.blocks[src.index()].last_inst;
            l.is_valid()
                && func.insts[l.index()].op == Opcode::Jump
                && func.inst_raw_operands(&func.insts[l.index()]).first().copied()
                    == Some(dst.raw())
        };
        (b1.index() != 0 && jumps_to(b1, b2)) || (b2.index() != 0 && jumps_to(b2, b1))
    });
    if !has_triangle {
        return fold_short_circuit_branches(func, shared_cfg, dirty_bw, dirty_vr);
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&a_term);
        if ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let then_bb = BlockId::new(ops[1]);
        let else_bb = BlockId::new(ops[2]);
        if then_bb == else_bb
            || then_bb == a
            || else_bb == a
            || then_bb.index() >= num_blocks
            || else_bb.index() >= num_blocks
            || touched[then_bb.index()]
            || touched[else_bb.index()]
        {
            continue;
        }

        // Determine orientation: `(t_bb, m_bb, t_on_true)`.
        let try_orient = |t: BlockId, m: BlockId| -> Option<TriangleArm> {
            if t == BlockId::new(0)
                || m == BlockId::new(0)
                || func.blocks[t.index()].cold
                || cfg.preds(t) != [a]
            {
                return None;
            }
            inspect_triangle_arm(func, t, m)
        };
        let (t_bb, m_bb, t_on_true, arm) = if let Some(arm) = try_orient(then_bb, else_bb) {
            (then_bb, else_bb, true, arm)
        } else if let Some(arm) = try_orient(else_bb, then_bb) {
            (else_bb, then_bb, false, arm)
        } else {
            continue;
        };

        // Respect skewed branch probabilities when speculating non-trivial work or loads,
        // and preserve explicit ultra-rare (<= 1%) multi-Phi update triangles (such as
        // compound-guarded loop extrema where cmov serializes the recurrence).
        let is_skewed = |ratio: u64| -> bool {
            func.branch_weights.iter().any(|&(bb, tw, fw)| {
                if bb != a {
                    return false;
                }
                let tot = u64::from(tw) + u64::from(fw);
                let t_w = u64::from(if t_on_true { tw } else { fw });
                tot > 0 && t_w.saturating_mul(ratio) < tot
            })
        };
        if arm.body.len() > 2 || arm.has_load {
            let lopsided =
                crate::passes::pgo_util::is_pgo_skewed_branch(func, a, then_bb, else_bb)
                    || is_skewed(10);
            if lopsided {
                continue;
            }
        }
        if !arm.all_cheap_int && arm.non_cast_ops > 2 {
            continue;
        }

        // `M` must not start with an EH pad and must have 0..=2 selectable Phis.
        let m_first = func.blocks[m_bb.index()].first_inst;
        if m_first.is_valid() && func.insts[m_first.index()].op.is_eh_pad() {
            continue;
        }
        let m_phis: Vec<InstId> = func
            .block_insts(m_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        if m_phis.is_empty() || m_phis.len() > 2 {
            continue;
        }
        if m_phis.len() >= 2 && is_skewed(100) {
            continue;
        }
        let mut phi_pairs: Vec<(InstId, TypeId, ValueId, ValueId)> =
            Vec::with_capacity(m_phis.len());
        let mut phis_ok = true;
        for &pid in &m_phis {
            let pi = func.insts[pid.index()];
            let Some(pty) = func.value_type(pi.result) else {
                phis_ok = false;
                break;
            };
            if !pty.is_valid() || pty.is_void() || pty.is_token() {
                phis_ok = false;
                break;
            }
            let mut a_val = ValueId::INVALID;
            let mut t_val = ValueId::INVALID;
            let mut a_cnt = 0u32;
            let mut t_cnt = 0u32;
            func.for_each_phi_incoming(&pi, |p, v| {
                if p == a {
                    a_val = v;
                    a_cnt += 1;
                } else if p == t_bb {
                    t_val = v;
                    t_cnt += 1;
                }
            });
            if a_cnt != 1 || t_cnt != 1 || !a_val.is_valid() || !t_val.is_valid() {
                phis_ok = false;
                break;
            }
            // Reject self-referencing Phi when `M` might not dominate `A`.
            if a_val == pi.result || t_val == pi.result {
                phis_ok = false;
                break;
            }
            phi_pairs.push((pid, pty, a_val, t_val));
        }
        if !phis_ok {
            continue;
        }

        // Verify no value defined in `T` escapes outside `T` except via `T`'s incoming edge in `M`'s Phis.
        if !arm.body.is_empty() {
            let uses = shared_val_uses.get_or_build(func);
            let body_no_escape = arm.body.iter().all(|&iid| {
                let res = func.insts[iid.index()].result;
                if res.is_invalid() || res.index() >= uses.len() {
                    return true;
                }
                uses[res.index()].iter().all(|&(ubb, uiid)| {
                    if ubb == t_bb {
                        return true;
                    }
                    if ubb == m_bb && func.insts[uiid.index()].op == Opcode::Phi {
                        return func
                            .phi_incomings(&func.insts[uiid.index()])
                            .into_iter()
                            .all(|(p, v)| v != res || p == t_bb);
                    }
                    false
                })
            });
            if !body_no_escape {
                continue;
            }
        }

        touched[ai] = true;
        touched[t_bb.index()] = true;
        touched[m_bb.index()] = true;

        // Hoist `T`'s pure/safe body into `A` right before `a_last`.
        for &iid in &arm.body {
            hoist_inst_before(func, iid, a_last, dirty_vr);
        }

        // Merge each Phi in `M` with `And`/`Or` (unlocking ARM64 `ccmp`) or `Select`.
        for (phi_id, phi_ty, a_val, t_val) in phi_pairs {
            let merged_val = if a_val == t_val {
                a_val
            } else if phi_ty == TypeId::I1
                && let Some((a_const, _)) = const_int_of(func, a_val)
            {
                combine_bool_short_circuit(func, a, a_last, cond, t_val, (a_const & 1) != 0, t_on_true)
            } else if phi_ty == TypeId::I8
                && let Some((a_const, _)) = const_int_of(func, a_val)
                && a_const <= 1
                && let Some((t_const, _)) = const_int_of(func, t_val)
                && t_const <= 1
            {
                let b_i1 = if (a_const != 0) ^ t_on_true {
                    cond
                } else {
                    insert_inverted_i1_before(func, a, a_last, cond)
                };
                insert_zext_before(func, a_last, b_i1, TypeId::I8)
            } else if phi_ty == TypeId::I8
                && let Some((a_const, _)) = const_int_of(func, a_val)
                && a_const <= 1
                && let Some(t_i1) = unwrap_zext_i1(func, t_val)
            {
                let b_i1 = combine_bool_short_circuit(func, a, a_last, cond, t_i1, a_const != 0, t_on_true);
                insert_zext_before(func, a_last, b_i1, TypeId::I8)
            } else {
                let (true_v, false_v) = if t_on_true {
                    (t_val, a_val)
                } else {
                    (a_val, t_val)
                };
                insert_select_before(func, a_last, phi_ty, cond, true_v, false_v)
            };

            let phi_inst = func.insts[phi_id.index()];
            let mut new_words = Vec::new();
            func.for_each_phi_incoming(&phi_inst, |p, v| {
                if p == a {
                    new_words.push(a.raw());
                    new_words.push(merged_val.raw());
                } else if p != t_bb {
                    new_words.push(p.raw());
                    new_words.push(v.raw());
                }
            });
            let (ops_start, ops_len) = func.push_operands(&new_words);
            func.insts[phi_id.index()].ops_start = ops_start;
            func.insts[phi_id.index()].ops_len = ops_len;
        }

        rewrite_to_jump(func, a, a_last, m_bb, dirty_bw);
        replace_block_with_unreachable(func, t_bb, arm.jump_id, dirty_bw);
        changed = true;
    }

    if changed {
        true
    } else {
        fold_short_circuit_branches(func, shared_cfg, dirty_bw, dirty_vr)
    }
}

/// Folds 4-block short-circuit `&&` / `||` branch pairs into a single `And`/`Or` branch
/// so ARM64 `match_ccmp_inst` lowers 2..=4-way comparisons to `cmp; ccmp; ...; b.cc`:
/// `A: br c1, T, S_shared` (or `br c1, S_shared, T`)
/// `T: <0..=4 cheap pure int ALU/ICmp ops>; br c2, S_other, S_shared` (or swapped)
/// -> `A: <hoisted T>; br (c1 &&/|| c2), ...`
fn fold_short_circuit_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    dirty_bw: &mut FxHashSet<BlockId>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 4 {
        return false;
    }

    // Fast O(B) pre-check: require at least one Branch -> Branch pair sharing a target.
    let has_cand = (0..num_blocks).any(|ai| {
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() || func.insts[a_last.index()].op != Opcode::Branch {
            return false;
        }
        let aops = func.inst_raw_operands(&func.insts[a_last.index()]);
        if aops.len() < 3 || aops[1] == aops[2] {
            return false;
        }
        let check_t = |t_raw: u32, s_raw: u32| {
            let ti = t_raw as usize;
            if ti == 0 || ti == ai || ti >= num_blocks {
                return false;
            }
            let tl = func.blocks[ti].last_inst;
            if tl.is_invalid() || func.insts[tl.index()].op != Opcode::Branch {
                return false;
            }
            let tops = func.inst_raw_operands(&func.insts[tl.index()]);
            tops.len() >= 3 && tops[1] != tops[2] && (tops[1] == s_raw || tops[2] == s_raw)
        };
        check_t(aops[1], aops[2]) || check_t(aops[2], aops[1])
    });
    if !has_cand {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() || func.insts[a_last.index()].op != Opcode::Branch {
            continue;
        }
        let aops = func.inst_raw_operands(&func.insts[a_last.index()]);
        if aops.len() < 3 {
            continue;
        }
        let c1 = ValueId::new(aops[0]);
        let t1 = BlockId::new(aops[1]);
        let f1 = BlockId::new(aops[2]);
        if t1 == f1 || t1 == a || f1 == a || t1.index() >= num_blocks || f1.index() >= num_blocks {
            continue;
        }
        let Some(len1) = ccmp_chain_len(func, a, c1, 0) else {
            continue;
        };
        if len1 >= 4 {
            continue;
        }

        #[allow(clippy::type_complexity)]
        let try_t = |cand_t: BlockId, shared_s: BlockId, t_on_true: bool| -> Option<(BlockId, BlockId, BlockId, bool, bool, ValueId, Vec<InstId>, InstId)> {
            if cand_t == BlockId::new(0)
                || touched[cand_t.index()]
                || touched[shared_s.index()]
                || func.blocks[cand_t.index()].cold
                || cfg.preds(cand_t) != [a]
            {
                return None;
            }
            let insts: Vec<InstId> = func.block_insts(cand_t).collect();
            let &t_last = insts.last()?;
            let t_term = func.insts[t_last.index()];
            if t_term.op != Opcode::Branch {
                return None;
            }
            let tops = func.inst_raw_operands(&t_term);
            if tops.len() < 3 {
                return None;
            }
            let c2 = ValueId::new(tops[0]);
            let t2 = BlockId::new(tops[1]);
            let f2 = BlockId::new(tops[2]);
            if t2 == f2 || t2 == cand_t || f2 == cand_t || t2 == a || f2 == a {
                return None;
            }
            let (s_other, other_on_true) = if f2 == shared_s {
                (t2, true)
            } else if t2 == shared_s {
                (f2, false)
            } else {
                return None;
            };
            if s_other.index() >= num_blocks
                || s_other == BlockId::new(0)
                || touched[s_other.index()]
                || cfg.preds(s_other).contains(&a)
            {
                return None;
            }
            let len2 = ccmp_chain_len(func, cand_t, c2, 0)?;
            if len1 + len2 > 4 {
                return None;
            }
            let body = &insts[..insts.len() - 1];
            if body.len() > 4 {
                return None;
            }
            let mut non_cast = 0usize;
            for &iid in body {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi || inst.op.is_eh_pad() || !is_safe_to_speculate(func, &inst) {
                    return None;
                }
                if matches!(
                    inst.op,
                    Opcode::FAdd
                        | Opcode::FSub
                        | Opcode::FMul
                        | Opcode::FNeg
                        | Opcode::FAbs
                        | Opcode::FCmp
                ) {
                    return None;
                }
                if !is_cheap_pure_int_alu(inst.op) {
                    return None;
                }
                if !matches!(
                    inst.op,
                    Opcode::ConstInt | Opcode::ConstZero | Opcode::Trunc | Opcode::ZExt | Opcode::SExt | Opcode::Bitcast
                ) {
                    non_cast += 1;
                }
            }
            if non_cast > 2 {
                return None;
            }
            Some((cand_t, shared_s, s_other, t_on_true, other_on_true, c2, body.to_vec(), t_last))
        };

        let Some((t_bb, s_shared, s_other, t_on_true, other_on_true, c2, body, t_last)) =
            try_t(t1, f1, true).or_else(|| try_t(f1, t1, false))
        else {
            continue;
        };

        // Respect PGO and skewed branch weights when `T` is the rare (< 10%) arm.
        if crate::passes::pgo_util::is_pgo_skewed_branch(func, a, t1, f1)
            || func.branch_weights.iter().any(|&(bb, tw, fw)| {
                if bb != a {
                    return false;
                }
                let tot = u64::from(tw) + u64::from(fw);
                let t_w = u64::from(if t_on_true { tw } else { fw });
                tot > 0 && t_w.saturating_mul(10) < tot
            })
        {
            continue;
        }

        // Reject EH pad targets and ensure every Phi in `s_shared` agrees on `A` and `T`.
        let s_first = func.blocks[s_shared.index()].first_inst;
        if s_first.is_valid() && func.insts[s_first.index()].op.is_eh_pad() {
            continue;
        }
        let o_first = func.blocks[s_other.index()].first_inst;
        if o_first.is_valid() && func.insts[o_first.index()].op.is_eh_pad() {
            continue;
        }
        let shared_phis: Vec<InstId> = func
            .block_insts(s_shared)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        let mut phis_ok = true;
        for &pid in &shared_phis {
            let pi = func.insts[pid.index()];
            let (mut av, mut tv, mut ac, mut tc) = (ValueId::INVALID, ValueId::INVALID, 0u32, 0u32);
            func.for_each_phi_incoming(&pi, |p, v| {
                if p == a {
                    av = v;
                    ac += 1;
                } else if p == t_bb {
                    tv = v;
                    tc += 1;
                }
            });
            if ac != 1 || tc != 1 || av != tv || !av.is_valid() {
                phis_ok = false;
                break;
            }
        }
        if !phis_ok {
            continue;
        }

        touched[ai] = true;
        touched[t_bb.index()] = true;
        touched[s_shared.index()] = true;
        touched[s_other.index()] = true;

        // Hoist `T`'s pure ALU/ICmp body into `A` right before `a_last`.
        for &iid in &body {
            hoist_inst_before(func, iid, a_last, dirty_vr);
        }

        // Combine `c1` and `c2` with zero inversions whenever possible.
        let (merged_cond, new_true_bb, new_false_bb) = match (t_on_true, other_on_true) {
            // `c1 && c2` -> `s_other`, else `s_shared`
            (true, true) => (
                insert_i1_binop_before(func, a_last, Opcode::And, c1, c2),
                s_other,
                s_shared,
            ),
            // `!c1 && !c2` -> `s_other` == `c1 || c2` -> `s_shared`, else `s_other` (0 inversions!)
            (false, false) => (
                insert_i1_binop_before(func, a_last, Opcode::Or, c1, c2),
                s_shared,
                s_other,
            ),
            // `c1 && !c2` -> `s_other`, else `s_shared`
            (true, false) => {
                let inv2 = insert_inverted_i1_before(func, a, a_last, c2);
                (
                    insert_i1_binop_before(func, a_last, Opcode::And, c1, inv2),
                    s_other,
                    s_shared,
                )
            }
            // `!c1 && c2` -> `s_other`, else `s_shared`
            (false, true) => {
                let inv1 = insert_inverted_i1_before(func, a, a_last, c1);
                (
                    insert_i1_binop_before(func, a_last, Opcode::And, inv1, c2),
                    s_other,
                    s_shared,
                )
            }
        };

        // Remove `T` incoming edges from `s_shared` Phis.
        for &pid in &shared_phis {
            let pi = func.insts[pid.index()];
            let mut words = Vec::new();
            func.for_each_phi_incoming(&pi, |p, v| {
                if p != t_bb {
                    words.push(p.raw());
                    words.push(v.raw());
                }
            });
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = ops_start;
            func.insts[pid.index()].ops_len = ops_len;
        }
        // Rename `T -> A` in `s_other` Phis.
        let other_phis: Vec<InstId> = func
            .block_insts(s_other)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for &pid in &other_phis {
            let pi = func.insts[pid.index()];
            let mut words = Vec::new();
            func.for_each_phi_incoming(&pi, |p, v| {
                words.push(if p == t_bb { a.raw() } else { p.raw() });
                words.push(v.raw());
            });
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = ops_start;
            func.insts[pid.index()].ops_len = ops_len;
        }

        let (ops_start, ops_len) =
            func.push_operands(&[merged_cond.raw(), new_true_bb.raw(), new_false_bb.raw()]);
        func.insts[a_last.index()].ops_start = ops_start;
        func.insts[a_last.index()].ops_len = ops_len;
        dirty_bw.insert(a);
        replace_block_with_unreachable(func, t_bb, t_last, dirty_bw);
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_short_circuit_and_or_triangles_to_and_or_for_ccmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // `a != 0 && b < 10` as a 3-block triangle (`bb0 -> {bb_t, bb_m}`, `bb_t -> bb_m`).
        let f_and = mb.declare_function(
            "tri_and",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_and);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_m = b.create_block();
            let x = b.param(0);
            let y = b.param(1);
            b.switch_to_block(bb0);
            let z = b.const_int(TypeId::I64, 0);
            let f_const = b.const_int(TypeId::I1, 0);
            let c1 = b.icmp(ICmpPred::Ne, x, z);
            b.branch(c1, bb_t, bb_m);

            b.switch_to_block(bb_t);
            let ten = b.const_int(TypeId::I64, 10);
            let c2 = b.icmp(ICmpPred::Ult, y, ten);
            b.jump(bb_m);

            b.switch_to_block(bb_m);
            let (_, res) = b.phi(TypeId::I1, &[(bb0, f_const), (bb_t, c2)]);
            b.ret(&[res]);
            b.finish();
        }

        // `a == 0 || b >= 5` where `T` is on the false arm (`bb0 -> {bb_m, bb_t}`).
        let f_or = mb.declare_function(
            "tri_or",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_or);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_m = b.create_block();
            let x = b.param(0);
            let y = b.param(1);
            b.switch_to_block(bb0);
            let z = b.const_int(TypeId::I64, 0);
            let t_const = b.const_int(TypeId::I1, 1);
            let c1 = b.icmp(ICmpPred::Eq, x, z);
            b.branch(c1, bb_m, bb_t);

            b.switch_to_block(bb_t);
            let five = b.const_int(TypeId::I64, 5);
            let c2 = b.icmp(ICmpPred::Uge, y, five);
            b.jump(bb_m);

            b.switch_to_block(bb_m);
            let (_, res) = b.phi(TypeId::I1, &[(bb0, t_const), (bb_t, c2)]);
            b.ret(&[res]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let fa = m.defined_func(f_and).unwrap();
        assert_eq!(fa.blocks.len(), 1, "AND triangle should collapse into 1 block");
        assert!(
            fa.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| fa.insts[iid.index()].op == Opcode::And),
            "AND triangle should produce Opcode::And"
        );

        let fo = m.defined_func(f_or).unwrap();
        assert_eq!(fo.blocks.len(), 1, "OR triangle should collapse into 1 block");
        assert!(
            fo.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| fo.insts[iid.index()].op == Opcode::Or),
            "OR triangle should produce Opcode::Or"
        );
    }

    #[test]
    fn folds_four_block_short_circuit_and_or_branches_for_ccmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 4-block `if x >= 10 && y <= 20 { ret 1 } else { ret 0 }` (zero Phis).
        let f_and = mb.declare_function(
            "br4_and",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_and);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_ok = b.create_block();
            let bb_no = b.create_block();
            let x = b.param(0);
            let y = b.param(1);
            b.switch_to_block(bb0);
            let c10 = b.const_int(TypeId::I64, 10);
            let c1 = b.icmp(ICmpPred::Uge, x, c10);
            b.branch(c1, bb_t, bb_no);

            b.switch_to_block(bb_t);
            let c20 = b.const_int(TypeId::I64, 20);
            let c2 = b.icmp(ICmpPred::Ule, y, c20);
            b.branch(c2, bb_ok, bb_no);

            b.switch_to_block(bb_ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bb_no);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }

        // 4-block `if x == 1 || y == 2 { ret 1 } else { ret 0 }` (`f1 == bb_t`, `f2 == bb_no`).
        let f_or = mb.declare_function(
            "br4_or",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_or);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_ok = b.create_block();
            let bb_no = b.create_block();
            let x = b.param(0);
            let y = b.param(1);
            b.switch_to_block(bb0);
            let one = b.const_int(TypeId::I64, 1);
            let c1 = b.icmp(ICmpPred::Eq, x, one);
            b.branch(c1, bb_ok, bb_t);

            b.switch_to_block(bb_t);
            let two = b.const_int(TypeId::I64, 2);
            let c2 = b.icmp(ICmpPred::Eq, y, two);
            b.branch(c2, bb_ok, bb_no);

            b.switch_to_block(bb_ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bb_no);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let fa = m.defined_func(f_and).unwrap();
        assert!(
            fa.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| fa.insts[iid.index()].op == Opcode::And),
            "4-block AND short-circuit should merge into Opcode::And"
        );

        let fo = m.defined_func(f_or).unwrap();
        assert!(
            fo.block_insts(wz_ir::BlockId::new(0))
                .any(|iid| fo.insts[iid.index()].op == Opcode::Or),
            "4-block OR short-circuit should merge into Opcode::Or"
        );
    }
}
