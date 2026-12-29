//! Vectorize full-slice boolean OR reductions such as byte validation.
//! A final unaligned vector ending at the slice end may overlap the preceding
//! vector. OR is idempotent and only pure, read-only loops are eligible.

use super::*;

const V: TypeId = TypeId::V128_I8;

enum ExitMerge {
    ExistingPhi { phi: InstId, result_ty: TypeId },
    InsertPhi { result_val: ValueId, result_ty: TypeId },
}

pub(super) struct Plan {
    before: BlockId,
    header: BlockId,
    exit: BlockId,
    start: ValueId,
    len: ValueId,
    nodes: Vec<LaneNode>,
    mask: usize,
    exit_merge: ExitMerge,
    hoist_consts: Vec<InstId>,
}

fn operands(f: &Function, v: ValueId, op: Opcode) -> Option<&[u32]> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(m.def as usize)?;
    (inst.op == op).then(|| f.inst_raw_operands(inst))
}

pub(super) fn analyze(
    f: &Function,
    graph: &CfgInfo,
    h: BlockId,
    uses: &OnceCell<Vec<u32>>,
) -> Option<Plan> {
    use Opcode::*;
    let preds = graph.preds(h);
    if preds.len() != 2 || !preds.contains(&h) {
        return None;
    }
    let before = *preds.iter().find(|&&b| b != h)?;
    let edge_to = |bb: BlockId, target: BlockId, allow_ineq: bool| {
        let i = f.insts.get(f.blocks[bb.index()].last_inst.index())?;
        if i.op != Branch {
            return None;
        }
        let a = f.inst_raw_operands(i);
        let (yes, no) = (BlockId::new(a[1]), BlockId::new(a[2]));
        let exit = if yes == target {
            no
        } else if no == target {
            yes
        } else {
            return None;
        };
        if exit == target {
            return None;
        }
        let cond = ValueId::new(a[0]);
        let args = operands(f, cond, ICmp)?;
        let cmp = f.insts[f.value_meta(cond)?.def as usize];
        let pred = ICmpPred::from_u16(cmp.aux)?;
        let (lhs, rhs) = (ValueId::new(args[0]), ValueId::new(args[1]));
        let wanted = if yes == target { ICmpPred::Ne } else { ICmpPred::Eq };
        if pred == wanted {
            return Some((exit, lhs, rhs));
        }
        if allow_ineq {
            // Accept `len > 0` / `len >= 1` / `len <= 0` / `start < end` / `end > start` as zero-trip guards,
            // including signed comparisons when `value_ranges` proves `len <= i64::MAX`.
            let enter_on_true = yes == target;
            let norm_pred = if enter_on_true { pred } else { match pred {
                ICmpPred::Ult => ICmpPred::Uge,
                ICmpPred::Ule => ICmpPred::Ugt,
                ICmpPred::Ugt => ICmpPred::Ule,
                ICmpPred::Uge => ICmpPred::Ult,
                ICmpPred::Slt => ICmpPred::Sge,
                ICmpPred::Sle => ICmpPred::Sgt,
                ICmpPred::Sgt => ICmpPred::Sle,
                ICmpPred::Sge => ICmpPred::Slt,
                other => other,
            }};
            let is_nonneg_i64 = |v: ValueId| -> bool {
                f.value_ranges
                    .iter()
                    .find(|&&(rv, _)| rv == v)
                    .is_some_and(|&(_, vr)| vr.lo <= vr.hi && vr.hi <= i64::MAX as u128)
            };
            match norm_pred {
                ICmpPred::Ugt if const_int_of(f, rhs).is_some_and(|(n, _)| n == 0) => {
                    return Some((exit, lhs, rhs));
                }
                ICmpPred::Uge if const_int_of(f, rhs).is_some_and(|(n, _)| n == 1) => {
                    return Some((exit, lhs, ValueId::INVALID));
                }
                ICmpPred::Ult if const_int_of(f, lhs).is_some_and(|(n, _)| n == 0) => {
                    return Some((exit, rhs, lhs));
                }
                ICmpPred::Sgt
                    if const_int_of(f, rhs).is_some_and(|(n, _)| n == 0) && is_nonneg_i64(lhs) =>
                {
                    return Some((exit, lhs, rhs));
                }
                ICmpPred::Sge
                    if const_int_of(f, rhs).is_some_and(|(n, _)| n == 1) && is_nonneg_i64(lhs) =>
                {
                    return Some((exit, lhs, ValueId::INVALID));
                }
                ICmpPred::Slt
                    if const_int_of(f, lhs).is_some_and(|(n, _)| n == 0) && is_nonneg_i64(rhs) =>
                {
                    return Some((exit, rhs, lhs));
                }
                ICmpPred::Ult | ICmpPred::Ugt => {
                    return Some((exit, lhs, rhs));
                }
                _ => {}
            }
        }
        None
    };
    let (exit, a, b) = edge_to(h, h, false)?;
    // Require the original zero-trip bypass (`len == 0` / `start == end`), walking through
    // up to 3 single-predecessor `Jump`-terminated LICM preheaders (`guard_bb -> ... -> before -> h`).
    // This also prevents re-vectorizing the retained short-input loop (`guard` uses `Uge 16`).
    let (empty, lhs, rhs) = if let Some(e) = edge_to(before, h, true) {
        e
    } else {
        let mut cur = before;
        let mut tgt = h;
        let mut found = None;
        for _ in 0..3 {
            let b_term = f.insts.get(f.blocks[cur.index()].last_inst.index())?;
            if b_term.op != Jump || f.inst_raw_operands(b_term).first().copied() != Some(tgt.raw()) {
                break;
            }
            let bp = graph.preds(cur);
            if bp.len() != 1 || bp[0] == h || bp[0] == cur {
                break;
            }
            if let Some(e) = edge_to(bp[0], cur, true) {
                found = Some(e);
                break;
            }
            tgt = cur;
            cur = bp[0];
        }
        found?
    };
    if before == exit {
        return None;
    }
    let (mut cursor, mut acc, mut byte) = (None, None, None);
    for id in f.block_insts(h) {
        let i = &f.insts[id.index()];
        if i.op == Load
            && (i.flags.contains(InstFlags::VOLATILE) || i.flags.contains(InstFlags::NONTEMPORAL))
        {
            return None;
        }
        match i.op {
            Phi if cursor.is_none() && f.value_type(i.result) == Some(TypeId::PTR) => {
                cursor = Some(i)
            }
            Phi if acc.is_none()
                && matches!(f.value_type(i.result), Some(TypeId::I8 | TypeId::I1)) =>
            {
                acc = Some(i)
            }
            Load if byte.is_none() && f.value_type(i.result) == Some(TypeId::I8) => byte = Some(i),
            PtrOffset | ConstInt | ConstZero | Add | Sub | ICmp | Select | Or | And | Xor | Not
            | Trunc | ZExt | Branch => (),
            _ => return None,
        }
    }
    let (cursor, acc, byte) = (cursor?, acc?, byte?);
    if f.inst_raw_operands(byte)[0] != cursor.result.raw() {
        return None;
    }
    let incoming = |i: &Inst, bb| {
        f.phi_incomings(i)
            .into_iter()
            .find(|x| x.0 == bb)
            .map(|x| x.1)
    };
    let start = incoming(cursor, before)?;
    let next = incoming(cursor, h)?;
    let step = operands(f, next, PtrOffset)?;
    if step[0] != cursor.result.raw() || const_int_of(f, ValueId::new(step[1]))?.0 != 1 {
        return None;
    }
    let end = if a == next {
        b
    } else if b == next {
        a
    } else {
        return None;
    };
    let bounds = operands(f, end, PtrOffset)?;
    let len = ValueId::new(bounds[1]);
    let defs = block_def_map(f, &[h]);
    if bounds[0] != start.raw() || defs.contains_key(&len) || f.value_type(len) != Some(TypeId::I64)
    {
        return None;
    }
    let zero_guard = |x, y: ValueId| {
        (x == len && (y.is_invalid() || const_int_of(f, y).is_some_and(|(n, _)| n == 0)))
            || (x == start && y == end)
    };
    if !zero_guard(lhs, rhs) && !zero_guard(rhs, lhs) {
        return None;
    }

    // Rust stores bools as bytes (truncating to I1 before OR and zero-extending
    // afterwards), or after range_metadata/InstCombine keeps the accumulator as I1.
    let acc_ty = f.value_type(acc.result)?;
    if const_int_of(f, incoming(acc, before)?)?.0 != 0 {
        return None;
    }
    let result_val = incoming(acc, h)?;
    let mut byte_test: Option<(ValueId, bool)> = None;
    let test = if acc_ty == TypeId::I1 {
        if let Some(update) = operands(f, result_val, Or) {
            let other = if update[0] == acc.result.raw() {
                ValueId::new(update[1])
            } else if update[1] == acc.result.raw() {
                ValueId::new(update[0])
            } else {
                return None;
            };
            (f.value_type(other) == Some(TypeId::I1)).then_some(other)
        } else if let Some(sel) = operands(f, result_val, Select)
            && sel.len() >= 3
            && f.value_type(ValueId::new(sel[0])) == Some(TypeId::I1)
        {
            let cond = ValueId::new(sel[0]);
            let (tv, fv) = (ValueId::new(sel[1]), ValueId::new(sel[2]));
            if tv == acc.result && const_int_of(f, fv).is_some_and(|(c, _)| (c & 1) == 1) {
                byte_test = Some((cond, true));
                None
            } else if fv == acc.result && const_int_of(f, tv).is_some_and(|(c, _)| (c & 1) == 1) {
                Some(cond)
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else if let Some(extended) = operands(f, result_val, ZExt)
        && let Some(update) = operands(f, ValueId::new(extended[0]), Or)
    {
        let old = |x| operands(f, ValueId::new(x), Trunc).is_some_and(|a| a[0] == acc.result.raw());
        if old(update[0]) {
            Some(ValueId::new(update[1]))
        } else if old(update[1]) {
            Some(ValueId::new(update[0]))
        } else {
            return None;
        }
    } else if let Some(sel) = operands(f, result_val, Select)
        && sel.len() >= 3
        && f.value_type(ValueId::new(sel[0])) == Some(TypeId::I1)
    {
        let cond = ValueId::new(sel[0]);
        let (tv, fv) = (ValueId::new(sel[1]), ValueId::new(sel[2]));
        if tv == acc.result && const_int_of(f, fv).is_some_and(|(c, _)| (c & 1) == 1) {
            byte_test = Some((cond, true));
            None
        } else if fv == acc.result && const_int_of(f, tv).is_some_and(|(c, _)| (c & 1) == 1) {
            Some(cond)
        } else {
            return None;
        }
    } else if let Some(update) = operands(f, result_val, Or) {
        let is_acc_bit = |raw: u32| -> bool {
            if raw == acc.result.raw() {
                return true;
            }
            if let Some(aops) = operands(f, ValueId::new(raw), And) {
                (aops[0] == acc.result.raw()
                    && const_int_of(f, ValueId::new(aops[1])).is_some_and(|(c, _)| c == 1))
                    || (aops[1] == acc.result.raw()
                        && const_int_of(f, ValueId::new(aops[0])).is_some_and(|(c, _)| c == 1))
            } else {
                false
            }
        };
        let other = if is_acc_bit(update[0]) {
            ValueId::new(update[1])
        } else if is_acc_bit(update[1]) {
            ValueId::new(update[0])
        } else {
            return None;
        };
        if let Some(z) = operands(f, other, ZExt)
            && f.value_type(ValueId::new(z[0])) == Some(TypeId::I1)
        {
            Some(ValueId::new(z[0]))
        } else if let Some(sel) = operands(f, other, Select)
            && sel.len() >= 3
            && f.value_type(ValueId::new(sel[0])) == Some(TypeId::I1)
            && let Some((tc, _)) = const_int_of(f, ValueId::new(sel[1]))
            && let Some((fc, _)) = const_int_of(f, ValueId::new(sel[2]))
        {
            if (tc & 1) == 0 && (fc & 1) == 1 {
                byte_test = Some((ValueId::new(sel[0]), true));
                None
            } else if (tc & 1) == 1 && (fc & 1) == 0 {
                Some(ValueId::new(sel[0]))
            } else {
                return None;
            }
        } else if let Some(aops) = operands(f, other, And)
            && (const_int_of(f, ValueId::new(aops[1])).is_some_and(|(c, _)| c == 1)
                || const_int_of(f, ValueId::new(aops[0])).is_some_and(|(c, _)| c == 1))
        {
            let non_c = if const_int_of(f, ValueId::new(aops[1])).is_some_and(|(c, _)| c == 1) {
                ValueId::new(aops[0])
            } else {
                ValueId::new(aops[1])
            };
            if let Some(nops) = operands(f, non_c, Not) {
                byte_test = Some((ValueId::new(nops[0]), true));
            } else {
                byte_test = Some((non_c, false));
            }
            None
        } else if let Some(xops) = operands(f, other, Xor)
            && (const_int_of(f, ValueId::new(xops[1])).is_some_and(|(c, _)| c == 1)
                || const_int_of(f, ValueId::new(xops[0])).is_some_and(|(c, _)| c == 1))
        {
            let non_c = if const_int_of(f, ValueId::new(xops[1])).is_some_and(|(c, _)| c == 1) {
                ValueId::new(xops[0])
            } else {
                ValueId::new(xops[1])
            };
            byte_test = Some((non_c, true));
            None
        } else {
            return None;
        }
    } else {
        return None;
    };
    let raw_i1_live_out = if acc_ty == TypeId::I8
        && let Some(ext_ops) = operands(f, result_val, ZExt)
        && f.value_type(ValueId::new(ext_ops[0])) == Some(TypeId::I1)
    {
        Some(ValueId::new(ext_ops[0]))
    } else {
        None
    };

    let mut hoist_consts: Vec<InstId> = Vec::new();
    let exit_merge = if empty == exit {
        let result = f.blocks[exit.index()].first_inst;
        let phi = f.insts.get(result.index())?;
        if phi.op != Phi
            || f.insts.get(f.inst_links[result.index()].next.index())?.op == Phi
        {
            return None;
        }
        let inc_h = incoming(phi, h)?;
        let (live_v, result_ty) = if inc_h == result_val {
            (result_val, acc_ty)
        } else if raw_i1_live_out == Some(inc_h) {
            (inc_h, TypeId::I1)
        } else {
            return None;
        };
        if !live_outs_ok_with_hoistable_consts(
            f,
            h,
            &defs,
            uses,
            Some(live_v),
            true,
            Some(&mut hoist_consts),
        ) {
            return None;
        }
        ExitMerge::ExistingPhi { phi: result, result_ty }
    } else {
        // Zero-trip bypass was jump-threaded past `exit` (e.g., `range_metadata` / `assume`
        // proved `before -> ok_bb` directly). When `exit` has `h` as its sole predecessor
        // and no Phis/EH pad, we insert `Phi(h -> live_out, done -> bit)` at `exit`.
        if graph.preds(exit) != [h] {
            return None;
        }
        let first = f.blocks[exit.index()].first_inst;
        if first.is_invalid()
            || f.insts[first.index()].op == Phi
            || f.insts[first.index()].op.is_eh_pad()
        {
            return None;
        }
        if live_outs_ok_with_hoistable_consts(
            f,
            h,
            &defs,
            uses,
            Some(result_val),
            false,
            Some(&mut hoist_consts),
        ) {
            ExitMerge::InsertPhi { result_val, result_ty: acc_ty }
        } else if let Some(raw_i1) = raw_i1_live_out {
            hoist_consts.clear();
            if !live_outs_ok_with_hoistable_consts(
                f,
                h,
                &defs,
                uses,
                Some(raw_i1),
                false,
                Some(&mut hoist_consts),
            ) {
                return None;
            }
            ExitMerge::InsertPhi { result_val: raw_i1, result_ty: TypeId::I1 }
        } else {
            return None;
        }
    };

    let mut dag = LaneDagBuilder::new_for_arch(TypeId::I8, Arch::AArch64, false, vec![]);
    let load = dag.push_node(LaneNode::Load { base_idx: 0 });
    dag.cache.insert(byte.result, load);
    fn build_mask_ext(
        dag: &mut LaneDagBuilder,
        f: &Function,
        cond: ValueId,
        cursor: ValueId,
        defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<usize> {
        use Opcode::*;
        if depth > 20 {
            return None;
        }
        if let Some(&idx) = dag.mask_cache.get(&cond) {
            return Some(idx);
        }
        if let Some(sel) = operands(f, cond, Select)
            && sel.len() >= 3
            && f.value_type(cond) == Some(TypeId::I1)
        {
            let c = build_mask_ext(dag, f, ValueId::new(sel[0]), cursor, defs, depth + 1)?;
            let tv = ValueId::new(sel[1]);
            let fv = ValueId::new(sel[2]);
            let idx = if let Some((tc, _)) = const_int_of(f, tv) {
                let f_m = build_mask_ext(dag, f, fv, cursor, defs, depth + 1)?;
                if (tc & 1) == 1 {
                    dag.push_node(LaneNode::BinOp { op: Or, lhs: c, rhs: f_m })
                } else {
                    let nc = dag.push_node(LaneNode::UnOp { op: Not, src: c });
                    dag.push_node(LaneNode::BinOp { op: And, lhs: nc, rhs: f_m })
                }
            } else if let Some((fc, _)) = const_int_of(f, fv) {
                let t_m = build_mask_ext(dag, f, tv, cursor, defs, depth + 1)?;
                if (fc & 1) == 1 {
                    let nc = dag.push_node(LaneNode::UnOp { op: Not, src: c });
                    dag.push_node(LaneNode::BinOp { op: Or, lhs: nc, rhs: t_m })
                } else {
                    dag.push_node(LaneNode::BinOp { op: And, lhs: c, rhs: t_m })
                }
            } else {
                let t_m = build_mask_ext(dag, f, tv, cursor, defs, depth + 1)?;
                let f_m = build_mask_ext(dag, f, fv, cursor, defs, depth + 1)?;
                let ct = dag.push_node(LaneNode::BinOp { op: And, lhs: c, rhs: t_m });
                let nc = dag.push_node(LaneNode::UnOp { op: Not, src: c });
                let ncf = dag.push_node(LaneNode::BinOp { op: And, lhs: nc, rhs: f_m });
                dag.push_node(LaneNode::BinOp { op: Or, lhs: ct, rhs: ncf })
            };
            dag.mask_cache.insert(cond, idx);
            return Some(idx);
        }
        if let Some(n) = operands(f, cond, Not) && !n.is_empty() {
            let s = build_mask_ext(dag, f, ValueId::new(n[0]), cursor, defs, depth + 1)?;
            let idx = dag.push_node(LaneNode::UnOp { op: Not, src: s });
            dag.mask_cache.insert(cond, idx);
            return Some(idx);
        }
        if let Some(a) = operands(f, cond, And) && a.len() >= 2 {
            let l = build_mask_ext(dag, f, ValueId::new(a[0]), cursor, defs, depth + 1)?;
            let r = build_mask_ext(dag, f, ValueId::new(a[1]), cursor, defs, depth + 1)?;
            let idx = dag.push_node(LaneNode::BinOp { op: And, lhs: l, rhs: r });
            dag.mask_cache.insert(cond, idx);
            return Some(idx);
        }
        if let Some(o) = operands(f, cond, Or) && o.len() >= 2 {
            let l = build_mask_ext(dag, f, ValueId::new(o[0]), cursor, defs, depth + 1)?;
            let r = build_mask_ext(dag, f, ValueId::new(o[1]), cursor, defs, depth + 1)?;
            let idx = dag.push_node(LaneNode::BinOp { op: Or, lhs: l, rhs: r });
            dag.mask_cache.insert(cond, idx);
            return Some(idx);
        }
        if let Some(x) = operands(f, cond, Xor) && x.len() >= 2 {
            let (av, bv) = (ValueId::new(x[0]), ValueId::new(x[1]));
            let idx = if const_int_of(f, bv).is_some_and(|(c, _)| (c & 1) == 1) {
                let s = build_mask_ext(dag, f, av, cursor, defs, depth + 1)?;
                dag.push_node(LaneNode::UnOp { op: Not, src: s })
            } else if const_int_of(f, av).is_some_and(|(c, _)| (c & 1) == 1) {
                let s = build_mask_ext(dag, f, bv, cursor, defs, depth + 1)?;
                dag.push_node(LaneNode::UnOp { op: Not, src: s })
            } else {
                let l = build_mask_ext(dag, f, av, cursor, defs, depth + 1)?;
                let r = build_mask_ext(dag, f, bv, cursor, defs, depth + 1)?;
                dag.push_node(LaneNode::BinOp { op: Xor, lhs: l, rhs: r })
            };
            dag.mask_cache.insert(cond, idx);
            return Some(idx);
        }
        dag.build_mask(f, cond, cursor, defs, depth)
    }

    let build_i8_bool = |dag: &mut LaneDagBuilder, x: ValueId| -> Option<usize> {
        if f.value_type(x) == Some(TypeId::I1) {
            build_mask_ext(dag, f, x, cursor.result, &defs, 0)
        } else if let Some(z) = operands(f, x, ZExt)
            && f.value_type(ValueId::new(z[0])) == Some(TypeId::I1)
        {
            build_mask_ext(dag, f, ValueId::new(z[0]), cursor.result, &defs, 0)
        } else if let Some(select) = operands(f, x, Select)
            && let Some(z) = operands(f, ValueId::new(select[1]), ZExt)
            && let Some((otherwise, _)) = const_int_of(f, ValueId::new(select[2]))
        {
            let a = build_mask_ext(dag, f, ValueId::new(select[0]), cursor.result, &defs, 0)?;
            let b = build_mask_ext(dag, f, ValueId::new(z[0]), cursor.result, &defs, 0)?;
            if otherwise & 1 == 1 {
                let lhs = dag.push_node(LaneNode::UnOp { op: Not, src: a });
                Some(dag.push_node(LaneNode::BinOp {
                    op: Or,
                    lhs,
                    rhs: b,
                }))
            } else {
                Some(dag.push_node(LaneNode::BinOp {
                    op: And,
                    lhs: a,
                    rhs: b,
                }))
            }
        } else if let Some(select) = operands(f, x, Select)
            && let Some((then_c, _)) = const_int_of(f, ValueId::new(select[1]))
            && let Some(z) = operands(f, ValueId::new(select[2]), ZExt)
        {
            let a = build_mask_ext(dag, f, ValueId::new(select[0]), cursor.result, &defs, 0)?;
            let b = build_mask_ext(dag, f, ValueId::new(z[0]), cursor.result, &defs, 0)?;
            if then_c & 1 == 1 {
                Some(dag.push_node(LaneNode::BinOp {
                    op: Or,
                    lhs: a,
                    rhs: b,
                }))
            } else {
                let lhs = dag.push_node(LaneNode::UnOp { op: Not, src: a });
                Some(dag.push_node(LaneNode::BinOp {
                    op: And,
                    lhs,
                    rhs: b,
                }))
            }
        } else {
            let x = dag.build(f, x, cursor.result, &defs, 0)?;
            let one = dag.push_node(LaneNode::Const(1));
            let bit = dag.push_node(LaneNode::BinOp {
                op: And,
                lhs: x,
                rhs: one,
            });
            Some(dag.push_node(LaneNode::Cmp {
                pred: ICmpPred::Eq,
                ca: bit,
                cb: one,
            }))
        }
    };
    let mask = if let Some((x, inverted)) = byte_test {
        let m = build_i8_bool(&mut dag, x)?;
        if inverted {
            dag.push_node(LaneNode::UnOp { op: Not, src: m })
        } else {
            m
        }
    } else {
        let test = test?;
        // A conditional expression can select a byte before truncating to bool.
        let pred = operands(f, test, Not).map_or(test, |args| ValueId::new(args[0]));
        if let Some(args) = operands(f, pred, Trunc) {
            let idx = build_i8_bool(&mut dag, ValueId::new(args[0]))?;
            dag.mask_cache.insert(pred, idx);
        }
        build_mask_ext(&mut dag, f, test, cursor.result, &defs, 0)?
    };
    if dag.nodes.len() > 24 || !dag.bases.is_empty() {
        return None;
    }
    Some(Plan {
        before,
        header: h,
        exit,
        start,
        len,
        nodes: dag.nodes,
        mask,
        exit_merge,
        hoist_consts,
    })
}

pub(super) fn emit(f: &mut Function, p: Plan) {
    use Opcode::*;
    // Hoist any `ConstInt`/`ConstZero` values defined inside `p.header` that also had
    // external uses (e.g. GVN-merged into `p.exit`) into `p.before` before bypassing `p.header`.
    if !p.hoist_consts.is_empty() {
        let before_term = f.blocks[p.before.index()].last_inst;
        for ciid in p.hoist_consts {
            let old_val = f.insts[ciid.index()].result;
            let Some((cval, _)) = const_int_of(f, old_val) else {
                continue;
            };
            let Some(ty) = f.value_type(old_val) else {
                continue;
            };
            let new_val = if cval == 0 && f.insts[ciid.index()].op == ConstZero {
                let idx = f.insts.len() as u32;
                let nv = f.alloc_value(idx, ty, ValueFlags::NONE);
                f.insert_inst_before(
                    before_term,
                    Inst {
                        op: ConstZero,
                        flags: InstFlags::NONE,
                        result: nv,
                        ops_start: 0,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                nv
            } else {
                crate::passes::util::insert_const_int_before(f, before_term, ty, cval)
            };
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if bb == p.header {
                    continue;
                }
                let insts: Vec<InstId> = f.block_insts(bb).collect();
                for iid in insts {
                    crate::passes::util::replace_use_in_inst(f, iid, old_val, new_val);
                }
            }
        }
    }
    let guard = f.create_block();
    let body = f.create_block();
    let done = f.create_block();
    replace_terminator_target(f, p.before, p.header, guard);
    rename_phi_pred_in_block(f, p.header, p.before, guard);

    let inst = |f: &mut Function, bb, op, ty, args: &[u32]| {
        append_val_inst(f, bb, op, InstFlags::NONE, ty, args, 0)
    };
    let cmp = |f: &mut Function, bb, pred, a: ValueId, b: ValueId| {
        append_val_inst(
            f,
            bb,
            ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[a.raw(), b.raw()],
            pred as u16,
        )
    };
    let stride = append_const_int(f, guard, TypeId::I64, 16);
    let big = cmp(f, guard, ICmpPred::Uge, p.len, stride);
    let last = inst(f, guard, Sub, TypeId::I64, &[p.len.raw(), stride.raw()]);
    let zero = append_const_zero(f, guard, TypeId::I64);
    let init = append_const_zero(f, guard, V);
    let splats = precompute_splats(f, guard, V, &p.nodes);
    append_void_inst(
        f,
        guard,
        Branch,
        InstFlags::NONE,
        &[big.raw(), body.raw(), p.header.raw()],
        0,
    );

    let (off_phi, off) = append_phi(f, body, TypeId::I64, &[(guard, zero)]);
    let (acc_phi, acc) = append_phi(f, body, V, &[(guard, init)]);
    let ptr = inst(f, body, PtrOffset, TypeId::PTR, &[p.start.raw(), off.raw()]);
    let values = eval_lane_dag_chunk(f, body, V, 1, &p.nodes, &splats, &[ptr], &[], 0);
    let flags = inst(f, body, Or, V, &[acc.raw(), values[p.mask].raw()]);
    let step = inst(f, body, Add, TypeId::I64, &[off.raw(), stride.raw()]);
    let full = cmp(f, body, ICmpPred::Ult, step, last);
    let next = inst(
        f,
        body,
        Select,
        TypeId::I64,
        &[full.raw(), step.raw(), last.raw()],
    );
    let more = cmp(f, body, ICmpPred::Ne, off, last);
    append_void_inst(
        f,
        body,
        Branch,
        InstFlags::NONE,
        &[more.raw(), body.raw(), done.raw()],
        0,
    );
    add_phi_incoming(f, off_phi, body, next);
    add_phi_incoming(f, acc_phi, body, flags);

    let any = inst(f, done, VecReduceUMax, TypeId::I8, &[flags.raw()]);
    let out_ty = match p.exit_merge {
        ExitMerge::ExistingPhi { result_ty, .. } | ExitMerge::InsertPhi { result_ty, .. } => {
            result_ty
        }
    };
    let bit = if out_ty == TypeId::I1 {
        let z8 = append_const_zero(f, done, TypeId::I8);
        cmp(f, done, ICmpPred::Ne, any, z8)
    } else {
        let one = append_const_int(f, done, TypeId::I8, 1);
        inst(f, done, And, TypeId::I8, &[any.raw(), one.raw()])
    };
    append_void_inst(f, done, Jump, InstFlags::NONE, &[p.exit.raw()], 0);
    match p.exit_merge {
        ExitMerge::ExistingPhi { phi: result, .. } => {
            add_phi_incoming(f, result, done, bit);
        }
        ExitMerge::InsertPhi { result_val, result_ty } => {
            let first = f.blocks[p.exit.index()].first_inst;
            let (ops_start, ops_len) =
                f.push_operands(&[p.header.raw(), result_val.raw(), done.raw(), bit.raw()]);
            let phi_idx = f.insts.len() as u32;
            let phi_val = f.alloc_value(phi_idx, result_ty, ValueFlags::NONE);
            let phi_iid = f.insert_inst_before(
                first,
                Inst {
                    op: Phi,
                    flags: InstFlags::NONE,
                    result: phi_val,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            f.values[phi_val.index()].def = phi_iid.raw();
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if bb == p.header {
                    continue;
                }
                let insts: Vec<InstId> = f.block_insts(bb).collect();
                for iid in insts {
                    if iid == phi_iid {
                        continue;
                    }
                    crate::passes::util::replace_use_in_inst(f, iid, result_val, phi_val);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, DataSection, InterpConfig, ModuleBuilder};

    #[test]
    fn vectorizes_jump_threaded_zero_trip_byte_predicate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data = mb.add_data("ascii", 1, DataSection::Rodata, b"hello-world_1234567890!@".to_vec());
        let id = mb.declare_function("check_threaded", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let bb0 = b.create_block();
            let hdr = b.create_block();
            let exit = b.create_block();
            let ok = b.create_block();
            let bad = b.create_block();
            b.switch_to_block(bb0);
            let len = b.param(0);
            let start = b.addr_of_data(data);
            let end = b.ptr_offset(start, len);
            let z64 = b.const_int(TypeId::I64, 0);
            let one64 = b.const_int(TypeId::I64, 1);
            let z8 = b.const_int(TypeId::I8, 0);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c5e = b.const_int(TypeId::I8, 0x5e);
            let c9 = b.const_int(TypeId::I8, 9);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            // Jump-threaded: `is_empty` bypasses `exit` directly to `ok`.
            b.branch(is_empty, ok, hdr);

            b.switch_to_block(hdr);
            let (cp, cur) = b.phi(TypeId::PTR, &[(bb0, start)]);
            let (ap, acc) = b.phi(TypeId::I8, &[(bb0, z8)]);
            let ch = b.load(cur, TypeId::I8, 1);
            let diff = b.binop(Opcode::Sub, InstFlags::NONE, ch, c20);
            let hi = b.icmp(ICmpPred::Ugt, diff, c5e);
            let is_tab = b.icmp(ICmpPred::Eq, ch, c9);
            let is_tab_u8 = b.cast(Opcode::ZExt, is_tab, TypeId::I8);
            let one8 = b.const_int(TypeId::I8, 1);
            let valid_u8 = b.select(hi, is_tab_u8, one8);
            let valid_i1 = b.cast(Opcode::Trunc, valid_u8, TypeId::I1);
            let invalid_i1 = b.unop(Opcode::Not, InstFlags::NONE, valid_i1);
            let acc_i1 = b.cast(Opcode::Trunc, acc, TypeId::I1);
            let or_i1 = b.binop(Opcode::Or, InstFlags::NONE, acc_i1, invalid_i1);
            let next_acc = b.cast(Opcode::ZExt, or_i1, TypeId::I8);
            let next_cur = b.ptr_offset(cur, one64);
            b.add_phi_incoming(cp, hdr, next_cur);
            b.add_phi_incoming(ap, hdr, next_acc);
            let more = b.icmp(ICmpPred::Ne, next_cur, end);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let fail = b.icmp(ICmpPred::Ne, next_acc, z8);
            b.branch(fail, bad, ok);

            b.switch_to_block(ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bad);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for n in [0u64, 5, 16, 24] {
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                id,
                &[wz_ir::InterpValue::i64(n as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecReduceUMax),
                "jump-threaded byte_predicate must vectorize (n={n})"
            );
        }
    }

    #[test]
    fn vectorizes_licm_preheader_and_flagged_byte_predicate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data = mb.add_data("ascii2", 1, DataSection::Rodata, b"session=1234567890; lang=en".to_vec());
        let id = mb.declare_function("check_ph", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let bb0 = b.create_block();
            let ph = b.create_block();
            let hdr = b.create_block();
            let exit = b.create_block();
            let ok = b.create_block();
            let bad = b.create_block();
            b.switch_to_block(bb0);
            let len = b.param(0);
            let start = b.addr_of_data(data);
            let end = b.ptr_offset(start, len);
            let z64 = b.const_int(TypeId::I64, 0);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            b.branch(is_empty, ok, ph);

            // Dedicated Jump-terminated LICM preheader.
            b.switch_to_block(ph);
            let one64 = b.const_int(TypeId::I64, 1);
            let z8 = b.const_int(TypeId::I8, 0);
            let one8 = b.const_int(TypeId::I8, 1);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c5e = b.const_int(TypeId::I8, 0x5e);
            let c9 = b.const_int(TypeId::I8, 9);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (cp, cur) = b.phi(TypeId::PTR, &[(ph, start)]);
            let (ap, acc) = b.phi(TypeId::I8, &[(ph, z8)]);
            let ch = b.load(cur, TypeId::I8, 1);
            let diff = b.binop(Opcode::Sub, InstFlags::NUW, ch, c20);
            let hi = b.icmp(ICmpPred::Ugt, diff, c5e);
            let is_tab = b.icmp(ICmpPred::Eq, ch, c9);
            let is_tab_u8 = b.cast(Opcode::ZExt, is_tab, TypeId::I8);
            let valid_u8 = b.select(hi, is_tab_u8, one8);
            let inv_u8 = b.unop(Opcode::Not, InstFlags::NONE, valid_u8);
            let invalid_bit = b.binop(Opcode::And, InstFlags::NONE, inv_u8, one8);
            let next_acc = b.binop(Opcode::Or, InstFlags::NONE, acc, invalid_bit);
            let next_cur = b.ptr_offset(cur, one64);
            b.add_phi_incoming(cp, hdr, next_cur);
            b.add_phi_incoming(ap, hdr, next_acc);
            let more = b.icmp(ICmpPred::Ne, next_cur, end);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let fail = b.icmp(ICmpPred::Ne, next_acc, z8);
            b.branch(fail, bad, ok);

            b.switch_to_block(ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bad);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for n in [0u64, 7, 16, 27] {
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                id,
                &[wz_ir::InterpValue::i64(n as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecReduceUMax),
                "LICM preheader + NUW byte_predicate must vectorize (n={n})"
            );
        }
    }

    #[test]
    fn vectorizes_i1_acc_byte_predicate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data = mb.add_data(
            "hdrval",
            1,
            DataSection::Rodata,
            b"session=1234567890;\tlang=en".to_vec(),
        );
        let id = mb.declare_function(
            "check_i1_acc",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(id);
            let bb0 = b.create_block();
            let ph = b.create_block();
            let hdr = b.create_block();
            let exit = b.create_block();
            let ok = b.create_block();
            let bad = b.create_block();
            b.switch_to_block(bb0);
            let len = b.param(0);
            let start = b.addr_of_data(data);
            let end = b.ptr_offset(start, len);
            let z64 = b.const_int(TypeId::I64, 0);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            b.branch(is_empty, ok, ph);

            b.switch_to_block(ph);
            let one64 = b.const_int(TypeId::I64, 1);
            let z1 = b.const_int(TypeId::I1, 0);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c5e = b.const_int(TypeId::I8, 0x5e);
            let c9 = b.const_int(TypeId::I8, 9);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (cp, cur) = b.phi(TypeId::PTR, &[(ph, start)]);
            let (ap, acc) = b.phi(TypeId::I1, &[(ph, z1)]);
            let ch = b.load(cur, TypeId::I8, 1);
            let diff = b.binop(Opcode::Sub, InstFlags::NONE, ch, c20);
            let in_vis = b.icmp(ICmpPred::Ule, diff, c5e);
            let is_tab = b.icmp(ICmpPred::Eq, ch, c9);
            let valid = b.binop(Opcode::Or, InstFlags::NONE, in_vis, is_tab);
            let invalid = b.unop(Opcode::Not, InstFlags::NONE, valid);
            let next_acc = b.binop(Opcode::Or, InstFlags::NONE, acc, invalid);
            let next_cur = b.ptr_offset(cur, one64);
            b.add_phi_incoming(cp, hdr, next_cur);
            b.add_phi_incoming(ap, hdr, next_acc);
            let more = b.icmp(ICmpPred::Ne, next_cur, end);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            b.branch(next_acc, bad, ok);

            b.switch_to_block(ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bad);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for n in [0u64, 5, 16, 27] {
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                id,
                &[wz_ir::InterpValue::i64(n as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecReduceUMax),
                "I1-accumulated byte_predicate must vectorize (n={n})"
            );
        }
    }

    #[test]
    fn vectorizes_jump_threaded_byte_predicate_with_shared_const_live_out() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data = mb.add_data(
            "hdr_cookie",
            1,
            DataSection::Rodata,
            b"lang=en; session=987654321; tenant=acme".to_vec(),
        );
        let id = mb.declare_function(
            "check_shared_const",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(id);
            let bb0 = b.create_block();
            let hdr = b.create_block();
            let exit = b.create_block();
            let ok = b.create_block();
            let bad = b.create_block();
            b.switch_to_block(bb0);
            let len = b.param(0);
            let start = b.addr_of_data(data);
            let end = b.ptr_offset(start, len);
            let z64 = b.const_int(TypeId::I64, 0);
            let z8 = b.const_int(TypeId::I8, 0);
            let one64 = b.const_int(TypeId::I64, 1);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c5e = b.const_int(TypeId::I8, 0x5e);
            let c9 = b.const_int(TypeId::I8, 9);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            b.branch(is_empty, ok, hdr);

            b.switch_to_block(hdr);
            let (cp, cur) = b.phi(TypeId::PTR, &[(bb0, start)]);
            let (ap, acc) = b.phi(TypeId::I8, &[(bb0, z8)]);
            let ch = b.load(cur, TypeId::I8, 1);
            let diff = b.binop(Opcode::Sub, InstFlags::NONE, ch, c20);
            let in_vis = b.icmp(ICmpPred::Ule, diff, c5e);
            let is_tab = b.icmp(ICmpPred::Eq, ch, c9);
            let valid = b.binop(Opcode::Or, InstFlags::NONE, in_vis, is_tab);
            let valid_u8 = b.cast(Opcode::ZExt, valid, TypeId::I8);
            let inv_u8 = b.unop(Opcode::Not, InstFlags::NONE, valid_u8);
            // Constant `one8` defined inside `hdr` and GVN-reused in `exit`!
            let one8 = b.const_int(TypeId::I8, 1);
            let invalid_bit = b.binop(Opcode::And, InstFlags::NONE, inv_u8, one8);
            let next_acc = b.binop(Opcode::Or, InstFlags::NONE, acc, invalid_bit);
            let next_cur = b.ptr_offset(cur, one64);
            b.add_phi_incoming(cp, hdr, next_cur);
            b.add_phi_incoming(ap, hdr, next_acc);
            let more = b.icmp(ICmpPred::Ne, next_cur, end);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let bit = b.binop(Opcode::And, InstFlags::NONE, next_acc, one8);
            let fail = b.icmp(ICmpPred::Ne, bit, z8);
            b.branch(fail, bad, ok);

            b.switch_to_block(ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bad);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for n in [0u64, 7, 16, 39] {
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                id,
                &[wz_ir::InterpValue::i64(n as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecReduceUMax),
                "jump-threaded byte_predicate with shared const live-out must vectorize (n={n})"
            );
        }
    }

    #[test]
    fn vectorizes_jump_threaded_byte_predicate_with_i1_live_out_from_i8_acc() {
        // Exact IR shape of `http::HeaderValue::to_str` (`cookies0EE11spec_extend` bb24/bb25):
        // `acc: i8 = phi(0, zext(next_i1))`, while `exit` branches directly on `next_i1: i1`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut bytes = b"session=1234567890; path=/api/v1/items".to_vec();
        bytes.push(0x01);
        let data = mb.add_data("cookie_hdr", 1, DataSection::Rodata, bytes);
        let id = mb.declare_function(
            "check_cookie_hdr_i1_liveout",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(id);
            let bb0 = b.create_block();
            let hdr = b.create_block();
            let exit = b.create_block();
            let ok = b.create_block();
            let bad = b.create_block();
            b.switch_to_block(bb0);
            let len = b.param(0);
            let start = b.addr_of_data(data);
            let end = b.ptr_offset(start, len);
            let z64 = b.const_int(TypeId::I64, 0);
            let z8 = b.const_zero(TypeId::I8);
            let one64 = b.const_int(TypeId::I64, 1);
            let c20 = b.const_int(TypeId::I8, 32);
            let c5e = b.const_int(TypeId::I8, 94);
            let c9 = b.const_int(TypeId::I8, 9);
            let is_empty = b.icmp(ICmpPred::Eq, len, z64);
            b.branch(is_empty, ok, hdr);

            b.switch_to_block(hdr);
            let (cp, cur) = b.phi(TypeId::PTR, &[(bb0, start)]);
            let (ap, acc) = b.phi(TypeId::I8, &[(bb0, z8)]);
            let ch = b.load(cur, TypeId::I8, 1);
            let next_cur = b.ptr_offset(cur, one64);
            let diff = b.binop(Opcode::Sub, InstFlags::NONE, ch, c20);
            let is_tab = b.icmp(ICmpPred::Eq, ch, c9);
            let in_vis = b.icmp(ICmpPred::Ule, diff, c5e);
            let valid = b.binop(Opcode::Or, InstFlags::NONE, in_vis, is_tab);
            let invalid = b.unop(Opcode::Not, InstFlags::NONE, valid);
            let acc_i1 = b.cast(Opcode::Trunc, acc, TypeId::I1);
            let next_i1 = b.binop(Opcode::Or, InstFlags::NONE, acc_i1, invalid);
            let next_i8 = b.cast(Opcode::ZExt, next_i1, TypeId::I8);
            b.add_phi_incoming(cp, hdr, next_cur);
            b.add_phi_incoming(ap, hdr, next_i8);
            let done = b.icmp(ICmpPred::Eq, next_cur, end);
            b.branch(done, exit, hdr);

            b.switch_to_block(exit);
            b.branch(next_i1, bad, ok);

            b.switch_to_block(ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(bad);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for n in [0u64, 7, 16, 38, 39] {
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                id,
                &[wz_ir::InterpValue::i64(n as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecReduceUMax),
                "jump-threaded byte_predicate with I1 live-out from I8 acc must vectorize (n={n})"
            );
        }
    }
}
