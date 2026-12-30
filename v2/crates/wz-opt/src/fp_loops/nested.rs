//! Batch adjacent iterations around a pure counted FP recurrence.
//! Each SIMD lane advances one recurrence. The latch folds the completed
//! terms into a scalar in order or writes one result per input element.
//! A range guard retains the original loop for aliases and short inputs.
use super::strict_vec::{fp_op_arity, is_strict_f64_vec_op};
use super::*;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, insert_const_int_before, rename_phi_pred, replace_terminator_target,
};
use wz_ir::ConstData;
const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;
const V: TypeId = TypeId::V128_F64;
const MASK: TypeId = TypeId::V128_I64;
const BIT: TypeId = TypeId::I1;

fn clone_const_before(f: &mut Function, pos: InstId, orig: Inst, ty: TypeId) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    f.insert_inst_before(
        pos,
        Inst {
            op: orig.op,
            flags: InstFlags::NONE,
            aux: 0,
            result,
            ops_start: orig.ops_start,
            ops_len: 0,
        },
    );
    result
}

fn emit_store_before(f: &mut Function, pos: InstId, ptr: ValueId, val: ValueId) {
    let (ops_start, ops_len) = f.push_operands(&[ptr.raw(), val.raw(), 8]);
    f.insert_inst_before(
        pos,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
        },
    );
}

fn append_term(f: &mut Function, bb: BlockId, op: Opcode, args: &[u32]) -> InstId {
    let (ops_start, ops_len) = f.push_operands(args);
    f.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
        },
    )
}

fn set_branch_cond(f: &mut Function, term: InstId, cond: ValueId) {
    f.operand_pool[f.insts[term.index()].ops_start as usize] = cond.raw();
}

fn is_add_one(f: &Function, v: ValueId, iv: ValueId) -> bool {
    let Some(i) = def(f, v) else { return false };
    if i.op != Opcode::Add {
        return false;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return false;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let one = |x| const_int_of(f, x).is_some_and(|(n, _)| n == 1);
    (a == iv && one(b)) || (b == iv && one(a))
}

fn is_scaled_8(f: &Function, v: ValueId, iv: ValueId) -> bool {
    let Some(i) = def(f, v) else { return false };
    let &[a, b] = f.inst_raw_operands(&i) else {
        return false;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    match i.op {
        Opcode::Shl => a == iv && const_int_of(f, b) == Some((3, 64)),
        Opcode::Mul => {
            (a == iv && const_int_of(f, b) == Some((8, 64)))
                || (b == iv && const_int_of(f, a) == Some((8, 64)))
        }
        _ => false,
    }
}

fn match_counted_lt(
    f: &Function,
    cond: ValueId,
    next: ValueId,
    cont_on_true: bool,
    allow_ne: bool,
) -> Option<ValueId> {
    let cmp = def(f, cond)?;
    if cmp.op != Opcode::ICmp || cmp.flags != InstFlags::NONE {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let &[a, b] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let (eff_pred, limit) = if a == next {
        (pred, b)
    } else if b == next {
        let swapped = match pred {
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            other => other,
        };
        (swapped, a)
    } else {
        return None;
    };
    let ok = if cont_on_true {
        matches!(eff_pred, ICmpPred::Slt | ICmpPred::Ult) || (allow_ne && eff_pred == ICmpPred::Ne)
    } else {
        matches!(eff_pred, ICmpPred::Sge | ICmpPred::Uge) || (allow_ne && eff_pred == ICmpPred::Eq)
    };
    (ok && matches!(f.value_type(limit), Some(I | TypeId::I32))).then_some(limit)
}

enum VecOp {
    Fp {
        res: ValueId,
        op: Opcode,
        args: Vec<ValueId>,
    },
    FCmp {
        res: ValueId,
        pred: u16,
        a: ValueId,
        b: ValueId,
    },
    Select {
        res: ValueId,
        cond: ValueId,
        t: ValueId,
        fv: ValueId,
    },
}

enum HdrOp {
    IvToFp {
        res: ValueId,
        op: Opcode,
    },
    StreamLoad {
        res: ValueId,
        base: ValueId,
        deferred: bool,
    },
    Vec(VecOp),
    ScalarFpToInt {
        res: ValueId,
        op: Opcode,
        src: ValueId,
    },
    ScalarIntToFp {
        res: ValueId,
        op: Opcode,
        src: ValueId,
    },
}

struct UniformPhi {
    res: ValueId,
    ty: TypeId,
    init: ValueId,
    back: ValueId,
}
struct VaryingPhi {
    res: ValueId,
    init: ValueId,
    back: ValueId,
}
struct InvSetupOp {
    res: ValueId,
    op: Opcode,
    ty: TypeId,
    args: Vec<ValueId>,
    aux: u16,
}
enum InnerOp {
    Uniform { inst: Inst, ty: TypeId },
    Vec(VecOp),
}

struct NestedPlan {
    pre: BlockId,
    outer_hdr: BlockId,
    outer_exit: BlockId,
    j_iv: ValueId,
    limit_j: ValueId,
    limit_j_const: Option<u128>,
    inner_cond: ValueId,
    inner_cont_true: bool,
    inner_limit_guard: Option<(u128, ValueId)>,
    local_consts: Vec<(ValueId, Inst, TypeId)>,
    inv_setup: Vec<InvSetupOp>,
    stream_bases: Vec<ValueId>,
    hdr_ops: Vec<HdrOp>,
    uniform_phis: Vec<UniformPhi>,
    varying_phis: Vec<VaryingPhi>,
    inner_ops: Vec<InnerOp>,
    latch_ops: Vec<VecOp>,
    dst_ptr: ValueId,
    // A scalar fold records the op and which operand is loop-carried.
    // Otherwise the destination is a contiguous output stream.
    reduction: Option<(Opcode, bool)>,
    output: ValueId,
}

fn parse_vec_op(
    inst: Inst,
    ty: TypeId,
    args: &[ValueId],
    var_i1: &FxHashSet<ValueId>,
    ok_f64: impl Fn(ValueId) -> bool,
) -> Option<VecOp> {
    if inst.flags != InstFlags::NONE {
        return None;
    }
    match inst.op {
        op if is_strict_f64_vec_op(op) && ty == F && args.len() == fp_op_arity(op) => {
            args.iter().all(|&v| ok_f64(v)).then(|| VecOp::Fp {
                res: inst.result,
                op,
                args: args.to_vec(),
            })
        }
        Opcode::FCmp if ty == BIT && args.len() == 2 && ok_f64(args[0]) && ok_f64(args[1]) => {
            Some(VecOp::FCmp {
                res: inst.result,
                pred: inst.aux,
                a: args[0],
                b: args[1],
            })
        }
        Opcode::Select
            if ty == F
                && args.len() == 3
                && var_i1.contains(&args[0])
                && ok_f64(args[1])
                && ok_f64(args[2]) =>
        {
            Some(VecOp::Select {
                res: inst.result,
                cond: args[0],
                t: args[1],
                fv: args[2],
            })
        }
        _ => None,
    }
}

fn vec_op_uses(op: &VecOp, out: &mut FxHashSet<ValueId>) {
    match op {
        VecOp::Fp { args, .. } => out.extend(args.iter().copied()),
        VecOp::FCmp { a, b, .. } => out.extend([*a, *b]),
        VecOp::Select { cond, t, fv, .. } => out.extend([*cond, *t, *fv]),
    }
}

fn is_pure_uniform_inner_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FCmp
    )
}

fn analyze_nested(
    f: &Function,
    g: &CfgInfo,
    dom: &DomTree,
    inner: &LoopInfo,
    outer: &LoopInfo,
) -> Option<NestedPlan> {
    if inner.blocks.len() != 1
        || inner.latches != [inner.header]
        || outer.blocks.len() != 3
        || outer.latches.len() != 1
        || outer.children != [inner.id]
    {
        return None;
    }
    let (outer_hdr, inner_bb, outer_latch) = (outer.header, inner.header, outer.latches[0]);
    if outer_hdr == inner_bb
        || outer_hdr == outer_latch
        || inner_bb == outer_latch
        || outer
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].cold || f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    if g.preds(outer_hdr).len() != 2 || !g.preds(outer_hdr).contains(&outer_latch) {
        return None;
    }
    let pre = *g.preds(outer_hdr).iter().find(|&&b| b != outer_latch)?;
    if outer.blocks.contains(&pre)
        || f.blocks[pre.index()].region.is_valid()
        || !dom.dominates(pre, outer_hdr)
    {
        return None;
    }
    let pre_term = f.blocks[pre.index()].last_inst;
    if !pre_term.is_valid() {
        return None;
    }
    match f.insts[pre_term.index()].op {
        Opcode::Jump => {}
        Opcode::Branch => {
            let ops = f.inst_raw_operands(&f.insts[pre_term.index()]);
            if ops.len() < 3 || ops[1] == ops[2] {
                return None;
            }
        }
        _ => return None,
    }
    let hdr_term = f.insts[f.blocks[outer_hdr.index()].last_inst.index()];
    if hdr_term.op != Opcode::Jump || f.inst_raw_operands(&hdr_term) != [inner_bb.raw()] {
        return None;
    }
    if g.preds(inner_bb).len() != 2
        || !g.preds(inner_bb).contains(&outer_hdr)
        || !g.preds(inner_bb).contains(&inner_bb)
        || g.preds(outer_latch) != [inner_bb]
    {
        return None;
    }
    let inner_term = f.insts[f.blocks[inner_bb.index()].last_inst.index()];
    let &[ic, it, ie] = f.inst_raw_operands(&inner_term) else {
        return None;
    };
    if inner_term.op != Opcode::Branch {
        return None;
    }
    let inner_cond = ValueId::new(ic);
    let inner_cont_true = if BlockId::new(it) == inner_bb && BlockId::new(ie) == outer_latch {
        true
    } else if BlockId::new(ie) == inner_bb && BlockId::new(it) == outer_latch {
        false
    } else {
        return None;
    };
    let latch_term = f.insts[f.blocks[outer_latch.index()].last_inst.index()];
    let &[oc, ot, oe] = f.inst_raw_operands(&latch_term) else {
        return None;
    };
    if latch_term.op != Opcode::Branch {
        return None;
    }
    let outer_cond = ValueId::new(oc);
    let (outer_cont_true, outer_exit) =
        if BlockId::new(ot) == outer_hdr && !outer.blocks.contains(&BlockId::new(oe)) {
            (true, BlockId::new(oe))
        } else if BlockId::new(oe) == outer_hdr && !outer.blocks.contains(&BlockId::new(ot)) {
            (false, BlockId::new(ot))
        } else {
            return None;
        };
    let exit_first = f.blocks[outer_exit.index()].first_inst;
    if f.blocks[outer_exit.index()].region.is_valid()
        || (exit_first.is_valid() && f.insts[exit_first.index()].op == Opcode::Phi)
    {
        return None;
    }
    let outside = |v: ValueId| -> bool {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !outer.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let dom_pre = |v: ValueId| -> bool {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || dom.dominates(f.inst_links[m.def as usize].block, pre)
        })
    };
    let hdr_ids: Vec<InstId> = f.block_insts(outer_hdr).take(49).collect();
    let inner_ids: Vec<InstId> = f.block_insts(inner_bb).take(33).collect();
    let latch_ids: Vec<InstId> = f.block_insts(outer_latch).take(25).collect();
    if hdr_ids.len() > 48 || inner_ids.len() > 32 || latch_ids.len() > 24 {
        return None;
    }
    let j_phi = f.insts[hdr_ids[0].index()];
    if j_phi.op != Opcode::Phi
        || (hdr_ids.len() > 1 && f.insts[hdr_ids[1].index()].op == Opcode::Phi)
        || f.value_type(j_phi.result) != Some(I)
    {
        return None;
    }
    let j_iv = j_phi.result;
    if const_int_of(f, incoming(f, j_phi, pre)?) != Some((0, 64)) {
        return None;
    }
    let j_next = incoming(f, j_phi, outer_latch)?;
    if !is_add_one(f, j_next, j_iv) {
        return None;
    }
    let limit_j = match_counted_lt(f, outer_cond, j_next, outer_cont_true, false)?;
    let limit_j_const = if let Some((c, 64)) = const_int_of(f, limit_j) {
        if !(4..=1_048_576).contains(&(c as i64)) {
            return None;
        }
        Some(c)
    } else {
        if !outside(limit_j) || !dom_pre(limit_j) {
            return None;
        }
        None
    };
    let mut local_consts = Vec::new();
    let mut local_const_set = FxHashSet::default();
    let mut inv_addr_ops = Vec::new();
    let mut inv_addr_set = FxHashSet::default();
    let mut hdr_var_f64 = FxHashSet::default();
    let mut hdr_var_i1 = FxHashSet::default();
    let mut hdr_var_i64 = FxHashSet::default();
    let mut j_scaled = FxHashSet::default();
    let mut stream_ptrs = FxHashMap::default();
    let mut stream_bases = Vec::new();
    let mut hdr_ops = Vec::new();
    let is_ext =
        |v: ValueId, lcs: &FxHashSet<ValueId>| lcs.contains(&v) || (outside(v) && dom_pre(v));
    for &id in &hdr_ids[1..hdr_ids.len() - 1] {
        let inst = f.insts[id.index()];
        if inst.result == j_next || inst.result == outer_cond {
            continue;
        }
        let ty = f.value_type(inst.result)?;
        let ops = f.inst_raw_operands(&inst);
        if matches!(
            inst.op,
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero
        ) {
            local_consts.push((inst.result, inst, ty));
            local_const_set.insert(inst.result);
            continue;
        }
        if is_scaled_8(f, inst.result, j_iv) {
            j_scaled.insert(inst.result);
            continue;
        }
        if inst.op == Opcode::PtrOffset && ops.len() == 2 {
            let (base, off) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if j_scaled.contains(&off)
                && (is_ext(base, &local_const_set) || inv_addr_set.contains(&base))
            {
                stream_ptrs.insert(inst.result, base);
                continue;
            }
        }
        if matches!(
            inst.op,
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl | Opcode::PtrOffset
        ) && ops.iter().all(|&w| {
            let v = ValueId::new(w);
            is_ext(v, &local_const_set) || inv_addr_set.contains(&v)
        }) {
            let args = ops.iter().map(|&w| ValueId::new(w)).collect();
            inv_addr_ops.push(InvSetupOp {
                res: inst.result,
                op: inst.op,
                ty,
                args,
                aux: inst.aux,
            });
            inv_addr_set.insert(inst.result);
            continue;
        }
        if inst.op == Opcode::Load && inst.flags == InstFlags::NONE && ty == F {
            let &[ptr, 8] = ops else { return None };
            let &base = stream_ptrs.get(&ValueId::new(ptr))?;
            if !stream_bases.contains(&base) {
                if stream_bases.len() >= 4 {
                    return None;
                }
                stream_bases.push(base);
            }
            hdr_ops.push(HdrOp::StreamLoad {
                res: inst.result,
                base,
                deferred: false,
            });
            hdr_var_f64.insert(inst.result);
            continue;
        }
        if inst.flags != InstFlags::NONE {
            return None;
        }
        let args: Vec<ValueId> = ops.iter().map(|&w| ValueId::new(w)).collect();
        if matches!(inst.op, Opcode::SIToFP | Opcode::UIToFP) && ty == F && args.len() == 1 {
            if args[0] == j_iv {
                hdr_ops.push(HdrOp::IvToFp {
                    res: inst.result,
                    op: inst.op,
                });
            } else if hdr_var_i64.contains(&args[0]) {
                hdr_ops.push(HdrOp::ScalarIntToFp {
                    res: inst.result,
                    op: inst.op,
                    src: args[0],
                });
            } else {
                return None;
            }
            hdr_var_f64.insert(inst.result);
        } else if matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat)
            && ty == I
            && args.len() == 1
            && hdr_var_f64.contains(&args[0])
        {
            hdr_ops.push(HdrOp::ScalarFpToInt {
                res: inst.result,
                op: inst.op,
                src: args[0],
            });
            hdr_var_i64.insert(inst.result);
        } else {
            let vop = parse_vec_op(inst, ty, &args, &hdr_var_i1, |v| {
                hdr_var_f64.contains(&v)
                    || (is_ext(v, &local_const_set) && f.value_type(v) == Some(F))
            })?;
            if matches!(vop, VecOp::FCmp { .. }) {
                hdr_var_i1.insert(inst.result);
            } else {
                hdr_var_f64.insert(inst.result);
            }
            hdr_ops.push(HdrOp::Vec(vop));
        }
    }
    let mut raw_inner_phis = Vec::new();
    let mut inner_body_start = 0usize;
    for (k, &id) in inner_ids.iter().enumerate() {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi {
            inner_body_start = k;
            break;
        }
        if inst.ops_len != 4 {
            return None;
        }
        let ty = f.value_type(inst.result)?;
        if !matches!(ty, I | TypeId::I32 | F) {
            return None;
        }
        raw_inner_phis.push((
            inst.result,
            ty,
            incoming(f, inst, outer_hdr)?,
            incoming(f, inst, inner_bb)?,
        ));
    }
    if raw_inner_phis.is_empty() || inner_body_start + 1 >= inner_ids.len() {
        return None;
    }
    let inner_body = &inner_ids[inner_body_start..inner_ids.len() - 1];
    let mut varying: FxHashSet<ValueId> = hdr_var_f64
        .iter()
        .copied()
        .chain(hdr_var_i1.iter().copied())
        .collect();
    for &(res, ty, init, _) in &raw_inner_phis {
        if ty == F && hdr_var_f64.contains(&init) {
            varying.insert(res);
        } else if !is_ext(init, &local_const_set) {
            return None;
        }
    }
    for _ in 0..=raw_inner_phis.len() {
        let mut grew = false;
        for &id in inner_body {
            let inst = f.insts[id.index()];
            if matches!(
                inst.op,
                Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero
            ) {
                continue;
            }
            let mut any_var = false;
            for_each_inst_value_use(f, &inst, |v| any_var |= varying.contains(&v));
            if any_var && inst.result.is_valid() {
                grew |= varying.insert(inst.result);
            }
        }
        for &(res, ty, _, back) in &raw_inner_phis {
            if varying.contains(&back) {
                if ty != F {
                    return None;
                }
                grew |= varying.insert(res);
            }
        }
        if !grew {
            break;
        }
    }
    if varying.contains(&inner_cond) {
        return None;
    }
    let mut uniform_phis = Vec::new();
    let mut varying_phis = Vec::new();
    let mut uniform_vals = FxHashSet::default();
    let mut inner_var_f64 = hdr_var_f64;
    let mut inner_var_i1 = hdr_var_i1;
    let mut inner_limit_guard = None;
    let mut found_counted_iv = false;
    for &(res, ty, init, back) in &raw_inner_phis {
        if varying.contains(&res) {
            varying_phis.push(VaryingPhi { res, init, back });
            inner_var_f64.insert(res);
        } else {
            uniform_phis.push(UniformPhi {
                res,
                ty,
                init,
                back,
            });
            uniform_vals.insert(res);
            if matches!(ty, I | TypeId::I32)
                && is_add_one(f, back, res)
                && let Some((s_bits, _)) = const_int_of(f, init)
                && (0..=1_000_000).contains(&(s_bits as i64))
                && let Some(lim) = match_counted_lt(f, inner_cond, back, inner_cont_true, true)
            {
                if let Some((l_bits, _)) = const_int_of(f, lim) {
                    if ((s_bits as i64) + 1..=1_000_000).contains(&(l_bits as i64)) {
                        found_counted_iv = true;
                    }
                } else if ty == I && outside(lim) && dom_pre(lim) {
                    inner_limit_guard = Some((s_bits, lim));
                    found_counted_iv = true;
                }
            }
        }
    }
    if !found_counted_iv || !(1..=4).contains(&varying_phis.len()) {
        return None;
    }
    let mut inner_ops = Vec::new();
    let mut has_heavy_inner = false;
    for &id in inner_body {
        let inst = f.insts[id.index()];
        let ty = f.value_type(inst.result)?;
        if matches!(
            inst.op,
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero
        ) {
            local_consts.push((inst.result, inst, ty));
            local_const_set.insert(inst.result);
            continue;
        }
        if !varying.contains(&inst.result) {
            if inst.flags != InstFlags::NONE || !is_pure_uniform_inner_op(inst.op) {
                return None;
            }
            let mut ok = true;
            for_each_inst_value_use(f, &inst, |v| {
                ok &= uniform_vals.contains(&v) || is_ext(v, &local_const_set)
            });
            if !ok {
                return None;
            }
            inner_ops.push(InnerOp::Uniform { inst, ty });
            uniform_vals.insert(inst.result);
            continue;
        }
        let args: Vec<ValueId> = f
            .inst_raw_operands(&inst)
            .iter()
            .map(|&w| ValueId::new(w))
            .collect();
        let vop = parse_vec_op(inst, ty, &args, &inner_var_i1, |v| {
            inner_var_f64.contains(&v)
                || ((uniform_vals.contains(&v) || is_ext(v, &local_const_set))
                    && f.value_type(v) == Some(F))
        })?;
        has_heavy_inner |= matches!(
            vop,
            VecOp::Fp {
                op: Opcode::FDiv | Opcode::FSqrt | Opcode::FMul,
                ..
            }
        );
        if matches!(vop, VecOp::FCmp { .. }) {
            inner_var_i1.insert(inst.result);
        } else {
            inner_var_f64.insert(inst.result);
        }
        inner_ops.push(InnerOp::Vec(vop));
    }
    if !has_heavy_inner {
        return None;
    }
    let uses = crate::passes::util::value_use_counts(f);
    let mut lcssa = FxHashMap::default();
    let mut latch_var_f64 = inner_var_f64;
    let mut latch_var_i1 = inner_var_i1;
    let mut latch_ops = Vec::new();
    let mut loaded_acc: Option<(ValueId, ValueId)> = None;
    let mut reduced: Option<(ValueId, Opcode, ValueId, bool)> = None;
    let mut stored: Option<(ValueId, ValueId)> = None;
    for &id in &latch_ids[..latch_ids.len() - 1] {
        let inst = f.insts[id.index()];
        if inst.op == Opcode::Phi {
            let v = incoming(f, inst, inner_bb)?;
            if inst.ops_len != 2 {
                return None;
            }
            lcssa.insert(inst.result, v);
            continue;
        }
        if inst.result == j_next || inst.result == outer_cond {
            continue;
        }
        let ops = f.inst_raw_operands(&inst);
        let unwrap = |raw: u32| {
            let v = ValueId::new(raw);
            lcssa.get(&v).copied().unwrap_or(v)
        };
        if inst.op == Opcode::Store {
            if inst.flags != InstFlags::NONE || stored.is_some() {
                return None;
            }
            let &[ptr, val, 8] = ops else { return None };
            stored = Some((unwrap(ptr), unwrap(val)));
            continue;
        }
        let ty = f.value_type(inst.result)?;
        if matches!(
            inst.op,
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstZero
        ) {
            local_consts.push((inst.result, inst, ty));
            local_const_set.insert(inst.result);
            continue;
        }
        if inst.op == Opcode::PtrOffset
            && inst.flags == InstFlags::NONE
            && ops.len() == 2
            && j_scaled.contains(&unwrap(ops[1]))
            && (is_ext(unwrap(ops[0]), &local_const_set) || inv_addr_set.contains(&unwrap(ops[0])))
        {
            stream_ptrs.insert(inst.result, unwrap(ops[0]));
            continue;
        }
        if matches!(
            inst.op,
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl | Opcode::PtrOffset
        ) && ops.iter().all(|&w| {
            let v = unwrap(w);
            is_ext(v, &local_const_set) || inv_addr_set.contains(&v)
        }) {
            let args = ops.iter().map(|&w| unwrap(w)).collect();
            inv_addr_ops.push(InvSetupOp {
                res: inst.result,
                op: inst.op,
                ty,
                args,
                aux: inst.aux,
            });
            inv_addr_set.insert(inst.result);
            continue;
        }
        if inst.op == Opcode::Load && inst.flags == InstFlags::NONE && ty == F {
            if loaded_acc.is_some() {
                return None;
            }
            let &[ptr, 8] = ops else { return None };
            let p = unwrap(ptr);
            if !(is_ext(p, &local_const_set) || inv_addr_set.contains(&p))
                || uses[inst.result.index()] != 1
            {
                return None;
            }
            loaded_acc = Some((inst.result, p));
            continue;
        }
        let args: Vec<ValueId> = ops.iter().map(|&w| unwrap(w)).collect();
        if let Some((old_acc, _)) = loaded_acc
            && inst.flags == InstFlags::NONE
            && matches!(inst.op, Opcode::FAdd | Opcode::FSub)
            && ty == F
            && args.len() == 2
        {
            if args[0] == old_acc
                && latch_var_f64.contains(&args[1])
                && uses[inst.result.index()] == 1
            {
                if reduced.is_some() {
                    return None;
                }
                reduced = Some((inst.result, inst.op, args[1], true));
                continue;
            }
            if inst.op == Opcode::FAdd
                && args[1] == old_acc
                && latch_var_f64.contains(&args[0])
                && uses[inst.result.index()] == 1
            {
                if reduced.is_some() {
                    return None;
                }
                reduced = Some((inst.result, inst.op, args[0], false));
                continue;
            }
        }
        let vop = parse_vec_op(inst, ty, &args, &latch_var_i1, |v| {
            latch_var_f64.contains(&v)
                || ((uniform_vals.contains(&v) || is_ext(v, &local_const_set))
                    && f.value_type(v) == Some(F))
        })?;
        if matches!(vop, VecOp::FCmp { .. }) {
            latch_var_i1.insert(inst.result);
        } else {
            latch_var_f64.insert(inst.result);
        }
        latch_ops.push(vop);
    }
    let (store_ptr, store_val) = stored?;
    let (dst_ptr, output, reduction) = match (loaded_acc, reduced) {
        (Some((_, ptr)), Some((new_acc, op, term, first)))
            if store_ptr == ptr && store_val == new_acc =>
        {
            (ptr, term, Some((op, first)))
        }
        (None, None) if !stream_bases.is_empty() && latch_var_f64.contains(&store_val) => {
            (*stream_ptrs.get(&store_ptr)?, store_val, None)
        }
        _ => return None,
    };
    let mut used_before_latch = FxHashSet::default();
    for op in &hdr_ops {
        match op {
            HdrOp::Vec(vop) => vec_op_uses(vop, &mut used_before_latch),
            HdrOp::ScalarFpToInt { src, .. } => {
                used_before_latch.insert(*src);
            }
            _ => {}
        }
    }
    for vp in &varying_phis {
        used_before_latch.insert(vp.init);
        used_before_latch.insert(vp.back);
    }
    for op in &inner_ops {
        if let InnerOp::Vec(vop) = op {
            vec_op_uses(vop, &mut used_before_latch);
        }
    }
    for op in &mut hdr_ops {
        if let HdrOp::StreamLoad { res, deferred, .. } = op {
            *deferred = !used_before_latch.contains(res);
        }
    }
    let mut needed_inv = FxHashSet::default();
    needed_inv.insert(dst_ptr);
    needed_inv.extend(stream_bases.iter().copied());
    for op in inv_addr_ops.iter().rev() {
        if needed_inv.contains(&op.res) {
            needed_inv.extend(op.args.iter().copied());
        }
    }
    let inv_setup = inv_addr_ops
        .into_iter()
        .filter(|op| needed_inv.contains(&op.res))
        .collect();
    for &bb in g.rpo() {
        if outer.blocks.contains(&bb) {
            continue;
        }
        for id in f.block_insts(bb) {
            let mut escapes = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| escapes |= !outside(v));
            if escapes {
                return None;
            }
        }
    }
    Some(NestedPlan {
        pre,
        outer_hdr,
        outer_exit,
        j_iv,
        limit_j,
        limit_j_const,
        inner_cond,
        inner_cont_true,
        inner_limit_guard,
        local_consts,
        inv_setup,
        stream_bases,
        hdr_ops,
        uniform_phis,
        varying_phis,
        inner_ops,
        latch_ops,
        dst_ptr,
        reduction,
        output,
    })
}

// A parameter can carry poison or undef until the scalar program
// actually observes it. Prove that a branch or memory operation on
// the first scalar trip needs that parameter. Only the entry edge of
// the outermost analyzed header is known. A select needs its predicate
// but can leave either data operand unused.
fn required_on_entry(
    f: &Function,
    header: BlockId,
    entry: BlockId,
    mandatory: &[BlockId],
) -> FxHashSet<ValueId> {
    let mut work = Vec::new();
    for &bb in mandatory {
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            if matches!(i.op, Opcode::Branch | Opcode::Store | Opcode::Load) {
                for_each_inst_value_use(f, i, |v| work.push(v));
            }
        }
    }
    let mut required = FxHashSet::default();
    while let Some(v) = work.pop() {
        if required.len() >= 512 || !required.insert(v) {
            continue;
        }
        let Some(i) = def(f, v) else {
            continue;
        };
        match i.op {
            Opcode::Phi => {
                let id = f.value_meta(v).unwrap().def as usize;
                if f.inst_links[id].block == header
                    && let Some(init) = incoming(f, i, entry)
                {
                    work.push(init);
                }
            }
            Opcode::Select => work.push(ValueId::new(f.inst_raw_operands(&i)[0])),
            op if is_pure_uniform_inner_op(op)
                || matches!(
                    op,
                    Opcode::PtrOffset | Opcode::FPToSISat | Opcode::FPToUISat
                ) =>
            {
                for_each_inst_value_use(f, &i, |arg| work.push(arg));
            }
            _ => {}
        }
    }
    required
}

// Splat observes every input, and vector select can propagate poison from
// either arm. Check all operands, including uniform values and the lengths and
// address arithmetic used in the speculative guard. The loop bounds checked
// above keep the candidate small. Bound work on external definitions as well.
pub(super) fn concrete_inputs(
    f: &Function,
    outer: &LoopInfo,
    entry: BlockId,
    mandatory: &[BlockId],
    extra: &[InstId],
) -> bool {
    let mut required = None;
    let mut work = Vec::new();
    for &bb in &outer.blocks {
        for id in f.block_insts(bb) {
            for_each_inst_value_use(f, &f.insts[id.index()], |v| work.push(v));
        }
    }
    for &id in extra {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| work.push(v));
    }
    let mut seen = FxHashSet::default();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 512 {
            return false;
        }
        if let Some(meta) = f.value_meta(v)
            && meta.flags.contains(ValueFlags::IS_PARAM)
        {
            if !meta.flags.contains(ValueFlags::NO_UNDEF)
                && !required
                    .get_or_insert_with(|| required_on_entry(f, outer.header, entry, mandatory))
                    .contains(&v)
            {
                return false;
            }
            continue;
        }
        let Some(i) = def(f, v) else {
            return false;
        };
        if i.flags != InstFlags::NONE {
            return false;
        }
        match i.op {
            Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::ConstZero
            | Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::Load => continue,
            // An allocator result can reach the loop either directly as a Call/Phi
            // or through an integer phi reconstructed by IntToPtr.
            // A mandatory load or store already observes the address on entry,
            // even if the allocation call has no noundef annotation. Keep
            // rejecting pointers on optional paths.
            Opcode::IntToPtr
                if !outer
                    .blocks
                    .contains(&f.inst_links[f.values[v.index()].def as usize].block)
                    && required
                        .get_or_insert_with(|| required_on_entry(f, outer.header, entry, mandatory))
                        .contains(&v) =>
            {
                continue;
            }
            Opcode::Call | Opcode::Phi
                if f.value_type(v) == Some(TypeId::PTR)
                    && !outer
                        .blocks
                        .contains(&f.inst_links[f.values[v.index()].def as usize].block)
                    && required
                        .get_or_insert_with(|| required_on_entry(f, outer.header, entry, mandatory))
                        .contains(&v) =>
            {
                continue;
            }
            Opcode::Phi | Opcode::PtrOffset | Opcode::FPToSISat | Opcode::FPToUISat => (),
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                let &[_, amount] = f.inst_raw_operands(&i) else {
                    return false;
                };
                let Some((n, _)) = const_int_of(f, ValueId::new(amount)) else {
                    return false;
                };
                if !f
                    .value_type(v)
                    .and_then(|ty| ty.int_bits())
                    .is_some_and(|bits| n < u128::from(bits))
                {
                    return false;
                }
            }
            op if is_pure_uniform_inner_op(op) => (),
            _ => return false,
        }
        for_each_inst_value_use(f, &i, |x| work.push(x));
    }
    true
}

fn validate_plan(f: &Function, dom: &DomTree, outer: &LoopInfo, plan: &NestedPlan) -> bool {
    // Idempotency: do not re-vectorize the scalar fallback of an already-guarded vector sibling.
    let pre_term = f.insts[f.blocks[plan.pre.index()].last_inst.index()];
    if pre_term.op == Opcode::Branch {
        let ops = f.inst_raw_operands(&pre_term);
        let sib = BlockId::new(if ops[1] == plan.outer_hdr.raw() {
            ops[2]
        } else {
            ops[1]
        });
        let has_vec = |bb: BlockId| {
            f.block_insts(bb)
                .take(96)
                .any(|id| f.value_type(f.insts[id.index()].result) == Some(V))
        };
        if has_vec(sib) {
            return false;
        }
        let st = f.blocks[sib.index()].last_inst;
        if st.is_valid() && f.insts[st.index()].op == Opcode::Jump {
            let sops = f.inst_raw_operands(&f.insts[st.index()]);
            if sops.len() == 1 && has_vec(BlockId::new(sops[0])) {
                return false;
            }
        }
    }
    let local_consts: FxHashSet<ValueId> = plan.local_consts.iter().map(|&(v, _, _)| v).collect();
    let is_ext = |v: ValueId| -> bool {
        local_consts.contains(&v)
            || f.value_meta(v).is_some_and(|m| {
                m.flags.contains(ValueFlags::IS_PARAM)
                    || (!outer.blocks.contains(&f.inst_links[m.def as usize].block)
                        && dom.dominates(f.inst_links[m.def as usize].block, plan.pre))
            })
    };
    // The counted inner loop is bottom tested. Both its header and
    // the outer latch are entered on every completed scalar trip.
    let [a, b, c] = outer.blocks[..] else {
        return false;
    };
    if !concrete_inputs(f, outer, plan.pre, &[plan.pre, a, b, c], &[]) {
        return false;
    }
    let mut hdr_f64 = FxHashSet::default();
    let mut hdr_i64 = FxHashSet::default();
    let mut var_i1 = FxHashSet::default();
    for op in &plan.hdr_ops {
        match op {
            HdrOp::StreamLoad { deferred: true, .. } => (),
            HdrOp::IvToFp { res, .. }
            | HdrOp::StreamLoad {
                res,
                deferred: false,
                ..
            } => {
                hdr_f64.insert(*res);
            }
            HdrOp::ScalarFpToInt { res, src, .. } => {
                if !hdr_f64.contains(src) {
                    return false;
                }
                hdr_i64.insert(*res);
            }
            HdrOp::ScalarIntToFp { res, src, .. } => {
                if !hdr_i64.contains(src) {
                    return false;
                }
                hdr_f64.insert(*res);
            }
            HdrOp::Vec(VecOp::FCmp { res, .. }) => {
                var_i1.insert(*res);
            }
            HdrOp::Vec(VecOp::Fp { res, .. }) => {
                hdr_f64.insert(*res);
            }
            HdrOp::Vec(VecOp::Select { res, cond, .. }) => {
                if !var_i1.contains(cond) {
                    return false;
                }
                hdr_f64.insert(*res);
            }
        }
    }
    let mut inner_f64 = hdr_f64.clone();
    for vp in &plan.varying_phis {
        if !(hdr_f64.contains(&vp.init) || (is_ext(vp.init) && f.value_type(vp.init) == Some(F))) {
            return false;
        }
        inner_f64.insert(vp.res);
    }
    let mut uniform_vals: FxHashSet<ValueId> = plan.uniform_phis.iter().map(|p| p.res).collect();
    for op in &plan.inner_ops {
        match op {
            InnerOp::Uniform { inst, .. } => {
                uniform_vals.insert(inst.result);
            }
            InnerOp::Vec(VecOp::FCmp { res, .. }) => {
                var_i1.insert(*res);
            }
            InnerOp::Vec(VecOp::Fp { res, .. }) => {
                inner_f64.insert(*res);
            }
            InnerOp::Vec(VecOp::Select { res, cond, .. }) => {
                if !var_i1.contains(cond) {
                    return false;
                }
                inner_f64.insert(*res);
            }
        }
    }
    if !uniform_vals.contains(&plan.inner_cond) {
        return false;
    }
    if !plan
        .uniform_phis
        .iter()
        .all(|p| uniform_vals.contains(&p.back) || is_ext(p.back))
    {
        return false;
    }
    if !plan.varying_phis.iter().all(|p| {
        inner_f64.contains(&p.back)
            || ((uniform_vals.contains(&p.back) || is_ext(p.back))
                && f.value_type(p.back) == Some(F))
    }) {
        return false;
    }
    let mut latch_f64 = inner_f64;
    for op in &plan.hdr_ops {
        if let HdrOp::StreamLoad {
            res,
            deferred: true,
            ..
        } = op
        {
            latch_f64.insert(*res);
        }
    }
    for vop in &plan.latch_ops {
        match vop {
            VecOp::FCmp { res, .. } => {
                var_i1.insert(*res);
            }
            VecOp::Fp { res, .. } => {
                latch_f64.insert(*res);
            }
            VecOp::Select { res, cond, .. } => {
                if !var_i1.contains(cond) {
                    return false;
                }
                latch_f64.insert(*res);
            }
        }
    }
    latch_f64.contains(&plan.output)
}

fn choose_chunks(plan: &NestedPlan) -> usize {
    let mut hdr_live = FxHashSet::default();
    for op in &plan.hdr_ops {
        match *op {
            HdrOp::IvToFp { res, .. }
            | HdrOp::ScalarIntToFp { res, .. }
            | HdrOp::Vec(
                VecOp::Fp { res, .. } | VecOp::FCmp { res, .. } | VecOp::Select { res, .. },
            )
            | HdrOp::StreamLoad {
                res,
                deferred: false,
                ..
            } => {
                hdr_live.insert(res);
            }
            HdrOp::StreamLoad { deferred: true, .. } | HdrOp::ScalarFpToInt { .. } => {}
        }
    }
    let mut used = FxHashSet::default();
    for op in &plan.inner_ops {
        if let InnerOp::Vec(vop) = op {
            vec_op_uses(vop, &mut used);
        }
    }
    for vop in &plan.latch_ops {
        vec_op_uses(vop, &mut used);
    }
    used.insert(plan.output);
    used.retain(|v| hdr_live.contains(v));
    let divided = plan.reduction.is_some()
        && plan.limit_j_const.is_some_and(|n| n >= 64 && n % 8 == 0)
        && plan.inner_ops.iter().any(|op| {
            matches!(
                op,
                InnerOp::Vec(VecOp::Fp {
                    op: Opcode::FDiv,
                    ..
                })
            )
        });
    if (plan.reduction.is_none() || divided)
        && plan.limit_j_const.is_none_or(|c| c >= 8)
        && plan.varying_phis.len() <= 2
        && used.len() <= 1
        && plan.inner_ops.len() <= 12
    {
        4
    } else if plan.varying_phis.len() <= 2 && used.len() <= 4 && plan.inner_ops.len() <= 24 {
        2
    } else {
        1
    }
}

pub(super) fn batch_nested(
    f: &mut Function,
    g: &CfgInfo,
    dom: &DomTree,
    inner: &LoopInfo,
    outer: &LoopInfo,
) -> bool {
    let Some(plan) = analyze_nested(f, g, dom, inner, outer) else {
        return false;
    };
    if !validate_plan(f, dom, outer, &plan) {
        return false;
    }
    let chunks = choose_chunks(&plan);
    emit::emit_nested(f, plan, chunks);
    true
}

#[path = "nested/emit.rs"]
mod emit;
#[cfg(test)]
#[path = "nested/tests.rs"]
mod tests;
