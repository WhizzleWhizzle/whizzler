//! 2× parallel-accumulator unrolling for single-block counted integer argmin/argmax loops.
//!
//! Splits a serial `cmp + cmov` loop-carried recurrence (`for j in 0..N { r = expr(j);
//! if r < best { best = r; label = j; } }`) into two independent even/odd accumulator
//! chains `(best0, lbl0)` and `(best1, lbl1)` stepping by `2`, halving the loop-carried
//! critical path and loop overhead while preserving 100% exact tie-breaking at exit.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId,
    ValueFlags, ValueId,
};

use super::{def, incoming, invert_pred, swap_pred};
use crate::analysis::{CfgInfo, ColdTierMap, DomTree, LoopForest, LoopInfo};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, rename_phi_pred,
};
use crate::pipeline::OptPipelineConfig;

fn is_strict_int_order(p: ICmpPred) -> bool {
    matches!(p, ICmpPred::Slt | ICmpPred::Sgt | ICmpPred::Ult | ICmpPred::Ugt)
}

fn clone_inst_before(
    f: &mut Function,
    before: InstId,
    inst: Inst,
    map: &FxHashMap<ValueId, ValueId>,
) -> ValueId {
    let old_ops = f.inst_raw_operands(&inst);
    let mut new_ops = Vec::with_capacity(old_ops.len());
    let remap = |raw: u32| map.get(&ValueId::new(raw)).map_or(raw, |v| v.raw());
    match inst.op {
        Opcode::Load => {
            new_ops.push(remap(old_ops[0]));
            if old_ops.len() > 1 {
                new_ops.push(old_ops[1]);
            }
        }
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat => {
            let next_id = f.insts.len() as u32;
            let ty = f.value_type(inst.result).unwrap_or(TypeId::I64);
            let flags = f
                .value_meta(inst.result)
                .map_or(ValueFlags::CONST, |m| m.flags);
            let res = f.alloc_value(next_id, ty, flags);
            let actual = f.insert_inst_before(
                before,
                Inst {
                    op: inst.op,
                    flags: inst.flags,
                    result: res,
                    ops_start: inst.ops_start,
                    ops_len: 0,
                    aux: inst.aux,
                },
            );
            f.values[res.index()].def = actual.raw();
            return res;
        }
        _ => {
            for &raw in old_ops {
                new_ops.push(remap(raw));
            }
        }
    }
    let (ops_start, ops_len) = f.push_operands(&new_ops);
    let next_id = f.insts.len() as u32;
    let ty = f.value_type(inst.result).unwrap_or(TypeId::I64);
    let res = f.alloc_value(next_id, ty, ValueFlags::NONE);
    let actual = f.insert_inst_before(
        before,
        Inst {
            op: inst.op,
            flags: inst.flags,
            result: res,
            ops_start,
            ops_len,
            aux: inst.aux,
        },
    );
    f.values[res.index()].def = actual.raw();
    res
}

fn pow2_shift(f: &Function, v: ValueId) -> Option<u32> {
    let (c, w) = const_int_of(f, v)?;
    if w == 64 && c >= 2 && c.is_power_of_two() && c <= (1u128 << 30) {
        Some(c.trailing_zeros())
    } else {
        None
    }
}

/// Checks if `outer_lp` is completely read-only (no stores/calls/mem-writes), has an unconditional
/// `Jump` preheader `outer_pre`, unconditionally reaches `pre -> bb` on iteration 0, and `body_insts`
/// loads `i64` elements `base[iv]` feeding signed power-of-2 `SDiv`/`SRem`. Returns `(outer_pre, outer_hdr, base, load_v)`!
#[allow(clippy::too_many_arguments)]
fn find_hoistable_nonneg_array(
    f: &Function,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    bb: BlockId,
    pre: BlockId,
    iv_val: ValueId,
    body_insts: &[InstId],
) -> Option<(BlockId, BlockId, ValueId, ValueId)> {
    let parent_idx = lp.parent?;
    let outer_lp = &loops.loops[parent_idx.0 as usize];
    let outer_pre = outer_lp.preheader?;
    let outer_hdr = outer_lp.header;
    if outer_pre == pre
        || f.blocks[outer_pre.index()].region.is_valid()
        || f.blocks[outer_hdr.index()].region.is_valid()
    {
        return None;
    }
    let op_term = f.blocks[outer_pre.index()].last_inst;
    if !op_term.is_valid() {
        return None;
    }
    let op_t = f.insts[op_term.index()];
    if op_t.op != Opcode::Jump || f.inst_raw_operands(&op_t).first().copied() != Some(outer_hdr.raw()) {
        return None;
    }
    // Verify `pre` jumps unconditionally to `bb` and `outer_hdr` reaches `pre` unconditionally.
    let pre_term = f.blocks[pre.index()].last_inst;
    if !pre_term.is_valid()
        || f.insts[pre_term.index()].op != Opcode::Jump
        || f.inst_raw_operands(&f.insts[pre_term.index()]).first().copied() != Some(bb.raw())
    {
        return None;
    }
    let mut cur = outer_hdr;
    let mut reached_pre = cur == pre;
    for _ in 0..4 {
        if reached_pre {
            break;
        }
        let tid = f.blocks[cur.index()].last_inst;
        if !tid.is_valid() || f.insts[tid.index()].op != Opcode::Jump {
            return None;
        }
        cur = BlockId::new(f.inst_raw_operands(&f.insts[tid.index()])[0]);
        if cur == pre {
            reached_pre = true;
            break;
        }
    }
    if !reached_pre {
        return None;
    }
    // Verify `outer_lp` has ZERO memory writes / calls / side effects (100% read-only!).
    for &obb in &outer_lp.blocks {
        if f.blocks[obb.index()].region.is_valid() {
            return None;
        }
        for iid in f.block_insts(obb) {
            let inst = f.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Store
                    | Opcode::Call
                    | Opcode::Invoke
                    | Opcode::TailCall
                    | Opcode::IndirectCall
                    | Opcode::Memcpy
                    | Opcode::Memmove
                    | Opcode::Memset
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::InlineAsm
                    | Opcode::InlineAsmBr
                    | Opcode::Trap
            ) {
                return None;
            }
        }
    }
    // Find `load_v = Load(PtrOffset(base, Shl(iv_val, 3)))` in `body_insts` where `base` dominates `outer_pre`.
    let outer_blocks: FxHashSet<BlockId> = outer_lp.blocks.iter().copied().collect();
    let mut cand: Option<(ValueId, ValueId)> = None;
    for &iid in body_insts {
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Load || f.value_type(inst.result) != Some(TypeId::I64) {
            continue;
        }
        let p = ValueId::new(f.inst_raw_operands(&inst)[0]);
        let Some(pinst) = def(f, p) else { continue };
        if pinst.op != Opcode::PtrOffset {
            continue;
        }
        let pops = f.inst_raw_operands(&pinst);
        if pops.len() < 2 {
            continue;
        }
        let base = ValueId::new(pops[0]);
        let off = ValueId::new(pops[1]);
        let Some(oinst) = def(f, off) else { continue };
        if oinst.op != Opcode::Shl {
            continue;
        }
        let oops = f.inst_raw_operands(&oinst);
        if oops.len() < 2
            || ValueId::new(oops[0]) != iv_val
            || !const_int_of(f, ValueId::new(oops[1])).is_some_and(|(sh, _)| sh == 3)
        {
            continue;
        }
        let base_ok = match f.value_meta(base) {
            Some(m) if m.flags.contains(ValueFlags::IS_PARAM) => true,
            Some(m) => {
                let bbb = f.inst_links[m.def as usize].block;
                !outer_blocks.contains(&bbb) && dom.dominates(bbb, outer_pre)
            }
            None => false,
        };
        if !base_ok {
            continue;
        }
        // Check that `inst.result` feeds at least one signed pow2 `SDiv` or `SRem` in `body_insts`.
        let feeds_signed_pow2 = body_insts.iter().any(|&biid| {
            let bi = f.insts[biid.index()];
            matches!(bi.op, Opcode::SDiv | Opcode::SRem) && {
                let bops = f.inst_raw_operands(&bi);
                bops.len() >= 2
                    && ValueId::new(bops[0]) == inst.result
                    && pow2_shift(f, ValueId::new(bops[1])).is_some()
            }
        });
        if feeds_signed_pow2 {
            cand = Some((base, inst.result));
            break;
        }
    }
    let (base, load_v) = cand?;
    Some((outer_pre, outer_hdr, base, load_v))
}

/// Clones `body_insts` into `bb_fast` before `before`, rewriting signed pow2 `SDiv`/`SRem`
/// (and `Sub(v, Shl(sdiv, k))` / `Sub(v, Mul(sdiv, 2^k))`) on the proven non-negative `load_v`
/// into fast `LShr` and `And` instructions!
fn clone_body_nonneg_before(
    f: &mut Function,
    before: InstId,
    body_insts: &[InstId],
    load_v_orig: ValueId,
    map: &mut FxHashMap<ValueId, ValueId>,
) {
    let mut sdiv_map: FxHashMap<ValueId, (ValueId, u32)> = FxHashMap::default();
    let mut shl_of_sdiv: FxHashMap<ValueId, (ValueId, u32)> = FxHashMap::default();
    for &biid in body_insts {
        let orig = f.insts[biid.index()];
        let ops = f.inst_raw_operands(&orig).to_vec();
        if orig.op == Opcode::SDiv
            && ops.len() >= 2
            && ValueId::new(ops[0]) == load_v_orig
            && let Some(k) = pow2_shift(f, ValueId::new(ops[1]))
        {
            let lv = map[&load_v_orig];
            let kc = crate::passes::util::insert_const_int_before(f, before, TypeId::I64, u128::from(k));
            let (s, l) = f.push_operands(&[lv.raw(), kc.raw()]);
            let nid = f.insts.len() as u32;
            let res = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
            let actual = f.insert_inst_before(
                before,
                Inst {
                    op: Opcode::LShr,
                    flags: InstFlags::NONE,
                    result: res,
                    ops_start: s,
                    ops_len: l,
                    aux: 0,
                },
            );
            f.values[res.index()].def = actual.raw();
            map.insert(orig.result, res);
            sdiv_map.insert(orig.result, (lv, k));
            continue;
        }
        if orig.op == Opcode::SRem
            && ops.len() >= 2
            && ValueId::new(ops[0]) == load_v_orig
            && let Some(k) = pow2_shift(f, ValueId::new(ops[1]))
        {
            let lv = map[&load_v_orig];
            let mask = (1u128 << k) - 1;
            let mc = crate::passes::util::insert_const_int_before(f, before, TypeId::I64, mask);
            let (s, l) = f.push_operands(&[lv.raw(), mc.raw()]);
            let nid = f.insts.len() as u32;
            let res = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
            let actual = f.insert_inst_before(
                before,
                Inst {
                    op: Opcode::And,
                    flags: InstFlags::NONE,
                    result: res,
                    ops_start: s,
                    ops_len: l,
                    aux: 0,
                },
            );
            f.values[res.index()].def = actual.raw();
            map.insert(orig.result, res);
            continue;
        }
        // Detect `Shl(sdiv_orig, k)` or `Mul(sdiv_orig, 2^k)` so a following `Sub(load_v, ...)` becomes `And`!
        if orig.op == Opcode::Shl
            && ops.len() >= 2
            && let Some(&(lv, k)) = sdiv_map.get(&ValueId::new(ops[0]))
            && const_int_of(f, ValueId::new(ops[1])).is_some_and(|(sh, _)| sh == u128::from(k))
        {
            let cloned = clone_inst_before(f, before, orig, map);
            map.insert(orig.result, cloned);
            shl_of_sdiv.insert(orig.result, (lv, k));
            continue;
        }
        if orig.op == Opcode::Sub
            && ops.len() >= 2
            && ValueId::new(ops[0]) == load_v_orig
            && let Some(&(lv, k)) = shl_of_sdiv.get(&ValueId::new(ops[1]))
        {
            let mask = (1u128 << k) - 1;
            let mc = crate::passes::util::insert_const_int_before(f, before, TypeId::I64, mask);
            let (s, l) = f.push_operands(&[lv.raw(), mc.raw()]);
            let nid = f.insts.len() as u32;
            let res = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
            let actual = f.insert_inst_before(
                before,
                Inst {
                    op: Opcode::And,
                    flags: InstFlags::NONE,
                    result: res,
                    ops_start: s,
                    ops_len: l,
                    aux: 0,
                },
            );
            f.values[res.index()].def = actual.raw();
            map.insert(orig.result, res);
            continue;
        }
        let cloned = clone_inst_before(f, before, orig, map);
        map.insert(orig.result, cloned);
    }
}

fn transform_loop(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    bb: BlockId,
    pre: BlockId,
) -> bool {
    if cfg.preds(bb).len() != 2 || f.blocks[pre.index()].region.is_valid() {
        return false;
    }
    let term_id = f.blocks[bb.index()].last_inst;
    if !term_id.is_valid() {
        return false;
    }
    let term = f.insts[term_id.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let &[cond_raw, t_raw, f_raw] = f.inst_raw_operands(&term) else {
        return false;
    };
    let (t_bb, f_bb) = (BlockId::new(t_raw), BlockId::new(f_raw));
    let (cont_on_true, exit_bb) = if t_bb == bb && f_bb != bb {
        (true, f_bb)
    } else if f_bb == bb && t_bb != bb {
        (false, t_bb)
    } else {
        return false;
    };

    // Match exactly 3 header Phis: `iv`, `best`, `label`.
    let mut phis: Vec<(InstId, ValueId, ValueId, ValueId)> = Vec::new();
    for iid in f.block_insts(bb) {
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        if inst.ops_len != 4 {
            return false;
        }
        let Some(init_v) = incoming(f, inst, pre) else {
            return false;
        };
        let Some(back_v) = incoming(f, inst, bb) else {
            return false;
        };
        phis.push((iid, inst.result, init_v, back_v));
    }
    if phis.len() != 3 {
        return false;
    }

    // Match loop exit compare: `next_iv < N` where `next_iv = iv + 1`, `init_iv == 0`,
    // and `N` is an even constant in `16..=1024`.
    let cond_v = ValueId::new(cond_raw);
    let Some(cond_inst) = def(f, cond_v) else {
        return false;
    };
    if cond_inst.op != Opcode::ICmp
        || f.inst_links[f.value_meta(cond_v).unwrap().def as usize].block != bb
    {
        return false;
    }
    let cond_iid = InstId::new(f.value_meta(cond_v).unwrap().def);
    let Some(mut exit_pred) = ICmpPred::from_u16(cond_inst.aux) else {
        return false;
    };
    if !cont_on_true {
        exit_pred = invert_pred(exit_pred);
    }
    let &[ca, cb] = f.inst_raw_operands(&cond_inst) else {
        return false;
    };
    let (next_iv, n_val, eff_pred) = if const_int_of(f, ValueId::new(cb)).is_some() {
        (ValueId::new(ca), ValueId::new(cb), exit_pred)
    } else if const_int_of(f, ValueId::new(ca)).is_some() {
        (ValueId::new(cb), ValueId::new(ca), swap_pred(exit_pred))
    } else {
        return false;
    };
    if !matches!(eff_pred, ICmpPred::Slt | ICmpPred::Ult | ICmpPred::Ne) {
        return false;
    }
    let Some((n, 64)) = const_int_of(f, n_val) else {
        return false;
    };
    if !(16..=1024).contains(&n) || (n & 1) != 0 {
        return false;
    }

    let Some(iv_pos) = phis.iter().position(|p| p.3 == next_iv) else {
        return false;
    };
    let (iv_phi_iid, iv_val, iv_init, _) = phis[iv_pos];
    if f.value_type(iv_val) != Some(TypeId::I64) || const_int_of(f, iv_init) != Some((0, 64)) {
        return false;
    }
    let Some(step_inst) = def(f, next_iv) else {
        return false;
    };
    if step_inst.op != Opcode::Add
        || step_inst.flags != InstFlags::NONE
        || f.inst_links[f.value_meta(next_iv).unwrap().def as usize].block != bb
    {
        return false;
    }
    let step_iid = InstId::new(f.value_meta(next_iv).unwrap().def);
    let &[sa, sb] = f.inst_raw_operands(&step_inst) else {
        return false;
    };
    if !((sa == iv_val.raw() && const_int_of(f, ValueId::new(sb)) == Some((1, 64)))
        || (sb == iv_val.raw() && const_int_of(f, ValueId::new(sa)) == Some((1, 64))))
    {
        return false;
    }

    // Identify `(best, label)` among the other two Phis.
    let others: Vec<(InstId, ValueId, ValueId, ValueId)> = phis
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != iv_pos)
        .map(|(_, &p)| p)
        .collect();
    let parse_sel = |phi_v: ValueId, back_v: ValueId| -> Option<(InstId, ValueId, ValueId, bool)> {
        let m = f.value_meta(back_v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != bb {
            return None;
        }
        let iid = InstId::new(m.def);
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Select || inst.flags != InstFlags::NONE {
            return None;
        }
        let &[c, tv, fv] = f.inst_raw_operands(&inst) else {
            return None;
        };
        if ValueId::new(fv) == phi_v {
            Some((iid, ValueId::new(c), ValueId::new(tv), true))
        } else if ValueId::new(tv) == phi_v {
            Some((iid, ValueId::new(c), ValueId::new(fv), false))
        } else {
            None
        }
    };

    let Some((s0_iid, s0_c, s0_new, s0_on_true)) = parse_sel(others[0].1, others[0].3) else {
        return false;
    };
    let Some((s1_iid, s1_c, s1_new, s1_on_true)) = parse_sel(others[1].1, others[1].3) else {
        return false;
    };
    if s0_c != s1_c || s0_on_true != s1_on_true {
        return false;
    }
    let cmp_v = s0_c;
    let cmp_m = match f.value_meta(cmp_v) {
        Some(m) if !m.flags.contains(ValueFlags::IS_PARAM) && f.inst_links[m.def as usize].block == bb => m,
        _ => return false,
    };
    let cmp_iid = InstId::new(cmp_m.def);
    let cmp_inst = f.insts[cmp_iid.index()];
    if cmp_inst.op != Opcode::ICmp {
        return false;
    }
    let Some(mut raw_cmp_pred) = ICmpPred::from_u16(cmp_inst.aux) else {
        return false;
    };
    if !s0_on_true {
        raw_cmp_pred = invert_pred(raw_cmp_pred);
    }
    let &[ka, kb] = f.inst_raw_operands(&cmp_inst) else {
        return false;
    };
    let (best_idx, lbl_idx, best_sel_iid, lbl_sel_iid, key_v, best_pred) =
        if s0_new == iv_val && (others[1].1.raw() == kb || others[1].1.raw() == ka) {
            let (kv, p) = if others[1].1.raw() == kb {
                (ValueId::new(ka), raw_cmp_pred)
            } else {
                (ValueId::new(kb), swap_pred(raw_cmp_pred))
            };
            (1, 0, s1_iid, s0_iid, kv, p)
        } else if s1_new == iv_val && (others[0].1.raw() == kb || others[0].1.raw() == ka) {
            let (kv, p) = if others[0].1.raw() == kb {
                (ValueId::new(ka), raw_cmp_pred)
            } else {
                (ValueId::new(kb), swap_pred(raw_cmp_pred))
            };
            (0, 1, s0_iid, s1_iid, kv, p)
        } else {
            return false;
        };
    let (best_phi_iid, best_val, best_init, best_back) = others[best_idx];
    let (lbl_phi_iid, lbl_val, lbl_init, lbl_back) = others[lbl_idx];
    let best_new = if best_idx == 0 { s0_new } else { s1_new };
    if best_new != key_v
        || !is_strict_int_order(best_pred)
        || f.value_type(best_val) != Some(TypeId::I64)
        || f.value_type(lbl_val) != Some(TypeId::I64)
    {
        return false;
    }

    // Collect pure body instructions (everything in `bb` except Phis, `cmp`, `best_sel`, `lbl_sel`,
    // `step`, `cond`, `term`). Ensure body is pure, does not depend on `best`/`label`, and has <= 28 insts.
    let special: FxHashSet<InstId> = [
        iv_phi_iid,
        best_phi_iid,
        lbl_phi_iid,
        cmp_iid,
        best_sel_iid,
        lbl_sel_iid,
        step_iid,
        cond_iid,
        term_id,
    ]
    .into_iter()
    .collect();
    let mut body_insts: Vec<InstId> = Vec::new();
    let mut all_bb_defs: FxHashSet<ValueId> = FxHashSet::default();
    for iid in f.block_insts(bb) {
        let inst = f.insts[iid.index()];
        if inst.result.is_valid() {
            all_bb_defs.insert(inst.result);
        }
        if special.contains(&iid) {
            continue;
        }
        if inst.flags != InstFlags::NONE {
            return false;
        }
        if !matches!(
            inst.op,
            Opcode::Load
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::SDiv
                | Opcode::SRem
                | Opcode::UDiv
                | Opcode::URem
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Neg
                | Opcode::Shl
                | Opcode::AShr
                | Opcode::LShr
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::PtrOffset
                | Opcode::ConstInt
                | Opcode::ConstZero
        ) {
            return false;
        }
        // Reject potentially-trapping div/rem by non-constant or zero/minus-one.
        if matches!(inst.op, Opcode::SDiv | Opcode::SRem | Opcode::UDiv | Opcode::URem) {
            let dops = f.inst_raw_operands(&inst);
            if dops.len() < 2
                || !const_int_of(f, ValueId::new(dops[1]))
                    .is_some_and(|(d, w)| w == 64 && (2..(1u128 << 63)).contains(&d))
            {
                return false;
            }
        }
        let mut uses_acc = false;
        for_each_inst_value_use(f, &inst, |u| {
            if u == best_val || u == lbl_val || u == best_back || u == lbl_back || u == next_iv {
                uses_acc = true;
            }
        });
        if uses_acc {
            return false;
        }
        body_insts.push(iid);
    }
    if body_insts.is_empty() || body_insts.len() > 28 {
        return false;
    }

    // Ensure no value defined in `bb` escapes outside `bb` except `best_back` and `lbl_back`.
    for bi in 0..f.blocks.len() {
        let ob = BlockId::from_usize(bi);
        if ob == bb {
            continue;
        }
        for iid in f.block_insts(ob) {
            let inst = f.insts[iid.index()];
            let mut bad = false;
            for_each_inst_value_use(f, &inst, |u| {
                if all_bb_defs.contains(&u) && u != best_back && u != lbl_back {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
        }
    }

    // Perform 2× parallel-accumulator unrolling!
    // 1. Insert `best1_phi` and `lbl1_phi` right after `lbl_phi_iid` in `bb`.
    let first_non_phi = f
        .block_insts(bb)
        .find(|&id| f.insts[id.index()].op != Opcode::Phi)
        .unwrap();
    let best1_val = {
        let (s, l) = f.push_operands(&[pre.raw(), best_init.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            first_non_phi,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: 0,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    let best1_phi_iid = InstId::new(f.values[best1_val.index()].def);
    let lbl1_val = {
        let (s, l) = f.push_operands(&[pre.raw(), lbl_init.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            first_non_phi,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: 0,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    let lbl1_phi_iid = InstId::new(f.values[lbl1_val.index()].def);

    // 2. Clone body for lane 1 (`iv1 = next_iv = iv + 1`) right before `step_iid`? Wait: `step_iid`
    //    defines `next_iv = iv + 1`, so insert lane-1 body right before `cond_iid` (after `step_iid`
    //    and `best_sel_iid`/`lbl_sel_iid`)!
    let mut lane1_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    lane1_map.insert(iv_val, next_iv);
    // Ensure `step_iid` is before `cond_iid`: clone `iv1 = iv + 1` freshly before `cond_iid` so
    // ordering never depends on where `step_iid` sits in `bb`.
    let one_c = crate::passes::util::insert_const_int_before(f, cond_iid, TypeId::I64, 1);
    let iv1 = {
        let (s, l) = f.push_operands(&[iv_val.raw(), one_c.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            cond_iid,
            Inst {
                op: Opcode::Add,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: 0,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    lane1_map.insert(iv_val, iv1);
    for &biid in &body_insts {
        let orig = f.insts[biid.index()];
        let cloned = clone_inst_before(f, cond_iid, orig, &lane1_map);
        lane1_map.insert(orig.result, cloned);
    }
    let key1_v = lane1_map.get(&key_v).copied().unwrap_or(key_v);
    let cmp1_v = {
        let (s, l) = f.push_operands(&[key1_v.raw(), best1_val.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I1, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            cond_iid,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: best_pred as u16,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    let best1_back = {
        let (s, l) = f.push_operands(&[cmp1_v.raw(), key1_v.raw(), best1_val.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            cond_iid,
            Inst {
                op: Opcode::Select,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: 0,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    let lbl1_back = {
        let (s, l) = f.push_operands(&[cmp1_v.raw(), iv1.raw(), lbl1_val.raw()]);
        let nid = f.insts.len() as u32;
        let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
        let actual = f.insert_inst_before(
            cond_iid,
            Inst {
                op: Opcode::Select,
                flags: InstFlags::NONE,
                result: v,
                ops_start: s,
                ops_len: l,
                aux: 0,
            },
        );
        f.values[v.index()].def = actual.raw();
        v
    };
    // Wire backedges on `best1_phi` and `lbl1_phi`.
    let (s, l) = f.push_operands(&[pre.raw(), best_init.raw(), bb.raw(), best1_back.raw()]);
    f.insts[best1_phi_iid.index()].ops_start = s;
    f.insts[best1_phi_iid.index()].ops_len = l;
    let (s, l) = f.push_operands(&[pre.raw(), lbl_init.raw(), bb.raw(), lbl1_back.raw()]);
    f.insts[lbl1_phi_iid.index()].ops_start = s;
    f.insts[lbl1_phi_iid.index()].ops_len = l;

    // 3. Change `step_iid` from `iv + 1` to `iv + 2`!
    let two_c = crate::passes::util::insert_const_int_before(f, step_iid, TypeId::I64, 2);
    let (s, l) = f.push_operands(&[iv_val.raw(), two_c.raw()]);
    f.insts[step_iid.index()].ops_start = s;
    f.insts[step_iid.index()].ops_len = l;

    // Check if an enclosing read-only outer loop allows hoisting a 1-time `nonneg` OR-check on
    // an invariant `i64` array feeding signed pow2 `SDiv`/`SRem` (e.g. `voronoi`'s `a[j] / 128`).
    let hoist_nonneg = find_hoistable_nonneg_array(f, dom, loops, lp, bb, pre, iv_val, &body_insts);

    // 4. Create `bb_merge` with exact tie-breaking between `(best0, lbl0)` and `(best1, lbl1)`.
    let bb_merge = f.create_block();
    let (final_best, final_lbl) = if let Some((outer_pre, outer_hdr, base, load_v_orig)) = hoist_nonneg {
        // A. Emit 1-time OR-reduction loop `or_hdr -> or_done -> outer_hdr` in `outer_pre`!
        let op_term = f.blocks[outer_pre.index()].last_inst;
        let c0_pre = crate::passes::util::insert_const_int_before(f, op_term, TypeId::I64, 0);
        let bb_or_hdr = f.create_block();
        let bb_or_done = f.create_block();
        let nonneg_v = {
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb_or_hdr);
            let (k_phi, k) = b.phi(TypeId::I64, &[(outer_pre, c0_pre)]);
            let (acc_phi, acc) = b.phi(TypeId::I64, &[(outer_pre, c0_pre)]);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let cn = b.const_int(TypeId::I64, n);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, k, c3);
            let ptr = b.ptr_offset(base, off);
            let elem = b.load(ptr, TypeId::I64, 8);
            let acc_n = b.binop(Opcode::Or, InstFlags::NONE, acc, elem);
            let k_n = b.add(k, c1);
            b.add_phi_incoming(k_phi, bb_or_hdr, k_n);
            b.add_phi_incoming(acc_phi, bb_or_hdr, acc_n);
            let more = b.icmp(ICmpPred::Slt, k_n, cn);
            b.branch(more, bb_or_hdr, bb_or_done);

            b.switch_to_block(bb_or_done);
            let nn = b.icmp(ICmpPred::Sge, acc_n, c0_pre);
            b.jump(outer_hdr);
            nn
        };
        let op_s = f.insts[op_term.index()].ops_start as usize;
        f.operand_pool[op_s] = bb_or_hdr.raw();
        rename_phi_pred(f, outer_hdr, outer_pre, bb_or_done);

        // B. Build fast 2× unrolled loop `bb_fast` with `SDiv`/`SRem` -> `LShr`/`And`!
        let bb_fast = f.create_block();
        let (f_b0, f_l0, f_b1, f_l1) = {
            let (fi, fi1, fb0, fl0, fb1, fl1, fi_phi, fb0_phi, fl0_phi, fb1_phi, fl1_phi, fi_next, f_cond) = {
                let mut b = FunctionBuilder::new(f);
                b.switch_to_block(bb_fast);
                let (fi_phi, fi) = b.phi(TypeId::I64, &[(pre, iv_init)]);
                let (fb0_phi, fb0) = b.phi(TypeId::I64, &[(pre, best_init)]);
                let (fl0_phi, fl0) = b.phi(TypeId::I64, &[(pre, lbl_init)]);
                let (fb1_phi, fb1) = b.phi(TypeId::I64, &[(pre, best_init)]);
                let (fl1_phi, fl1) = b.phi(TypeId::I64, &[(pre, lbl_init)]);
                let c1 = b.const_int(TypeId::I64, 1);
                let c2 = b.const_int(TypeId::I64, 2);
                let cn = b.const_int(TypeId::I64, n);
                let fi1 = b.add(fi, c1);
                let fi_next = b.add(fi, c2);
                let f_cond = b.icmp(ICmpPred::Slt, fi_next, cn);
                b.branch(f_cond, bb_fast, bb_merge);
                (fi, fi1, fb0, fl0, fb1, fl1, fi_phi, fb0_phi, fl0_phi, fb1_phi, fl1_phi, fi_next, f_cond)
            };
            let f_cond_iid = InstId::new(f.value_meta(f_cond).unwrap().def);

            // Insert lane 0 & lane 1 non-negative body right before `f_cond_iid`.
            let mut m0: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            m0.insert(iv_val, fi);
            clone_body_nonneg_before(f, f_cond_iid, &body_insts, load_v_orig, &mut m0);
            let k0 = m0.get(&key_v).copied().unwrap_or(key_v);
            let c0_v = {
                let (s, l) = f.push_operands(&[k0.raw(), fb0.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I1, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::ICmp, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: best_pred as u16 });
                f.values[v.index()].def = act.raw();
                v
            };
            let nb0 = {
                let (s, l) = f.push_operands(&[c0_v.raw(), k0.raw(), fb0.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::Select, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: 0 });
                f.values[v.index()].def = act.raw();
                v
            };
            let nl0 = {
                let (s, l) = f.push_operands(&[c0_v.raw(), fi.raw(), fl0.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::Select, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: 0 });
                f.values[v.index()].def = act.raw();
                v
            };

            let mut m1: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            m1.insert(iv_val, fi1);
            clone_body_nonneg_before(f, f_cond_iid, &body_insts, load_v_orig, &mut m1);
            let k1 = m1.get(&key_v).copied().unwrap_or(key_v);
            let c1_v = {
                let (s, l) = f.push_operands(&[k1.raw(), fb1.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I1, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::ICmp, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: best_pred as u16 });
                f.values[v.index()].def = act.raw();
                v
            };
            let nb1 = {
                let (s, l) = f.push_operands(&[c1_v.raw(), k1.raw(), fb1.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::Select, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: 0 });
                f.values[v.index()].def = act.raw();
                v
            };
            let nl1 = {
                let (s, l) = f.push_operands(&[c1_v.raw(), fi1.raw(), fl1.raw()]);
                let nid = f.insts.len() as u32;
                let v = f.alloc_value(nid, TypeId::I64, ValueFlags::NONE);
                let act = f.insert_inst_before(f_cond_iid, Inst { op: Opcode::Select, flags: InstFlags::NONE, result: v, ops_start: s, ops_len: l, aux: 0 });
                f.values[v.index()].def = act.raw();
                v
            };

            for (piid, init_v, back_v) in [
                (fi_phi, iv_init, fi_next),
                (fb0_phi, best_init, nb0),
                (fl0_phi, lbl_init, nl0),
                (fb1_phi, best_init, nb1),
                (fl1_phi, lbl_init, nl1),
            ] {
                let (s, l) = f.push_operands(&[pre.raw(), init_v.raw(), bb_fast.raw(), back_v.raw()]);
                f.insts[piid.index()].ops_start = s;
                f.insts[piid.index()].ops_len = l;
            }
            (nb0, nl0, nb1, nl1)
        };

        // Redirect `pre`'s `Jump(bb)` -> `Branch(nonneg_v, bb_fast, bb)`.
        let pre_term = f.blocks[pre.index()].last_inst;
        let (bs, bl) = f.push_operands(&[nonneg_v.raw(), bb_fast.raw(), bb.raw()]);
        f.insts[pre_term.index()].op = Opcode::Branch;
        f.insts[pre_term.index()].ops_start = bs;
        f.insts[pre_term.index()].ops_len = bl;

        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb_merge);
        let (_, m_b0) = b.phi(TypeId::I64, &[(bb, best_back), (bb_fast, f_b0)]);
        let (_, m_l0) = b.phi(TypeId::I64, &[(bb, lbl_back), (bb_fast, f_l0)]);
        let (_, m_b1) = b.phi(TypeId::I64, &[(bb, best1_back), (bb_fast, f_b1)]);
        let (_, m_l1) = b.phi(TypeId::I64, &[(bb, lbl1_back), (bb_fast, f_l1)]);
        let better1 = b.icmp(best_pred, m_b1, m_b0);
        let tied = b.icmp(ICmpPred::Eq, m_b1, m_b0);
        let earlier1 = b.icmp(ICmpPred::Slt, m_l1, m_l0);
        let tie_win = b.binop(Opcode::And, InstFlags::NONE, tied, earlier1);
        let take1 = b.binop(Opcode::Or, InstFlags::NONE, better1, tie_win);
        let fb = b.select(take1, m_b1, m_b0);
        let fl = b.select(take1, m_l1, m_l0);
        b.jump(exit_bb);
        (fb, fl)
    } else {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb_merge);
        let better1 = b.icmp(best_pred, best1_back, best_back);
        let tied = b.icmp(ICmpPred::Eq, best1_back, best_back);
        let earlier1 = b.icmp(ICmpPred::Slt, lbl1_back, lbl_back);
        let tie_win = b.binop(Opcode::And, InstFlags::NONE, tied, earlier1);
        let take1 = b.binop(Opcode::Or, InstFlags::NONE, better1, tie_win);
        let fb = b.select(take1, best1_back, best_back);
        let fl = b.select(take1, lbl1_back, lbl_back);
        b.jump(exit_bb);
        (fb, fl)
    };

    // Redirect `bb`'s exit edge from `exit_bb` -> `bb_merge`, and replace outside-`bb` uses of
    // `best_back`/`lbl_back` with `final_best`/`final_lbl`.
    let t_start = f.insts[term_id.index()].ops_start as usize;
    if f.operand_pool[t_start + 1] == exit_bb.raw() {
        f.operand_pool[t_start + 1] = bb_merge.raw();
    }
    if f.operand_pool[t_start + 2] == exit_bb.raw() {
        f.operand_pool[t_start + 2] = bb_merge.raw();
    }
    rename_phi_pred(f, exit_bb, bb, bb_merge);

    let mut ext_repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    ext_repl.insert(best_back, final_best);
    ext_repl.insert(lbl_back, final_lbl);
    // Replace ONLY uses outside `bb` and `bb_merge`!
    for bi in 0..f.blocks.len() {
        let ob = BlockId::from_usize(bi);
        if ob == bb || ob == bb_merge {
            continue;
        }
        for iid in f.block_insts(ob).collect::<Vec<_>>() {
            for (&old_v, &new_v) in &ext_repl {
                crate::passes::util::replace_use_in_inst(f, iid, old_v, new_v);
            }
        }
    }
    true
}

pub(super) fn run(
    f: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    opt_cfg: &OptPipelineConfig,
) -> bool {
    if opt_cfg.target.target.arch != wz_target::Arch::X86_64 {
        return false;
    }
    for lp in &loops.loops {
        if lp.blocks.len() == 1
            && lp.latches.as_slice() == [lp.header]
            && let Some(pre) = lp.preheader
            && !f.blocks[lp.header.index()].cold
            && !f.blocks[lp.header.index()].region.is_valid()
            && tiers.tier(lp.header) == crate::Tier::Hot
            && transform_loop(f, cfg, dom, loops, lp, lp.header, pre)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{CfgInfo, DomTree, LoopForest};
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, OptLevel, TargetSpec, verify_module};

    #[test]
    fn unrolls_argmin_2x_with_exact_tie_breaking() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "voronoi_argmin",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let (ix, iy) = (b.param(0), b.param(1));
            let [entry, lp, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot(16 * 8, 8);
            let base = b.addr_of_slot(slot);
            // Include intentional ties at even/odd indices to verify tie-breaking!
            let pts: [i64; 16] = [50, 30, 10, 30, 10, 70, 5, 5, 20, 5, 40, 10, 0, 0, 60, 15];
            for (k, &val) in pts.iter().enumerate() {
                let off = b.const_int(TypeId::I64, (k * 8) as u128);
                let p = b.ptr_offset(base, off);
                let v = b.const_int(TypeId::I64, val as u64 as u128);
                b.store(p, v, 8);
            }
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let c16 = b.const_int(TypeId::I64, 16);
            let cbest = b.const_int(TypeId::I64, 40000);
            b.jump(lp);

            b.switch_to_block(lp);
            let (j_phi, j) = b.phi(TypeId::I64, &[(entry, c0)]);
            let (b_phi, best) = b.phi(TypeId::I64, &[(entry, cbest)]);
            let (l_phi, lbl) = b.phi(TypeId::I64, &[(entry, c0)]);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
            let p = b.ptr_offset(base, off);
            let v = b.load(p, TypeId::I64, 8);
            let dx = b.sub(ix, v);
            let dy = b.sub(iy, v);
            let dx2 = b.mul(dx, dx);
            let dy2 = b.mul(dy, dy);
            let r = b.add(dx2, dy2);
            let lt = b.icmp(ICmpPred::Slt, r, best);
            let nb = b.select(lt, r, best);
            let nl = b.select(lt, j, lbl);
            let nj = b.add(j, c1);
            b.add_phi_incoming(j_phi, lp, nj);
            b.add_phi_incoming(b_phi, lp, nb);
            b.add_phi_incoming(l_phi, lp, nl);
            let cont = b.icmp(ICmpPred::Slt, nj, c16);
            b.branch(cont, lp, exit);

            b.switch_to_block(exit);
            let out = b.add(nb, nl);
            b.ret(&[out]);
            b.finish();
        }
        let before = mb.finish();
        let mut after = before.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let pdom = crate::analysis::PostDomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        let tiers = ColdTierMap::compute(f, None, &cfg, &pdom, &loops);
        let opt_cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        assert!(run(f, &cfg, &dom, &loops, &tiers, &opt_cfg));
        f.recompute_cfg();
        verify_module(&after).unwrap();
        for (ix, iy) in [(0, 0), (5, 5), (10, 10), (30, 30), (1000, 1000), (-10, 25)] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(ix), InterpValue::i64(iy)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
