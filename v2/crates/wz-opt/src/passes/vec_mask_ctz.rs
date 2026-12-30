//! Fuses 16-byte `0x00`/`0xFF` SIMD comparison-mask two-half `ctz` byte scans into
//! a single `VecMovemask(v16i8)` + `ICmp(Eq, mm, 0)` + `Ctz(mm)` sequence.
//!
//! Matches the `httparse` NEON idiom (after `byte_word_scan` rewrites both 8-byte loops):
//! ```text
//!   lo = VecExtractLane(Bitcast(mask_v128, V128_I64), 0)
//!   hi = VecExtractLane(Bitcast(mask_v128, V128_I64), 1)
//!   if lo != 0      -> (ctz(lo) >> 3)
//!   else if hi != 0 -> (ctz(hi) >> 3) + 8
//!   else            -> 16
//! ```
//! Replacing the two 64-bit lane extractions and two branches with a single `VecMovemask`
//! (`i16`) lets AArch64 lower the hot all-zero loop path to `shrn.8b + fmov + cbnz` (1
//! SIMD->GPR crossing and 1 branch) and the mismatch exit to branchless `rbit + clz + lsr #2`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId, ValueRange,
};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_use_in_inst,
};
use crate::pipeline::{FunctionAnalysisCache, PreservedAnalyses};

enum ExtUseSite {
    NonPhi(InstId, bool, ValueId),
    PhiPred(InstId, BlockId, bool, ValueId),
}

struct JoinThreadPlan {
    eq16_bb: BlockId,
    ne16_bb: BlockId,
    body_insts: Vec<InstId>,
    ext_uses: Vec<ExtUseSite>,
}

struct VecMaskCtzPlan {
    b0: BlockId,
    b_lo: BlockId,
    b_hi_chk: BlockId,
    b_hi: BlockId,
    /// Optional intermediate 2-way Phi merge (`b_all_zero` + `b_hi` -> `b_inner_join` -> `b_join`).
    b_inner_join: Option<BlockId>,
    /// Zero target of `b_hi_chk` (may equal `b_join` or `b_inner_join` on a direct edge).
    b_all_zero: BlockId,
    b_join: BlockId,
    mask_v128: ValueId,
    offset_phi: InstId,
    offset_ty: TypeId,
    res_lo: ValueId,
    join_thread: Option<JoinThreadPlan>,
}

pub(super) fn run(func: &mut Function, analyses: &mut FunctionAnalysisCache) -> bool {
    if func.blocks.len() < 4 {
        return false;
    }
    // O(I) fast reject: require both `Ctz` and `VecExtractLane`.
    let (mut has_ctz, mut has_extract) = (false, false);
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            match func.insts[iid.index()].op {
                Opcode::Ctz => has_ctz = true,
                Opcode::VecExtractLane => has_extract = true,
                _ => {}
            }
            if has_ctz && has_extract {
                break;
            }
        }
        if has_ctz && has_extract {
            break;
        }
    }
    if !has_ctz || !has_extract {
        return false;
    }

    let mut any_changed = false;
    for _ in 0..8 {
        let plan = {
            let cfg = analyses.cfg(func);
            let mut dom_cache: Option<DomTree> = None;
            let mut found = None;
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if let Some(p) = match_vec_mask_ctz(func, cfg, &mut dom_cache, bb) {
                    found = Some(p);
                    break;
                }
            }
            found
        };
        let Some(plan) = plan else {
            break;
        };
        apply_vec_mask_ctz(func, &plan);
        func.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
        any_changed = true;
    }
    any_changed
}

#[inline]
fn def_inst(func: &Function, v: ValueId) -> Option<&Inst> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(m.def as usize)
}

/// Mirrors `wz_arm64::isel::simd::is_vec_cmp_mask` (depth <= 4) so the emitted
/// `VecMovemask` is guaranteed to qualify for the 4-bit-per-lane `shrn.8b` lowering.
fn is_vec16_cmp_mask(func: &Function, v: ValueId, depth: u32) -> bool {
    if depth > 4 || func.value_type(v) != Some(TypeId::V128_I8) {
        return false;
    }
    let Some(inst) = def_inst(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ICmp | Opcode::FCmp => true,
        Opcode::Not => !ops.is_empty() && is_vec16_cmp_mask(func, ValueId::new(ops[0]), depth + 1),
        Opcode::And | Opcode::Or | Opcode::Xor => {
            ops.len() >= 2
                && is_vec16_cmp_mask(func, ValueId::new(ops[0]), depth + 1)
                && is_vec16_cmp_mask(func, ValueId::new(ops[1]), depth + 1)
        }
        _ => false,
    }
}

/// Extracts `(mask_v128, lane)` when `v: I64` is `VecExtractLane(Bitcast(mask_v128, V128_I64), lane)`
/// (or `Trunc(Bitcast(mask_v128, I128))` / `Trunc(LShr(Bitcast(mask_v128, I128), 64))`).
fn match_v128_u64_half(func: &Function, v: ValueId) -> Option<(ValueId, u16)> {
    if func.value_type(v) != Some(TypeId::I64) {
        return None;
    }
    let inst = def_inst(func, v)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::VecExtractLane if !ops.is_empty() && (inst.aux == 0 || inst.aux == 1) => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) != Some(TypeId::V128_I64) {
                return None;
            }
            let bc = def_inst(func, src)?;
            if bc.op != Opcode::Bitcast {
                return None;
            }
            let inner = ValueId::new(*func.inst_raw_operands(bc).first()?);
            is_vec16_cmp_mask(func, inner, 0).then_some((inner, inst.aux))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) != Some(TypeId::I128) {
                return None;
            }
            let sinst = def_inst(func, src)?;
            if sinst.op == Opcode::Bitcast {
                let inner = ValueId::new(*func.inst_raw_operands(sinst).first()?);
                return is_vec16_cmp_mask(func, inner, 0).then_some((inner, 0));
            }
            if sinst.op == Opcode::LShr {
                let sops = func.inst_raw_operands(sinst);
                if sops.len() >= 2 && const_int_of(func, ValueId::new(sops[1])) == Some((64, 128)) {
                    let bc = def_inst(func, ValueId::new(sops[0]))?;
                    if bc.op == Opcode::Bitcast {
                        let inner = ValueId::new(*func.inst_raw_operands(bc).first()?);
                        return is_vec16_cmp_mask(func, inner, 0).then_some((inner, 1));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Matches a `Branch` terminator testing `word == 0` / `word != 0`.
/// Returns `(word, nonzero_bb, zero_bb)`.
fn match_zero_branch(func: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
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
    let mut cond = ValueId::new(tops[0]);
    let mut t_bb = BlockId::new(tops[1]);
    let mut e_bb = BlockId::new(tops[2]);
    if t_bb == e_bb || t_bb == bb || e_bb == bb {
        return None;
    }
    for _ in 0..3 {
        let ci = def_inst(func, cond)?;
        let cops = func.inst_raw_operands(ci);
        match ci.op {
            Opcode::Not if !cops.is_empty() => {
                std::mem::swap(&mut t_bb, &mut e_bb);
                cond = ValueId::new(cops[0]);
            }
            Opcode::Xor if cops.len() >= 2 => {
                let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| (c & 1) == 1) {
                    std::mem::swap(&mut t_bb, &mut e_bb);
                    cond = a;
                } else if const_int_of(func, a).is_some_and(|(c, _)| (c & 1) == 1) {
                    std::mem::swap(&mut t_bb, &mut e_bb);
                    cond = b;
                } else {
                    return None;
                }
            }
            Opcode::ICmp if cops.len() >= 2 => {
                let pred = ICmpPred::from_u16(ci.aux)?;
                let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                let word = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
                    a
                } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
                    b
                } else {
                    return None;
                };
                return match pred {
                    ICmpPred::Eq => Some((word, e_bb, t_bb)),
                    ICmpPred::Ne => Some((word, t_bb, e_bb)),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
    None
}

fn block_is_pure_compute(func: &Function, bb: BlockId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    for iid in func.block_insts(bb) {
        let op = func.insts[iid.index()].op;
        if iid == last {
            return matches!(op, Opcode::Jump | Opcode::Branch);
        }
        if !matches!(
            op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::Bitcast
                | Opcode::VecExtractLane
                | Opcode::ICmp
                | Opcode::Not
                | Opcode::Xor
                | Opcode::Ctz
                | Opcode::LShr
                | Opcode::Add
                | Opcode::Or
                | Opcode::Trunc
                | Opcode::ZExt
        ) {
            return false;
        }
    }
    false
}

fn single_jump_target(func: &Function, bb: BlockId) -> Option<BlockId> {
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Jump {
        return None;
    }
    Some(BlockId::new(*func.inst_raw_operands(&term).first()?))
}

fn peel_int_casts(func: &Function, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        let Some(inst) = def_inst(func, v) else {
            break;
        };
        if matches!(inst.op, Opcode::ZExt | Opcode::Trunc) {
            let ops = func.inst_raw_operands(inst);
            if let Some(&src) = ops.first() {
                let sv = ValueId::new(src);
                // Preserve width >= 8 bits so `0..15` is never truncated.
                if func.value_type(sv).and_then(|t| t.int_bits()).is_some_and(|b| b >= 8) {
                    v = sv;
                    continue;
                }
            }
        }
        break;
    }
    v
}

/// Matches `LShr(Ctz(word), 3)` (peeling width-preserving `ZExt`/`Trunc`).
fn match_ctz_div8(func: &Function, v: ValueId, word: ValueId) -> bool {
    let v = peel_int_casts(func, v);
    let Some(shr) = def_inst(func, v) else {
        return false;
    };
    if shr.op != Opcode::LShr {
        return false;
    }
    let sops = func.inst_raw_operands(shr);
    if sops.len() < 2 || const_int_of(func, ValueId::new(sops[1])).is_none_or(|(c, _)| c != 3) {
        return false;
    }
    let ctz_v = peel_int_casts(func, ValueId::new(sops[0]));
    let Some(ctz) = def_inst(func, ctz_v) else {
        return false;
    };
    ctz.op == Opcode::Ctz
        && func
            .inst_raw_operands(ctz)
            .first()
            .copied()
            .is_some_and(|u| ValueId::new(u) == word)
}

/// Matches `(ctz(word) >> 3) + 8` or `(ctz(word) >> 3) | 8` (peeling width-preserving casts).
fn match_ctz_div8_plus8(func: &Function, v: ValueId, word: ValueId) -> bool {
    let v = peel_int_casts(func, v);
    let Some(inst) = def_inst(func, v) else {
        return false;
    };
    if !matches!(inst.op, Opcode::Add | Opcode::Or) {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if const_int_of(func, b).is_some_and(|(c, _)| c == 8) {
        match_ctz_div8(func, a, word)
    } else if const_int_of(func, a).is_some_and(|(c, _)| c == 8) {
        match_ctz_div8(func, b, word)
    } else {
        false
    }
}

fn match_join_eq16_branch(
    func: &Function,
    b_join: BlockId,
    offset_phi_res: ValueId,
) -> Option<(BlockId, BlockId)> {
    let last = func.blocks[b_join.index()].last_inst;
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
    let e_bb = BlockId::new(tops[2]);
    if t_bb == e_bb || t_bb == b_join || e_bb == b_join {
        return None;
    }
    let ci = def_inst(func, cond)?;
    if ci.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(ci.aux)?;
    let cops = func.inst_raw_operands(ci);
    if cops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let matched = (const_int_of(func, b).is_some_and(|(c, _)| c == 16)
        && peel_int_casts(func, a) == offset_phi_res)
        || (const_int_of(func, a).is_some_and(|(c, _)| c == 16)
            && peel_int_casts(func, b) == offset_phi_res);
    if !matched {
        return None;
    }
    match pred {
        ICmpPred::Eq => Some((t_bb, e_bb)),
        ICmpPred::Ne => Some((e_bb, t_bb)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_plan_join_thread(
    func: &Function,
    cfg: &CfgInfo,
    dom_cache: &mut Option<DomTree>,
    b0: BlockId,
    b_all_zero: BlockId,
    b_join: BlockId,
    offset_phi: InstId,
    expected_preds: &[BlockId],
    removed_blocks: &FxHashSet<BlockId>,
) -> Option<JoinThreadPlan> {
    let join_preds = cfg.preds(b_join);
    if join_preds.len() != expected_preds.len()
        || !join_preds.iter().all(|p| expected_preds.contains(p))
    {
        return None;
    }

    let join_insts: Vec<InstId> = func.block_insts(b_join).collect();
    if join_insts.len() < 2 || join_insts[0] != offset_phi {
        return None;
    }
    // Require `offset_phi` to be the sole Phi in `b_join`.
    if func.insts[join_insts[1].index()].op == Opcode::Phi {
        return None;
    }

    let offset_phi_res = func.insts[offset_phi.index()].result;
    let (eq16_bb, ne16_bb) = match_join_eq16_branch(func, b_join, offset_phi_res)?;
    for &tgt in &[eq16_bb, ne16_bb] {
        if tgt == b0
            || tgt == b_all_zero
            || tgt == b_join
            || removed_blocks.contains(&tgt)
            || func.blocks[tgt.index()].region.is_valid()
        {
            return None;
        }
        let first = func.blocks[tgt.index()].first_inst;
        if first.is_valid() && func.insts[first.index()].op.is_eh_pad() {
            return None;
        }
    }

    let body_insts = join_insts[1..join_insts.len() - 1].to_vec();
    if body_insts.len() > 8 {
        return None;
    }
    for &iid in &body_insts {
        if !matches!(
            func.insts[iid.index()].op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ZExt
                | Opcode::Trunc
                | Opcode::PtrOffset
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Store
                | Opcode::ICmp
                | Opcode::Not
                | Opcode::Xor
        ) {
            return None;
        }
    }

    let mut join_defs = FxHashSet::default();
    join_defs.insert(offset_phi_res);
    for &iid in &body_insts {
        let r = func.insts[iid.index()].result;
        if r.is_valid() {
            join_defs.insert(r);
        }
    }

    let eq_single_pred = cfg.preds(eq16_bb) == [b_join];
    let ne_single_pred = cfg.preds(ne16_bb) == [b_join];
    let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
    let mut ext_uses = Vec::new();

    for bi in 0..func.blocks.len() {
        let u_bb = BlockId::from_usize(bi);
        if u_bb == b_join || removed_blocks.contains(&u_bb) || !cfg.is_reachable(u_bb) {
            continue;
        }
        for u_iid in func.block_insts(u_bb) {
            let inst = &func.insts[u_iid.index()];
            if inst.op == Opcode::Phi {
                let mut ok = true;
                func.for_each_phi_incoming(inst, |pred, val| {
                    if !ok || !join_defs.contains(&val) {
                        return;
                    }
                    if pred == b_join {
                        if u_bb != eq16_bb && u_bb != ne16_bb {
                            ok = false;
                        }
                    } else if eq_single_pred && dom.dominates(eq16_bb, pred) {
                        ext_uses.push(ExtUseSite::PhiPred(u_iid, pred, true, val));
                    } else if ne_single_pred && dom.dominates(ne16_bb, pred) {
                        ext_uses.push(ExtUseSite::PhiPred(u_iid, pred, false, val));
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    return None;
                }
            } else {
                let mut ok = true;
                for_each_inst_value_use(func, inst, |val| {
                    if !ok || !join_defs.contains(&val) {
                        return;
                    }
                    if eq_single_pred && dom.dominates(eq16_bb, u_bb) {
                        ext_uses.push(ExtUseSite::NonPhi(u_iid, true, val));
                    } else if ne_single_pred && dom.dominates(ne16_bb, u_bb) {
                        ext_uses.push(ExtUseSite::NonPhi(u_iid, false, val));
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
    }

    Some(JoinThreadPlan {
        eq16_bb,
        ne16_bb,
        body_insts,
        ext_uses,
    })
}

fn match_vec_mask_ctz(
    func: &Function,
    cfg: &CfgInfo,
    dom_cache: &mut Option<DomTree>,
    b0: BlockId,
) -> Option<VecMaskCtzPlan> {
    if func.blocks[b0.index()].region.is_valid() {
        return None;
    }
    let (lo, b_lo, b_hi_chk) = match_zero_branch(func, b0)?;
    let (mask_v128, lane0) = match_v128_u64_half(func, lo)?;
    if lane0 != 0 {
        return None;
    }

    if cfg.preds(b_lo) != [b0]
        || cfg.preds(b_hi_chk) != [b0]
        || !block_is_pure_compute(func, b_lo)
        || !block_is_pure_compute(func, b_hi_chk)
    {
        return None;
    }
    let b_join = single_jump_target(func, b_lo)?;
    if b_join == b0 || b_join == b_lo || b_join == b_hi_chk {
        return None;
    }

    let (hi, b_hi, b_all_zero) = match_zero_branch(func, b_hi_chk)?;
    let (mask_v128_hi, lane1) = match_v128_u64_half(func, hi)?;
    if lane1 != 1 || mask_v128_hi != mask_v128 {
        return None;
    }
    if b_hi == b_lo || b_hi == b0 || b_hi == b_join || cfg.preds(b_hi) != [b_hi_chk] {
        return None;
    }
    if !block_is_pure_compute(func, b_hi) {
        return None;
    }
    let hi_target = single_jump_target(func, b_hi)?;

    let mut removed_blocks = FxHashSet::default();
    removed_blocks.insert(b_lo);
    removed_blocks.insert(b_hi_chk);
    removed_blocks.insert(b_hi);

    let (b_inner_join, inner_phi_val, flat_az_pred, expected_join_preds): (
        Option<BlockId>,
        Option<ValueId>,
        Option<BlockId>,
        Vec<BlockId>,
    ) = if hi_target == b_join {
        // Flat 3-way Phi merge: `b_lo`, `b_hi`, `b_all_zero` (or `b_hi_chk`) -> `b_join`.
        let az_pred = if b_all_zero == b_join {
            b_hi_chk
        } else {
            if b_all_zero == b0
                || b_all_zero == b_lo
                || b_all_zero == b_hi
                || b_all_zero == b_hi_chk
                || cfg.preds(b_all_zero) != [b_hi_chk]
                || !block_is_pure_compute(func, b_all_zero)
                || single_jump_target(func, b_all_zero) != Some(b_join)
            {
                return None;
            }
            b_all_zero
        };
        (None, None, Some(az_pred), vec![b_lo, b_hi, az_pred])
    } else {
        // 2-level nested Phi merge (`httparse` shape):
        //   `b_all_zero` (or `b_hi_chk`) + `b_hi` -> `b_inner_join` -> `b_join`,
        //   `b_lo` -> `b_join`.
        let b_inner = hi_target;
        if b_inner == b0
            || b_inner == b_lo
            || b_inner == b_hi_chk
            || b_inner == b_hi
            || b_inner == b_join
            || single_jump_target(func, b_inner) != Some(b_join)
        {
            return None;
        }
        let az_inner_pred = if b_all_zero == b_inner {
            b_hi_chk
        } else {
            if b_all_zero == b0
                || b_all_zero == b_lo
                || b_all_zero == b_hi
                || b_all_zero == b_hi_chk
                || b_all_zero == b_join
                || cfg.preds(b_all_zero) != [b_hi_chk]
                || !block_is_pure_compute(func, b_all_zero)
                || single_jump_target(func, b_all_zero) != Some(b_inner)
            {
                return None;
            }
            b_all_zero
        };
        let inner_preds = cfg.preds(b_inner);
        if inner_preds.len() != 2
            || !inner_preds.contains(&b_hi)
            || !inner_preds.contains(&az_inner_pred)
        {
            return None;
        }
        let inner_insts: Vec<InstId> = func.block_insts(b_inner).collect();
        if inner_insts.len() != 2 {
            return None;
        }
        let inner_phi = func.insts[inner_insts[0].index()];
        if inner_phi.op != Opcode::Phi {
            return None;
        }
        let incs = func.phi_incomings(&inner_phi);
        let v_hi = incs.iter().find(|&&(p, _)| p == b_hi).map(|&(_, v)| v)?;
        let v_az = incs
            .iter()
            .find(|&&(p, _)| p == az_inner_pred)
            .map(|&(_, v)| v)?;
        if !const_int_of(func, v_az).is_some_and(|(c, _)| c == 16)
            || !match_ctz_div8_plus8(func, v_hi, hi)
        {
            return None;
        }
        removed_blocks.insert(b_inner);
        (
            Some(b_inner),
            Some(inner_phi.result),
            None,
            vec![b_lo, b_inner],
        )
    };

    let mut removed_defs = FxHashSet::default();
    for &rb in &removed_blocks {
        for iid in func.block_insts(rb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                removed_defs.insert(r);
            }
        }
    }

    // Inspect all Phis in `b_join`: find the offset Phi and ensure every other Phi agrees on
    // the merged paths and does not capture removed definitions.
    let mut offset_phi_found: Option<(InstId, TypeId, ValueId)> = None;
    for iid in func.block_insts(b_join) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        let v_lo = incs.iter().find(|&&(p, _)| p == b_lo).map(|&(_, v)| v)?;
        if let Some(b_inner) = b_inner_join {
            let v_in = incs.iter().find(|&&(p, _)| p == b_inner).map(|&(_, v)| v)?;
            if offset_phi_found.is_none()
                && Some(v_in) == inner_phi_val
                && match_ctz_div8(func, v_lo, lo)
            {
                let ty = func.value_type(inst.result)?;
                if !matches!(ty, TypeId::I16 | TypeId::I32 | TypeId::I64) {
                    return None;
                }
                offset_phi_found = Some((iid, ty, v_lo));
            } else if v_lo != v_in || removed_defs.contains(&v_lo) {
                return None;
            }
        } else {
            let az_pred = flat_az_pred?;
            let v_hi = incs.iter().find(|&&(p, _)| p == b_hi).map(|&(_, v)| v)?;
            let v_az = incs.iter().find(|&&(p, _)| p == az_pred).map(|&(_, v)| v)?;
            if offset_phi_found.is_none()
                && const_int_of(func, v_az).is_some_and(|(c, _)| c == 16)
                && match_ctz_div8(func, v_lo, lo)
                && match_ctz_div8_plus8(func, v_hi, hi)
            {
                let ty = func.value_type(inst.result)?;
                if !matches!(ty, TypeId::I16 | TypeId::I32 | TypeId::I64) {
                    return None;
                }
                offset_phi_found = Some((iid, ty, v_lo));
            } else if v_lo != v_hi || removed_defs.contains(&v_lo) || removed_defs.contains(&v_az)
            {
                return None;
            }
        }
    }

    let (offset_phi, offset_ty, res_lo) = offset_phi_found?;

    // Verify no value defined inside `removed_blocks` escapes outside those blocks
    // (other than `offset_phi` in `b_join`).
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if removed_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if iid == offset_phi {
                continue;
            }
            let mut escapes = false;
            if inst.op == Opcode::Phi {
                func.for_each_phi_incoming(inst, |_, v| {
                    if removed_defs.contains(&v) {
                        escapes = true;
                    }
                });
            } else {
                for_each_inst_value_use(func, inst, |v| {
                    if removed_defs.contains(&v) {
                        escapes = true;
                    }
                });
            }
            if escapes {
                return None;
            }
        }
    }

    let join_thread = try_plan_join_thread(
        func,
        cfg,
        dom_cache,
        b0,
        b_all_zero,
        b_join,
        offset_phi,
        &expected_join_preds,
        &removed_blocks,
    );

    Some(VecMaskCtzPlan {
        b0,
        b_lo,
        b_hi_chk,
        b_hi,
        b_inner_join,
        b_all_zero,
        b_join,
        mask_v128,
        offset_phi,
        offset_ty,
        res_lo,
        join_thread,
    })
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let inst = if val == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: v,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(val));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: v,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        }
    };
    let iid = func.append_inst(bb, inst);
    func.values[v.index()].def = iid.raw();
    v
}

fn clone_join_body(
    func: &mut Function,
    dst_bb: BlockId,
    body_insts: &[InstId],
    offset_phi_res: ValueId,
    offset_replacement: ValueId,
) -> FxHashMap<ValueId, ValueId> {
    let mut map = FxHashMap::default();
    map.insert(offset_phi_res, offset_replacement);
    for &iid in body_insts {
        let orig = func.insts[iid.index()];
        let (os, ol) = match orig.op {
            Opcode::ConstInt | Opcode::ConstZero => (orig.ops_start, orig.ops_len),
            _ => {
                let orig_ops: Vec<u32> = func.inst_raw_operands(&orig).to_vec();
                let new_ops: Vec<u32> = orig_ops
                    .into_iter()
                    .map(|raw| {
                        let v = ValueId::new(raw);
                        map.get(&v).copied().unwrap_or(v).raw()
                    })
                    .collect();
                func.push_operands(&new_ops)
            }
        };
        let new_res = if orig.result.is_valid() {
            let ty = func.value_type(orig.result).unwrap_or(TypeId::I64);
            let nv = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
            map.insert(orig.result, nv);
            nv
        } else {
            ValueId::INVALID
        };
        let new_iid = func.append_inst(
            dst_bb,
            Inst {
                op: orig.op,
                flags: orig.flags,
                result: new_res,
                ops_start: os,
                ops_len: ol,
                aux: orig.aux,
            },
        );
        if new_res.is_valid() {
            func.values[new_res.index()].def = new_iid.raw();
        }
    }
    map
}

fn patch_target_phis_from_join(
    func: &mut Function,
    tgt_bb: BlockId,
    old_pred: BlockId,
    new_pred: BlockId,
    val_map: &FxHashMap<ValueId, ValueId>,
) {
    let phis: Vec<InstId> = func
        .block_insts(tgt_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let inst = func.insts[pid.index()];
        let mut changed = false;
        let mut new_ops = Vec::with_capacity(inst.ops_len as usize);
        for (pred, val) in func.phi_incomings(&inst) {
            if pred == old_pred {
                let mapped = val_map.get(&val).copied().unwrap_or(val);
                new_ops.push(new_pred.raw());
                new_ops.push(mapped.raw());
                changed = true;
            } else {
                new_ops.push(pred.raw());
                new_ops.push(val.raw());
            }
        }
        if changed {
            let (ns, nl) = func.push_operands(&new_ops);
            func.insts[pid.index()].ops_start = ns;
            func.insts[pid.index()].ops_len = nl;
        }
    }
}

fn disconnect_block(func: &mut Function, dead_bb: BlockId) {
    let insts: Vec<InstId> = func.block_insts(dead_bb).collect();
    for iid in insts {
        func.unlink_inst(iid);
    }
    func.append_inst(
        dead_bb,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
}

fn apply_vec_mask_ctz(func: &mut Function, p: &VecMaskCtzPlan) {
    let b_found = func.create_block();
    func.blocks[b_found.index()].cold = func.blocks[p.b0.index()].cold;
    func.blocks[b_found.index()].region = func.blocks[p.b0.index()].region;

    let has_dedicated_az = p.b_all_zero != p.b_join && Some(p.b_all_zero) != p.b_inner_join;
    let az_branch_target = if p.join_thread.is_some() {
        if has_dedicated_az {
            p.b_all_zero
        } else {
            let blk = func.create_block();
            func.blocks[blk.index()].cold = func.blocks[p.b0.index()].cold;
            func.blocks[blk.index()].region = func.blocks[p.b0.index()].region;
            blk
        }
    } else if has_dedicated_az {
        p.b_all_zero
    } else {
        p.b_join
    };

    // 1. In `b0`, emit `mm = VecMovemask(mask_v128)` (`i16`) and `is_zero = ICmp(Eq, mm, 0)`,
    //    then rewrite `b0`'s terminator to `Branch(is_zero, az_branch_target, b_found)`.
    let b0_term = func.blocks[p.b0.index()].last_inst;
    let mm_val = func.alloc_value(func.insts.len() as u32, TypeId::I16, ValueFlags::NONE);
    let (mm_s, mm_l) = func.push_operands(&[p.mask_v128.raw()]);
    let mm_iid = func.insert_inst_before(
        b0_term,
        Inst {
            op: Opcode::VecMovemask,
            flags: InstFlags::NONE,
            result: mm_val,
            ops_start: mm_s,
            ops_len: mm_l,
            aux: 0,
        },
    );
    func.values[mm_val.index()].def = mm_iid.raw();

    let zero16 = insert_const_int_before(func, b0_term, TypeId::I16, 0);
    let is_zero = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let (iz_s, iz_l) = func.push_operands(&[mm_val.raw(), zero16.raw()]);
    let iz_iid = func.insert_inst_before(
        b0_term,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: is_zero,
            ops_start: iz_s,
            ops_len: iz_l,
            aux: ICmpPred::Eq as u16,
        },
    );
    func.values[is_zero.index()].def = iz_iid.raw();

    let (br_s, br_l) =
        func.push_operands(&[is_zero.raw(), az_branch_target.raw(), b_found.raw()]);
    func.insts[b0_term.index()] = Inst {
        op: Opcode::Branch,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: br_s,
        ops_len: br_l,
        aux: 0,
    };

    // 2. In `b_found`, emit `ctz16 = Ctz(mm)` (guaranteed in `[0, 15]` since `mm != 0`)
    //    and widen to `offset_ty` if needed.
    let ctz16 = func.alloc_value(func.insts.len() as u32, TypeId::I16, ValueFlags::NONE);
    let (c_s, c_l) = func.push_operands(&[mm_val.raw()]);
    let c_iid = func.append_inst(
        b_found,
        Inst {
            op: Opcode::Ctz,
            flags: InstFlags::NONE,
            result: ctz16,
            ops_start: c_s,
            ops_len: c_l,
            aux: 0,
        },
    );
    func.values[ctz16.index()].def = c_iid.raw();
    // Exact mathematical bound because `b_found` is entered strictly when `mm != 0`.
    func.set_value_range(ctz16, ValueRange::new(0, 15));

    let found_idx = if p.offset_ty == TypeId::I16 {
        ctz16
    } else {
        let ext = func.alloc_value(func.insts.len() as u32, p.offset_ty, ValueFlags::NONE);
        let (e_s, e_l) = func.push_operands(&[ctz16.raw()]);
        let e_iid = func.append_inst(
            b_found,
            Inst {
                op: Opcode::ZExt,
                flags: InstFlags::NONE,
                result: ext,
                ops_start: e_s,
                ops_len: e_l,
                aux: 0,
            },
        );
        func.values[ext.index()].def = e_iid.raw();
        func.set_value_range(ext, ValueRange::new(0, 15));
        ext
    };

    if let Some(jt) = &p.join_thread {
        let offset_phi_res = func.insts[p.offset_phi.index()].result;

        // 3A. Thread `az_branch_target` directly to `jt.eq16_bb` with `offset = 16`.
        if has_dedicated_az {
            let az_term = func.blocks[az_branch_target.index()].last_inst;
            if az_term.is_valid() {
                func.unlink_inst(az_term);
            }
        }
        let c16 = append_const_int(func, az_branch_target, p.offset_ty, 16);
        let eq_map = clone_join_body(
            func,
            az_branch_target,
            &jt.body_insts,
            offset_phi_res,
            c16,
        );
        let (je_s, je_l) = func.push_operands(&[jt.eq16_bb.raw()]);
        func.append_inst(
            az_branch_target,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: je_s,
                ops_len: je_l,
                aux: 0,
            },
        );

        // 3B. Thread `b_found` directly to `jt.ne16_bb` with `offset = found_idx` (`[0, 15]`).
        let ne_map = clone_join_body(func, b_found, &jt.body_insts, offset_phi_res, found_idx);
        let (jn_s, jn_l) = func.push_operands(&[jt.ne16_bb.raw()]);
        func.append_inst(
            b_found,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: jn_s,
                ops_len: jn_l,
                aux: 0,
            },
        );

        // 3C. Rewrite dominated external uses of `b_join` definitions and successor Phis.
        for site in &jt.ext_uses {
            match *site {
                ExtUseSite::NonPhi(u_iid, is_eq16, old_v) => {
                    let map = if is_eq16 { &eq_map } else { &ne_map };
                    if let Some(&new_v) = map.get(&old_v) {
                        replace_use_in_inst(func, u_iid, old_v, new_v);
                    }
                }
                ExtUseSite::PhiPred(pid, target_pred, is_eq16, old_v) => {
                    let map = if is_eq16 { &eq_map } else { &ne_map };
                    if let Some(&new_v) = map.get(&old_v) {
                        let inst = func.insts[pid.index()];
                        let mut new_ops = Vec::with_capacity(inst.ops_len as usize);
                        for (pred, val) in func.phi_incomings(&inst) {
                            new_ops.push(pred.raw());
                            new_ops.push(if pred == target_pred && val == old_v {
                                new_v.raw()
                            } else {
                                val.raw()
                            });
                        }
                        let (ns, nl) = func.push_operands(&new_ops);
                        func.insts[pid.index()].ops_start = ns;
                        func.insts[pid.index()].ops_len = nl;
                    }
                }
            }
        }
        patch_target_phis_from_join(func, jt.eq16_bb, p.b_join, az_branch_target, &eq_map);
        patch_target_phis_from_join(func, jt.ne16_bb, p.b_join, b_found, &ne_map);

        disconnect_block(func, p.b_join);
    } else {
        // Non-threaded path: jump `b_found` (and `b_all_zero` if nested) into `b_join`.
        let (j_s, j_l) = func.push_operands(&[p.b_join.raw()]);
        func.append_inst(
            b_found,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_s,
                ops_len: j_l,
                aux: 0,
            },
        );

        let nested_az_c16 = if p.b_inner_join.is_some() {
            if has_dedicated_az {
                let az_term = func.blocks[p.b_all_zero.index()].last_inst;
                let c16 = insert_const_int_before(func, az_term, p.offset_ty, 16);
                let (ja_s, ja_l) = func.push_operands(&[p.b_join.raw()]);
                func.insts[az_term.index()] = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: ja_s,
                    ops_len: ja_l,
                    aux: 0,
                };
                Some((p.b_all_zero, c16))
            } else {
                let c16 = insert_const_int_before(func, b0_term, p.offset_ty, 16);
                Some((p.b0, c16))
            }
        } else {
            None
        };

        let phis: Vec<InstId> = func
            .block_insts(p.b_join)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for pid in phis {
            let inst = func.insts[pid.index()];
            let mut new_ops = Vec::with_capacity(inst.ops_len as usize);
            for (pred, val) in func.phi_incomings(&inst) {
                if pred == p.b_hi {
                    continue;
                }
                if pred == p.b_lo {
                    new_ops.push(b_found.raw());
                    new_ops.push(if pid == p.offset_phi && val == p.res_lo {
                        found_idx.raw()
                    } else {
                        val.raw()
                    });
                } else if Some(pred) == p.b_inner_join {
                    if let Some((az_pred, c16)) = nested_az_c16 {
                        new_ops.push(az_pred.raw());
                        new_ops.push(if pid == p.offset_phi {
                            c16.raw()
                        } else {
                            val.raw()
                        });
                    }
                } else if p.b_inner_join.is_none() && p.b_all_zero == p.b_join && pred == p.b_hi_chk
                {
                    new_ops.push(p.b0.raw());
                    new_ops.push(val.raw());
                } else {
                    new_ops.push(pred.raw());
                    new_ops.push(val.raw());
                }
            }
            let (ns, nl) = func.push_operands(&new_ops);
            func.insts[pid.index()].ops_start = ns;
            func.insts[pid.index()].ops_len = nl;
        }
    }

    // 4. Disconnect now-unreachable blocks (`b_lo`, `b_hi_chk`, `b_hi`, and optional `b_inner_join`).
    for dead_bb in [p.b_lo, p.b_hi_chk, p.b_hi] {
        disconnect_block(func, dead_bb);
    }
    if let Some(b_inner) = p.b_inner_join {
        disconnect_block(func, b_inner);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
        Opcode, TypeId, ValueId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use super::const_int_of;

    use crate::fuzz::diff_check_module;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SwarToSimdPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn fuses_16byte_mask_two_half_ctz_into_vec_movemask_with_exact_parity() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // `find_first_invalid(ptr) -> i64`: loads 16 bytes, computes `mask = Not(ICmp(Eq, v, 0))`
        // (0xFF where byte != 0), extracts lo/hi u64 halves, runs two-half ctz scan.
        let fid = mb.declare_function(
            "find_first_nz16",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let p = b.param(0);
            let b0 = b.create_block();
            let b_lo = b.create_block();
            let b_hi_chk = b.create_block();
            let b_hi = b.create_block();
            let b_none = b.create_block();
            let b_join = b.create_block();

            b.switch_to_block(b0);
            let v = b.load(p, TypeId::V128_I8, 1);
            let vz = b.const_zero(TypeId::V128_I8);
            let eq = b.icmp(ICmpPred::Eq, v, vz);
            let mask = b.unop(Opcode::Not, InstFlags::NONE, eq);
            let v64 = b.cast(Opcode::Bitcast, mask, TypeId::V128_I64);
            let lo = b.vec_extract_lane(v64, 0);
            let hi = b.vec_extract_lane(v64, 1);
            let z64 = b.const_int(TypeId::I64, 0);
            let c3 = b.const_int(TypeId::I64, 3);
            let lo_zero = b.icmp(ICmpPred::Eq, lo, z64);
            b.branch(lo_zero, b_hi_chk, b_lo);

            b.switch_to_block(b_lo);
            let cl = b.unop(Opcode::Ctz, InstFlags::NONE, lo);
            let dl = b.binop(Opcode::LShr, InstFlags::NONE, cl, c3);
            let tl = b.cast(Opcode::Trunc, dl, TypeId::I32);
            let zl = b.cast(Opcode::ZExt, tl, TypeId::I64);
            b.jump(b_join);

            b.switch_to_block(b_hi_chk);
            let hi_zero = b.icmp(ICmpPred::Eq, hi, z64);
            b.branch(hi_zero, b_none, b_hi);

            b.switch_to_block(b_hi);
            let ch = b.unop(Opcode::Ctz, InstFlags::NONE, hi);
            let dh = b.binop(Opcode::LShr, InstFlags::NONE, ch, c3);
            let th = b.cast(Opcode::Trunc, dh, TypeId::I32);
            let c8 = b.const_int(TypeId::I32, 8);
            let ah = b.binop(Opcode::Add, InstFlags::NONE, th, c8);
            let zh = b.cast(Opcode::ZExt, ah, TypeId::I64);
            b.jump(b_join);

            b.switch_to_block(b_none);
            let c16 = b.const_int(TypeId::I64, 16);
            b.jump(b_join);

            b.switch_to_block(b_join);
            let (_, res) = b.phi(TypeId::I64, &[(b_lo, zl), (b_hi, zh), (b_none, c16)]);
            b.ret(&[res]);
            b.finish();
        }
        // Driver takes `(lo_bytes, hi_bytes)` to store into a 16-byte stack buffer and test all 17 positions.
        let drv = mb.declare_function(
            "drv",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let lo_in = b.param(0);
            let hi_in = b.param(1);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let slot = b.create_slot(16, 16);
            let sp = b.addr_of_slot(slot);
            b.store(sp, lo_in, 8);
            let c8 = b.const_int(TypeId::I64, 8);
            let sp8 = b.ptr_offset(sp, c8);
            b.store(sp8, hi_in, 8);
            let r = b.call(fid, &[sp], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let has_mm = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::VecMovemask)
        });
        let has_extract = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::VecExtractLane)
        });
        assert!(has_mm, "expected VecMovemask fusion; IR:\n{}", wz_ir::print_module(&after));
        assert!(!has_extract, "dead VecExtractLane ops must be eliminated");

        // Test all-zero (16), every single byte index 0..15, and multi-byte masks.
        let mut inputs: Vec<(u64, u64)> = vec![(0, 0), (u64::MAX, u64::MAX), (0, u64::MAX)];
        for pos in 0..16u32 {
            if pos < 8 {
                inputs.push((0x5au64 << (pos * 8), 0x7700_0000_0000_0000));
            } else {
                inputs.push((0, 0x5au64 << ((pos - 8) * 8)));
            }
        }
        for (lo, hi) in inputs {
            diff_check_module(
                &before,
                &after,
                drv,
                &[InterpValue::i64(lo as i64), InterpValue::i64(hi as i64)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn fuses_nested_2level_httparse_loop_and_threads_eq16_join_with_exact_parity() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Models `httparse`'s exact 16-byte NEON loop:
        //   loop: load v16i8 -> mask -> 2-level nested Phi (`b_inner_join` -> `b_join`) ->
        //   `ptr_offset` + `store cursor` + `icmp.eq(offset, 16) ? latch : exit`.
        let fid = mb.declare_function(
            "scan_zeros_loop",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let base = b.param(0);
            let len = b.param(1);
            let cursor_slot = b.param(2);

            let entry = b.create_block();
            let hdr = b.create_block();
            let b_lo = b.create_block();
            let b_hi_chk = b.create_block();
            let b_none = b.create_block();
            let b_hi = b.create_block();
            let b_inner = b.create_block();
            let b_join = b.create_block();
            let latch = b.create_block();
            let exit = b.create_block();

            b.switch_to_block(entry);
            let base_i = b.cast(Opcode::PtrToInt, base, TypeId::I64);
            let end_i = b.binop(Opcode::Add, InstFlags::NONE, base_i, len);
            let vz = b.const_zero(TypeId::V128_I8);
            let z64 = b.const_int(TypeId::I64, 0);
            let c3 = b.const_int(TypeId::I64, 3);
            let c8_32 = b.const_int(TypeId::I32, 8);
            let c16_32 = b.const_int(TypeId::I32, 16);
            let c16_64 = b.const_int(TypeId::I64, 16);
            b.store(cursor_slot, base, 8);
            let has_16 = b.icmp(ICmpPred::Uge, len, c16_64);
            b.branch(has_16, hdr, exit);

            b.switch_to_block(hdr);
            let (cur_phi_iid, cur_ptr) = b.phi(TypeId::PTR, &[(entry, base)]);
            let v = b.load(cur_ptr, TypeId::V128_I8, 1);
            let eq = b.icmp(ICmpPred::Eq, v, vz);
            let mask = b.unop(Opcode::Not, InstFlags::NONE, eq);
            let v64 = b.cast(Opcode::Bitcast, mask, TypeId::V128_I64);
            let lo = b.vec_extract_lane(v64, 0);
            let hi = b.vec_extract_lane(v64, 1);
            let lo_zero = b.icmp(ICmpPred::Eq, lo, z64);
            b.branch(lo_zero, b_hi_chk, b_lo);

            b.switch_to_block(b_lo);
            let cl = b.unop(Opcode::Ctz, InstFlags::NONE, lo);
            let dl = b.binop(Opcode::LShr, InstFlags::NONE, cl, c3);
            let tl = b.cast(Opcode::Trunc, dl, TypeId::I32);
            b.jump(b_join);

            b.switch_to_block(b_hi_chk);
            let hi_zero = b.icmp(ICmpPred::Eq, hi, z64);
            b.branch(hi_zero, b_none, b_hi);

            b.switch_to_block(b_none);
            b.jump(b_inner);

            b.switch_to_block(b_hi);
            let ch = b.unop(Opcode::Ctz, InstFlags::NONE, hi);
            let dh = b.binop(Opcode::LShr, InstFlags::NONE, ch, c3);
            let th = b.cast(Opcode::Trunc, dh, TypeId::I32);
            let ah = b.binop(Opcode::Add, InstFlags::NONE, th, c8_32);
            b.jump(b_inner);

            b.switch_to_block(b_inner);
            let (_, inner_res) = b.phi(TypeId::I32, &[(b_none, c16_32), (b_hi, ah)]);
            b.jump(b_join);

            b.switch_to_block(b_join);
            let (_, off32) = b.phi(TypeId::I32, &[(b_inner, inner_res), (b_lo, tl)]);
            let off64 = b.cast(Opcode::ZExt, off32, TypeId::I64);
            let next_ptr = b.ptr_offset(cur_ptr, off64);
            b.store(cursor_slot, next_ptr, 8);
            let is_16 = b.icmp(ICmpPred::Eq, off64, c16_64);
            b.branch(is_16, latch, exit);

            b.switch_to_block(latch);
            let next_i = b.cast(Opcode::PtrToInt, next_ptr, TypeId::I64);
            let rem = b.binop(Opcode::Sub, InstFlags::NONE, end_i, next_i);
            let more = b.icmp(ICmpPred::Uge, rem, c16_64);
            b.branch(more, hdr, exit);
            b.add_phi_incoming(cur_phi_iid, latch, next_ptr);

            b.switch_to_block(exit);
            let final_ptr = b.load(cursor_slot, TypeId::PTR, 8);
            let final_i = b.cast(Opcode::PtrToInt, final_ptr, TypeId::I64);
            let dist = b.binop(Opcode::Sub, InstFlags::NONE, final_i, base_i);
            b.ret(&[dist]);
            b.finish();
        }

        let drv = mb.declare_function(
            "drv_loop",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let w0 = b.param(0);
            let w1 = b.param(1);
            let w2 = b.param(2);
            let w3 = b.param(3);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let buf = b.create_slot(32, 16);
            let cursor = b.create_slot(8, 8);
            let bp = b.addr_of_slot(buf);
            let cp = b.addr_of_slot(cursor);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c24 = b.const_int(TypeId::I64, 24);
            let c32 = b.const_int(TypeId::I64, 32);
            b.store(bp, w0, 8);
            let p1 = b.ptr_offset(bp, c8);
            b.store(p1, w1, 8);
            let p2 = b.ptr_offset(bp, c16);
            b.store(p2, w2, 8);
            let p3 = b.ptr_offset(bp, c24);
            b.store(p3, w3, 8);
            let r = b.call(fid, &[bp, c32, cp], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let has_mm = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::VecMovemask)
        });
        let has_extract = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::VecExtractLane)
        });
        // Check that `icmp.eq(off64, 16)` was threaded away completely (no `ICmp(Eq, _, 16)` remains).
        let has_eq16 = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &f.insts[iid.index()];
                inst.op == Opcode::ICmp
                    && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Eq)
                    && f.inst_raw_operands(inst)
                        .iter()
                        .any(|&r| const_int_of(f, ValueId::new(r)).is_some_and(|(c, _)| c == 16))
            })
        });
        assert!(has_mm, "expected VecMovemask fusion; IR:\n{}", wz_ir::print_module(&after));
        assert!(!has_extract, "dead VecExtractLane ops must be eliminated");
        assert!(
            !has_eq16,
            "expected join-block `== 16` check to be threaded out of loop; IR:\n{}",
            wz_ir::print_module(&after)
        );

        let test_cases: Vec<(u64, u64, u64, u64)> = vec![
            (0, 0, 0, 0),
            (0x01, 0, 0, 0),
            (0, 0x0100, 0, 0),
            (0, 0, 0x0042_0000, 0),
            (0, 0, 0, 0x8000_0000_0000_0000),
            (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
        ];
        for (w0, w1, w2, w3) in test_cases {
            diff_check_module(
                &before,
                &after,
                drv,
                &[
                    InterpValue::i64(w0 as i64),
                    InterpValue::i64(w1 as i64),
                    InterpValue::i64(w2 as i64),
                    InterpValue::i64(w3 as i64),
                ],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
