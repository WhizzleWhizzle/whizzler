//! Pointer-induction strength reduction for counted slice / `VecDeque` loops.
//!
//! Rust slice and `VecDeque::Iter` folds frequently lower to:
//! ```text
//! bb0:
//!   %empty = icmp.eq %start, %end
//!   br %empty, %skip, %preheader
//! %preheader:
//!   %diff = sub.nuw (ptrtoint %end), (ptrtoint %start)
//!   %cnt  = udiv.exact %diff, S
//!   jmp %header
//! %header:
//!   %i = phi [%preheader: 0], [%latch: %i_next]
//!   %off = mul %i, S
//!   %p = ptr_offset %start, %off
//!   ... (uses %p, never %i) ...
//! %latch:
//!   %i_next = add %i, 1
//!   %done = icmp.eq %i_next, %cnt
//!   br %done, %exit, %header
//! ```
//! Replacing `%i` with a direct pointer induction variable `%p = phi [%preheader: %start],
//! [%latch: ptr_offset(%p, S)]` and exit comparison `icmp.eq %p_next, %end` eliminates BOTH
//! the pre-loop 64-bit `udiv.exact` (magic `umulh` division on every call) AND the in-loop
//! stride multiplication (e.g. `VecDeque::Iter<EncodedBuf>::fold` with `S = 80` in `hyper`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with,
    unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};
use wz_target::OptLevel;

#[path = "ptr_iv_fold/stride_iv.rs"]
mod stride_iv;
#[path = "ptr_iv_fold/unroll_count.rs"]
mod unroll_count;

/// Converts `udiv.exact((end - start), S)` counted loops into direct pointer induction.
#[derive(Clone, Copy, Debug, Default)]
pub struct PtrIvFoldPass;

impl FunctionPass for PtrIvFoldPass {
    fn name(&self) -> &'static str {
        "ptr-iv-fold"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || func.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast O(I) pre-scan: skip functions without back-edges or candidate ops.
        let cfg_info = analyses.cfg(func).clone();
        if !crate::pipeline::cfg_has_rpo_back_edge(&cfg_info) {
            return Ok(PreservedAnalyses::ALL);
        }
        let has_exact_div = (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &func.insts[iid.index()];
                matches!(inst.op, Opcode::UDiv | Opcode::LShr)
                    && inst.flags.contains(InstFlags::EXACT)
            })
        });
        let dom = DomTree::compute(func, &cfg_info);
        let loops = LoopForest::compute(func, &cfg_info, &dom);
        if loops.loops.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        if !has_exact_div {
            let mut changed = stride_iv::run(func, &cfg_info, &dom, &loops);
            if cfg.level == OptLevel::Aggressive {
                let (cfg2, dom2, loops2) = if changed {
                    let c = CfgInfo::compute(func);
                    let d = DomTree::compute(func, &c);
                    let l = LoopForest::compute(func, &c, &d);
                    (c, d, l)
                } else {
                    (cfg_info, dom, loops)
                };
                if unroll_count::run(func, &cfg2, &dom2, &loops2) {
                    changed = true;
                }
            }
            return Ok(if changed { PreservedAnalyses::NONE } else { PreservedAnalyses::ALL });
        }

        // Build value use counts/lists once per candidate function across all blocks
        // (including unreachable blocks so unlinking never leaves stale verifier refs).
        let mut uses: Vec<Vec<InstId>> = vec![Vec::new(); func.values.len()];
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                for_each_inst_value_use(func, &inst, |v| {
                    if v.is_valid() && v.index() < uses.len() {
                        uses[v.index()].push(iid);
                    }
                });
            }
        }

        struct Candidate {
            header: BlockId,
            preheader: BlockId,
            latch: BlockId,
            iv_phi_iid: InstId,
            iv_val: ValueId,
            start_ptr: ValueId,
            end_ptr: ValueId,
            stride: u64,
            ptr_offs: Vec<InstId>,
            mul_iids: Vec<InstId>,
            iv_next_iid: InstId,
            cmp_iid: InstId,
            cmp_pred: ICmpPred,
        }

        let mut cands: Vec<Candidate> = Vec::new();
        let mut used_headers: FxHashSet<BlockId> = FxHashSet::default();

        for lp in &loops.loops {
            let hdr = lp.header;
            if !used_headers.insert(hdr) {
                continue;
            }
            let preds = cfg_info.preds(hdr);
            let mut preheaders = Vec::new();
            let mut latches = Vec::new();
            for &p in preds {
                if !cfg_info.is_reachable(p) {
                    continue;
                }
                if lp.blocks.contains(&p) {
                    latches.push(p);
                } else {
                    preheaders.push(p);
                }
            }
            if preheaders.len() != 1 || latches.len() != 1 {
                continue;
            }
            let preheader = preheaders[0];
            let latch = latches[0];
            let latch_last = func.blocks[latch.index()].last_inst;
            if latch_last.is_invalid() {
                continue;
            }
            let latch_term = func.insts[latch_last.index()];
            if latch_term.op != Opcode::Branch {
                continue;
            }
            let lt_ops = func.inst_raw_operands(&latch_term);
            if lt_ops.len() < 3 {
                continue;
            }
            let cond_v = ValueId::new(lt_ops[0]);
            let t_bb = BlockId::new(lt_ops[1]);
            let f_bb = BlockId::new(lt_ops[2]);
            let Some(cm) = func.value_meta(cond_v) else {
                continue;
            };
            if cm.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let cmp_iid = InstId::new(cm.def);
            if func.inst_links[cmp_iid.index()].block != latch {
                continue;
            }
            let cmp_inst = func.insts[cmp_iid.index()];
            if cmp_inst.op != Opcode::ICmp {
                continue;
            }
            let Some(cmp_pred) = ICmpPred::from_u16(cmp_inst.aux) else {
                continue;
            };
            // Verify the latch loops back when not equal and exits when equal.
            let back_on_false = cmp_pred == ICmpPred::Eq && f_bb == hdr && t_bb != hdr;
            let back_on_true = cmp_pred == ICmpPred::Ne && t_bb == hdr && f_bb != hdr;
            if !back_on_false && !back_on_true {
                continue;
            }
            let cmp_ops = func.inst_raw_operands(&cmp_inst);
            if cmp_ops.len() < 2 {
                continue;
            }
            let (ca, cb) = (ValueId::new(cmp_ops[0]), ValueId::new(cmp_ops[1]));

            // Find header IV phi `i = phi [preheader: 0], [latch: i_next]` where `i_next = i + 1`
            // is compared against `cnt = udiv.exact(sub.nuw(ptrtoint(end), ptrtoint(start)), S)`.
            for phi_iid in func.block_insts(hdr) {
                let phi_inst = func.insts[phi_iid.index()];
                if phi_inst.op != Opcode::Phi {
                    break;
                }
                let iv_val = phi_inst.result;
                if func.value_type(iv_val) != Some(TypeId::I64) {
                    continue;
                }
                let mut init_v = None;
                let mut next_v = None;
                func.for_each_phi_incoming(&phi_inst, |p, v| {
                    if p == preheader {
                        init_v = Some(v);
                    } else if p == latch {
                        next_v = Some(v);
                    }
                });
                let (Some(init_v), Some(iv_next_val)) = (init_v, next_v) else {
                    continue;
                };
                if const_int_of(func, init_v) != Some((0, 64)) {
                    continue;
                }
                let Some(nm) = func.value_meta(iv_next_val) else {
                    continue;
                };
                if nm.flags.contains(ValueFlags::IS_PARAM) {
                    continue;
                }
                let iv_next_iid = InstId::new(nm.def);
                let iv_next_inst = func.insts[iv_next_iid.index()];
                if iv_next_inst.op != Opcode::Add {
                    continue;
                }
                let add_ops = func.inst_raw_operands(&iv_next_inst);
                if add_ops.len() < 2 {
                    continue;
                }
                let is_inc1 = (ValueId::new(add_ops[0]) == iv_val
                    && const_int_of(func, ValueId::new(add_ops[1])) == Some((1, 64)))
                    || (ValueId::new(add_ops[1]) == iv_val
                        && const_int_of(func, ValueId::new(add_ops[0])) == Some((1, 64)));
                if !is_inc1 {
                    continue;
                }

                // Match `cmp_iid` operands against `(iv_next_val, cnt_val)`.
                let cnt_val = if ca == iv_next_val {
                    cb
                } else if cb == iv_next_val {
                    ca
                } else {
                    continue;
                };
                let Some((start_ptr, end_ptr, stride)) =
                    match_exact_ptr_diff_div(func, cnt_val)
                else {
                    continue;
                };
                if stride == 0 || stride > (1 << 20) {
                    continue;
                }
                // Verify `start_ptr` and `end_ptr` dominate `preheader` and `start != end` guards entry.
                if !val_dominates_block(func, &dom, start_ptr, preheader)
                    || !val_dominates_block(func, &dom, end_ptr, preheader)
                    || !preheader_guarded_ne(func, &cfg_info, &dom, preheader, start_ptr, end_ptr)
                {
                    continue;
                }

                // Verify `iv_next_val` is ONLY used by `phi_iid` and `cmp_iid`.
                let next_uses_ok = uses[iv_next_val.index()]
                    .iter()
                    .all(|&u| u == phi_iid || u == cmp_iid);
                if !next_uses_ok {
                    continue;
                }

                // Verify `iv_val` is ONLY used by `iv_next_iid` and `mul(iv_val, stride)` (or
                // `shl(iv_val, log2(stride))`) instructions that exclusively feed `ptr_offset(start_ptr, off)`.
                let mut mul_iids: Vec<InstId> = Vec::new();
                let mut ptr_offs: Vec<InstId> = Vec::new();
                let mut iv_ok = true;
                for &uiid in &uses[iv_val.index()] {
                    if uiid == iv_next_iid {
                        continue;
                    }
                    let uinst = func.insts[uiid.index()];
                    let uops = func.inst_raw_operands(&uinst);
                    let scaled_match = match uinst.op {
                        Opcode::Mul if uops.len() >= 2 => {
                            let (a, b) = (ValueId::new(uops[0]), ValueId::new(uops[1]));
                            (a == iv_val && const_int_of(func, b) == Some((u128::from(stride), 64)))
                                || (b == iv_val
                                    && const_int_of(func, a) == Some((u128::from(stride), 64)))
                        }
                        Opcode::Shl if uops.len() >= 2 && stride.is_power_of_two() => {
                            ValueId::new(uops[0]) == iv_val
                                && const_int_of(func, ValueId::new(uops[1]))
                                    == Some((u128::from(stride.trailing_zeros()), 64))
                        }
                        _ => false,
                    };
                    if !scaled_match || !uinst.result.is_valid() {
                        iv_ok = false;
                        break;
                    }
                    // Every use of `scaled` must be `ptr_offset(start_ptr, scaled)` inside the loop.
                    let scaled_v = uinst.result;
                    if uses[scaled_v.index()].is_empty() {
                        iv_ok = false;
                        break;
                    }
                    for &p_iid in &uses[scaled_v.index()] {
                        let p_inst = func.insts[p_iid.index()];
                        let p_ops = func.inst_raw_operands(&p_inst);
                        if p_inst.op != Opcode::PtrOffset
                            || p_ops.len() < 2
                            || ValueId::new(p_ops[0]) != start_ptr
                            || ValueId::new(p_ops[1]) != scaled_v
                            || !lp.blocks.contains(&func.inst_links[p_iid.index()].block)
                        {
                            iv_ok = false;
                            break;
                        }
                        ptr_offs.push(p_iid);
                    }
                    if !iv_ok {
                        break;
                    }
                    mul_iids.push(uiid);
                }
                if !iv_ok || ptr_offs.is_empty() {
                    continue;
                }

                cands.push(Candidate {
                    header: hdr,
                    preheader,
                    latch,
                    iv_phi_iid: phi_iid,
                    iv_val,
                    start_ptr,
                    end_ptr,
                    stride,
                    ptr_offs,
                    mul_iids,
                    iv_next_iid,
                    cmp_iid,
                    cmp_pred,
                });
                break;
            }
        }

        let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut unlinked: FxHashSet<InstId> = FxHashSet::default();
        let mut exact_changed = false;
        for c in cands {
            let start_ptr = resolve_replaced(&replacements, c.start_ptr);
            let end_ptr = resolve_replaced(&replacements, c.end_ptr);
            if !is_val_live(func, start_ptr)
                || !is_val_live(func, end_ptr)
                || unlinked.contains(&c.cmp_iid)
                || unlinked.contains(&c.iv_next_iid)
                || unlinked.contains(&c.iv_phi_iid)
                || !func.inst_links[c.cmp_iid.index()].block.is_valid()
                || !func.inst_links[c.iv_next_iid.index()].block.is_valid()
                || !func.inst_links[c.iv_phi_iid.index()].block.is_valid()
            {
                continue;
            }
            let live_ptr_offs: Vec<InstId> = c
                .ptr_offs
                .into_iter()
                .filter(|&iid| !unlinked.contains(&iid) && func.inst_links[iid.index()].block.is_valid())
                .collect();
            if live_ptr_offs.is_empty() {
                continue;
            }
            // 1. Insert pointer induction `Phi` at top of `header`: `[preheader: start_ptr, latch: ptr_next]`.
            let ptr_phi_val = func.alloc_value(0, TypeId::PTR, ValueFlags::NONE);
            let stride_c = insert_const_int_before(
                func,
                c.cmp_iid,
                TypeId::I64,
                u128::from(c.stride),
            );
            let ptr_next_val = func.alloc_value(0, TypeId::PTR, ValueFlags::NONE);
            let (po_os, po_ol) = func.push_operands(&[ptr_phi_val.raw(), stride_c.raw()]);
            let ptr_next_iid = func.insert_inst_before(
                c.cmp_iid,
                Inst {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    result: ptr_next_val,
                    ops_start: po_os,
                    ops_len: po_ol,
                    aux: 0,
                },
            );
            func.values[ptr_next_val.index()].def = ptr_next_iid.raw();

            let (phi_os, phi_ol) = func.push_operands(&[
                c.preheader.raw(),
                start_ptr.raw(),
                c.latch.raw(),
                ptr_next_val.raw(),
            ]);
            let anchor = func.blocks[c.header.index()].first_inst;
            let ptr_phi_iid = func.insert_inst_before(
                anchor,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: ptr_phi_val,
                    ops_start: phi_os,
                    ops_len: phi_ol,
                    aux: 0,
                },
            );
            func.values[ptr_phi_val.index()].def = ptr_phi_iid.raw();

            // 2. Rewrite exit comparison `cmp_iid` to `icmp.(eq|ne) ptr_next_val, end_ptr`.
            let (cmp_os, cmp_ol) = func.push_operands(&[ptr_next_val.raw(), end_ptr.raw()]);
            let cmp_slot = &mut func.insts[c.cmp_iid.index()];
            cmp_slot.ops_start = cmp_os;
            cmp_slot.ops_len = cmp_ol;
            cmp_slot.aux = c.cmp_pred as u16;

            // 3. Replace every `ptr_offset(start_ptr, mul(iv, stride))` with `ptr_phi_val`.
            for p_iid in live_ptr_offs {
                let p_val = func.insts[p_iid.index()].result;
                if p_val.is_valid() {
                    replace_all_uses_with(func, p_val, ptr_phi_val);
                    replacements.insert(p_val, ptr_phi_val);
                }
                unlink_inst_clean(func, p_iid);
                unlinked.insert(p_iid);
            }

            // 4. Remove the now-dead stride multiplies, `iv_next`, and `iv_phi`.
            for m_iid in c.mul_iids {
                if !unlinked.contains(&m_iid) && func.inst_links[m_iid.index()].block.is_valid() {
                    unlink_inst_clean(func, m_iid);
                    unlinked.insert(m_iid);
                }
            }
            unlink_inst_clean(func, c.iv_next_iid);
            unlinked.insert(c.iv_next_iid);
            unlink_inst_clean(func, c.iv_phi_iid);
            unlinked.insert(c.iv_phi_iid);
            let _ = c.iv_val;
            exact_changed = true;
        }

        let stride_changed = stride_iv::run(func, &cfg_info, &dom, &loops);
        let unroll_changed = if cfg.level == OptLevel::Aggressive {
            if exact_changed || stride_changed {
                let c2 = CfgInfo::compute(func);
                let d2 = DomTree::compute(func, &c2);
                let l2 = LoopForest::compute(func, &c2, &d2);
                unroll_count::run(func, &c2, &d2, &l2)
            } else {
                unroll_count::run(func, &cfg_info, &dom, &loops)
            }
        } else {
            false
        };

        if unroll_changed {
            Ok(PreservedAnalyses::NONE)
        } else if exact_changed || stride_changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Matches `udiv.exact(sub.nuw(ptrtoint(end), ptrtoint(start)), S)` or
/// `lshr.exact(sub.nuw(ptrtoint(end), ptrtoint(start)), K)`.
fn match_exact_ptr_diff_div(func: &Function, cnt_val: ValueId) -> Option<(ValueId, ValueId, u64)> {
    let meta = func.value_meta(cnt_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::I64 {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if !inst.flags.contains(InstFlags::EXACT) {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let diff_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let stride = match inst.op {
        Opcode::UDiv => {
            let (s, _) = const_int_of(func, rhs_v)?;
            u64::try_from(s).ok()?
        }
        Opcode::LShr => {
            let (k, _) = const_int_of(func, rhs_v)?;
            if k >= 63 {
                return None;
            }
            1u64 << (k as u32)
        }
        _ => return None,
    };

    let dm = func.value_meta(diff_v)?;
    if dm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let dinst = func.insts.get(dm.def as usize)?;
    if dinst.op != Opcode::Sub || !dinst.flags.contains(InstFlags::NUW) {
        return None;
    }
    let dops = func.inst_raw_operands(dinst);
    if dops.len() < 2 {
        return None;
    }
    let end_ptr = peel_ptrtoint(func, ValueId::new(dops[0]))?;
    let start_ptr = peel_ptrtoint(func, ValueId::new(dops[1]))?;
    Some((start_ptr, end_ptr, stride))
}

fn peel_ptrtoint(func: &Function, v: ValueId) -> Option<ValueId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::PtrToInt {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    let src = ValueId::new(*ops.first()?);
    (func.value_type(src) == Some(TypeId::PTR)).then_some(src)
}

pub(super) fn resolve_replaced(
    replacements: &FxHashMap<ValueId, ValueId>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..replacements.len().min(32) {
        let Some(&next) = replacements.get(&v) else {
            break;
        };
        if next == v {
            break;
        }
        v = next;
    }
    v
}

pub(super) fn is_val_live(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    func.inst_links
        .get(meta.def as usize)
        .is_some_and(|l| l.block.is_valid())
}

fn val_dominates_block(func: &Function, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    func.inst_links
        .get(meta.def as usize)
        .is_some_and(|l| l.block.is_valid() && dom.dominates(l.block, bb))
}

/// Checks that entering `preheader` proves `start_ptr != end_ptr` (so `cnt >= 1` and the
/// bottom-tested loop cannot wrap past `end_ptr`).
fn preheader_guarded_ne(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    preheader: BlockId,
    start_ptr: ValueId,
    end_ptr: ValueId,
) -> bool {
    let mut cur = preheader;
    for _ in 0..3 {
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        let preds = cfg.preds(cur);
        if preds.len() == 1 && preds[0] == idom {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                if term.op == Opcode::Branch {
                    let ops = func.inst_raw_operands(&term);
                    if ops.len() >= 3 {
                        let c = ValueId::new(ops[0]);
                        let t_bb = BlockId::new(ops[1]);
                        let f_bb = BlockId::new(ops[2]);
                        if let Some(cm) = func.value_meta(c)
                            && !cm.flags.contains(ValueFlags::IS_PARAM)
                            && let Some(ci) = func.insts.get(cm.def as usize)
                            && ci.op == Opcode::ICmp
                            && let Some(pred) = ICmpPred::from_u16(ci.aux)
                        {
                            let cops = func.inst_raw_operands(ci);
                            if cops.len() >= 2 {
                                let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                let same_pair = (a == start_ptr && b == end_ptr)
                                    || (a == end_ptr && b == start_ptr);
                                if same_pair
                                    && ((pred == ICmpPred::Eq && f_bb == cur && t_bb != cur)
                                        || (pred == ICmpPred::Ne && t_bb == cur && f_bb != cur))
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::PtrIvFoldPass;
    use crate::passes::dce_dse::DseAdcePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn folds_vecdeque_stride_80_udiv_exact_loop_into_pointer_iv() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "vecdeque_stride80_sum",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n_elems = fb.param(0);
            let arr = fb.create_slot(80 * 4, 8);
            let bb0 = fb.create_block();
            let bb_pre = fb.create_block();
            let bb_hdr = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let start = fb.addr_of_slot(arr);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c80 = fb.const_int(TypeId::I64, 80);
            let c160 = fb.const_int(TypeId::I64, 160);
            let c240 = fb.const_int(TypeId::I64, 240);
            // Initialize first word of each 80-byte element.
            let v10 = fb.const_int(TypeId::I64, 10);
            let v20 = fb.const_int(TypeId::I64, 20);
            let v30 = fb.const_int(TypeId::I64, 30);
            let v40 = fb.const_int(TypeId::I64, 40);
            fb.store(start, v10, 8);
            let p1 = fb.ptr_offset(start, c80);
            fb.store(p1, v20, 8);
            let p2 = fb.ptr_offset(start, c160);
            fb.store(p2, v30, 8);
            let p3 = fb.ptr_offset(start, c240);
            fb.store(p3, v40, 8);

            let bytes = fb.binop(Opcode::Mul, InstFlags::NONE, n_elems, c80);
            let end = fb.ptr_offset(start, bytes);
            let is_empty = fb.icmp(ICmpPred::Eq, start, end);
            fb.branch(is_empty, bb_exit, bb_pre);

            fb.switch_to_block(bb_pre);
            let ei = fb.cast(Opcode::PtrToInt, end, TypeId::I64);
            let si = fb.cast(Opcode::PtrToInt, start, TypeId::I64);
            let diff = fb.binop(Opcode::Sub, InstFlags::NUW, ei, si);
            let cnt = fb.binop(Opcode::UDiv, InstFlags::EXACT, diff, c80);
            fb.jump(bb_hdr);

            fb.switch_to_block(bb_hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb_pre, c0)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(bb_pre, c0)]);
            let off = fb.binop(Opcode::Mul, InstFlags::NONE, i, c80);
            let elem_p = fb.ptr_offset(start, off);
            let val = fb.load(elem_p, TypeId::I64, 8);
            let acc_next = fb.add(acc, val);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i, c1);
            let done = fb.icmp(ICmpPred::Eq, i_next, cnt);
            fb.branch(done, bb_exit, bb_hdr);
            fb.add_phi_incoming(i_phi, bb_hdr, i_next);
            fb.add_phi_incoming(acc_phi, bb_hdr, acc_next);

            fb.switch_to_block(bb_exit);
            let (_, out) = fb.phi(TypeId::I64, &[(bb0, c0), (bb_hdr, acc_next)]);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(PtrIvFoldPass);
        pipe.add_function_pass(DseAdcePass);
        for n in 0..=4 {
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[wz_ir::InterpValue::i64(n)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let has_udiv = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                .any(|iid| f.insts[iid.index()].op == Opcode::UDiv);
            assert!(!has_udiv, "udiv.exact must be eliminated once loop uses pointer IV");
        }
    }

    #[test]
    fn nested_stride_iv_resolves_outer_ptr_phi_replacement() {
        // Outer loop indexes `arr[i]` with stride 48; inner loop indexes `arr[i][j]` with
        // stride 24 using the outer loop's `ptr_offset` result as its base pointer.
        // Replacing and unlinking the outer `ptr_offset` must update the inner candidate's
        // base so the inner pointer Phi never references an unlinked instruction.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nested_stride_sum",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let arr = fb.create_slot(48 * 3, 8);
            let bb0 = fb.create_block();
            let bb_outer = fb.create_block();
            let bb_inner = fb.create_block();
            let bb_outer_latch = fb.create_block();
            let bb_exit = fb.create_block();

            fb.switch_to_block(bb0);
            let base = fb.addr_of_slot(arr);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c48 = fb.const_int(TypeId::I64, 48);
            for i in 0u64..3 {
                for j in 0u64..2 {
                    let off = fb.const_int(TypeId::I64, u128::from(i * 48 + j * 24));
                    let p = fb.ptr_offset(base, off);
                    let v = fb.const_int(TypeId::I64, u128::from(i * 10 + j + 1));
                    fb.store(p, v, 8);
                }
            }
            fb.jump(bb_outer);

            fb.switch_to_block(bb_outer);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            let (outer_acc_phi, outer_acc) = fb.phi(TypeId::I64, &[(bb0, c0)]);
            let outer_off = fb.binop(Opcode::Mul, InstFlags::NONE, i, c48);
            let outer_ptr = fb.ptr_offset(base, outer_off);
            fb.jump(bb_inner);

            fb.switch_to_block(bb_inner);
            let (j_phi, j) = fb.phi(TypeId::I64, &[(bb_outer, c0)]);
            let (inner_acc_phi, inner_acc) = fb.phi(TypeId::I64, &[(bb_outer, outer_acc)]);
            let inner_off = fb.binop(Opcode::Mul, InstFlags::NONE, j, c24);
            let elem_ptr = fb.ptr_offset(outer_ptr, inner_off);
            let val = fb.load(elem_ptr, TypeId::I64, 8);
            let inner_acc_next = fb.add(inner_acc, val);
            let j_next = fb.binop(Opcode::Add, InstFlags::NUW, j, c1);
            let inner_done = fb.icmp(ICmpPred::Eq, j_next, c2);
            fb.branch(inner_done, bb_outer_latch, bb_inner);
            fb.add_phi_incoming(j_phi, bb_inner, j_next);
            fb.add_phi_incoming(inner_acc_phi, bb_inner, inner_acc_next);

            fb.switch_to_block(bb_outer_latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i, c1);
            let outer_done = fb.icmp(ICmpPred::Eq, i_next, c3);
            fb.branch(outer_done, bb_exit, bb_outer);
            fb.add_phi_incoming(i_phi, bb_outer_latch, i_next);
            fb.add_phi_incoming(outer_acc_phi, bb_outer_latch, inner_acc_next);

            fb.switch_to_block(bb_exit);
            fb.ret(&[inner_acc_next]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(PtrIvFoldPass);
        pipe.add_function_pass(DseAdcePass);
        let after = crate::fuzz::diff_check_pipeline(
            &m,
            &pipe,
            fid,
            &[],
            wz_ir::InterpConfig::default(),
        )
        .expect("nested stride IV fold must verify cleanly and preserve sum");
        verify_module(&after).unwrap();
    }
}
