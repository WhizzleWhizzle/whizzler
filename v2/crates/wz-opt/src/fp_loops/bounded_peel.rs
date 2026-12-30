//! Full unrolling of tiny bounded-countdown loops (`max_iters <= 4`) with early exits and
//! constant-initialized loop state (e.g., tail-recursion-eliminated bounded-depth traversals
//! such as ray/path tracing `depth = 3 -> 2 -> 1 -> 0`).
//!
//! Includes single-predecessor exit-trampoline blocks inside the cloned region when all exits
//! funnel into a single merge block `sole_exit`, automatically inserting LCSSA `Phi`s at
//! `sole_exit` for any loop-defined values used outside the region. Downstream SCCP / JumpThreading
//! folds initial-iteration constants (`x=0, y=0, z=-3`, `depth=3..0`, `bounces=0..3`), deletes
//! unreachable final-iteration backedge code, and separates branch-predictor state per iteration.

use super::*;
use crate::CfgInfo;
use crate::analysis::DomTree;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;

const MAX_ITERS: usize = 4;
const MAX_REGION_BLOCKS: usize = 16;
const MAX_REGION_INSTS: usize = 140;

struct PeelPlan {
    pre: BlockId,
    header: BlockId,
    latch: BlockId,
    sole_exit: BlockId,
    max_iters: usize,
    /// Ordered blocks in the cloned region (`region[0] == header`).
    region: Vec<BlockId>,
    /// Header Phis: `(phi_inst, phi_val, pre_init_val, latch_next_val, ty)`.
    header_phis: Vec<(InstId, ValueId, ValueId, ValueId, TypeId)>,
}

fn is_const_like(f: &Function, v: ValueId) -> bool {
    let Some(i) = def(f, v) else {
        return false;
    };
    matches!(i.op, ConstInt | ConstFloat | ConstZero | ConstVec)
}

fn is_step_minus_one(f: &Function, iv: ValueId, next: ValueId) -> bool {
    let Some(i) = def(f, next) else {
        return false;
    };
    let ops = f.inst_raw_operands(&i);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match i.op {
        Sub => a == iv && const_int_of(f, b) == Some((1, 64)),
        Add => {
            (a == iv && const_int_of(f, b).is_some_and(|(v, w)| w == 64 && (v as i64) == -1))
                || (b == iv && const_int_of(f, a).is_some_and(|(v, w)| w == 64 && (v as i64) == -1))
        }
        _ => false,
    }
}

/// Checks whether `guard_bb` (which dominates `latch`) proves `iv != 0` on the path toward `latch`,
/// i.e., `iv == 0` forces exiting the loop before reaching `latch`.
fn proves_exit_at_zero(
    f: &Function,
    lp_set: &FxHashSet<BlockId>,
    dom: &DomTree,
    guard_bb: BlockId,
    latch: BlockId,
    iv: ValueId,
) -> bool {
    if !dom.dominates(guard_bb, latch) {
        return false;
    }
    let term_id = f.blocks[guard_bb.index()].last_inst;
    if !term_id.is_valid() {
        return false;
    }
    let term = f.insts[term_id.index()];
    if term.op != Branch {
        return false;
    }
    let &[c_raw, t_raw, f_raw] = f.inst_raw_operands(&term) else {
        return false;
    };
    let (t_bb, f_bb) = (BlockId::new(t_raw), BlockId::new(f_raw));
    let Some(cmp) = def(f, ValueId::new(c_raw)) else {
        return false;
    };
    if cmp.op != ICmp || cmp.flags != InstFlags::NONE {
        return false;
    }
    let Some(pred) = ICmpPred::from_u16(cmp.aux) else {
        return false;
    };
    let &[cl, cr] = f.inst_raw_operands(&cmp) else {
        return false;
    };
    let (lhs, rhs) = (ValueId::new(cl), ValueId::new(cr));
    let (norm_pred, is_zero_cmp) = if lhs == iv && const_int_of(f, rhs) == Some((0, 64)) {
        (pred, true)
    } else if rhs == iv && const_int_of(f, lhs) == Some((0, 64)) {
        (swap_pred(pred), true)
    } else {
        (pred, false)
    };
    if !is_zero_cmp {
        return false;
    }
    // `exit_on_zero` means when `iv == 0`, control MUST go to an exit block outside `lp_set`.
    match norm_pred {
        ICmpPred::Eq | ICmpPred::Sle | ICmpPred::Ule => !lp_set.contains(&t_bb) && lp_set.contains(&f_bb),
        ICmpPred::Ne | ICmpPred::Sgt | ICmpPred::Ugt => !lp_set.contains(&f_bb) && lp_set.contains(&t_bb),
        _ => false,
    }
}

fn analyze(f: &Function, g: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<PeelPlan> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() < 2 {
        return None;
    }
    let header = lp.header;
    let latch = lp.latches[0];
    if f.blocks[header.index()].cold {
        return None;
    }
    let lp_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    // Find unique outside predecessor of `header`.
    let out_preds: Vec<BlockId> = g
        .preds(header)
        .iter()
        .copied()
        .filter(|p| !lp_set.contains(p))
        .collect();
    let &[pre] = out_preds.as_slice() else {
        return None;
    };
    let in_preds: Vec<BlockId> = g
        .preds(header)
        .iter()
        .copied()
        .filter(|p| lp_set.contains(p))
        .collect();
    if in_preds != [latch] {
        return None;
    }
    let pre_term = f.insts[f.blocks[pre.index()].last_inst.index()];
    match pre_term.op {
        Jump => {}
        Branch => {
            let ops = f.inst_raw_operands(&pre_term);
            if ops.len() < 3 || (ops[1] == header.raw()) == (ops[2] == header.raw()) {
                return None;
            }
        }
        _ => return None,
    }
    // Check latch terminator jumps cleanly to `header` (or branches to `header` and an exit).
    let latch_term = f.insts[f.blocks[latch.index()].last_inst.index()];
    if !matches!(latch_term.op, Jump | Branch) {
        return None;
    }

    // Collect header Phis.
    let mut header_phis = Vec::new();
    let mut const_inits = 0usize;
    let mut countdown: Option<(ValueId, usize)> = None;
    for iid in f.block_insts(header) {
        let ins = f.insts[iid.index()];
        if ins.op != Phi {
            break;
        }
        let init = incoming(f, ins, pre)?;
        let next = incoming(f, ins, latch)?;
        let ty = f.value_type(ins.result)?;
        if is_const_like(f, init) {
            const_inits += 1;
        }
        if ty == TypeId::I64
            && let Some((c, 64)) = const_int_of(f, init)
            && (1..=(MAX_ITERS as u128 - 1)).contains(&c)
            && is_step_minus_one(f, ins.result, next)
            && lp
                .blocks
                .iter()
                .any(|&gb| proves_exit_at_zero(f, &lp_set, dom, gb, latch, ins.result))
        {
            countdown = Some((ins.result, (c as usize) + 1));
        }
        header_phis.push((iid, ins.result, init, next, ty));
    }
    let (_iv, max_iters) = countdown?;
    if !(2..=MAX_ITERS).contains(&max_iters) || const_inits < 2 {
        return None;
    }

    // Build `region = lp.blocks + single-pred exit trampolines`, and verify all exits of `region`
    // target a single merge block `sole_exit` whose ONLY predecessors are inside `region`.
    let mut region: Vec<BlockId> = Vec::with_capacity(lp.blocks.len() + 4);
    region.push(header);
    for &bb in &lp.blocks {
        if bb != header {
            region.push(bb);
        }
    }
    let mut region_set: FxHashSet<BlockId> = lp_set.clone();
    let mut external_targets: FxHashSet<BlockId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for &succ in g.succs(bb) {
            if !lp_set.contains(&succ) {
                external_targets.insert(succ);
            }
        }
    }
    // Absorb single-pred exit trampolines that jump to a common merge block (e.g., `bb43`, `bb44` -> `bb46`).
    let mut exit_merges: FxHashSet<BlockId> = FxHashSet::default();
    for &ext in &external_targets {
        let term = f.insts[f.blocks[ext.index()].last_inst.index()];
        if g.preds(ext).iter().all(|p| lp_set.contains(p))
            && term.op == Jump
            && !f.blocks[ext.index()].region.is_valid()
            && !f.blocks[ext.index()].cold
        {
            let tgt = BlockId::new(f.inst_raw_operands(&term)[0]);
            if !lp_set.contains(&tgt) {
                region.push(ext);
                region_set.insert(ext);
                exit_merges.insert(tgt);
                continue;
            }
        }
        exit_merges.insert(ext);
    }
    if exit_merges.len() != 1 {
        return None;
    }
    let sole_exit = *exit_merges.iter().next()?;
    if region_set.contains(&sole_exit)
        || !g.preds(sole_exit).iter().all(|p| region_set.contains(p))
        || f.blocks[sole_exit.index()].region.is_valid()
    {
        return None;
    }
    // Verify region size and instructions are safely cloneable.
    if region.len() > MAX_REGION_BLOCKS {
        return None;
    }
    let mut total_insts = 0usize;
    for &bb in &region {
        if f.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for iid in f.block_insts(bb) {
            let ins = f.insts[iid.index()];
            total_insts += 1;
            if matches!(
                ins.op,
                Call | IndirectCall | TailCall | Invoke | InlineAsm | InlineAsmBr | Switch
            ) {
                return None;
            }
        }
    }
    if total_insts > MAX_REGION_INSTS {
        return None;
    }
    // Ensure every outside block's use of a region-defined value is dominated by `sole_exit`
    // (guaranteed automatically because `sole_exit` is the unique exit of `region` and only entered from `region`).
    for &bb in &region {
        if bb == header {
            continue;
        }
        if !g.preds(bb).iter().all(|p| region_set.contains(p)) {
            return None;
        }
    }

    Some(PeelPlan {
        pre,
        header,
        latch,
        sole_exit,
        max_iters,
        region,
        header_phis,
    })
}

fn clone_region_copy(
    f: &mut Function,
    region: &[BlockId],
    header: BlockId,
    init_vmap: FxHashMap<ValueId, ValueId>,
) -> (FxHashMap<BlockId, BlockId>, FxHashMap<ValueId, ValueId>) {
    let mut bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &bb in region {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[bb.index()].cold;
        bmap.insert(bb, nb);
    }
    let mut vmap = init_vmap;
    // First pass: clone all instructions (non-Phi of `header`, all insts of other blocks) with
    // fresh result ValueIds so forward/Phi references inside the region resolve cleanly.
    type BlockInstPairs = (BlockId, BlockId, Vec<(InstId, InstId)>);
    let mut inst_pairs: Vec<BlockInstPairs> = Vec::new();
    for &bb in region {
        let nb = bmap[&bb];
        let src_insts: Vec<InstId> = f.block_insts(bb).collect();
        let mut pairs = Vec::with_capacity(src_insts.len());
        for iid in src_insts {
            let mut ins = f.insts[iid.index()];
            if bb == header && ins.op == Phi {
                continue;
            }
            let old_res = ins.result;
            if old_res.is_valid() {
                let ty = f.value_type(old_res).unwrap();
                let flags = f.values[old_res.index()].flags;
                let new_res = f.alloc_value(f.insts.len() as u32, ty, flags);
                ins.result = new_res;
                let new_iid = f.append_inst(nb, ins);
                f.values[new_res.index()].def = new_iid.raw();
                vmap.insert(old_res, new_res);
                pairs.push((iid, new_iid));
            } else {
                let new_iid = f.append_inst(nb, ins);
                pairs.push((iid, new_iid));
            }
        }
        inst_pairs.push((bb, nb, pairs));
    }
    // Second pass: remap operands & block targets on all cloned instructions.
    for (_, _, pairs) in inst_pairs {
        for (old_iid, new_iid) in pairs {
            let old_ins = f.insts[old_iid.index()];
            if matches!(
                old_ins.op,
                ConstInt | ConstFloat | ConstVec | ConstZero | ConstUndef | ConstPoison | AddrOfGlobal
            ) {
                continue;
            }
            let mut ops = f.inst_raw_operands(&old_ins).to_vec();
            match old_ins.op {
                Phi => {
                    for pair in ops.as_chunks_mut::<2>().0 {
                        let pb = BlockId::new(pair[0]);
                        if let Some(&mb) = bmap.get(&pb) {
                            pair[0] = mb.raw();
                        }
                        let pv = ValueId::new(pair[1]);
                        if let Some(&mv) = vmap.get(&pv) {
                            pair[1] = mv.raw();
                        }
                    }
                }
                Jump if !ops.is_empty() => {
                    let tgt = BlockId::new(ops[0]);
                    if let Some(&mb) = bmap.get(&tgt) {
                        ops[0] = mb.raw();
                    }
                }
                Branch if ops.len() >= 3 => {
                    let cv = ValueId::new(ops[0]);
                    if let Some(&mv) = vmap.get(&cv) {
                        ops[0] = mv.raw();
                    }
                    for slot in &mut ops[1..3] {
                        let tgt = BlockId::new(*slot);
                        if let Some(&mb) = bmap.get(&tgt) {
                            *slot = mb.raw();
                        }
                    }
                }
                Load if ops.len() >= 2 => {
                    let pv = ValueId::new(ops[0]);
                    if let Some(&mv) = vmap.get(&pv) {
                        ops[0] = mv.raw();
                    }
                }
                Store if ops.len() >= 3 => {
                    for slot in &mut ops[0..2] {
                        let v = ValueId::new(*slot);
                        if let Some(&mv) = vmap.get(&v) {
                            *slot = mv.raw();
                        }
                    }
                }
                VecShuffle => {
                    for slot in ops.iter_mut().take(2) {
                        let v = ValueId::new(*slot);
                        if let Some(&mv) = vmap.get(&v) {
                            *slot = mv.raw();
                        }
                    }
                }
                AddrOfSlot => {}
                _ => {
                    for slot in &mut ops {
                        let v = ValueId::new(*slot);
                        if let Some(&mv) = vmap.get(&v) {
                            *slot = mv.raw();
                        }
                    }
                }
            }
            let (ops_start, ops_len) = f.push_operands(&ops);
            f.insts[new_iid.index()].ops_start = ops_start;
            f.insts[new_iid.index()].ops_len = ops_len;
        }
    }
    (bmap, vmap)
}

fn transform(f: &mut Function, plan: PeelPlan) {
    let region_set: FxHashSet<BlockId> = plan.region.iter().copied().collect();
    // Collect all values defined inside `region` that are used outside `region` (excluding
    // values already received via `sole_exit`'s existing Phis on a per-pred basis).
    let mut region_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &plan.region {
        for iid in f.block_insts(bb) {
            let r = f.insts[iid.index()].result;
            if r.is_valid() {
                region_defs.insert(r);
            }
        }
    }
    // Find existing `sole_exit` Phis and non-Phi external uses of `region_defs`.
    let sole_phis: Vec<InstId> = f
        .block_insts(plan.sole_exit)
        .take_while(|id| f.insts[id.index()].op == Phi)
        .collect();
    let mut live_out_vals: Vec<ValueId> = Vec::new();
    let mut live_out_set: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..f.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if region_set.contains(&bb) {
            continue;
        }
        for iid in f.block_insts(bb) {
            let ins = f.insts[iid.index()];
            if bb == plan.sole_exit && ins.op == Phi {
                continue;
            }
            for_each_inst_value_use(f, &ins, |v| {
                if region_defs.contains(&v) && live_out_set.insert(v) {
                    live_out_vals.push(v);
                }
            });
        }
    }
    // Record original exit-predecessor blocks jumping/branching to `sole_exit`.
    let mut orig_exit_preds: Vec<BlockId> = Vec::new();
    for &bb in &plan.region {
        let term = f.insts[f.blocks[bb.index()].last_inst.index()];
        let hits_exit = match term.op {
            Jump => f.inst_raw_operands(&term).first() == Some(&plan.sole_exit.raw()),
            Branch => {
                let ops = f.inst_raw_operands(&term);
                ops.get(1) == Some(&plan.sole_exit.raw()) || ops.get(2) == Some(&plan.sole_exit.raw())
            }
            _ => false,
        };
        if hits_exit {
            orig_exit_preds.push(bb);
        }
    }

    // Clone `max_iters` fresh unrolled copies of `region` (`iter 0..max_iters`).
    let mut copy_bmaps: Vec<FxHashMap<BlockId, BlockId>> = Vec::with_capacity(plan.max_iters);
    let mut copy_vmaps: Vec<FxHashMap<ValueId, ValueId>> = Vec::with_capacity(plan.max_iters);
    let mut cur_phi_vals: Vec<ValueId> = plan.header_phis.iter().map(|p| p.2).collect();

    for _iter in 0..plan.max_iters {
        let mut init_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (idx, &(_, phi_val, _, _, _)) in plan.header_phis.iter().enumerate() {
            init_vmap.insert(phi_val, cur_phi_vals[idx]);
        }
        let (bmap, vmap) = clone_region_copy(f, &plan.region, plan.header, init_vmap);
        let next_vals: Vec<ValueId> = plan
            .header_phis
            .iter()
            .map(|&(_, _, _, latch_v, _)| vmap.get(&latch_v).copied().unwrap_or(latch_v))
            .collect();
        cur_phi_vals = next_vals;
        copy_bmaps.push(bmap);
        copy_vmaps.push(vmap);
    }

    // Wire `pre -> copy_0[header]` and remove `pre` from the now-dead original header's Phis.
    let first_hdr = copy_bmaps[0][&plan.header];
    replace_terminator_target(f, plan.pre, plan.header, first_hdr);
    crate::passes::util::remove_phi_incoming(f, plan.header, plan.pre);

    // Chain `copy_k[latch] -> copy_{k+1}[header]` for `k < max_iters - 1`, and terminate
    // `copy_{last}[latch]` with `Unreachable` (proven unreachable because `iv == 0` exited earlier).
    for k in 0..plan.max_iters {
        let latch_k = copy_bmaps[k][&plan.latch];
        let hdr_k = copy_bmaps[k][&plan.header];
        let term_id = f.blocks[latch_k.index()].last_inst;
        if k + 1 < plan.max_iters {
            let next_hdr = copy_bmaps[k + 1][&plan.header];
            replace_terminator_target(f, latch_k, hdr_k, next_hdr);
        } else {
            let term = f.insts[term_id.index()];
            if term.op == Jump {
                f.insts[term_id.index()].op = Unreachable;
                f.insts[term_id.index()].ops_start = 0;
                f.insts[term_id.index()].ops_len = 0;
            } else if term.op == Branch {
                let ops = f.inst_raw_operands(&term);
                let other = if ops[1] == hdr_k.raw() {
                    BlockId::new(ops[2])
                } else {
                    BlockId::new(ops[1])
                };
                let (os, ol) = f.push_operands(&[other.raw()]);
                f.insts[term_id.index()].op = Jump;
                f.insts[term_id.index()].ops_start = os;
                f.insts[term_id.index()].ops_len = ol;
            }
        }
    }

    // Update existing `sole_exit` Phis: replace original exit preds with all `copy_k[ep]` edges.
    for pid in sole_phis {
        let orig_ops = f.inst_raw_operands(&f.insts[pid.index()]).to_vec();
        let mut new_ops = Vec::with_capacity(orig_ops.len() * plan.max_iters);
        for pair in orig_ops.as_chunks::<2>().0 {
            let pb = BlockId::new(pair[0]);
            let pv = ValueId::new(pair[1]);
            for k in 0..plan.max_iters {
                let mb = copy_bmaps[k].get(&pb).copied().unwrap_or(pb);
                let mv = copy_vmaps[k].get(&pv).copied().unwrap_or(pv);
                new_ops.push(mb.raw());
                new_ops.push(mv.raw());
            }
        }
        let (os, ol) = f.push_operands(&new_ops);
        f.insts[pid.index()].ops_start = os;
        f.insts[pid.index()].ops_len = ol;
    }

    // Insert LCSSA Phis at the top of `sole_exit` for all non-Phi outside uses of `region_defs`.
    let first_exit_inst = f.blocks[plan.sole_exit.index()].first_inst;
    let mut outside_replace: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for v in live_out_vals {
        let ty = f.value_type(v).unwrap();
        let mut phi_ops = Vec::with_capacity(orig_exit_preds.len() * plan.max_iters * 2);
        for &ep in &orig_exit_preds {
            for k in 0..plan.max_iters {
                let mb = copy_bmaps[k][&ep];
                let mv = copy_vmaps[k].get(&v).copied().unwrap_or(v);
                phi_ops.push(mb.raw());
                phi_ops.push(mv.raw());
            }
        }
        let lcssa_v = before(f, first_exit_inst, Phi, ty, &phi_ops, 0);
        outside_replace.insert(v, lcssa_v);
    }
    if !outside_replace.is_empty() {
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if region_set.contains(&bb) {
                continue;
            }
            let insts: Vec<InstId> = f.block_insts(bb).collect();
            for iid in insts {
                let ins = f.insts[iid.index()];
                if bb == plan.sole_exit && ins.op == Phi {
                    continue;
                }
                for (&old_v, &new_v) in &outside_replace {
                    crate::passes::util::replace_use_in_inst(f, iid, old_v, new_v);
                }
            }
        }
    }

    // Disconnect original dead `region` blocks from `sole_exit` so CFG is clean before DCE.
    for &ep in &orig_exit_preds {
        let tid = f.blocks[ep.index()].last_inst;
        f.insts[tid.index()].op = Unreachable;
        f.insts[tid.index()].ops_start = 0;
        f.insts[tid.index()].ops_len = 0;
    }
}

/// Runs bounded-countdown loop full unrolling across `f`.
pub(crate) fn run(f: &mut Function) -> bool {
    if f.blocks.len() < 4 || f.meta.cold {
        return false;
    }
    let mut changed = false;
    for _ in 0..4 {
        let g = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &g);
        let loops = crate::analysis::LoopForest::compute(f, &g, &dom);
        let plan = loops.loops.iter().find_map(|lp| analyze(f, &g, &dom, lp));
        let Some(plan) = plan else {
            break;
        };
        transform(f, plan);
        f.recompute_cfg();
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SccpPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn bounded_peel_unrolls_depth3_countdown_with_lcssa_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bounce",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let v0 = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let chk_depth = fb.create_block();
            let latch = fb.create_block();
            let exit_hit = fb.create_block();
            let exit_zero = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let f0 = fb.const_f64(0.0);
            let f_half = fb.const_f64(0.5);
            let f_one = fb.const_f64(1.0);
            let f_decay = fb.const_f64(0.8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (b_phi, bounces) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (d_phi, depth) = fb.phi(TypeId::I64, &[(entry, c3)]);
            let (x_phi, x) = fb.phi(TypeId::F64, &[(entry, f0)]);
            let (v_phi, v) = fb.phi(TypeId::F64, &[(entry, v0)]);
            let nx = fb.binop(FAdd, InstFlags::NONE, x, v);
            let done_hit = fb.fcmp(wz_ir::FCmpPred::Ogt, nx, f_one);
            fb.branch(done_hit, exit_hit, chk_depth);

            fb.switch_to_block(chk_depth);
            let is_zero = fb.icmp(ICmpPred::Eq, depth, c0);
            fb.branch(is_zero, exit_zero, latch);

            fb.switch_to_block(latch);
            let nv = fb.binop(FMul, InstFlags::NONE, v, f_half);
            let nd = fb.binop(Sub, InstFlags::NONE, depth, c1);
            let nb = fb.binop(Add, InstFlags::NONE, bounces, c1);
            fb.add_phi_incoming(b_phi, latch, nb);
            fb.add_phi_incoming(d_phi, latch, nd);
            fb.add_phi_incoming(x_phi, latch, nx);
            fb.add_phi_incoming(v_phi, latch, nv);
            fb.jump(hdr);

            fb.switch_to_block(exit_hit);
            fb.jump(merge);

            fb.switch_to_block(exit_zero);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, val) = fb.phi(TypeId::F64, &[(exit_hit, nx), (exit_zero, f0)]);
            // Live-out use of `bounces` directly in `merge` (requires LCSSA Phi!).
            let bf = fb.cast(SIToFP, bounces, TypeId::F64);
            let scaled = fb.binop(FMul, InstFlags::NONE, val, f_decay);
            let out = fb.binop(FAdd, InstFlags::NONE, scaled, bf);
            fb.ret(&[out]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        assert!(run(&mut after.functions[0]));
        verify_module(&after).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();
        for inp in [0.1, 0.4, 0.7, 1.5, -0.5] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::f64(inp)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
