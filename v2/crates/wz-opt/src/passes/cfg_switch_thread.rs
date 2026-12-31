//! Phi-merge `Switch` jump-threading for [`CfgSimplifyPass`](super::cfg_simplify::CfgSimplifyPass).
//!
//! When an inlined enum-dispatch helper (such as a `serde_derive` `__FieldVisitor::visit_str`
//! returning `Field::F0..Field::F39`) feeds a pure Phi-merge block ending in `Opcode::Switch`,
//! each predecessor that supplies a compile-time constant scrutinee jumps directly to its
//! target `Switch` arm, eliminating the redundant discriminant materialization and indirect
//! jump-table branch on every matched field.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree};

use super::cfg_empty_thread::{arm_phis_threadable, expand_arm_phis_for_threaded_edges};
use super::cfg_simplify::{
    LazyValUses, block_has_eh_pad, const_along_pred_with_term,
    m_body_trap_free_along_pred, record_val_use, value_dominates_pred_end,
};
use super::util::{for_each_inst_value_use, remove_phi_incoming, replace_use_in_inst};

/// Threads predecessors whose incoming `Switch` scrutinee evaluates to a compile-time
/// constant through a pure Phi-merge `Opcode::Switch` block directly to the matching arm.
/// Handles both full threading (all predecessors constant, orphaning the `Switch` block)
/// and partial threading (leaving dynamic predecessors flowing through `m`).
pub(super) fn thread_phi_merge_switches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let first = func.blocks[mi].first_inst;
        if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() || func.insts[m_last.index()].op != Opcode::Switch {
            continue;
        }
        let mut pure_ok = true;
        let mut cur = first;
        while cur.is_valid() && cur != m_last {
            let op = func.insts[cur.index()].op;
            if op.is_eh_pad()
                || !matches!(
                    op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::LShr
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::Bitcast
                        | Opcode::Select
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                )
            {
                pure_ok = false;
                break;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if pure_ok {
            candidate_merges.push(BlockId::from_usize(mi));
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for &m in &candidate_merges {
        let mi = m.index();
        if !cfg.is_reachable(m) || touched[mi] {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() < 2
            || preds.len() > 128
            || preds.contains(&m)
            || preds.iter().any(|&p| touched[p.index()])
        {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        if m_ops.len() < 2 {
            continue;
        }
        let scrut = ValueId::new(m_ops[0]);
        let default_bb = BlockId::new(m_ops[1]);
        let sw_aux = m_term.aux as usize;
        let Some(sw_data) = func.aux_switches.get(sw_aux) else {
            continue;
        };
        let mut all_tgts: FxHashSet<BlockId> = FxHashSet::default();
        all_tgts.insert(default_bb);
        for &(_, tb) in &sw_data.cases {
            all_tgts.insert(tb);
        }
        if all_tgts.iter().any(|&tb| {
            tb == m
                || tb == BlockId::new(0)
                || tb.index() >= num_blocks
                || touched[tb.index()]
                || block_has_eh_pad(func, tb)
        }) {
            continue;
        }

        #[derive(Copy, Clone)]
        enum EdgeKind {
            Jump,
            BrTrue,
            BrFalse,
        }
        let mut threaded_by_tgt: FxHashMap<BlockId, Vec<(BlockId, EdgeKind)>> = FxHashMap::default();
        let mut rem_preds: Vec<BlockId> = Vec::new();
        for &pred in preds {
            if !cfg.is_reachable(pred) {
                rem_preds.push(pred);
                continue;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                rem_preds.push(pred);
                continue;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);
            let kind = match p_term.op {
                Opcode::Jump if p_ops.first() == Some(&m.raw()) => Some(EdgeKind::Jump),
                Opcode::Branch if p_ops.len() >= 3 => {
                    let pt = BlockId::new(p_ops[1]);
                    let pf = BlockId::new(p_ops[2]);
                    if pt == m && pf != m {
                        Some(EdgeKind::BrTrue)
                    } else if pf == m && pt != m {
                        Some(EdgeKind::BrFalse)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(k) = kind
                && m_body_trap_free_along_pred(func, m, pred)
                && let Some((bits, _)) =
                    const_along_pred_with_term(func, m, pred, Some(&p_term), scrut, 0)
                        .or_else(|| super::cfg_known_bits::known_bits_const_along_pred(func, m, pred, scrut))
            {
                let tgt = func.aux_switches[sw_aux]
                    .cases
                    .iter()
                    .find_map(|&(ck, tb)| (ck == bits).then_some(tb))
                    .unwrap_or(default_bb);
                if tgt != pred && !cfg.preds(tgt).contains(&pred) {
                    threaded_by_tgt.entry(tgt).or_default().push((pred, k));
                    continue;
                }
            }
            rem_preds.push(pred);
        }
        if threaded_by_tgt.is_empty() {
            continue;
        }
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        if preds.iter().any(|&p| dom.dominates(m, p)) {
            continue;
        }

        let full_thread = rem_preds.is_empty();
        let m_insts: Vec<InstId> = func.block_insts(m).collect();
        let mut phi_defs: Vec<(ValueId, TypeId, FxHashMap<BlockId, ValueId>)> = Vec::new();
        let mut non_phi_defs: Vec<ValueId> = Vec::new();
        let mut defs_ok = true;
        for &iid in &m_insts[..m_insts.len() - 1] {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::Phi {
                let Some(ty) = func.value_type(inst.result) else {
                    defs_ok = false;
                    break;
                };
                let mut inc_map: FxHashMap<BlockId, ValueId> = FxHashMap::default();
                func.for_each_phi_incoming(&inst, |p, v| {
                    inc_map.entry(p).or_insert(v);
                });
                let def_in_m = |val: ValueId| {
                    func.value_meta(val).is_some_and(|meta| {
                        !meta.flags.contains(ValueFlags::IS_PARAM)
                            && func
                                .inst_links
                                .get(meta.def as usize)
                                .is_some_and(|l| l.block == m)
                    })
                };
                for edges in threaded_by_tgt.values() {
                    for &(p, _) in edges {
                        let Some(&v) = inc_map.get(&p) else {
                            defs_ok = false;
                            break;
                        };
                        if def_in_m(v) || !value_dominates_pred_end(func, dom, v, p) {
                            defs_ok = false;
                            break;
                        }
                    }
                    if !defs_ok {
                        break;
                    }
                }
                if !defs_ok {
                    break;
                }
                phi_defs.push((inst.result, ty, inc_map));
            } else {
                non_phi_defs.push(inst.result);
            }
        }
        if !defs_ok {
            continue;
        }

        // Validate existing Phis in every threaded target block.
        let mut per_tgt_phi_maps: FxHashMap<BlockId, FxHashMap<ValueId, Vec<(BlockId, ValueId)>>> =
            FxHashMap::default();
        let mut tgts_ok = true;
        for (&tgt, edges) in &threaded_by_tgt {
            let edge_bbs: Vec<BlockId> = edges.iter().map(|&(p, _)| p).collect();
            let mut phi_map: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
            for (orig, _, inc_map) in &phi_defs {
                let incs = edge_bbs.iter().map(|&p| (p, inc_map[&p])).collect();
                phi_map.insert(*orig, incs);
            }
            if !arm_phis_threadable(
                func,
                cfg,
                dom,
                m,
                tgt,
                &edge_bbs,
                &phi_map,
                value_dominates_pred_end,
            ) {
                tgts_ok = false;
                break;
            }
            per_tgt_phi_maps.insert(tgt, phi_map);
        }
        if !tgts_ok {
            continue;
        }

        // Validate uses of all `m` definitions outside `m`:
        // - Under partial threading (`!full_thread`), any sole-pred target `tb` that receives
        //   ZERO threaded edges remains strictly dominated by `m`, so uses under `tb` (and
        //   existing Phi incomings `(m, v)` in unthreaded targets) stay 100% SSA-valid as-is.
        // - Otherwise, non-Phi defs cannot escape `m`, and Phi defs may only be used in
        //   existing threaded `tgt` Phis or under sole-pred threaded `tgt` blocks.
        let sole_tgts: FxHashSet<BlockId> = threaded_by_tgt
            .keys()
            .copied()
            .filter(|&tb| cfg.preds(tb) == [m])
            .collect();
        let unthreaded_sole_tgts: FxHashSet<BlockId> = if full_thread {
            FxHashSet::default()
        } else {
            all_tgts
                .iter()
                .copied()
                .filter(|&tb| !threaded_by_tgt.contains_key(&tb) && cfg.preds(tb) == [m])
                .collect()
        };
        let val_uses = shared_val_uses.get_or_build(func);
        let mut all_uses_ok = true;
        'check_nonphi: for &v in &non_phi_defs {
            if let Some(uses) = val_uses.get(v.index()) {
                for &(ubb, iid) in uses {
                    if ubb == m || !cfg.is_reachable(ubb) || func.inst_links[iid.index()].block != ubb {
                        continue;
                    }
                    if !full_thread {
                        let inst = func.insts[iid.index()];
                        if inst.op == Opcode::Phi {
                            let mut ok = true;
                            func.for_each_phi_incoming(&inst, |inc_bb, inc_v| {
                                if !ok || inc_v != v {
                                    return;
                                }
                                if (all_tgts.contains(&ubb)
                                    && !threaded_by_tgt.contains_key(&ubb)
                                    && inc_bb == m)
                                    || unthreaded_sole_tgts
                                        .iter()
                                        .any(|&tb| dom.dominates(tb, inc_bb))
                                {
                                    return;
                                }
                                ok = false;
                            });
                            if ok {
                                continue;
                            }
                        } else if unthreaded_sole_tgts.iter().any(|&tb| dom.dominates(tb, ubb)) {
                            continue;
                        }
                    }
                    all_uses_ok = false;
                    break 'check_nonphi;
                }
            }
        }
        let mut phi_used_in_sole: Vec<FxHashSet<BlockId>> = vec![FxHashSet::default(); phi_defs.len()];
        // Post-switch merge blocks `pm` (e.g. a shared loop-latch block entered exclusively
        // by switch arms, with `dom.idom(pm) == Some(m)`) where a `m`-Phi `orig` flows out
        // past all arms (for example a loop-carried discriminant Phi). For each valid `pm`,
        // we insert a fresh Phi in `pm` receiving each arm's replacement value and rewrite
        // uses dominated by `pm` to that new Phi.
        let mut valid_post_merges: FxHashMap<BlockId, Vec<(BlockId, Option<BlockId>)>> =
            FxHashMap::default();
        let mut checked_post_merges: FxHashSet<BlockId> = FxHashSet::default();
        let mut phi_used_in_pm: Vec<FxHashSet<BlockId>> = vec![FxHashSet::default(); phi_defs.len()];
        let find_valid_post_merge = |use_pt: BlockId,
                                     valid_pms: &mut FxHashMap<BlockId, Vec<(BlockId, Option<BlockId>)>>,
                                     checked_pms: &mut FxHashSet<BlockId>|
         -> Option<BlockId> {
            if use_pt == m || !dom.dominates(m, use_pt) {
                return None;
            }
            let mut cur = use_pt;
            while let Some(id) = dom.idom(cur) {
                if id == m {
                    break;
                }
                cur = id;
            }
            if dom.idom(cur) != Some(m) || all_tgts.contains(&cur) {
                return None;
            }
            if valid_pms.contains_key(&cur) {
                return Some(cur);
            }
            if !checked_pms.insert(cur) {
                return None;
            }
            if touched[cur.index()] || block_has_eh_pad(func, cur) {
                return None;
            }
            let pm_preds = cfg.preds(cur);
            if pm_preds.len() < 2 {
                return None;
            }
            let mut pred_doms: Vec<(BlockId, Option<BlockId>)> = Vec::with_capacity(pm_preds.len());
            for &pp in pm_preds {
                if !cfg.is_reachable(pp) {
                    return None;
                }
                if let Some(&st) = sole_tgts.iter().find(|&&tb| dom.dominates(tb, pp)) {
                    pred_doms.push((pp, Some(st)));
                } else if unthreaded_sole_tgts.iter().any(|&tb| dom.dominates(tb, pp)) {
                    pred_doms.push((pp, None));
                } else {
                    return None;
                }
            }
            valid_pms.insert(cur, pred_doms);
            Some(cur)
        };
        if all_uses_ok {
            'check_phi: for (pidx, (orig, _, _)) in phi_defs.iter().enumerate() {
                let v = *orig;
                let Some(uses) = val_uses.get(v.index()) else {
                    continue;
                };
                for &(ubb, iid) in uses {
                    if ubb == m || !cfg.is_reachable(ubb) || func.inst_links[iid.index()].block != ubb {
                        continue;
                    }
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::Phi {
                        func.for_each_phi_incoming(&inst, |inc_bb, inc_v| {
                            if !all_uses_ok || inc_v != v {
                                return;
                            }
                            if (threaded_by_tgt.contains_key(&ubb)
                                || (!full_thread && all_tgts.contains(&ubb)))
                                && inc_bb == m
                            {
                                // Handled by updating `ubb`'s existing Phis (or preserved for unthreaded `ubb`).
                            } else if let Some(&st) = sole_tgts.iter().find(|&&tb| dom.dominates(tb, inc_bb)) {
                                phi_used_in_sole[pidx].insert(st);
                            } else if unthreaded_sole_tgts
                                .iter()
                                .any(|&tb| dom.dominates(tb, inc_bb))
                            {
                                // `m` still dominates unthreaded sole target `tb` -> `inc_bb`; keep `orig`.
                            } else if let Some(pm) = find_valid_post_merge(
                                inc_bb,
                                &mut valid_post_merges,
                                &mut checked_post_merges,
                            ) {
                                phi_used_in_pm[pidx].insert(pm);
                            } else {
                                all_uses_ok = false;
                            }
                        });
                    } else if let Some(&st) = sole_tgts.iter().find(|&&tb| dom.dominates(tb, ubb)) {
                        phi_used_in_sole[pidx].insert(st);
                    } else if unthreaded_sole_tgts.iter().any(|&tb| dom.dominates(tb, ubb)) {
                        // `m` still dominates unthreaded sole target `tb` -> `ubb`; keep `orig`.
                    } else if let Some(pm) = find_valid_post_merge(
                        ubb,
                        &mut valid_post_merges,
                        &mut checked_post_merges,
                    ) {
                        phi_used_in_pm[pidx].insert(pm);
                    } else {
                        all_uses_ok = false;
                    }
                    if !all_uses_ok {
                        break 'check_phi;
                    }
                }
            }
        }
        if !all_uses_ok {
            continue;
        }
        // Any post-switch merge `pm` that needs `orig` also needs each dominating sole-pred
        // arm `st` to materialize/expose its replacement value for `orig`.
        for (pidx, pms) in phi_used_in_pm.iter().enumerate() {
            for &pm in pms {
                for &(_, st_opt) in &valid_post_merges[&pm] {
                    if let Some(st) = st_opt {
                        phi_used_in_sole[pidx].insert(st);
                    }
                }
            }
        }

        // 1. Update existing Phis in every threaded target block.
        for (&tgt, edges) in &threaded_by_tgt {
            let edge_bbs: Vec<BlockId> = edges.iter().map(|&(p, _)| p).collect();
            let phi_map = &per_tgt_phi_maps[&tgt];
            let phis: Vec<InstId> = func
                .block_insts(tgt)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            if full_thread {
                let mut new_uses = Vec::new();
                expand_arm_phis_for_threaded_edges(func, m, tgt, &edge_bbs, phi_map, &mut new_uses);
                for (v, ubb, iid) in new_uses {
                    record_val_use(val_uses, v, ubb, iid);
                }
            } else {
                for pid in phis {
                    let pinst = func.insts[pid.index()];
                    let mut words = Vec::with_capacity((pinst.ops_len as usize) + edge_bbs.len() * 2);
                    let mut val_from_m = None;
                    func.for_each_phi_incoming(&pinst, |inc_bb, inc_v| {
                        words.push(inc_bb.raw());
                        words.push(inc_v.raw());
                        if inc_bb == m && val_from_m.is_none() {
                            val_from_m = Some(inc_v);
                        }
                    });
                    let Some(vm) = val_from_m else { continue };
                    if let Some(m_incs) = phi_map.get(&vm) {
                        for &(ep, ev) in m_incs {
                            words.push(ep.raw());
                            words.push(ev.raw());
                            record_val_use(val_uses, ev, tgt, pid);
                        }
                    } else {
                        for &ep in &edge_bbs {
                            words.push(ep.raw());
                            words.push(vm.raw());
                            record_val_use(val_uses, vm, tgt, pid);
                        }
                    }
                    let (os, ol) = func.push_operands(&words);
                    func.insts[pid.index()].ops_start = os;
                    func.insts[pid.index()].ops_len = ol;
                }
            }
        }

        // 2. For any `m`-Phi used under a sole-pred threaded target `st`, either reuse the single
        //    incoming value (when `full_thread` and 1 edge enters `st`) or insert a fresh Phi in `st`.
        let mut new_arm_phis: FxHashSet<InstId> = FxHashSet::default();
        let mut repl_by_orig: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
        for (pidx, (orig, ty, inc_map)) in phi_defs.iter().enumerate() {
            for &st in &phi_used_in_sole[pidx] {
                let edges = &threaded_by_tgt[&st];
                let repl_v = if full_thread && edges.len() == 1 {
                    inc_map[&edges[0].0]
                } else {
                    let mut words = Vec::with_capacity((edges.len() + usize::from(!full_thread)) * 2);
                    if !full_thread {
                        words.push(m.raw());
                        words.push(orig.raw());
                    }
                    for &(p, _) in edges {
                        words.push(p.raw());
                        words.push(inc_map[&p].raw());
                    }
                    let next_iid = func.insts.len() as u32;
                    let new_val = func.alloc_value(next_iid, *ty, ValueFlags::NONE);
                    let (ops_start, ops_len) = func.push_operands(&words);
                    let anchor = func.blocks[st.index()].first_inst;
                    let new_iid = func.insert_inst_before(
                        anchor,
                        Inst {
                            op: Opcode::Phi,
                            flags: InstFlags::NONE,
                            result: new_val,
                            ops_start,
                            ops_len,
                            aux: 0,
                        },
                    );
                    func.values[new_val.index()].def = new_iid.raw();
                    if !full_thread {
                        record_val_use(val_uses, *orig, st, new_iid);
                    }
                    for &(p, _) in edges {
                        record_val_use(val_uses, inc_map[&p], st, new_iid);
                    }
                    new_arm_phis.insert(new_iid);
                    new_val
                };
                repl_by_orig.entry(*orig).or_default().push((st, repl_v));
            }
            for &pm in &phi_used_in_pm[pidx] {
                let pred_doms = &valid_post_merges[&pm];
                let mut words = Vec::with_capacity(pred_doms.len() * 2);
                let mut pm_incs: Vec<ValueId> = Vec::with_capacity(pred_doms.len());
                for &(pp, st_opt) in pred_doms {
                    let v = match st_opt {
                        Some(st) => repl_by_orig[orig]
                            .iter()
                            .find_map(|&(b, rv)| (b == st).then_some(rv))
                            .unwrap(),
                        None => *orig,
                    };
                    words.push(pp.raw());
                    words.push(v.raw());
                    pm_incs.push(v);
                }
                let next_iid = func.insts.len() as u32;
                let pm_val = func.alloc_value(next_iid, *ty, ValueFlags::NONE);
                let (ops_start, ops_len) = func.push_operands(&words);
                let anchor = func.blocks[pm.index()].first_inst;
                let pm_iid = func.insert_inst_before(
                    anchor,
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result: pm_val,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                func.values[pm_val.index()].def = pm_iid.raw();
                for v in pm_incs {
                    record_val_use(val_uses, v, pm, pm_iid);
                }
                new_arm_phis.insert(pm_iid);
                touched[pm.index()] = true;
                repl_by_orig.entry(*orig).or_default().push((pm, pm_val));
            }
        }

        if !repl_by_orig.is_empty() {
            let mut seen: FxHashSet<InstId> = FxHashSet::default();
            let mut targets: Vec<(BlockId, InstId)> = Vec::new();
            for &orig_v in repl_by_orig.keys() {
                if let Some(uses) = val_uses.get(orig_v.index()) {
                    for &(ubb, iid) in uses {
                        if ubb != m
                            && !new_arm_phis.contains(&iid)
                            && cfg.is_reachable(ubb)
                            && func.inst_links[iid.index()].block == ubb
                            && seen.insert(iid)
                        {
                            targets.push((ubb, iid));
                        }
                    }
                }
            }
            for (ubb, iid) in targets {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let start = inst.ops_start as usize;
                    let len = inst.ops_len as usize;
                    let mut i = 0;
                    while i + 1 < len {
                        let inc_bb = BlockId::new(func.operand_pool[start + i]);
                        let inc_v = ValueId::new(func.operand_pool[start + i + 1]);
                        if inc_bb != m
                            && let Some(entries) = repl_by_orig.get(&inc_v)
                            && let Some(&(_, r)) = entries.iter().find(|&&(st, _)| dom.dominates(st, inc_bb))
                        {
                            func.operand_pool[start + i + 1] = r.raw();
                            record_val_use(val_uses, r, ubb, iid);
                        }
                        i += 2;
                    }
                } else {
                    let mut pairs = Vec::new();
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(entries) = repl_by_orig.get(&v)
                            && let Some(&(_, r)) = entries.iter().find(|&&(st, _)| dom.dominates(st, ubb))
                        {
                            pairs.push((v, r));
                        }
                    });
                    for (old_v, new_v) in pairs {
                        replace_use_in_inst(func, iid, old_v, new_v);
                        record_val_use(val_uses, new_v, ubb, iid);
                    }
                }
            }
        }

        // 3. Redirect every threaded predecessor straight to its matched `Switch` arm.
        for (&tgt, edges) in &threaded_by_tgt {
            for &(pred, kind) in edges {
                let p_last = func.blocks[pred.index()].last_inst;
                let start = func.insts[p_last.index()].ops_start as usize;
                match kind {
                    EdgeKind::Jump => func.operand_pool[start] = tgt.raw(),
                    EdgeKind::BrTrue => func.operand_pool[start + 1] = tgt.raw(),
                    EdgeKind::BrFalse => func.operand_pool[start + 2] = tgt.raw(),
                }
                remove_phi_incoming(func, m, pred);
                touched[pred.index()] = true;
            }
            touched[tgt.index()] = true;
        }
        touched[mi] = true;
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{CallingConv, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn threads_constant_field_phi_switch_eliminating_jump_table() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "visit_map_field_switch",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (tag, x) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let m0 = fb.create_block();
            let m1 = fb.create_block();
            let m2 = fb.create_block();
            let m3 = fb.create_block();
            let merge = fb.create_block();
            let a0 = fb.create_block();
            let a1 = fb.create_block();
            let a2 = fb.create_block();
            let a_def = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(tag, m3, vec![(10, m0), (20, m1), (30, m2)]);

            fb.switch_to_block(m0);
            let f0 = fb.const_int(TypeId::I8, 1);
            fb.jump(merge);
            fb.switch_to_block(m1);
            let f1 = fb.const_int(TypeId::I8, 2);
            fb.jump(merge);
            fb.switch_to_block(m2);
            let f2 = fb.const_int(TypeId::I8, 3);
            fb.jump(merge);
            fb.switch_to_block(m3);
            let f3 = fb.const_int(TypeId::I8, 255);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, field) = fb.phi(TypeId::I8, &[(m0, f0), (m1, f1), (m2, f2), (m3, f3)]);
            fb.switch(field, a_def, vec![(1, a0), (2, a1), (3, a2)]);

            for (bb, k) in [(a0, 11u128), (a1, 22), (a2, 33), (a_def, 99)] {
                fb.switch_to_block(bb);
                let c = fb.const_int(TypeId::I64, k);
                let r = fb.add(x, c);
                fb.ret(&[r]);
            }
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let switches = (0..f.blocks.len())
            .filter(|&bi| {
                let last = f.blocks[bi].last_inst;
                last.is_valid() && f.insts[last.index()].op == Opcode::Switch
            })
            .count();
        assert_eq!(
            switches, 1,
            "second constant-Phi Switch must be completely threaded away, leaving only entry Switch"
        );
    }

    #[test]
    fn partially_threads_switch_with_unthreaded_arm_carrying_loop_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "visit_map_partial",
            vec![TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (m0_bb, m1_bb);
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let m0 = fb.create_block();
            let m1 = fb.create_block();
            let m2 = fb.create_block();
            let m_dyn = fb.create_block();
            let merge = fb.create_block();
            m0_bb = m0;
            m1_bb = m1;
            let a0 = fb.create_block();
            let a1 = fb.create_block();
            let a2 = fb.create_block();
            let a_ign = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let n = fb.param(0);
            let dyn_field = fb.param(1);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c0_8 = fb.const_int(TypeId::I8, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (last_f_phi, last_f) = fb.phi(TypeId::I8, &[(entry, c0_8)]);
            let done = fb.icmp(wz_ir::ICmpPred::Uge, i, n);
            let body = fb.create_block();
            fb.branch(done, exit, body);

            fb.switch_to_block(body);
            let c3 = fb.const_int(TypeId::I64, 3);
            let tag = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, i, c3);
            fb.switch(tag, m_dyn, vec![(0, m0), (1, m1), (2, m2)]);

            fb.switch_to_block(m0);
            let k1 = fb.const_int(TypeId::I8, 1);
            fb.jump(merge);
            fb.switch_to_block(m1);
            let k2 = fb.const_int(TypeId::I8, 2);
            fb.jump(merge);
            fb.switch_to_block(m2);
            let k3 = fb.const_int(TypeId::I8, 3);
            fb.jump(merge);
            fb.switch_to_block(m_dyn);
            let dyn_mix = fb.binop(Opcode::Xor, wz_ir::InstFlags::NONE, dyn_field, last_f);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, field) = fb.phi(TypeId::I8, &[(m0, k1), (m1, k2), (m2, k3), (m_dyn, dyn_mix)]);
            fb.switch(field, a_ign, vec![(1, a0), (2, a1), (3, a2)]);

            fb.switch_to_block(a0);
            let i0 = fb.add(i, c1);
            let c10 = fb.const_int(TypeId::I64, 10);
            let acc0 = fb.add(acc, c10);
            fb.jump(hdr);

            fb.switch_to_block(a1);
            let i1 = fb.add(i, c1);
            let c20 = fb.const_int(TypeId::I64, 20);
            let acc1 = fb.add(acc, c20);
            fb.jump(hdr);

            fb.switch_to_block(a2);
            let i2b = fb.add(i, c1);
            let c30 = fb.const_int(TypeId::I64, 30);
            let acc2b = fb.add(acc, c30);
            fb.jump(hdr);

            // Unthreaded `a_ign` arm is ONLY reached via `merge` and carries `field` back to `hdr`.
            fb.switch_to_block(a_ign);
            let i2 = fb.add(i, c1);
            let f64_v = fb.cast(Opcode::ZExt, field, TypeId::I64);
            let acc2 = fb.add(acc, f64_v);
            fb.jump(hdr);

            fb.add_phi_incoming(i_phi, a0, i0);
            fb.add_phi_incoming(i_phi, a1, i1);
            fb.add_phi_incoming(i_phi, a2, i2b);
            fb.add_phi_incoming(i_phi, a_ign, i2);
            fb.add_phi_incoming(acc_phi, a0, acc0);
            fb.add_phi_incoming(acc_phi, a1, acc1);
            fb.add_phi_incoming(acc_phi, a2, acc2b);
            fb.add_phi_incoming(acc_phi, a_ign, acc2);
            fb.add_phi_incoming(last_f_phi, a0, field);
            fb.add_phi_incoming(last_f_phi, a1, field);
            fb.add_phi_incoming(last_f_phi, a2, field);
            fb.add_phi_incoming(last_f_phi, a_ign, field);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        let after = crate::fuzz::diff_check_pipeline(
            &m,
            &pipe,
            fid,
            &[wz_ir::InterpValue::i64(7), wz_ir::InterpValue::int(3, 8)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        // `merge` (`Phi + Switch`) must be eliminated (folded into `m_dyn`), so no reachable
        // `Phi + Switch` merge block remains and `m0`/`m1`/`m2` jump directly to `a0`/`a1`/`a2`.
        let has_phi_switch = (0..f.blocks.len()).any(|bi| {
            let bb = wz_ir::BlockId::from_usize(bi);
            let first = f.blocks[bi].first_inst;
            let last = f.blocks[bi].last_inst;
            first.is_valid()
                && last.is_valid()
                && f.insts[first.index()].op == Opcode::Phi
                && f.insts[last.index()].op == Opcode::Switch
                && f.block_insts(bb).count() >= 2
        });
        assert!(
            !has_phi_switch,
            "partial Switch(Phi) merge must be threaded and folded into dynamic pred"
        );
        // `m0` and `m1` must jump directly to distinct arm blocks (`a0` and `a1`), not a shared merge.
        let m0_tgt = f.inst_raw_operands(&f.insts[f.blocks[m0_bb.index()].last_inst.index()])[0];
        let m1_tgt = f.inst_raw_operands(&f.insts[f.blocks[m1_bb.index()].last_inst.index()])[0];
        assert_ne!(m0_tgt, m1_tgt, "m0 and m1 must jump directly to distinct Switch arms");
    }

    #[test]
    fn threads_switch_when_scrutinee_phi_flows_through_shared_post_switch_latch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "visit_map_shared_latch",
            vec![TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (m0_bb, m1_bb);
        {
            let mut fb = mb.build_function(fid);
            let (iters, dyn_field) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let m0 = fb.create_block();
            let m1 = fb.create_block();
            let m2 = fb.create_block();
            let m_dyn = fb.create_block();
            let merge = fb.create_block();
            let a0 = fb.create_block();
            let a1 = fb.create_block();
            let a2 = fb.create_block();
            let post_latch = fb.create_block();
            let exit = fb.create_block();
            m0_bb = m0;
            m1_bb = m1;

            fb.switch_to_block(entry);
            let c0_64 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c10 = fb.const_int(TypeId::I64, 10);
            let c20 = fb.const_int(TypeId::I64, 20);
            let c30 = fb.const_int(TypeId::I64, 30);
            let z8 = fb.const_int(TypeId::I8, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, c0_64)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0_64)]);
            let (last_f_phi, last_f) = fb.phi(TypeId::I8, &[(entry, z8)]);
            let done = fb.icmp(wz_ir::ICmpPred::Uge, i, iters);
            let step = fb.create_block();
            fb.branch(done, exit, step);

            fb.switch_to_block(step);
            let k = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, i, c3);
            fb.switch(k, m_dyn, vec![(0, m0), (1, m1), (2, m2)]);

            fb.switch_to_block(m0);
            let f0 = fb.const_int(TypeId::I8, 0);
            fb.jump(merge);
            fb.switch_to_block(m1);
            let f1 = fb.const_int(TypeId::I8, 1);
            fb.jump(merge);
            fb.switch_to_block(m2);
            let f2 = fb.const_int(TypeId::I8, 2);
            fb.jump(merge);
            fb.switch_to_block(m_dyn);
            let fd = fb.binop(Opcode::Xor, wz_ir::InstFlags::NONE, dyn_field, last_f);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, field) = fb.phi(TypeId::I8, &[(m0, f0), (m1, f1), (m2, f2), (m_dyn, fd)]);
            fb.switch(field, a0, vec![(1, a1), (2, a2)]);

            fb.switch_to_block(a0);
            let acc0 = fb.add(acc, c10);
            fb.jump(post_latch);

            fb.switch_to_block(a1);
            let acc1 = fb.add(acc, c20);
            fb.jump(post_latch);

            fb.switch_to_block(a2);
            let acc2 = fb.add(acc, c30);
            fb.jump(post_latch);

            // Shared post-switch latch (`dom.idom(post_latch) == Some(merge)`), carrying
            // `field` from `merge` back into `hdr`'s loop-carried `last_f_phi`.
            fb.switch_to_block(post_latch);
            let (_, acc_next) = fb.phi(TypeId::I64, &[(a0, acc0), (a1, acc1), (a2, acc2)]);
            let i_next = fb.add(i, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(i_phi, post_latch, i_next);
            fb.add_phi_incoming(acc_phi, post_latch, acc_next);
            fb.add_phi_incoming(last_f_phi, post_latch, field);

            fb.switch_to_block(exit);
            let lf64 = fb.cast(Opcode::ZExt, last_f, TypeId::I64);
            let out = fb.add(acc, lf64);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        let after = crate::fuzz::diff_check_pipeline(
            &m,
            &pipe,
            fid,
            &[wz_ir::InterpValue::i64(9), wz_ir::InterpValue::int(2, 8)],
            wz_ir::InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        let has_phi_switch = (0..f.blocks.len()).any(|bi| {
            let bb = wz_ir::BlockId::from_usize(bi);
            let first = f.blocks[bi].first_inst;
            let last = f.blocks[bi].last_inst;
            first.is_valid()
                && last.is_valid()
                && f.insts[first.index()].op == Opcode::Phi
                && f.insts[last.index()].op == Opcode::Switch
                && f.block_insts(bb).count() >= 2
        });
        assert!(
            !has_phi_switch,
            "Switch(Phi) feeding shared post-switch latch must thread constant preds"
        );
        // `m0` and `m1` must have bypassed `merge`'s Switch and fused `a0`/`a1`'s `Add` directly.
        assert!(
            f.block_insts(m0_bb).any(|iid| f.insts[iid.index()].op == Opcode::Add)
                && f.block_insts(m1_bb).any(|iid| f.insts[iid.index()].op == Opcode::Add),
            "m0 and m1 must thread past the Switch directly into a0/a1"
        );
    }

    /// Regression test for `helix` (`Vec<Tabstop>::drain::<RangeInclusive<usize>>`):
    /// when a `Switch` target `join_bb` already has a `Phi` receiving BOTH `(m, val_a)` AND
    /// `(inc_arm, m_phi)` from a sibling sole-pred `Switch` arm `inc_arm`, full threading must
    /// rewrite `(inc_arm, m_phi)` on `join_bb`'s existing `Phi` (instead of skipping it via
    /// `existing_arm_phis` and leaving a dangling reference after `m` becomes unreachable).
    #[test]
    fn switch_thread_rewrites_sibling_arm_incoming_in_shared_target_existing_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "range_inclusive_end_bound_like",
            vec![TypeId::I1, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (exhausted, end_v, extra_v) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let arm_inc = fb.create_block();
            let arm_exc = fb.create_block();
            let m = fb.create_block();
            let inc_step = fb.create_block();
            let join_bb = fb.create_block();
            let unb_bb = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(exhausted, arm_exc, arm_inc);

            fb.switch_to_block(arm_inc);
            let tag0 = fb.const_int(TypeId::I8, 0);
            let c10 = fb.const_int(TypeId::I64, 10);
            let v_inc = fb.add(end_v, c10);
            fb.jump(m);

            fb.switch_to_block(arm_exc);
            let tag1 = fb.const_int(TypeId::I8, 1);
            fb.jump(m);

            fb.switch_to_block(m);
            let (_, tag_phi) = fb.phi(TypeId::I8, &[(arm_inc, tag0), (arm_exc, tag1)]);
            let (_, val_phi) = fb.phi(TypeId::I64, &[(arm_inc, v_inc), (arm_exc, end_v)]);
            let (_, aux_phi) = fb.phi(TypeId::I64, &[(arm_inc, extra_v), (arm_exc, end_v)]);
            fb.switch(tag_phi, unb_bb, vec![(0, inc_step), (1, join_bb)]);

            fb.switch_to_block(inc_step);
            let one = fb.const_int(TypeId::I64, 1);
            let bumped = fb.add(val_phi, one);
            fb.jump(join_bb);

            fb.switch_to_block(unb_bb);
            let c99 = fb.const_int(TypeId::I64, 99);
            fb.ret(&[c99]);

            // `join_bb` is directly a `Switch` target (`1 => join_bb`) AND reached from
            // sole-pred sibling target `inc_step`, with an existing Phi referencing `aux_phi`
            // from `inc_step` alongside `val_phi` from `m`.
            fb.switch_to_block(join_bb);
            let (_, end_res) = fb.phi(TypeId::I64, &[(m, val_phi), (inc_step, bumped)]);
            let (_, aux_res) = fb.phi(TypeId::I64, &[(m, extra_v), (inc_step, aux_phi)]);
            let sum = fb.add(end_res, aux_res);
            fb.ret(&[sum]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.config_mut().verify_each = true;
        pipe.add_function_pass(CfgSimplifyPass);
        for ex in [false, true] {
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[
                    wz_ir::InterpValue::bool_val(ex),
                    wz_ir::InterpValue::i64(7),
                    wz_ir::InterpValue::i64(33),
                ],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
        }
    }
}
