//! De-if-convert compound-guarded multi-`Phi` integer extremum loops on x86-64.
//!
//! A counted single-block self-loop updating `>= 2` loop-carried `Phi`s with
//! `Select(And(guard, cmp(key, best_phi)), new_val, phi)` (e.g.
//! `if n > 1 && n < best { best = n; p = i; }`) serializes every iteration on
//! a loop-carried `cmov` dependency chain through `best_phi`. Because the
//! combined predicate `And(guard, cmp)` is almost always false (at most
//! `O(log N)` monotonic updates, while `guard` alone may be 50/50), branching
//! on the single combined `And` breaks the recurrence dependency cleanly while
//! letting Latch-at-Top emit a 1-branch 16-byte-aligned hot path.

use super::*;
use crate::analysis::{CfgInfo, ColdTierMap, LoopForest};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, rename_phi_pred, value_use_counts,
};
use wz_ir::{FunctionBuilder, ICmpPred};

struct SplitPhi {
    phi_res: ValueId,
    sel_iid: InstId,
    sel_res: ValueId,
    new_val: ValueId,
}

fn is_ordered_icmp(op: Opcode, aux: u16) -> bool {
    op == Opcode::ICmp
        && matches!(
            ICmpPred::from_u16(aux),
            Some(
                ICmpPred::Slt
                    | ICmpPred::Sle
                    | ICmpPred::Sgt
                    | ICmpPred::Sge
                    | ICmpPred::Ult
                    | ICmpPred::Ule
                    | ICmpPred::Ugt
                    | ICmpPred::Uge
            )
        )
}

fn is_compound_extremum_cond(f: &Function, bb: BlockId, comb: ValueId, group: &[SplitPhi]) -> bool {
    let Some(meta) = f.value_meta(comb) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM)
        || meta.ty != TypeId::I1
        || f.inst_links[meta.def as usize].block != bb
    {
        return false;
    }
    let inst = f.insts[meta.def as usize];
    if inst.op != Opcode::And || inst.flags != InstFlags::NONE {
        return false;
    }
    let &[g1, g2] = f.inst_raw_operands(&inst) else {
        return false;
    };
    let check_pair = |ext_v: ValueId, guard_v: ValueId| -> bool {
        let (Some(ei), Some(gi)) = (def(f, ext_v), def(f, guard_v)) else {
            return false;
        };
        if !is_ordered_icmp(ei.op, ei.aux) || gi.op != Opcode::ICmp {
            return false;
        }
        let &[ea, eb] = f.inst_raw_operands(&ei) else {
            return false;
        };
        let &[ga, gb] = f.inst_raw_operands(&gi) else {
            return false;
        };
        let ext_uses_phi = ea != eb
            && group
                .iter()
                .any(|s| s.phi_res.raw() == ea || s.phi_res.raw() == eb);
        let guard_uses_phi = group
            .iter()
            .any(|s| s.phi_res.raw() == ga || s.phi_res.raw() == gb);
        ext_uses_phi && !guard_uses_phi
    };
    let (v1, v2) = (ValueId::new(g1), ValueId::new(g2));
    check_pair(v1, v2) || check_pair(v2, v1)
}

fn move_inst_to_block_end(f: &mut Function, bb: BlockId, iid: InstId) {
    f.unlink_inst(iid);
    let last = f.blocks[bb.index()].last_inst;
    f.inst_links[iid.index()] = wz_ir::InstLink {
        prev: last,
        next: InstId::INVALID,
        block: bb,
    };
    if last.is_valid() {
        f.inst_links[last.index()].next = iid;
    } else {
        f.blocks[bb.index()].first_inst = iid;
    }
    f.blocks[bb.index()].last_inst = iid;
}

fn transform_loop(f: &mut Function, bb: BlockId) -> bool {
    let term_id = f.blocks[bb.index()].last_inst;
    if !term_id.is_valid() {
        return false;
    }
    let term = f.insts[term_id.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let &[loop_cond_raw, t_raw, f_raw] = f.inst_raw_operands(&term) else {
        return false;
    };
    let (t_bb, f_bb) = (BlockId::new(t_raw), BlockId::new(f_raw));
    let exit_bb = if t_bb == bb && f_bb != bb {
        f_bb
    } else if f_bb == bb && t_bb != bb {
        t_bb
    } else {
        return false;
    };

    // Collect self-loop Phis whose backedge is `Select(comb, new_val, phi_res)` in `bb`.
    let mut by_cond: FxHashMap<ValueId, Vec<SplitPhi>> = FxHashMap::default();
    let mut all_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for iid in f.block_insts(bb) {
        let inst = f.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let Some(back_v) = incoming(f, inst, bb) else {
            continue;
        };
        all_phis.push((iid, inst.result, back_v));
        let Some(meta) = f.value_meta(back_v) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM)
            || f.inst_links[meta.def as usize].block != bb
        {
            continue;
        }
        let sel_iid = InstId::new(meta.def);
        let sel = f.insts[sel_iid.index()];
        if sel.op != Opcode::Select || sel.flags != InstFlags::NONE {
            continue;
        }
        let &[c, tv, fv] = f.inst_raw_operands(&sel) else {
            continue;
        };
        if ValueId::new(fv) != inst.result || ValueId::new(tv) == back_v {
            continue;
        }
        by_cond.entry(ValueId::new(c)).or_default().push(SplitPhi {
            phi_res: inst.result,
            sel_iid,
            sel_res: back_v,
            new_val: ValueId::new(tv),
        });
    }

    let mut chosen: Option<(ValueId, Vec<SplitPhi>)> = None;
    let mut keys: Vec<ValueId> = by_cond.keys().copied().collect();
    keys.sort_by_key(|v| v.raw());
    for comb in keys {
        let group = by_cond.remove(&comb).unwrap();
        if group.len() >= 2 && is_compound_extremum_cond(f, bb, comb, &group) {
            chosen = Some((comb, group));
            break;
        }
    }
    let Some((comb, group)) = chosen else {
        return false;
    };

    // Reject if any split Select result is consumed by a non-Phi instruction inside `bb`.
    let sel_set: FxHashSet<ValueId> = group.iter().map(|s| s.sel_res).collect();
    for iid in f.block_insts(bb) {
        let inst = f.insts[iid.index()];
        if inst.op == Opcode::Phi {
            continue;
        }
        let mut bad = false;
        for_each_inst_value_use(f, &inst, |u| bad |= sel_set.contains(&u));
        if bad {
            return false;
        }
    }

    // Identify optional clean latch IV step (`next_iv = add/sub iv, inv`) and loop condition
    // (`icmp next_iv, limit`) to move into `bb_latch` for in-place counter update.
    let uses = value_use_counts(f);
    let loop_cond = ValueId::new(loop_cond_raw);
    let move_cond = f
        .value_meta(loop_cond)
        .filter(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && f.inst_links[m.def as usize].block == bb
                && uses.get(loop_cond.index()).copied().unwrap_or(0) == 1
                && f.insts[m.def as usize].op == Opcode::ICmp
        })
        .map(|m| InstId::new(m.def));
    let move_iv_step = move_cond.and_then(|cid| {
        let cops = f.inst_raw_operands(&f.insts[cid.index()]);
        for &raw in cops {
            let v = ValueId::new(raw);
            let Some(m) = f.value_meta(v) else { continue };
            if m.flags.contains(ValueFlags::IS_PARAM)
                || f.inst_links[m.def as usize].block != bb
                || uses.get(v.index()).copied().unwrap_or(0) != 2
            {
                continue;
            }
            let sid = InstId::new(m.def);
            let si = f.insts[sid.index()];
            if !matches!(si.op, Opcode::Add | Opcode::Sub) || si.flags != InstFlags::NONE {
                continue;
            }
            let feeds_other_phi = all_phis
                .iter()
                .any(|&(_, pr, bv)| bv == v && !group.iter().any(|g| g.phi_res == pr));
            let used_by_new = group.iter().any(|g| g.new_val == v);
            if feeds_other_phi && !used_by_new {
                return Some(sid);
            }
        }
        None
    });

    let bb_upd = f.create_block();
    let bb_latch = f.create_block();
    let mut repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_sels: Vec<InstId> = Vec::with_capacity(group.len());

    {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb_upd);
        b.jump(bb_latch);
        b.switch_to_block(bb_latch);
        for s in &group {
            let ty = b.func().value_type(s.phi_res).unwrap_or(TypeId::I64);
            let (_, merged) = b.phi(ty, &[(bb, s.phi_res), (bb_upd, s.new_val)]);
            repl.insert(s.sel_res, merged);
            dead_sels.push(s.sel_iid);
        }
    }

    // Move latch counter/compare/branch from `bb` to `bb_latch`.
    if let Some(sid) = move_iv_step {
        move_inst_to_block_end(f, bb_latch, sid);
    }
    if let Some(cid) = move_cond {
        move_inst_to_block_end(f, bb_latch, cid);
    }
    move_inst_to_block_end(f, bb_latch, term_id);

    // Remap existing loop branch weight from `bb` -> `bb_latch`, then terminate `bb` with
    // the rare-update branch `br comb, bb_upd, bb_latch` (weight 1:1000).
    for bw in &mut f.branch_weights {
        if bw.0 == bb {
            bw.0 = bb_latch;
        }
    }
    {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.branch(comb, bb_upd, bb_latch);
    }
    f.branch_weights.push((bb, 1, 1000));

    // Retarget backedge Phis in `bb` and exit Phis in `exit_bb` from `bb` -> `bb_latch`.
    rename_phi_pred(f, bb, bb, bb_latch);
    rename_phi_pred(f, exit_bb, bb, bb_latch);
    batch_replace_uses(f, &repl);
    batch_unlink_insts_clean(f, &dead_sels);
    true
}

pub(super) fn run(
    f: &mut Function,
    _cfg: &CfgInfo,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    opt_cfg: &OptPipelineConfig,
) -> bool {
    if opt_cfg.target.target.arch != wz_target::Arch::X86_64 {
        return false;
    }
    let mut changed = false;
    for lp in &loops.loops {
        if lp.blocks.len() == 1
            && lp.latches.as_slice() == [lp.header]
            && !f.blocks[lp.header.index()].cold
            && !f.blocks[lp.header.index()].region.is_valid()
            && tiers.tier(lp.header) == crate::Tier::Hot
            && transform_loop(f, lp.header)
        {
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{CfgInfo, DomTree, LoopForest};
    use crate::fuzz::diff_check_module;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, OptLevel, TargetSpec, verify_module};

    #[test]
    fn splits_compound_guarded_extremum_loop_bit_exact() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "wfc_argmin",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let mask_seed = b.param(0);
            let b0 = b.create_block();
            let bloop = b.create_block();
            let bexit = b.create_block();
            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c4 = b.const_int(TypeId::I64, 4);
            let c7 = b.const_int(TypeId::I64, 7);
            let c16 = b.const_int(TypeId::I64, 16);
            let cm1 = b.const_int(TypeId::I64, u128::from(u64::MAX));
            b.jump(bloop);

            b.switch_to_block(bloop);
            let (iv_phi, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
            let (p_phi, p) = b.phi(TypeId::I64, &[(b0, cm1)]);
            let (best_phi, best) = b.phi(TypeId::I64, &[(b0, c4)]);
            let next_iv = b.add(iv, c1);
            let raw = b.binop(Opcode::Xor, InstFlags::NONE, mask_seed, iv);
            let n = b.binop(Opcode::And, InstFlags::NONE, raw, c7);
            let g1 = b.icmp(ICmpPred::Sgt, n, c1);
            let g2 = b.icmp(ICmpPred::Slt, n, best);
            let comb = b.binop(Opcode::And, InstFlags::NONE, g1, g2);
            let np = b.select(comb, iv, p);
            let nb = b.select(comb, n, best);
            b.add_phi_incoming(iv_phi, bloop, next_iv);
            b.add_phi_incoming(p_phi, bloop, np);
            b.add_phi_incoming(best_phi, bloop, nb);
            let cont = b.icmp(ICmpPred::Slt, next_iv, c16);
            b.branch(cont, bloop, bexit);

            b.switch_to_block(bexit);
            let res = b.add(np, nb);
            b.ret(&[res]);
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
        assert!(run(f, &cfg, &loops, &tiers, &opt_cfg));
        f.recompute_cfg();
        verify_module(&after).unwrap();
        for seed in [0i64, 1, 2, 3, 5, 7, 13, 42] {
            diff_check_module(&before, &after, fid, &[InterpValue::i64(seed)], InterpConfig::default())
                .unwrap();
        }
    }
}
