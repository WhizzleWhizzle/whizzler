//! De-if-convert compound-guarded multi-`Phi` integer extremum loops.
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

struct EarlyExitSpec {
    best_new_val: ValueId,
    best_ty: TypeId,
    stop_pred: ICmpPred,
    optimal: i64,
}

fn match_compound_extremum_cond(
    f: &Function,
    bb: BlockId,
    comb: ValueId,
    group: &[SplitPhi],
) -> Option<Option<EarlyExitSpec>> {
    let meta = f.value_meta(comb)?;
    if meta.flags.contains(ValueFlags::IS_PARAM)
        || meta.ty != TypeId::I1
        || f.inst_links[meta.def as usize].block != bb
    {
        return None;
    }
    let inst = f.insts[meta.def as usize];
    if inst.op != Opcode::And || inst.flags != InstFlags::NONE {
        return None;
    }
    let &[g1, g2] = f.inst_raw_operands(&inst) else {
        return None;
    };
    let check_pair = |ext_v: ValueId, guard_v: ValueId| -> Option<Option<EarlyExitSpec>> {
        let (ei, gi) = (def(f, ext_v)?, def(f, guard_v)?);
        if !is_ordered_icmp(ei.op, ei.aux) || gi.op != Opcode::ICmp {
            return None;
        }
        let &[ea, eb] = f.inst_raw_operands(&ei) else {
            return None;
        };
        let &[ga, gb] = f.inst_raw_operands(&gi) else {
            return None;
        };
        let ext_uses_phi = ea != eb
            && group
                .iter()
                .any(|s| s.phi_res.raw() == ea || s.phi_res.raw() == eb);
        let guard_uses_phi = group
            .iter()
            .any(|s| s.phi_res.raw() == ga || s.phi_res.raw() == gb);
        if !ext_uses_phi || guard_uses_phi {
            return None;
        }
        // Check if `guard` imposes a hard constant floor/ceiling on the extremum candidate
        // so reaching `optimal` makes all future updates mathematically impossible.
        let mut early = None;
        if let (Some(ep_raw), Some(gp_raw)) = (ICmpPred::from_u16(ei.aux), ICmpPred::from_u16(gi.aux)) {
            // Normalize `ext` to `(cand, pred_on_cand, best_phi)`.
            let (cand, ep, best_phi) = if let Some(s) = group.iter().find(|s| s.phi_res.raw() == eb) {
                (ValueId::new(ea), ep_raw, s)
            } else if let Some(s) = group.iter().find(|s| s.phi_res.raw() == ea) {
                let swapped = match ep_raw {
                    ICmpPred::Slt => ICmpPred::Sgt,
                    ICmpPred::Sle => ICmpPred::Sge,
                    ICmpPred::Sgt => ICmpPred::Slt,
                    ICmpPred::Sge => ICmpPred::Sle,
                    other => other,
                };
                (ValueId::new(eb), swapped, s)
            } else {
                return Some(None);
            };
            if best_phi.new_val == cand && f.value_type(cand) == Some(TypeId::I64) {
                // Normalize `guard` to `(gp_on_cand, limit_const)`.
                let (gp, limit_u) = if ga == cand.raw() {
                    if let Some((k, 64)) = crate::passes::util::const_int_of(f, ValueId::new(gb)) {
                        (gp_raw, Some(k as u64 as i64))
                    } else {
                        (gp_raw, None)
                    }
                } else if gb == cand.raw() {
                    let swapped = match gp_raw {
                        ICmpPred::Slt => ICmpPred::Sgt,
                        ICmpPred::Sle => ICmpPred::Sge,
                        ICmpPred::Sgt => ICmpPred::Slt,
                        ICmpPred::Sge => ICmpPred::Sle,
                        other => other,
                    };
                    if let Some((k, 64)) = crate::passes::util::const_int_of(f, ValueId::new(ga)) {
                        (swapped, Some(k as u64 as i64))
                    } else {
                        (swapped, None)
                    }
                } else {
                    (gp_raw, None)
                };
                if let Some(lim) = limit_u {
                    let spec = match (ep, gp) {
                        // `cand > lim && cand < best` => once `best <= lim + 1`, no `cand` can satisfy both.
                        (ICmpPred::Slt, ICmpPred::Sgt) => lim.checked_add(1).map(|opt| (ICmpPred::Sle, opt)),
                        // `cand >= lim && cand < best` => once `best <= lim`, impossible.
                        (ICmpPred::Slt, ICmpPred::Sge) => Some((ICmpPred::Sle, lim)),
                        // `cand < lim && cand > best` => once `best >= lim - 1`, impossible.
                        (ICmpPred::Sgt, ICmpPred::Slt) => lim.checked_sub(1).map(|opt| (ICmpPred::Sge, opt)),
                        // `cand <= lim && cand > best` => once `best >= lim`, impossible.
                        (ICmpPred::Sgt, ICmpPred::Sle) => Some((ICmpPred::Sge, lim)),
                        _ => None,
                    };
                    if let Some((stop_pred, optimal)) = spec {
                        early = Some(EarlyExitSpec {
                            best_new_val: cand,
                            best_ty: TypeId::I64,
                            stop_pred,
                            optimal,
                        });
                    }
                }
            }
        }
        Some(early)
    };
    let (v1, v2) = (ValueId::new(g1), ValueId::new(g2));
    check_pair(v1, v2).or_else(|| check_pair(v2, v1))
}

fn loop_pure_for_early_exit(f: &Function, bb: BlockId, sel_set: &FxHashSet<ValueId>) -> bool {
    let mut bb_defs: FxHashSet<ValueId> = FxHashSet::default();
    for iid in f.block_insts(bb) {
        let i = f.insts[iid.index()];
        if i.flags != InstFlags::NONE {
            return false;
        }
        if !matches!(
            i.op,
            Opcode::Phi
                | Opcode::ICmp
                | Opcode::Branch
                | Opcode::Select
                | Opcode::Load
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Neg
                | Opcode::Shl
                | Opcode::AShr
                | Opcode::LShr
                | Opcode::Popcnt
                | Opcode::Clz
                | Opcode::Ctz
                | Opcode::PtrOffset
                | Opcode::ConstInt
                | Opcode::ConstZero
        ) {
            return false;
        }
        if i.result.is_valid() && !sel_set.contains(&i.result) {
            bb_defs.insert(i.result);
        }
    }
    // Every value defined in `bb` that escapes outside `bb` must be in `sel_set`.
    for bi in 0..f.blocks.len() {
        let ob = BlockId::from_usize(bi);
        if ob == bb {
            continue;
        }
        for iid in f.block_insts(ob) {
            let inst = f.insts[iid.index()];
            let mut escapes = false;
            for_each_inst_value_use(f, &inst, |u| escapes |= bb_defs.contains(&u));
            if escapes {
                return false;
            }
        }
    }
    true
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

fn counted(f: &Function, lp: &LoopInfo) -> Option<()> {
    use crate::passes::util::const_int_of;
    let h = lp.header;
    let (next, len, again, _) = sparse_store::branch(f, h, ICmpPred::Slt)?;
    let (iv, one) = binary_args(f, next, Opcode::Add)?;
    let phi = def(f, iv)?;
    let (n, 64) = const_int_of(f, len)? else { return None };
    (again == h && (16..=i64::MAX as u128).contains(&n)
        && phi.op == Opcode::Phi && phi.ops_len == 4
        && f.inst_links[f.value_meta(iv)?.def as usize].block == h
        && incoming(f, phi, h)? == next
        && const_int_of(f, incoming(f, phi, lp.preheader?)?)? == (0, 64)
        && const_int_of(f, one)? == (1, 64)).then_some(())
}

fn transform_loop(f: &mut Function, bb: BlockId, require_exit: bool) -> bool {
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

    let mut chosen: Option<(ValueId, Vec<SplitPhi>, Option<EarlyExitSpec>)> = None;
    let mut keys: Vec<ValueId> = by_cond.keys().copied().collect();
    keys.sort_by_key(|v| v.raw());
    for comb in keys {
        let group = by_cond.remove(&comb).unwrap();
        if group.len() >= 2
            && let Some(early) = match_compound_extremum_cond(f, bb, comb, &group)
        {
            chosen = Some((comb, group, early));
            break;
        }
    }
    let Some((comb, group, early_cand)) = chosen else {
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
    let early_exit = early_cand.filter(|_| loop_pure_for_early_exit(f, bb, &sel_set));
    if require_exit && early_exit.is_none() {
        return false;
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
    let bb_out = early_exit.as_ref().map(|_| f.create_block());
    let mut back_repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut exit_repl: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_sels: Vec<InstId> = Vec::with_capacity(group.len());

    {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb_upd);
        if let (Some(spec), Some(out_bb)) = (&early_exit, bb_out) {
            let cut = b.const_int(spec.best_ty, spec.optimal as u64 as u128);
            let done = b.icmp(spec.stop_pred, spec.best_new_val, cut);
            b.branch(done, out_bb, bb_latch);
        } else {
            b.jump(bb_latch);
        }
        b.switch_to_block(bb_latch);
        let mut merged_vals = Vec::with_capacity(group.len());
        for s in &group {
            let ty = b.func().value_type(s.phi_res).unwrap_or(TypeId::I64);
            let (_, merged) = b.phi(ty, &[(bb, s.phi_res), (bb_upd, s.new_val)]);
            back_repl.insert(s.sel_res, merged);
            merged_vals.push((s.sel_res, ty, merged, s.new_val));
            dead_sels.push(s.sel_iid);
        }
        if let Some(out_bb) = bb_out {
            b.switch_to_block(out_bb);
            for (sel_res, ty, merged, new_val) in merged_vals {
                let (_, out_v) = b.phi(ty, &[(bb_latch, merged), (bb_upd, new_val)]);
                exit_repl.insert(sel_res, out_v);
            }
            b.jump(exit_bb);
        }
    }

    // Move latch counter/compare/branch from `bb` to `bb_latch`.
    if let Some(sid) = move_iv_step {
        move_inst_to_block_end(f, bb_latch, sid);
    }
    if let Some(cid) = move_cond {
        move_inst_to_block_end(f, bb_latch, cid);
    }
    if let Some(out_bb) = bb_out {
        let term_inst = f.insts[term_id.index()];
        let s = term_inst.ops_start as usize;
        if f.operand_pool[s + 1] == exit_bb.raw() {
            f.operand_pool[s + 1] = out_bb.raw();
        }
        if f.operand_pool[s + 2] == exit_bb.raw() {
            f.operand_pool[s + 2] = out_bb.raw();
        }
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

    // Retarget backedge Phis in `bb` and exit Phis in `exit_bb`.
    rename_phi_pred(f, bb, bb, bb_latch);
    rename_phi_pred(f, exit_bb, bb, bb_out.unwrap_or(bb_latch));
    if bb_out.is_some() {
        // Update `bb`'s own backedge Phis to `merged`, and all external uses to `out_v`.
        for iid in f.block_insts(bb).collect::<Vec<_>>() {
            if f.insts[iid.index()].op != Opcode::Phi {
                break;
            }
            for (&old_v, &new_v) in &back_repl {
                crate::passes::util::replace_use_in_inst(f, iid, old_v, new_v);
            }
        }
        batch_replace_uses(f, &exit_repl);
    } else {
        batch_replace_uses(f, &back_repl);
    }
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
    let arm = opt_cfg.target.target.arch == wz_target::Arch::AArch64;
    if !arm && opt_cfg.target.target.arch != wz_target::Arch::X86_64 {
        return false;
    }
    let mut changed = false;
    for lp in &loops.loops {
        if lp.blocks.len() == 1
            && lp.latches.as_slice() == [lp.header]
            && !f.blocks[lp.header.index()].cold
            && !f.blocks[lp.header.index()].region.is_valid()
            && tiers.tier(lp.header) == crate::Tier::Hot
            && (!arm || counted(f, lp).is_some())
            && transform_loop(f, lp.header, arm)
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
        check("x86_64-pc-windows-msvc");
        check("aarch64-apple-darwin");
    }

    fn check(triple: &str) {
        let target = TargetSpec::parse(triple).unwrap();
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
        // Verify optimal-floor early exit (`n <= 2`) was emitted in `bb_upd` (5 blocks total).
        assert_eq!(after.defined_func(fid).unwrap().blocks.len(), 6);
        for seed in [0i64, 1, 2, 3, 5, 7, 13, 42] {
            diff_check_module(&before, &after, fid, &[InterpValue::i64(seed)], InterpConfig::default())
                .unwrap();
        }
    }
}
