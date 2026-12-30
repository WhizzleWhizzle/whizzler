//! Sink header IV updates (`iv + step` / `iv - step`) onto a unique exiting
//! latch when `next` is only used by the latch compare and backedge phi, so
//! `iv` and `next` coalesce without a backedge copy or trampoline branch.
use super::*;
use crate::analysis::{DomTree, LoopForest};
use crate::passes::util::{const_int_of, insert_const_int_before, value_use_counts};
use wz_ir::InstLink;

fn is_non_eh(f: &Function, bb: BlockId) -> bool {
    first_non_phi_inst(f, bb).is_some_and(|id| {
        let op = f.insts[id.index()].op;
        !op.is_eh_pad() && op != Opcode::CatchSwitch
    })
}

fn is_invariant_step(f: &Function, dom: &DomTree, lp: &LoopInfo, step: ValueId) -> bool {
    let Some(m) = f.value_meta(step) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(bb) = f.inst_links.get(m.def as usize).map(|l| l.block) else {
        return false;
    };
    let op = f.insts[m.def as usize].op;
    bb.is_valid()
        && op != Opcode::Invoke
        && dom.dominates(bb, lp.header)
        && (op == Opcode::ConstInt || !lp.blocks.contains(&bb))
}

fn latch_cmp(f: &Function, loops: &LoopForest, lp: &LoopInfo) -> Option<(BlockId, InstId)> {
    let [latch] = *lp.latches.as_slice() else {
        return None;
    };
    let head = lp.header;
    if latch == head
        || loops.loop_of(latch) != Some(lp.id)
        || f.blocks[head.index()].cold
        || f.blocks[latch.index()].cold
        || lp.blocks.len() > 96
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || !is_non_eh(f, head)
        || !is_non_eh(f, latch)
    {
        return None;
    }
    let term = f.blocks[latch.index()].last_inst;
    if !term.is_valid() || f.insts[term.index()].op != Opcode::Branch {
        return None;
    }
    let &[cond, t_raw, e_raw] = f.inst_raw_operands(&f.insts[term.index()]) else {
        return None;
    };
    let (t_bb, e_bb) = (BlockId::new(t_raw), BlockId::new(e_raw));
    if t_bb == e_bb
        || (t_bb != head && e_bb != head)
        || lp.blocks.contains(if t_bb == head { &e_bb } else { &t_bb })
    {
        return None;
    }
    let cm = f.value_meta(ValueId::new(cond))?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_id = InstId::new(cm.def);
    (f.inst_links.get(cmp_id.index()).map(|l| l.block) == Some(latch)
        && f.insts[cmp_id.index()].op == Opcode::ICmp)
        .then_some((latch, cmp_id))
}

struct MovePlan {
    next_id: InstId,
    cmp_id: InstId,
    iv: ValueId,
    /// Header `Shl(next_val, shift_v)` feeding only `PtrOffset`s, rewritten to
    /// `Add(Shl(iv, shift_v), byte_disp)` so `next_id` can sink into `latch`.
    shl_rewrites: Vec<(InstId, ValueId, i32)>,
}

fn find_candidate(
    f: &Function,
    dom: &DomTree,
    loops: &LoopForest,
    lp: &LoopInfo,
    counts: &mut Option<Vec<u32>>,
    allow_scaled_disp_rewrite: bool,
) -> Option<MovePlan> {
    let (latch, cmp_id) = latch_cmp(f, loops, lp)?;
    let head = lp.header;
    let &[lhs_raw, rhs_raw] = f.inst_raw_operands(&f.insts[cmp_id.index()]) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(lhs_raw), ValueId::new(rhs_raw));
    for next_val in [lhs, rhs] {
        let Some(nm) = f.value_meta(next_val) else {
            continue;
        };
        let next_id = InstId::new(nm.def);
        if nm.flags.contains(ValueFlags::IS_PARAM)
            || f.inst_links.get(next_id.index()).map(|l| l.block) != Some(head)
        {
            continue;
        }
        let next_inst = f.insts[next_id.index()];
        if next_inst.flags != InstFlags::NONE
            || !matches!(next_inst.op, Opcode::Add | Opcode::Sub)
            || !matches!(
                f.value_type(next_val),
                Some(TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
            )
        {
            continue;
        }
        let &[a_raw, b_raw] = f.inst_raw_operands(&next_inst) else {
            continue;
        };
        let (a, b) = (ValueId::new(a_raw), ValueId::new(b_raw));
        let cands = [(a, b), (b, a)];
        let pairs = if next_inst.op == Opcode::Add {
            &cands[..]
        } else {
            &cands[..1]
        };
        let Some((iv, step_val)) = pairs.iter().copied().find(|&(iv, step)| {
            if iv == step || iv == lhs || iv == rhs {
                return false;
            }
            let Some(im) = f.value_meta(iv) else {
                return false;
            };
            let iv_id = InstId::new(im.def);
            if im.flags.contains(ValueFlags::IS_PARAM)
                || f.inst_links.get(iv_id.index()).map(|l| l.block) != Some(head)
                || f.insts[iv_id.index()].op != Opcode::Phi
            {
                return false;
            }
            let (mut from_latch, mut other_edge) = (false, false);
            f.for_each_phi_incoming(&f.insts[iv_id.index()], |pred, val| {
                if val == next_val {
                    if pred == latch {
                        from_latch = true;
                    } else {
                        other_edge = true;
                    }
                }
            });
            from_latch && !other_edge && is_invariant_step(f, dom, lp, step)
        }) else {
            continue;
        };
        let (mut cur, mut blocked) = (f.inst_links[cmp_id.index()].next, false);
        while cur.is_valid() && !blocked {
            let ci = &f.insts[cur.index()];
            blocked |= matches!(
                ci.op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
            );
            for_each_inst_value_use(f, ci, |v| blocked |= v == iv);
            cur = f.inst_links[cur.index()].next;
        }
        for id in f.block_insts(head) {
            let hi = f.insts[id.index()];
            if hi.op != Opcode::Phi || blocked {
                break;
            }
            f.for_each_phi_incoming(&hi, |pred, val| blocked |= pred == latch && val == iv);
        }
        if blocked {
            continue;
        }
        let uses = counts.get_or_insert_with(|| value_use_counts(f));
        let next_uses = uses.get(next_val.index()).copied().unwrap_or(0);
        let mut shl_rewrites: Vec<(InstId, ValueId, i32)> = Vec::new();
        if next_uses != 2 {
            if !(3..=8).contains(&next_uses) {
                continue;
            }
            let iv_id = InstId::new(f.value_meta(iv).unwrap().def);
            let signed_step = if f.value_type(next_val) == Some(TypeId::I64) {
                const_int_of(f, step_val).and_then(|(c, w)| {
                    if w != 64 {
                        return None;
                    }
                    let s = c as i64;
                    if next_inst.op == Opcode::Add {
                        Some(s)
                    } else {
                        s.checked_neg()
                    }
                })
            } else {
                None
            };
            let mut all_ok = true;
            // Collect insts in `latch` strictly before `cmp_id` to reject non-dominated latch uses.
            let mut before_cmp: FxHashSet<InstId> = FxHashSet::default();
            for lid in f.block_insts(latch) {
                if lid == cmp_id {
                    break;
                }
                before_cmp.insert(lid);
            }
            for bi in 0..f.blocks.len() {
                if !all_ok {
                    break;
                }
                let ubb = BlockId::from_usize(bi);
                for uid in f.block_insts(ubb) {
                    let ui = f.insts[uid.index()];
                    let mut hits = 0u32;
                    for_each_inst_value_use(f, &ui, |v| hits += u32::from(v == next_val));
                    if hits == 0 {
                        continue;
                    }
                    if uid == iv_id || uid == cmp_id {
                        continue;
                    }
                    if ui.op == Opcode::Phi {
                        let mut phi_ok = true;
                        f.for_each_phi_incoming(&ui, |pred, val| {
                            if val == next_val && !dom.dominates(latch, pred) {
                                phi_ok = false;
                            }
                        });
                        if !phi_ok {
                            all_ok = false;
                            break;
                        }
                        continue;
                    }
                    if ubb == latch {
                        if before_cmp.contains(&uid) {
                            all_ok = false;
                            break;
                        }
                        continue;
                    }
                    if dom.dominates(latch, ubb) {
                        continue;
                    }
                    if allow_scaled_disp_rewrite
                        && ubb == head
                        && ui.op == Opcode::Shl
                        && ui.flags == InstFlags::NONE
                        && hits == 1
                        && let Some(step_i64) = signed_step
                        && let &[sa, sb] = f.inst_raw_operands(&ui)
                        && ValueId::new(sa) == next_val
                        && let Some((sh, 64)) = const_int_of(f, ValueId::new(sb))
                        && (1..=3).contains(&sh)
                        && let Some(disp) = step_i64
                            .checked_shl(sh as u32)
                            .and_then(|d| i32::try_from(d).ok())
                    {
                        // Verify every use of `ui.result` is the offset of a same-block `PtrOffset`.
                        let shl_res = ui.result;
                        let mut ptr_only = true;
                        let mut seen_ptr_uses = 0u32;
                        for hid in f.block_insts(head) {
                            let hi = f.insts[hid.index()];
                            let mut sh_hits = 0u32;
                            for_each_inst_value_use(f, &hi, |v| {
                                sh_hits += u32::from(v == shl_res);
                            });
                            if sh_hits == 0 {
                                continue;
                            }
                            if hi.op != Opcode::PtrOffset
                                || sh_hits != 1
                                || f.inst_raw_operands(&hi).get(1) != Some(&shl_res.raw())
                            {
                                ptr_only = false;
                                break;
                            }
                            seen_ptr_uses += 1;
                        }
                        if ptr_only && uses.get(shl_res.index()).copied() == Some(seen_ptr_uses) {
                            shl_rewrites.push((uid, ValueId::new(sb), disp));
                            continue;
                        }
                    }
                    all_ok = false;
                    break;
                }
            }
            if !all_ok {
                continue;
            }
        }
        let (mut early, mut cur) = (1u32, f.blocks[head.index()].first_inst);
        while cur.is_valid() && cur != next_id {
            let ci = &f.insts[cur.index()];
            if ci.op != Opcode::Phi {
                for_each_inst_value_use(f, ci, |v| {
                    early = early.saturating_add(u32::from(v == iv))
                });
            }
            cur = f.inst_links[cur.index()].next;
        }
        if uses.get(iv.index()).copied().unwrap_or(0) <= early {
            continue;
        }
        return Some(MovePlan {
            next_id,
            cmp_id,
            iv,
            shl_rewrites,
        });
    }
    None
}

pub(super) fn move_inst_before(f: &mut Function, id: InstId, before: InstId) {
    f.unlink_inst(id);
    let (bb, prev) = (
        f.inst_links[before.index()].block,
        f.inst_links[before.index()].prev,
    );
    f.inst_links[id.index()] = InstLink {
        prev,
        next: before,
        block: bb,
    };
    f.inst_links[before.index()].prev = id;
    if prev.is_valid() {
        f.inst_links[prev.index()].next = id;
    } else {
        f.blocks[bb.index()].first_inst = id;
    }
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    allow_scaled_disp_rewrite: bool,
) -> bool {
    if !f.insts.iter().any(|i| i.op == Opcode::Phi) {
        return false;
    }
    let (_, _, loops) = analyses.cfg_dom_loops(f);
    if !loops
        .loops
        .iter()
        .any(|lp| latch_cmp(f, loops, lp).is_some())
    {
        return false;
    }
    let (_, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    let (mut counts, mut moves) = (None, Vec::new());
    for lp in &loops.loops {
        let [latch] = *lp.latches.as_slice() else {
            continue;
        };
        if tiers.tier(lp.header) == crate::Tier::Hot
            && tiers.tier(latch) == crate::Tier::Hot
            && let Some(plan) =
                find_candidate(f, dom, loops, lp, &mut counts, allow_scaled_disp_rewrite)
        {
            moves.push(plan);
        }
    }
    if moves.is_empty() {
        return false;
    }
    for plan in moves {
        for (shl_id, shift_v, disp) in plan.shl_rewrites {
            let new_shl = before(
                f,
                shl_id,
                Opcode::Shl,
                TypeId::I64,
                &[plan.iv.raw(), shift_v.raw()],
                0,
            );
            let c_disp = insert_const_int_before(f, shl_id, TypeId::I64, disp as i64 as u64 as u128);
            let ops = f.push_operands(&[new_shl.raw(), c_disp.raw()]);
            let inst = &mut f.insts[shl_id.index()];
            inst.op = Opcode::Add;
            inst.aux = 0;
            (inst.ops_start, inst.ops_len) = ops;
        }
        move_inst_before(f, plan.next_id, plan.cmp_id);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{
        CallingConv, InterpConfig, InterpValue, ModuleBuilder, RegionId, RegionKind, TargetSpec,
        verify_module,
    };
    use wz_target::OptLevel;

    #[test]
    fn sinks_header_iv_update_onto_latch_and_respects_guards() {
        let (target, i) = (
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
            TypeId::I64,
        );
        for (call, extra, cold, region, use_iv, expect) in [
            (false, false, false, false, true, true),
            (true, false, false, false, true, true),
            (false, true, false, false, true, false),
            (false, false, true, false, true, false),
            (false, false, false, true, true, false),
            (false, false, false, false, false, false),
        ] {
            let mut m = ModuleBuilder::new(target);
            let callee = m.declare_function("bump", vec![i, i], vec![i], CallingConv::C);
            let mut cb = m.build_function(callee);
            let cb0 = cb.create_block();
            cb.switch_to_block(cb0);
            let (p0, p1) = (cb.param(0), cb.param(1));
            let r = cb.add(p0, p1);
            cb.ret(&[r]);
            cb.finish();
            let id = m.declare_function("scan", vec![i, i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, hdr, body, skip, latch, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let ((n, seed), (z, one)) = (
                (b.param(0), b.param(1)),
                (b.const_int(i, 0), b.const_int(i, 1)),
            );
            b.jump(hdr);
            b.switch_to_block(hdr);
            let ((ji, j), (ai, acc)) = (b.phi(i, &[(pre, z)]), b.phi(i, &[(pre, seed)]));
            let (next, idx) = (b.add(j, one), if use_iv { j } else { seed });
            let cond = b.icmp(ICmpPred::Eq, idx, z);
            b.branch(cond, skip, body);
            b.switch_to_block(skip);
            b.jump(latch);
            b.switch_to_block(body);
            let arg = if extra { next } else { idx };
            let upd = if call {
                b.call(callee, &[acc, arg], i, None, None).unwrap()
            } else {
                b.add(acc, arg)
            };
            b.jump(latch);
            b.switch_to_block(latch);
            let (_, acc2) = b.phi(i, &[(skip, acc), (body, upd)]);
            let more = b.icmp(ICmpPred::Slt, next, n);
            b.add_phi_incoming(ji, latch, next);
            b.add_phi_incoming(ai, latch, acc2);
            b.branch(more, hdr, exit);
            b.switch_to_block(exit);
            b.ret(&[acc2]);
            if cold {
                b.set_block_cold(hdr, true);
            }
            if region {
                let r = b.create_region(RegionId::INVALID, RegionKind::Cold);
                b.set_block_region(body, r);
            }
            b.finish();
            let before = m.finish();
            verify_module(&before).unwrap();
            let (cfg, args) = (
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                [6, 3].map(InterpValue::i64),
            );
            let after = diff_check_pass(
                &before,
                &FpLoops,
                id,
                &args,
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            let (next_id, cmp_id) = (
                InstId::new(f.values[next.index()].def),
                InstId::new(f.values[more.index()].def),
            );
            assert_eq!(
                f.inst_links[next_id.index()].block,
                if expect { latch } else { hdr }
            );
            if expect {
                assert_eq!(f.inst_links[next_id.index()].next, cmp_id);
                let (mut again, mut cache) = (f.clone(), FunctionAnalysisCache::new());
                assert_eq!(
                    FpLoops
                        .run(&mut again, Some(&after), &cfg, &mut cache)
                        .unwrap(),
                    PreservedAnalyses::ALL
                );
            }
        }
    }

    #[test]
    fn sinks_insertion_sort_sub_with_scaled_load_and_exit_phi_on_x86() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let i = TypeId::I64;
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("ins_shift", vec![i, i], vec![i], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [entry, hdr, shift, done_zero, done_cmp, exit] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let start = b.param(0);
        let key = b.param(1);
        let c0 = b.const_int(i, 0);
        let c1 = b.const_int(i, 1);
        let c3 = b.const_int(i, 3);
        let slot = b.create_slot(16 * 8, 8);
        let base = b.addr_of_slot(slot);
        for k in 0..16u128 {
            let off = b.const_int(i, k * 8);
            let p = b.ptr_offset(base, off);
            let v = b.const_int(i, k * 10);
            b.store(p, v, 8);
        }
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (j_phi, j) = b.phi(i, &[(entry, start)]);
        let jm1 = b.binop(Opcode::Sub, InstFlags::NONE, j, c1);
        let sh_jm1 = b.binop(Opcode::Shl, InstFlags::NONE, jm1, c3);
        let ptr_jm1 = b.ptr_offset(base, sh_jm1);
        let val = b.load(ptr_jm1, i, 8);
        let gt = b.icmp(ICmpPred::Sgt, val, key);
        b.branch(gt, shift, done_cmp);

        b.switch_to_block(shift);
        let sh_j = b.binop(Opcode::Shl, InstFlags::NONE, j, c3);
        let ptr_j = b.ptr_offset(base, sh_j);
        b.store(ptr_j, val, 8);
        let more = b.icmp(ICmpPred::Sgt, jm1, c0);
        b.branch(more, hdr, done_zero);
        b.add_phi_incoming(j_phi, shift, jm1);

        b.switch_to_block(done_zero);
        b.jump(exit);

        b.switch_to_block(done_cmp);
        b.jump(exit);

        b.switch_to_block(exit);
        let (_, pos) = b.phi(i, &[(done_zero, jm1), (done_cmp, j)]);
        let sh_p = b.binop(Opcode::Shl, InstFlags::NONE, pos, c3);
        let ptr_p = b.ptr_offset(base, sh_p);
        b.store(ptr_p, key, 8);
        let r0 = b.load(base, i, 8);
        let res = b.add(pos, r0);
        b.ret(&[res]);
        b.finish();

        let before = m.finish();
        verify_module(&before).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            id,
            &[InterpValue::i64(8), InterpValue::i64(35)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(id).unwrap();
        let jm1_id = InstId::new(f.values[jm1.index()].def);
        assert_eq!(f.inst_links[jm1_id.index()].block, shift);
        for (s, k) in [(1, -5), (1, 100), (8, -5), (8, 35), (8, 999), (15, 0)] {
            diff_check_module(
                &before,
                &after,
                id,
                &[InterpValue::i64(s), InterpValue::i64(k)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
