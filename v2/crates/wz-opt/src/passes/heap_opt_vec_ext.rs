//! Extended soundness helpers for [`super::hoist_loop_vec_scratch`] (Gates V1–V3).
use super::super::*;
use super::{VecLoopExits, can_reach_block, can_reach_loop_or_any_exit};

/// Gate V1: returns `true` when direct callee `cid` is proven `nounwind`, even if `!willreturn`.
pub(super) fn is_proven_nounwind_direct_call(
    module: &Module,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cid: FuncId,
) -> bool {
    if classify_callee_allocator(module, cid).is_some() {
        return true;
    }
    let interposable = |l| matches!(l, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common);
    let eff_nw = effects.and_then(|m| m.get(&cid)).is_some_and(|s| s.nounwind);
    if let Some(f) = module.defined_func(cid) {
        return !interposable(f.meta.linkage) && eff_nw;
    }
    let Some(ext) = module.extern_func(cid) else {
        return false;
    };
    if interposable(ext.linkage) {
        return false;
    }
    if eff_nw
        || crate::analysis::alias_scope::with_scoped_extern_effects(|o| {
            o.and_then(|m| m.get(ext.name.as_str()))
                .is_some_and(|s| s.nounwind)
        })
    {
        return true;
    }
    if ext.sig.variadic {
        return false;
    }
    if crate::analysis::classify_allocator_symbol(ext.name.as_str()).is_some() {
        return true;
    }
    let canon = ext.name.as_str().strip_prefix('_').unwrap_or(ext.name.as_str());
    matches!(
        canon,
        "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "bcmp"
            | "memchr"
            | "memrchr"
            | "strlen"
            | "strnlen"
            | "strcmp"
            | "strncmp"
            | "bzero"
            | "_bzero"
            | "platform_memmove"
            | "_platform_memmove"
            | "platform_memset"
            | "_platform_memset"
            | "platform_bzero"
            | "_platform_bzero"
            | "platform_memcmp"
            | "_platform_memcmp"
    )
}

/// Gate V2: accepts `oom_bb` diverging via `Unreachable`/`Trap` or an `Invoke` (`handle_alloc_error`)
/// whose normal target diverges cleanly and unwind target is an outside-loop EH cleanup pad.
pub(super) fn match_oom_diverging_block(
    func: &Function,
    cfg_info: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    exits: &VecLoopExits,
    mut bb: BlockId,
) -> Option<Option<BlockId>> {
    let is_pure = |i: InstId| {
        let inst = &func.insts[i.index()];
        matches!(
            inst.op,
            Opcode::Phi
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
        ) || classify_inst_effect(func, inst, None) == EffectKind::Pure
    };
    if !bb.is_valid() || loop_blocks.contains(&bb) {
        return None;
    }
    for _ in 0..2 {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Jump {
            break;
        }
        if !func.block_insts(bb).all(|i| i == last || is_pure(i)) {
            return None;
        }
        let next = BlockId::new(*func.inst_raw_operands(&func.insts[last.index()]).first()?);
        if !next.is_valid() || next == bb || loop_blocks.contains(&next) {
            return None;
        }
        bb = next;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Unreachable | Opcode::Trap => Some(None),
        Opcode::Invoke => {
            let ops = func.inst_raw_operands(&term);
            if ops.len() < 2 {
                return None;
            }
            let (norm_bb, unw_bb) = (BlockId::new(ops[0]), BlockId::new(ops[1]));
            if !norm_bb.is_valid()
                || !unw_bb.is_valid()
                || norm_bb == unw_bb
                || loop_blocks.contains(&norm_bb)
                || loop_blocks.contains(&unw_bb)
            {
                return None;
            }
            let nlast = func.blocks[norm_bb.index()].last_inst;
            if !nlast.is_valid()
                || !matches!(
                    func.insts[nlast.index()].op,
                    Opcode::Unreachable | Opcode::Trap
                )
                || !func.block_insts(norm_bb).all(|i| i == nlast || is_pure(i))
                || find_cleanup_landingpad_inst(func, unw_bb).is_none()
                || can_reach_loop_or_any_exit(cfg_info, unw_bb, loop_blocks, exits)
            {
                return None;
            }
            Some(Some(unw_bb))
        }
        _ => None,
    }
}

/// Gate V3: outside-loop inlined dealloc blocks and verified `cap != 0` guard edges.
#[derive(Default)]
pub(super) struct OutsideDeallocGuardInfo {
    dealloc_bbs: Vec<BlockId>,
    guard_edges: FxHashSet<(BlockId, BlockId)>,
}

fn phi_merges(
    func: &Function,
    inst: &Inst,
    set: &FxHashSet<ValueId>,
    ok: impl Fn(ValueId) -> bool,
) -> bool {
    let mut any = false;
    for (_, inc) in func.phi_incomings(inst) {
        if set.contains(&inc) {
            any = true;
        } else if !ok(inc) {
            return false;
        }
    }
    any
}

/// Gate V3: collects outside `Shl(cap, shift)` / `Mul(cap, 1 << shift)` bytes and simple `Phi` merges.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_outside_derived_vals(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    live_insts: &[InstId],
    elem_shift: u64,
    cap_set: &mut FxHashSet<ValueId>,
    ptr_set: &mut FxHashSet<ValueId>,
) -> FxHashSet<ValueId> {
    let elem_size = (elem_shift <= 6).then(|| 1u128 << elem_shift);
    let (mut byte_vals, mut changed) = (FxHashSet::default(), true);
    let is_zero = |v| const_int_of(func, v).map(|(x, _)| x) == Some(0);
    while changed {
        changed = false;
        for &iid in live_insts {
            let (inst, bb) = (func.insts[iid.index()], func.inst_links[iid.index()].block);
            if inst.result.is_invalid()
                || loop_blocks.contains(&bb)
                || can_reach_block(cfg_info, bb, lp.header)
            {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi => {
                    if !cap_set.contains(&inst.result) && phi_merges(func, &inst, cap_set, is_zero)
                    {
                        changed |= cap_set.insert(inst.result);
                    } else if !ptr_set.contains(&inst.result)
                        && phi_merges(func, &inst, ptr_set, |v| {
                            is_const_dangling_or_null_ptr(func, v)
                        })
                    {
                        changed |= ptr_set.insert(inst.result);
                    } else if !byte_vals.contains(&inst.result)
                        && phi_merges(func, &inst, &byte_vals, is_zero)
                    {
                        changed |= byte_vals.insert(inst.result);
                    }
                }
                Opcode::Shl
                    if ops.len() >= 2
                        && !byte_vals.contains(&inst.result)
                        && cap_set.contains(&ValueId::new(ops[0]))
                        && const_int_of(func, ValueId::new(ops[1])).map(|(v, _)| v)
                            == Some(u128::from(elem_shift)) =>
                {
                    changed |= byte_vals.insert(inst.result);
                }
                Opcode::Mul if ops.len() >= 2 && !byte_vals.contains(&inst.result) => {
                    if let Some(es) = elem_size {
                        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                        if (cap_set.contains(&a)
                            && const_int_of(func, b).map(|(v, _)| v) == Some(es))
                            || (cap_set.contains(&b)
                                && const_int_of(func, a).map(|(v, _)| v) == Some(es))
                        {
                            changed |= byte_vals.insert(inst.result);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    byte_vals
}

/// Classifies an `ICmp` against `0`: `Some(true)` if true means `!= 0`, `Some(false)` if `== 0`.
pub(super) fn classify_zero_cmp(func: &Function, inst: &Inst) -> Option<bool> {
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let lz = const_int_of(func, ValueId::new(ops[0])).map(|(v, _)| v) == Some(0);
    let rz = const_int_of(func, ValueId::new(ops[1])).map(|(v, _)| v) == Some(0);
    if lz == rz {
        return None;
    }
    match (pred, lz, rz) {
        (ICmpPred::Ne, _, _) | (ICmpPred::Ugt, false, true) | (ICmpPred::Ult, true, false) => {
            Some(true)
        }
        (ICmpPred::Eq, _, _) | (ICmpPred::Ule, false, true) | (ICmpPred::Uge, true, false) => {
            Some(false)
        }
        _ => None,
    }
}

/// Gate V3: verifies outside zero-checks only feed branches, records `cap != 0` guard edges,
/// populates `outside_drop_bbs`, and ensures normal exits cannot reach unguarded deallocs.
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_outside_dealloc_guards(
    func: &Function,
    cfg_info: &CfgInfo,
    live_insts: &[InstId],
    loop_blocks: &FxHashSet<BlockId>,
    exits: &VecLoopExits,
    zero_cmps: &FxHashMap<ValueId, bool>,
    dealloc_bbs: Vec<BlockId>,
    outside_drop_bbs: &mut FxHashSet<BlockId>,
    guard_info: &mut OutsideDeallocGuardInfo,
) -> bool {
    let mut guard_edges: FxHashSet<(BlockId, BlockId)> = FxHashSet::default();
    if !zero_cmps.is_empty() {
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst_uses_any(func, &inst, |u| zero_cmps.contains_key(&u)) {
                continue;
            }
            let (bb, ops) = (func.inst_links[iid.index()].block, func.inst_raw_operands(&inst));
            if loop_blocks.contains(&bb) || inst.op != Opcode::Branch || ops.len() < 3 {
                return false;
            }
            let Some(&true_nz) = zero_cmps.get(&ValueId::new(ops[0])) else {
                return false;
            };
            let (t_bb, e_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
            if t_bb != e_bb {
                let nz_bb = if true_nz { t_bb } else { e_bb };
                guard_edges.insert((bb, nz_bb));
                if dealloc_bbs.iter().any(|&dbb| can_reach_block(cfg_info, nz_bb, dbb)) {
                    outside_drop_bbs.insert(bb);
                }
            }
        }
    }
    for &dbb in &dealloc_bbs {
        outside_drop_bbs.insert(dbb);
    }
    *guard_info = OutsideDeallocGuardInfo { dealloc_bbs, guard_edges };
    let normal_exits: &[BlockId] = match exits {
        VecLoopExits::DedicatedNoPhi(ex) => std::slice::from_ref(ex),
        VecLoopExits::SplitEdges { exit_blocks, .. } => exit_blocks.as_slice(),
    };
    outside_deallocs_guarded_from(cfg_info, guard_info, normal_exits)
}

/// Returns `true` if every block in `info.dealloc_bbs` is unreachable from `starts` in
/// `CFG \ info.guard_edges` (guaranteeing `cap = 0` writeback prevents double-free).
pub(super) fn outside_deallocs_guarded_from(
    cfg_info: &CfgInfo,
    info: &OutsideDeallocGuardInfo,
    starts: &[BlockId],
) -> bool {
    if info.dealloc_bbs.is_empty() || starts.is_empty() {
        return true;
    }
    let targets: FxHashSet<BlockId> = info.dealloc_bbs.iter().copied().collect();
    let (mut visited, mut work) = (FxHashSet::default(), starts.to_vec());
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if targets.contains(&cur) {
            return false;
        }
        for &s in cfg_info.succs(cur) {
            if !info.guard_edges.contains(&(cur, s)) && !visited.contains(&s) {
                work.push(s);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FuncId, ICmpPred, InstFlags, InterpConfig, InterpValue, Module, ModuleBuilder,
        Opcode, Signature, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::HeapOptPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn build_utf8_seq_module(guard_early: bool) -> (Module, FuncId, TargetSpec) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let oom_fn = mb.declare_extern(
            "_RNvNtCs0_5alloc5alloc18handle_alloc_error",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let grow_fn = mb.declare_function(
            "_RNvMs_NtCs0_5alloc7raw_vecNtB4_6RawVec8grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(grow_fn);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            b.ret(&[]);
            b.finish();
        }
        let next_fn = mb.declare_function(
            "utf8_seq_next",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(next_fn);
            let (out_p, seq) = (b.param(0), b.param(1));
            let [b0, b_pop, b_none] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let (c0, c1, c8, c16) = (
                b.const_int(TypeId::I64, 0),
                b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 8),
                b.const_int(TypeId::I64, 16),
            );
            let p16 = b.ptr_offset(seq, c16);
            let len = b.load(p16, TypeId::I64, 8);
            let has = b.icmp(ICmpPred::Ne, len, c0);
            b.branch(has, b_pop, b_none);
            b.switch_to_block(b_pop);
            let nlen = b.sub(len, c1);
            b.store(p16, nlen, 8);
            let p8 = b.ptr_offset(seq, c8);
            let buf = b.load(p8, TypeId::PTR, 8);
            let v = b.load(buf, TypeId::I64, 4);
            b.store(out_p, v, 8);
            b.ret(&[c1]);
            b.switch_to_block(b_none);
            let _ = b.call(grow_fn, &[seq], TypeId::VOID, None, None);
            b.ret(&[c0]);
            b.finish();
        }
        let nw_loop_fn = mb.declare_function(
            "nounwind_loop_step",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(nw_loop_fn);
            let x = b.param(0);
            let [b0, b_lp, b_ret] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let (c0, c1, c2) = (
                b.const_int(TypeId::I64, 0),
                b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 2),
            );
            b.jump(b_lp);
            b.switch_to_block(b_lp);
            let ((kp, k), (ap, a)) = (
                b.phi(TypeId::I64, &[(b0, c0)]),
                b.phi(TypeId::I64, &[(b0, x)]),
            );
            let (na, nk) = (b.add(a, c1), b.add(k, c1));
            b.add_phi_incoming(kp, b_lp, nk);
            b.add_phi_incoming(ap, b_lp, na);
            let more = b.icmp(ICmpPred::Ult, nk, c2);
            b.branch(more, b_lp, b_ret);
            b.switch_to_block(b_ret);
            b.ret(&[na]);
            b.finish();
        }
        let f_id = mb.declare_function(
            "c_unicode_class_like",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let (n, err_at) = (b.param(0), b.param(1));
            let (slot, out_slot) = (b.create_slot(24, 8), b.create_slot(8, 8));
            let [
                b_entry,
                b_hdr,
                b_oom,
                b_oom_u,
                b_eh,
                b_ok,
                b_fchk,
                b_free,
                b_latch,
                b_echk,
                b_efree,
                b_done,
            ] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b_entry);
            let (c0, c1, c3, c4, c8, c16) = (
                b.const_int(TypeId::I64, 0),
                b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 3),
                b.const_int(TypeId::I64, 4),
                b.const_int(TypeId::I64, 8),
                b.const_int(TypeId::I64, 16),
            );
            let nullp = b.const_zero(TypeId::PTR);
            let go = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(go, b_hdr, b_done);
            b.switch_to_block(b_hdr);
            let ((ip, iv), (ap, acc)) = (
                b.phi(TypeId::I64, &[(b_entry, c0)]),
                b.phi(TypeId::I64, &[(b_entry, c0)]),
            );
            let p = b.call(alloc_fn, &[c8, c4], TypeId::PTR, None, None).unwrap();
            let is_null = b.icmp(ICmpPred::Eq, p, nullp);
            b.branch(is_null, b_oom, b_ok);
            b.switch_to_block(b_oom);
            let _ = b.invoke(oom_fn, &[c8, c4], TypeId::VOID, b_oom_u, b_eh, None, None);
            b.switch_to_block(b_oom_u);
            b.unreachable();
            b.switch_to_block(b_eh);
            let (_, lp) =
                b.landingpad(TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(), pers, true, vec![]);
            let exn = b.extract_result(lp, 0);
            b.resume(exn);
            b.switch_to_block(b_ok);
            let s0 = b.addr_of_slot(slot);
            let (s8, s16, out_p, val) = (
                b.ptr_offset(s0, c8),
                b.ptr_offset(s0, c16),
                b.addr_of_slot(out_slot),
                b.add(iv, c1),
            );
            b.store(p, val, 4);
            b.store(s0, c1, 8);
            b.store(s8, p, 8);
            b.store(s16, c1, 8);
            let _ = b.call(next_fn, &[out_p, s0], TypeId::I64, None, None);
            let item = b.load(out_p, TypeId::I64, 8);
            let step = b.call(nw_loop_fn, &[item], TypeId::I64, None, None).unwrap();
            let (nacc, is_err) = (b.add(acc, step), b.icmp(ICmpPred::Eq, iv, err_at));
            b.branch(is_err, b_echk, b_fchk);
            b.switch_to_block(b_fchk);
            let cap = b.load(s0, TypeId::I64, 8);
            let nz = b.icmp(ICmpPred::Ne, cap, c0);
            b.branch(nz, b_free, b_latch);
            b.switch_to_block(b_free);
            let (fp, fb) = (
                b.load(s8, TypeId::PTR, 8),
                b.binop(Opcode::Shl, InstFlags::NONE, cap, c3),
            );
            let _ = b.call(dealloc_fn, &[fp, fb, c4], TypeId::VOID, None, None);
            b.jump(b_latch);
            b.switch_to_block(b_latch);
            let niv = b.add(iv, c1);
            b.add_phi_incoming(ip, b_latch, niv);
            b.add_phi_incoming(ap, b_latch, nacc);
            let more = b.icmp(ICmpPred::Ult, niv, n);
            b.branch(more, b_hdr, b_done);
            b.switch_to_block(b_echk);
            let ocap = b.load(s0, TypeId::I64, 8);
            if guard_early {
                let onz = b.icmp(ICmpPred::Ne, ocap, c0);
                b.branch(onz, b_efree, b_done);
            } else {
                b.jump(b_efree);
            }
            b.switch_to_block(b_efree);
            let (ofp, ofb) = (b.load(s8, TypeId::PTR, 8), b.mul(ocap, c8));
            let _ = b.call(dealloc_fn, &[ofp, ofb, c4], TypeId::VOID, None, None);
            b.jump(b_done);
            b.switch_to_block(b_done);
            let mut incs = vec![(b_entry, c0), (b_latch, nacc), (b_efree, nacc)];
            if guard_early {
                incs.push((b_echk, nacc));
            }
            let (_, res) = b.phi(TypeId::I64, &incs);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(f_id).unwrap().meta.personality = Some(pers);
        (m, f_id, target)
    }

    #[test]
    fn hoists_utf8_sequences_shape_across_v1_v2_v3_and_rejects_unguarded_dealloc() {
        let has_uge = |m: &Module, fid: FuncId| {
            let f = m.defined_func(fid).unwrap();
            (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                .any(|iid| {
                    let i = f.insts[iid.index()];
                    i.op == Opcode::ICmp && ICmpPred::from_u16(i.aux) == Some(ICmpPred::Uge)
                })
        };
        let run = |m: &mut Module, t: TargetSpec| {
            verify_module(m).unwrap();
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, t));
            pipe.add_function_pass(HeapOptPass);
            pipe.run_module(m, None).unwrap();
            verify_module(m).unwrap();
        };
        let (mut m, f_id, target) = build_utf8_seq_module(true);
        let before = m.clone();
        run(&mut m, target);
        assert!(has_uge(&m, f_id), "expected V1+V2+V3 gates to unlock FixedAlloc hoisting");
        for (n, err_at) in [(0i64, 99i64), (5, 99), (5, 0), (5, 2)] {
            crate::fuzz::diff_check_module(
                &before,
                &m,
                f_id,
                &[InterpValue::i64(n), InterpValue::i64(err_at)],
                InterpConfig::default(),
            )
            .unwrap();
        }
        let (mut bad, bad_id, target2) = build_utf8_seq_module(false);
        run(&mut bad, target2);
        assert!(!has_uge(&bad, bad_id), "unguarded outside inlined dealloc must reject hoist");
    }
}
