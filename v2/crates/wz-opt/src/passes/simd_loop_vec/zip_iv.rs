//! Bottom-tested word maps with synchronized counters and a common source offset.
//! Keep the scalar recurrence intact, including its behavior on a zero bound.

use super::*;

pub(super) struct Plan {
    offset: Option<ValueId>,
    // Header PHI and its value on the backedge, including the controlling IV.
    counters: Vec<(InstId, ValueId)>,
    direct_uses: Vec<(InstId, ValueId)>,
}

fn pair(func: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = &func.insts[meta.def as usize];
    if inst.op != op {
        return None;
    }
    let &[a, b] = func.inst_raw_operands(inst) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

pub(super) fn analyze(
    func: &Function,
    cfg: &CfgInfo,
    base: &CountedLoopBase,
) -> Option<(ElemMapPlan, Plan)> {
    if base.top_tested
        || !base.reloaded_invariants.is_empty()
        || const_int_of(func, base.iv_start) != Some((0, 64))
    {
        return None;
    }

    let mut counters = Vec::new();
    for id in func.block_insts(base.hdr) {
        let phi = &func.insts[id.index()];
        if phi.op != Opcode::Phi {
            break;
        }
        if counters.len() >= 4 || func.value_type(phi.result) != Some(TypeId::I64) {
            return None;
        }
        let edges = func.phi_incomings(phi);
        let &(_, init) = edges.iter().find(|&&(pred, _)| pred == base.ph)?;
        let &(_, next) = edges.iter().find(|&&(pred, _)| pred == base.latch)?;
        if edges.len() != 2
            || const_int_of(func, init) != Some((0, 64))
            || !is_step_one_of(func, next, phi.result)
        {
            return None;
        }
        counters.push((id, next));
    }

    // Leave ordinary and stencil maps alone unless a step escapes. Check
    // just the exit before building the DAG or scanning the whole function.
    let is_next = |v| counters.iter().any(|&(_, next)| v == next);
    if !func.block_insts(base.exit_bb).any(|id| {
        let mut live = false;
        for_each_inst_value_use(func, &func.insts[id.index()], |v| live |= is_next(v));
        live
    }) {
        return None;
    }

    let is_iv = |v| counters.iter().any(|&(id, _)| func.insts[id.index()].result == v);
    let defs = block_def_map(func, &base.chain);
    let mut dag = LaneDagBuilder::new_for_arch(TypeId::I64, Arch::AArch64, false, Vec::new());
    let mut store = None;
    let mut align = 8u32;
    let mut offset = None;
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            match inst.op {
                Opcode::Phi | Opcode::ConstInt | Opcode::ConstZero | Opcode::PtrOffset
                | Opcode::Add | Opcode::Sub | Opcode::Shl | Opcode::And | Opcode::Or
                | Opcode::Xor | Opcode::ICmp | Opcode::Jump => {}
                Opcode::Branch if bb == base.latch => {}
                Opcode::Load if store.is_none() => {
                    let &[ptr, al] = func.inst_raw_operands(inst) else {
                        return None;
                    };
                    let (_, bytes) = pair(func, ValueId::new(ptr), Opcode::PtrOffset)?;
                    let (idx, _) = pair(func, bytes, Opcode::Shl)?;
                    if func.value_type(idx) != Some(TypeId::I64) {
                        return None;
                    }
                    let off = if is_iv(idx) {
                        None
                    } else {
                        let (a, b) = pair(func, idx, Opcode::Add)?;
                        let k = if is_iv(a) {
                            b
                        } else if is_iv(b) {
                            a
                        } else {
                            return None;
                        };
                        if !is_loop_invariant(k, &defs) {
                            return None;
                        }
                        Some(k)
                    };
                    if !dag.bases.is_empty() && off != offset {
                        return None;
                    }
                    offset = off;
                    align = align.min(al);
                    // Cache each load under its own index. The existing load matcher
                    // checks volatility, base invariance and the exact byte scale.
                    dag.build(func, inst.result, idx, &defs, 0)?;
                    if dag.bases.len() > 8 {
                        return None;
                    }
                }
                Opcode::Store if store.is_none() && !inst.flags.contains(InstFlags::VOLATILE) => {
                    let &[ptr, val, al] = func.inst_raw_operands(inst) else {
                        return None;
                    };
                    let dst = counters.iter().find_map(|&(id, _)| {
                        let iv = func.insts[id.index()].result;
                        match_indexed_ptr(func, ValueId::new(ptr), iv, 8, &defs)
                    })?;
                    align = align.min(al);
                    store = Some((dst, ValueId::new(val)));
                }
                _ => return None,
            }
        }
    }
    let (dst_base, val) = store?;
    if dag.bases.is_empty() {
        return None;
    }
    let root_node = dag.build(func, val, base.iv_phi, &defs, 0)?;

    // A direct live-out needs a dedicated exit. With a shared exit we can
    // extend existing PHIs, but only the latch edge can carry a loop value.
    let mut direct_uses = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if base.chain.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if bb == base.exit_bb && inst.op == Opcode::Phi {
                for (pred, v) in func.phi_incomings(inst) {
                    if defs.contains_key(&v) && (pred != base.latch || !is_next(v)) {
                        return None;
                    }
                }
                continue;
            }
            let mut bad = false;
            for_each_inst_value_use(func, inst, |v| {
                if defs.contains_key(&v) {
                    if bb == base.exit_bb && cfg.preds(bb).len() == 1 && is_next(v) {
                        direct_uses.push((iid, v));
                    } else {
                        bad = true;
                    }
                }
            });
            if bad {
                return None;
            }
        }
    }
    let map = ElemMapPlan {
        base: base.clone(),
        elem_bytes: 8,
        lane_ty: LaneType::I64,
        dst_base,
        store_align: align,
        extra_dsts: Vec::new(),
        bases: dag.bases,
        desc_streams: Vec::new(),
        nodes: dag.nodes,
        root_node,
        alias_check_bases: Vec::new(), // Filled after adjusting the sources.
        prevec_entry_bb: None,
        prevec_blocks: Vec::new(),
    };
    Some((map, Plan { offset, counters, direct_uses }))
}

impl Plan {
    pub(super) fn adjust_sources(
        &self,
        func: &mut Function,
        p: &mut ElemMapPlan,
        bb: BlockId,
        mut ok: ValueId,
    ) -> ValueId {
        if let Some(off) = self.offset {
            // All read bases below get range guards. Those guards already
            // prove n <= MAX >> 3 (iv_start == 0), so MAX/8 - n cannot
            // underflow on the vector path. The guard itself uses wrapping ops.
            let max = append_const_int(func, bb, TypeId::I64, u128::from(u64::MAX >> 3));
            let room = append_val_inst(
                func, bb, Opcode::Sub, InstFlags::NONE, TypeId::I64,
                &[max.raw(), p.base.iv_end.raw()], 0,
            );
            let fits = append_val_inst(
                func, bb, Opcode::ICmp, InstFlags::NONE, TypeId::I1,
                &[off.raw(), room.raw()], ICmpPred::Ule as u16,
            );
            ok = append_val_inst(
                func, bb, Opcode::And, InstFlags::NONE, TypeId::I1,
                &[ok.raw(), fits.raw()], 0,
            );
            let shift = append_const_int(func, bb, TypeId::I64, 3);
            let bytes = append_val_inst(
                func, bb, Opcode::Shl, InstFlags::NONE, TypeId::I64,
                &[off.raw(), shift.raw()], 0,
            );
            for src in &mut p.bases {
                *src = append_val_inst(
                    func, bb, Opcode::PtrOffset, InstFlags::NONE, TypeId::PTR,
                    &[src.raw(), bytes.raw()], 0,
                );
            }
        }
        // Even a source equal to the original destination may now be shifted.
        p.alias_check_bases.clone_from(&p.bases);
        ok
    }
}

pub(super) fn finish_map(
    func: &mut Function,
    base: &CountedLoopBase,
    zip: Option<&Plan>,
    tail_bridge: BlockId,
    vec_done: BlockId,
    done_iv: ValueId,
) {
    add_phi_incoming(func, base.iv_phi_id, tail_bridge, done_iv);
    let pred = if base.top_tested { base.hdr } else { base.latch };
    let phis: Vec<_> = func
        .block_insts(base.exit_bb)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        .collect();
    for id in phis {
        let edges = func.phi_incomings(&func.insts[id.index()]);
        if let Some(&(_, v)) = edges.iter().find(|&&(bb, _)| bb == pred) {
            let counted = zip.is_some_and(|z| z.counters.iter().any(|&(_, next)| next == v));
            add_phi_incoming(func, id, vec_done, if counted { done_iv } else { v });
        }
    }

    let Some(zip) = zip else { return };
    for &(id, _) in &zip.counters {
        if id != base.iv_phi_id {
            add_phi_incoming(func, id, tail_bridge, done_iv);
        }
    }
    // All counters start at zero and advance once per iteration. On a
    // scalar exit use the actual step result, even for an unguarded do-while.
    if let Some(&(_, scalar)) = zip.direct_uses.first() {
        let (_, merged) = insert_phi_at_top(
            func,
            base.exit_bb,
            TypeId::I64,
            &[(pred, scalar), (vec_done, done_iv)],
        );
        for &(iid, v) in &zip.direct_uses {
            replace_use_in_inst(func, iid, v, merged);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::OptPipeline;
    use wz_ir::{
        CallingConv, FuncId, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        Pointer, verify_module,
    };
    use wz_target::OptLevel;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Exit {
        Direct,
        Shared,
        Unguarded,
    }

    fn kernel(exit: Exit, step: u128) -> (Module, Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function(
            "combine",
            vec![
                TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64,
            ],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(id);
            let a = fb.param(0);
            let b = fb.param(1);
            let dst = fb.param(2);
            let length = fb.param(3);
            let n = fb.param(4);
            let off = fb.param(5);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let write = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_int(TypeId::I64, 0);
            let init = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let inc = fb.const_int(TypeId::I64, step);
            let three = fb.const_int(TypeId::I64, 3);
            if exit == Exit::Unguarded {
                fb.jump(hdr);
            } else {
                let empty = fb.icmp(ICmpPred::Eq, n, zero);
                fb.branch(empty, if exit == Exit::Shared { write } else { done }, hdr);
            }

            fb.switch_to_block(hdr);
            let (out_id, out) = fb.phi(TypeId::I64, &[(ph, init)]);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, iv, one);
            let (l, r) = if exit == Exit::Shared { (off, iv) } else { (iv, off) };
            let idx = fb.binop(Opcode::Add, InstFlags::NONE, l, r);
            let bytes = fb.binop(Opcode::Shl, InstFlags::NONE, idx, three);
            let pa = fb.ptr_offset(a, bytes);
            let x = fb.load(pa, TypeId::I64, 8);
            let pb = fb.ptr_offset(b, bytes);
            let y = fb.load(pb, TypeId::I64, 8);
            let bits = fb.binop(Opcode::And, InstFlags::NONE, x, y);
            let pos = fb.binop(Opcode::Shl, InstFlags::NONE, out, three);
            let pd = fb.ptr_offset(dst, pos);
            fb.store(pd, bits, 8);
            let out_next = fb.binop(Opcode::Add, InstFlags::NONE, out, inc);
            let stop = fb.icmp(ICmpPred::Uge, next, n);
            fb.branch(stop, write, hdr);
            fb.add_phi_incoming(iv_id, hdr, next);
            fb.add_phi_incoming(out_id, hdr, out_next);

            fb.switch_to_block(write);
            let count = if exit == Exit::Shared {
                fb.phi(TypeId::I64, &[(ph, zero), (hdr, out_next)]).1
            } else {
                out_next
            };
            fb.store(length, count, 8);
            fb.jump(done);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        OptPipeline::run_single_function_pass(
            &SimdLoopVecPass,
            &mut after,
            id,
            &cfg,
            &mut FunctionAnalysisCache::new(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        (before, after, id)
    }

    fn vector_and(m: &Module, id: FuncId) -> bool {
        let f = &m.functions[id.index()];
        f.insts.iter().any(|i| {
            i.op == Opcode::And && f.value_type(i.result) == Some(TypeId::V128_I64)
        })
    }

    fn run(m: &Module, id: FuncId, n: u64, off: u64, dst: i64) -> (Vec<u8>, u64) {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        // The first word stores the length. Leave a spare word before each
        // input so that an index wrapping to byte displacement -8 is valid.
        let bytes: Vec<_> = (0..192u64)
            .flat_map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes())
            .collect();
        let mem = vm.memory_mut().alloc_external(&bytes, 8, true);
        let ptr = |offset| InterpValue::Ptr(Pointer { offset, ..mem });
        let args = [
            ptr(16), ptr(528), ptr(dst), ptr(0),
            InterpValue::int(u128::from(n), 64),
            InterpValue::int(u128::from(off), 64),
        ];
        let outcome = vm.run(id, &args).unwrap();
        assert_eq!(outcome.status, InterpStatus::Returned(vec![]));
        let result = vm.memory().read_alloc_bytes(mem.alloc.unwrap()).unwrap();
        (result.to_vec(), outcome.steps_executed)
    }

    #[test]
    fn zip_words_matches_interpreter() {
        for exit in [Exit::Direct, Exit::Shared] {
            let (before, after, id) = kernel(exit, 1);
            assert!(vector_and(&after, id));
            for n in [0, 1, 2, 7, 8, 9, 15, 16, 17, 33] {
                for off in [0, 3] {
                    // Forward overlap with either adjusted source is loop-carried.
                    // At n=2, off=3 the raw ranges would wrongly look disjoint.
                    let shift = off as i64 * 8;
                    for dst in [1040, 16 + shift, 24 + shift, 536 + shift] {
                        let (expected, scalar_steps) = run(&before, id, n, off, dst);
                        let (actual, steps) = run(&after, id, n, off, dst);
                        assert_eq!(actual, expected, "n={n}, off={off}, dst={dst}");
                        assert_eq!(&actual[..8], &n.to_le_bytes());
                        if n == 33 && dst == 1040 {
                            assert!(steps < scalar_steps, "fast path must execute");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wrapping_indices_and_zero_bound_preserve_scalar_results() {
        let (before, after, id) = kernel(Exit::Unguarded, 1);
        assert!(vector_and(&after, id));
        for off in [u64::MAX, (1 << 61) - 1, 1 << 61] {
            for n in [0, 33] {
                let (expected, scalar_steps) = run(&before, id, n, off, 1040);
                let (actual, steps) = run(&after, id, n, off, 1040);
                assert_eq!(actual, expected);
                assert_eq!(&actual[..8], &n.max(1).to_le_bytes());
                assert!(steps > scalar_steps, "overflow must use the scalar loop");
            }
        }
    }

    #[test]
    fn differing_steps_are_not_interchangeable() {
        let (before, after, id) = kernel(Exit::Direct, 2);
        assert!(!vector_and(&after, id));
        assert_eq!(run(&before, id, 17, 3, 1040).0, run(&after, id, 17, 3, 1040).0);
    }
}
