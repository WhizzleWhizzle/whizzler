use super::*;

/// Late pass that lowers any remaining unvectorized 2-outcome `Switch` terminators
/// (including `i8` switches inside loops that `ByteReductionsPass` / `ScanUnrollPass`
/// did not vectorize) into a poison-free 64-bit bitmask test + `Branch`.
#[derive(Copy, Clone, Debug, Default)]
pub struct SwitchBitTestPass;

impl FunctionPass for SwitchBitTestPass {
    fn name(&self) -> &'static str {
        "switch-bit-test"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg_opt.level.is_optimized() || cfg_opt.level == OptLevel::MinSize {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut dirty_bw = FxHashSet::default();
        let old_blocks = func.blocks.len();
        let c1 = lower_switches_to_bit_tests(func, false, &mut None, &mut None, &mut dirty_bw);
        let c2 = crate::passes::cfg_empty_thread::try_lower_loop_byte_or_chain_two_step(func, &mut dirty_bw);
        if c1 || c2 {
            flush_dirty_branch_weights(func, &mut dirty_bw);
            if func.blocks.len() != old_blocks {
                func.recompute_cfg();
                Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
            } else {
                Ok(PreservedAnalyses::CFG_ONLY)
            }
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Late release-size pass that collapses groups of `>= 2` reachable non-entry cold
/// `Unreachable`/`Trap` blocks (1–2 direct calls such as `panic_call` or
/// `cleanup_call; panic_call`) when net-profitable, and factors repeated Itanium EH
/// `Resume` terminators into a shared cold `Phi + Resume` block while preserving
/// `LandingPad` placement and dominance.
///
/// Scheduled after `HeapOptPass`, `PrefixScanPass`, `ByteReductionsPass`, `ScanUnrollPass`,
/// and `LoopRotatePass` (immediately before `BisimulationIcfPass`) so loop/heap passes see
/// canonical direct `Call; Unreachable` cold arms without trampoline indirection.
#[derive(Copy, Clone, Debug, Default)]
pub struct MergeColdPanicsPass;

impl FunctionPass for MergeColdPanicsPass {
    fn name(&self) -> &'static str {
        "merge-cold-panics"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg_opt.level, OptLevel::None | OptLevel::Less) || func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut changed = if func.blocks.len() > 2 {
            merge_cold_panics_inner(func)
        } else {
            false
        };
        // Run subword unsigned range promotion AFTER all loop/SIMD vectorizers and GVN so
        // NEON byte vectorizers stay intact and CSE'd/duplicate digit subtractions fold cleanly.
        if crate::passes::cfg_simplify::subword_range::run_late(func) {
            changed = true;
        }
        Ok(if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        })
    }
}

fn merge_cold_panics_inner(func: &mut Function) -> bool {
        let mut trap_count = 0usize;
        let mut resume_count = 0usize;
        let mut jump_count = 0usize;
        let mut ret_count = 0usize;
        let mut has_switch = false;
        for bi in 1..func.blocks.len() {
            let last = func.blocks[bi].last_inst;
            if last.is_valid() {
                match func.insts[last.index()].op {
                    Opcode::Unreachable | Opcode::Trap => {
                        trap_count += 1;
                    }
                    Opcode::Resume => {
                        resume_count += 1;
                    }
                    Opcode::Jump if func.blocks[bi].region.is_invalid() => {
                        jump_count += 1;
                    }
                    Opcode::Return
                        if func.blocks[bi].region.is_invalid()
                            && func.inst_raw_operands(&func.insts[last.index()]).is_empty() =>
                    {
                        ret_count += 1;
                    }
                    Opcode::Switch => {
                        let aux = func.insts[last.index()].aux as usize;
                        if func.aux_switches.get(aux).is_some_and(|s| s.cases.len() >= 3) {
                            has_switch = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        // Also scan block 0 for Switch (switches can occur in entry block).
        if !has_switch && !func.blocks.is_empty() {
            let last0 = func.blocks[0].last_inst;
            if last0.is_valid() && func.insts[last0.index()].op == Opcode::Switch {
                let aux = func.insts[last0.index()].aux as usize;
                if func.aux_switches.get(aux).is_some_and(|s| s.cases.len() >= 3) {
                    has_switch = true;
                }
            }
        }
        let check_jump_calls = jump_count >= 2 || ret_count >= 2;
        if trap_count < 2 && resume_count < 2 && !check_jump_calls && !has_switch {
            return false;
        }

        let mut has_jump_call_pair = false;
        if check_jump_calls {
            let mut seen: Option<FxHashSet<(u32, u32)>> = None;
            let mut first_pair: Option<(u32, u32)> = None;
            for bi in 1..func.blocks.len() {
                if func.blocks[bi].region.is_valid() {
                    continue;
                }
                let last = func.blocks[bi].last_inst;
                if last.is_invalid() {
                    continue;
                }
                let tgt_raw = match func.insts[last.index()].op {
                    Opcode::Jump => {
                        let Some(&t) = func.inst_raw_operands(&func.insts[last.index()]).first() else {
                            continue;
                        };
                        if t == bi as u32 || t == 0 {
                            continue;
                        }
                        t
                    }
                    Opcode::Return if func.inst_raw_operands(&func.insts[last.index()]).is_empty() => {
                        u32::MAX
                    }
                    _ => continue,
                };
                let mut n_insts = 0usize;
                let mut first_callee = wz_ir::FuncId::INVALID;
                let mut has_store = false;
                let mut ok = true;
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = &func.insts[iid.index()];
                    if iid != last && inst.op == Opcode::LifetimeEnd {
                        continue;
                    }
                    n_insts += 1;
                    if n_insts > 24 {
                        ok = false;
                        break;
                    }
                    if iid == last {
                        break;
                    }
                    if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
                        ok = false;
                        break;
                    }
                    if inst.op == Opcode::Call && first_callee == wz_ir::FuncId::INVALID {
                        if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                            && cd.funclet.is_none()
                            && let CallTarget::Direct(fid) = cd.target
                        {
                            first_callee = fid;
                        } else {
                            ok = false;
                            break;
                        }
                    } else if matches!(inst.op, Opcode::Store | Opcode::Memset | Opcode::Memcpy) {
                        has_store = true;
                    }
                }
                let key_tag = if first_callee != wz_ir::FuncId::INVALID {
                    Some(first_callee.raw())
                } else if has_store && (3..=13).contains(&n_insts) {
                    Some(u32::MAX - 1)
                } else {
                    None
                };
                if ok && n_insts >= 2 && let Some(tag) = key_tag {
                    let key = (tgt_raw, tag);
                    if let Some(ref mut set) = seen {
                        if !set.insert(key) {
                            has_jump_call_pair = true;
                            break;
                        }
                    } else if let Some(prev) = first_pair {
                        if prev == key {
                            has_jump_call_pair = true;
                            break;
                        }
                        let mut set = FxHashSet::default();
                        set.insert(prev);
                        set.insert(key);
                        seen = Some(set);
                    } else {
                        first_pair = Some(key);
                    }
                }
            }
        }

        let mut has_parametric_pair = false;
        if trap_count >= 2 {
            let mut callee_seq_counts: FxHashMap<(u8, wz_ir::FuncId, wz_ir::FuncId), u32> =
                FxHashMap::default();
            for bi in 1..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let last = func.blocks[bi].last_inst;
                if last.is_invalid()
                    || !matches!(
                        func.insts[last.index()].op,
                        Opcode::Unreachable | Opcode::Trap
                    )
                {
                    continue;
                }
                let mut calls = [wz_ir::FuncId::INVALID; 2];
                let mut call_len = 0u8;
                let mut ok = true;
                for iid in func.block_insts(bb) {
                    if iid == last {
                        break;
                    }
                    let inst = &func.insts[iid.index()];
                    if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
                        ok = false;
                        break;
                    }
                    if inst.op == Opcode::Call {
                        if call_len >= 2 {
                            ok = false;
                            break;
                        }
                        if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                            && let CallTarget::Direct(callee) = cd.target
                            && cd.funclet.is_none()
                        {
                            calls[call_len as usize] = callee;
                            call_len += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && call_len > 0 {
                    let cnt = callee_seq_counts
                        .entry((call_len, calls[0], calls[1]))
                        .or_insert(0);
                    *cnt += 1;
                    if *cnt >= 2 {
                        has_parametric_pair = true;
                        break;
                    }
                }
            }
        }
        if !has_parametric_pair && resume_count < 2 && !has_jump_call_pair && !has_switch {
            return false;
        }

        let mut cfg = CfgInfo::compute(func);
        let mut seh_colors = compute_seh_funclet_colors(func, &cfg);
        let mut changed = false;
        if has_parametric_pair {
            let use_counts = value_use_counts(func);
            if merge_parametric_cold_panic_blocks(func, &cfg, &seh_colors, &use_counts) {
                changed = true;
            }
        }
        if has_jump_call_pair {
            if changed {
                cfg = CfgInfo::compute(func);
                seh_colors = compute_seh_funclet_colors(func, &cfg);
            }
            let use_counts = value_use_counts(func);
            if crate::passes::cfg_merge_cold_err::merge_cold_error_jump_blocks(
                func,
                &cfg,
                &seh_colors,
                &use_counts,
            ) {
                changed = true;
            }
        }
        if resume_count >= 2 {
            if changed {
                cfg = CfgInfo::compute(func);
                seh_colors = compute_seh_funclet_colors(func, &cfg);
            }
            if merge_shared_resume_blocks(func, &cfg, &seh_colors) {
                changed = true;
            }
        }
        if has_switch && crate::passes::cfg_simplify::dedup_one_param_switch_arms_late(func) {
            changed = true;
        }
        if changed {
            if super::prune_dead_blocks_and_eh_pads(func).is_none() {
                func.recompute_cfg();
            }
            true
        } else {
            false
        }
}

/// Lowers 2-outcome `Switch` terminators with `>= 3` cases spanning `<= 64` values
/// (e.g., byte character classes for JSON whitespace/escape/delimiters or regex tables)
/// into a single poison-free 64-bit bitmask test + `Branch`.
///
/// When `skip_loop_byte_switches` is true (during early `CfgSimplifyPass`), `i8`
/// switches inside natural loops are preserved in canonical `Switch` form so
/// `ByteReductionsPass` and `ScanUnrollPass` can vectorize them to NEON/SSE/AVX2;
/// `SwitchBitTestPass` lowers any remaining unvectorized loop byte switches afterward.
pub(super) fn lower_switches_to_bit_tests(
    func: &mut Function,
    skip_loop_byte_switches: bool,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let mut changed = false;
    let mut loop_blocks: Option<FxHashSet<BlockId>> = None;
    let num_blocks = func.blocks.len();

    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = func.insts[last.index()];
        if inst.op != Opcode::Switch {
            continue;
        }
        let raw_ops = func.inst_raw_operands(&inst);
        if raw_ops.len() < 2 {
            continue;
        }
        let scrut = ValueId::new(raw_ops[0]);
        let default_bb = BlockId::new(raw_ops[1]);
        let Some(scrut_ty) = func.value_type(scrut) else {
            continue;
        };
        let Some(bits) = scrut_ty.int_bits() else {
            continue;
        };
        if !(8..=64).contains(&bits) {
            continue;
        }
        let bb_in_loop = if bits == 8 {
            let in_loop = loop_blocks.get_or_insert_with(|| {
                let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
                let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                let loops = LoopForest::compute(func, cfg, dom);
                loops.loops.iter().flat_map(|lp| lp.blocks.iter().copied()).collect()
            });
            in_loop.contains(&bb)
        } else { false };
        if skip_loop_byte_switches && bb_in_loop {
            continue;
        }
        let Some(sw) = func.aux_switches.get(inst.aux as usize) else {
            continue;
        };

        // Collect all non-default cases and verify they all share one target block.
        let mut target_bb: Option<BlockId> = None;
        let mut vals: Vec<u64> = Vec::with_capacity(sw.cases.len());
        let mut uniform = true;
        let mask_w: u128 = if bits == 64 {
            u128::from(u64::MAX)
        } else {
            (1u128 << bits) - 1
        };
        for &(k, dest) in &sw.cases {
            if dest == default_bb {
                continue;
            }
            match target_bb {
                None => target_bb = Some(dest),
                Some(t) if t == dest => {}
                Some(_) => {
                    uniform = false;
                    break;
                }
            }
            vals.push((k & mask_w) as u64);
        }
        if !uniform {
            continue;
        }
        let Some(target_bb) = target_bb else {
            continue;
        };
        vals.sort_unstable();
        vals.dedup();
        if vals.len() < 3 {
            continue;
        }
        let min_v = vals[0];
        let max_v = vals[vals.len() - 1];
        if max_v - min_v >= 64 {
            continue;
        }
        // When every non-default case key fits in `0..64` (unsigned after masking to
        // `bits`), shift directly from 0 so no `Sub(x64, min_v)` instruction is emitted.
        // Negative signed keys become `>= 64` after masking to `bits` and keep `min_v`.
        let shift_base = if max_v < 64 { 0 } else { min_v };
        let span = max_v - shift_base + 1;
        let mut bitmask = 0u64;
        for &v in &vals { bitmask |= 1u64 << (v - shift_base); }
        let full_mask = u64::MAX >> (63 - max_v.min(63));
        if !skip_loop_byte_switches && bb_in_loop && bits == 8 && shift_base == 0 && max_v < 64 && vals.len() <= 8 && bitmask != full_mask {
            crate::passes::cfg_empty_thread::emit_loop_byte_switch_two_step(func, bb, last, scrut, max_v, bitmask, target_bb, default_bb, dirty_bw);
            changed = true;
            continue;
        }

        // Emit poison-free bitmask test before `last`.
        let x64 = if bits < 64 {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[scrut.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::ZExt,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        } else {
            scrut
        };

        let shifted = if shift_base == 0 {
            x64
        } else {
            let k_min =
                insert_const_int_before(func, last, wz_ir::TypeId::I64, u128::from(shift_base));
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[x64.raw(), k_min.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::Sub,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        };

        let k_span = insert_const_int_before(func, last, wz_ir::TypeId::I64, u128::from(span));
        let in_rng = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[shifted.raw(), k_span.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::ICmp,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: ICmpPred::Ult as u16,
                },
            );
            v
        };

        let k_zero = insert_const_int_before(func, last, wz_ir::TypeId::I64, 0);
        let safe_sh = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) =
                func.push_operands(&[in_rng.raw(), shifted.raw(), k_zero.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        };

        let k_mask = insert_const_int_before(func, last, wz_ir::TypeId::I64, u128::from(bitmask));
        let shr = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[k_mask.raw(), safe_sh.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::LShr,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        };

        let k_one = insert_const_int_before(func, last, wz_ir::TypeId::I64, 1);
        let bit = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[shr.raw(), k_one.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::And,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        };

        let bit_set = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[bit.raw(), k_zero.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::ICmp,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: ICmpPred::Ne as u16,
                },
            );
            v
        };

        let cond = {
            let next_id = func.insts.len() as u32;
            let v = func.alloc_value(next_id, wz_ir::TypeId::I1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[in_rng.raw(), bit_set.raw()]);
            func.insert_inst_before(
                last,
                Inst {
                    op: Opcode::And,
                    flags: InstFlags::NONE,
                    result: v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            v
        };

        let (ops_start, ops_len) =
            func.push_operands(&[cond.raw(), target_bb.raw(), default_bb.raw()]);
        func.insts[last.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        dirty_bw.insert(bb);
        changed = true;
    }

    changed
}

/// Find exits where bypassing the header would skip a live definition.
/// Trace uses backwards once for all arms, stopping at the defining header.
/// A phi uses its input on the incoming edge, so a header-to-exit phi is
/// still eligible for the explicit edge repair below.
fn live_header_values(
    func: &Function,
    cfg: &CfgInfo,
    hdr: BlockId,
    uses: &mut LazyValUses,
) -> FxHashSet<BlockId> {
    let mut pending = Vec::new();
    for iid in func.block_insts(hdr) {
        let value = func.insts[iid.index()].result;
        if value.is_invalid() {
            continue;
        }
        for &(bb, user) in &uses.get_or_build(func)[value.index()] {
            let inst = &func.insts[user.index()];
            if inst.op == Opcode::Phi {
                func.for_each_phi_incoming(inst, |pred, input| {
                    if input == value {
                        pending.push(pred);
                    }
                });
            } else {
                pending.push(bb);
            }
        }
    }
    let mut live = FxHashSet::default();
    while let Some(bb) = pending.pop() {
        if bb != hdr && live.insert(bb) {
            pending.extend_from_slice(cfg.preds(bb));
        }
    }
    live
}

/// Peels sparse (`1..=2` case) loop-invariant exit arms from an `Opcode::Switch` in a loop
/// header into the loop's single preheader `P`, executing the invariant exit check once before
/// the loop instead of on every iteration.
pub(super) fn unswitch_sparse_loop_invariant_exits(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    if func.blocks.len() < 4 || func.aux_switches.len() >= u16::MAX as usize {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    if !crate::pipeline::cfg_has_rpo_back_edge(cfg) {
        return false;
    }
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let loops = LoopForest::compute(func, cfg, dom);
    if loops.loops.is_empty() {
        return false;
    }

    let val_dominates_bb = |v: ValueId, target_bb: BlockId| -> bool {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return true;
        }
        let def_bb = func.inst_links[meta.def as usize].block;
        def_bb.is_valid() && dom.dominates(def_bb, target_bb)
    };

    for lp in &loops.loops {
        let hdr = lp.header;
        let last = func.blocks[hdr.index()].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Switch {
            continue;
        }
        let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

        // Require a single outside preheader `ph` ending in unconditional `Jump(hdr)`.
        let mut ph_opt: Option<BlockId> = None;
        let mut multi_ph = false;
        for &p in cfg.preds(hdr) {
            if !loop_set.contains(&p) {
                if ph_opt.is_some() {
                    multi_ph = true;
                    break;
                }
                ph_opt = Some(p);
            }
        }
        if multi_ph {
            continue;
        }
        let Some(ph) = ph_opt else {
            continue;
        };
        let ph_last = func.blocks[ph.index()].last_inst;
        if !ph_last.is_valid() || func.insts[ph_last.index()].op != Opcode::Jump {
            continue;
        }

        // Verify `hdr` has zero side effects before the `Switch` (only `Phi` and pure ops).
        let hdr_pure = func.block_insts(hdr).all(|iid| {
            iid == last
                || matches!(
                    func.insts[iid.index()].op,
                    Opcode::Phi
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::Trunc
                )
        });
        if !hdr_pure {
            continue;
        }

        let sw_inst = func.insts[last.index()];
        let sw_ops = func.inst_raw_operands(&sw_inst);
        if sw_ops.len() < 2 {
            continue;
        }
        let key = ValueId::new(sw_ops[0]);
        let default_bb = BlockId::new(sw_ops[1]);
        let Some(key_ty) = func.value_type(key) else {
            continue;
        };
        if key_ty.int_bits().is_none() || !val_dominates_bb(key, ph) {
            continue;
        }
        let Some(sw) = func.aux_switches.get(sw_inst.aux as usize) else {
            continue;
        };
        if sw.cases.is_empty() {
            continue;
        }

        // Group non-default cases that target an outside exit block.
        let mut exit_arms: FxHashMap<BlockId, Vec<u128>> = FxHashMap::default();
        let mut has_inloop_target = loop_set.contains(&default_bb);
        for &(k, tgt) in &sw.cases {
            if loop_set.contains(&tgt) {
                has_inloop_target = true;
            } else if tgt != default_bb {
                exit_arms.entry(tgt).or_default().push(k);
            }
        }
        if !has_inloop_target {
            continue;
        }

        struct UnswitchCandidate {
            exit_bb: BlockId,
            keys: Vec<u128>,
            phi_resolutions: Vec<(InstId, ValueId)>,
        }
        // Pick a sparse (`1..=2` keys) outside exit target whose `Phi`s can be fed from `ph`.
        let mut chosen: Option<UnswitchCandidate> = None;
        let mut live = None;
        for (exit_bb, mut keys) in exit_arms {
            keys.sort_unstable();
            keys.dedup();
            if keys.is_empty() || keys.len() > 2 {
                continue;
            }
            if cfg.preds(exit_bb).contains(&ph)
                || live
                    .get_or_insert_with(|| live_header_values(func, cfg, hdr, shared_val_uses))
                    .contains(&exit_bb)
            {
                continue;
            }
            let mut phi_resolutions: Vec<(InstId, ValueId)> = Vec::new();
            let mut phis_ok = true;
            for pid in func.block_insts(exit_bb) {
                let pinst = func.insts[pid.index()];
                if pinst.op != Opcode::Phi {
                    break;
                }
                let mut from_hdr: Option<ValueId> = None;
                func.for_each_phi_incoming(&pinst, |pred, v| {
                    if pred == hdr {
                        from_hdr = Some(v);
                    }
                });
                let Some(hv) = from_hdr else {
                    phis_ok = false;
                    break;
                };
                if val_dominates_bb(hv, ph) {
                    phi_resolutions.push((pid, hv));
                } else if let Some(hm) = func.value_meta(hv)
                    && !hm.flags.contains(ValueFlags::IS_PARAM)
                    && func.inst_links[hm.def as usize].block == hdr
                    && func.insts[hm.def as usize].op == Opcode::Phi
                {
                    let hphi = &func.insts[hm.def as usize];
                    let mut ph_inc: Option<ValueId> = None;
                    func.for_each_phi_incoming(hphi, |pred, v| {
                        if pred == ph {
                            ph_inc = Some(v);
                        }
                    });
                    if let Some(pv) = ph_inc
                        && val_dominates_bb(pv, ph)
                    {
                        phi_resolutions.push((pid, pv));
                    } else {
                        phis_ok = false;
                        break;
                    }
                } else {
                    phis_ok = false;
                    break;
                }
            }
            if phis_ok {
                chosen = Some(UnswitchCandidate {
                    exit_bb,
                    keys,
                    phi_resolutions,
                });
                break;
            }
        }

        let Some(UnswitchCandidate {
            exit_bb,
            keys: exit_keys,
            phi_resolutions,
        }) = chosen
        else {
            continue;
        };

        // 1. Emit the invariant exit check in `ph`: `key == k0` (or `key == k0 || key == k1`).
        let mut cond_val: Option<ValueId> = None;
        for &ek in &exit_keys {
            let kc = insert_const_int_before(func, ph_last, key_ty, ek);
            let eq = insert_icmp_eq_before(func, ph_last, key, kc);
            cond_val = Some(match cond_val {
                None => eq,
                Some(prev) => {
                    let oid = func.insts.len() as u32;
                    let ov = func.alloc_value(oid, TypeId::I1, ValueFlags::NONE);
                    let (os, ol) = func.push_operands(&[prev.raw(), eq.raw()]);
                    let oiid = func.insert_inst_before(
                        ph_last,
                        Inst {
                            op: Opcode::Or,
                            flags: InstFlags::NONE,
                            result: ov,
                            ops_start: os,
                            ops_len: ol,
                            aux: 0,
                        },
                    );
                    func.values[ov.index()].def = oiid.raw();
                    ov
                }
            });
        }
        let cond = cond_val.unwrap();
        let (br_s, br_l) = func.push_operands(&[cond.raw(), exit_bb.raw(), hdr.raw()]);
        func.insts[ph_last.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: br_s,
            ops_len: br_l,
            aux: 0,
        };
        dirty_bw.insert(ph);

        // 2. Remove the peeled exit cases from `hdr`'s `Switch`.
        let remaining: Vec<(u128, BlockId)> = func.aux_switches[sw_inst.aux as usize]
            .cases
            .iter()
            .copied()
            .filter(|&(k, tgt)| !(tgt == exit_bb && exit_keys.contains(&k)))
            .collect();
        let hdr_still_targets_exit =
            default_bb == exit_bb || remaining.iter().any(|&(_, t)| t == exit_bb);
        if remaining.is_empty() {
            rewrite_to_jump(func, hdr, last, default_bb, dirty_bw);
        } else {
            let new_aux = func.aux_switches.len() as u16;
            func.aux_switches.push(SwitchData { cases: remaining });
            let (ns, nl) = func.push_operands(&[key.raw(), default_bb.raw()]);
            func.insts[last.index()] = Inst {
                op: Opcode::Switch,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: ns,
                ops_len: nl,
                aux: new_aux,
            };
            dirty_bw.insert(hdr);
        }

        // 3. Update `exit_bb`'s `Phi`s: add `(ph, resolved_val)` and remove `hdr` if `hdr`
        //    no longer jumps to `exit_bb`.
        for (pid, pv) in phi_resolutions {
            let pinst = func.insts[pid.index()];
            let mut new_words = Vec::new();
            func.for_each_phi_incoming(&pinst, |pred, v| {
                if pred == hdr && !hdr_still_targets_exit {
                    return;
                }
                new_words.push(pred.raw());
                new_words.push(v.raw());
            });
            new_words.push(ph.raw());
            new_words.push(pv.raw());
            let (ps, pl) = func.push_operands(&new_words);
            func.insts[pid.index()].ops_start = ps;
            func.insts[pid.index()].ops_len = pl;
        }
        return true;
    }

    false
}

/// Extracts `(cond_i1, true_const, false_const)` (already masked to `v`'s bit width) when `v`
/// is a `Select(cond_i1, const_t, const_f)`, `ZExt(cond_i1)`, `SExt(cond_i1)`, or an integer
/// cast (`ZExt`/`SExt`/`Trunc`) of one.
fn extract_two_const_switch_key(
    func: &Function,
    v: ValueId,
    depth: u8,
) -> Option<(ValueId, u128, u128)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let w = func.value_type(v)?.int_bits()?;
    if w == 0 || w > 128 {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            if func.value_type(cond) != Some(TypeId::I1) {
                return None;
            }
            let (ct, _) = eval_const_int_expr(func, ValueId::new(ops[1]), 4)?;
            let (cf, _) = eval_const_int_expr(func, ValueId::new(ops[2]), 4)?;
            Some((cond, mask_bits(ct, w), mask_bits(cf, w)))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(TypeId::I1) {
                return Some((src, 1, 0));
            }
            if depth >= 4 {
                return None;
            }
            let sw = func.value_type(src)?.int_bits()?;
            let (cond, ct, cf) = extract_two_const_switch_key(func, src, depth + 1)?;
            Some((cond, mask_bits(ct, sw), mask_bits(cf, sw)))
        }
        Opcode::SExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(TypeId::I1) {
                return Some((src, mask_bits(u128::MAX, w), 0));
            }
            if depth >= 4 {
                return None;
            }
            let sw = func.value_type(src)?.int_bits()?;
            let (cond, ct, cf) = extract_two_const_switch_key(func, src, depth + 1)?;
            let st = crate::passes::util::sign_extend_bits(ct, sw) as u128;
            let sf = crate::passes::util::sign_extend_bits(cf, sw) as u128;
            Some((cond, mask_bits(st, w), mask_bits(sf, w)))
        }
        Opcode::Trunc if !ops.is_empty() && depth < 4 => {
            let src = ValueId::new(ops[0]);
            let (cond, ct, cf) = extract_two_const_switch_key(func, src, depth + 1)?;
            Some((cond, mask_bits(ct, w), mask_bits(cf, w)))
        }
        _ => None,
    }
}

/// Folds `Switch(Select(cond_i1, ct, cf), default_bb, cases)` (and `Switch(ZExt/SExt(cond_i1))`)
/// directly into `Branch(cond_i1, t_tgt, f_tgt)` (or `Jump(t_tgt)` when both arms resolve to
/// the same block), pruning unreachable arms (e.g. `SearchStep::Done` in `str::trim_matches`).
pub(super) fn fold_select_switch_terminator(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    key: ValueId,
    default_bb: BlockId,
    sw_aux: u16,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let Some(w) = func.value_type(key).and_then(|t| t.int_bits()) else {
        return false;
    };
    let Some((cond, ct, cf)) = extract_two_const_switch_key(func, key, 0) else {
        return false;
    };
    let cases_slice = func
        .aux_switches
        .get(sw_aux as usize)
        .map(|sw| sw.cases.as_slice())
        .unwrap_or(&[]);
    let lookup = |val: u128| -> BlockId {
        let mv = mask_bits(val, w);
        cases_slice
            .iter()
            .find(|&&(k, _)| mask_bits(k, w) == mv)
            .map_or(default_bb, |&(_, t)| t)
    };
    let t_tgt = lookup(ct);
    let f_tgt = lookup(cf);
    let mut dropped: FxHashSet<BlockId> = FxHashSet::default();
    if default_bb != t_tgt && default_bb != f_tgt {
        dropped.insert(default_bb);
    }
    for &(_, tgt) in cases_slice {
        if tgt != t_tgt && tgt != f_tgt {
            dropped.insert(tgt);
        }
    }
    if t_tgt == f_tgt {
        rewrite_to_jump(func, bb, last, t_tgt, dirty_bw);
    } else {
        let (ops_start, ops_len) = func.push_operands(&[cond.raw(), t_tgt.raw(), f_tgt.raw()]);
        func.insts[last.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        dirty_bw.insert(bb);
    }
    for d in dropped {
        remove_phi_incoming(func, d, bb);
    }
    true
}
