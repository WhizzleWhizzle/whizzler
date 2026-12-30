//! After unrolling, two cold calls can share a read-only data address.
//! The closest common dominator of the two uses can be inside the hot
//! loop. Move the address to one call and recreate it at the other.
use super::*;
use crate::passes::util::replace_use_in_inst;
use wz_ir::DataSection;

pub(super) fn sink(
    f: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    _loops: &LoopForest,
) -> bool {
    let mut changed = sink_cold_ptr_offsets(f, cfg);
    let Some(m) = module else { return changed };
    if cfg.level != OptLevel::Aggressive
        || !matches!(cfg.target.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
        || crate::analysis::callgraph::has_cold_body(f)
        || m.data_objects.is_empty()
    {
        return changed;
    }

    let mut uses_by_val: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
    let mut phi_uses_by_val: FxHashMap<ValueId, Vec<(InstId, BlockId)>> = FxHashMap::default();
    let mut cold_hits: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut counts = None;
    let is_hot_rodata_addr = |f: &Function, m: &Module, v: ValueId| -> bool {
        let Some(meta) = f.value_meta(v) else { return false };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let id = InstId::new(meta.def);
        let def = f.insts[id.index()];
        if def.op != Opcode::AddrOfGlobal || def.flags != InstFlags::NONE {
            return false;
        }
        let from = f.inst_links[id.index()].block;
        if from.is_invalid() || f.blocks[from.index()].cold {
            return false;
        }
        // TLS address calculation may itself call into the runtime.
        let &[data] = f.inst_raw_operands(&def) else {
            return false;
        };
        m.data_objects
            .get(data as usize)
            .is_some_and(|d| d.section == DataSection::Rodata)
    };
    for (index, block) in f.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(index);
        if !block.cold || block.region.is_valid() || !is_non_eh_block(f, bb) {
            continue;
        }
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = f.inst_raw_operands(inst);
                for pair in ops.as_chunks::<2>().0 {
                    let pred = BlockId::new(pair[0]);
                    let v = ValueId::new(pair[1]);
                    if f.blocks[pred.index()].cold
                        && !f.blocks[pred.index()].region.is_valid()
                        && is_non_eh_block(f, pred)
                        && f.blocks[pred.index()].last_inst.is_valid()
                        && is_hot_rodata_addr(f, m, v)
                    {
                        let _ = counts.get_or_insert_with(|| value_use_counts(f));
                        *cold_hits.entry(v).or_insert(0) += 1;
                        phi_uses_by_val.entry(v).or_default().push((iid, pred));
                    }
                }
                continue;
            }
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                continue;
            }
            for_each_inst_value_use(f, inst, |v| {
                if !is_hot_rodata_addr(f, m, v) {
                    return;
                }
                let _ = counts.get_or_insert_with(|| value_use_counts(f));
                *cold_hits.entry(v).or_insert(0) += 1;
                let list = uses_by_val.entry(v).or_default();
                if !list.contains(&iid) {
                    list.push(iid);
                }
            });
        }
    }
    let Some(counts) = counts else { return changed };
    let mut cand_vals: Vec<ValueId> = cold_hits.keys().copied().collect();
    cand_vals.sort_by_key(|v| v.raw());
    for v in cand_vals {
        let ch = cold_hits.get(&v).copied().unwrap_or(0);
        let total = counts[v.index()];
        if ch != total || !(1..=32).contains(&total) {
            continue;
        }
        let calls = uses_by_val.remove(&v).unwrap_or_default();
        let phis = phi_uses_by_val.remove(&v).unwrap_or_default();
        if phis.is_empty() {
            if calls.len() < 2 {
                continue;
            }
            let first_bb = f.inst_links[calls[0].index()].block;
            if !calls.iter().any(|&c| f.inst_links[c.index()].block != first_bb) {
                continue;
            }
        }
        let def_id = InstId::new(f.values[v.index()].def);
        let def_inst = f.insts[def_id.index()];
        let mut pred_clones: FxHashMap<BlockId, ValueId> = FxHashMap::default();
        for (phi_iid, pred) in phis {
            let dup = *pred_clones.entry(pred).or_insert_with(|| {
                let term = f.blocks[pred.index()].last_inst;
                clone_pure_inst_before(f, def_inst, term)
            });
            let phi_inst = f.insts[phi_iid.index()];
            let mut new_ops = f.inst_raw_operands(&phi_inst).to_vec();
            for pair in new_ops.as_chunks_mut::<2>().0 {
                if pair[0] == pred.raw() && pair[1] == v.raw() {
                    pair[1] = dup.raw();
                }
            }
            let (os, ol) = f.push_operands(&new_ops);
            f.insts[phi_iid.index()].ops_start = os;
            f.insts[phi_iid.index()].ops_len = ol;
        }
        if calls.is_empty() {
            crate::passes::util::unlink_inst_clean(f, def_id);
        } else {
            for &call in &calls[1..] {
                let duplicate = clone_pure_inst_before(f, def_inst, call);
                let replaced = replace_use_in_inst(f, call, v, duplicate);
                debug_assert!(replaced);
            }
            move_inst_before(f, def_id, calls[0]);
        }
        changed = true;
    }
    changed
}

/// Sinks or clones constant-offset `PtrOffset(base, const)` instructions defined in non-cold
/// blocks when every non-cold use is a foldable scalar `Load`/`Store` address and the remaining
/// `1..=4` uses are arguments to cold `Call`/`Invoke`/`TailCall` instructions. Moving those cold
/// uses onto cold-local clones lets instruction selection fold the hot `PtrOffset` completely
/// into `[base, #imm]` addressing modes, freeing a live register across the entire hot path.
fn sink_cold_ptr_offsets(f: &mut Function, cfg: &OptPipelineConfig) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) || crate::analysis::callgraph::has_cold_body(f) {
        return false;
    }
    let mut uses_by_val: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
    let mut cold_hits: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut counts: Option<Vec<u32>> = None;
    for (index, block) in f.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(index);
        if !block.cold || block.region.is_valid() || !is_non_eh_block(f, bb) {
            continue;
        }
        for call in f.block_insts(bb) {
            let inst = &f.insts[call.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                continue;
            }
            for_each_inst_value_use(f, inst, |v| {
                let Some(meta) = f.value_meta(v) else { return };
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return;
                }
                let id = InstId::new(meta.def);
                let def = f.insts[id.index()];
                if def.op != Opcode::PtrOffset {
                    return;
                }
                let ops = f.inst_raw_operands(&def);
                if ops.len() < 2 {
                    return;
                }
                let Some((off, _)) = const_int_of(f, ValueId::new(ops[1])) else {
                    return;
                };
                if off > 4095 {
                    return;
                }
                let from = f.inst_links[id.index()].block;
                if from.is_invalid() || f.blocks[from.index()].cold {
                    return;
                }
                let _ = counts.get_or_insert_with(|| value_use_counts(f));
                *cold_hits.entry(v).or_insert(0) += 1;
                let list = uses_by_val.entry(v).or_default();
                if !list.contains(&call) {
                    list.push(call);
                }
            });
        }
    }
    let Some(counts) = counts else { return false };
    // Partition cold-call PtrOffset uses into:
    // - cold-only (`ch == total && ch >= 2`): move def to calls[0], clone to calls[1..].
    // - mixed (`ch < total`): verify in ONE O(I) pass over non-cold blocks that every
    //   remaining use is a foldable scalar Load/Store base address (`ops[0]`).
    let mut candidates: Vec<(ValueId, Vec<InstId>, bool)> = Vec::new();
    let mut mixed: FxHashMap<ValueId, (Vec<InstId>, u32, u32, bool)> = FxHashMap::default();
    for (v, calls) in uses_by_val {
        let ch = cold_hits.get(&v).copied().unwrap_or(0);
        if !(1..=4).contains(&ch) || calls.is_empty() {
            continue;
        }
        let total = counts[v.index()];
        if ch == total {
            if ch >= 2 {
                candidates.push((v, calls, false));
            }
        } else {
            mixed.insert(v, (calls, total - ch, 0, false));
        }
    }
    if !mixed.is_empty() {
        for (bi, blk) in f.blocks.iter().enumerate() {
            if blk.cold {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let inst = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(inst);
                let is_scalar_mem = matches!(inst.op, Opcode::Load | Opcode::Store)
                    && !inst.flags.contains(InstFlags::VOLATILE);
                for_each_inst_value_use(f, inst, |u| {
                    if let Some(entry) = mixed.get_mut(&u) {
                        if entry.3 {
                            return;
                        }
                        let ok_mem = is_scalar_mem
                            && ops.first() == Some(&u.raw())
                            && (inst.op == Opcode::Load || ops.get(1) != Some(&u.raw()));
                        if ok_mem {
                            entry.2 += 1;
                        } else {
                            entry.3 = true;
                        }
                    }
                });
            }
        }
        for (v, (calls, need_mem, mem_uses, bad)) in mixed {
            if !bad && mem_uses == need_mem {
                candidates.push((v, calls, true));
            }
        }
        // Keep deterministic transform order across FxHashMap iteration.
        candidates.sort_by_key(|(v, _, _)| v.raw());
    }

    let mut changed = false;
    for (v, calls, keep_hot_def) in candidates {
        let def_id = InstId::new(f.values[v.index()].def);
        let def_inst = f.insts[def_id.index()];
        if keep_hot_def {
            for &call in &calls {
                let dup = clone_pure_inst_before(f, def_inst, call);
                let replaced = replace_use_in_inst(f, call, v, dup);
                debug_assert!(replaced);
            }
        } else {
            for &call in &calls[1..] {
                let dup = clone_pure_inst_before(f, def_inst, call);
                let replaced = replace_use_in_inst(f, call, v, dup);
                debug_assert!(replaced);
            }
            move_inst_before(f, def_id, calls[0]);
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId, verify_module};
    use wz_target::TargetSpec;
    #[test]
    fn duplicates_only_read_only_addresses_exclusive_to_cold_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (section, hot, second_cold) in [
            (DataSection::Rodata, false, true),
            (DataSection::Rodata, true, true),
            (DataSection::Rodata, false, false),
            (DataSection::Tls, false, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let obj = mb.add_data("descriptor", 8, section, vec![0; 8]);
            let err = mb.declare_extern(
                "report",
                Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            );
            let fid = mb.declare_function(
                "two_checks",
                vec![TypeId::I1, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let [pre, head, more, first, second, done, pad] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            b.jump(head);
            b.switch_to_block(head);
            let addr = b.addr_of_data(obj);
            if hot {
                b.call(err, &[addr], TypeId::VOID, None, None);
            }
            b.branch(b.param(0), more, first);
            b.switch_to_block(more);
            b.branch(b.param(1), head, second);
            b.switch_to_block(first);
            b.set_block_cold(first, true);
            b.invoke(err, &[addr], TypeId::VOID, done, pad, None, None);
            b.switch_to_block(second);
            b.set_block_cold(second, second_cold);
            b.call(err, &[addr], TypeId::VOID, None, None);
            b.jump(done);
            b.switch_to_block(done);
            b.ret(&[]);
            b.switch_to_block(pad);
            let (_, tok) = b.cleanup_pad(None, &[]);
            b.cleanup_ret(tok, None);
            b.finish();
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let snapshot = module.clone();
            SinkColdDefsPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    Some(&snapshot),
                    &cfg,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            let count = |bb| {
                f.block_insts(bb)
                    .filter(|i| f.insts[i.index()].op == Opcode::AddrOfGlobal)
                    .count()
            };
            let expect = section == DataSection::Rodata && !hot && second_cold;
            assert_eq!(
                [count(head), count(first), count(second)],
                if expect { [0, 1, 1] } else { [1, 0, 0] }
            );
        }
    }

    #[test]
    fn sinks_constant_ptr_offset_clones_into_cold_tail_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let slow = mb.declare_extern(
            "slow_tail",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "hot_load_cold_tails",
            vec![TypeId::PTR, TypeId::I1, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let [entry, mid, cold1, cold2, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let c16 = b.const_int(TypeId::I64, 16);
        let p16 = b.ptr_offset(b.param(0), c16);
        let v = b.load(p16, TypeId::I64, 8);
        b.branch(b.param(1), cold1, mid);
        b.switch_to_block(mid);
        b.branch(b.param(2), cold2, done);
        b.switch_to_block(cold1);
        b.set_block_cold(cold1, true);
        b.tail_call(slow, &[p16], None);
        b.switch_to_block(cold2);
        b.set_block_cold(cold2, true);
        b.tail_call(slow, &[p16], None);
        b.switch_to_block(done);
        b.ret(&[v]);
        b.finish();

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let snapshot = module.clone();
        SinkColdDefsPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                Some(&snapshot),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let count_po = |bb| {
            f.block_insts(bb)
                .filter(|&i| f.insts[i.index()].op == Opcode::PtrOffset)
                .count()
        };
        assert_eq!(
            [count_po(entry), count_po(cold1), count_po(cold2)],
            [1, 1, 1],
            "cold TailCalls must receive cloned PtrOffsets while entry keeps foldable Load base"
        );
    }

    #[test]
    fn sinks_unrolled_multi_use_rodata_addr_out_of_straight_line_hot_block() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let obj = mb.add_data("panic_loc", 8, DataSection::Rodata, vec![0; 8]);
        let panic_fn = mb.declare_extern(
            "panic_bounds",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "three_checks",
            vec![TypeId::I1, TypeId::I1, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let [entry, m1, m2, c0, c1, c2, done] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let loc = b.addr_of_data(obj);
        b.branch(b.param(0), c0, m1);
        b.switch_to_block(m1);
        b.branch(b.param(1), c1, m2);
        b.switch_to_block(m2);
        b.branch(b.param(2), c2, done);
        for cb in [c0, c1, c2] {
            b.switch_to_block(cb);
            b.set_block_cold(cb, true);
            b.call(panic_fn, &[loc], TypeId::VOID, None, None);
            b.unreachable();
        }
        b.switch_to_block(done);
        b.ret(&[]);
        b.finish();

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let snapshot = module.clone();
        SinkColdDefsPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                Some(&snapshot),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        let cnt = |bb| {
            f.block_insts(bb)
                .filter(|&i| f.insts[i.index()].op == Opcode::AddrOfGlobal)
                .count()
        };
        assert_eq!([cnt(entry), cnt(c0), cnt(c1), cnt(c2)], [0, 1, 1, 1]);
    }
}
