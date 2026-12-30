//! Local staging-slot copy analysis for SROA.

use super::*;
use crate::analysis::{CfgInfo, DomTree};

#[derive(Copy, Clone, Debug)]
pub(super) enum StagingWrite {
    Memcpy {
        iid: InstId,
        bb: BlockId,
        off: u32,
        len: u32,
        src: ValueId,
        align: u32,
    },
    Store {
        iid: InstId,
        bb: BlockId,
        off: u32,
        size: u32,
        val: ValueId,
        align: u32,
    },
}

#[derive(Copy, Clone, Debug)]
pub(super) struct StagingRead {
    pub(super) iid: InstId,
    pub(super) bb: BlockId,
    pub(super) off: u32,
    pub(super) len: u32,
    pub(super) dst: ValueId,
    pub(super) len_v: ValueId,
    pub(super) align: u32,
}

/// The staging scan accounts for every use of an eligible fixed, nonescaping
/// slot. Above its highest write, no byte can be initialized on any path, even
/// around a backedge. Native codegen permits leaving those bytes unspecified.
/// Keep the entire prefix (including holes) and never introduce typed loads.
///
/// Use the maximum across *all* writes, not just preceding ones, since a slot
/// can be reused. The ordinary staging pass iterates to expose chains of copies.
pub(super) fn trim_unwritten_tails(
    f: &mut Function,
    disqualified: &[bool],
    writes: &[Vec<StagingWrite>],
    reads: &[Vec<StagingRead>],
) -> bool {
    let mut dead = Vec::new();
    let mut changed = false;
    for (s, copies) in reads.iter().enumerate() {
        if disqualified[s] || copies.is_empty() {
            continue;
        }
        let end = writes[s]
            .iter()
            .map(|write| match *write {
                StagingWrite::Store { off, size, .. } => off.saturating_add(size),
                StagingWrite::Memcpy { off, len, .. } => off.saturating_add(len),
            })
            .max()
            .unwrap_or(0);
        for read in copies {
            let keep = end.saturating_sub(read.off);
            // Shaving a few padding bytes off a regular copy can introduce
            // extra tail instructions. Save at least 64 bytes (two pairs of
            // 128-bit loads and stores), or remove the whole operation.
            if keep >= read.len || (keep != 0 && read.len - keep < 64) {
                continue;
            }
            // Don't change externally visible transfers. The destination must
            // itself be a different local allocation (possibly passed on later).
            let Some(PtrRoot::Slot(dst)) = trace_ptr_root(f, read.dst) else {
                continue;
            };
            if dst.index() == s || f.slots[dst.index()].scalable {
                continue;
            }
            if keep == 0 {
                dead.push(read.iid);
            } else {
                let Some(ty) = f.value_type(read.len_v) else {
                    continue;
                };
                let len = insert_const_int_before(f, read.iid, ty, keep.into());
                let inst = &f.insts[read.iid.index()];
                let src = f.inst_raw_operands(inst)[1];
                let (start, count) = f.push_operands(&[read.dst.raw(), src, len.raw(), read.align]);
                let inst = &mut f.insts[read.iid.index()];
                inst.ops_start = start;
                inst.ops_len = count;
            }
            changed = true;
        }
    }
    if !dead.is_empty() {
        batch_unlink_insts_clean(f, &dead);
    }
    changed
}

/// Marks newly promoted `TypeId::PTR` `Phi` values with `ValueFlags::NON_NULL`
/// when every non-self incoming value is already provably non-null (`ValueFlags::NON_NULL`
/// or `AddrOfSlot`), iterating to a fixed point across mutually-dependent promoted phis.
pub(super) fn propagate_promoted_phi_nonnull(
    func: &mut wz_ir::Function,
    active_new_phis: &[(wz_ir::InstId, usize)],
) {
    use wz_ir::{Opcode, TypeId, ValueFlags};

    let is_direct_nonnull = |f: &wz_ir::Function, v: wz_ir::ValueId| -> bool {
        let Some(m) = f.value_meta(v) else {
            return false;
        };
        if m.ty != TypeId::PTR {
            return false;
        }
        if m.flags.contains(ValueFlags::NON_NULL) {
            return true;
        }
        !m.flags.contains(ValueFlags::IS_PARAM)
            && f.insts
                .get(m.def as usize)
                .is_some_and(|i| i.op == Opcode::AddrOfSlot)
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &(phi_id, _) in active_new_phis {
            let inst = func.insts[phi_id.index()];
            let phi_res = inst.result;
            let Some(meta) = func.value_meta(phi_res) else {
                continue;
            };
            if meta.ty != TypeId::PTR || meta.flags.contains(ValueFlags::NON_NULL) {
                continue;
            }
            let mut saw_non_self = false;
            let mut all_nn = true;
            func.for_each_phi_incoming(&inst, |_, inc| {
                if !all_nn || inc == phi_res {
                    return;
                }
                saw_non_self = true;
                if !is_direct_nonnull(func, inc) {
                    all_nn = false;
                }
            });
            if saw_non_self && all_nn {
                func.values[phi_res.index()].flags =
                    func.values[phi_res.index()].flags.union(ValueFlags::NON_NULL);
                changed = true;
            }
        }
    }
}

/// Zero-initializes overlapping-word SROA child slots at the lowest common dominator of
/// their accesses (and any covering zero-memsets), skipping initialization whenever the
/// dominator already performs a full-width store or covering zero-memset strictly before
/// any load or partial store to that partition.
///
/// Avoiding unconditional `bb0` zero-stores prevents polluting early-exit prologues and
/// creating spurious loop-carried zero Phis when an overlapping slot lives inside a deeper
/// branch or loop body.
///
/// The store must not run again while the slot still holds a value, so it moves out of every
/// cycle around the accesses. A `LifetimeStart` ahead of all of them makes it unnecessary: each
/// one zeroes the child slots itself.
pub(super) fn init_overlapping_word_partitions(
    func: &mut Function,
    partitions: &[WordPartition],
    new_slot_ids: &[SlotId],
    accesses: &[SlotAccess],
    zero_memsets: &[(InstId, u32, u32)],
    lifetimes: &[InstId],
    cached_cfg_dom: &mut Option<(CfgInfo, DomTree)>,
) {
    if !partitions.iter().any(|p| p.has_overlap) {
        return;
    }
    let (cfg, dom) = cached_cfg_dom.get_or_insert_with(|| {
        let c = CfgInfo::compute(func);
        let d = DomTree::compute(func, &c);
        (c, d)
    });
    let (cfg, dom): (&CfgInfo, &DomTree) = (cfg, dom);
    let entry = BlockId::new(0);

    let lca_step = |lca: Option<BlockId>, bb: BlockId| -> Option<BlockId> {
        if !bb.is_valid() || (bb != entry && dom.idom(bb).is_none()) {
            return lca;
        }
        Some(match lca {
            None => bb,
            Some(mut cur) => {
                while cur != entry && !dom.dominates(cur, bb) {
                    let Some(parent) = dom.idom(cur) else {
                        cur = entry;
                        break;
                    };
                    if parent == cur {
                        cur = entry;
                        break;
                    }
                    cur = parent;
                }
                cur
            }
        })
    };

    for (p, &child_slot) in partitions.iter().zip(new_slot_ids) {
        if !p.has_overlap {
            continue;
        }
        let Some(wty) = word_int_ty(p.size) else {
            continue;
        };
        let p_end = p.off.saturating_add(p.size);
        let mut lca: Option<BlockId> = None;
        for acc in accesses {
            if acc.offset >= p.off && acc.offset.saturating_add(acc.size) <= p_end {
                let bb = func.inst_links[acc.inst_id.index()].block;
                lca = lca_step(lca, bb);
            }
        }
        for &(m_iid, m_off, m_len) in zero_memsets {
            let m_end = m_off.saturating_add(m_len);
            if p.off >= m_off && p_end <= m_end {
                let bb = func.inst_links[m_iid.index()].block;
                lca = lca_step(lca, bb);
            }
        }
        let mut lca_bb = lca.unwrap_or(entry);
        let starts_in = |func: &Function, bb: BlockId| {
            lifetimes.iter().copied().find(|&iid| {
                func.insts[iid.index()].op == Opcode::LifetimeStart
                    && func.inst_links[iid.index()].block == bb
            })
        };
        let mut above = lca_bb;
        let mut started = false;
        while !started && above != entry {
            above = dom.idom(above).unwrap_or(entry);
            started = starts_in(func, above).is_some();
        }
        if started {
            continue;
        }
        let mut init_anchor = InstId::INVALID;
        let mut pos_in_lca: FxHashMap<InstId, usize> = FxHashMap::default();
        for (idx, iid) in func.block_insts(lca_bb).enumerate() {
            pos_in_lca.insert(iid, idx);
            if !init_anchor.is_valid()
                && !matches!(func.insts[iid.index()].op, Opcode::Phi | Opcode::LandingPad)
            {
                init_anchor = iid;
            }
        }
        if !init_anchor.is_valid() {
            continue;
        }

        let mut earliest_full_write = usize::MAX;
        let mut earliest_need_init = usize::MAX;
        for acc in accesses {
            if acc.offset < p.off || acc.offset.saturating_add(acc.size) > p_end {
                continue;
            }
            if let Some(&pos) = pos_in_lca.get(&acc.inst_id) {
                if !acc.is_load && acc.offset == p.off && acc.size == p.size {
                    earliest_full_write = earliest_full_write.min(pos);
                } else {
                    earliest_need_init = earliest_need_init.min(pos);
                }
            }
        }
        for &(m_iid, m_off, m_len) in zero_memsets {
            let m_end = m_off.saturating_add(m_len);
            if p.off >= m_off
                && p_end <= m_end
                && let Some(&pos) = pos_in_lca.get(&m_iid)
            {
                earliest_full_write = earliest_full_write.min(pos);
            }
        }
        if earliest_full_write < earliest_need_init {
            continue;
        }
        if let Some(&start) = starts_in(func, lca_bb).and_then(|iid| pos_in_lca.get(&iid))
            && start < earliest_full_write.min(earliest_need_init)
        {
            continue;
        }
        if in_cycle(cfg, lca_bb) {
            while lca_bb != entry && in_cycle(cfg, lca_bb) {
                lca_bb = dom.idom(lca_bb).unwrap_or(entry);
            }
            let Some(anchor) = func.block_insts(lca_bb).find(|iid| {
                !matches!(
                    func.insts[iid.index()].op,
                    Opcode::Phi | Opcode::LandingPad
                )
            }) else {
                continue;
            };
            init_anchor = anchor;
        }

        let addr = insert_addr_of_slot_before(func, init_anchor, child_slot);
        let zero = insert_const_int_before(func, init_anchor, wty, 0);
        let align = func.slots[child_slot.index()].align;
        insert_store_before(func, init_anchor, addr, zero, align);
    }
}

fn in_cycle(cfg: &CfgInfo, bb: BlockId) -> bool {
    let mut seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut pending = cfg.succs(bb).to_vec();
    while let Some(next) = pending.pop() {
        if next == bb {
            return true;
        }
        if seen.insert(next) {
            pending.extend_from_slice(cfg.succs(next));
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, TargetSpec};

    fn run(
        native: bool,
        volatile: bool,
        init: Option<u128>,
        offset: u128,
        external: bool,
    ) -> Vec<u128> {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function("staging", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let src = b.create_slot(3208, 8);
            let dst = b.create_slot(3208, 8);
            let base = b.addr_of_slot(src);
            let out = if external {
                b.param(0)
            } else {
                b.addr_of_slot(dst)
            };
            if let Some(at) = init {
                let off = b.const_int(TypeId::I64, at);
                let ptr = b.ptr_offset(base, off);
                let tag = b.const_int(TypeId::I64, 99);
                b.store(ptr, tag, 8);
            }
            let off = b.const_int(TypeId::I64, offset);
            let start = b.ptr_offset(base, off);
            let len = b.const_int(TypeId::I64, 3208 - offset);
            b.memcpy(out, start, len, 8, volatile);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        let f = m.defined_func_mut(id).unwrap();
        let (escapes, live, _) = compute_escape_map_with_live(f, None);
        let traced = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
        forward_staging_slot_memcpys(f, 8, native, &live, &traced.0, &traced.1);
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        f.block_insts(BlockId::new(0))
            .filter_map(|i| {
                let inst = &f.insts[i.index()];
                (inst.op == Opcode::Memcpy).then(|| {
                    const_int_of(f, ValueId::new(f.inst_raw_operands(inst)[2]))
                        .unwrap()
                        .0
                })
            })
            .collect()
    }

    #[test]
    fn trims_only_proven_unwritten_local_bytes() {
        assert!(run(true, false, None, 0, false).is_empty());
        assert_eq!(run(true, false, Some(0), 0, false), [8]);
        assert_eq!(run(true, false, Some(16), 8, false), [16]);
        assert!(run(true, false, Some(0), 8, false).is_empty());
        assert_eq!(run(true, false, Some(3200), 0, false), [3208]);
    }

    #[test]
    fn preserves_small_padding_tails_but_eliminates_empty_copies() {
        assert_eq!(run(true, false, Some(3192), 0, false), [3208]);
        assert_eq!(run(true, false, Some(3144), 0, false), [3208]);
        assert_eq!(run(true, false, Some(3136), 0, false), [3144]);
        assert!(run(true, false, Some(3192), 3200, false).is_empty());
    }

    #[test]
    fn keeps_strict_volatile_and_external_copies() {
        assert_eq!(run(false, false, Some(0), 0, false), [3208]);
        assert_eq!(run(true, true, None, 0, false), [3208]);
        assert_eq!(run(true, false, None, 0, true), [3208]);
    }

    #[test]
    fn overlapping_word_partition_init_sinks_to_dominator_and_skips_when_full_written() {
        use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
        use wz_ir::{ICmpPred, verify_module};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function(
            "sroa_dom_init",
            vec![TypeId::I8, TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(id);
            let (flag, wval, byte_val) = (b.param(0), b.param(1), b.param(2));
            let s_full = b.create_slot(8, 8);
            let s_part = b.create_slot(8, 8);
            let [entry, fast_ret, slow_bb] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let z8 = b.const_int(TypeId::I8, 0);
            let is_fast = b.icmp(ICmpPred::Eq, flag, z8);
            b.branch(is_fast, fast_ret, slow_bb);

            b.switch_to_block(fast_ret);
            let z64 = b.const_int(TypeId::I64, 0);
            b.ret(&[z64]);

            b.switch_to_block(slow_bb);
            let c1 = b.const_int(TypeId::I64, 1);
            // Slot 1: full 8B store followed by partial 1B store + 8B load (needs NO zero-init!).
            let p1 = b.addr_of_slot(s_full);
            let p1_1 = b.ptr_offset(p1, c1);
            b.store(p1, wval, 8);
            b.store(p1_1, byte_val, 1);
            let r1 = b.load(p1, TypeId::I64, 8);
            // Slot 2: partial 1B store first + 8B load (needs zero-init in `slow_bb`, NOT `bb0`!).
            let p2 = b.addr_of_slot(s_part);
            let p2_1 = b.ptr_offset(p2, c1);
            b.store(p2_1, byte_val, 1);
            let r2 = b.load(p2, TypeId::I64, 8);
            let sum = b.add(r1, r2);
            b.ret(&[sum]);
            b.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::default();
        let f = m.defined_func_mut(id).unwrap();
        SroaMem2RegPass.run(f, None, &cfg, &mut cache).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        let bb0_stores = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(bb0_stores, 0, "bb0 must not receive dead zero-init stores");
    }
}
