//! Loop-store-aware memory state inheritance for [`GvnPass`](super::gvn::GvnPass).
//!
//! Extends pure read-only loop preheader inheritance to single-entry natural loops
//! whose only memory mutations are a small set of non-volatile `Store` instructions
//! (for example `serde_json`'s whitespace-skipping loop, which only updates
//! `self.index` at `[de + 0x28]`). Preheader memory facts that are provably
//! `NoAlias` with every store in the loop survive across the loop header, and a
//! single-latch loop `Phi` whose preheader and latch values exactly match the
//! preheader/latch memory values of a loop-invariant pointer is forwarded as the
//! loop-header memory value for that address.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, CallTarget, FuncId, Function, Inst, InstFlags, Module, Opcode, SlotId, TypeId, ValueId};

use crate::analysis::alias::PtrDecomp;
use crate::analysis::{AliasResult, CfgInfo, DomTree, EscapeKind, FnEffectSummary};

use super::gvn::{
    MemEntry, alias_cached, ensure_decomp, is_pure_nomem_inline_asm, val_dominates_block,
};

const MAX_LOOP_MEM_BLOCKS: usize = 128;
const MAX_LOOP_STORES: usize = 8;

/// Information about a single-entry natural loop's preheaders and memory writes
/// used by [`GvnPass`] to inherit non-aliasing memory facts across the loop.
#[derive(Clone, Debug)]
pub(crate) struct LoopEntryMemInfo {
    pub(crate) preheaders: Vec<BlockId>,
    /// Single latch block when the loop has exactly one backedge into `header`.
    pub(crate) single_latch: Option<BlockId>,
    /// Non-volatile `(store_block, ptr, val, ty, byte_size)` writes inside the loop.
    pub(crate) store_writes: Vec<(BlockId, ValueId, ValueId, TypeId, u64)>,
}

/// Analyzes whether loop header `bb` heads a single-entry natural loop (`<= 128`
/// blocks, `1..=4` preheaders) whose only memory writes are at most `8` non-volatile
/// `Store` instructions (and optional readonly direct calls / pure nomem inline asm).
pub(crate) fn analyze_loop_entry_mem(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    ptr_bytes: u32,
    bb: BlockId,
    cache: &mut FxHashMap<BlockId, Option<LoopEntryMemInfo>>,
) -> Option<LoopEntryMemInfo> {
    if let Some(cached) = cache.get(&bb) {
        return cached.clone();
    }
    let compute = || -> Option<LoopEntryMemInfo> {
        let preds = cfg_info.preds(bb);
        let mut preheaders: Vec<BlockId> = Vec::new();
        let mut latches: Vec<BlockId> = Vec::new();
        let mut loop_blocks: FxHashSet<BlockId> = FxHashSet::default();
        let mut stack: Vec<BlockId> = Vec::new();
        loop_blocks.insert(bb);
        for &p in preds {
            if !cfg_info.is_reachable(p) {
                continue;
            }
            if dom.dominates(bb, p) {
                if !latches.contains(&p) {
                    latches.push(p);
                }
                if loop_blocks.insert(p) {
                    if loop_blocks.len() > MAX_LOOP_MEM_BLOCKS {
                        return None;
                    }
                    stack.push(p);
                }
            } else if !preheaders.contains(&p) {
                preheaders.push(p);
            }
        }
        if preheaders.is_empty() || preheaders.len() > 4 || latches.is_empty() {
            return None;
        }
        while let Some(n) = stack.pop() {
            for &np in cfg_info.preds(n) {
                if !cfg_info.is_reachable(np) {
                    continue;
                }
                if loop_blocks.insert(np) {
                    if loop_blocks.len() > MAX_LOOP_MEM_BLOCKS {
                        return None;
                    }
                    stack.push(np);
                }
            }
        }

        let mut store_writes: Vec<(BlockId, ValueId, ValueId, TypeId, u64)> = Vec::new();
        for &n in &loop_blocks {
            if n != bb {
                for &np in cfg_info.preds(n) {
                    if cfg_info.is_reachable(np) && !loop_blocks.contains(&np) {
                        return None;
                    }
                }
            }
            for iid in func.block_insts(n) {
                let inst = &func.insts[iid.index()];
                match inst.op {
                    Opcode::InlineAsm if is_pure_nomem_inline_asm(func, inst) => {}
                    Opcode::Store => {
                        if inst.flags.contains(InstFlags::VOLATILE)
                            || store_writes.len() >= MAX_LOOP_STORES
                        {
                            return None;
                        }
                        let ops = func.inst_raw_operands(inst);
                        if ops.len() < 2 {
                            return None;
                        }
                        let ptr = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        let ty = func.value_type(val)?;
                        let sz = u64::from(ty.byte_size(ptr_bytes)?);
                        store_writes.push((n, ptr, val, ty, sz));
                    }
                    Opcode::Memcpy
                    | Opcode::Memmove
                    | Opcode::Memset
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::Fence
                    | Opcode::VecMaskedStore
                    | Opcode::InlineAsm
                    | Opcode::IndirectCall
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd => return None,
                    Opcode::Load | Opcode::VecMaskedLoad
                        if inst.flags.contains(InstFlags::VOLATILE) =>
                    {
                        return None;
                    }
                    Opcode::Call | Opcode::TailCall | Opcode::Invoke => {
                        let is_ro = func
                            .aux_calls
                            .get(inst.aux as usize)
                            .is_some_and(|cd| match cd.target {
                                CallTarget::Direct(callee) => {
                                    effects.and_then(|m| m.get(&callee)).is_some_and(|s| s.readonly)
                                }
                                _ => false,
                            });
                        if !is_ro {
                            return None;
                        }
                    }
                    _ => {}
                }
            }
        }
        let single_latch = if latches.len() == 1 {
            Some(latches[0])
        } else {
            None
        };
        Some(LoopEntryMemInfo {
            preheaders,
            single_latch,
            store_writes,
        })
    };
    let res = compute();
    cache.insert(bb, res.clone());
    res
}

/// Filters inherited preheader `mem_state` at loop header `bb` against `info.store_writes`
/// and inductively injects `Phi`-carried memory values for loop-invariant addresses written
/// exclusively in a single `latch != bb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_seed_loop_mem_state(
    func: &Function,
    module: Option<&Module>,
    dom: &DomTree,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    bb: BlockId,
    info: &LoopEntryMemInfo,
    mem_state: &mut Vec<MemEntry>,
) {
    if mem_state.is_empty() || info.store_writes.is_empty() {
        return;
    }

    for &(_, sptr, _, _, _) in &info.store_writes {
        ensure_decomp(decomp_cache, func, module, sptr);
    }

    // Collect inductive phi-carried facts BEFORE filtering out overwritten entries from `mem_state`.
    let mut phi_seeded: Vec<MemEntry> = Vec::new();
    if let ([ph], Some(latch)) = (info.preheaders.as_slice(), info.single_latch)
        && latch != bb
    {
        for (idx, &(sbb, sptr, sval, sty, ssz)) in info.store_writes.iter().enumerate() {
            if sbb != latch {
                continue;
            }
            // Require `sptr` to be aliased by NO other store in the loop.
            let unique_write = info.store_writes.iter().enumerate().all(|(j, &(_, optr, _, _, osz))| {
                j == idx
                    || alias_cached(
                        func,
                        module,
                        escapes,
                        param_safe,
                        decomp_cache,
                        sptr,
                        ssz,
                        optr,
                        osz,
                    ) == AliasResult::NoAlias
            });
            if !unique_write {
                continue;
            }
            // Find the dominating preheader entry for `(sptr, ssz, sty)`. Because `pre_e.ptr`
            // dominates `bb`, `MustAlias(sptr, pre_e.ptr)` proves `sptr` addresses the exact
            // same loop-invariant location on every iteration even if `sptr` is recomputed in
            // `latch`.
            let pre_entry = mem_state.iter().find(|e| {
                e.size == ssz
                    && e.ty == sty
                    && e.val.is_valid()
                    && val_dominates_block(func, dom, e.ptr, bb)
                    && (e.ptr == sptr
                        || alias_cached(
                            func,
                            module,
                            escapes,
                            param_safe,
                            decomp_cache,
                            sptr,
                            ssz,
                            e.ptr,
                            e.size,
                        ) == AliasResult::MustAlias)
            });
            let Some(pre_e) = pre_entry else {
                continue;
            };
            let pre_ptr = pre_e.ptr;
            let pre_val = pre_e.val;
            // Find a `Phi` in `bb` with `(ph -> pre_val, latch -> sval)`.
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                if func.value_type(inst.result) != Some(sty) {
                    continue;
                }
                let ops = func.inst_raw_operands(inst);
                if ops.len() != 4 {
                    continue;
                }
                let (b0, v0) = (BlockId::new(ops[0]), ValueId::new(ops[1]));
                let (b1, v1) = (BlockId::new(ops[2]), ValueId::new(ops[3]));
                let matches = (b0 == *ph && v0 == pre_val && b1 == latch && v1 == sval)
                    || (b0 == latch && v0 == sval && b1 == *ph && v1 == pre_val);
                if matches {
                    phi_seeded.push(MemEntry {
                        ptr: pre_ptr,
                        size: ssz,
                        ty: sty,
                        val: inst.result,
                        const_mem: None,
                        iid: wz_ir::InstId::INVALID,
                    });
                    break;
                }
            }
        }
    }

    // Drop any preheader fact that may alias any store in the loop.
    mem_state.retain(|e| {
        info.store_writes.iter().all(|&(_, sptr, _, _, ssz)| {
            e.ptr != sptr
                && alias_cached(
                    func,
                    module,
                    escapes,
                    param_safe,
                    decomp_cache,
                    sptr,
                    ssz,
                    e.ptr,
                    e.size,
                ) == AliasResult::NoAlias
        })
    });

    mem_state.extend(phi_seeded);
}

/// Canonical `(type, sorted_incomings, result)` record for same-block `Phi` CSE.
pub(super) type SeenPhiEntry = (TypeId, Vec<(u32, u32)>, ValueId);

/// Deduplicates identical `Phi` nodes in the same basic block (same result type and
/// same resolved `(pred, val)` incoming set) during [`GvnPass`].
pub(super) fn dedup_identical_phi(
    func: &Function,
    inst: &Inst,
    replacements: &[Option<ValueId>],
    seen_phis: &mut Vec<SeenPhiEntry>,
) -> Option<ValueId> {
    if !inst.result.is_valid() {
        return None;
    }
    let ty = func.value_type(inst.result)?;
    let mut incomings: Vec<(u32, u32)> = Vec::new();
    func.for_each_phi_incoming(inst, |pred, mut v| {
        while let Some(next) = replacements.get(v.index()).copied().flatten() {
            if next == v {
                break;
            }
            v = next;
        }
        incomings.push((pred.raw(), v.raw()));
    });
    if incomings.is_empty() {
        return None;
    }
    incomings.sort_unstable();
    if let Some(&(_, _, prev)) = seen_phis
        .iter()
        .find(|&&(t, ref inc, _)| t == ty && *inc == incomings)
    {
        return Some(prev);
    }
    seen_phis.push((ty, incomings, inst.result));
    None
}

/// Returns `true` when the pointer `v` cannot address `slot`, so the lifetime markers of `slot`
/// leave memory behind `v` as it was.
pub(super) fn value_misses_slot(func: &Function, escapes: &[EscapeKind], slot: SlotId, v: ValueId) -> bool {
    escapes.get(slot.index()).is_some_and(|&e| e != EscapeKind::GlobalEscape)
        && crate::analysis::alias_scope::is_non_local_ptr_for_slot(func, slot, v)
}

#[cfg(test)]
mod tests {
    use super::super::gvn::GvnPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, ValueFlags, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn gvn_invalidates_may_alias_preheader_loads_across_storing_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "may_alias_loop_gvn",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let exit_bb;
        {
            let mut fb = mb.build_function(fid);
            // Neither parameter is NO_ALIAS, so `*p1` may alias `*p0`.
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let v0 = fb.load(p0, TypeId::I64, 8);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_iid, i_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let lim = fb.const_int(TypeId::I64, 4);
            let go = fb.icmp(ICmpPred::Ult, i_phi, lim);
            fb.branch(go, body, exit_bb);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let next_i = fb.add(i_phi, c1);
            let v_store = fb.add(v0, next_i);
            fb.store(p1, v_store, 8);
            fb.add_phi_incoming(i_iid, body, next_i);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            let reloaded = fb.load(p0, TypeId::I64, 8);
            fb.ret(&[reloaded]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        GvnPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let exit_loads = f
            .block_insts(exit_bb)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            exit_loads, 1,
            "may-alias store in loop must invalidate preheader load of *p0"
        );
    }

    #[test]
    fn gvn_eliminates_post_loop_reloads_of_disjoint_and_phi_fields() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_skip_gvn_exit",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let exit_bb;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            exit_bb = fb.create_block();
            let eof = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let has_more = fb.icmp(ICmpPred::Ult, idx0, slice_len);
            fb.branch(has_more, hdr, eof);

            fb.switch_to_block(hdr);
            let (idx_phi_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let sp = fb.const_int(TypeId::I8, 32);
            let is_ws = fb.icmp(ICmpPred::Eq, ch, sp);
            fb.branch(is_ws, body, exit_bb);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx_phi, c1);
            let p_idx_b = fb.ptr_offset(de, c40);
            fb.store(p_idx_b, idx1, 8);
            let cont = fb.icmp(ICmpPred::Ult, idx1, slice_len);
            fb.add_phi_incoming(idx_phi_iid, body, idx1);
            fb.branch(cont, hdr, eof);

            fb.switch_to_block(exit_bb);
            let p_len2 = fb.ptr_offset(de, c32);
            let p_idx2 = fb.ptr_offset(de, c40);
            let len_reloaded = fb.load(p_len2, TypeId::I64, 8);
            let idx_reloaded = fb.load(p_idx2, TypeId::I64, 8);
            let sum = fb.add(len_reloaded, idx_reloaded);
            fb.ret(&[sum]);

            fb.switch_to_block(eof);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        GvnPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let exit_loads = f
            .block_insts(exit_bb)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            exit_loads, 0,
            "both disjoint `len` and inductive `idx` reloads in exit_bb must be eliminated"
        );
    }

    #[test]
    fn gvn_deduplicates_identical_phis_in_same_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "dedup_phis",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        {
            let mut fb = mb.build_function(fid);
            let init = fb.param(0);
            let lim = fb.param(1);
            let entry = fb.create_block();
            hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p1_iid, p1) = fb.phi(TypeId::I64, &[(entry, init)]);
            let (p2_iid, p2) = fb.phi(TypeId::I64, &[(entry, init)]);
            let go = fb.icmp(ICmpPred::Ult, p1, lim);
            fb.branch(go, body, exit);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let next = fb.add(p1, c1);
            fb.add_phi_incoming(p1_iid, body, next);
            fb.add_phi_incoming(p2_iid, body, next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        GvnPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let phis = f
            .block_insts(hdr)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Phi)
            .count();
        assert_eq!(phis, 1, "identical Phis in hdr must coalesce to a single Phi");
    }
}
