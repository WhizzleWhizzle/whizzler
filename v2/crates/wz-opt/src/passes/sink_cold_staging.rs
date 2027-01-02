//! Sinks hot-path stack staging writes (`Store`/`Memcpy`) into a unique cold `Invoke`/`Call`
//! successor when the staging slot is only observed along the cold/unwind path (or when a
//! downstream fast-path `Memcpy` can read directly from an unmodified `NO_ALIAS` parameter).
//!
//! Eliminates dead fast-path stack staging on `Vec::push(T)` for `Drop` types under Win64 SEH
//! (e.g. `regex_automata::nfa::thompson::Inner::add` and `Builder::add`), where MIR stages `T`
//! into a stack slot before `if len == cap { invoke RawVec::grow_one() }` solely so the SEH
//! `CleanupPad` can drop `T` if `grow_one` unwinds.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::alias::{
    AliasResult, alias_with_module_and_param_safe, compute_escape_map,
    compute_noalias_param_safe_in_blocks, param_is_noalias, ptr_base_param,
};
use crate::analysis::{CfgInfo, DomTree, Tier};
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

const MAX_SINK_WRITES: usize = 8;

/// Dedicated pre-`StackColoringPass` function pass that sinks dead-on-fast-path staging writes
/// into cold `Invoke`/`Call` blocks before stack coloring merges disjoint slot lifetimes.
#[derive(Copy, Clone, Debug, Default)]
pub struct SinkColdStagingPass;

impl FunctionPass for SinkColdStagingPass {
    fn name(&self) -> &'static str {
        "sink-cold-staging"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg.level.is_optimized() {
            return Ok(PreservedAnalyses::ALL);
        }
        if sink(func, module, cfg.target.target.pointer_bytes() as u32, analyses) {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Sinks cold-only staging `Store`/`Memcpy` instructions out of hot branches into single-pred
/// cold successors. Returns `true` if any instruction was moved or rewritten.
pub(super) fn sink(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if func.meta.cold || func.blocks.len() < 3 || func.slots.is_empty() {
        return false;
    }
    // Fast O(I) pre-scan: require at least one Invoke/Call and one conditional Branch.
    let mut has_call_or_invoke = false;
    let mut has_branch = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_valid() {
            match func.insts[last.index()].op {
                Opcode::Branch => has_branch = true,
                Opcode::Invoke => has_call_or_invoke = true,
                _ => {}
            }
        }
        if !has_call_or_invoke {
            for iid in func.block_insts(bb) {
                if matches!(func.insts[iid.index()].op, Opcode::Call | Opcode::Invoke) {
                    has_call_or_invoke = true;
                    break;
                }
            }
        }
    }
    if !has_call_or_invoke || !has_branch {
        return false;
    }

    let (cfg, dom, tiers, effects) = {
        let tiers = analyses.cold_tiers(func, module).tiers.clone();
        let (cfg, dom, effects) = analyses.cfg_dom_effects(func);
        (cfg.clone(), dom.clone(), tiers, effects.cloned())
    };
    let (slot_of, slot_tainted) = trace_slot_offsets(func);
    let escapes = compute_escape_map(func, effects.as_ref());

    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let bb_hot = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb_hot)
            || tiers[bi] == Tier::Cold
            || func.blocks[bi].cold
            || func.blocks[bi].region.is_valid()
        {
            continue;
        }
        let last = func.blocks[bi].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&func.insts[last.index()]);
        if tops.len() < 3 {
            continue;
        }
        let (bt, bf) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
        if bt == bf {
            continue;
        }
        let (bb_cold, bb_fast) = if is_cold_invoke_sink_target(func, &cfg, &tiers, bb_hot, bt, bf) {
            (bt, bf)
        } else if is_cold_invoke_sink_target(func, &cfg, &tiers, bb_hot, bf, bt) {
            (bf, bt)
        } else {
            continue;
        };

        if try_sink_hot_block_staging(
            func,
            module,
            ptr_bytes,
            &cfg,
            &dom,
            &escapes,
            effects.as_ref(),
            &slot_of,
            &slot_tainted,
            bb_hot,
            bb_cold,
            bb_fast,
        ) {
            changed = true;
        }
    }
    changed
}

fn is_cold_invoke_sink_target(
    func: &Function,
    cfg: &CfgInfo,
    tiers: &[Tier],
    bb_hot: BlockId,
    cand_cold: BlockId,
    cand_fast: BlockId,
) -> bool {
    let ci = cand_cold.index();
    let fi = cand_fast.index();
    if ci >= func.blocks.len() || fi >= func.blocks.len() {
        return false;
    }
    if !(func.blocks[ci].cold || tiers[ci] == Tier::Cold)
        || func.blocks[fi].cold
        || tiers[fi] == Tier::Cold
        || func.blocks[ci].region.is_valid()
    {
        return false;
    }
    if cfg.preds(cand_cold) != [bb_hot] {
        return false;
    }
    // Require `cand_cold` to actually perform an `Invoke`/`Call`/`Trap`/`Unreachable` so we only
    // sink into genuine cold slow paths.
    let last = func.blocks[ci].last_inst;
    if last.is_valid()
        && matches!(
            func.insts[last.index()].op,
            Opcode::Invoke | Opcode::Trap | Opcode::Unreachable
        )
    {
        return true;
    }
    func.block_insts(cand_cold)
        .any(|id| matches!(func.insts[id.index()].op, Opcode::Call | Opcode::Invoke))
}

/// Traces `AddrOfSlot` + constant `PtrOffset` + pointer `Bitcast` across `func`, recording
/// `(slot, byte_offset)` for each derived pointer and marking a slot tainted if any derived
/// pointer flows through non-constant `PtrOffset`, `Phi`, `Select`, non-ptr `Bitcast`, or
/// stored-as-value `Store`.
fn trace_slot_offsets(func: &Function) -> (FxHashMap<ValueId, (SlotId, i64)>, Vec<bool>) {
    let mut map: FxHashMap<ValueId, (SlotId, i64)> = FxHashMap::default();
    let mut tainted = vec![false; func.slots.len()];
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && inst.result.is_valid()
                && let Some(&s_raw) = func.inst_raw_operands(inst).first()
            {
                let sl = SlotId::new(s_raw);
                if sl.index() < func.slots.len() && !func.slots[sl.index()].scalable {
                    map.insert(inst.result, (sl, 0));
                }
            }
        }
    }
    for _ in 0..6 {
        let mut added = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if !inst.result.is_valid() || map.contains_key(&inst.result) {
                    continue;
                }
                let ops = func.inst_raw_operands(inst);
                match inst.op {
                    Opcode::Bitcast
                        if func.value_type(inst.result) == Some(TypeId::PTR) && ops.len() == 1 =>
                    {
                        if let Some(&info) = map.get(&ValueId::new(ops[0])) {
                            map.insert(inst.result, info);
                            added = true;
                        }
                    }
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        if let Some(&(sl, off)) = map.get(&ValueId::new(ops[0])) {
                            if let Some((c, _)) = const_int_of(func, ValueId::new(ops[1])) {
                                let new_off = off.wrapping_add(c as i64);
                                map.insert(inst.result, (sl, new_off));
                                added = true;
                            } else {
                                tainted[sl.index()] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Load | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Call | Opcode::Invoke
                | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    if inst.op == Opcode::Bitcast
                        && func.value_type(inst.result) != Some(TypeId::PTR)
                        && let Some(&r) = ops.first()
                        && let Some(&(sl, _)) = map.get(&ValueId::new(r))
                    {
                        tainted[sl.index()] = true;
                    }
                    if inst.op == Opcode::PtrOffset
                        && let Some(&r) = ops.get(1)
                        && let Some(&(sl, _)) = map.get(&ValueId::new(r))
                    {
                        tainted[sl.index()] = true;
                    }
                }
                Opcode::Store => {
                    if let Some(&val_raw) = ops.get(1)
                        && let Some(&(sl, _)) = map.get(&ValueId::new(val_raw))
                    {
                        tainted[sl.index()] = true;
                    }
                }
                _ => {
                    for_each_inst_value_use(func, inst, |v| {
                        if let Some(&(sl, _)) = map.get(&v) {
                            tainted[sl.index()] = true;
                        }
                    });
                }
            }
        }
    }
    (map, tainted)
}

fn collect_reachable_avoiding(cfg: &CfgInfo, n: usize, start: BlockId, avoid: BlockId) -> Vec<bool> {
    let mut vis = vec![false; n];
    if start == avoid || start.index() >= n {
        return vis;
    }
    let mut q = VecDeque::new();
    vis[start.index()] = true;
    q.push_back(start);
    while let Some(b) = q.pop_front() {
        for &s in cfg.succs(b) {
            if s != avoid && s.index() < n && !vis[s.index()] {
                vis[s.index()] = true;
                q.push_back(s);
            }
        }
    }
    vis
}

fn collect_reaching(cfg: &CfgInfo, n: usize, target: BlockId) -> Vec<bool> {
    let mut vis = vec![false; n];
    if target.index() >= n {
        return vis;
    }
    let mut q = VecDeque::new();
    vis[target.index()] = true;
    q.push_back(target);
    while let Some(b) = q.pop_front() {
        for &p in cfg.preds(b) {
            if p.index() < n && !vis[p.index()] {
                vis[p.index()] = true;
                q.push_back(p);
            }
        }
    }
    vis
}

#[derive(Clone, Copy)]
enum FastRead {
    Memcpy {
        bb: BlockId,
        iid: InstId,
    },
    Load {
        bb: BlockId,
        iid: InstId,
        off: i64,
        size: u64,
    },
}

impl FastRead {
    fn bb(self) -> BlockId {
        match self {
            Self::Memcpy { bb, .. } | Self::Load { bb, .. } => bb,
        }
    }

    fn iid(self) -> InstId {
        match self {
            Self::Memcpy { iid, .. } | Self::Load { iid, .. } => iid,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_sink_hot_block_staging(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    cfg: &CfgInfo,
    dom: &DomTree,
    escapes: &[crate::analysis::EscapeKind],
    effects: Option<&FxHashMap<wz_ir::FuncId, crate::analysis::FnEffectSummary>>,
    slot_of: &FxHashMap<ValueId, (SlotId, i64)>,
    slot_tainted: &[bool],
    bb_hot: BlockId,
    bb_cold: BlockId,
    bb_fast: BlockId,
) -> bool {
    // Collect candidate non-volatile `Store`/`Memcpy` writes to fixed stack slots inside `bb_hot`.
    let hot_insts: Vec<InstId> = func.block_insts(bb_hot).collect();
    let mut writes_by_slot: FxHashMap<SlotId, Vec<(usize, InstId)>> = FxHashMap::default();
    for (pos, &iid) in hot_insts.iter().enumerate() {
        let inst = &func.insts[iid.index()];
        if inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        if matches!(inst.op, Opcode::Store | Opcode::Memcpy)
            && let Some(&dst_raw) = func.inst_raw_operands(inst).first()
            && let Some(&(sl, _)) = slot_of.get(&ValueId::new(dst_raw))
            && !slot_tainted[sl.index()]
        {
            writes_by_slot.entry(sl).or_default().push((pos, iid));
        }
    }
    if writes_by_slot.is_empty() {
        return false;
    }

    let n_blocks = func.blocks.len();
    let vis_fast = collect_reachable_avoiding(cfg, n_blocks, bb_fast, bb_cold);
    let reaching_hot = collect_reaching(cfg, n_blocks, bb_hot);

    let mut cand_slots: Vec<SlotId> = writes_by_slot.keys().copied().collect();
    cand_slots.sort_by_key(|s| s.raw());
    let mut changed = false;

    for sl in cand_slots {
        let Some(ws) = writes_by_slot.get(&sl) else {
            continue;
        };
        if ws.is_empty() || ws.len() > MAX_SINK_WRITES {
            continue;
        }
        let write_set: FxHashSet<InstId> = ws.iter().map(|&(_, id)| id).collect();
        let first_w_pos = ws[0].0;

        // Ensure no memory barrier / call / store after the first write in `bb_hot` could read `sl`
        // or clobber a `Memcpy` source.
        let has_memcpy_w = ws
            .iter()
            .any(|&(_, id)| func.insts[id.index()].op == Opcode::Memcpy);
        let mut hot_tail_ok = true;
        for &iid in &hot_insts[first_w_pos..] {
            if write_set.contains(&iid) {
                continue;
            }
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            if matches!(
                inst.op,
                Opcode::Call
                    | Opcode::Invoke
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::AtomicLoad
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::Fence
                    | Opcode::InlineAsm
                    | Opcode::InlineAsmBr
            ) {
                hot_tail_ok = false;
                break;
            }
            if has_memcpy_w
                && matches!(
                    inst.op,
                    Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                )
            {
                hot_tail_ok = false;
                break;
            }
            // Reject any read/other write of `sl` in `bb_hot` after `first_w_pos`.
            let mut touches_sl = false;
            for_each_inst_value_use(func, inst, |v| {
                if slot_of.get(&v).is_some_and(|&(s, _)| s == sl) {
                    touches_sl = true;
                }
            });
            if touches_sl
                && !matches!(
                    inst.op,
                    Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart | Opcode::LifetimeEnd
                )
            {
                hot_tail_ok = false;
                break;
            }
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && ops.first().copied() == Some(sl.raw())
            {
                hot_tail_ok = false;
                break;
            }
        }
        if !hot_tail_ok {
            continue;
        }

        // Classify every non-address use of `sl` in `reaching_hot` (outside `write_set`) and
        // `vis_fast`, and check whether `sl` is actually observed outside `reaching_hot ∪ vis_fast`.
        let mut reaching_bad = false;
        let mut fast_reads: Vec<FastRead> = Vec::new();
        let mut fast_bad = false;
        let mut used_outside_fast = false;

        for bi in 0..n_blocks {
            let bb = BlockId::from_usize(bi);
            let in_reach = reaching_hot[bi];
            let in_fast = vis_fast[bi];
            for iid in func.block_insts(bb) {
                if write_set.contains(&iid) {
                    continue;
                }
                let inst = &func.insts[iid.index()];
                if matches!(
                    inst.op,
                    Opcode::AddrOfSlot
                        | Opcode::PtrOffset
                        | Opcode::Bitcast
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                ) {
                    continue;
                }
                let mut uses_sl = false;
                for_each_inst_value_use(func, inst, |v| {
                    if slot_of.get(&v).is_some_and(|&(s, _)| s == sl) {
                        uses_sl = true;
                    }
                });
                if !uses_sl {
                    continue;
                }
                if in_reach && !in_fast {
                    // An earlier store to `sl` before `bb_hot` is fine only if `sl` is never read
                    // or escaped there; reject any non-store or any use in `reaching_hot`.
                    reaching_bad = true;
                } else if in_fast {
                    if inst.op == Opcode::Memcpy
                        && !inst.flags.contains(InstFlags::VOLATILE)
                        && func
                            .inst_raw_operands(inst)
                            .get(1)
                            .is_some_and(|&r| slot_of.get(&ValueId::new(r)) == Some(&(sl, 0)))
                        && func
                            .inst_raw_operands(inst)
                            .first()
                            .is_none_or(|&r| slot_of.get(&ValueId::new(r)).is_none_or(|&(s, _)| s != sl))
                    {
                        fast_reads.push(FastRead::Memcpy { bb, iid });
                    } else if inst.op == Opcode::Load
                        && !inst.flags.contains(InstFlags::VOLATILE)
                        && inst.result.is_valid()
                        && let Some(&ptr_raw) = func.inst_raw_operands(inst).first()
                        && let Some(&(s, off)) = slot_of.get(&ValueId::new(ptr_raw))
                        && s == sl
                        && off >= 0
                        && let Some(sz) = func
                            .value_type(inst.result)
                            .and_then(|ty| ty.byte_size(ptr_bytes))
                    {
                        fast_reads.push(FastRead::Load {
                            bb,
                            iid,
                            off,
                            size: u64::from(sz),
                        });
                    } else {
                        fast_bad = true;
                    }
                } else {
                    used_outside_fast = true;
                }
            }
        }
        if reaching_bad || fast_bad || !used_outside_fast {
            continue;
        }

        // Case A (`Inner::add`): ZERO reads/uses of `sl` anywhere in `vis_fast`!
        // Simply sink all `ws` directly to the top of `bb_cold`.
        if fast_reads.is_empty() {
            sink_writes_to_cold_top(func, bb_cold, ws);
            changed = true;
            continue;
        }

        // Case B (`Builder::add`): Single `Memcpy(sl+0, src_noalias, N)` in `bb_hot` + fast-path
        // `Memcpy(dst, sl+0, N)` and/or `Load(sl+off)` reads (e.g. SLP `v128<i64>` or scalar
        // `i64` loads) in `vis_fast` (non-loop `bb_hot`). Forward fast-path reads directly to
        // `src_noalias` (+ `off`) and sink `Memcpy(sl+0, src_noalias, N)` into `bb_cold` for
        // unwind safety!
        if vis_fast[bb_hot.index()] || ws.len() != 1 || fast_reads.len() > 16 {
            continue;
        }
        let w_iid = ws[0].1;
        let w_inst = func.insts[w_iid.index()];
        if w_inst.op != Opcode::Memcpy {
            continue;
        }
        let w_ops = func.inst_raw_operands(&w_inst);
        if w_ops.len() < 4 || slot_of.get(&ValueId::new(w_ops[0])) != Some(&(sl, 0)) {
            continue;
        }
        let src = ValueId::new(w_ops[1]);
        let w_align = w_ops[3].max(1);
        let Some((w_len, _)) = const_int_of(func, ValueId::new(w_ops[2])) else {
            continue;
        };
        if w_len == 0 {
            continue;
        }
        let Ok(len_u64) = u64::try_from(w_len) else {
            continue;
        };
        let Some(p_idx) = ptr_base_param(func, src) else {
            continue;
        };
        if !param_is_noalias(func, p_idx) {
            continue;
        }

        let mut reads_valid = true;
        let mut reaching_any = vec![false; n_blocks];
        for &fr in &fast_reads {
            if !dom.dominates(bb_hot, fr.bb()) {
                reads_valid = false;
                break;
            }
            match fr {
                FastRead::Memcpy { iid, .. } => {
                    let r_inst = func.insts[iid.index()];
                    let r_ops = func.inst_raw_operands(&r_inst);
                    let r_len_ok = r_ops.len() >= 4
                        && const_int_of(func, ValueId::new(r_ops[2])).is_some_and(|(l, _)| l == w_len);
                    if !r_len_ok {
                        reads_valid = false;
                        break;
                    }
                }
                FastRead::Load { off, size, .. } => {
                    let end_ok = u64::try_from(off)
                        .ok()
                        .and_then(|o| o.checked_add(size))
                        .is_some_and(|end| end <= len_u64);
                    if !end_ok {
                        reads_valid = false;
                        break;
                    }
                }
            }
            let r_mask = collect_reaching(cfg, n_blocks, fr.bb());
            for (dst_b, src_b) in reaching_any.iter_mut().zip(r_mask.iter()) {
                *dst_b |= *src_b;
            }
        }
        if !reads_valid {
            continue;
        }

        // Compute the predecessor-closed block set reaching any fast-path read (automatically
        // includes `bb0..bb_hot`, `bb_cold`, and all `fr.bb()` while excluding sibling error paths
        // like `state_id_limit` and `bb_cold`'s unwind cleanup pads) and verify `src` (`p_idx`) is
        // strictly uncaptured and never written or passed to any call anywhere reaching a read.
        let region_blocks: Vec<BlockId> = (0..n_blocks)
            .filter(|&bi| reaching_any[bi])
            .map(BlockId::from_usize)
            .collect();
        let region_psafe = compute_noalias_param_safe_in_blocks(func, &region_blocks, effects);
        if region_psafe.get(p_idx as usize).copied() != Some(true) {
            continue;
        }
        if region_may_mutate_param(func, &region_blocks, p_idx) {
            continue;
        }
        // Check `Memcpy` destination non-overlap + verify no intervening store/call in `vis_fast`
        // before a fast-path read can alias `src`.
        let mut alias_ok = true;
        for &fr in &fast_reads {
            if let FastRead::Memcpy { iid, .. } = fr {
                let dst = ValueId::new(func.inst_raw_operands(&func.insts[iid.index()])[0]);
                if alias_with_module_and_param_safe(
                    func,
                    module,
                    escapes,
                    &region_psafe,
                    dst,
                    len_u64,
                    src,
                    len_u64,
                ) != AliasResult::NoAlias
                {
                    alias_ok = false;
                    break;
                }
            }
        }
        if !alias_ok
            || fast_region_may_clobber_param(
                func,
                module,
                ptr_bytes,
                cfg,
                escapes,
                &region_psafe,
                &vis_fast,
                &reaching_any,
                &fast_reads,
                src,
                len_u64,
            )
        {
            continue;
        }

        // Rewrite every fast-path `Memcpy`/`Load` to read directly from `src` (+ `off`) and sink
        // `w_iid` (`Memcpy(sl+0, src, N)`) into `bb_cold`.
        for fr in fast_reads {
            match fr {
                FastRead::Memcpy { iid, .. } => {
                    let r_inst = func.insts[iid.index()];
                    let r_ops = func.inst_raw_operands(&r_inst);
                    let dst = ValueId::new(r_ops[0]);
                    let r_len_raw = r_ops[2];
                    let r_align = r_ops[3].max(1);
                    let eff_align = w_align.min(r_align).max(1);
                    let (os, ol) = func.push_operands(&[dst.raw(), src.raw(), r_len_raw, eff_align]);
                    let r_mut = &mut func.insts[iid.index()];
                    r_mut.ops_start = os;
                    r_mut.ops_len = ol;
                }
                FastRead::Load { iid, off, .. } => {
                    let load_align = func
                        .inst_raw_operands(&func.insts[iid.index()])
                        .get(1)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let (new_ptr, eff_align) = if off == 0 {
                        (src, load_align.min(w_align).max(1))
                    } else {
                        let off_u64 = off as u64;
                        let off_align = 1u32 << off_u64.trailing_zeros().min(30);
                        let c_idx = func.aux_consts.len() as u32;
                        func.aux_consts.push(ConstData::Int(u128::from(off_u64)));
                        let c_est = func.insts.len() as u32;
                        let c_val = func.alloc_value(c_est, TypeId::I64, ValueFlags::CONST);
                        let c_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::ConstInt,
                                flags: InstFlags::NONE,
                                result: c_val,
                                ops_start: c_idx,
                                ops_len: 0,
                                aux: 0,
                            },
                        );
                        func.values[c_val.index()].def = c_iid.raw();

                        let p_est = func.insts.len() as u32;
                        let p_val = func.alloc_value(p_est, TypeId::PTR, ValueFlags::NONE);
                        let (p_os, p_ol) = func.push_operands(&[src.raw(), c_val.raw()]);
                        let p_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::PtrOffset,
                                flags: InstFlags::NONE,
                                result: p_val,
                                ops_start: p_os,
                                ops_len: p_ol,
                                aux: 0,
                            },
                        );
                        func.values[p_val.index()].def = p_iid.raw();
                        (p_val, load_align.min(w_align).min(off_align).max(1))
                    };
                    let (os, ol) = func.push_operands(&[new_ptr.raw(), eff_align]);
                    let r_mut = &mut func.insts[iid.index()];
                    r_mut.ops_start = os;
                    r_mut.ops_len = ol;
                }
            }
        }

        sink_writes_to_cold_top(func, bb_cold, ws);
        changed = true;
    }

    changed
}

/// Returns `true` if any store/memcpy/call in `vis_fast ∩ reaching_any` that can execute before
/// a fast-path read may alias or clobber `[src, src + len)`.
#[allow(clippy::too_many_arguments)]
fn fast_region_may_clobber_param(
    func: &Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    cfg: &CfgInfo,
    escapes: &[crate::analysis::EscapeKind],
    region_psafe: &[bool],
    vis_fast: &[bool],
    reaching_any: &[bool],
    fast_reads: &[FastRead],
    src: ValueId,
    len_u64: u64,
) -> bool {
    let mut read_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut read_iids: FxHashSet<InstId> = FxHashSet::default();
    for &fr in fast_reads {
        read_bbs.insert(fr.bb());
        read_iids.insert(fr.iid());
    }
    let n_blocks = func.blocks.len();
    for bi in 0..n_blocks {
        if !vis_fast[bi] || !reaching_any[bi] {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        // Check whether `bb` can reach another block in `read_bbs` along `>= 1` edges.
        let reaches_other_read = {
            let mut vis = vec![false; n_blocks];
            let mut q = VecDeque::new();
            let mut hit = false;
            for &s in cfg.succs(bb) {
                if s.index() < n_blocks && vis_fast[s.index()] && !vis[s.index()] {
                    if read_bbs.contains(&s) {
                        hit = true;
                        break;
                    }
                    vis[s.index()] = true;
                    q.push_back(s);
                }
            }
            while !hit && let Some(cur) = q.pop_front() {
                for &s in cfg.succs(cur) {
                    if s.index() < n_blocks && vis_fast[s.index()] && !vis[s.index()] {
                        if read_bbs.contains(&s) {
                            hit = true;
                            break;
                        }
                        vis[s.index()] = true;
                        q.push_back(s);
                    }
                }
            }
            hit
        };
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        let scan_end = if reaches_other_read {
            insts.len()
        } else {
            insts
                .iter()
                .rposition(|id| read_iids.contains(id))
                .unwrap_or(0)
        };
        for &iid in &insts[..scan_end] {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Store if ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let sz = func
                        .value_type(ValueId::new(ops[1]))
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map_or(u64::MAX, u64::from);
                    if alias_with_module_and_param_safe(
                        func, module, escapes, region_psafe, dst, sz, src, len_u64,
                    ) != AliasResult::NoAlias
                    {
                        return true;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset if ops.len() >= 3 => {
                    let dst = ValueId::new(ops[0]);
                    let sz = const_int_of(func, ValueId::new(ops[2]))
                        .and_then(|(l, _)| u64::try_from(l).ok())
                        .unwrap_or(u64::MAX);
                    if alias_with_module_and_param_safe(
                        func, module, escapes, region_psafe, dst, sz, src, len_u64,
                    ) != AliasResult::NoAlias
                    {
                        return true;
                    }
                }
                Opcode::VecMaskedStore
                | Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => return true,
                _ => {}
            }
        }
    }
    false
}

/// Returns `true` if any instruction in `blocks` directly writes through a pointer derived from
/// parameter `p_idx` or passes `p_idx` to a call/invoke/asm.
fn region_may_mutate_param(func: &Function, blocks: &[BlockId], p_idx: u32) -> bool {
    let Some(&p_val) = func.params.get(p_idx as usize) else {
        return true;
    };
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    derived.insert(p_val);
    for _ in 0..4 {
        let mut added = false;
        for &bb in blocks {
            for iid in func.block_insts(bb) {
                let inst = &func.insts[iid.index()];
                if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && inst.result.is_valid()
                    && func
                        .inst_raw_operands(inst)
                        .first()
                        .is_some_and(|&r| derived.contains(&ValueId::new(r)))
                    && derived.insert(inst.result)
                {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    for &bb in blocks {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        && ops.first().is_some_and(|&r| derived.contains(&ValueId::new(r)))
                    {
                        return true;
                    }
                }
                Opcode::Store | Opcode::Memset | Opcode::VecMaskedStore => {
                    if ops.first().is_some_and(|&r| derived.contains(&ValueId::new(r)))
                        || ops.get(1).is_some_and(|&r| derived.contains(&ValueId::new(r)))
                    {
                        return true;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if ops.first().is_some_and(|&r| derived.contains(&ValueId::new(r))) {
                        return true;
                    }
                }
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::ICmp => {}
                _ => {
                    let mut bad = false;
                    for_each_inst_value_use(func, inst, |v| {
                        if derived.contains(&v) {
                            bad = true;
                        }
                    });
                    if bad {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn sink_writes_to_cold_top(func: &mut Function, bb_cold: BlockId, ws: &[(usize, InstId)]) {
    // Insert right before the first non-Phi instruction of `bb_cold` (preserving relative order).
    let mut insert_before = func.blocks[bb_cold.index()].first_inst;
    while insert_before.is_valid() && func.insts[insert_before.index()].op == Opcode::Phi {
        insert_before = func.inst_links[insert_before.index()].next;
    }
    if !insert_before.is_valid() {
        return;
    }
    for &(_, wid) in ws {
        super::move_inst_before(func, wid, insert_before);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, Signature, TypeId, ValueFlags, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use super::SinkColdStagingPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn sinks_dead_on_fast_path_staging_stores_into_cold_invoke_block() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let grow = mb.declare_extern(
            "grow_one",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_fn = mb.declare_extern(
            "drop_elem",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "vec_push_like",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (bb_hot, bb_cold);
        {
            let mut b = mb.build_function(fid);
            let vec_p = b.param(0);
            let len = b.param(1);
            let cap = b.param(2);
            let val = b.param(3);
            let s_tmp = b.create_slot(8, 8);

            let b_hot = b.create_block();
            let b_cold = b.create_block();
            let b_fast = b.create_block();
            let b_eh = b.create_block();
            bb_hot = b_hot;
            bb_cold = b_cold;

            b.switch_to_block(b_hot);
            let sp = b.addr_of_slot(s_tmp);
            b.store(sp, val, 8);
            let need_grow = b.icmp(ICmpPred::Eq, len, cap);
            b.branch(need_grow, b_cold, b_fast);

            b.switch_to_block(b_cold);
            let _ = b.invoke(grow, &[vec_p], TypeId::VOID, b_fast, b_eh, None, None);

            b.switch_to_block(b_eh);
            let (_, pad) = b.cleanup_pad(None, &[]);
            let _ = b.call(drop_fn, &[sp], TypeId::VOID, None, Some(pad));
            b.cleanup_ret(pad, None);

            b.switch_to_block(b_fast);
            b.store(vec_p, val, 8);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        m.functions[0].blocks[bb_cold.index()].cold = true;
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SinkColdStagingPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let hot_stores = f
            .block_insts(bb_hot)
            .filter(|&id| f.insts[id.index()].op == Opcode::Store)
            .count();
        let cold_stores = f
            .block_insts(bb_cold)
            .filter(|&id| f.insts[id.index()].op == Opcode::Store)
            .count();
        assert_eq!(hot_stores, 0, "staging store must be sunk out of hot block");
        assert_eq!(cold_stores, 1, "staging store must land before cold invoke");
    }

    #[test]
    fn forwards_and_sinks_noalias_param_memcpy_across_cold_invoke_with_sibling_drop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let grow = mb.declare_extern(
            "grow_one",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_fn = mb.declare_extern(
            "drop_state",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "builder_add_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (bb_hot, bb_cold, bb_fast);
        {
            let mut b = mb.build_function(fid);
            let vec_p = b.param(0);
            let state_p = b.param(1);
            b.add_value_flags(vec_p, ValueFlags::NO_ALIAS);
            b.add_value_flags(state_p, ValueFlags::NO_ALIAS);
            let len = b.param(2);
            let cap = b.param(3);
            let s_tmp = b.create_slot(32, 8);

            let b_entry = b.create_block();
            let b_err = b.create_block();
            let b_hot = b.create_block();
            let b_cold = b.create_block();
            let b_fast = b.create_block();
            let b_eh = b.create_block();
            bb_hot = b_hot;
            bb_cold = b_cold;
            bb_fast = b_fast;

            b.switch_to_block(b_entry);
            let c_lim = b.const_int(TypeId::I64, 1000);
            let too_big = b.icmp(ICmpPred::Ugt, len, c_lim);
            b.branch(too_big, b_err, b_hot);

            // Sibling error block drops `state_p` directly (like `Builder::add` `state_id_limit`).
            b.switch_to_block(b_err);
            let _ = b.call(drop_fn, &[state_p], TypeId::VOID, None, None);
            b.ret(&[]);

            b.switch_to_block(b_hot);
            let sp = b.addr_of_slot(s_tmp);
            let c32 = b.const_int(TypeId::I64, 32);
            b.memcpy(sp, state_p, c32, 8, false);
            let need_grow = b.icmp(ICmpPred::Eq, len, cap);
            b.branch(need_grow, b_cold, b_fast);

            b.switch_to_block(b_cold);
            let _ = b.invoke(grow, &[vec_p], TypeId::VOID, b_fast, b_eh, None, None);

            b.switch_to_block(b_eh);
            let (_, pad) = b.cleanup_pad(None, &[]);
            let _ = b.call(drop_fn, &[sp], TypeId::VOID, None, Some(pad));
            b.cleanup_ret(pad, None);

            b.switch_to_block(b_fast);
            let buf = b.load(vec_p, TypeId::PTR, 8);
            b.memcpy(buf, sp, c32, 8, false);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        m.functions[0].blocks[bb_cold.index()].cold = true;
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SinkColdStagingPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let hot_mc = f
            .block_insts(bb_hot)
            .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
            .count();
        let cold_mc = f
            .block_insts(bb_cold)
            .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
            .count();
        let fast_mc_src = f
            .block_insts(bb_fast)
            .find(|&id| f.insts[id.index()].op == Opcode::Memcpy)
            .map(|id| f.inst_raw_operands(&f.insts[id.index()])[1]);
        assert_eq!(hot_mc, 0, "staging memcpy must be sunk out of hot block");
        assert_eq!(cold_mc, 1, "staging memcpy must execute before cold invoke");
        assert_eq!(
            fast_mc_src,
            Some(f.params[1].raw()),
            "fast-path memcpy must read directly from NO_ALIAS state_p"
        );
    }

    #[test]
    fn forwards_and_sinks_slp_vector_loads_from_staging_slot_like_thinlto_builder_add() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let grow = mb.declare_extern(
            "grow_one",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_fn = mb.declare_extern(
            "drop_raw_vec",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "builder_add_slp_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (bb_hot, bb_cold, bb_fast);
        {
            let mut b = mb.build_function(fid);
            let vec_p = b.param(0);
            let state_p = b.param(1);
            b.add_value_flags(vec_p, ValueFlags::NO_ALIAS);
            b.add_value_flags(state_p, ValueFlags::NO_ALIAS);
            let len = b.param(2);
            let cap = b.param(3);
            let s_tmp = b.create_slot(32, 8);

            let b_hot = b.create_block();
            let b_cold = b.create_block();
            let b_fast = b.create_block();
            let b_eh = b.create_block();
            bb_hot = b_hot;
            bb_cold = b_cold;
            bb_fast = b_fast;

            b.switch_to_block(b_hot);
            let sp = b.addr_of_slot(s_tmp);
            let c32 = b.const_int(TypeId::I64, 32);
            let c16 = b.const_int(TypeId::I64, 16);
            let c8 = b.const_int(TypeId::I64, 8);
            b.memcpy(sp, state_p, c32, 8, false);
            let need_grow = b.icmp(ICmpPred::Eq, len, cap);
            b.branch(need_grow, b_cold, b_fast);

            b.switch_to_block(b_cold);
            let _ = b.invoke(grow, &[vec_p], TypeId::VOID, b_fast, b_eh, None, None);

            // Inlined drop_glue in CleanupPad: loads tag at +0 and calls drop at +8.
            b.switch_to_block(b_eh);
            let (_, pad) = b.cleanup_pad(None, &[]);
            let _tag = b.load(sp, TypeId::I32, 8);
            let sp8 = b.ptr_offset(sp, c8);
            let _ = b.call(drop_fn, &[sp8], TypeId::VOID, None, Some(pad));
            b.cleanup_ret(pad, None);

            // Fast path uses SLP-vectorized `v128<i64>` loads from `sp+0` and `sp+16`.
            b.switch_to_block(b_fast);
            let buf = b.load(vec_p, TypeId::PTR, 8);
            let v0 = b.load(sp, TypeId::V128_I64, 8);
            let sp16 = b.ptr_offset(sp, c16);
            let v1 = b.load(sp16, TypeId::V128_I64, 8);
            b.store(buf, v0, 8);
            let buf16 = b.ptr_offset(buf, c16);
            b.store(buf16, v1, 8);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        m.functions[0].blocks[bb_cold.index()].cold = true;
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SinkColdStagingPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let hot_mc = f
            .block_insts(bb_hot)
            .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
            .count();
        let cold_mc = f
            .block_insts(bb_cold)
            .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(hot_mc, 0, "staging memcpy must be sunk out of hot block");
        assert_eq!(cold_mc, 1, "staging memcpy must execute before cold invoke");
        let fast_vloads: Vec<wz_ir::ValueId> = f
            .block_insts(bb_fast)
            .filter(|&id| {
                let inst = &f.insts[id.index()];
                inst.op == Opcode::Load && f.value_type(inst.result) == Some(TypeId::V128_I64)
            })
            .map(|id| wz_ir::ValueId::new(f.inst_raw_operands(&f.insts[id.index()])[0]))
            .collect();
        assert_eq!(fast_vloads.len(), 2);
        assert_eq!(fast_vloads[0], f.params[1], "first v128 load must read state_p directly");
        let p1_def = &f.insts[f.values[fast_vloads[1].index()].def as usize];
        assert_eq!(p1_def.op, Opcode::PtrOffset);
        assert_eq!(
            f.inst_raw_operands(p1_def)[0],
            f.params[1].raw(),
            "second v128 load must read state_p + 16 directly"
        );
    }
}
