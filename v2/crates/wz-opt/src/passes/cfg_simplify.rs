//! CFG simplification, unreachable block pruning, trivial phi cleanup,
//! tiny pure diamond-to-`Select` conversion, and safe correlated jump threading
//! (`06-wz-opt.md` §3.6).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    Block, BlockId, CallTarget, ConstData, EhAux, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, OptLevel, Region, RegionId, RegionKind, SwitchData, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree, EffectKind, LoopForest, classify_inst_effect};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_before, mask_bits, operand_pool_span, remove_phi_incoming, rename_phi_pred,
    sign_extend_bits, unlink_inst_clean, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Sparse value -> `(BlockId, InstId)` use map built lazily at most once per CFG mutation epoch.
type ValUses = Vec<Vec<(BlockId, InstId)>>;

/// Thread-local reusable `ValUses` cache avoiding repeated `Vec<Vec<_>>` heap allocations
/// across rounds and functions while preserving 100% deterministic iteration order.
#[derive(Default)]
struct LazyValUses {
    uses: ValUses,
    valid: bool,
}

std::thread_local! {
    static CFG_VAL_USES_TLS: std::cell::RefCell<ValUses> = const { std::cell::RefCell::new(Vec::new()) };
}

impl LazyValUses {
    fn take_from_tls() -> Self {
        let uses = CFG_VAL_USES_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self { uses, valid: false }
    }

    fn return_to_tls(mut self) {
        for v in &mut self.uses {
            v.clear();
        }
        if self.uses.len() > 4096 {
            self.uses.truncate(4096);
            self.uses.shrink_to_fit();
        }
        CFG_VAL_USES_TLS.with(|cell| {
            *cell.borrow_mut() = self.uses;
        });
    }

    #[inline]
    fn invalidate(&mut self) {
        self.valid = false;
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.valid
    }

    #[inline]
    fn as_mut_if_valid(&mut self) -> Option<&mut ValUses> {
        self.valid.then_some(&mut self.uses)
    }

    fn get_or_build(&mut self, func: &Function) -> &mut ValUses {
        if !self.valid {
            for v in &mut self.uses {
                v.clear();
            }
            let n = func.values.len();
            if self.uses.len() < n {
                self.uses.resize_with(n, Vec::new);
            }
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    for_each_inst_value_use(func, &inst, |v| {
                        if v.is_valid() && v.index() < n {
                            let list = &mut self.uses[v.index()];
                            if list.last().copied() != Some((bb, iid)) {
                                list.push((bb, iid));
                            }
                        }
                    });
                }
            }
            self.valid = true;
        }
        &mut self.uses
    }
}

#[inline]
fn record_val_use(uses: &mut ValUses, v: ValueId, bb: BlockId, iid: InstId) {
    if v.is_invalid() {
        return;
    }
    let idx = v.index();
    if idx >= uses.len() {
        uses.resize(idx + 1, Vec::new());
    }
    let list = &mut uses[idx];
    if list.last().copied() != Some((bb, iid)) {
        list.push((bb, iid));
    }
}

#[inline]
fn flush_dirty_branch_weights(func: &mut Function, dirty_bw: &mut FxHashSet<BlockId>) {
    if !dirty_bw.is_empty() && !func.branch_weights.is_empty() {
        func.branch_weights.retain(|&(b, _, _)| !dirty_bw.contains(&b));
    }
    dirty_bw.clear();
}

#[inline]
fn flush_dirty_value_ranges(func: &mut Function, dirty_vr: &mut FxHashSet<ValueId>) {
    if !dirty_vr.is_empty() && !func.value_ranges.is_empty() {
        func.value_ranges.retain(|&(v, _)| !dirty_vr.contains(&v));
    }
    dirty_vr.clear();
}

/// CFG simplification and jump-threading pass (`06-wz-opt.md` §3.6).
#[derive(Copy, Clone, Debug, Default)]
pub struct CfgSimplifyPass;

impl FunctionPass for CfgSimplifyPass {
    fn name(&self) -> &'static str {
        "cfg-simplify"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        // Fast-skip 1-block functions that cannot have trivial branches or switches.
        if func.blocks.len() == 1 {
            let last = func.blocks[0].last_inst;
            if last.is_invalid()
                || !matches!(func.insts[last.index()].op, Opcode::Branch | Opcode::Switch)
            {
                return Ok(PreservedAnalyses::ALL);
            }
        }

        let mut any_changed = false;
        let ptr_bits = (cfg.target.target.pointer_bytes() * 8) as u8;
        let mut cfg_shape_changed = false;
        let mut last_round_changed = false;
        let mut cfg_dirty = false;
        let mut pruned_any = false;
        let mut pruned_initial = false;
        // Reuse cached CfgInfo and DomTree from FunctionAnalysisCache without cloning,
        // restoring them on return when CFG shape was preserved (or freshly computed at fixpoint).
        let (mut shared_cfg, mut shared_dom) = analyses.take_cfg_and_dom();
        let mut shared_val_uses = LazyValUses::take_from_tls();
        let mut dirty_bw: FxHashSet<BlockId> = FxHashSet::default();
        let mut dirty_vr: FxHashSet<ValueId> = FxHashSet::default();
        let mut flags = CfgScanFlags::default();
        let mut flags_dirty = true;

        // Generous outer cap (48) so restarting immediately after a CFG-mutating heavy
        // subpass never starves deep simplification chains while avoiding cascading
        // `CfgInfo`/`DomTree`/`ValUses` rebuilds on dirty unpruned CFGs.
        for _round in 0..48 {
            let mut round_changed = false;

            // Phase 0: Fold constant switches and prune Branch/Switch arms targeting pure
            // `Opcode::Unreachable` blocks BEFORE `lower_switches_to_bit_tests`, then lower
            // 2-outcome switches to bit-tests before `fold_trivial_terminators` so dense
            // switches keep bitmask lowering priority over Or-chains.
            if flags_dirty {
                flags = scan_cfg_flags(func);
                flags_dirty = false;
            }
            if cfg.level != OptLevel::None
                && prune_const_switches_and_unreachable_arms(func, &mut dirty_bw)
            {
                flush_dirty_branch_weights(func, &mut dirty_bw);
                shared_cfg = None;
                shared_dom = None;
                shared_val_uses.invalidate();
                cfg_dirty = true;
                cfg_shape_changed = true;
                round_changed = true;
                flags = scan_cfg_flags(func);
                flags_dirty = false;
            }
            if flags.has_switch
                && func.blocks.len() > 2
                && collapse_identity_switch_arms(
                    func,
                    &mut shared_cfg,
                    &mut shared_val_uses,
                    &mut dirty_bw,
                )
            {
                flush_dirty_branch_weights(func, &mut dirty_bw);
                shared_cfg = None;
                shared_dom = None;
                shared_val_uses.invalidate();
                cfg_dirty = true;
                cfg_shape_changed = true;
                flags_dirty = true;
                round_changed = true;
            }

            if flags.has_switch
                && lower_switches_to_bit_tests(
                    func,
                    true,
                    &mut shared_cfg,
                    &mut shared_dom,
                    &mut dirty_bw,
                )
            {
                flush_dirty_branch_weights(func, &mut dirty_bw);
                shared_val_uses.invalidate();
                flags.has_non_const_branch = true;
                flags.has_ult_branch = true;
                flags_dirty = true;
                round_changed = true;
            }

            // Phase 1: Converge cheap local cleanups (zero `ValUses`, minimal `DomTree`)
            // before entering heavy branch/diamond/threading/dominance subpasses.
            for _cheap in 0..8 {
                let mut cheap_changed = false;

                if fold_trivial_terminators(func, cfg.level != OptLevel::None, &mut dirty_bw) {
                    flush_dirty_branch_weights(func, &mut dirty_bw);
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    cheap_changed = true;
                }

                if (!pruned_initial || cfg_dirty) && func.blocks.len() > 1 {
                    pruned_initial = true;
                    if prune_unreachable_blocks_no_eh_scrub(func) {
                        shared_cfg = None;
                        shared_dom = None;
                        shared_val_uses.invalidate();
                        cfg_dirty = false;
                        cfg_shape_changed = true;
                        pruned_any = true;
                        flags_dirty = true;
                        cheap_changed = true;
                    }
                }

                if func.blocks.len() > 1 {
                    if (flags_dirty || flags.has_phi)
                        && simplify_trivial_phis(func, &mut shared_cfg, &mut shared_dom)
                    {
                        shared_val_uses.invalidate();
                        flags_dirty = true;
                        cheap_changed = true;
                    }

                    flush_dirty_branch_weights(func, &mut dirty_bw);
                    if collapse_single_pred_merges(func, &mut shared_cfg) {
                        shared_cfg = None;
                        shared_dom = None;
                        shared_val_uses.invalidate();
                        cfg_dirty = true;
                        cfg_shape_changed = true;
                        flags_dirty = true;
                        // Re-prune newly orphaned merged blocks and fold chains before heavier passes.
                        round_changed = true;
                        continue;
                    }

                    if collapse_empty_self_loop_latches(func, &mut shared_cfg, &mut dirty_bw) {
                        shared_cfg = None;
                        shared_dom = None;
                        shared_val_uses.invalidate();
                        cfg_dirty = true;
                        cfg_shape_changed = true;
                        flags_dirty = true;
                        round_changed = true;
                        continue;
                    }
                }

                if cheap_changed {
                    round_changed = true;
                } else {
                    break;
                }
            }

            if flags_dirty {
                flags = scan_cfg_flags(func);
                flags_dirty = false;
            }

            // Phase 2: Heavy branch/diamond/threading/dominance subpasses.
            // Whenever a CFG-mutating subpass fires, immediately restart the outer loop so
            // Phase 1 prunes dead blocks & collapses single-pred merges instead of rebuilding
            // `CfgInfo`/`DomTree`/`ValUses` multiple times on a dirty unpruned CFG.
            let mut heavy_cfg_mutated = false;

            if func.blocks.len() > 2
                && flags.has_non_const_branch
                && (fold_sequential_range_and_dup_branches(
                    func,
                    &mut shared_cfg,
                    &mut shared_val_uses,
                    &mut dirty_bw,
                ) || fold_same_cond_diamond_branches(
                    func,
                    &mut shared_cfg,
                    &mut shared_val_uses,
                    &mut dirty_bw,
                    &mut dirty_vr,
                ))
            {
                shared_cfg = None;
                shared_dom = None;
                shared_val_uses.invalidate();
                cfg_dirty = true;
                cfg_shape_changed = true;
                flags_dirty = true;
                round_changed = true;
                heavy_cfg_mutated = true;
            }

            if !heavy_cfg_mutated && func.blocks.len() > 2 {
                if flags.has_switch
                    && flags.has_phi
                    && thread_phi_switch_blocks(
                        func,
                        &mut shared_cfg,
                        &mut shared_dom,
                        &mut shared_val_uses,
                        &mut dirty_bw,
                    )
                {
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    round_changed = true;
                    heavy_cfg_mutated = true;
                }

                if !heavy_cfg_mutated
                    && func.blocks.len() > 2
                    && flags.has_non_const_branch
                    && (convert_tiny_diamonds_to_select(
                        func,
                        &mut shared_cfg,
                        &mut dirty_bw,
                        &mut dirty_vr,
                    ) || fold_identical_diamond_arms(
                        func,
                        &mut shared_cfg,
                        &mut shared_val_uses,
                        &mut dirty_bw,
                        &mut dirty_vr,
                    ))
                {
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    round_changed = true;
                    heavy_cfg_mutated = true;
                }

                if !heavy_cfg_mutated
                    && flags.has_phi
                    && flags.has_non_const_branch
                    && thread_full_phi_merge_branches(
                        func,
                        &mut shared_cfg,
                        &mut shared_dom,
                        &mut shared_val_uses,
                    )
                {
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    round_changed = true;
                    heavy_cfg_mutated = true;
                }

                if !heavy_cfg_mutated
                    && flags.has_non_const_branch
                    && thread_correlated_branches(
                        func,
                        &mut shared_cfg,
                        &mut shared_dom,
                        &mut shared_val_uses,
                        &mut dirty_bw,
                    )
                {
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    round_changed = true;
                    heavy_cfg_mutated = true;
                }

                if !heavy_cfg_mutated
                    && flags.has_phi
                    && flags.has_non_const_branch
                    && thread_null_check_diamond(
                        func,
                        ptr_bits,
                        &mut shared_cfg,
                        &mut shared_dom,
                        &mut shared_val_uses,
                    )
                {
                    shared_cfg = None;
                    shared_dom = None;
                    shared_val_uses.invalidate();
                    cfg_dirty = true;
                    cfg_shape_changed = true;
                    flags_dirty = true;
                    round_changed = true;
                    heavy_cfg_mutated = true;
                }

                if !heavy_cfg_mutated
                    && flags.has_ult_branch
                    && fold_dominated_ult_bounds_checks(func, &mut shared_cfg, &mut shared_dom)
                {
                    shared_val_uses.invalidate();
                    flags_dirty = true;
                    round_changed = true;
                }

                if !heavy_cfg_mutated
                    && fold_select_null_cmps(func, ptr_bits, &mut shared_cfg, &mut dirty_bw)
                {
                    shared_val_uses.invalidate();
                    flags_dirty = true;
                    round_changed = true;
                }

                if !heavy_cfg_mutated
                    && flags.has_non_const_branch
                    && fold_dominated_branch_conds(
                        func,
                        &mut shared_cfg,
                        &mut shared_dom,
                        &mut shared_val_uses,
                    )
                {
                    shared_val_uses.invalidate();
                    flags_dirty = true;
                    round_changed = true;
                }
            }

            if !heavy_cfg_mutated
                && cfg.level != OptLevel::None
                && func.blocks.len() > 2
                && flags.trap_count_ge_2
                && merge_identical_cold_trap_blocks(func, &mut shared_cfg)
            {
                shared_cfg = None;
                shared_dom = None;
                shared_val_uses.invalidate();
                cfg_dirty = true;
                cfg_shape_changed = true;
                flags_dirty = true;
                round_changed = true;
            }

            flush_dirty_branch_weights(func, &mut dirty_bw);

            last_round_changed = round_changed;
            if round_changed {
                any_changed = true;
            } else {
                break;
            }
        }

        shared_val_uses.return_to_tls();
        flush_dirty_branch_weights(func, &mut dirty_bw);
        flush_dirty_value_ranges(func, &mut dirty_vr);

        // Final cleanup pass only when the loop hit its round cap after a mutation that
        // could have left newly orphaned blocks.
        if last_round_changed
            && cfg_dirty
            && func.blocks.len() > 1
            && prune_unreachable_blocks_no_eh_scrub(func)
        {
            shared_cfg = None;
            shared_dom = None;
            cfg_dirty = false;
            cfg_shape_changed = true;
            pruned_any = true;
            any_changed = true;
        }
        if pruned_any && func.meta.personality.is_some() {
            clear_stale_personality_if_eh_free(func);
        }
        if cfg_shape_changed && !func.branch_weights.is_empty() {
            scrub_stale_branch_weights(func);
        }

        if cfg_dirty {
            func.recompute_cfg();
        }
        if !any_changed {
            analyses.restore_cfg_and_dom(shared_cfg, shared_dom);
            Ok(PreservedAnalyses::ALL)
        } else if !cfg_shape_changed {
            analyses.restore_cfg_and_dom(shared_cfg, shared_dom);
            if !last_round_changed {
                analyses.note_fixpoint_reached();
            }
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH))
        } else {
            if !last_round_changed {
                analyses.restore_fresh_cfg_and_dom(shared_cfg, shared_dom);
                analyses.note_fixpoint_reached();
            }
            Ok(PreservedAnalyses::NONE)
        }
    }

}

#[derive(Copy, Clone, Default)]
struct CfgScanFlags {
    has_switch: bool,
    has_phi: bool,
    has_ult_branch: bool,
    has_non_const_branch: bool,
    trap_count_ge_2: bool,
}

fn scan_cfg_flags(func: &Function) -> CfgScanFlags {
    let mut flags = CfgScanFlags::default();
    let mut trap_count = 0usize;
    for bi in 0..func.blocks.len() {
        let blk = &func.blocks[bi];
        if bi > 0 && !flags.has_phi && blk.first_inst.is_valid() {
            flags.has_phi = func.insts[blk.first_inst.index()].op == Opcode::Phi;
        }
        let last = blk.last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Switch => flags.has_switch = true,
            Opcode::Unreachable | Opcode::Trap | Opcode::Resume if bi > 0 => {
                trap_count += 1;
                if trap_count >= 2 {
                    flags.trap_count_ge_2 = true;
                }
            }
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&term);
                if ops.len() >= 3 && ops[1] != ops[2] {
                    let cond = ValueId::new(ops[0]);
                    if const_int_of(func, cond).is_none()
                        && func.value_type(cond) == Some(TypeId::I1)
                    {
                        flags.has_non_const_branch = true;
                        if !flags.has_ult_branch
                            && let Some(cmeta) = func.value_meta(cond)
                            && !cmeta.flags.contains(ValueFlags::IS_PARAM)
                            && let Some(cinst) = func.insts.get(cmeta.def as usize)
                            && cinst.op == Opcode::ICmp
                            && matches!(
                                ICmpPred::from_u16(cinst.aux),
                                Some(
                                    ICmpPred::Ult | ICmpPred::Ugt | ICmpPred::Ule | ICmpPred::Uge
                                )
                            )
                        {
                            flags.has_ult_branch = true;
                        }
                    }
                }
            }
            _ => {}
        }
        if flags.has_switch
            && flags.has_phi
            && flags.has_ult_branch
            && flags.has_non_const_branch
            && flags.trap_count_ge_2
        {
            break;
        }
    }
    flags
}

fn has_duplicate_branch_cond_use(func: &Function, facts: &[(BlockId, InstId, ValueId, BlockId, bool)]) -> bool {
    let mut conds: Vec<ValueId> = facts.iter().map(|&(_, _, c, _, _)| c).collect();
    conds.sort_unstable();
    conds.dedup();
    if conds.is_empty() {
        return false;
    }
    let mut counts = vec![0u8; conds.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut found = false;
            let mut last_idx: Option<usize> = None;
            for_each_inst_value_use(func, &inst, |v| {
                if found {
                    return;
                }
                if let Ok(idx) = conds.binary_search(&v) {
                    if last_idx == Some(idx) {
                        return;
                    }
                    last_idx = Some(idx);
                    counts[idx] = counts[idx].saturating_add(1);
                    if counts[idx] >= 2 {
                        found = true;
                    }
                }
            });
            if found {
                return true;
            }
        }
    }
    false
}

fn eval_icmp_const(pred: ICmpPred, a: u128, b: u128, bits: u8) -> bool {
    let ua = mask_bits(a, bits);
    let ub = mask_bits(b, bits);
    match pred {
        ICmpPred::Eq => ua == ub,
        ICmpPred::Ne => ua != ub,
        ICmpPred::Ult => ua < ub,
        ICmpPred::Ule => ua <= ub,
        ICmpPred::Ugt => ua > ub,
        ICmpPred::Uge => ua >= ub,
        ICmpPred::Slt => sign_extend_bits(ua, bits) < sign_extend_bits(ub, bits),
        ICmpPred::Sle => sign_extend_bits(ua, bits) <= sign_extend_bits(ub, bits),
        ICmpPred::Sgt => sign_extend_bits(ua, bits) > sign_extend_bits(ub, bits),
        ICmpPred::Sge => sign_extend_bits(ua, bits) >= sign_extend_bits(ub, bits),
    }
}

fn eval_const_int_expr(func: &Function, v: ValueId, depth: u8) -> Option<(u128, u8)> {
    if let Some(c) = const_int_of(func, v) {
        return Some(c);
    }
    if depth == 0 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if !func
        .inst_links
        .get(meta.def as usize)
        .is_some_and(|l| l.block.is_valid())
    {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Not if !ops.is_empty() => {
            let (bits, w) = eval_const_int_expr(func, ValueId::new(ops[0]), depth - 1)?;
            Some((mask_bits(!bits, w), w))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (bits, _) = eval_const_int_expr(func, ValueId::new(ops[0]), depth - 1)?;
            let dst_w = meta.ty.int_bits()?;
            Some((mask_bits(bits, dst_w), dst_w))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let (bits, src_w) = eval_const_int_expr(func, ValueId::new(ops[0]), depth - 1)?;
            let dst_w = meta.ty.int_bits()?;
            Some((mask_bits(mask_bits(bits, src_w), dst_w), dst_w))
        }
        Opcode::SExt if !ops.is_empty() => {
            let (bits, src_w) = eval_const_int_expr(func, ValueId::new(ops[0]), depth - 1)?;
            let dst_w = meta.ty.int_bits()?;
            Some((mask_bits(sign_extend_bits(bits, src_w) as u128, dst_w), dst_w))
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let (la, lw) = eval_const_int_expr(func, ValueId::new(ops[0]), depth - 1)?;
            let (rb, rw) = eval_const_int_expr(func, ValueId::new(ops[1]), depth - 1)?;
            if lw != rw {
                return None;
            }
            Some((u128::from(eval_icmp_const(pred, la, rb, lw)), 1))
        }
        _ => None,
    }
}

/// Returns `true` iff `bb` is a non-entry block terminating in `Opcode::Unreachable`
/// (never `Opcode::Trap`) whose preceding instructions are all pure and non-trapping.
fn is_pure_unreachable_block(func: &Function, bb: BlockId) -> bool {
    if bb == BlockId::new(0) || bb.index() >= func.blocks.len() {
        return false;
    }
    let blk = &func.blocks[bb.index()];
    let first = blk.first_inst;
    let last = blk.last_inst;
    if first.is_invalid() || last.is_invalid() || func.insts[last.index()].op != Opcode::Unreachable
    {
        return false;
    }
    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::Phi
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::PtrOffset
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Neg
                | Opcode::AddOverflow
                | Opcode::SubOverflow
                | Opcode::MulOverflow
                | Opcode::AddCarry
                | Opcode::SubBorrow
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::Rotl
                | Opcode::Rotr
                | Opcode::Clz
                | Opcode::Ctz
                | Opcode::Popcnt
                | Opcode::Bswap
                | Opcode::BitRev
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::PtrToInt
                | Opcode::IntToPtr
                | Opcode::Bitcast
                | Opcode::ExtractResult
        ) {
            return false;
        }
    }
    true
}

fn rewrite_to_unreachable(
    func: &mut Function,
    bb: BlockId,
    term_id: InstId,
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    func.insts[term_id.index()] = Inst {
        op: Opcode::Unreachable,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    dirty_bw.insert(bb);
}

fn fold_const_switch_terminator(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    key: ValueId,
    default_bb: BlockId,
    sw_aux: u16,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let Some((c, w)) = eval_const_int_expr(func, key, 8) else {
        return false;
    };
    let masked_c = mask_bits(c, w);
    let cases_slice = func
        .aux_switches
        .get(sw_aux as usize)
        .map(|sw| sw.cases.as_slice())
        .unwrap_or(&[]);
    let taken = cases_slice
        .iter()
        .find(|&&(k, _)| mask_bits(k, w) == masked_c)
        .map_or(default_bb, |&(_, t)| t);
    let mut dropped: FxHashSet<BlockId> = FxHashSet::default();
    if default_bb != taken {
        dropped.insert(default_bb);
    }
    for &(_, tgt) in cases_slice {
        if tgt != taken {
            dropped.insert(tgt);
        }
    }
    rewrite_to_jump(func, bb, last, taken, dirty_bw);
    for d in dropped {
        remove_phi_incoming(func, d, bb);
    }
    true
}

fn prune_unreachable_branch(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    then_bb: BlockId,
    else_bb: BlockId,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let then_unreach = is_pure_unreachable_block(func, then_bb);
    let else_unreach = is_pure_unreachable_block(func, else_bb);
    if !then_unreach && !else_unreach {
        return false;
    }
    if then_unreach && else_unreach {
        rewrite_to_unreachable(func, bb, last, dirty_bw);
        remove_phi_incoming(func, then_bb, bb);
        if else_bb != then_bb {
            remove_phi_incoming(func, else_bb, bb);
        }
    } else if else_unreach {
        rewrite_to_jump(func, bb, last, then_bb, dirty_bw);
        remove_phi_incoming(func, else_bb, bb);
    } else {
        rewrite_to_jump(func, bb, last, else_bb, dirty_bw);
        remove_phi_incoming(func, then_bb, bb);
    }
    true
}

fn prune_unreachable_switch(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    key: ValueId,
    default_bb: BlockId,
    sw_aux: u16,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let Some(sw) = func.aux_switches.get(sw_aux as usize) else {
        return false;
    };
    let default_unreach = is_pure_unreachable_block(func, default_bb);
    let any_arm_unreach = sw
        .cases
        .iter()
        .any(|&(_, tgt)| is_pure_unreachable_block(func, tgt));
    if !default_unreach && !any_arm_unreach {
        return false;
    }

    let old_cases = sw.cases.clone();
    let mut old_targets: FxHashSet<BlockId> = FxHashSet::default();
    old_targets.insert(default_bb);
    let mut remaining: Vec<(u128, BlockId)> = Vec::with_capacity(old_cases.len());
    for &(k, tgt) in &old_cases {
        old_targets.insert(tgt);
        if !is_pure_unreachable_block(func, tgt) {
            remaining.push((k, tgt));
        }
    }

    let mut kept_targets: FxHashSet<BlockId> = FxHashSet::default();
    if default_unreach {
        if remaining.is_empty() {
            rewrite_to_unreachable(func, bb, last, dirty_bw);
        } else {
            let mut counts: FxHashMap<BlockId, (usize, u128)> = FxHashMap::default();
            for &(k, tgt) in &remaining {
                let entry = counts.entry(tgt).or_insert((0, k));
                entry.0 += 1;
                entry.1 = k;
            }
            if counts.len() == 1 {
                let only_tgt = remaining[0].1;
                kept_targets.insert(only_tgt);
                rewrite_to_jump(func, bb, last, only_tgt, dirty_bw);
            } else if counts.len() == 2
                && let Some(key_ty) = func.value_type(key)
                && key_ty.int_bits().is_some()
                && counts.values().any(|&(c, _)| c == 1)
            {
                let mut iter = counts.iter();
                let (&t0, &(c0, k0)) = iter.next().unwrap();
                let (&t1, &(c1, k1)) = iter.next().unwrap();
                let (eq_tgt, eq_k, other_tgt) = if c0 == 1 && c1 != 1 {
                    (t0, k0, t1)
                } else if c1 == 1 && c0 != 1 {
                    (t1, k1, t0)
                } else if t0.raw() < t1.raw() {
                    (t0, k0, t1)
                } else {
                    (t1, k1, t0)
                };
                let kval = insert_const_int_before(func, last, key_ty, eq_k);
                let cmp = insert_icmp_eq_before(func, last, key, kval);
                let (ops_start, ops_len) =
                    func.push_operands(&[cmp.raw(), eq_tgt.raw(), other_tgt.raw()]);
                func.insts[last.index()] = Inst {
                    op: Opcode::Branch,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: 0,
                };
                dirty_bw.insert(bb);
                kept_targets.insert(eq_tgt);
                kept_targets.insert(other_tgt);
            } else {
                if func.aux_switches.len() >= u16::MAX as usize {
                    return false;
                }
                let mut best: Option<(BlockId, usize)> = None;
                for (&tgt, &(cnt, _)) in &counts {
                    let take = match best {
                        None => true,
                        Some((bt, bc)) => cnt > bc || (cnt == bc && tgt.raw() < bt.raw()),
                    };
                    if take {
                        best = Some((tgt, cnt));
                    }
                }
                let new_default = best.unwrap().0;
                remaining.retain(|&(_, tgt)| tgt != new_default);
                kept_targets.insert(new_default);
                for &(_, tgt) in &remaining {
                    kept_targets.insert(tgt);
                }
                let new_aux = func.aux_switches.len() as u16;
                func.aux_switches.push(SwitchData { cases: remaining });
                let (ops_start, ops_len) = func.push_operands(&[key.raw(), new_default.raw()]);
                func.insts[last.index()] = Inst {
                    op: Opcode::Switch,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: new_aux,
                };
                dirty_bw.insert(bb);
            }
        }
    } else if remaining.iter().all(|&(_, tgt)| tgt == default_bb) {
        kept_targets.insert(default_bb);
        rewrite_to_jump(func, bb, last, default_bb, dirty_bw);
    } else {
        if func.aux_switches.len() >= u16::MAX as usize {
            return false;
        }
        kept_targets.insert(default_bb);
        for &(_, tgt) in &remaining {
            kept_targets.insert(tgt);
        }
        let new_aux = func.aux_switches.len() as u16;
        func.aux_switches.push(SwitchData { cases: remaining });
        func.insts[last.index()].aux = new_aux;
        dirty_bw.insert(bb);
    }

    for old_t in old_targets {
        if !kept_targets.contains(&old_t) {
            remove_phi_incoming(func, old_t, bb);
        }
    }
    true
}

fn prune_const_switches_and_unreachable_arms(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = func.insts[last.index()];
        match inst.op {
            Opcode::Branch => {
                let raw = func.inst_raw_operands(&inst);
                if raw.len() >= 3 {
                    let then_bb = BlockId::new(raw[1]);
                    let else_bb = BlockId::new(raw[2]);
                    if then_bb != else_bb
                        && prune_unreachable_branch(func, bb, last, then_bb, else_bb, dirty_bw)
                    {
                        changed = true;
                    }
                }
            }
            Opcode::Switch => {
                let raw = func.inst_raw_operands(&inst);
                if raw.len() >= 2 {
                    let key = ValueId::new(raw[0]);
                    let default_bb = BlockId::new(raw[1]);
                    if fold_const_switch_terminator(
                        func, bb, last, key, default_bb, inst.aux, dirty_bw,
                    ) || prune_unreachable_switch(
                        func, bb, last, key, default_bb, inst.aux, dirty_bw,
                    ) {
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

fn fold_trivial_terminators(
    func: &mut Function,
    prune_unreachable: bool,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let mut changed = false;
    let num_blocks = func.blocks.len();

    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = func.insts[last.index()];
        match inst.op {
            Opcode::Branch => {
                let raw = func.inst_raw_operands(&inst);
                if raw.len() < 3 {
                    continue;
                }
                let cond = ValueId::new(raw[0]);
                let then_bb = BlockId::new(raw[1]);
                let else_bb = BlockId::new(raw[2]);

                if then_bb == else_bb {
                    rewrite_to_jump(func, bb, last, then_bb, dirty_bw);
                    changed = true;
                } else if let Some((bits, _)) = eval_const_int_expr(func, cond, 4) {
                    let taken = if bits != 0 { then_bb } else { else_bb };
                    let not_taken = if bits != 0 { else_bb } else { then_bb };
                    rewrite_to_jump(func, bb, last, taken, dirty_bw);
                    remove_phi_incoming(func, not_taken, bb);
                    changed = true;
                } else if prune_unreachable
                    && prune_unreachable_branch(func, bb, last, then_bb, else_bb, dirty_bw)
                {
                    changed = true;
                } else if let Some(c_meta) = func.value_meta(cond)
                    && !c_meta.flags.contains(ValueFlags::IS_PARAM)
                    && (c_meta.def as usize) < func.insts.len()
                    && func.inst_links[c_meta.def as usize].block.is_valid()
                    && func.insts[c_meta.def as usize].op == Opcode::Not
                {
                    let inner =
                        ValueId::new(func.inst_raw_operands(&func.insts[c_meta.def as usize])[0]);
                    if func.value_type(inner) == Some(wz_ir::TypeId::I1) {
                        let (ops_start, ops_len) =
                            func.push_operands(&[inner.raw(), else_bb.raw(), then_bb.raw()]);
                        func.insts[last.index()].ops_start = ops_start;
                        func.insts[last.index()].ops_len = ops_len;
                        if let Some((tw, fw)) = func.branch_weight(bb) {
                            dirty_bw.remove(&bb);
                            func.branch_weights.retain(|&(b, _, _)| b != bb);
                            func.set_branch_weight(bb, fw, tw);
                        }
                        changed = true;
                    }
                }
            }
            Opcode::Switch => {
                let raw_ops = func.inst_raw_operands(&inst);
                if raw_ops.len() < 2 {
                    continue;
                }
                let key = ValueId::new(raw_ops[0]);
                let default_bb = BlockId::new(raw_ops[1]);
                let all_default = func
                    .aux_switches
                    .get(inst.aux as usize)
                    .is_none_or(|sw| sw.cases.iter().all(|&(_, tgt)| tgt == default_bb));

                if all_default {
                    rewrite_to_jump(func, bb, last, default_bb, dirty_bw);
                    changed = true;
                } else if fold_const_switch_terminator(
                    func, bb, last, key, default_bb, inst.aux, dirty_bw,
                ) || (prune_unreachable
                    && prune_unreachable_switch(
                        func, bb, last, key, default_bb, inst.aux, dirty_bw,
                    )) {
                    changed = true;
                } else if let Some(key_ty) = func.value_type(key)
                    && key_ty.int_bits().is_some_and(|w| w <= 64)
                {
                    let cases_slice = func
                        .aux_switches
                        .get(inst.aux as usize)
                        .map(|sw| sw.cases.as_slice())
                        .unwrap_or(&[]);
                    // Lower pure 2-outcome switches (`1..=8` cases all targeting one `case_bb`)
                    // into a branchless `Or`-chain of `ICmp::Eq` + `Branch(cond, case_bb, default_bb)`.
                    // This preserves CFG edges identically while unlocking diamond-to-Select and
                    // SIMD byte-predicate vectorization (e.g. `matches!(b, b',' | b':' | b'\n')`).
                    let mut non_default_keys = [0u128; 8];
                    let mut non_default_len = 0usize;
                    let mut unique_target: Option<BlockId> = None;
                    let mut ok = true;
                    // Quick check: reject > 8 non-default cases or duplicate keys.
                    // Use FxHashSet for large switches to avoid O(C^2) linear scans.
                    let use_default_set = cases_slice.len() > 16;
                    let mut seen_default_vec: Vec<u128> = Vec::new();
                    let mut seen_default_set: FxHashSet<u128> = FxHashSet::default();
                    for &(k, tgt) in cases_slice {
                        let dup_default = if use_default_set {
                            seen_default_set.contains(&k)
                        } else {
                            seen_default_vec.contains(&k)
                        };
                        if non_default_keys[..non_default_len].contains(&k) || dup_default {
                            ok = false;
                            break;
                        }
                        if tgt == default_bb {
                            if use_default_set {
                                seen_default_set.insert(k);
                            } else {
                                seen_default_vec.push(k);
                            }
                            continue;
                        }
                        match unique_target {
                            None => unique_target = Some(tgt),
                            Some(prev) if prev == tgt => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                        if non_default_len >= 8 {
                            ok = false;
                            break;
                        }
                        non_default_keys[non_default_len] = k;
                        non_default_len += 1;
                    }
                    if ok
                        && non_default_len > 0
                        && let Some(case_bb) = unique_target
                    {
                        let mut acc_cond: Option<ValueId> = None;
                        for &k in &non_default_keys[..non_default_len] {
                            let kval = insert_const_int_before(func, last, key_ty, k);
                            let cmp_val = insert_icmp_eq_before(func, last, key, kval);
                            acc_cond = Some(match acc_cond {
                                None => cmp_val,
                                Some(prev) => insert_or_i1_before(func, last, prev, cmp_val),
                            });
                        }
                        let cond = acc_cond.expect("non-empty switch cases");
                        let (ops_start, ops_len) =
                            func.push_operands(&[cond.raw(), case_bb.raw(), default_bb.raw()]);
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
                }
            }
            _ => {}
        }
    }

    changed
}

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
        if !cfg_opt.level.is_optimized() {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut dirty_bw = FxHashSet::default();
        if lower_switches_to_bit_tests(func, false, &mut None, &mut None, &mut dirty_bw) {
            flush_dirty_branch_weights(func, &mut dirty_bw);
            Ok(PreservedAnalyses::CFG_ONLY)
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
        if matches!(cfg_opt.level, OptLevel::None | OptLevel::Less) || func.blocks.len() <= 2 {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut trap_count = 0usize;
        let mut resume_count = 0usize;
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
                    _ => {}
                }
                if trap_count >= 2 && resume_count >= 2 {
                    break;
                }
            }
        }
        if trap_count < 2 && resume_count < 2 {
            return Ok(PreservedAnalyses::ALL);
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
        if !has_parametric_pair && resume_count < 2 {
            return Ok(PreservedAnalyses::ALL);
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
        if resume_count >= 2 {
            if changed {
                cfg = CfgInfo::compute(func);
                seh_colors = compute_seh_funclet_colors(func, &cfg);
            }
            if merge_shared_resume_blocks(func, &cfg, &seh_colors) {
                changed = true;
            }
        }
        if changed {
            func.recompute_cfg();
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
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
fn lower_switches_to_bit_tests(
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
        if skip_loop_byte_switches && bits == 8 {
            let in_loop = loop_blocks.get_or_insert_with(|| {
                let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
                let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                let loops = LoopForest::compute(func, cfg, dom);
                let mut set = FxHashSet::default();
                for lp in &loops.loops {
                    set.extend(lp.blocks.iter().copied());
                }
                set
            });
            if in_loop.contains(&bb) {
                continue;
            }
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
        for &v in &vals {
            bitmask |= 1u64 << (v - shift_base);
        }

        // Emit poison-free bitmask test before `last`:
        //   x64     = zext scrut to i64 (if bits < 64)
        //   shifted = x64 - shift_base  (if shift_base != 0)
        //   in_rng  = ult shifted, span
        //   safe_sh = select in_rng, shifted, 0
        //   shr     = lshr bitmask, safe_sh
        //   bit     = and shr, 1
        //   bit_set = ne bit, 0
        //   cond    = and in_rng, bit_set
        //   br cond, target_bb, default_bb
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

fn rewrite_to_jump(
    func: &mut Function,
    bb: BlockId,
    term_id: InstId,
    target: BlockId,
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
    func.insts[term_id.index()] = Inst {
        op: Opcode::Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    dirty_bw.insert(bb);
}

fn insert_icmp_eq_before(
    func: &mut Function,
    before: InstId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, wz_ir::TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: ICmpPred::Eq as u16,
        },
    );
    val
}

fn insert_or_i1_before(
    func: &mut Function,
    before: InstId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, wz_ir::TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Or,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    val
}

fn scrub_stale_branch_weights(func: &mut Function) {
    if func.branch_weights.is_empty() {
        return;
    }
    let mut seen: FxHashSet<BlockId> = FxHashSet::default();
    let num_blocks = func.blocks.len();
    let insts = &func.insts;
    let blocks = &func.blocks;
    func.branch_weights.retain(|&(bb, tw, fw)| {
        if bb.is_invalid() || bb.index() >= num_blocks || (tw == 0 && fw == 0) {
            return false;
        }
        let last = blocks[bb.index()].last_inst;
        let is_br = last.is_valid()
            && last.index() < insts.len()
            && insts[last.index()].op == Opcode::Branch;
        is_br && seen.insert(bb)
    });
}

// ---------------------------------------------------------------------------
// 2. Prune unreachable blocks + orphaned EH pads and compact BlockId arena cleanly
// ---------------------------------------------------------------------------

/// Iteratively prunes unreachable basic blocks and orphaned EH pad blocks
/// (`LandingPad`, `CleanupPad`, `CatchSwitch`, `CatchPad`) that have no valid
/// incoming unwind / catch-switch handler edges from kept blocks, then compacts
/// `func.blocks` and updates `Phi` incomings, terminators, branch weights,
/// regions, and cached CFG edges.
///
/// Returns `Some(remap)` (mapping old `BlockId::index()` to new `BlockId`, or
/// `BlockId::INVALID` for deleted blocks) when at least one block was pruned,
/// or `None` if every block was kept.
pub fn prune_dead_blocks_and_eh_pads(func: &mut Function) -> Option<Vec<BlockId>> {
    prune_dead_blocks_and_eh_pads_impl(func, true)
}

fn prune_unreachable_blocks_no_eh_scrub(func: &mut Function) -> bool {
    prune_dead_blocks_and_eh_pads_impl(func, false).is_some()
}

fn prune_dead_blocks_and_eh_pads_impl(
    func: &mut Function,
    scrub_personality: bool,
) -> Option<Vec<BlockId>> {
    let n = func.blocks.len();
    if n == 0 {
        return None;
    }

    let mut keep = vec![true; n];
    let mut reachable = vec![false; n];
    let mut stack: Vec<BlockId> = Vec::with_capacity(n);

    loop {
        // 1. Recompute reachability from `bb0` restricted to currently kept blocks.
        reachable.fill(false);
        stack.clear();
        if keep[0] {
            reachable[0] = true;
            stack.push(BlockId::new(0));
        }
        while let Some(bb) = stack.pop() {
            let last = func.blocks[bb.index()].last_inst;
            if last.is_invalid() || last.index() >= func.insts.len() {
                continue;
            }
            let term = &func.insts[last.index()];
            func.for_each_terminator_succ(term, |target| {
                if target.is_valid()
                    && target.index() < n
                    && keep[target.index()]
                    && !reachable[target.index()]
                {
                    reachable[target.index()] = true;
                    stack.push(target);
                }
            });
        }
        for i in 0..n {
            if !reachable[i] {
                keep[i] = false;
            }
        }
        // Entry block bb0 is NEVER removed.
        keep[0] = true;

        // Fast check: skip EH-edge collection allocations when no kept block starts with an EH pad.
        let has_kept_eh_pad = (1..n).any(|bi| {
            if !keep[bi] {
                return false;
            }
            let mut cur = func.blocks[bi].first_inst;
            while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
                cur = func.inst_links[cur.index()].next;
            }
            cur.is_valid() && func.insts[cur.index()].op.is_eh_pad()
        });
        if !has_kept_eh_pad {
            break;
        }

        // 2. Collect valid incoming EH entry edges from currently kept blocks.
        let mut has_invoke_unwind = vec![false; n];
        let mut has_seh_unwind = vec![false; n];
        let mut catchswitch_handlers: FxHashSet<(ValueId, BlockId)> = FxHashSet::default();

        for (bi, &is_kept) in keep.iter().enumerate() {
            if !is_kept {
                continue;
            }
            let last = func.blocks[bi].last_inst;
            if last.is_invalid() || last.index() >= func.insts.len() {
                continue;
            }
            let term = &func.insts[last.index()];
            let ops = func.inst_raw_operands(term);
            match term.op {
                Opcode::Invoke => {
                    if let Some(&u_raw) = ops.get(1) {
                        let u = BlockId::new(u_raw);
                        if u.is_valid() && u.index() < n && keep[u.index()] {
                            has_invoke_unwind[u.index()] = true;
                        }
                    }
                }
                Opcode::CleanupRet => {
                    if term.flags.contains(InstFlags::HAS_UNWIND_DEST)
                        && let Some(&u_raw) = ops.get(1)
                    {
                        let u = BlockId::new(u_raw);
                        if u.is_valid() && u.index() < n && keep[u.index()] {
                            has_seh_unwind[u.index()] = true;
                        }
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch {
                        handlers,
                        unwind_dest,
                        ..
                    }) = func.aux_eh.get(term.aux as usize)
                    {
                        for &h in handlers {
                            if h.is_valid() && h.index() < n && keep[h.index()] {
                                catchswitch_handlers.insert((term.result, h));
                            }
                        }
                        if let Some(u) = *unwind_dest
                            && u.is_valid()
                            && u.index() < n
                            && keep[u.index()]
                        {
                            has_seh_unwind[u.index()] = true;
                        }
                    }
                }
                _ => {}
            }
        }

        // 3. Prune any kept EH pad block that lacks a valid incoming EH entry edge.
        let mut pruned_pad = false;
        for bi in 1..n {
            if !keep[bi] {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            let first_non_phi = func
                .block_insts(bb)
                .find(|&iid| func.insts[iid.index()].op != Opcode::Phi);
            let Some(first_iid) = first_non_phi else {
                continue;
            };
            let first_inst = &func.insts[first_iid.index()];
            let dead_pad = match first_inst.op {
                Opcode::LandingPad => !has_invoke_unwind[bi],
                Opcode::CleanupPad | Opcode::CatchSwitch => {
                    !has_invoke_unwind[bi] && !has_seh_unwind[bi]
                }
                Opcode::CatchPad => {
                    let sw_val = func
                        .inst_raw_operands(first_inst)
                        .first()
                        .copied()
                        .map(ValueId::new);
                    !sw_val.is_some_and(|sw| catchswitch_handlers.contains(&(sw, bb)))
                }
                _ => false,
            };
            if dead_pad {
                keep[bi] = false;
                pruned_pad = true;
            }
        }

        if !pruned_pad {
            break;
        }
    }

    if keep.iter().all(|&k| k) {
        if scrub_personality {
            clear_stale_personality_if_eh_free(func);
        }
        return None;
    }

    let remap = compact_blocks(func, &keep);
    if scrub_personality {
        clear_stale_personality_if_eh_free(func);
    }
    Some(remap)
}

fn clear_stale_personality_if_eh_free(func: &mut Function) {
    if func.meta.personality.is_none() {
        return;
    }
    let has_eh = (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let op = func.insts[iid.index()].op;
            op == Opcode::Invoke
                || op.is_eh_pad()
                || matches!(op, Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet)
        })
    });
    if !has_eh {
        func.meta.personality = None;
    }
}

fn compact_blocks(func: &mut Function, keep: &[bool]) -> Vec<BlockId> {
    let old_n = func.blocks.len();
    debug_assert_eq!(keep.len(), old_n);
    debug_assert!(old_n == 0 || keep[0]);

    let mut remap: Vec<BlockId> = vec![BlockId::INVALID; old_n];
    let mut new_count = 0usize;
    for i in 0..old_n {
        if keep[i] {
            remap[i] = BlockId::from_usize(new_count);
            new_count += 1;
        }
    }

    // 1. Unlink all instructions in deleted blocks in one batch (scrubbing `value_ranges`).
    let mut dead_insts: Vec<InstId> = Vec::new();
    for (i, &is_kept) in keep.iter().enumerate() {
        if !is_kept {
            dead_insts.extend(func.block_insts(BlockId::from_usize(i)));
        }
    }
    batch_unlink_insts_clean(func, &dead_insts);

    // 2. Remap BlockIds in kept blocks' inst_links, Phis, and terminators.
    let mut remapped_switches = vec![false; func.aux_switches.len()];
    let mut remapped_eh = vec![false; func.aux_eh.len()];
    let mut new_words: Vec<u32> = Vec::new();

    for (i, &is_kept) in keep.iter().enumerate() {
        if !is_kept {
            continue;
        }
        let new_bb = remap[i];
        let mut cur = func.blocks[i].first_inst;
        while cur.is_valid() {
            let next = func.inst_links[cur.index()].next;
            func.inst_links[cur.index()].block = new_bb;
            let inst = func.insts[cur.index()];
            if inst.op == Opcode::Phi {
                let mut changed_phi = false;
                func.for_each_phi_incoming(&inst, |pred, _| {
                    if !pred.is_valid()
                        || pred.index() >= old_n
                        || !keep[pred.index()]
                        || remap[pred.index()] != pred
                    {
                        changed_phi = true;
                    }
                });
                if changed_phi {
                    new_words.clear();
                    func.for_each_phi_incoming(&inst, |pred, val| {
                        if pred.is_valid() && pred.index() < old_n && keep[pred.index()] {
                            new_words.push(remap[pred.index()].raw());
                            new_words.push(val.raw());
                        }
                    });
                    let (ops_start, ops_len) = func.push_operands(&new_words);
                    func.insts[cur.index()].ops_start = ops_start;
                    func.insts[cur.index()].ops_len = ops_len;
                }
            }
            cur = next;
        }

        let last = func.blocks[i].last_inst;
        if last.is_valid() {
            remap_terminator_targets(
                func,
                last,
                &remap,
                &mut remapped_switches,
                &mut remapped_eh,
            );
        }
    }

    // 2b. Scrub stale BlockIds from unlinked instructions and dead aux tables so
    //     WZIR binary encode/decode (`validate_decoded_function`) never observes
    //     out-of-bounds `BlockId`s after `func.blocks` shrinks.
    for (idx, link) in func.inst_links.iter().enumerate() {
        if link.block.is_invalid() {
            func.insts[idx] = Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            };
        }
    }
    for (aux, was_remapped) in remapped_switches.iter().enumerate() {
        if !*was_remapped {
            func.aux_switches[aux].cases.clear();
        }
    }
    for (aux, was_remapped) in remapped_eh.iter().enumerate() {
        if !*was_remapped
            && let EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            } = &mut func.aux_eh[aux]
        {
            handlers.clear();
            *unwind_dest = None;
        }
    }

    // 3. Compact `func.blocks`.
    let mut new_blocks: Vec<Block> = Vec::with_capacity(new_count);
    for (i, blk) in func.blocks.iter().enumerate() {
        if keep[i] {
            new_blocks.push(*blk);
        }
    }
    func.blocks = new_blocks;

    // 4. Remap `branch_weights` and drop any non-branch or deleted entries.
    let mut new_bw: Vec<(BlockId, u32, u32)> = Vec::with_capacity(func.branch_weights.len());
    let mut seen_bw: FxHashSet<BlockId> = FxHashSet::default();
    for &(bb, tw, fw) in &func.branch_weights {
        if bb.is_valid() && bb.index() < old_n && keep[bb.index()] && (tw != 0 || fw != 0) {
            let nbb = remap[bb.index()];
            let last = func.blocks[nbb.index()].last_inst;
            if last.is_valid()
                && func.insts[last.index()].op == Opcode::Branch
                && seen_bw.insert(nbb)
            {
                new_bw.push((nbb, tw, fw));
            }
        }
    }
    func.branch_weights = new_bw;

    // 5. Remap and clean `func.regions` and per-block `region` handles.
    if !func.regions.is_empty() {
        compact_regions(func, keep, &remap);
    }

    // 6. Recompute cached CFG edges.
    func.recompute_cfg();
    remap
}

fn remap_terminator_targets(
    func: &mut Function,
    term_id: InstId,
    remap: &[BlockId],
    remapped_switches: &mut [bool],
    remapped_eh: &mut [bool],
) {
    let inst = func.insts[term_id.index()];
    let (start, len) = crate::passes::util::operand_pool_span(func, &inst);
    let map_raw = |raw: u32| -> u32 {
        let b = BlockId::new(raw);
        if b.is_valid() && b.index() < remap.len() && remap[b.index()].is_valid() {
            remap[b.index()].raw()
        } else {
            raw
        }
    };

    match inst.op {
        Opcode::Jump => {
            if len >= 1 {
                func.operand_pool[start] = map_raw(func.operand_pool[start]);
            }
        }
        Opcode::Branch => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
            if len >= 3 {
                func.operand_pool[start + 2] = map_raw(func.operand_pool[start + 2]);
            }
        }
        Opcode::Switch => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
            let aux = inst.aux as usize;
            if aux < func.aux_switches.len() && !remapped_switches[aux] {
                remapped_switches[aux] = true;
                func.aux_switches[aux].cases.retain_mut(|(_, tgt)| {
                    if tgt.is_valid() && tgt.index() < remap.len() && remap[tgt.index()].is_valid()
                    {
                        *tgt = remap[tgt.index()];
                        true
                    } else {
                        false
                    }
                });
            }
        }
        Opcode::Invoke => {
            if len >= 1 {
                func.operand_pool[start] = map_raw(func.operand_pool[start]);
            }
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
        }
        Opcode::CatchSwitch => {
            let aux = inst.aux as usize;
            if aux < func.aux_eh.len() && !remapped_eh[aux] {
                remapped_eh[aux] = true;
                if let EhAux::CatchSwitch {
                    handlers,
                    unwind_dest,
                    ..
                } = &mut func.aux_eh[aux]
                {
                    handlers.retain_mut(|h| {
                        if h.is_valid() && h.index() < remap.len() && remap[h.index()].is_valid() {
                            *h = remap[h.index()];
                            true
                        } else {
                            false
                        }
                    });
                    if let Some(u) = unwind_dest {
                        if u.is_valid() && u.index() < remap.len() && remap[u.index()].is_valid() {
                            *u = remap[u.index()];
                        } else {
                            *unwind_dest = None;
                        }
                    }
                }
            }
        }
        Opcode::CatchRet => {
            if len >= 2 {
                func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
            }
        }
        Opcode::CleanupRet if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) && len >= 2 => {
            func.operand_pool[start + 1] = map_raw(func.operand_pool[start + 1]);
        }
        _ => {}
    }
}

fn compact_regions(func: &mut Function, keep: &[bool], remap: &[BlockId]) {
    let old_reg_n = func.regions.len();
    let mut reg_keep = vec![false; old_reg_n];
    let mut new_kinds: Vec<Option<RegionKind>> = vec![None; old_reg_n];

    for (ri, reg) in func.regions.iter().enumerate() {
        match &reg.kind {
            RegionKind::Loop {
                header,
                latches,
                depth,
            } => {
                if header.is_valid() && header.index() < keep.len() && keep[header.index()] {
                    let mapped_latches: Vec<BlockId> = latches
                        .iter()
                        .filter(|&&l| l.is_valid() && l.index() < keep.len() && keep[l.index()])
                        .map(|&l| remap[l.index()])
                        .collect();
                    if !mapped_latches.is_empty() {
                        reg_keep[ri] = true;
                        new_kinds[ri] = Some(RegionKind::Loop {
                            header: remap[header.index()],
                            latches: mapped_latches,
                            depth: *depth,
                        });
                    }
                }
            }
            RegionKind::Cold => {
                reg_keep[ri] = true;
                new_kinds[ri] = Some(RegionKind::Cold);
            }
            RegionKind::EhScope {
                pad_inst,
                is_funclet,
            } => {
                if pad_inst.is_valid()
                    && pad_inst.index() < func.inst_links.len()
                    && func.inst_links[pad_inst.index()].block.is_valid()
                {
                    reg_keep[ri] = true;
                    new_kinds[ri] = Some(RegionKind::EhScope {
                        pad_inst: *pad_inst,
                        is_funclet: *is_funclet,
                    });
                }
            }
        }
    }

    let mut reg_remap = vec![RegionId::INVALID; old_reg_n];
    let mut new_reg_count = 0usize;
    for ri in 0..old_reg_n {
        if reg_keep[ri] {
            reg_remap[ri] = RegionId::from_usize(new_reg_count);
            new_reg_count += 1;
        }
    }

    let resolve_parent = |mut cur: RegionId| -> RegionId {
        let mut fuel = old_reg_n;
        while cur.is_valid() && cur.index() < old_reg_n && fuel > 0 {
            if reg_keep[cur.index()] {
                return reg_remap[cur.index()];
            }
            cur = func.regions[cur.index()].parent;
            fuel -= 1;
        }
        RegionId::INVALID
    };

    let mut new_regions = Vec::with_capacity(new_reg_count);
    for ri in 0..old_reg_n {
        if reg_keep[ri] {
            let new_id = reg_remap[ri];
            let new_parent = resolve_parent(func.regions[ri].parent);
            new_regions.push(Region {
                id: new_id,
                parent: new_parent,
                kind: new_kinds[ri].take().expect("kept region has kind"),
            });
        }
    }

    for blk in &mut func.blocks {
        if blk.region.is_valid() {
            blk.region = resolve_parent(blk.region);
        }
    }
    func.regions = new_regions;
}

// ---------------------------------------------------------------------------
// 3. Simplify trivial Phis
// ---------------------------------------------------------------------------

fn simplify_trivial_phis(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
) -> bool {
    // Fast pre-scan: skip CfgInfo + DomTree completely when no block 1..len starts with a Phi.
    let has_any_phi = (1..func.blocks.len()).any(|bi| {
        let first = func.blocks[bi].first_inst;
        first.is_valid() && func.insts[first.index()].op == Opcode::Phi
    });
    if !has_any_phi {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut replacements: rustc_hash::FxHashMap<ValueId, ValueId> = rustc_hash::FxHashMap::default();
    let mut dead_phis: Vec<InstId> = Vec::new();

    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        let first = func.blocks[bi].first_inst;
        if !first.is_valid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let mut cur = first;
        while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
            let next = func.inst_links[cur.index()].next;
            let inst = func.insts[cur.index()];
            let phi_res = inst.result;
            let mut has_inc = false;
            let mut unique: Option<ValueId> = None;
            let mut is_trivial = true;
            func.for_each_phi_incoming(&inst, |_, raw_val| {
                has_inc = true;
                if !is_trivial {
                    return;
                }
                let mut val = raw_val;
                for _ in 0..8 {
                    match replacements.get(&val) {
                        Some(&r) if r != val => val = r,
                        _ => break,
                    }
                }
                if val == phi_res {
                    return;
                }
                match unique {
                    None => unique = Some(val),
                    Some(prev) if prev == val => {}
                    Some(_) => {
                        is_trivial = false;
                    }
                }
            });

            if has_inc
                && is_trivial
                && let Some(rep) = unique
            {
                let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                if value_dominates_block_entry(func, cfg, dom, rep, bb) {
                    replacements.insert(phi_res, rep);
                    dead_phis.push(cur);
                }
            }
            cur = next;
        }
    }

    if dead_phis.is_empty() {
        return false;
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_phis);
    true
}

/// Checks whether replacing a `Phi` at the top of `bb` with `val` preserves SSA dominance
/// (including `Invoke` normal-edge dominance rules).
fn value_dominates_block_entry(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    val: ValueId,
    bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    if def_iid.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_iid.index()].block;
    if def_bb.is_invalid() || def_bb == bb {
        return false;
    }
    let def_inst = func.insts[def_iid.index()];
    if def_inst.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&def_inst);
        if ops.len() < 2 {
            return false;
        }
        let normal_bb = BlockId::new(ops[0]);
        let unwind_bb = BlockId::new(ops[1]);
        if normal_bb == unwind_bb
            || !dom.strictly_dominates(def_bb, normal_bb)
            || !dom.dominates(normal_bb, bb)
        {
            return false;
        }
        cfg.preds(normal_bb)
            .iter()
            .all(|&p| !cfg.is_reachable(p) || p == def_bb || dom.dominates(normal_bb, p))
    } else {
        dom.strictly_dominates(def_bb, bb)
    }
}

// ---------------------------------------------------------------------------
// 4. Collapse trivial single-predecessor Jump merges (A -> B)
// ---------------------------------------------------------------------------

fn collapse_single_pred_merges(func: &mut Function, shared_cfg: &mut Option<CfgInfo>) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks <= 1 {
        return false;
    }
    // Fast pre-check: merging requires at least one block ending in Jump.
    let has_jump = (0..num_blocks).any(|bi| {
        let last = func.blocks[bi].last_inst;
        last.is_valid() && func.insts[last.index()].op == Opcode::Jump
    });
    if !has_jump {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    // Zero-alloc pre-check: avoid cloning preds/succs Vecs when no single-pred Jump edge exists.
    let has_mergeable = (0..num_blocks).any(|ai| {
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            return false;
        }
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            return false;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Jump {
            return false;
        }
        let Some(&b_raw) = func.inst_raw_operands(&a_term).first() else {
            return false;
        };
        let b = BlockId::new(b_raw);
        let bi = b.index();
        b != BlockId::new(0)
            && b != a
            && bi < num_blocks
            && cfg.is_reachable(b)
            && cfg.preds(b) == [a]
            && !func.block_insts(b).any(|iid| {
                let op = func.insts[iid.index()].op;
                op == Opcode::Phi || op.is_eh_pad()
            })
    });
    if !has_mergeable {
        return false;
    }

    let mut reachable: Vec<bool> = (0..num_blocks)
        .map(|bi| cfg.is_reachable(BlockId::from_usize(bi)))
        .collect();
    let mut preds: Vec<Vec<BlockId>> = (0..num_blocks)
        .map(|bi| cfg.preds(BlockId::from_usize(bi)).to_vec())
        .collect();
    let mut succs: Vec<Vec<BlockId>> = (0..num_blocks)
        .map(|bi| cfg.succs(BlockId::from_usize(bi)).to_vec())
        .collect();

    let mut changed = false;
    for ai in 0..num_blocks {
        let a = BlockId::from_usize(ai);
        while reachable[ai] {
            let a_last = func.blocks[ai].last_inst;
            if a_last.is_invalid() {
                break;
            }
            let a_term = func.insts[a_last.index()];
            if a_term.op != Opcode::Jump {
                break;
            }
            let Some(&b_raw) = func.inst_raw_operands(&a_term).first() else {
                break;
            };
            let b = BlockId::new(b_raw);
            let bi = b.index();
            if b == BlockId::new(0) || b == a || bi >= num_blocks || !reachable[bi] {
                break;
            }
            // `B` must have unique predecessor `A`.
            if preds[bi].len() != 1 || preds[bi][0] != a {
                break;
            }
            // `B` must contain no Phis and no EH pads.
            let b_has_phi_or_eh = func.block_insts(b).any(|iid| {
                let op = func.insts[iid.index()].op;
                op == Opcode::Phi || op.is_eh_pad()
            });
            if b_has_phi_or_eh {
                break;
            }
            // Conservatively avoid merging if `B` ends in `Invoke` targeting `A` itself.
            let b_last = func.blocks[bi].last_inst;
            if b_last.is_invalid() {
                break;
            }
            let b_term = func.insts[b_last.index()];
            if b_term.op == Opcode::Invoke && succs[bi].contains(&a) {
                break;
            }

            let b_succs = std::mem::take(&mut succs[bi]);
            splice_block_into(func, a, a_last, b, &b_succs);
            reachable[bi] = false;
            preds[bi].clear();
            // Update `preds` of each successor `s` of `B`: replace `B` with `A` (deduping).
            for &s in &b_succs {
                let si = s.index();
                if si < num_blocks {
                    let sp = &mut preds[si];
                    sp.retain(|&p| p != b);
                    if !sp.contains(&a) {
                        sp.push(a);
                    }
                }
            }
            succs[ai] = b_succs;
            changed = true;
        }
    }

    changed
}

fn splice_block_into(
    func: &mut Function,
    a: BlockId,
    a_jump_id: InstId,
    b: BlockId,
    b_succs: &[BlockId],
) {
    // 1. Remove `A`'s Jump(B) terminator.
    unlink_inst_clean(func, a_jump_id);

    // 2. Move all instructions from `B` onto the tail of `A`.
    let b_first = func.blocks[b.index()].first_inst;
    let b_last = func.blocks[b.index()].last_inst;
    let mut cur = b_first;
    while cur.is_valid() {
        func.inst_links[cur.index()].block = a;
        cur = func.inst_links[cur.index()].next;
    }

    let a_tail = func.blocks[a.index()].last_inst;
    if a_tail.is_valid() {
        func.inst_links[a_tail.index()].next = b_first;
        func.inst_links[b_first.index()].prev = a_tail;
    } else {
        func.blocks[a.index()].first_inst = b_first;
        func.inst_links[b_first.index()].prev = InstId::INVALID;
    }
    func.blocks[a.index()].last_inst = b_last;

    // 3. Leave `B` temporarily empty -> populate with a dummy Unreachable until compaction.
    func.blocks[b.index()].first_inst = InstId::INVALID;
    func.blocks[b.index()].last_inst = InstId::INVALID;
    func.append_inst(
        b,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );

    // 4. Update all successors' Phi predecessors from `B` to `A`.
    for &s in b_succs {
        rename_phi_pred(func, s, b, a);
    }

    // 5. Transfer any `branch_weights` from `B` to `A`.
    if let Some((tw, fw)) = func.branch_weight(b) {
        func.branch_weights.retain(|&(blk, _, _)| blk != b && blk != a);
        func.set_branch_weight(a, tw, fw);
    }
}

/// Collapses empty self-loop latch trampolines (`hdr -> latch -> hdr`, where `latch`
/// has unique predecessor `hdr` and only `Jump(hdr)`) directly into a single-block
/// self-loop `hdr -> hdr`, preserving loop preheaders intact.
fn collapse_empty_self_loop_latches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    // Fast pre-check: requires at least one empty single-instruction Jump block in 1..len.
    let has_empty_jump = (1..num_blocks).any(|bi| {
        let first = func.blocks[bi].first_inst;
        let last = func.blocks[bi].last_inst;
        first.is_valid() && first == last && func.insts[last.index()].op == Opcode::Jump
    });
    if !has_empty_jump {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for bi in 1..num_blocks {
        if touched[bi] {
            continue;
        }
        let b = BlockId::from_usize(bi);
        if !cfg.is_reachable(b) {
            continue;
        }
        let first = func.blocks[bi].first_inst;
        let last = func.blocks[bi].last_inst;
        if first.is_invalid() || first != last {
            continue;
        }
        let b_term = func.insts[last.index()];
        if b_term.op != Opcode::Jump {
            continue;
        }
        let Some(&tgt_raw) = func.inst_raw_operands(&b_term).first() else {
            continue;
        };
        let hdr = BlockId::new(tgt_raw);
        if hdr == b || hdr == BlockId::new(0) || hdr.index() >= num_blocks || touched[hdr.index()] {
            continue;
        }
        if cfg.preds(b) != [hdr] || cfg.preds(hdr).contains(&hdr) || block_has_eh_pad(func, hdr) {
            continue;
        }
        let h_last = func.blocks[hdr.index()].last_inst;
        if h_last.is_invalid() {
            continue;
        }
        let h_term = func.insts[h_last.index()];
        if h_term.op != Opcode::Branch {
            continue;
        }
        let h_ops = func.inst_raw_operands(&h_term);
        if h_ops.len() < 3 {
            continue;
        }
        let t_bb = BlockId::new(h_ops[1]);
        let f_bb = BlockId::new(h_ops[2]);
        let start = h_term.ops_start as usize;
        if t_bb == b && f_bb != b && f_bb != hdr {
            func.operand_pool[start + 1] = hdr.raw();
        } else if f_bb == b && t_bb != b && t_bb != hdr {
            func.operand_pool[start + 2] = hdr.raw();
        } else {
            continue;
        }

        touched[bi] = true;
        touched[hdr.index()] = true;
        rename_phi_pred(func, hdr, b, hdr);
        replace_block_with_unreachable(func, b, last, dirty_bw);
        changed = true;
    }

    changed
}

// ---------------------------------------------------------------------------
// 5. Convert tiny pure diamonds (A -> {T, F} -> M) into Select
// ---------------------------------------------------------------------------

fn is_safe_to_speculate(func: &Function, inst: &Inst) -> bool {
    if classify_inst_effect(func, inst, None) != EffectKind::Pure {
        return false;
    }
    matches!(
        inst.op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstVec
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Bitcast
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FCmp
    )
}

fn fold_identical_diamond_arms(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    let num_blocks = func.blocks.len();
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&a_term);
        if ops.len() < 3 {
            continue;
        }
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        if t_bb == f_bb
            || t_bb == a
            || f_bb == a
            || t_bb == BlockId::new(0)
            || f_bb == BlockId::new(0)
            || touched[t_bb.index()]
            || touched[f_bb.index()]
            || cfg.preds(t_bb) != [a]
            || cfg.preds(f_bb) != [a]
        {
            continue;
        }

        let t_insts: Vec<InstId> = func.block_insts(t_bb).collect();
        let f_insts: Vec<InstId> = func.block_insts(f_bb).collect();
        if t_insts.len() < 2 || t_insts.len() != f_insts.len() || t_insts.len() > 9 {
            continue;
        }
        let t_term_id = *t_insts.last().unwrap();
        let f_term_id = *f_insts.last().unwrap();
        let t_term = func.insts[t_term_id.index()];
        let f_term = func.insts[f_term_id.index()];
        let t_body = &t_insts[..t_insts.len() - 1];
        let f_body = &f_insts[..f_insts.len() - 1];

        let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut match_ok = true;
        for (&ti, &fi) in t_body.iter().zip(f_body.iter()) {
            let ti_inst = func.insts[ti.index()];
            let fi_inst = func.insts[fi.index()];
            if ti_inst.op != fi_inst.op
                || ti_inst.flags != fi_inst.flags
                || ti_inst.aux != fi_inst.aux
                || ti_inst.result.is_valid() != fi_inst.result.is_valid()
            {
                match_ok = false;
                break;
            }
            if ti_inst.result.is_valid()
                && func.value_type(ti_inst.result) != func.value_type(fi_inst.result)
            {
                match_ok = false;
                break;
            }
            // Allow pure ops and non-volatile reads (`Load` / `VecMaskedLoad`); both arms
            // execute unconditionally so hoisting into `a` is non-speculative and sound.
            let op_allowed = match ti_inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::PtrOffset
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Neg
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Bitcast
                | Opcode::ICmp
                | Opcode::FCmp
                | Opcode::Select => true,
                Opcode::Load | Opcode::VecMaskedLoad => {
                    !ti_inst.flags.contains(InstFlags::VOLATILE)
                }
                _ => false,
            };
            if !op_allowed {
                match_ok = false;
                break;
            }
            match ti_inst.op {
                Opcode::ConstInt => {
                    if const_int_of(func, ti_inst.result) != const_int_of(func, fi_inst.result) {
                        match_ok = false;
                        break;
                    }
                }
                Opcode::ConstFloat | Opcode::ConstVec => {
                    if func.aux_consts.get(ti_inst.ops_start as usize)
                        != func.aux_consts.get(fi_inst.ops_start as usize)
                    {
                        match_ok = false;
                        break;
                    }
                }
                Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {}
                Opcode::AddrOfSlot | Opcode::AddrOfGlobal => {
                    if func.inst_raw_operands(&ti_inst) != func.inst_raw_operands(&fi_inst) {
                        match_ok = false;
                        break;
                    }
                }
                Opcode::Load => {
                    let to = func.inst_raw_operands(&ti_inst);
                    let fo = func.inst_raw_operands(&fi_inst);
                    if to.len() != 2 || fo.len() != 2 || to[1] != fo[1] {
                        match_ok = false;
                        break;
                    }
                    let tv = ValueId::new(to[0]);
                    let fv = ValueId::new(fo[0]);
                    if val_map.get(&tv).copied().unwrap_or(tv) != fv {
                        match_ok = false;
                        break;
                    }
                }
                Opcode::VecMaskedLoad => {
                    let to = func.inst_raw_operands(&ti_inst);
                    let fo = func.inst_raw_operands(&fi_inst);
                    if to.len() != 4 || fo.len() != 4 || to[3] != fo[3] {
                        match_ok = false;
                        break;
                    }
                    if !(0..3).all(|k| {
                        let tv = ValueId::new(to[k]);
                        let fv = ValueId::new(fo[k]);
                        val_map.get(&tv).copied().unwrap_or(tv) == fv
                    }) {
                        match_ok = false;
                        break;
                    }
                }
                _ => {
                    let to = func.inst_raw_operands(&ti_inst);
                    let fo = func.inst_raw_operands(&fi_inst);
                    if to.len() != fo.len()
                        || !to.iter().zip(fo.iter()).all(|(&tr, &fr)| {
                            let tv = ValueId::new(tr);
                            let fv = ValueId::new(fr);
                            val_map.get(&tv).copied().unwrap_or(tv) == fv
                        })
                    {
                        match_ok = false;
                        break;
                    }
                }
            }
            if ti_inst.result.is_valid() {
                val_map.insert(ti_inst.result, fi_inst.result);
            }
        }
        if !match_ok {
            continue;
        }

        match (t_term.op, f_term.op) {
            (Opcode::Jump, Opcode::Jump) => {
                let Some(&mt_raw) = func.inst_raw_operands(&t_term).first() else {
                    continue;
                };
                let Some(&mf_raw) = func.inst_raw_operands(&f_term).first() else {
                    continue;
                };
                let m_bb = BlockId::new(mt_raw);
                if m_bb != BlockId::new(mf_raw)
                    || m_bb == a
                    || m_bb == t_bb
                    || m_bb == f_bb
                    || m_bb == BlockId::new(0)
                    || touched[m_bb.index()]
                    || cfg.preds(m_bb).contains(&a)
                {
                    continue;
                }
                // Every Phi in `m_bb` must match `vt -> vf` via `val_map` (or `vt == vf`).
                let mut phis_ok = true;
                for pid in func.block_insts(m_bb) {
                    let pi = func.insts[pid.index()];
                    if pi.op != Opcode::Phi {
                        break;
                    }
                    let mut vt: Option<ValueId> = None;
                    let mut vf: Option<ValueId> = None;
                    func.for_each_phi_incoming(&pi, |p, v| {
                        if p == t_bb {
                            vt = Some(v);
                        } else if p == f_bb {
                            vf = Some(v);
                        }
                    });
                    match (vt, vf) {
                        (Some(tv), Some(fv))
                            if val_map.get(&tv).copied().unwrap_or(tv) == fv => {}
                        _ => {
                            phis_ok = false;
                            break;
                        }
                    }
                }
                if !phis_ok {
                    continue;
                }
                // Verify no value defined in `t_body`/`f_body` escapes except via `m_bb` Phis.
                let uses = shared_val_uses.get_or_build(func);
                let body_no_escape = |bb: BlockId, body: &[InstId]| -> bool {
                    body.iter().all(|&iid| {
                        let res = func.insts[iid.index()].result;
                        if res.is_invalid() || res.index() >= uses.len() {
                            return true;
                        }
                        uses[res.index()].iter().all(|&(ubb, uiid)| {
                            if ubb == bb {
                                return true;
                            }
                            if ubb == m_bb && func.insts[uiid.index()].op == Opcode::Phi {
                                return func
                                    .phi_incomings(&func.insts[uiid.index()])
                                    .into_iter()
                                    .all(|(p, v)| v != res || p == bb);
                            }
                            false
                        })
                    })
                };
                if !body_no_escape(t_bb, t_body) || !body_no_escape(f_bb, f_body) {
                    continue;
                }

                for &iid in t_body {
                    hoist_inst_before(func, iid, a_last, dirty_vr);
                }
                rename_phi_pred(func, m_bb, t_bb, a);
                remove_phi_incoming(func, m_bb, f_bb);
                rewrite_to_jump(func, a, a_last, m_bb, dirty_bw);
                replace_block_with_unreachable(func, t_bb, t_term_id, dirty_bw);
                replace_block_with_unreachable(func, f_bb, f_term_id, dirty_bw);
                touched[ai] = true;
                touched[t_bb.index()] = true;
                touched[f_bb.index()] = true;
                touched[m_bb.index()] = true;
                changed = true;
            }
            (Opcode::Return, Opcode::Return) => {
                let to = func.inst_raw_operands(&t_term);
                let fo = func.inst_raw_operands(&f_term);
                if to.len() != fo.len()
                    || !to.iter().zip(fo.iter()).all(|(&tr, &fr)| {
                        let tv = ValueId::new(tr);
                        let fv = ValueId::new(fr);
                        val_map.get(&tv).copied().unwrap_or(tv) == fv
                    })
                {
                    continue;
                }
                let uses = shared_val_uses.get_or_build(func);
                let body_local = |bb: BlockId, body: &[InstId]| -> bool {
                    body.iter().all(|&iid| {
                        let res = func.insts[iid.index()].result;
                        res.is_invalid()
                            || res.index() >= uses.len()
                            || uses[res.index()].iter().all(|&(ubb, _)| ubb == bb)
                    })
                };
                if !body_local(t_bb, t_body) || !body_local(f_bb, f_body) {
                    continue;
                }
                let ret_words: Vec<u32> = to.to_vec();
                for &iid in t_body {
                    hoist_inst_before(func, iid, a_last, dirty_vr);
                }
                let (ops_start, ops_len) = func.push_operands(&ret_words);
                func.insts[a_last.index()] = Inst {
                    op: Opcode::Return,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: 0,
                };
                dirty_bw.insert(a);
                replace_block_with_unreachable(func, t_bb, t_term_id, dirty_bw);
                replace_block_with_unreachable(func, f_bb, f_term_id, dirty_bw);
                touched[ai] = true;
                touched[t_bb.index()] = true;
                touched[f_bb.index()] = true;
                changed = true;
            }
            _ => {}
        }
    }

    changed
}

fn convert_tiny_diamonds_to_select(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    dirty_bw: &mut FxHashSet<BlockId>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    // Fast pre-check: requires a Branch whose two distinct arms both end in Jump to the same merge block.
    let num_blocks = func.blocks.len();
    let has_diamond = (0..num_blocks).any(|ai| {
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            return false;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            return false;
        }
        let ops = func.inst_raw_operands(&a_term);
        if ops.len() < 3 {
            return false;
        }
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        if t_bb == f_bb
            || t_bb.index() == ai
            || f_bb.index() == ai
            || t_bb.index() == 0
            || f_bb.index() == 0
            || t_bb.index() >= num_blocks
            || f_bb.index() >= num_blocks
        {
            return false;
        }
        let tl = func.blocks[t_bb.index()].last_inst;
        let fl = func.blocks[f_bb.index()].last_inst;
        if tl.is_invalid() || fl.is_invalid() {
            return false;
        }
        let tt = func.insts[tl.index()];
        let ft = func.insts[fl.index()];
        tt.op == Opcode::Jump
            && ft.op == Opcode::Jump
            && func.inst_raw_operands(&tt).first() == func.inst_raw_operands(&ft).first()
    });
    if !has_diamond {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if a_last.is_invalid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&a_term);
        if ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);

        if t_bb == f_bb
            || t_bb == a
            || f_bb == a
            || t_bb == BlockId::new(0)
            || f_bb == BlockId::new(0)
            || t_bb.index() >= num_blocks
            || f_bb.index() >= num_blocks
            || touched[t_bb.index()]
            || touched[f_bb.index()]
        {
            continue;
        }
        if cfg.preds(t_bb) != [a] || cfg.preds(f_bb) != [a] {
            continue;
        }

        let Some((t_body, t_jump, m_t, t_cheap_int, t_alu)) = inspect_tiny_diamond_arm(func, t_bb) else {
            continue;
        };
        let Some((f_body, f_jump, m_f, f_cheap_int, f_alu)) = inspect_tiny_diamond_arm(func, f_bb) else {
            continue;
        };
        // Keep the original `<= 2` per-arm cap for arbitrary speculatable ops (FP, addresses),
        // and allow up to `10` total pure integer ALU/cast/select ops (`<= 7` non-cast ops) when
        // the branch is not heavily skewed (eliminates mispredicting bitfield diamonds like
        // `if e.bound == None { -1000 } else { e.depth - if e.age == age { 0 } else { 256 } }`).
        if t_body.len() > 2 || f_body.len() > 2 {
            let lopsided = func.branch_weights.iter().any(|&(bb, tw, fw)| {
                if bb != a {
                    return false;
                }
                let tot = u64::from(tw) + u64::from(fw);
                tot > 0 && u64::from(tw.min(fw)).saturating_mul(20) < tot
            });
            if lopsided
                || !t_cheap_int
                || !f_cheap_int
                || t_body.len() + f_body.len() > 10
                || t_alu + f_alu > 7
            {
                continue;
            }
        }
        if m_t != m_f
            || m_t == a
            || m_t == t_bb
            || m_t == f_bb
            || m_t == BlockId::new(0)
            || m_t.index() >= num_blocks
            || touched[m_t.index()]
        {
            continue;
        }
        let m_bb = m_t;

        // `M` must not start with an EH pad and must have 0..=2 selectable Phis.
        let m_phis: Vec<InstId> = func
            .block_insts(m_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        if m_phis.len() > 2 {
            continue;
        }
        let phis_selectable = m_phis.iter().all(|&pid| {
            func.value_type(func.insts[pid.index()].result)
                .is_some_and(|ty| ty.is_valid() && !ty.is_void() && !ty.is_token())
        });
        if !phis_selectable {
            continue;
        }
        // Leave `I1`/`I8` short-circuit boolean merges feeding a branch in `M` for jump
        // threading when an arm exceeds the 2-inst tiny diamond limit.
        if (t_body.len() > 2 || f_body.len() > 2)
            && func.blocks[m_bb.index()].last_inst.is_valid()
            && func.insts[func.blocks[m_bb.index()].last_inst.index()].op == Opcode::Branch
            && m_phis.iter().any(|&pid| {
                matches!(
                    func.value_type(func.insts[pid.index()].result),
                    Some(TypeId::I1 | TypeId::I8)
                )
            })
        {
            continue;
        }

        touched[ai] = true;
        touched[t_bb.index()] = true;
        touched[f_bb.index()] = true;
        touched[m_bb.index()] = true;

        // Hoist pure arm instructions into `A` right before `a_last`.
        for &iid in t_body.iter().chain(f_body.iter()) {
            hoist_inst_before(func, iid, a_last, dirty_vr);
        }

        // Emit `Select` in `A` for each Phi in `M` and update `M`'s Phi incomings.
        for &phi_id in &m_phis {
            let phi_inst = func.insts[phi_id.index()];
            let phi_ty = func.values[phi_inst.result.index()].ty;

            let mut t_val = ValueId::INVALID;
            let mut f_val = ValueId::INVALID;
            let mut new_words = Vec::new();
            func.for_each_phi_incoming(&phi_inst, |p, v| {
                if p == t_bb {
                    t_val = v;
                } else if p == f_bb {
                    f_val = v;
                } else {
                    new_words.push(p.raw());
                    new_words.push(v.raw());
                }
            });
            debug_assert!(t_val.is_valid() && f_val.is_valid());

            let merged_val = if t_val == f_val {
                t_val
            } else {
                insert_select_before(func, a_last, phi_ty, cond, t_val, f_val)
            };
            new_words.push(a.raw());
            new_words.push(merged_val.raw());

            let (ops_start, ops_len) = func.push_operands(&new_words);
            func.insts[phi_id.index()].ops_start = ops_start;
            func.insts[phi_id.index()].ops_len = ops_len;
        }

        // Rewrite `A` to Jump(M) and turn `T`/`F` into unreachable stubs for pruning.
        rewrite_to_jump(func, a, a_last, m_bb, dirty_bw);
        replace_block_with_unreachable(func, t_bb, t_jump, dirty_bw);
        replace_block_with_unreachable(func, f_bb, f_jump, dirty_bw);
        changed = true;
    }

    changed
}

fn is_cheap_pure_int_alu(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::Add
            | Opcode::Sub
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Neg
            | Opcode::Not
            | Opcode::ICmp
            | Opcode::Select
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Bitcast
    )
}

fn inspect_tiny_diamond_arm(
    func: &Function,
    bb: BlockId,
) -> Option<(Vec<InstId>, InstId, BlockId, bool, usize)> {
    let insts: Vec<InstId> = func.block_insts(bb).collect();
    let &last = insts.last()?;
    let last_inst = func.insts[last.index()];
    if last_inst.op != Opcode::Jump {
        return None;
    }
    let target = BlockId::new(*func.inst_raw_operands(&last_inst).first()?);

    let body = &insts[..insts.len() - 1];
    if body.len() > 10 {
        return None;
    }
    let mut all_cheap_int = true;
    let mut non_cast_alu = 0usize;
    for &iid in body {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || inst.op.is_eh_pad() || !is_safe_to_speculate(func, &inst) {
            return None;
        }
        if !is_cheap_pure_int_alu(inst.op) {
            all_cheap_int = false;
        }
        if !matches!(
            inst.op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Bitcast
        ) {
            non_cast_alu += 1;
        }
    }
    if body.len() > 2 && (!all_cheap_int || non_cast_alu > 7) {
        return None;
    }
    Some((body.to_vec(), last, target, all_cheap_int, non_cast_alu))
}

/// Moves an already-linked instruction `iid` out of its block and re-inserts it immediately
/// before `before` in `before`'s block, stripping speculative wrap flags and recording
/// path-sensitive `value_ranges` for deferred O(R) scrubbing.
fn hoist_inst_before(
    func: &mut Function,
    iid: InstId,
    before: InstId,
    dirty_vr: &mut FxHashSet<ValueId>,
) {
    // Strip poison-producing wrap and fast-math flags when speculating instructions.
    let op = func.insts[iid.index()].op;
    if matches!(op, Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Neg) {
        let raw =
            func.insts[iid.index()].flags.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw());
        func.insts[iid.index()].flags = InstFlags(raw);
    } else if matches!(op, Opcode::Shl | Opcode::LShr) {
        let raw = func.insts[iid.index()].flags.raw()
            & !(InstFlags::NSW.raw() | InstFlags::NUW.raw() | InstFlags::EXACT.raw());
        func.insts[iid.index()].flags = InstFlags(raw);
    } else if matches!(
        op,
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FNeg | Opcode::FAbs | Opcode::FCmp
    ) {
        let raw = func.insts[iid.index()].flags.raw()
            & !(InstFlags::FM_NNAN.raw() | InstFlags::FM_NINF.raw());
        func.insts[iid.index()].flags = InstFlags(raw);
    }
    let res = func.insts[iid.index()].result;
    if res.is_valid() && !func.value_ranges.is_empty() {
        dirty_vr.insert(res);
    }

    // Unlink `iid` from its old block without touching `insts`/`values`.
    func.unlink_inst(iid);

    // Relink `iid` immediately before `before`.
    let dst_bb = func.inst_links[before.index()].block;
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[iid.index()] = wz_ir::InstLink {
        prev,
        next: before,
        block: dst_bb,
    };
    func.inst_links[before.index()].prev = iid;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[dst_bb.index()].first_inst = iid;
    }
}

fn insert_select_before(
    func: &mut Function,
    before: InstId,
    ty: wz_ir::TypeId,
    cond: ValueId,
    t_val: ValueId,
    f_val: ValueId,
) -> ValueId {
    let next_inst_id = func.insts.len() as u32;
    let val = func.alloc_value(next_inst_id, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), t_val.raw(), f_val.raw()]);
    let inst = Inst {
        op: Opcode::Select,
        flags: InstFlags::NONE,
        result: val,
        ops_start,
        ops_len,
        aux: 0,
    };
    func.insert_inst_before(before, inst);
    val
}

fn replace_block_with_unreachable(
    func: &mut Function,
    bb: BlockId,
    jump_id: InstId,
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    unlink_inst_clean(func, jump_id);
    dirty_bw.insert(bb);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Unreachable,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
}

// ---------------------------------------------------------------------------
/// Collapses multiple pure constant-producing switch arms jumping to a common merge block
/// `M` into a single shared arm when every `Phi` in `M` either carries the same value/constant
/// across the merged arms OR literally equals each arm's unique switch case key (rewritten to
/// pass the scrutinee directly, with `ZExt`/`Trunc` when widths differ).
fn collapse_identity_switch_arms(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for si in 0..num_blocks {
        if touched[si] {
            continue;
        }
        let sw_bb = BlockId::from_usize(si);
        let sw_term_id = func.blocks[si].last_inst;
        if sw_term_id.is_invalid() {
            continue;
        }
        let sw_term = func.insts[sw_term_id.index()];
        if sw_term.op != Opcode::Switch {
            continue;
        }
        let sw_ops = func.inst_raw_operands(&sw_term);
        if sw_ops.len() < 2 {
            continue;
        }
        let scrut = ValueId::new(sw_ops[0]);
        let default_bb = BlockId::new(sw_ops[1]);
        let sw_aux = sw_term.aux as usize;
        let Some(scrut_ty) = func.value_type(scrut) else {
            continue;
        };
        let Some(scrut_bits) = scrut_ty.int_bits() else {
            continue;
        };
        if scrut_bits == 0 || scrut_bits > 64 {
            continue;
        }
        let scrut_mask = mask_bits(u128::MAX, scrut_bits);
        let Some(sw_data) = func.aux_switches.get(sw_aux) else {
            continue;
        };
        if sw_data.cases.len() < 2 {
            continue;
        }

        // Verify unique case keys and collect non-default target -> keys map.
        let mut seen_keys: FxHashSet<u128> = FxHashSet::default();
        let mut dup_key = false;
        let mut arm_order: Vec<BlockId> = Vec::new();
        let mut arm_keys: FxHashMap<BlockId, Vec<u128>> = FxHashMap::default();
        for &(k, tgt) in &sw_data.cases {
            let mk = k & scrut_mask;
            if !seen_keys.insert(mk) {
                dup_key = true;
                break;
            }
            if tgt != default_bb && tgt != sw_bb && tgt != BlockId::new(0) {
                let entry = arm_keys.entry(tgt).or_insert_with(|| {
                    arm_order.push(tgt);
                    Vec::new()
                });
                entry.push(mk);
            }
        }
        if dup_key || arm_order.len() < 2 {
            continue;
        }

        // Pre-filter syntactically pure `Const* + Jump(merge_bb)` arms grouped by `merge_bb`.
        let mut by_merge: FxHashMap<BlockId, Vec<(BlockId, InstId)>> = FxHashMap::default();
        let mut merge_order: Vec<BlockId> = Vec::new();
        for &arm_bb in &arm_order {
            if touched[arm_bb.index()] {
                continue;
            }
            let arm_last = func.blocks[arm_bb.index()].last_inst;
            if arm_last.is_invalid() {
                continue;
            }
            let arm_term = func.insts[arm_last.index()];
            if arm_term.op != Opcode::Jump {
                continue;
            }
            let Some(&m_raw) = func.inst_raw_operands(&arm_term).first() else {
                continue;
            };
            let merge_bb = BlockId::new(m_raw);
            if merge_bb == sw_bb
                || merge_bb == arm_bb
                || merge_bb == BlockId::new(0)
                || touched[merge_bb.index()]
                || block_has_eh_pad(func, merge_bb)
            {
                continue;
            }
            let mut pure = true;
            let mut cur = func.blocks[arm_bb.index()].first_inst;
            while cur.is_valid() && cur != arm_last {
                let op = func.insts[cur.index()].op;
                if !matches!(op, Opcode::ConstInt | Opcode::ConstZero) {
                    pure = false;
                    break;
                }
                cur = func.inst_links[cur.index()].next;
            }
            if !pure {
                continue;
            }
            let list = by_merge.entry(merge_bb).or_insert_with(|| {
                merge_order.push(merge_bb);
                Vec::new()
            });
            list.push((arm_bb, arm_last));
        }

        if merge_order
            .iter()
            .all(|m| by_merge.get(m).is_none_or(|v| v.len() < 2))
        {
            continue;
        }

        let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
        if !cfg.is_reachable(sw_bb) {
            continue;
        }
        let val_uses = shared_val_uses.get_or_build(func);

        let mut sw_modified = false;
        for merge_bb in merge_order {
            let candidates = by_merge.remove(&merge_bb).unwrap_or_default();
            if candidates.len() < 2 {
                continue;
            }
            let merge_phis: Vec<(InstId, TypeId, Option<u8>)> = func
                .block_insts(merge_bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .filter_map(|pid| {
                    let ty = func.value_type(func.insts[pid.index()].result)?;
                    Some((pid, ty, ty.int_bits()))
                })
                .collect();
            if merge_phis.is_empty() {
                continue;
            }

            #[derive(Clone)]
            struct PhiVal {
                val: ValueId,
                const_bits: Option<u128>,
                matches_key: bool,
            }
            struct ArmInfo {
                bb: BlockId,
                jump_id: InstId,
                phi_vals: Vec<PhiVal>,
            }
            let mut valid_arms: Vec<ArmInfo> = Vec::new();
            for (arm_bb, arm_last) in candidates {
                if cfg.preds(arm_bb) != [sw_bb] {
                    continue;
                }
                // Ensure no `Const*` defined inside `arm_bb` is used outside `merge_bb`'s Phis.
                let mut defs_ok = true;
                let mut cur = func.blocks[arm_bb.index()].first_inst;
                while cur.is_valid() && cur != arm_last {
                    let res = func.insts[cur.index()].result;
                    if res.is_valid()
                        && let Some(uses) = val_uses.get(res.index())
                    {
                        for &(ubb, uiid) in uses {
                            if func.inst_links[uiid.index()].block != ubb {
                                continue;
                            }
                            if ubb != merge_bb || func.insts[uiid.index()].op != Opcode::Phi {
                                defs_ok = false;
                                break;
                            }
                        }
                    }
                    if !defs_ok {
                        break;
                    }
                    cur = func.inst_links[cur.index()].next;
                }
                if !defs_ok {
                    continue;
                }

                let keys = &arm_keys[&arm_bb];
                let mut phi_vals: Vec<PhiVal> = Vec::with_capacity(merge_phis.len());
                let mut phis_ok = true;
                for &(pid, phi_ty, phi_bits_opt) in &merge_phis {
                    let pinst = func.insts[pid.index()];
                    let mut found: Option<ValueId> = None;
                    let mut count = 0usize;
                    func.for_each_phi_incoming(&pinst, |pred, v| {
                        if pred == arm_bb {
                            found = Some(v);
                            count += 1;
                        }
                    });
                    if count != 1 {
                        phis_ok = false;
                        break;
                    }
                    let v = found.unwrap();
                    let const_bits = phi_bits_opt.and_then(|pb| {
                        const_int_of(func, v).map(|(b, _)| mask_bits(b, pb))
                    });
                    let matches_key = if v == scrut && phi_ty == scrut_ty {
                        true
                    } else if keys.len() == 1
                        && let (Some(pb), Some(cb)) = (phi_bits_opt, const_bits)
                        && pb <= 64
                    {
                        let k = keys[0];
                        if pb >= scrut_bits {
                            cb == k
                        } else {
                            cb == mask_bits(k, pb)
                        }
                    } else {
                        false
                    };
                    phi_vals.push(PhiVal {
                        val: v,
                        const_bits,
                        matches_key,
                    });
                }
                if phis_ok {
                    valid_arms.push(ArmInfo {
                        bb: arm_bb,
                        jump_id: arm_last,
                        phi_vals,
                    });
                }
            }

            if valid_arms.len() < 2 {
                continue;
            }

            #[derive(Copy, Clone, PartialEq, Eq)]
            enum PhiMergeMode {
                Same(ValueId, Option<u128>),
                Scrut,
            }
            struct ArmGroup {
                members: Vec<usize>,
                modes: Vec<PhiMergeMode>,
            }
            let mut groups: Vec<ArmGroup> = Vec::new();
            for (ai, arm) in valid_arms.iter().enumerate() {
                let mut placed = false;
                for g in &mut groups {
                    let mut next_modes = g.modes.clone();
                    let mut ok = true;
                    let rep_arm = &valid_arms[g.members[0]];
                    for (pi, pv) in arm.phi_vals.iter().enumerate() {
                        match g.modes[pi] {
                            PhiMergeMode::Same(rv, rc) => {
                                let same = rv == pv.val
                                    || (rc.is_some() && rc == pv.const_bits);
                                if same {
                                    // Keep `Same`.
                                } else if g.members.len() == 1
                                    && rep_arm.phi_vals[pi].matches_key
                                    && pv.matches_key
                                {
                                    next_modes[pi] = PhiMergeMode::Scrut;
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            PhiMergeMode::Scrut => {
                                if !pv.matches_key {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if ok {
                        g.modes = next_modes;
                        g.members.push(ai);
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let modes = arm
                        .phi_vals
                        .iter()
                        .map(|pv| PhiMergeMode::Same(pv.val, pv.const_bits))
                        .collect();
                    groups.push(ArmGroup {
                        members: vec![ai],
                        modes,
                    });
                }
            }

            for g in groups {
                if g.members.len() < 2 {
                    continue;
                }
                let shared_arm = valid_arms[g.members[0]].bb;
                let removed_bbs: FxHashSet<BlockId> = g.members[1..]
                    .iter()
                    .map(|&idx| valid_arms[idx].bb)
                    .collect();

                if let Some(sw_mut) = func.aux_switches.get_mut(sw_aux) {
                    for &mut (_, ref mut tgt) in &mut sw_mut.cases {
                        if removed_bbs.contains(tgt) {
                            *tgt = shared_arm;
                        }
                    }
                }
                dirty_bw.insert(sw_bb);

                for (pi, &(pid, phi_ty, phi_bits_opt)) in merge_phis.iter().enumerate() {
                    if g.modes[pi] == PhiMergeMode::Scrut {
                        let pb = phi_bits_opt.expect("Scrut mode requires int phi");
                        let replacement = if phi_ty == scrut_ty {
                            scrut
                        } else {
                            let cast_op = if pb > scrut_bits {
                                Opcode::ZExt
                            } else {
                                Opcode::Trunc
                            };
                            let next_id = func.insts.len() as u32;
                            let cv = func.alloc_value(next_id, phi_ty, ValueFlags::NONE);
                            let (ops_start, ops_len) = func.push_operands(&[scrut.raw()]);
                            func.insert_inst_before(
                                sw_term_id,
                                Inst {
                                    op: cast_op,
                                    flags: InstFlags::NONE,
                                    result: cv,
                                    ops_start,
                                    ops_len,
                                    aux: 0,
                                },
                            );
                            cv
                        };
                        let pinst = func.insts[pid.index()];
                        let (start, len) = operand_pool_span(func, &pinst);
                        let mut k = 0;
                        while k + 1 < len {
                            if BlockId::new(func.operand_pool[start + k]) == shared_arm {
                                func.operand_pool[start + k + 1] = replacement.raw();
                            }
                            k += 2;
                        }
                    }
                }

                for &idx in &g.members[1..] {
                    let r_bb = valid_arms[idx].bb;
                    let r_jmp = valid_arms[idx].jump_id;
                    remove_phi_incoming(func, merge_bb, r_bb);
                    replace_block_with_unreachable(func, r_bb, r_jmp, dirty_bw);
                    touched[r_bb.index()] = true;
                }
                touched[shared_arm.index()] = true;
                touched[merge_bb.index()] = true;
                sw_modified = true;
                changed = true;
            }
        }
        if sw_modified {
            touched[sw_bb.index()] = true;
        }
    }

    changed
}

/// Evaluates a switch scrutinee defined in merge block `m` along predecessor edge `pred`
/// to a constant integer `(bits, width)`.
fn eval_switch_key_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u8,
) -> Option<(u128, u8)> {
    if let Some(c) = const_int_of(func, v) {
        return Some(c);
    }
    if depth == 0 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_idx = meta.def as usize;
    let def_bb = func.inst_links.get(def_idx)?.block;
    let inst = func.insts.get(def_idx)?;
    if inst.op == Opcode::Phi {
        if def_bb != m {
            return None;
        }
        let mut inc: Option<ValueId> = None;
        let mut count = 0usize;
        func.for_each_phi_incoming(inst, |p, val| {
            if p == pred {
                inc = Some(val);
                count += 1;
            }
        });
        if count != 1 {
            return None;
        }
        return eval_const_int_expr(func, inc?, depth - 1);
    }
    if def_bb != m {
        return eval_const_int_expr(func, v, depth - 1);
    }
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Not if !ops.is_empty() => {
            let (bits, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            Some((mask_bits(!bits, w), w))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (bits, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let dw = meta.ty.int_bits()?;
            Some((mask_bits(bits, dw), dw))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let (bits, sw) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let dw = meta.ty.int_bits()?;
            Some((mask_bits(mask_bits(bits, sw), dw), dw))
        }
        Opcode::SExt if !ops.is_empty() => {
            let (bits, sw) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let dw = meta.ty.int_bits()?;
            Some((mask_bits(sign_extend_bits(bits, sw) as u128, dw), dw))
        }
        Opcode::And if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (b, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            Some((mask_bits(a & b, w), w))
        }
        Opcode::Or if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (b, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            Some((mask_bits(a | b, w), w))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (b, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            Some((mask_bits(a ^ b, w), w))
        }
        Opcode::Add if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (b, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            Some((mask_bits(a.wrapping_add(b), w), w))
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (b, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            Some((mask_bits(a.wrapping_sub(b), w), w))
        }
        Opcode::LShr if ops.len() >= 2 => {
            let (a, w) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let (sh, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[1]), depth - 1)?;
            if sh >= u128::from(w) {
                return None;
            }
            Some((mask_bits(mask_bits(a, w) >> (sh as u32), w), w))
        }
        Opcode::Select if ops.len() >= 3 => {
            let (c, _) = eval_switch_key_along_pred(func, m, pred, ValueId::new(ops[0]), depth - 1)?;
            let pick = if c != 0 { ops[1] } else { ops[2] };
            eval_switch_key_along_pred(func, m, pred, ValueId::new(pick), depth - 1)
        }
        _ => None,
    }
}

/// Jump-threads predecessors jumping into small pure `Phi` + `Switch` dispatch blocks
/// (`<= 4` pure non-Phi instructions, e.g. `Field`-tag switches in `visit_map`) when the
/// predecessor's incoming value resolves the `Switch` target to a compile-time constant.
fn thread_phi_switch_blocks(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let first = func.blocks[mi].first_inst;
        if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() || func.insts[m_last.index()].op != Opcode::Switch {
            continue;
        }
        let mut pure_ok = true;
        let mut non_phi_count = 0u32;
        let mut cur = first;
        while cur.is_valid() && cur != m_last {
            let op = func.insts[cur.index()].op;
            if op.is_eh_pad()
                || !matches!(
                    op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::Select
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::LShr
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                )
            {
                pure_ok = false;
                break;
            }
            if op != Opcode::Phi {
                non_phi_count += 1;
                if non_phi_count > 4 {
                    pure_ok = false;
                    break;
                }
            }
            cur = func.inst_links[cur.index()].next;
        }
        if pure_ok {
            candidate_merges.push(BlockId::from_usize(mi));
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut any_reach = false;
    for &m in &candidate_merges {
        if cfg.is_reachable(m) {
            any_reach = true;
            break;
        }
    }
    if !any_reach {
        return false;
    }

    for &m in &candidate_merges {
        if !cfg.is_reachable(m) {
            continue;
        }
        let m_last = func.blocks[m.index()].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        if m_ops.len() < 2 {
            continue;
        }
        let scrut = ValueId::new(m_ops[0]);
        let default_bb = BlockId::new(m_ops[1]);
        let sw_cases: Vec<(u128, BlockId)> = match func.aux_switches.get(m_term.aux as usize) {
            Some(sw_data) => sw_data.cases.clone(),
            None => continue,
        };

        // Ensure `m` is not a natural loop header.
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        if cfg.preds(m).iter().any(|&mp| dom.dominates(m, mp)) {
            continue;
        }

        // Ensure no value defined in `m` is used outside `m`.
        let val_uses = shared_val_uses.get_or_build(func);
        let mut ext_used = false;
        for iid in func.block_insts(m) {
            let res = func.insts[iid.index()].result;
            if res.is_valid()
                && let Some(uses) = val_uses.get(res.index())
            {
                for &(ubb, uiid) in uses {
                    if ubb != m && func.inst_links[uiid.index()].block == ubb {
                        ext_used = true;
                        break;
                    }
                }
            }
            if ext_used {
                break;
            }
        }
        if ext_used {
            continue;
        }

        for &pred in cfg.preds(m) {
            if pred == m || !cfg.is_reachable(pred) {
                continue;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                continue;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);
            enum PredKind {
                Jump,
                BrTrue(u32, u32),
                BrFalse(u32, u32),
            }
            let pred_kind = match p_term.op {
                Opcode::Jump if p_ops.first() == Some(&m.raw()) => PredKind::Jump,
                Opcode::Branch if p_ops.len() >= 3 => {
                    let pc = p_ops[0];
                    let pt = BlockId::new(p_ops[1]);
                    let pf = BlockId::new(p_ops[2]);
                    if pt == m && pf != m {
                        PredKind::BrTrue(pc, p_ops[2])
                    } else if pf == m && pt != m {
                        PredKind::BrFalse(pc, p_ops[1])
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };

            let Some((key_bits, key_w)) = eval_switch_key_along_pred(func, m, pred, scrut, 4)
            else {
                continue;
            };
            let mask = mask_bits(u128::MAX, key_w);
            let target = sw_cases
                .iter()
                .find(|&&(k, _)| (k & mask) == (key_bits & mask))
                .map_or(default_bb, |&(_, t)| t);

            if target == m
                || target == BlockId::new(0)
                || block_has_eh_pad(func, target)
                || cfg.preds(target).contains(&pred)
            {
                continue;
            }

            // Irreducibility guard matching `thread_correlated_branches`.
            let mut reach_from_target: FxHashSet<BlockId> = FxHashSet::default();
            let mut work = vec![target];
            reach_from_target.insert(target);
            while let Some(cur_b) = work.pop() {
                for &succ in cfg.succs(cur_b) {
                    if succ != m && cfg.is_reachable(succ) && reach_from_target.insert(succ) {
                        work.push(succ);
                    }
                }
            }
            let m_in_cycle = cfg.preds(m).iter().any(|&mp| reach_from_target.contains(&mp));
            if m_in_cycle && !reach_from_target.contains(&pred) {
                continue;
            }

            // Verify any `Phi` incoming values from `m` in `target` dominate `pred`.
            let mut target_phi_adds: Vec<(InstId, ValueId)> = Vec::new();
            let mut phis_ok = true;
            for tiid in func.block_insts(target) {
                let tinst = func.insts[tiid.index()];
                if tinst.op != Opcode::Phi {
                    break;
                }
                let mut inc: Option<ValueId> = None;
                let mut count = 0usize;
                func.for_each_phi_incoming(&tinst, |p, v| {
                    if p == m {
                        inc = Some(v);
                        count += 1;
                    }
                });
                if count != 1 {
                    phis_ok = false;
                    break;
                }
                let v = inc.unwrap();
                let dom_ok = func.value_meta(v).is_some_and(|meta| {
                    if meta.flags.contains(ValueFlags::IS_PARAM) {
                        true
                    } else {
                        func.inst_links
                            .get(meta.def as usize)
                            .is_some_and(|l| l.block.is_valid() && dom.dominates(l.block, pred))
                    }
                });
                if !dom_ok {
                    phis_ok = false;
                    break;
                }
                target_phi_adds.push((tiid, v));
            }
            if !phis_ok {
                continue;
            }

            // Apply the edge thread: redirect `pred -> m` to `pred -> target`.
            match pred_kind {
                PredKind::Jump => {
                    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
                    func.insts[p_last.index()].ops_start = ops_start;
                    func.insts[p_last.index()].ops_len = ops_len;
                }
                PredKind::BrTrue(pc, pf_raw) => {
                    let (ops_start, ops_len) = func.push_operands(&[pc, target.raw(), pf_raw]);
                    func.insts[p_last.index()].ops_start = ops_start;
                    func.insts[p_last.index()].ops_len = ops_len;
                }
                PredKind::BrFalse(pc, pt_raw) => {
                    let (ops_start, ops_len) = func.push_operands(&[pc, pt_raw, target.raw()]);
                    func.insts[p_last.index()].ops_start = ops_start;
                    func.insts[p_last.index()].ops_len = ops_len;
                }
            }
            dirty_bw.insert(pred);
            remove_phi_incoming(func, m, pred);
            for (phi_id, val) in target_phi_adds {
                let mut ops = func.inst_raw_operands(&func.insts[phi_id.index()]).to_vec();
                ops.push(pred.raw());
                ops.push(val.raw());
                let (ops_start, ops_len) = func.push_operands(&ops);
                func.insts[phi_id.index()].ops_start = ops_start;
                func.insts[phi_id.index()].ops_len = ops_len;
            }
            return true;
        }
    }

    false
}

// 6. Safe correlated branch jump threading
// ---------------------------------------------------------------------------

fn thread_correlated_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    // Cheap pre-scan: check if any non-entry block ends in Branch with a pure body before
    // computing CfgInfo/DomTree or scanning all instructions for external uses.
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let m = BlockId::from_usize(mi);
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() {
            continue;
        }
        let m_term = func.insts[m_last.index()];
        if m_term.op != Opcode::Branch {
            continue;
        }
        let m_ops = func.inst_raw_operands(&m_term);
        if m_ops.len() < 3 {
            continue;
        }
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);
        if t_bb == f_bb || t_bb == m || f_bb == m {
            continue;
        }
        let mut pure_ok = true;
        let mut non_phi_count = 0u32;
        let mut cur = func.blocks[mi].first_inst;
        while cur.is_valid() && cur != m_last {
            let op = func.insts[cur.index()].op;
            if op.is_eh_pad()
                || !matches!(
                    op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::Select
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::Add
                        | Opcode::Sub
                        | Opcode::LShr
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                )
            {
                pure_ok = false;
                break;
            }
            if op != Opcode::Phi {
                non_phi_count += 1;
                if non_phi_count > 16 {
                    pure_ok = false;
                    break;
                }
            }
            cur = func.inst_links[cur.index()].next;
        }
        if pure_ok {
            candidate_merges.push(m);
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));

    let mut is_cand = vec![false; num_blocks];
    let mut any_reach = false;
    for &m in &candidate_merges {
        if cfg.is_reachable(m) {
            is_cand[m.index()] = true;
            any_reach = true;
        }
    }
    if !any_reach {
        return false;
    }

    let mut touched_blocks: Vec<bool> = vec![false; num_blocks];
    let mut threaded_any = false;

    for &m in &candidate_merges {
        let mi = m.index();
        if !is_cand[mi] || touched_blocks[mi] {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        let cond = ValueId::new(m_ops[0]);
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);

        for &pred in cfg.preds(m) {
            if pred == m || !cfg.is_reachable(pred) || touched_blocks[pred.index()] {
                continue;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                continue;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);

            // `pred` must enter `m` via a single Jump or a single arm of a Branch.
            enum PredArm {
                Jump,
                BranchTrue,
                BranchFalse,
            }
            let pred_arm = match p_term.op {
                Opcode::Jump if p_ops.first() == Some(&m.raw()) => PredArm::Jump,
                Opcode::Branch if p_ops.len() >= 3 => {
                    let pt = BlockId::new(p_ops[1]);
                    let pf = BlockId::new(p_ops[2]);
                    if pt == m && pf != m {
                        PredArm::BranchTrue
                    } else if pf == m && pt != m {
                        PredArm::BranchFalse
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };

            let target = determine_threaded_target(func, m, cond, t_bb, f_bb, pred, &p_term);
            let Some(target) = target else {
                // Dynamic i1-forwarding for `Jump(m)` predecessors (e.g. `SlimNeon<3>::find`):
                // rewrite `pred: Jump(m)` directly to `Branch(c, t_bb, f_bb)` (swapped if inverted)
                // when `cond` along `pred` resolves to a dominating `i1` value `c`.
                if matches!(pred_arm, PredArm::Jump)
                    && t_bb != BlockId::new(0)
                    && f_bb != BlockId::new(0)
                    && !touched_blocks[t_bb.index()]
                    && !touched_blocks[f_bb.index()]
                    && !block_has_eh_pad(func, t_bb)
                    && !block_has_eh_pad(func, f_bb)
                    && !cfg.preds(t_bb).contains(&pred)
                    && !cfg.preds(f_bb).contains(&pred)
                    && m_body_trap_free_along_pred(func, m, pred)
                    && let Some((fwd_c, inverted)) = resolve_i1_along_pred(func, m, pred, cond, 0)
                {
                    let mut m_defs: FxHashSet<ValueId> = FxHashSet::default();
                    let mut m_def_list: Vec<ValueId> = Vec::new();
                    for iid in func.block_insts(m) {
                        let res = func.insts[iid.index()].result;
                        if res.is_valid() && m_defs.insert(res) {
                            m_def_list.push(res);
                        }
                    }
                    if m_defs.contains(&fwd_c) {
                        continue;
                    }
                    let mut reach_from_targets: FxHashSet<BlockId> = FxHashSet::default();
                    let mut work = vec![t_bb, f_bb];
                    reach_from_targets.insert(t_bb);
                    reach_from_targets.insert(f_bb);
                    while let Some(cur_b) = work.pop() {
                        for &succ in cfg.succs(cur_b) {
                            if succ != m
                                && cfg.is_reachable(succ)
                                && reach_from_targets.insert(succ)
                            {
                                work.push(succ);
                            }
                        }
                    }
                    let m_in_cycle = cfg
                        .preds(m)
                        .iter()
                        .any(|&mp| reach_from_targets.contains(&mp));
                    if m_in_cycle {
                        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                        let m_is_loop_header = cfg.preds(m).iter().any(|&mp| dom.dominates(m, mp));
                        let creates_outer_entry = !reach_from_targets.contains(&pred);
                        if m_is_loop_header || creates_outer_entry {
                            continue;
                        }
                    }
                    let val_uses = shared_val_uses.get_or_build(func);
                    let mut ext_dom_ok = true;
                    'fwd_ext: for &def_v in &m_def_list {
                        let Some(uses) = val_uses.get(def_v.index()) else {
                            continue;
                        };
                        for &(use_bb, use_iid) in uses {
                            if !cfg.is_reachable(use_bb)
                                || func.inst_links[use_iid.index()].block != use_bb
                            {
                                continue;
                            }
                            let inst = func.insts[use_iid.index()];
                            if inst.op == Opcode::Phi {
                                func.for_each_phi_incoming(&inst, |inc_pred, inc_val| {
                                    if !ext_dom_ok || inc_val != def_v || inc_pred == m {
                                        return;
                                    }
                                    if reach_from_targets.contains(&inc_pred) {
                                        ext_dom_ok = false;
                                    }
                                });
                            } else if use_bb != m && reach_from_targets.contains(&use_bb) {
                                ext_dom_ok = false;
                            }
                            if !ext_dom_ok {
                                break 'fwd_ext;
                            }
                        }
                    }
                    if !ext_dom_ok {
                        continue;
                    }
                    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                    if !value_dominates_pred_end(func, dom, fwd_c, pred) {
                        continue;
                    }
                    enum FwdPhiVal {
                        Existing(ValueId),
                        Const(wz_ir::TypeId, u128),
                    }
                    let collect_phi_adds = |arm_bb: BlockId| -> Option<Vec<(InstId, FwdPhiVal)>> {
                        let phis: Vec<InstId> = func
                            .block_insts(arm_bb)
                            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                            .collect();
                        let mut adds = Vec::with_capacity(phis.len());
                        for &t_phi_id in &phis {
                            let t_phi = func.insts[t_phi_id.index()];
                            let mut val_from_m = None;
                            func.for_each_phi_incoming(&t_phi, |p, v| {
                                if val_from_m.is_none() && p == m {
                                    val_from_m = Some(v);
                                }
                            });
                            let val_from_m = val_from_m?;
                            if !m_defs.contains(&val_from_m)
                                && value_dominates_pred_end(func, dom, val_from_m, pred)
                            {
                                adds.push((t_phi_id, FwdPhiVal::Existing(val_from_m)));
                            } else if m_defs.contains(&val_from_m) {
                                if let Some(resolved) =
                                    resolve_value_along_pred(func, m, pred, val_from_m, 0)
                                    && !m_defs.contains(&resolved)
                                    && value_dominates_pred_end(func, dom, resolved, pred)
                                {
                                    adds.push((t_phi_id, FwdPhiVal::Existing(resolved)));
                                } else if let Some((bits, _)) =
                                    const_along_pred(func, m, pred, val_from_m, 0)
                                    && let Some(ty) = func.value_type(val_from_m)
                                {
                                    adds.push((t_phi_id, FwdPhiVal::Const(ty, bits)));
                                } else {
                                    return None;
                                }
                            } else {
                                return None;
                            }
                        }
                        Some(adds)
                    };
                    let (Some(t_adds), Some(f_adds)) =
                        (collect_phi_adds(t_bb), collect_phi_adds(f_bb))
                    else {
                        continue;
                    };

                    let (new_t, new_f) = if inverted {
                        (f_bb, t_bb)
                    } else {
                        (t_bb, f_bb)
                    };
                    let (ops_start, ops_len) =
                        func.push_operands(&[fwd_c.raw(), new_t.raw(), new_f.raw()]);
                    func.insts[p_last.index()] = Inst {
                        op: Opcode::Branch,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    };
                    dirty_bw.insert(pred);
                    record_val_use(val_uses, fwd_c, pred, p_last);
                    remove_phi_incoming(func, m, pred);
                    for (arm_bb, adds) in [(t_bb, t_adds), (f_bb, f_adds)] {
                        for (t_phi_id, phi_val) in adds {
                            let val = match phi_val {
                                FwdPhiVal::Existing(v) => v,
                                FwdPhiVal::Const(ty, bits) => {
                                    insert_const_int_before(func, p_last, ty, bits)
                                }
                            };
                            let inst = func.insts[t_phi_id.index()];
                            let mut words = Vec::new();
                            func.for_each_phi_incoming(&inst, |p, v| {
                                words.push(p.raw());
                                words.push(v.raw());
                            });
                            words.push(pred.raw());
                            words.push(val.raw());
                            let (ops_start, ops_len) = func.push_operands(&words);
                            func.insts[t_phi_id.index()].ops_start = ops_start;
                            func.insts[t_phi_id.index()].ops_len = ops_len;
                            record_val_use(val_uses, val, arm_bb, t_phi_id);
                        }
                    }
                    touched_blocks[mi] = true;
                    touched_blocks[pred.index()] = true;
                    touched_blocks[t_bb.index()] = true;
                    touched_blocks[f_bb.index()] = true;
                    threaded_any = true;
                    break;
                }
                continue;
            };
            if target == BlockId::new(0)
                || touched_blocks[target.index()]
                || block_has_eh_pad(func, target)
            {
                continue;
            }

            // Guard against bypassing an `UndefUse`/`PoisonUse` trap inside `m` along `pred`:
            // any `Undef`/`Poison` value (direct or via a Phi incoming from `pred`) may only
            // appear in the unselected arm of a `Select` whose condition folds along `pred`.
            if !m_body_trap_free_along_pred(func, m, pred) {
                continue;
            }

            // Collect values defined in `m` and blocks reachable from `target` without re-entering
            // `m`. Redirecting `pred -> target` can only break dominance of `m`'s definitions at
            // sites inside `reach_from_target` (excluding `target`'s Phis along `m`, handled below).
            let mut m_defs: FxHashSet<ValueId> = FxHashSet::default();
            let mut m_def_list: Vec<ValueId> = Vec::new();
            for iid in func.block_insts(m) {
                let res = func.insts[iid.index()].result;
                if res.is_valid() && m_defs.insert(res) {
                    m_def_list.push(res);
                }
            }
            let mut reach_from_target: FxHashSet<BlockId> = FxHashSet::default();
            let mut work = vec![target];
            reach_from_target.insert(target);
            while let Some(cur_b) = work.pop() {
                for &succ in cfg.succs(cur_b) {
                    if succ != m && cfg.is_reachable(succ) && reach_from_target.insert(succ) {
                        work.push(succ);
                    }
                }
            }
            // Exact loop-header / irreducibility guard:
            // - Reject threading through a natural loop header `m` (any predecessor of `m` is
            //   dominated by `m`), which would skip header Phis or corrupt backedge dominance.
            // - Reject threading an outside predecessor `pred` into a cycle containing `m` and
            //   `target` (creating a new irreducible entry), while allowing threading a merge
            //   block `m` inside an enclosing loop when `pred` itself is inside that cycle.
            let m_in_cycle = cfg
                .preds(m)
                .iter()
                .any(|&mp| reach_from_target.contains(&mp));
            if m_in_cycle {
                let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                let m_is_loop_header = cfg.preds(m).iter().any(|&mp| dom.dominates(m, mp));
                let creates_outer_entry = !reach_from_target.contains(&pred);
                if m_is_loop_header || creates_outer_entry {
                    continue;
                }
            }

            // For two-stage merges (e.g. `Result<Option<T>, E>` where `m` defines `phi_err`
            // and `phi_some`, branches on `phi_err` to single-predecessor `ok_bb`, and `ok_bb`
            // branches on `phi_some`), live `m` Phis whose uses in `reach_from_target` are all
            // dominated by `target` can be hoisted into fresh Phis at the top of `target`.
            let can_hoist_to_target = cfg.preds(target) == [m];
            let mut hoist_phis: Vec<ValueId> = Vec::new();
            let mut hoist_phi_set: FxHashSet<ValueId> = FxHashSet::default();
            let mut ext_dom_ok = true;
            if !m_defs.is_empty() {
                let val_uses = shared_val_uses.get_or_build(func);
                'ext_check: for &def_v in &m_def_list {
                    let Some(uses) = val_uses.get(def_v.index()) else {
                        continue;
                    };
                    let is_m_phi = func.value_meta(def_v).is_some_and(|meta| {
                        !meta.flags.contains(ValueFlags::IS_PARAM)
                            && func.insts[meta.def as usize].op == Opcode::Phi
                    });
                    for &(use_bb, iid) in uses {
                        if !cfg.is_reachable(use_bb)
                            || func.inst_links[iid.index()].block != use_bb
                        {
                            continue;
                        }
                        let inst = func.insts[iid.index()];
                        if inst.op == Opcode::Phi {
                            func.for_each_phi_incoming(&inst, |inc_pred, inc_val| {
                                if !ext_dom_ok || inc_val != def_v || inc_pred == m {
                                    return;
                                }
                                if reach_from_target.contains(&inc_pred) {
                                    if use_bb != m && can_hoist_to_target && is_m_phi {
                                        let dom = shared_dom
                                            .get_or_insert_with(|| DomTree::compute(func, cfg));
                                        if dom.dominates(target, inc_pred) {
                                            if hoist_phi_set.insert(inc_val) {
                                                hoist_phis.push(inc_val);
                                            }
                                            return;
                                        }
                                    }
                                    ext_dom_ok = false;
                                }
                            });
                        } else if use_bb != m && reach_from_target.contains(&use_bb) {
                            if can_hoist_to_target && is_m_phi {
                                let dom = shared_dom
                                    .get_or_insert_with(|| DomTree::compute(func, cfg));
                                if dom.dominates(target, use_bb) {
                                    if hoist_phi_set.insert(def_v) {
                                        hoist_phis.push(def_v);
                                    }
                                    continue;
                                }
                            }
                            ext_dom_ok = false;
                        }
                        if !ext_dom_ok {
                            break 'ext_check;
                        }
                    }
                }
            }
            if !ext_dom_ok {
                continue;
            }

            // Verify all Phis in `target` (and any `m` Phis hoisted into `target`) can safely
            // receive an incoming edge from `pred`.
            let target_phis: Vec<InstId> = func
                .block_insts(target)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            if (!target_phis.is_empty() || !hoist_phis.is_empty())
                && cfg.preds(target).contains(&pred)
            {
                continue;
            }

            enum ThreadedPhiVal {
                Existing(ValueId),
                Const(wz_ir::TypeId, u128),
            }
            let mut phi_additions: Vec<(InstId, ThreadedPhiVal)> =
                Vec::with_capacity(target_phis.len());
            let mut hoist_phi_specs: Vec<(ValueId, wz_ir::TypeId, ValueId)> =
                Vec::with_capacity(hoist_phis.len());
            let mut phis_ok = true;
            if !target_phis.is_empty() || !hoist_phis.is_empty() {
                let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
                for &t_phi_id in &target_phis {
                    let t_phi = func.insts[t_phi_id.index()];
                    let mut val_from_m = None;
                    func.for_each_phi_incoming(&t_phi, |p, v| {
                        if val_from_m.is_none() && p == m {
                            val_from_m = Some(v);
                        }
                    });
                    let Some(val_from_m) = val_from_m else {
                        phis_ok = false;
                        break;
                    };
                    if !m_defs.contains(&val_from_m)
                        && value_dominates_pred_end(func, dom, val_from_m, pred)
                    {
                        phi_additions.push((t_phi_id, ThreadedPhiVal::Existing(val_from_m)));
                    } else if m_defs.contains(&val_from_m) {
                        if let Some(resolved) =
                            resolve_value_along_pred(func, m, pred, val_from_m, 0)
                            && !m_defs.contains(&resolved)
                            && value_dominates_pred_end(func, dom, resolved, pred)
                        {
                            phi_additions.push((t_phi_id, ThreadedPhiVal::Existing(resolved)));
                        } else if let Some((bits, _)) =
                            const_along_pred(func, m, pred, val_from_m, 0)
                            && let Some(ty) = func.value_type(val_from_m)
                        {
                            phi_additions.push((t_phi_id, ThreadedPhiVal::Const(ty, bits)));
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
                    for &m_phi_val in &hoist_phis {
                        let Some(ty) = func.value_type(m_phi_val) else {
                            phis_ok = false;
                            break;
                        };
                        let Some(meta) = func.value_meta(m_phi_val) else {
                            phis_ok = false;
                            break;
                        };
                        let m_phi_inst = func.insts[meta.def as usize];
                        let mut pred_val = None;
                        func.for_each_phi_incoming(&m_phi_inst, |p, v| {
                            if pred_val.is_none() && p == pred {
                                pred_val = Some(v);
                            }
                        });
                        let Some(pred_val) = pred_val else {
                            phis_ok = false;
                            break;
                        };
                        if m_defs.contains(&pred_val)
                            || !value_dominates_pred_end(func, dom, pred_val, pred)
                        {
                            phis_ok = false;
                            break;
                        }
                        hoist_phi_specs.push((m_phi_val, ty, pred_val));
                    }
                }
            }
            if !phis_ok {
                continue;
            }

            // Perform the thread: redirect `pred -> m` to `pred -> target`.
            let start = p_term.ops_start as usize;
            match pred_arm {
                PredArm::Jump => func.operand_pool[start] = target.raw(),
                PredArm::BranchTrue => func.operand_pool[start + 1] = target.raw(),
                PredArm::BranchFalse => func.operand_pool[start + 2] = target.raw(),
            }
            remove_phi_incoming(func, m, pred);
            for (t_phi_id, phi_val) in phi_additions {
                let val = match phi_val {
                    ThreadedPhiVal::Existing(v) => v,
                    ThreadedPhiVal::Const(ty, bits) => {
                        insert_const_int_before(func, p_last, ty, bits)
                    }
                };
                let inst = func.insts[t_phi_id.index()];
                let mut words = Vec::new();
                func.for_each_phi_incoming(&inst, |p, v| {
                    words.push(p.raw());
                    words.push(v.raw());
                });
                words.push(pred.raw());
                words.push(val.raw());
                let (ops_start, ops_len) = func.push_operands(&words);
                func.insts[t_phi_id.index()].ops_start = ops_start;
                func.insts[t_phi_id.index()].ops_len = ops_len;
                if let Some(uses) = shared_val_uses.as_mut_if_valid() {
                    record_val_use(uses, val, target, t_phi_id);
                }
            }
            for (m_phi_val, ty, pred_val) in hoist_phi_specs {
                let est_iid = func.insts.len() as u32;
                let new_phi = func.alloc_value(est_iid, ty, ValueFlags::NONE);
                let (ops_start, ops_len) =
                    func.push_operands(&[m.raw(), m_phi_val.raw(), pred.raw(), pred_val.raw()]);
                let anchor = func.blocks[target.index()].first_inst;
                let new_iid = func.insert_inst_before(
                    anchor,
                    Inst {
                        op: Opcode::Phi,
                        flags: InstFlags::NONE,
                        result: new_phi,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                func.values[new_phi.index()].def = new_iid.raw();

                let val_uses = shared_val_uses.get_or_build(func);
                let candidate_uses: Vec<(BlockId, InstId)> = val_uses
                    .get(m_phi_val.index())
                    .cloned()
                    .unwrap_or_default();
                record_val_use(val_uses, m_phi_val, target, new_iid);
                record_val_use(val_uses, pred_val, target, new_iid);

                let mut seen_iids: FxHashSet<InstId> = FxHashSet::default();
                for (ubb, use_iid) in candidate_uses {
                    if ubb == m
                        || !cfg.is_reachable(ubb)
                        || func.inst_links[use_iid.index()].block != ubb
                        || !seen_iids.insert(use_iid)
                    {
                        continue;
                    }
                    let inst = func.insts[use_iid.index()];
                    if inst.op == Opcode::Phi {
                        let (p_start, p_len) = crate::passes::util::operand_pool_span(func, &inst);
                        let mut i = 0;
                        let mut replaced_any = false;
                        while i + 1 < p_len {
                            let inc_bb = BlockId::new(func.operand_pool[p_start + i]);
                            let inc_v = ValueId::new(func.operand_pool[p_start + i + 1]);
                            if inc_bb != m
                                && reach_from_target.contains(&inc_bb)
                                && inc_v == m_phi_val
                            {
                                func.operand_pool[p_start + i + 1] = new_phi.raw();
                                replaced_any = true;
                            }
                            i += 2;
                        }
                        if replaced_any {
                            record_val_use(val_uses, new_phi, ubb, use_iid);
                        }
                    } else if reach_from_target.contains(&ubb) {
                        crate::passes::util::replace_use_in_inst(
                            func, use_iid, m_phi_val, new_phi,
                        );
                        record_val_use(val_uses, new_phi, ubb, use_iid);
                    }
                }
            }

            touched_blocks[mi] = true;
            touched_blocks[pred.index()] = true;
            touched_blocks[target.index()] = true;
            threaded_any = true;
            break;
        }
    }

    threaded_any
}

/// Threads a correlated `Option<&T>` null-check diamond (`src -> {p_null, p_nonnull} -> m -> {exit_null, exit_nonnull}`),
/// commonly emitted by Rust `slice.iter().enumerate()` loops:
/// - `src` tests `ptrtoint(ptr_val) == 0` -> `p_null` vs `p_nonnull`
/// - `m` merges `phi_ptr = [p_null: 0, p_nonnull: ptr_val]` and tests `ptrtoint(phi_ptr) == 0` -> `exit_null` vs `exit_nonnull`
///
/// Redirects `p_null -> exit_null` and `p_nonnull -> exit_nonnull` directly and replaces `m`'s Phis.
/// Propagates dominating strict unsigned-less-than branch guards (`a <u b`) along
/// single-predecessor true edges to fold redundant dominated bounds checks:
/// - `a <=u b`, `a <u b`, `a != b`, `b >u a`, `b >=u a` -> `true`
/// - `a == b`, `a >u b`, `a >=u b`, `b <u a`, `b <=u a` -> `false`
/// - `(b - a) >=u 1`, `(b - a) >u 0`, `(b - a) != 0` -> `true`
/// - `(b - a) == 0`, `(b - a) <u 1` -> `false`
// ---------------------------------------------------------------------------
// Sequential range-check & redundant duplicate-branch folding
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct RangeCheckBound {
    val: ValueId,
    ty: wz_ir::TypeId,
    bits: u8,
    is_signed: bool,
    is_lower: bool,
    /// Raw masked constant bound (`lo` for lower bound, `hi` for upper bound).
    bound_bits: u128,
    exit_bb: BlockId,
    cont_bb: BlockId,
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn swap_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

/// Returns `Some(true)` if `c2` is provably identical to `c1`, `Some(false)` if `c2` is
/// provably `!c1`, or `None` otherwise.
fn match_same_or_inverted_cond(func: &Function, mut c1: ValueId, mut c2: ValueId) -> Option<bool> {
    if c1 == c2 {
        return Some(true);
    }
    let mut same = true;
    let strip_not = |mut v: ValueId, pol: &mut bool| -> ValueId {
        for _ in 0..2 {
            let Some(m) = func.value_meta(v) else {
                break;
            };
            if m.flags.contains(ValueFlags::IS_PARAM) {
                break;
            }
            let inst = func.insts[m.def as usize];
            if inst.op == Opcode::Not
                && let Some(&inner) = func.inst_raw_operands(&inst).first()
            {
                v = ValueId::new(inner);
                *pol = !*pol;
                continue;
            }
            break;
        }
        v
    };
    c1 = strip_not(c1, &mut same);
    c2 = strip_not(c2, &mut same);
    if c1 == c2 {
        return Some(same);
    }
    let m1 = func.value_meta(c1)?;
    let m2 = func.value_meta(c2)?;
    if m1.flags.contains(ValueFlags::IS_PARAM) || m2.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i1 = func.insts[m1.def as usize];
    let i2 = func.insts[m2.def as usize];
    if i1.op != Opcode::ICmp || i2.op != Opcode::ICmp {
        return None;
    }
    let p1 = ICmpPred::from_u16(i1.aux)?;
    let p2 = ICmpPred::from_u16(i2.aux)?;
    let o1 = func.inst_raw_operands(&i1);
    let o2 = func.inst_raw_operands(&i2);
    if o1.len() < 2 || o2.len() < 2 {
        return None;
    }
    let (a1, b1) = (ValueId::new(o1[0]), ValueId::new(o1[1]));
    let (a2, b2) = (ValueId::new(o2[0]), ValueId::new(o2[1]));
    let p2_aligned = if (a1, b1) == (a2, b2) {
        p2
    } else if (a1, b1) == (b2, a2) {
        swap_icmp_pred(p2)
    } else {
        return None;
    };
    if p1 == p2_aligned {
        Some(same)
    } else if p1 == invert_icmp_pred(p2_aligned) {
        Some(!same)
    } else {
        None
    }
}

/// Matches a `Branch(ICmp(pred, lhs, rhs), t_bb, f_bb)` whose edge to `exit_bb` rejects
/// `val < lo` (lower) or `val > hi` (upper) for integer widths `8 | 16 | 32 | 64`.
/// Handles constant on either operand, swapped true/false arms, and strict/inclusive forms.
fn match_range_check_branch(
    func: &Function,
    cond: ValueId,
    t_bb: BlockId,
    f_bb: BlockId,
    exit_bb: BlockId,
) -> Option<RangeCheckBound> {
    if t_bb == f_bb {
        return None;
    }
    let (exit_on_true, cont_bb) = if t_bb == exit_bb {
        (true, f_bb)
    } else if f_bb == exit_bb {
        (false, t_bb)
    } else {
        return None;
    };
    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let (val, raw_k, eff_pred) = if let Some((k, _)) = const_int_of(func, rhs) {
        (lhs, k, pred)
    } else if let Some((k, _)) = const_int_of(func, lhs) {
        let flipped = match pred {
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            _ => return None,
        };
        (rhs, k, flipped)
    } else {
        return None;
    };
    let out_pred = if exit_on_true {
        eff_pred
    } else {
        invert_icmp_pred(eff_pred)
    };
    let ty = func.value_type(val)?;
    let bits = ty.int_bits()?;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let max_u = mask_bits(u128::MAX, bits);
    let k_u = mask_bits(raw_k, bits);
    let min_s = -(1i128 << (bits - 1));
    let max_s = (1i128 << (bits - 1)) - 1;
    let k_s = sign_extend_bits(k_u, bits);

    let (is_signed, is_lower, bound_bits) = match out_pred {
        ICmpPred::Ult => (false, true, k_u),
        ICmpPred::Ule => (false, true, (k_u < max_u).then_some(k_u + 1)?),
        ICmpPred::Ugt => (false, false, k_u),
        ICmpPred::Uge => (false, false, (k_u > 0).then_some(k_u - 1)?),
        ICmpPred::Slt => (true, true, k_u),
        ICmpPred::Sle => (
            true,
            true,
            (k_s < max_s).then(|| mask_bits((k_s + 1) as u128, bits))?,
        ),
        ICmpPred::Sgt => (true, false, k_u),
        ICmpPred::Sge => (
            true,
            false,
            (k_s > min_s).then(|| mask_bits((k_s - 1) as u128, bits))?,
        ),
        _ => return None,
    };

    Some(RangeCheckBound {
        val,
        ty,
        bits,
        is_signed,
        is_lower,
        bound_bits,
        exit_bb,
        cont_bb,
    })
}

/// Attempts to interpret `(b1, b2)` as an inclusive `[lo, hi]` range check with identical
/// out-of-range exit target (`b1.exit_bb == b2.exit_bb`). Handles swapped `Ule`/`Ugt` and
/// `Sle`/`Sgt` forms (`val <= lo-1 || val > hi` and `val < lo || val >= hi+1`).
fn pair_to_inclusive_range(b1: RangeCheckBound, b2: RangeCheckBound) -> Option<(u128, u128)> {
    if b1.val != b2.val
        || b1.bits != b2.bits
        || b1.is_signed != b2.is_signed
        || b1.exit_bb != b2.exit_bb
    {
        return None;
    }
    let max_u = mask_bits(u128::MAX, b1.bits);
    let min_s = -(1i128 << (b1.bits - 1));
    let max_s = (1i128 << (b1.bits - 1)) - 1;

    // Interpret a bound either as its native direction or flipped inclusive/exclusive form.
    let (raw_lo, raw_hi) = if b1.is_lower && !b2.is_lower {
        (b1.bound_bits, b2.bound_bits)
    } else if !b1.is_lower && b2.is_lower {
        (b2.bound_bits, b1.bound_bits)
    } else {
        return None;
    };

    if b1.is_signed {
        let lo_s = sign_extend_bits(raw_lo, b1.bits);
        let hi_s = sign_extend_bits(raw_hi, b1.bits);
        if lo_s > hi_s || lo_s < min_s || hi_s > max_s {
            return None;
        }
        let span = (hi_s as u128).wrapping_sub(lo_s as u128) & max_u;
        if span >= max_u {
            return None;
        }
        Some((mask_bits(lo_s as u128, b1.bits), span))
    } else {
        if raw_lo > raw_hi {
            return None;
        }
        let span = raw_hi - raw_lo;
        if span >= max_u {
            return None;
        }
        Some((raw_lo, span))
    }
}

/// Checks if `bb`'s sole live non-terminator instructions are pure constants, comparisons,
/// or single-block-local bitwise/shift/cast ops (`And | LShr | Shl | Bitcast | ZExt`) with no
/// uses outside `bb`.
fn is_pure_branch_only_block(
    func: &Function,
    bb: BlockId,
    term_id: InstId,
    val_uses: &ValUses,
) -> bool {
    let mut defs: Vec<ValueId> = Vec::new();
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() && cur != term_id {
        let inst = func.insts[cur.index()];
        if inst.op.is_eh_pad()
            || !matches!(
                inst.op,
                Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Not
                    | Opcode::Xor
                    | Opcode::LShr
                    | Opcode::Shl
                    | Opcode::Bitcast
                    | Opcode::ZExt
                    | Opcode::Trunc
                    | Opcode::ICmp
                    | Opcode::FCmp
            )
        {
            return false;
        }
        if matches!(inst.op, Opcode::LShr | Opcode::Shl) {
            let Some(bits) = func.value_type(inst.result).and_then(TypeId::int_bits) else {
                return false;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2
                || const_int_of(func, ValueId::new(ops[1]))
                    .is_none_or(|(shift, _)| shift >= u128::from(bits))
            {
                return false;
            }
        }
        if inst.result.is_valid() {
            defs.push(inst.result);
        }
        cur = func.inst_links[cur.index()].next;
    }
    for d in defs {
        if let Some(uses) = val_uses.get(d.index()) {
            for &(use_bb, use_iid) in uses {
                if use_bb != bb && func.inst_links[use_iid.index()].block == use_bb {
                    return false;
                }
            }
        }
    }
    true
}

/// Returns `true` iff every `Phi` in `target_bb` has identical incoming values from `p1` and `p2`.
fn phi_incomings_match(func: &Function, target_bb: BlockId, p1: BlockId, p2: BlockId) -> bool {
    for iid in func.block_insts(target_bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&inst);
        let mut v1: Option<ValueId> = None;
        let mut v2: Option<ValueId> = None;
        for &[pred_raw, val_raw] in ops.as_chunks::<2>().0 {
            let pred = BlockId::new(pred_raw);
            if pred == p1 {
                v1 = Some(ValueId::new(val_raw));
            } else if pred == p2 {
                v2 = Some(ValueId::new(val_raw));
            }
        }
        if let (Some(a), Some(b)) = (v1, v2) {
            if a != b {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FloatClassCond {
    Finite,
    NotFinite,
    Nan,
    NotNan,
    Infinite,
    NotInfinite,
}

impl FloatClassCond {
    fn invert(self) -> Self {
        match self {
            Self::Finite => Self::NotFinite,
            Self::NotFinite => Self::Finite,
            Self::Nan => Self::NotNan,
            Self::NotNan => Self::Nan,
            Self::Infinite => Self::NotInfinite,
            Self::NotInfinite => Self::Infinite,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct FloatBitSrc {
    val: ValueId,
    is_f64: bool,
}

fn same_pure_cond_val(func: &Function, a: u32, b: u32, depth: u8) -> bool {
    let (va, vb) = (ValueId::new(a), ValueId::new(b));
    if va == vb {
        return true;
    }
    match (const_int_of(func, va), const_int_of(func, vb)) {
        (Some((ca, ta)), Some((cb, tb))) => return ca == cb && ta == tb,
        (Some(_), None) | (None, Some(_)) => return false,
        (None, None) => {}
    }
    if depth == 0 || func.value_type(va) != func.value_type(vb) {
        return false;
    }
    let (Some(ma), Some(mb)) = (func.value_meta(va), func.value_meta(vb)) else {
        return false;
    };
    if ma.flags.contains(ValueFlags::IS_PARAM) || mb.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let (Some(ia), Some(ib)) = (func.insts.get(ma.def as usize), func.insts.get(mb.def as usize))
    else {
        return false;
    };
    if ia.op != ib.op
        || ia.flags != ib.flags
        || !matches!(
            ia.op,
            Opcode::And | Opcode::LShr | Opcode::Shl | Opcode::Bitcast | Opcode::ZExt
        )
    {
        return false;
    }
    let oa = func.inst_raw_operands(ia);
    let ob = func.inst_raw_operands(ib);
    if oa.len() != ob.len() {
        return false;
    }
    if ia.op == Opcode::And && oa.len() == 2 {
        return (same_pure_cond_val(func, oa[0], ob[0], depth - 1)
            && same_pure_cond_val(func, oa[1], ob[1], depth - 1))
            || (same_pure_cond_val(func, oa[0], ob[1], depth - 1)
                && same_pure_cond_val(func, oa[1], ob[0], depth - 1));
    }
    oa.iter()
        .zip(ob.iter())
        .all(|(&xa, &xb)| same_pure_cond_val(func, xa, xb, depth - 1))
}

fn peel_float_abs_and_bitcast(func: &Function, mut v: ValueId, is_f64: bool) -> FloatBitSrc {
    let abs_mask = if is_f64 {
        0x7fff_ffff_ffff_ffffu128
    } else {
        0x7fff_ffffu128
    };
    let want_fty = if is_f64 { TypeId::F64 } else { TypeId::F32 };
    if let Some(m) = func.value_meta(v)
        && !m.flags.contains(ValueFlags::IS_PARAM)
        && let Some(di) = func.insts.get(m.def as usize)
        && di.op == Opcode::And
    {
        let dops = func.inst_raw_operands(di);
        if dops.len() >= 2 {
            let da = ValueId::new(dops[0]);
            let db = ValueId::new(dops[1]);
            if const_int_of(func, db).is_some_and(|(k, _)| (k & abs_mask) == abs_mask) {
                v = da;
            } else if const_int_of(func, da).is_some_and(|(k, _)| (k & abs_mask) == abs_mask) {
                v = db;
            }
        }
    }
    if let Some(m) = func.value_meta(v)
        && !m.flags.contains(ValueFlags::IS_PARAM)
        && let Some(di) = func.insts.get(m.def as usize)
        && di.op == Opcode::Bitcast
        && let Some(&src) = func.inst_raw_operands(di).first()
    {
        let sv = ValueId::new(src);
        if func.value_type(sv) == Some(want_fty) {
            return FloatBitSrc { val: sv, is_f64 };
        }
    }
    FloatBitSrc { val: v, is_f64 }
}

fn same_float_bit_src(func: &Function, a: FloatBitSrc, b: FloatBitSrc) -> bool {
    if a.is_f64 != b.is_f64 {
        return false;
    }
    if same_pure_cond_val(func, a.val.raw(), b.val.raw(), 4) {
        return true;
    }
    let unwrap_bc = |s: FloatBitSrc| -> ValueId {
        if let Some(m) = func.value_meta(s.val)
            && !m.flags.contains(ValueFlags::IS_PARAM)
            && let Some(di) = func.insts.get(m.def as usize)
            && di.op == Opcode::Bitcast
            && let Some(&inner) = func.inst_raw_operands(di).first()
        {
            return ValueId::new(inner);
        }
        s.val
    };
    same_pure_cond_val(func, unwrap_bc(a).raw(), unwrap_bc(b).raw(), 4)
}

fn float_src_available_outside(
    func: &Function,
    src: FloatBitSrc,
    avoid_blocks: &[BlockId],
) -> bool {
    let Some(meta) = func.value_meta(src.val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(link) = func.inst_links.get(meta.def as usize) else {
        return false;
    };
    link.block.is_valid() && !avoid_blocks.contains(&link.block)
}

/// Emits canonical `((bits >> shift) & exp_mask) <u exp_mask` (`ubfx; cmp #0x7ff; b.lo` on ARM64).
fn emit_float_is_finite_before(func: &mut Function, before: InstId, src: FloatBitSrc) -> ValueId {
    let (int_ty, shift, exp_mask) = if src.is_f64 {
        (TypeId::I64, 52u128, 0x7ffu128)
    } else {
        (TypeId::I32, 23u128, 0xffu128)
    };
    let bits = if func.value_type(src.val) == Some(int_ty) {
        src.val
    } else {
        let next_id = func.insts.len() as u32;
        let bv = func.alloc_value(next_id, int_ty, ValueFlags::NONE);
        let (ops_start, ops_len) = func.push_operands(&[src.val.raw()]);
        func.insert_inst_before(
            before,
            Inst {
                op: Opcode::Bitcast,
                flags: InstFlags::NONE,
                result: bv,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        bv
    };
    let sh_c = insert_const_int_before(func, before, int_ty, shift);
    let next_id = func.insts.len() as u32;
    let shr = func.alloc_value(next_id, int_ty, ValueFlags::NONE);
    let (s_start, s_len) = func.push_operands(&[bits.raw(), sh_c.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::LShr,
            flags: InstFlags::NONE,
            result: shr,
            ops_start: s_start,
            ops_len: s_len,
            aux: 0,
        },
    );
    let mask_c = insert_const_int_before(func, before, int_ty, exp_mask);
    let next_id = func.insts.len() as u32;
    let exp = func.alloc_value(next_id, int_ty, ValueFlags::NONE);
    let (e_start, e_len) = func.push_operands(&[shr.raw(), mask_c.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::And,
            flags: InstFlags::NONE,
            result: exp,
            ops_start: e_start,
            ops_len: e_len,
            aux: 0,
        },
    );
    let next_id = func.insts.len() as u32;
    let cmp_v = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
    let (c_start, c_len) = func.push_operands(&[exp.raw(), mask_c.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: cmp_v,
            ops_start: c_start,
            ops_len: c_len,
            aux: ICmpPred::Ult as u16,
        },
    );
    cmp_v
}

/// Matches `(bits & man_mask) == 0` / `!= 0` (or `(bits << 12|9) == 0` / `!= 0`), returning
/// `Some((src, is_true_when_mant_zero))`.
fn match_float_mant_zero_cond(func: &Function, c: ValueId, depth: u8) -> Option<(FloatBitSrc, bool)> {
    if depth == 0 {
        return None;
    }
    let meta = func.value_meta(c)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Not && ops.len() == 1 {
        let (src, eq_z) = match_float_mant_zero_cond(func, ValueId::new(ops[0]), depth - 1)?;
        return Some((src, !eq_z));
    }
    if inst.op != Opcode::ICmp || ops.len() < 2 {
        return None;
    }
    let pred = ICmpPred::from_u16(inst.aux)?;
    let is_eq = match pred {
        ICmpPred::Eq => true,
        ICmpPred::Ne => false,
        _ => return None,
    };
    let (va, vb) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let lhs = if const_int_of(func, vb).is_some_and(|(k, _)| k == 0) {
        va
    } else if const_int_of(func, va).is_some_and(|(k, _)| k == 0) {
        vb
    } else {
        return None;
    };
    let (is_f64, man_mask, mant_shl) = match func.value_type(lhs)? {
        TypeId::I64 => (true, 0x000f_ffff_ffff_ffffu128, 12u128),
        TypeId::I32 => (false, 0x007f_ffffu128, 9u128),
        _ => return None,
    };
    let lmeta = func.value_meta(lhs)?;
    if lmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let linst = func.insts.get(lmeta.def as usize)?;
    let lops = func.inst_raw_operands(linst);
    if lops.len() < 2 {
        return None;
    }
    match linst.op {
        Opcode::And => {
            let (inner, mval) = if let Some((k, _)) = const_int_of(func, ValueId::new(lops[1])) {
                (ValueId::new(lops[0]), k)
            } else if let Some((k, _)) = const_int_of(func, ValueId::new(lops[0])) {
                (ValueId::new(lops[1]), k)
            } else {
                return None;
            };
            (mval == man_mask).then(|| (peel_float_abs_and_bitcast(func, inner, is_f64), is_eq))
        }
        Opcode::Shl
            if const_int_of(func, ValueId::new(lops[1])).is_some_and(|(k, _)| k == mant_shl) =>
        {
            Some((
                peel_float_abs_and_bitcast(func, ValueId::new(lops[0]), is_f64),
                is_eq,
            ))
        }
        _ => None,
    }
}

/// Recognizes IEEE 754 bit-level and `FCmp` classification tests for `f64`/`f32`:
/// `Finite`, `NotFinite`, `Nan`, `NotNan`, `Infinite`, and `NotInfinite` (including
/// `((bits << 1) cmp 0xffe0...)`, `((bits & abs) cmp 0x7ff0...)`, `((bits & 0x7ff0...) == 0x7ff0...)`,
/// `((bits >> 52) & 0x7ff) cmp 0x7ff`, `FCmp(Uno|Ord, f, f)`, `Not`, and `And`/`Or` with `mant == 0`).
fn match_float_classify_cond(
    func: &Function,
    c: ValueId,
    depth: u8,
) -> Option<(FloatBitSrc, FloatClassCond)> {
    if depth == 0 {
        return None;
    }
    let meta = func.value_meta(c)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Not if ops.len() == 1 => {
            let (src, cls) = match_float_classify_cond(func, ValueId::new(ops[0]), depth - 1)?;
            return Some((src, cls.invert()));
        }
        Opcode::FCmp if ops.len() >= 2 => {
            let pred = wz_ir::FCmpPred::from_u16(inst.aux)?;
            let cls = match pred {
                wz_ir::FCmpPred::Uno => FloatClassCond::Nan,
                wz_ir::FCmpPred::Ord => FloatClassCond::NotNan,
                _ => return None,
            };
            if !same_pure_cond_val(func, ops[0], ops[1], 4) {
                return None;
            }
            let fty = func.value_type(ValueId::new(ops[0]))?;
            let is_f64 = match fty {
                TypeId::F64 => true,
                TypeId::F32 => false,
                _ => return None,
            };
            return Some((
                FloatBitSrc {
                    val: ValueId::new(ops[0]),
                    is_f64,
                },
                cls,
            ));
        }
        Opcode::And if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            for (x, y) in [(a, b), (b, a)] {
                if let Some((sx, cx)) = match_float_classify_cond(func, x, depth - 1) {
                    if let Some((sy, eq_z)) = match_float_mant_zero_cond(func, y, depth - 1)
                        && same_float_bit_src(func, sx, sy)
                        && cx == FloatClassCond::NotFinite
                    {
                        return Some((
                            sx,
                            if eq_z {
                                FloatClassCond::Infinite
                            } else {
                                FloatClassCond::Nan
                            },
                        ));
                    }
                    if let Some((sy, cy)) = match_float_classify_cond(func, y, depth - 1)
                        && same_float_bit_src(func, sx, sy)
                    {
                        let merged = match (cx, cy) {
                            (FloatClassCond::NotFinite, FloatClassCond::Infinite)
                            | (FloatClassCond::Infinite, FloatClassCond::NotFinite) => {
                                Some(FloatClassCond::Infinite)
                            }
                            (FloatClassCond::NotFinite, FloatClassCond::Nan)
                            | (FloatClassCond::Nan, FloatClassCond::NotFinite) => {
                                Some(FloatClassCond::Nan)
                            }
                            _ if cx == cy => Some(cx),
                            _ => None,
                        };
                        if let Some(m) = merged {
                            return Some((sx, m));
                        }
                    }
                }
            }
            return None;
        }
        Opcode::Or if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            for (x, y) in [(a, b), (b, a)] {
                if let Some((sx, cx)) = match_float_classify_cond(func, x, depth - 1) {
                    if let Some((sy, eq_z)) = match_float_mant_zero_cond(func, y, depth - 1)
                        && same_float_bit_src(func, sx, sy)
                        && cx == FloatClassCond::Finite
                    {
                        return Some((
                            sx,
                            if eq_z {
                                FloatClassCond::NotNan
                            } else {
                                FloatClassCond::NotInfinite
                            },
                        ));
                    }
                    if let Some((sy, cy)) = match_float_classify_cond(func, y, depth - 1)
                        && same_float_bit_src(func, sx, sy)
                    {
                        let merged = match (cx, cy) {
                            (FloatClassCond::Finite, FloatClassCond::NotInfinite)
                            | (FloatClassCond::NotInfinite, FloatClassCond::Finite) => {
                                Some(FloatClassCond::NotInfinite)
                            }
                            (FloatClassCond::Finite, FloatClassCond::NotNan)
                            | (FloatClassCond::NotNan, FloatClassCond::Finite) => {
                                Some(FloatClassCond::NotNan)
                            }
                            (FloatClassCond::Nan, FloatClassCond::Infinite)
                            | (FloatClassCond::Infinite, FloatClassCond::Nan)
                            | (FloatClassCond::NotFinite, FloatClassCond::Nan)
                            | (FloatClassCond::Nan, FloatClassCond::NotFinite)
                            | (FloatClassCond::NotFinite, FloatClassCond::Infinite)
                            | (FloatClassCond::Infinite, FloatClassCond::NotFinite) => {
                                Some(FloatClassCond::NotFinite)
                            }
                            _ if cx == cy => Some(cx),
                            _ => None,
                        };
                        if let Some(m) = merged {
                            return Some((sx, m));
                        }
                    }
                }
            }
            return None;
        }
        Opcode::ICmp if ops.len() >= 2 => {}
        _ => return None,
    }

    let pred = ICmpPred::from_u16(inst.aux)?;
    let va = ValueId::new(ops[0]);
    let vb = ValueId::new(ops[1]);
    let (lhs, rhs_c, pred) = if let Some((k, _)) = const_int_of(func, vb) {
        (va, k, pred)
    } else if let Some((k, _)) = const_int_of(func, va) {
        (vb, k, swap_icmp_pred(pred))
    } else {
        return None;
    };
    let lhs_ty = func.value_type(lhs)?;
    let (is_f64, exp_mask_shifted, exp_mask_raw, shift, abs_mask, shl_thresh) = match lhs_ty {
        TypeId::I64 => (
            true,
            0x7ff0_0000_0000_0000u128,
            0x7ffu128,
            52u128,
            0x7fff_ffff_ffff_ffffu128,
            0x7ffu128 << 53,
        ),
        TypeId::I32 => (
            false,
            0x7f80_0000u128,
            0xffu128,
            23u128,
            0x7fff_ffffu128,
            0xffu128 << 24,
        ),
        _ => return None,
    };
    let lmeta = func.value_meta(lhs)?;
    if lmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let linst = func.insts.get(lmeta.def as usize)?;
    let lops = func.inst_raw_operands(linst);
    if lops.len() < 2 {
        return None;
    }
    let cls_from_mag = |p: ICmpPred| -> Option<FloatClassCond> {
        match p {
            ICmpPred::Ult => Some(FloatClassCond::Finite),
            ICmpPred::Uge => Some(FloatClassCond::NotFinite),
            ICmpPred::Eq => Some(FloatClassCond::Infinite),
            ICmpPred::Ne => Some(FloatClassCond::NotInfinite),
            ICmpPred::Ugt => Some(FloatClassCond::Nan),
            ICmpPred::Ule => Some(FloatClassCond::NotNan),
            _ => None,
        }
    };
    let cls_from_exp = |p: ICmpPred| -> Option<FloatClassCond> {
        match p {
            ICmpPred::Eq | ICmpPred::Uge => Some(FloatClassCond::NotFinite),
            ICmpPred::Ne | ICmpPred::Ult => Some(FloatClassCond::Finite),
            _ => None,
        }
    };
    if linst.op == Opcode::Shl
        && rhs_c == shl_thresh
        && const_int_of(func, ValueId::new(lops[1])).is_some_and(|(k, _)| k == 1)
    {
        return cls_from_mag(pred).map(|cls| {
            (
                peel_float_abs_and_bitcast(func, ValueId::new(lops[0]), is_f64),
                cls,
            )
        });
    }
    if linst.op == Opcode::LShr
        && rhs_c == exp_mask_raw
        && const_int_of(func, ValueId::new(lops[1])).is_some_and(|(k, _)| k == shift)
    {
        let inner = ValueId::new(lops[0]);
        if let Some(im) = func.value_meta(inner)
            && !im.flags.contains(ValueFlags::IS_PARAM)
            && let Some(ii) = func.insts.get(im.def as usize)
            && ii.op == Opcode::And
        {
            let iops = func.inst_raw_operands(ii);
            if iops.len() >= 2
                && (const_int_of(func, ValueId::new(iops[1])).is_some_and(|(k, _)| k == abs_mask)
                    || const_int_of(func, ValueId::new(iops[0]))
                        .is_some_and(|(k, _)| k == abs_mask))
            {
                return cls_from_exp(pred)
                    .map(|cls| (peel_float_abs_and_bitcast(func, inner, is_f64), cls));
            }
        }
    }
    if linst.op == Opcode::LShr
        && rhs_c == exp_mask_raw
        && const_int_of(func, ValueId::new(lops[1])).is_some_and(|(k, _)| k == shift + 1)
    {
        let inner = ValueId::new(lops[0]);
        if let Some(im) = func.value_meta(inner)
            && !im.flags.contains(ValueFlags::IS_PARAM)
            && let Some(ii) = func.insts.get(im.def as usize)
            && ii.op == Opcode::Shl
        {
            let iops = func.inst_raw_operands(ii);
            if iops.len() >= 2
                && const_int_of(func, ValueId::new(iops[1])).is_some_and(|(k, _)| k == 1)
            {
                return cls_from_exp(pred).map(|cls| {
                    (
                        peel_float_abs_and_bitcast(func, ValueId::new(iops[0]), is_f64),
                        cls,
                    )
                });
            }
        }
    }
    if linst.op == Opcode::And {
        let (inner, mval) = if let Some((k, _)) = const_int_of(func, ValueId::new(lops[1])) {
            (ValueId::new(lops[0]), k)
        } else if let Some((k, _)) = const_int_of(func, ValueId::new(lops[0])) {
            (ValueId::new(lops[1]), k)
        } else {
            return None;
        };
        if mval == abs_mask && rhs_c == exp_mask_shifted {
            return cls_from_mag(pred)
                .map(|cls| (peel_float_abs_and_bitcast(func, inner, is_f64), cls));
        }
        if mval == exp_mask_shifted && rhs_c == exp_mask_shifted {
            return cls_from_exp(pred)
                .map(|cls| (peel_float_abs_and_bitcast(func, inner, is_f64), cls));
        }
        if mval == shl_thresh
            && rhs_c == shl_thresh
            && let Some(im) = func.value_meta(inner)
            && !im.flags.contains(ValueFlags::IS_PARAM)
            && let Some(ii) = func.insts.get(im.def as usize)
            && ii.op == Opcode::Shl
        {
            let iops = func.inst_raw_operands(ii);
            if iops.len() >= 2
                && const_int_of(func, ValueId::new(iops[1])).is_some_and(|(k, _)| k == 1)
            {
                return cls_from_exp(pred).map(|cls| {
                    (
                        peel_float_abs_and_bitcast(func, ValueId::new(iops[0]), is_f64),
                        cls,
                    )
                });
            }
        }
        if mval == exp_mask_raw
            && rhs_c == exp_mask_raw
            && let Some(im) = func.value_meta(inner)
            && !im.flags.contains(ValueFlags::IS_PARAM)
            && let Some(ii) = func.insts.get(im.def as usize)
            && ii.op == Opcode::LShr
        {
            let iops = func.inst_raw_operands(ii);
            if iops.len() >= 2
                && const_int_of(func, ValueId::new(iops[1])).is_some_and(|(k, _)| k == shift)
            {
                return cls_from_exp(pred).map(|cls| {
                    (
                        peel_float_abs_and_bitcast(func, ValueId::new(iops[0]), is_f64),
                        cls,
                    )
                });
            }
        }
    }
    None
}

/// Compares two branch condition values for semantic equivalence.
/// Returns `Some(false)` when `c2 == c1`, `Some(true)` when `c2 == !c1` (pure `ICmp` only),
/// or `None` when not proven equivalent.
fn same_or_inverted_cond(func: &Function, c1: ValueId, c2: ValueId) -> Option<bool> {
    if c1 == c2 {
        return Some(false);
    }
    if let (Some((s1, k1)), Some((s2, k2))) = (
        match_float_classify_cond(func, c1, 4),
        match_float_classify_cond(func, c2, 4),
    ) && same_float_bit_src(func, s1, s2)
    {
        if k1 == k2 {
            return Some(false);
        }
        if k1 == k2.invert() {
            return Some(true);
        }
        return None;
    }
    let m1 = func.value_meta(c1)?;
    let m2 = func.value_meta(c2)?;
    if m1.flags.contains(ValueFlags::IS_PARAM) || m2.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let i1 = func.insts.get(m1.def as usize)?;
    let i2 = func.insts.get(m2.def as usize)?;
    if i1.op != i2.op {
        return None;
    }
    let o1 = func.inst_raw_operands(i1);
    let o2 = func.inst_raw_operands(i2);
    if o1.len() < 2 || o2.len() < 2 {
        return None;
    }
    let same_val = |a: u32, b: u32| -> bool { same_pure_cond_val(func, a, b, 4) };
    let swap_icmp = swap_icmp_pred;
    let same_fval = |a: u32, b: u32| -> bool {
        let (va, vb) = (ValueId::new(a), ValueId::new(b));
        if va == vb {
            return true;
        }
        let fbits = |v: ValueId| -> Option<(u128, TypeId)> {
            let m = func.value_meta(v)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts.get(m.def as usize)?;
            if inst.op != Opcode::ConstFloat {
                return None;
            }
            let ty = func.value_type(v)?;
            match func.aux_consts.get(inst.ops_start as usize)? {
                &ConstData::Float(bits) => Some((bits, ty)),
                _ => None,
            }
        };
        matches!((fbits(va), fbits(vb)), (Some((ba, ta)), Some((bb, tb))) if ba == bb && ta == tb)
    };

    match i1.op {
        Opcode::ICmp => {
            let p1 = ICmpPred::from_u16(i1.aux)?;
            let p2 = ICmpPred::from_u16(i2.aux)?;
            if same_val(o1[0], o2[0]) && same_val(o1[1], o2[1]) {
                if p1 == p2 {
                    return Some(false);
                }
                if invert_icmp_pred(p1) == p2 {
                    return Some(true);
                }
            }
            if same_val(o1[0], o2[1]) && same_val(o1[1], o2[0]) {
                let p2_swapped = swap_icmp(p2);
                if p1 == p2_swapped {
                    return Some(false);
                }
                if invert_icmp_pred(p1) == p2_swapped {
                    return Some(true);
                }
            }
            None
        }
        Opcode::FCmp => {
            // Only fold strictly identical `FCmp` (same predicate & bitwise-equal operands);
            // never invert blindly due to NaN semantics.
            if i1.aux == i2.aux && same_fval(o1[0], o2[0]) && same_fval(o1[1], o2[1]) {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Collapses a diamond where `bb` branches to single-predecessor pure blocks `b1` and `b2`
/// that both branch on equivalent (or inverted) conditions to the same `(t, f)` target pair
/// with identical PHI incoming values (common in `f32`/`f64::classify()`).
fn fold_same_cond_diamond_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
    dirty_vr: &mut FxHashSet<ValueId>,
) -> bool {
    let num_blocks = func.blocks.len();
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;

    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        if touched.contains(&bb) || !cfg.is_reachable(bb) {
            continue;
        }
        let term_id = func.blocks[bi].last_inst;
        if term_id.is_invalid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 {
            continue;
        }
        let b1 = BlockId::new(tops[1]);
        let b2 = BlockId::new(tops[2]);
        if b1 == b2
            || b1 == bb
            || b2 == bb
            || b1 == BlockId::new(0)
            || b2 == BlockId::new(0)
            || touched.contains(&b1)
            || touched.contains(&b2)
            || cfg.preds(b1) != [bb]
            || cfg.preds(b2) != [bb]
        {
            continue;
        }
        let t1_id = func.blocks[b1.index()].last_inst;
        let t2_id = func.blocks[b2.index()].last_inst;
        if t1_id.is_invalid() || t2_id.is_invalid() {
            continue;
        }
        let t1_inst = func.insts[t1_id.index()];
        let t2_inst = func.insts[t2_id.index()];
        if t1_inst.op != Opcode::Branch || t2_inst.op != Opcode::Branch {
            continue;
        }
        let o1 = func.inst_raw_operands(&t1_inst);
        let o2 = func.inst_raw_operands(&t2_inst);
        if o1.len() < 3 || o2.len() < 3 {
            continue;
        }
        let c1 = ValueId::new(o1[0]);
        let c2 = ValueId::new(o2[0]);
        let t1 = BlockId::new(o1[1]);
        let f1 = BlockId::new(o1[2]);
        let t2 = BlockId::new(o2[1]);
        let f2 = BlockId::new(o2[2]);
        if t1 == f1 || t2 == f2 {
            continue;
        }
        let cond_bb = ValueId::new(tops[0]);
        let mut mant_split_src: Option<(FloatBitSrc, BlockId, BlockId)> = None;
        let targets_pair = if let Some(inverted) = same_or_inverted_cond(func, c1, c2) {
            let (t2_norm, f2_norm) = if inverted { (f2, t2) } else { (t2, f2) };
            if t1 == t2_norm && f1 == f2_norm {
                if let Some((fsrc, fcls)) = match_float_classify_cond(func, c1, 4)
                    && float_src_available_outside(func, fsrc, &[b1, b2])
                    && matches!(fcls, FloatClassCond::Finite | FloatClassCond::NotFinite)
                {
                    let (fin_bb, nonfin_bb) = if fcls == FloatClassCond::Finite {
                        (t1, f1)
                    } else {
                        (f1, t1)
                    };
                    mant_split_src = Some((fsrc, fin_bb, nonfin_bb));
                }
                Some((t1, f1))
            } else {
                None
            }
        } else if let Some((msrc, m_eq_zero)) = match_float_mant_zero_cond(func, cond_bb, 4)
            && float_src_available_outside(func, msrc, &[b1, b2])
        {
            // `mant == 0` diamond where the zero arm tests `Infinite`/`NotFinite` and the
            // nonzero arm tests `Nan`/`NotFinite` (with matching `(non_fin, fin)` targets).
            let (cz, tz, fz, cnz, tnz, fnz) = if m_eq_zero {
                (c1, t1, f1, c2, t2, f2)
            } else {
                (c2, t2, f2, c1, t1, f1)
            };
            match (
                match_float_classify_cond(func, cz, 4),
                match_float_classify_cond(func, cnz, 4),
            ) {
                (Some((sz, kz)), Some((snz, knz)))
                    if same_float_bit_src(func, msrc, sz)
                        && same_float_bit_src(func, msrc, snz) =>
                {
                    let norm_z = match kz {
                        FloatClassCond::Infinite | FloatClassCond::NotFinite => Some((tz, fz)),
                        FloatClassCond::NotInfinite | FloatClassCond::Finite => Some((fz, tz)),
                        _ => None,
                    };
                    let norm_nz = match knz {
                        FloatClassCond::Nan | FloatClassCond::NotFinite => Some((tnz, fnz)),
                        FloatClassCond::NotNan | FloatClassCond::Finite => Some((fnz, tnz)),
                        _ => None,
                    };
                    match (norm_z, norm_nz) {
                        (Some((nf1, fin1)), Some((nf2, fin2)))
                            if nf1 == nf2 && fin1 == fin2 =>
                        {
                            mant_split_src = Some((msrc, fin1, nf1));
                            Some((t1, f1))
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let Some((t1, f1)) = targets_pair else {
            continue;
        };
        if t1 == bb
            || t1 == b1
            || t1 == b2
            || f1 == bb
            || f1 == b1
            || f1 == b2
            || touched.contains(&t1)
            || touched.contains(&f1)
            || cfg.preds(t1).contains(&bb)
            || cfg.preds(f1).contains(&bb)
        {
            continue;
        }
        if !phi_incomings_match(func, t1, b1, b2) || !phi_incomings_match(func, f1, b1, b2) {
            continue;
        }
        let uses = shared_val_uses.get_or_build(func);
        if !is_pure_branch_only_block(func, b1, t1_id, uses)
            || !is_pure_branch_only_block(func, b2, t2_id, uses)
        {
            continue;
        }

        if let Some((msrc, fin_bb, nonfin_bb)) = mant_split_src {
            let is_fin = emit_float_is_finite_before(func, term_id, msrc);
            let (b_start, b_len) =
                func.push_operands(&[is_fin.raw(), fin_bb.raw(), nonfin_bb.raw()]);
            func.insts[term_id.index()].ops_start = b_start;
            func.insts[term_id.index()].ops_len = b_len;
        } else {
            // Move `b1`'s pure condition instructions (in order) into `bb` before `term_id`,
            // scrubbing poison-generating fast-math flags and path-sensitive `value_ranges`.
            let mut to_move: Vec<InstId> = Vec::new();
            let mut cur = func.blocks[b1.index()].first_inst;
            while cur.is_valid() && cur != t1_id {
                to_move.push(cur);
                cur = func.inst_links[cur.index()].next;
            }
            for iid in to_move {
                hoist_inst_before(func, iid, term_id, dirty_vr);
            }

            let (b_start, b_len) = func.push_operands(&[c1.raw(), t1.raw(), f1.raw()]);
            func.insts[term_id.index()].ops_start = b_start;
            func.insts[term_id.index()].ops_len = b_len;
        }
        dirty_bw.insert(bb);
        rename_phi_pred(func, t1, b1, bb);
        remove_phi_incoming(func, t1, b2);
        rename_phi_pred(func, f1, b1, bb);
        remove_phi_incoming(func, f1, b2);
        replace_block_with_unreachable(func, b1, t1_id, dirty_bw);
        replace_block_with_unreachable(func, b2, t2_id, dirty_bw);
        touched.insert(bb);
        touched.insert(b1);
        touched.insert(b2);
        touched.insert(t1);
        touched.insert(f1);
        changed = true;
    }

    changed
}

/// Folds two consecutive single-predecessor branch patterns:
/// 1. Sequential inclusive range checks (`x < lo || x > hi`, unsigned or signed, including
///    swapped/upper-first forms) -> `(x - lo) >u (hi - lo)`.
/// 2. Redundant consecutive branches testing the exact same (or inverted `ICmp`) condition,
///    including `FCmp` (e.g., duplicate `f64::is_finite` NaN/Inf guards).
fn fold_sequential_range_and_dup_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;

    for b1i in 0..num_blocks {
        let bb1 = BlockId::from_usize(b1i);
        if touched.contains(&bb1) || !cfg.is_reachable(bb1) {
            continue;
        }
        let t1_id = func.blocks[b1i].last_inst;
        if t1_id.is_invalid() {
            continue;
        }
        let t1_inst = func.insts[t1_id.index()];
        if t1_inst.op != Opcode::Branch {
            continue;
        }
        let t1_ops = func.inst_raw_operands(&t1_inst);
        if t1_ops.len() < 3 {
            continue;
        }
        let c1 = ValueId::new(t1_ops[0]);
        let true1 = BlockId::new(t1_ops[1]);
        let false1 = BlockId::new(t1_ops[2]);
        if true1 == false1 {
            continue;
        }

        // Check both arms as potential `bb2` (for dup-branch folding and range-check folding).
        for (bb2, other1, bb2_taken_on_true) in [(false1, true1, false), (true1, false1, true)] {
            if bb2 == bb1
                || bb2 == BlockId::new(0)
                || touched.contains(&bb2)
                || touched.contains(&other1)
                || cfg.preds(bb2) != [bb1]
            {
                continue;
            }
            let t2_id = func.blocks[bb2.index()].last_inst;
            if t2_id.is_invalid() {
                continue;
            }
            let t2_inst = func.insts[t2_id.index()];
            if t2_inst.op != Opcode::Branch {
                continue;
            }
            let t2_ops = func.inst_raw_operands(&t2_inst);
            if t2_ops.len() < 3 {
                continue;
            }
            let c2 = ValueId::new(t2_ops[0]);
            let true2 = BlockId::new(t2_ops[1]);
            let false2 = BlockId::new(t2_ops[2]);
            if true2 == false2
                || true2 == bb1
                || true2 == bb2
                || false2 == bb1
                || false2 == bb2
            {
                continue;
            }
            // (A) Sequential inclusive range-check folding.
            if let (Some(b1), Some(b2)) = (
                match_range_check_branch(func, c1, true1, false1, other1),
                match_range_check_branch(func, c2, true2, false2, other1),
            ) && b1.cont_bb == bb2
                && b2.cont_bb != other1
                && b2.cont_bb != bb1
                && b2.cont_bb != bb2
                && !touched.contains(&b2.cont_bb)
                && !cfg.preds(b2.cont_bb).contains(&bb1)
                && let Some((lo_bits, span)) = pair_to_inclusive_range(b1, b2)
                && phi_incomings_match(func, other1, bb1, bb2)
            {
                let uses = shared_val_uses.get_or_build(func);
                if !is_pure_branch_only_block(func, bb2, t2_id, uses) {
                    continue;
                }
                let body = b2.cont_bb;
                let diff = if lo_bits == 0 {
                    b1.val
                } else {
                    let lo_c = insert_const_int_before(func, t1_id, b1.ty, lo_bits);
                    let next_id = func.insts.len() as u32;
                    let dv = func.alloc_value(next_id, b1.ty, ValueFlags::NONE);
                    let (ops_start, ops_len) = func.push_operands(&[b1.val.raw(), lo_c.raw()]);
                    func.insert_inst_before(
                        t1_id,
                        Inst {
                            op: Opcode::Sub,
                            flags: InstFlags::NONE,
                            result: dv,
                            ops_start,
                            ops_len,
                            aux: 0,
                        },
                    );
                    dv
                };
                let span_c = insert_const_int_before(func, t1_id, b1.ty, span);
                let next_id = func.insts.len() as u32;
                let cmp_v = func.alloc_value(next_id, wz_ir::TypeId::I1, ValueFlags::NONE);
                let (c_start, c_len) = func.push_operands(&[diff.raw(), span_c.raw()]);
                func.insert_inst_before(
                    t1_id,
                    Inst {
                        op: Opcode::ICmp,
                        flags: InstFlags::NONE,
                        result: cmp_v,
                        ops_start: c_start,
                        ops_len: c_len,
                        aux: ICmpPred::Ugt as u16,
                    },
                );
                let (b_start, b_len) =
                    func.push_operands(&[cmp_v.raw(), other1.raw(), body.raw()]);
                func.insts[t1_id.index()] = Inst {
                    op: Opcode::Branch,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: b_start,
                    ops_len: b_len,
                    aux: 0,
                };
                dirty_bw.insert(bb1);
                remove_phi_incoming(func, other1, bb2);
                rename_phi_pred(func, body, bb2, bb1);
                replace_block_with_unreachable(func, bb2, t2_id, dirty_bw);
                touched.insert(bb1);
                touched.insert(bb2);
                touched.insert(other1);
                touched.insert(body);
                changed = true;
                break;
            }

            // (B) Duplicate / inverted consecutive branch condition folding.
            if let Some(inverted) = same_or_inverted_cond(func, c1, c2) {
                let uses = shared_val_uses.get_or_build(func);
                if !is_pure_branch_only_block(func, bb2, t2_id, uses) {
                    continue;
                }
                let c2_is_true = bb2_taken_on_true ^ inverted;
                let (cont_bb, dead_bb) = if c2_is_true {
                    (true2, false2)
                } else {
                    (false2, true2)
                };
                if touched.contains(&cont_bb) || touched.contains(&dead_bb) {
                    continue;
                }
                if cont_bb == other1 {
                    if !phi_incomings_match(func, other1, bb1, bb2) {
                        continue;
                    }
                    rewrite_to_jump(func, bb1, t1_id, other1, dirty_bw);
                    remove_phi_incoming(func, other1, bb2);
                    if dead_bb != other1 {
                        remove_phi_incoming(func, dead_bb, bb2);
                    }
                } else {
                    if dead_bb == other1 && !phi_incomings_match(func, other1, bb1, bb2) {
                        continue;
                    }
                    if cfg.preds(cont_bb).contains(&bb1) {
                        continue;
                    }
                    let (new_t, new_f) = if bb2_taken_on_true {
                        (cont_bb, other1)
                    } else {
                        (other1, cont_bb)
                    };
                    if let Some((fsrc, fcls)) = match_float_classify_cond(func, c1, 4)
                        && float_src_available_outside(func, fsrc, &[bb2])
                        && matches!(fcls, FloatClassCond::Finite | FloatClassCond::NotFinite)
                    {
                        let is_fin = emit_float_is_finite_before(func, t1_id, fsrc);
                        let (ft, ff) = if fcls == FloatClassCond::Finite {
                            (new_t, new_f)
                        } else {
                            (new_f, new_t)
                        };
                        let (b_start, b_len) =
                            func.push_operands(&[is_fin.raw(), ft.raw(), ff.raw()]);
                        func.insts[t1_id.index()].ops_start = b_start;
                        func.insts[t1_id.index()].ops_len = b_len;
                        dirty_bw.insert(bb1);
                    } else {
                        let (b_start, b_len) =
                            func.push_operands(&[c1.raw(), new_t.raw(), new_f.raw()]);
                        func.insts[t1_id.index()].ops_start = b_start;
                        func.insts[t1_id.index()].ops_len = b_len;
                    }
                    rename_phi_pred(func, cont_bb, bb2, bb1);
                    remove_phi_incoming(func, dead_bb, bb2);
                }
                replace_block_with_unreachable(func, bb2, t2_id, dirty_bw);
                touched.insert(bb1);
                touched.insert(bb2);
                touched.insert(other1);
                touched.insert(cont_bb);
                touched.insert(dead_bb);
                changed = true;
                break;
            }

            // (C) Sequential boolean consensus (e.g. `f64::is_finite` lowered as
            //     `(exp == 0x7ff && mant == 0) || (exp == 0x7ff && mant != 0) -> exp == 0x7ff`,
            //     or `is_nan(f) || is_infinite(f)` / `!is_nan(f) && !is_infinite(f)` regardless
            //     of `bb2`'s branch polarity).
            let (cont2, c2_to_cont_on_true) = if true2 == other1 && false2 != other1 {
                (false2, false)
            } else if false2 == other1 && true2 != other1 {
                (true2, true)
            } else {
                continue;
            };
            if !touched.contains(&cont2)
                && !cfg.preds(cont2).contains(&bb1)
                && phi_incomings_match(func, other1, bb1, bb2)
            {
                let consensus_src = if let Some((s1, k1)) = match_float_classify_cond(func, c1, 4)
                    && let Some((s2, k2)) = match_float_classify_cond(func, c2, 4)
                    && same_float_bit_src(func, s1, s2)
                    && float_src_available_outside(func, s1, &[bb2])
                {
                    let e1 = if bb2_taken_on_true { k1 } else { k1.invert() };
                    let e2 = if c2_to_cont_on_true { k2 } else { k2.invert() };
                    let folds_to_is_fin = matches!(
                        (e1, e2),
                        (FloatClassCond::NotNan, FloatClassCond::NotInfinite)
                            | (FloatClassCond::NotInfinite, FloatClassCond::NotNan)
                            | (FloatClassCond::Finite, FloatClassCond::NotNan)
                            | (FloatClassCond::NotNan, FloatClassCond::Finite)
                            | (FloatClassCond::Finite, FloatClassCond::NotInfinite)
                            | (FloatClassCond::NotInfinite, FloatClassCond::Finite)
                            | (FloatClassCond::Finite, FloatClassCond::Finite)
                    );
                    folds_to_is_fin.then_some(s1)
                } else {
                    None
                };
                if let Some(fsrc) = consensus_src {
                    let uses = shared_val_uses.get_or_build(func);
                    if is_pure_branch_only_block(func, bb2, t2_id, uses) {
                        let is_fin = emit_float_is_finite_before(func, t1_id, fsrc);
                        let (b_start, b_len) =
                            func.push_operands(&[is_fin.raw(), cont2.raw(), other1.raw()]);
                        func.insts[t1_id.index()].ops_start = b_start;
                        func.insts[t1_id.index()].ops_len = b_len;
                        dirty_bw.insert(bb1);
                        remove_phi_incoming(func, other1, bb2);
                        rename_phi_pred(func, cont2, bb2, bb1);
                        replace_block_with_unreachable(func, bb2, t2_id, dirty_bw);
                        touched.insert(bb1);
                        touched.insert(bb2);
                        touched.insert(other1);
                        touched.insert(cont2);
                        changed = true;
                        break;
                    }
                } else if c2_to_cont_on_true == bb2_taken_on_true
                    && let Some(common_p) =
                        match_consensus_branch_pair(func, c1, c2, bb2_taken_on_true)
                {
                    let uses = shared_val_uses.get_or_build(func);
                    if is_pure_branch_only_block(func, bb2, t2_id, uses) {
                        let (new_t, new_f) = if bb2_taken_on_true {
                            (cont2, other1)
                        } else {
                            (other1, cont2)
                        };
                        if let Some((fsrc, fcls)) = match_float_classify_cond(func, common_p, 4)
                            && float_src_available_outside(func, fsrc, &[bb2])
                            && matches!(fcls, FloatClassCond::Finite | FloatClassCond::NotFinite)
                        {
                            let is_fin = emit_float_is_finite_before(func, t1_id, fsrc);
                            let (ft, ff) = if fcls == FloatClassCond::Finite {
                                (new_t, new_f)
                            } else {
                                (new_f, new_t)
                            };
                            let (b_start, b_len) =
                                func.push_operands(&[is_fin.raw(), ft.raw(), ff.raw()]);
                            func.insts[t1_id.index()].ops_start = b_start;
                            func.insts[t1_id.index()].ops_len = b_len;
                        } else {
                            let (b_start, b_len) =
                                func.push_operands(&[common_p.raw(), new_t.raw(), new_f.raw()]);
                            func.insts[t1_id.index()].ops_start = b_start;
                            func.insts[t1_id.index()].ops_len = b_len;
                        }
                        dirty_bw.insert(bb1);
                        remove_phi_incoming(func, other1, bb2);
                        rename_phi_pred(func, cont2, bb2, bb1);
                        replace_block_with_unreachable(func, bb2, t2_id, dirty_bw);
                        touched.insert(bb1);
                        touched.insert(bb2);
                        touched.insert(other1);
                        touched.insert(cont2);
                        changed = true;
                        break;
                    }
                }
            }
        }
    }

    changed
}

/// Returns `common_p` when `(c1, c2)` form a consensus pair matching:
/// - `is_and == false` (`c1 || c2` jumps to `other1`): `And(p, q)` and `And(p, !q)`.
/// - `is_and == true` (`!c1 || !c2` jumps to `other1`): `Or(p, q)` and `Or(p, !q)`.
fn match_consensus_branch_pair(
    func: &Function,
    c1: ValueId,
    c2: ValueId,
    is_and: bool,
) -> Option<ValueId> {
    let inner_op = if is_and { Opcode::Or } else { Opcode::And };
    let extract = |v: ValueId| -> Option<(ValueId, ValueId)> {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        if inst.op != inner_op {
            return None;
        }
        let ops = func.inst_raw_operands(inst);
        (ops.len() >= 2).then(|| (ValueId::new(ops[0]), ValueId::new(ops[1])))
    };
    let (a, b) = extract(c1)?;
    let (c, d) = extract(c2)?;
    let is_equiv = |x: ValueId, y: ValueId| -> bool { same_or_inverted_cond(func, x, y) == Some(false) };
    let is_comp = |x: ValueId, y: ValueId| -> bool {
        if same_or_inverted_cond(func, x, y) == Some(true) {
            return true;
        }
        let not_of = |v: ValueId| -> Option<ValueId> {
            let m = func.value_meta(v)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let i = func.insts.get(m.def as usize)?;
            (i.op == Opcode::Not)
                .then(|| func.inst_raw_operands(i).first().copied().map(ValueId::new))
                .flatten()
        };
        not_of(x) == Some(y) || not_of(y) == Some(x)
    };
    if (is_equiv(a, c) && is_comp(b, d)) || (is_equiv(a, d) && is_comp(b, c)) {
        Some(a)
    } else if (is_equiv(b, c) && is_comp(a, d)) || (is_equiv(b, d) && is_comp(a, c)) {
        Some(b)
    } else {
        None
    }
}

fn fold_dominated_ult_bounds_checks(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
) -> bool {
    // Cheap syntactic pre-check: skip CfgInfo/DomTree completely when no block branches
    // on an unsigned relational ICmp (Ult|Ugt|Ule|Uge).
    let has_ult_branch = (0..func.blocks.len()).any(|bi| {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            return false;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 || ops[1] == ops[2] {
            return false;
        }
        let Some(cmeta) = func.value_meta(ValueId::new(ops[0])) else {
            return false;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) || (cmeta.def as usize) >= func.insts.len() {
            return false;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            return false;
        }
        matches!(
            ICmpPred::from_u16(cinst.aux),
            Some(ICmpPred::Ult | ICmpPred::Ugt | ICmpPred::Ule | ICmpPred::Uge)
        )
    });
    if !has_ult_branch {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));

    // Index `(lo, hi) -> Vec<guarded_bb>` facts where `lo <u hi` holds in every block
    // dominated by `guarded_bb` (since `guarded_bb` has `pred` as its unique predecessor).
    let mut fact_map: FxHashMap<(ValueId, ValueId), Vec<BlockId>> = FxHashMap::default();
    for &pred in cfg.rpo() {
        let last = func.blocks[pred.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let true_bb = BlockId::new(ops[1]);
        let false_bb = BlockId::new(ops[2]);
        if true_bb == false_bb {
            continue;
        }
        let Some(cmeta) = func.value_meta(cond) else {
            continue;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            continue;
        }
        let Some(cpred) = ICmpPred::from_u16(cinst.aux) else {
            continue;
        };
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            continue;
        }
        let lhs = ValueId::new(cops[0]);
        let rhs = ValueId::new(cops[1]);
        if func.value_type(lhs).is_none_or(|t| !t.is_int()) {
            continue;
        }
        if cfg.preds(true_bb) == [pred] {
            match cpred {
                ICmpPred::Ult => fact_map.entry((lhs, rhs)).or_default().push(true_bb),
                ICmpPred::Ugt => fact_map.entry((rhs, lhs)).or_default().push(true_bb),
                _ => {}
            }
        }
        if cfg.preds(false_bb) == [pred] {
            match cpred {
                ICmpPred::Uge => fact_map.entry((lhs, rhs)).or_default().push(false_bb),
                ICmpPred::Ule => fact_map.entry((rhs, lhs)).or_default().push(false_bb),
                _ => {}
            }
        }
    }

    if fact_map.is_empty() {
        return false;
    }

    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let mut to_fold: Vec<(InstId, ValueId, bool)> = Vec::new();

    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let x = ValueId::new(ops[0]);
            let y = ValueId::new(ops[1]);
            if func.value_type(x).is_none_or(|t| !t.is_int()) {
                continue;
            }

            let mut folded_bool: Option<bool> = None;
            if let Some(gbbs) = fact_map.get(&(x, y))
                && gbbs.iter().any(|&gbb| dom.dominates(gbb, bb))
            {
                folded_bool = match pred {
                    ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ne => Some(true),
                    ICmpPred::Eq | ICmpPred::Ugt | ICmpPred::Uge => Some(false),
                    _ => None,
                };
            }
            if folded_bool.is_none()
                && let Some(gbbs) = fact_map.get(&(y, x))
                && gbbs.iter().any(|&gbb| dom.dominates(gbb, bb))
            {
                folded_bool = match pred {
                    ICmpPred::Ugt | ICmpPred::Uge | ICmpPred::Ne => Some(true),
                    ICmpPred::Eq | ICmpPred::Ult | ICmpPred::Ule => Some(false),
                    _ => None,
                };
            }
            if folded_bool.is_none()
                && let Some(xmeta) = func.value_meta(x)
                && !xmeta.flags.contains(ValueFlags::IS_PARAM)
                && func.insts[xmeta.def as usize].op == Opcode::Sub
                && let Some((cy, _)) = const_int_of(func, y)
            {
                let sops = func.inst_raw_operands(&func.insts[xmeta.def as usize]);
                if sops.len() >= 2
                    && let Some(gbbs) =
                        fact_map.get(&(ValueId::new(sops[1]), ValueId::new(sops[0])))
                    && gbbs.iter().any(|&gbb| dom.dominates(gbb, bb))
                {
                    folded_bool = match (pred, cy) {
                        (ICmpPred::Uge, 1) | (ICmpPred::Ugt, 0) | (ICmpPred::Ne, 0) => Some(true),
                        (ICmpPred::Ult, 1) | (ICmpPred::Ule, 0) | (ICmpPred::Eq, 0) => Some(false),
                        _ => None,
                    };
                }
            }

            if let Some(bval) = folded_bool {
                to_fold.push((iid, inst.result, bval));
            }
        }
    }

    if to_fold.is_empty() {
        return false;
    }

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_iids: Vec<InstId> = Vec::with_capacity(to_fold.len());
    for (iid, old_val, bval) in to_fold {
        let cval = insert_const_int_before(func, iid, wz_ir::TypeId::I1, u128::from(bval));
        replacements.insert(old_val, cval);
        dead_iids.push(iid);
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead_iids);
    true
}

/// Propagates boolean branch conditions along non-critical edges (`cfg.preds(target) == [src]`):
/// inside any block dominated by `then_bb` (resp. `else_bb`), uses of `cond` are replaced with
/// `const.i1 1` (resp. `const.i1 0`), and dominated `Select(cond, a, b)` instructions fold
/// directly to `a` (resp. `b`).
fn fold_dominated_branch_conds(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let has_branch = (0..func.blocks.len()).any(|bi| {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            return false;
        }
        let ops = func.inst_raw_operands(&term);
        ops.len() >= 3
            && ops[1] != ops[2]
            && const_int_of(func, ValueId::new(ops[0])).is_none()
            && func.value_type(ValueId::new(ops[0])) == Some(TypeId::I1)
    });
    if !has_branch {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut facts: Vec<(BlockId, InstId, ValueId, BlockId, bool)> = Vec::new();
    let mut edge_phi_changed = false;
    for &src_bb in cfg.rpo() {
        let src_term = func.blocks[src_bb.index()].last_inst;
        if src_term.is_invalid() {
            continue;
        }
        let term = func.insts[src_term.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let then_bb = BlockId::new(ops[1]);
        let else_bb = BlockId::new(ops[2]);
        if then_bb == else_bb
            || const_int_of(func, cond).is_some()
            || func.value_type(cond) != Some(TypeId::I1)
        {
            continue;
        }
        if then_bb != src_bb && cfg.preds(then_bb) == [src_bb] {
            facts.push((src_bb, src_term, cond, then_bb, true));
        }
        if else_bb != src_bb && cfg.preds(else_bb) == [src_bb] {
            facts.push((src_bb, src_term, cond, else_bb, false));
        }
        // For multi-predecessor targets with Phis (e.g., unrolled `Iterator::find` merging
        // `select(cond, k, 255)` on each early-exit arm), simplify any Phi incoming from
        // `src_bb` driven by `cond` (or its negation / inverted `ICmp`) along this exact edge.
        for (target_bb, known_bool) in [(then_bb, true), (else_bb, false)] {
            if cfg.preds(target_bb).len() <= 1 {
                continue;
            }
            let first = func.blocks[target_bb.index()].first_inst;
            if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
                continue;
            }
            let mut phi_updates: Vec<(InstId, Vec<u32>)> = Vec::new();
            for iid in func.block_insts(target_bb) {
                let pinst = func.insts[iid.index()];
                if pinst.op != Opcode::Phi {
                    break;
                }
                let pops = func.inst_raw_operands(&pinst);
                let mut updated: Option<Vec<u32>> = None;
                for (pair_idx, pair) in pops.as_chunks::<2>().0.iter().enumerate() {
                    if BlockId::new(pair[0]) != src_bb {
                        continue;
                    }
                    let inc_v = ValueId::new(pair[1]);
                    let Some(im) = func.value_meta(inc_v) else {
                        continue;
                    };
                    if im.flags.contains(ValueFlags::IS_PARAM) {
                        continue;
                    }
                    let sinst = func.insts[im.def as usize];
                    if sinst.op != Opcode::Select {
                        continue;
                    }
                    let sops = func.inst_raw_operands(&sinst);
                    if sops.len() < 3 {
                        continue;
                    }
                    if let Some(same_pol) =
                        match_same_or_inverted_cond(func, cond, ValueId::new(sops[0]))
                    {
                        let eff_bool = if same_pol { known_bool } else { !known_bool };
                        let chosen = if eff_bool {
                            ValueId::new(sops[1])
                        } else {
                            ValueId::new(sops[2])
                        };
                        if chosen != inc_v {
                            let buf = updated.get_or_insert_with(|| pops.to_vec());
                            buf[pair_idx * 2 + 1] = chosen.raw();
                        }
                    }
                }
                if let Some(new_ops) = updated {
                    phi_updates.push((iid, new_ops));
                }
            }
            for (iid, new_ops) in phi_updates {
                let (ops_start, ops_len) = func.push_operands(&new_ops);
                func.insts[iid.index()].ops_start = ops_start;
                func.insts[iid.index()].ops_len = ops_len;
                edge_phi_changed = true;
            }
        }
    }
    if edge_phi_changed {
        shared_val_uses.invalidate();
    }
    if facts.is_empty() {
        return edge_phi_changed;
    }

    // Extract known-constant equality facts (`icmp.eq(x, const_v)` on `then_bb`, or
    // `icmp.ne(x, const_v)` on `else_bb`) BEFORE filtering `facts` to multi-use `cond`s,
    // because the branch condition itself is often single-use while `x` has dominated uses
    // (e.g., `Skip::next` merging `phi [else_path: x, then_path: 0]` -> `0`).
    let mut eq_facts: Vec<(BlockId, InstId, ValueId, ValueId, BlockId)> = Vec::new();
    for &(src_bb, src_term, cond, target_bb, known_bool) in &facts {
        let Some(cmeta) = func.value_meta(cond) else {
            continue;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            continue;
        }
        let Some(pred) = ICmpPred::from_u16(cinst.aux) else {
            continue;
        };
        let holds_eq =
            (known_bool && pred == ICmpPred::Eq) || (!known_bool && pred == ICmpPred::Ne);
        if !holds_eq {
            continue;
        }
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            continue;
        }
        let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let lhs_const = func
            .value_meta(lhs)
            .is_some_and(|m| m.flags.contains(ValueFlags::CONST));
        let rhs_const = func
            .value_meta(rhs)
            .is_some_and(|m| m.flags.contains(ValueFlags::CONST));
        let (var_v, const_v) = if !lhs_const && rhs_const {
            (lhs, rhs)
        } else if lhs_const && !rhs_const {
            (rhs, lhs)
        } else {
            continue;
        };
        // Avoid replacing with undef/poison or non-scalar constants.
        if let Some(km) = func.value_meta(const_v)
            && !km.flags.contains(ValueFlags::IS_PARAM)
            && matches!(
                func.insts[km.def as usize].op,
                Opcode::ConstInt | Opcode::ConstZero
            )
        {
            eq_facts.push((src_bb, src_term, var_v, const_v, target_bb));
        }
    }

    // Also extract dominated-use facts for `Select` instructions in `src_bb` driven by
    // `cond` (or its negation / inverted `ICmp`, e.g. `Enumerate::next` producing
    // `j_next = select(is_null, j, j + 1)` and `j_body = select(is_null, 0, j)` right
    // before `br is_null, exit, body`): along `target_bb` every dominated use (and loop
    // backedge Phi incoming dominated by `target_bb`) resolves to the proven arm.
    let mut dom_select_facts: Vec<(BlockId, ValueId, ValueId, BlockId)> = Vec::new();
    for &(src_bb, _src_term, cond, target_bb, known_bool) in &facts {
        for iid in func.block_insts(src_bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Select || !inst.result.is_valid() {
                continue;
            }
            let sops = func.inst_raw_operands(&inst);
            if sops.len() < 3 {
                continue;
            }
            if let Some(same_pol) =
                match_same_or_inverted_cond(func, cond, ValueId::new(sops[0]))
            {
                let eff_bool = if same_pol { known_bool } else { !known_bool };
                let chosen = if eff_bool {
                    ValueId::new(sops[1])
                } else {
                    ValueId::new(sops[2])
                };
                if chosen != inst.result {
                    dom_select_facts.push((src_bb, inst.result, chosen, target_bb));
                }
            }
        }
    }

    if !shared_val_uses.is_valid()
        && eq_facts.is_empty()
        && dom_select_facts.is_empty()
        && !has_duplicate_branch_cond_use(func, &facts)
    {
        return edge_phi_changed;
    }
    let uses = shared_val_uses.get_or_build(func);
    facts.retain(|&(_, _, cond, _, _)| {
        cond.is_valid()
            && uses
                .get(cond.index())
                .is_some_and(|list| list.len() > 1)
    });
    eq_facts.retain(|&(_, _, var_v, _, _)| {
        var_v.is_valid()
            && uses
                .get(var_v.index())
                .is_some_and(|list| list.len() > 1)
    });
    dom_select_facts.retain(|&(_, sel_v, _, _)| {
        sel_v.is_valid()
            && uses
                .get(sel_v.index())
                .is_some_and(|list| !list.is_empty())
    });
    if facts.is_empty() && eq_facts.is_empty() && dom_select_facts.is_empty() {
        return edge_phi_changed;
    }

    // Clone only the candidate use lists so we can insert constants and rewrite uses cleanly.
    let fact_uses: Vec<Vec<(BlockId, InstId)>> = facts
        .iter()
        .map(|&(_, _, cond, _, _)| uses[cond.index()].clone())
        .collect();
    let eq_fact_uses: Vec<Vec<(BlockId, InstId)>> = eq_facts
        .iter()
        .map(|&(_, _, var_v, _, _)| uses[var_v.index()].clone())
        .collect();
    let dom_select_uses: Vec<Vec<(BlockId, InstId)>> = dom_select_facts
        .iter()
        .map(|&(_, sel_v, _, _)| uses[sel_v.index()].clone())
        .collect();

    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let mut target_const_cache: FxHashMap<(BlockId, bool), ValueId> = FxHashMap::default();
    let mut edge_const_cache: FxHashMap<(BlockId, bool), ValueId> = FxHashMap::default();
    let mut select_repls: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_selects: Vec<InstId> = Vec::new();
    let mut rewritten_selects: FxHashSet<InstId> = FxHashSet::default();
    let mut changed = edge_phi_changed;

    for ((src_bb, sel_v, chosen_v, target_bb), use_list) in
        dom_select_facts.into_iter().zip(dom_select_uses)
    {
        for (_, use_iid) in use_list {
            if use_iid.is_invalid() || use_iid.index() >= func.inst_links.len() {
                continue;
            }
            let use_bb = func.inst_links[use_iid.index()].block;
            if use_bb.is_invalid() {
                continue;
            }
            let uinst = func.insts[use_iid.index()];
            if uinst.op == Opcode::Phi {
                let mut new_ops = func.inst_raw_operands(&uinst).to_vec();
                let mut phi_changed = false;
                for pair in new_ops.as_chunks_mut::<2>().0 {
                    let pred_bb = BlockId::new(pair[0]);
                    if ValueId::new(pair[1]) != sel_v {
                        continue;
                    }
                    if (use_bb == target_bb && pred_bb == src_bb)
                        || dom.dominates(target_bb, pred_bb)
                    {
                        pair[1] = chosen_v.raw();
                        phi_changed = true;
                    }
                }
                if phi_changed {
                    let (ops_start, ops_len) = func.push_operands(&new_ops);
                    func.insts[use_iid.index()].ops_start = ops_start;
                    func.insts[use_iid.index()].ops_len = ops_len;
                    changed = true;
                }
                continue;
            }
            if dom.dominates(target_bb, use_bb)
                && crate::passes::util::replace_use_in_inst(func, use_iid, sel_v, chosen_v)
            {
                changed = true;
            }
        }
    }

    for ((src_bb, src_term, var_v, const_v, target_bb), use_list) in
        eq_facts.into_iter().zip(eq_fact_uses)
    {
        for (_, use_iid) in use_list {
            if use_iid == src_term
                || use_iid.is_invalid()
                || use_iid.index() >= func.inst_links.len()
            {
                continue;
            }
            let use_bb = func.inst_links[use_iid.index()].block;
            if use_bb.is_invalid() {
                continue;
            }
            let uinst = func.insts[use_iid.index()];
            if uinst.op == Opcode::Phi {
                let mut new_ops = func.inst_raw_operands(&uinst).to_vec();
                let mut phi_changed = false;
                for pair in new_ops.as_chunks_mut::<2>().0 {
                    let pred_bb = BlockId::new(pair[0]);
                    if ValueId::new(pair[1]) != var_v {
                        continue;
                    }
                    if (use_bb == target_bb && pred_bb == src_bb)
                        || dom.dominates(target_bb, pred_bb)
                    {
                        pair[1] = const_v.raw();
                        phi_changed = true;
                    }
                }
                if phi_changed {
                    let (ops_start, ops_len) = func.push_operands(&new_ops);
                    func.insts[use_iid.index()].ops_start = ops_start;
                    func.insts[use_iid.index()].ops_len = ops_len;
                    changed = true;
                }
                continue;
            }
            if dom.dominates(target_bb, use_bb)
                && crate::passes::util::replace_use_in_inst(func, use_iid, var_v, const_v)
            {
                changed = true;
            }
        }
    }

    let get_target_const = |func: &mut Function,
                            cache: &mut FxHashMap<(BlockId, bool), ValueId>,
                            target_bb: BlockId,
                            val: bool,
                            fallback_before: InstId|
     -> ValueId {
        if let Some(&cv) = cache.get(&(target_bb, val)) {
            return cv;
        }
        if let Some(insert_before) = crate::passes::util::first_non_phi_inst(func, target_bb) {
            let cv = insert_const_int_before(func, insert_before, TypeId::I1, u128::from(val));
            cache.insert((target_bb, val), cv);
            cv
        } else {
            insert_const_int_before(func, fallback_before, TypeId::I1, u128::from(val))
        }
    };

    for ((src_bb, src_term, cond, target_bb, known_bool), use_list) in
        facts.into_iter().zip(fact_uses)
    {
        for (_, use_iid) in use_list {
            if use_iid == src_term
                || use_iid.is_invalid()
                || use_iid.index() >= func.inst_links.len()
            {
                continue;
            }
            let use_bb = func.inst_links[use_iid.index()].block;
            if use_bb.is_invalid() {
                continue;
            }
            let uinst = func.insts[use_iid.index()];
            if uinst.op == Opcode::Phi {
                let mut new_ops = func.inst_raw_operands(&uinst).to_vec();
                let mut phi_changed = false;
                for pair in new_ops.as_chunks_mut::<2>().0 {
                    let pred_bb = BlockId::new(pair[0]);
                    if ValueId::new(pair[1]) != cond {
                        continue;
                    }
                    let cval = if use_bb == target_bb && pred_bb == src_bb {
                        if let Some(&cv) = edge_const_cache.get(&(src_bb, known_bool)) {
                            cv
                        } else {
                            let cv = insert_const_int_before(
                                func,
                                src_term,
                                TypeId::I1,
                                u128::from(known_bool),
                            );
                            edge_const_cache.insert((src_bb, known_bool), cv);
                            cv
                        }
                    } else if dom.dominates(target_bb, pred_bb) {
                        let pred_last = func.blocks[pred_bb.index()].last_inst;
                        get_target_const(
                            func,
                            &mut target_const_cache,
                            target_bb,
                            known_bool,
                            pred_last,
                        )
                    } else {
                        continue;
                    };
                    pair[1] = cval.raw();
                    phi_changed = true;
                }
                if phi_changed {
                    let (ops_start, ops_len) = func.push_operands(&new_ops);
                    func.insts[use_iid.index()].ops_start = ops_start;
                    func.insts[use_iid.index()].ops_len = ops_len;
                    changed = true;
                }
                continue;
            }

            if !dom.dominates(target_bb, use_bb) {
                continue;
            }

            if uinst.op == Opcode::Select && uinst.result.is_valid() {
                if rewritten_selects.contains(&use_iid) {
                    continue;
                }
                let sops = func.inst_raw_operands(&uinst);
                if sops.len() >= 3 && ValueId::new(sops[0]) == cond {
                    let chosen = if known_bool {
                        ValueId::new(sops[1])
                    } else {
                        ValueId::new(sops[2])
                    };
                    let rep = if chosen == cond {
                        get_target_const(
                            func,
                            &mut target_const_cache,
                            target_bb,
                            known_bool,
                            use_iid,
                        )
                    } else {
                        chosen
                    };
                    select_repls.insert(uinst.result, rep);
                    rewritten_selects.insert(use_iid);
                    dead_selects.push(use_iid);
                    changed = true;
                    continue;
                }
            }

            let cval = get_target_const(
                func,
                &mut target_const_cache,
                target_bb,
                known_bool,
                use_iid,
            );
            if crate::passes::util::replace_use_in_inst(func, use_iid, cond, cval) {
                changed = true;
            }
        }
    }

    if !dead_selects.is_empty() {
        batch_replace_uses(func, &select_repls);
        batch_unlink_insts_clean(func, &dead_selects);
    }
    changed
}

/// Fully threads a 2-predecessor pure `Phi` + `Trunc`/`ICmp` + `Branch` merge block `M`
/// (such as inlined `Option::Some`/`None` tag merges from `VecDeque::pop_front`) when one
/// predecessor resolves strictly to `t_bb`, the other resolves strictly to `f_bb`, and `M` is
/// the sole predecessor of both `t_bb` and `f_bb`. Rewrites every externally used `Phi` in `M`
/// directly to its arm-specific incoming value and orphans `M`.
fn thread_full_phi_merge_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    // Cheap syntactic pre-check: collect non-entry blocks that start with a Phi,
    // end in a non-trivial Branch, and contain only pure merge instructions.
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let first = func.blocks[mi].first_inst;
        if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() {
            continue;
        }
        let m_term = func.insts[m_last.index()];
        if m_term.op != Opcode::Branch {
            continue;
        }
        let m_ops = func.inst_raw_operands(&m_term);
        if m_ops.len() < 3 {
            continue;
        }
        let m = BlockId::from_usize(mi);
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);
        if t_bb == f_bb
            || t_bb == m
            || f_bb == m
            || t_bb == BlockId::new(0)
            || f_bb == BlockId::new(0)
            || t_bb.index() >= num_blocks
            || f_bb.index() >= num_blocks
        {
            continue;
        }
        let mut pure_ok = true;
        let mut cur = first;
        while cur.is_valid() && cur != m_last {
            let op = func.insts[cur.index()].op;
            if op.is_eh_pad()
                || !matches!(
                    op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::LShr
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                )
            {
                pure_ok = false;
                break;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if pure_ok {
            candidate_merges.push(m);
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut orphaned = vec![false; num_blocks];
    let mut changed = false;

    for &m in &candidate_merges {
        let mi = m.index();
        if !cfg.is_reachable(m) || touched[mi] || orphaned[mi] {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() < 2
            || preds.len() > 8
            || preds.contains(&m)
            || preds.iter().any(|&p| touched[p.index()] || orphaned[p.index()])
        {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        let cond = ValueId::new(m_ops[0]);
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);
        if touched[t_bb.index()]
            || touched[f_bb.index()]
            || orphaned[t_bb.index()]
            || orphaned[f_bb.index()]
            || block_has_eh_pad(func, t_bb)
            || block_has_eh_pad(func, f_bb)
        {
            continue;
        }
        if cfg.preds(t_bb) != [m] || cfg.preds(f_bb) != [m] {
            continue;
        }
        if func.block_insts(t_bb).any(|id| func.insts[id.index()].op == Opcode::Phi)
            || func.block_insts(f_bb).any(|id| func.insts[id.index()].op == Opcode::Phi)
        {
            continue;
        }

        let m_insts: Vec<InstId> = func.block_insts(m).collect();

        // Check every predecessor has a single clean edge into `m` and resolves to `t_bb` or `f_bb`.
        #[derive(Copy, Clone)]
        enum EdgeKind {
            Jump,
            BrTrue,
            BrFalse,
        }
        let classify_pred = |pred: BlockId| -> Option<(EdgeKind, BlockId)> {
            if !cfg.is_reachable(pred) {
                return None;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                return None;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);
            let kind = match p_term.op {
                Opcode::Jump if p_ops.first() == Some(&m.raw()) => EdgeKind::Jump,
                Opcode::Branch if p_ops.len() >= 3 => {
                    let pt = BlockId::new(p_ops[1]);
                    let pf = BlockId::new(p_ops[2]);
                    if pt == m && pf != m {
                        EdgeKind::BrTrue
                    } else if pf == m && pt != m {
                        EdgeKind::BrFalse
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            if !m_body_trap_free_along_pred(func, m, pred) {
                return None;
            }
            let target = determine_threaded_target(func, m, cond, t_bb, f_bb, pred, &p_term)?;
            Some((kind, target))
        };

        let mut t_edges: Vec<(BlockId, EdgeKind)> = Vec::new();
        let mut f_edges: Vec<(BlockId, EdgeKind)> = Vec::new();
        let mut all_classified = true;
        for &pred in preds {
            let Some((kind, tgt)) = classify_pred(pred) else {
                all_classified = false;
                break;
            };
            if tgt == t_bb {
                t_edges.push((pred, kind));
            } else if tgt == f_bb {
                f_edges.push((pred, kind));
            } else {
                all_classified = false;
                break;
            }
        }
        if !all_classified || t_edges.is_empty() || f_edges.is_empty() {
            continue;
        }

        // Ensure every non-Phi value defined in `m` has NO uses outside `m`, and every Phi
        // defined in `m` has every external use strictly dominated by `t_bb` or `f_bb` with
        // arm incoming values that dominate their corresponding threaded predecessors!
        struct ThreadedPhi {
            orig: ValueId,
            ty: wz_ir::TypeId,
            t_incomings: Vec<(BlockId, ValueId)>,
            f_incomings: Vec<(BlockId, ValueId)>,
            used_in_t: bool,
            used_in_f: bool,
        }
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        let mut phi_list: Vec<ThreadedPhi> = Vec::new();
        let mut non_phi_defs: Vec<ValueId> = Vec::new();
        let mut defs_ok = true;
        for &iid in &m_insts[..m_insts.len() - 1] {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::Phi {
                let Some(ty) = func.value_type(inst.result) else {
                    defs_ok = false;
                    break;
                };
                let mut inc_map: rustc_hash::FxHashMap<BlockId, ValueId> =
                    rustc_hash::FxHashMap::default();
                func.for_each_phi_incoming(&inst, |p, v| {
                    inc_map.entry(p).or_insert(v);
                });
                let def_in_m = |val: ValueId| {
                    func.value_meta(val).is_some_and(|meta| {
                        !meta.flags.contains(ValueFlags::IS_PARAM)
                            && func
                                .inst_links
                                .get(meta.def as usize)
                                .is_some_and(|l| l.block == m)
                    })
                };
                let mut t_incomings = Vec::with_capacity(t_edges.len());
                let mut f_incomings = Vec::with_capacity(f_edges.len());
                for &(p, _) in &t_edges {
                    let Some(&v) = inc_map.get(&p) else {
                        defs_ok = false;
                        break;
                    };
                    if def_in_m(v) || !value_dominates_pred_end(func, dom, v, p) {
                        defs_ok = false;
                        break;
                    }
                    t_incomings.push((p, v));
                }
                if !defs_ok {
                    break;
                }
                for &(p, _) in &f_edges {
                    let Some(&v) = inc_map.get(&p) else {
                        defs_ok = false;
                        break;
                    };
                    if def_in_m(v) || !value_dominates_pred_end(func, dom, v, p) {
                        defs_ok = false;
                        break;
                    }
                    f_incomings.push((p, v));
                }
                if !defs_ok {
                    break;
                }
                phi_list.push(ThreadedPhi {
                    orig: inst.result,
                    ty,
                    t_incomings,
                    f_incomings,
                    used_in_t: false,
                    used_in_f: false,
                });
            } else {
                non_phi_defs.push(inst.result);
            }
        }
        if !defs_ok {
            continue;
        }

        // Validate every external use via the sparse ValUses map before mutating.
        let val_uses = shared_val_uses.get_or_build(func);
        let mut all_uses_ok = true;
        'check_nonphi: for &v in &non_phi_defs {
            if let Some(uses) = val_uses.get(v.index()) {
                for &(ubb, iid) in uses {
                    if ubb == m
                        || orphaned[ubb.index()]
                        || !cfg.is_reachable(ubb)
                        || func.inst_links[iid.index()].block != ubb
                    {
                        continue;
                    }
                    all_uses_ok = false;
                    break 'check_nonphi;
                }
            }
        }
        if all_uses_ok {
            'check_phi: for tp in &mut phi_list {
                let v = tp.orig;
                let Some(uses) = val_uses.get(v.index()) else {
                    continue;
                };
                for &(ubb, iid) in uses {
                    if ubb == m
                        || orphaned[ubb.index()]
                        || !cfg.is_reachable(ubb)
                        || func.inst_links[iid.index()].block != ubb
                    {
                        continue;
                    }
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::Phi {
                        func.for_each_phi_incoming(&inst, |inc_bb, inc_v| {
                            if !all_uses_ok || inc_v != v {
                                return;
                            }
                            if dom.dominates(t_bb, inc_bb) {
                                tp.used_in_t = true;
                            } else if dom.dominates(f_bb, inc_bb) {
                                tp.used_in_f = true;
                            } else {
                                all_uses_ok = false;
                            }
                        });
                    } else if dom.dominates(t_bb, ubb) {
                        tp.used_in_t = true;
                    } else if dom.dominates(f_bb, ubb) {
                        tp.used_in_f = true;
                    } else {
                        all_uses_ok = false;
                    }
                    if !all_uses_ok {
                        break 'check_phi;
                    }
                }
            }
        }
        if !all_uses_ok {
            continue;
        }

        // Materialize arm-specific replacement values (single incoming directly, or a fresh
        // Phi at the top of `t_bb` / `f_bb` when multiple predecessors thread to that arm).
        let materialize_arm = |func: &mut Function,
                               val_uses: &mut ValUses,
                               arm_bb: BlockId,
                               ty: wz_ir::TypeId,
                               incomings: &[(BlockId, ValueId)]|
         -> ValueId {
            let first_v = incomings[0].1;
            if incomings.iter().all(|&(_, v)| v == first_v) {
                return first_v;
            }
            let mut words = Vec::with_capacity(incomings.len() * 2);
            for &(p, v) in incomings {
                words.push(p.raw());
                words.push(v.raw());
            }
            let next_iid = func.insts.len() as u32;
            let new_val = func.alloc_value(next_iid, ty, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&words);
            let anchor = func.blocks[arm_bb.index()].first_inst;
            let new_iid = func.insert_inst_before(
                anchor,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: new_val,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            func.values[new_val.index()].def = new_iid.raw();
            for &(_, v) in incomings {
                record_val_use(val_uses, v, arm_bb, new_iid);
            }
            new_val
        };

        let mut phi_lookup: rustc_hash::FxHashMap<ValueId, (Option<ValueId>, Option<ValueId>)> =
            rustc_hash::FxHashMap::default();
        for tp in &phi_list {
            let vt = if tp.used_in_t {
                Some(materialize_arm(func, val_uses, t_bb, tp.ty, &tp.t_incomings))
            } else {
                None
            };
            let vf = if tp.used_in_f {
                Some(materialize_arm(func, val_uses, f_bb, tp.ty, &tp.f_incomings))
            } else {
                None
            };
            if vt.is_some() || vf.is_some() {
                phi_lookup.insert(tp.orig, (vt, vf));
            }
        }

        // Apply rewrite: replace external uses of `m`'s Phis via sparse ValUses.
        if !phi_lookup.is_empty() {
            let mut seen_iids: FxHashSet<InstId> = FxHashSet::default();
            let mut target_iids: Vec<(BlockId, InstId)> = Vec::new();
            for &orig_v in phi_lookup.keys() {
                if let Some(uses) = val_uses.get(orig_v.index()) {
                    for &(ubb, iid) in uses {
                        if ubb != m
                            && !orphaned[ubb.index()]
                            && cfg.is_reachable(ubb)
                            && func.inst_links[iid.index()].block == ubb
                            && seen_iids.insert(iid)
                        {
                            target_iids.push((ubb, iid));
                        }
                    }
                }
            }
            for (ubb, iid) in target_iids {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let start = inst.ops_start as usize;
                    let len = inst.ops_len as usize;
                    let mut i = 0;
                    while i + 1 < len {
                        let inc_bb = BlockId::new(func.operand_pool[start + i]);
                        let inc_v = ValueId::new(func.operand_pool[start + i + 1]);
                        if let Some(&(vt, vf)) = phi_lookup.get(&inc_v) {
                            let repl = if dom.dominates(t_bb, inc_bb) {
                                vt.unwrap()
                            } else {
                                vf.unwrap()
                            };
                            func.operand_pool[start + i + 1] = repl.raw();
                            record_val_use(val_uses, repl, ubb, iid);
                        }
                        i += 2;
                    }
                } else {
                    let mut repl_map: Vec<(ValueId, ValueId)> = Vec::new();
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(&(vt, vf)) = phi_lookup.get(&v) {
                            let repl = if dom.dominates(t_bb, ubb) {
                                vt.unwrap()
                            } else {
                                vf.unwrap()
                            };
                            repl_map.push((v, repl));
                        }
                    });
                    for (old_v, new_v) in repl_map {
                        crate::passes::util::replace_use_in_inst(func, iid, old_v, new_v);
                        record_val_use(val_uses, new_v, ubb, iid);
                    }
                }
            }
        }

        // Redirect every `t_edges -> t_bb` and `f_edges -> f_bb`, orphaning `m`.
        for &(pred, kind) in &t_edges {
            let p_last = func.blocks[pred.index()].last_inst;
            let start = func.insts[p_last.index()].ops_start as usize;
            match kind {
                EdgeKind::Jump => func.operand_pool[start] = t_bb.raw(),
                EdgeKind::BrTrue => func.operand_pool[start + 1] = t_bb.raw(),
                EdgeKind::BrFalse => func.operand_pool[start + 2] = t_bb.raw(),
            }
            touched[pred.index()] = true;
        }
        for &(pred, kind) in &f_edges {
            let p_last = func.blocks[pred.index()].last_inst;
            let start = func.insts[p_last.index()].ops_start as usize;
            match kind {
                EdgeKind::Jump => func.operand_pool[start] = f_bb.raw(),
                EdgeKind::BrTrue => func.operand_pool[start + 1] = f_bb.raw(),
                EdgeKind::BrFalse => func.operand_pool[start + 2] = f_bb.raw(),
            }
            touched[pred.index()] = true;
        }
        touched[mi] = true;
        orphaned[mi] = true;
        touched[t_bb.index()] = true;
        touched[f_bb.index()] = true;
        changed = true;
    }
    changed
}

fn thread_null_check_diamond(
    func: &mut Function,
    ptr_bits: u8,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    // Cheap syntactic pre-check: skip CfgInfo/DomTree when no non-entry block starts with a
    // Phi and branches on `ICmp(Eq|Ne, PtrToInt(phi_in_m), 0)`.
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let first = func.blocks[mi].first_inst;
        if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() {
            continue;
        }
        let m_term = func.insts[m_last.index()];
        if m_term.op != Opcode::Branch {
            continue;
        }
        let mops = func.inst_raw_operands(&m_term);
        if mops.len() < 3 {
            continue;
        }
        let m = BlockId::from_usize(mi);
        let (mt, mf) = (BlockId::new(mops[1]), BlockId::new(mops[2]));
        if mt == mf || mt == m || mf == m || mt == BlockId::new(0) || mf == BlockId::new(0) {
            continue;
        }
        let Some((m_ptr, _)) = match_ptr_zero_test(func, ValueId::new(mops[0])) else {
            continue;
        };
        let Some(mp_meta) = func.value_meta(m_ptr) else {
            continue;
        };
        if !mp_meta.flags.contains(ValueFlags::IS_PARAM)
            && func.inst_links.get(mp_meta.def as usize).map(|l| l.block) == Some(m)
            && func.insts[mp_meta.def as usize].op == Opcode::Phi
        {
            candidate_merges.push(m);
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut orphaned = vec![false; num_blocks];
    let mut changed = false;

    for &m in &candidate_merges {
        let mi = m.index();
        if !cfg.is_reachable(m) || touched[mi] || orphaned[mi] || block_has_eh_pad(func, m) {
            continue;
        }
        let m_preds = cfg.preds(m);
        if m_preds.len() != 2 || m_preds[0] == m_preds[1] || m_preds[0] == m || m_preds[1] == m {
            continue;
        }
        let (pa, pb) = (m_preds[0], m_preds[1]);
        if touched[pa.index()]
            || touched[pb.index()]
            || orphaned[pa.index()]
            || orphaned[pb.index()]
            || cfg.preds(pa).len() != 1
            || cfg.preds(pb).len() != 1
            || cfg.preds(pa)[0] != cfg.preds(pb)[0]
        {
            continue;
        }
        let src = cfg.preds(pa)[0];
        if src == m
            || src == pa
            || src == pb
            || touched[src.index()]
            || orphaned[src.index()]
            || !cfg.is_reachable(src)
        {
            continue;
        }

        // `pa` and `pb` must end in `Jump(m)` with no Phis or EH pads.
        let arm_ok = |p: BlockId| -> bool {
            let last = func.blocks[p.index()].last_inst;
            if last.is_invalid() {
                return false;
            }
            let term = func.insts[last.index()];
            term.op == Opcode::Jump
                && func.inst_raw_operands(&term).first().copied() == Some(m.raw())
                && !func.block_insts(p).any(|iid| {
                    let op = func.insts[iid.index()].op;
                    op == Opcode::Phi || op.is_eh_pad()
                })
        };
        if !arm_ok(pa) || !arm_ok(pb) {
            continue;
        }

        // `m` must branch on `phi_ptr == 0` / `ptrtoint(phi_ptr) == 0` (or `!= 0`) to `{exit_null, exit_nonnull}`.
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() {
            continue;
        }
        let m_term = func.insts[m_last.index()];
        if m_term.op != Opcode::Branch {
            continue;
        }
        let mops = func.inst_raw_operands(&m_term);
        if mops.len() < 3 {
            continue;
        }
        let m_cond_val = ValueId::new(mops[0]);
        let Some((m_ptr, m_eq_zero)) = match_ptr_zero_test(func, m_cond_val) else {
            continue;
        };
        let (mt, mf) = (BlockId::new(mops[1]), BlockId::new(mops[2]));
        if mt == mf
            || mt == m
            || mf == m
            || mt == BlockId::new(0)
            || mf == BlockId::new(0)
            || touched[mt.index()]
            || touched[mf.index()]
            || orphaned[mt.index()]
            || orphaned[mf.index()]
            || block_has_eh_pad(func, mt)
            || block_has_eh_pad(func, mf)
        {
            continue;
        }
        let (exit_null, exit_nonnull) = if m_eq_zero { (mt, mf) } else { (mf, mt) };

        // Verify `m_ptr` is a `Phi` in `m` with one incoming `null` (`p_null`) and the other
        // incoming `nonnull_v` (`p_nonnull`).
        let Some(mp_meta) = func.value_meta(m_ptr) else {
            continue;
        };
        if mp_meta.flags.contains(ValueFlags::IS_PARAM)
            || func.inst_links.get(mp_meta.def as usize).map(|l| l.block) != Some(m)
        {
            continue;
        }
        let mp_inst = func.insts[mp_meta.def as usize];
        if mp_inst.op != Opcode::Phi {
            continue;
        }
        let mut va_opt = None;
        let mut vb_opt = None;
        func.for_each_phi_incoming(&mp_inst, |pred, val| {
            if pred == pa {
                va_opt = Some(val);
            } else if pred == pb {
                vb_opt = Some(val);
            }
        });
        let (Some(va), Some(vb)) = (va_opt, vb_opt) else {
            continue;
        };
        let (p_null, p_nonnull, nonnull_v) = if is_zero_ptr_const(func, va) && !is_zero_ptr_const(func, vb) {
            (pa, pb, vb)
        } else if is_zero_ptr_const(func, vb) && !is_zero_ptr_const(func, va) {
            (pb, pa, va)
        } else {
            continue;
        };

        // Confirm `nonnull_v` is provably non-null along `src -> p_nonnull -> m`:
        // either `src` branches directly on `nonnull_v == 0 / != 0`, OR `nonnull_v` is
        // structurally provably non-null (e.g. `NonNull` slice iterator pointer).
        let src_last = func.blocks[src.index()].last_inst;
        if src_last.is_invalid() {
            continue;
        }
        let src_term = func.insts[src_last.index()];
        if src_term.op != Opcode::Branch {
            continue;
        }
        let sops = func.inst_raw_operands(&src_term);
        if sops.len() < 3 {
            continue;
        }
        let (st, sf) = (BlockId::new(sops[1]), BlockId::new(sops[2]));
        if !((st == pa && sf == pb) || (st == pb && sf == pa)) {
            continue;
        }
        let src_proves_nonnull = match_ptr_zero_test(func, ValueId::new(sops[0]))
            .is_some_and(|(src_ptr, src_eq_zero)| {
                let (sp_null, sp_nonnull) = if src_eq_zero { (st, sf) } else { (sf, st) };
                sp_null == p_null && sp_nonnull == p_nonnull && src_ptr == nonnull_v
            });
        if !src_proves_nonnull && !is_provably_nonnull_ptr(func, cfg, nonnull_v, ptr_bits) {
            continue;
        }

        let null_preds = cfg.preds(exit_null);
        let nonnull_preds = cfg.preds(exit_nonnull);
        if null_preds.contains(&p_null) || nonnull_preds.contains(&p_nonnull) {
            continue;
        }
        let exclusive_null = null_preds == [m];
        let exclusive_nonnull = nonnull_preds == [m];

        let m_insts: Vec<InstId> = func.block_insts(m).collect();

        // Every non-Phi, non-terminator inst in `m` must be pure test glue (`PtrToInt`, `ICmp`,
        // `Not`, `ConstInt`, `ConstZero`), a `Select` driven by `m_cond_val` (or its `Not`) — as
        // emitted by `Enumerate::next` right before the loop's null check — or a pure `Add`/`Sub`
        // feeding only such `Select`s.
        let mut m_phis: Vec<(InstId, ValueId)> = Vec::new();
        let mut m_selects: Vec<(InstId, ValueId, ValueId, ValueId)> = Vec::new(); // (iid, res, val_when_null, val_when_nonnull)
        let mut m_aux_ops: FxHashMap<ValueId, InstId> = FxHashMap::default();
        let mut m_nonphi_vals: Vec<ValueId> = Vec::new();
        let mut body_ok = true;
        for &iid in &m_insts[..m_insts.len() - 1] {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                m_phis.push((iid, inst.result));
            } else if matches!(
                inst.op,
                Opcode::PtrToInt | Opcode::ICmp | Opcode::Not | Opcode::ConstInt | Opcode::ConstZero
            ) {
                if inst.result.is_valid() {
                    m_nonphi_vals.push(inst.result);
                }
            } else if inst.op == Opcode::Select && inst.result.is_valid() {
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    body_ok = false;
                    break;
                }
                let sc = ValueId::new(sops[0]);
                let tv = ValueId::new(sops[1]);
                let fv = ValueId::new(sops[2]);
                let sel_eq_zero = if sc == m_cond_val {
                    Some(m_eq_zero)
                } else if let Some((sp, seq)) = match_ptr_zero_test(func, sc)
                    && sp == m_ptr
                {
                    Some(seq)
                } else {
                    None
                };
                let Some(sel_eq_zero) = sel_eq_zero else {
                    body_ok = false;
                    break;
                };
                let (v_null, v_nonnull) = if sel_eq_zero { (tv, fv) } else { (fv, tv) };
                m_selects.push((iid, inst.result, v_null, v_nonnull));
            } else if matches!(inst.op, Opcode::Add | Opcode::Sub) && inst.result.is_valid() {
                m_aux_ops.insert(inst.result, iid);
                m_nonphi_vals.push(inst.result);
            } else {
                body_ok = false;
                break;
            }
        }
        if !body_ok {
            continue;
        }
        // Any `Add`/`Sub` in `m` must only use operands defined outside `m` or `m_phis` (so it can
        // be cloned cleanly into `p_nonnull`/`p_null` without chain dependencies).
        let m_phi_set: FxHashSet<ValueId> = m_phis.iter().map(|&(_, r)| r).collect();
        for &aux_iid in m_aux_ops.values() {
            let ainst = func.insts[aux_iid.index()];
            let mut ops_ok = true;
            for_each_inst_value_use(func, &ainst, |u| {
                if !m_phi_set.contains(&u)
                    && let Some(um) = func.value_meta(u)
                    && !um.flags.contains(ValueFlags::IS_PARAM)
                    && func.inst_links.get(um.def as usize).map(|l| l.block) == Some(m)
                {
                    ops_ok = false;
                }
            });
            if !ops_ok {
                body_ok = false;
                break;
            }
        }
        if !body_ok {
            continue;
        }

        // Check every external use of `m`'s values via sparse ValUses + FxHashMap:
        // - non-Phi, non-Select values must have NO uses outside `m`
        // - each Phi and each Select must have all external uses dominated exclusively by
        //   `exit_nonnull` OR exclusively by `exit_null` (or zero external uses).
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        let val_uses = shared_val_uses.get_or_build(func);
        let phi_index: FxHashMap<ValueId, usize> = m_phis
            .iter()
            .enumerate()
            .map(|(idx, &(_, r))| (r, idx))
            .collect();
        let mut phi_side: Vec<Option<bool>> = vec![None; m_phis.len()];
        let mut sel_side: Vec<Option<bool>> = vec![None; m_selects.len()];
        let mut uses_ok = true;
        'nc_nonphi: for &nv in &m_nonphi_vals {
            if let Some(uses) = val_uses.get(nv.index()) {
                for &(bb, iid) in uses {
                    if bb == m
                        || orphaned[bb.index()]
                        || !cfg.is_reachable(bb)
                        || func.inst_links[iid.index()].block != bb
                    {
                        continue;
                    }
                    uses_ok = false;
                    break 'nc_nonphi;
                }
            }
        }
        let classify_val_uses = |val: ValueId, side_slot: &mut Option<bool>| -> bool {
            let Some(uses) = val_uses.get(val.index()) else {
                return true;
            };
            for &(bb, iid) in uses {
                if bb == m
                    || orphaned[bb.index()]
                    || !cfg.is_reachable(bb)
                    || func.inst_links[iid.index()].block != bb
                {
                    continue;
                }
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let mut ok = true;
                    func.for_each_phi_incoming(&inst, |pred, iv| {
                        if !ok || iv != val {
                            return;
                        }
                        let side = if bb == exit_nonnull && pred == m {
                            Some(true)
                        } else if bb == exit_null && pred == m {
                            Some(false)
                        } else if exclusive_nonnull && dom.dominates(exit_nonnull, pred) {
                            Some(true)
                        } else if exclusive_null && dom.dominates(exit_null, pred) {
                            Some(false)
                        } else {
                            None
                        };
                        match (*side_slot, side) {
                            (_, None) => ok = false,
                            (None, Some(s)) => *side_slot = Some(s),
                            (Some(prev), Some(s)) if prev == s => {}
                            (Some(_), Some(_)) => ok = false,
                        }
                    });
                    if !ok {
                        return false;
                    }
                } else {
                    let side = if exclusive_nonnull && dom.dominates(exit_nonnull, bb) {
                        Some(true)
                    } else if exclusive_null && dom.dominates(exit_null, bb) {
                        Some(false)
                    } else {
                        None
                    };
                    match (*side_slot, side) {
                        (_, None) => return false,
                        (None, Some(s)) => *side_slot = Some(s),
                        (Some(prev), Some(s)) if prev == s => {}
                        (Some(_), Some(_)) => return false,
                    }
                }
            }
            true
        };
        if uses_ok {
            for &(_, phi_res) in &m_phis {
                if let Some(&idx) = phi_index.get(&phi_res)
                    && !classify_val_uses(phi_res, &mut phi_side[idx])
                {
                    uses_ok = false;
                    break;
                }
            }
        }
        if uses_ok {
            for (sidx, &(_, sel_res, v_null, v_nonnull)) in m_selects.iter().enumerate() {
                if !classify_val_uses(sel_res, &mut sel_side[sidx]) {
                    uses_ok = false;
                    break;
                }
                if let Some(is_nonnull) = sel_side[sidx] {
                    let arm = if is_nonnull { v_nonnull } else { v_null };
                    // Arm must be defined outside `m`, or an `m_phi`, or an `m_aux_ops` entry.
                    if !m_phi_set.contains(&arm)
                        && !m_aux_ops.contains_key(&arm)
                        && let Some(am) = func.value_meta(arm)
                        && !am.flags.contains(ValueFlags::IS_PARAM)
                        && func.inst_links.get(am.def as usize).map(|l| l.block) == Some(m)
                    {
                        uses_ok = false;
                        break;
                    }
                }
            }
        }
        if !uses_ok {
            continue;
        }

        // Helper to resolve an `m` PHI to its incoming value from `want_pred`.
        let resolve_m_phi = |func: &Function, v: ValueId, want_pred: BlockId| -> ValueId {
            if let Some(&idx) = phi_index.get(&v) {
                let pinst = func.insts[m_phis[idx].0.index()];
                let mut rep = v;
                func.for_each_phi_incoming(&pinst, |p, iv| {
                    if p == want_pred {
                        rep = iv;
                    }
                });
                rep
            } else {
                v
            }
        };

        // Apply the thread: replace `m`'s Phis and Selects with their arm-specific values
        // (cloning any `m_aux_ops` into `p_nonnull`/`p_null` before its Jump), redirect
        // `p_null -> exit_null` and `p_nonnull -> exit_nonnull`, and rename Phi preds.
        let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
        for (idx, &(_, phi_res)) in m_phis.iter().enumerate() {
            if let Some(is_nonnull) = phi_side[idx] {
                let want_pred = if is_nonnull { p_nonnull } else { p_null };
                let rep = resolve_m_phi(func, phi_res, want_pred);
                if rep != phi_res {
                    replacements.push((phi_res, rep));
                }
            }
        }
        let mut cloned_aux: FxHashMap<(ValueId, BlockId), ValueId> = FxHashMap::default();
        for (sidx, &(_, sel_res, v_null, v_nonnull)) in m_selects.iter().enumerate() {
            if let Some(is_nonnull) = sel_side[sidx] {
                let want_pred = if is_nonnull { p_nonnull } else { p_null };
                let arm = if is_nonnull { v_nonnull } else { v_null };
                let rep = if let Some(&aux_iid) = m_aux_ops.get(&arm) {
                    if let Some(&existing) = cloned_aux.get(&(arm, want_pred)) {
                        existing
                    } else {
                        let ainst = func.insts[aux_iid.index()];
                        let aops = func.inst_raw_operands(&ainst);
                        let new_ops: Vec<u32> = aops
                            .iter()
                            .map(|&raw| resolve_m_phi(func, ValueId::new(raw), want_pred).raw())
                            .collect();
                        let ty = func.value_type(arm).unwrap_or(TypeId::I64);
                        let new_id = func.insts.len() as u32;
                        let new_val = func.alloc_value(new_id, ty, ValueFlags::NONE);
                        let (ops_start, ops_len) = func.push_operands(&new_ops);
                        let term_iid = func.blocks[want_pred.index()].last_inst;
                        let inserted = func.insert_inst_before(
                            term_iid,
                            Inst {
                                op: ainst.op,
                                flags: ainst.flags,
                                result: new_val,
                                ops_start,
                                ops_len,
                                aux: ainst.aux,
                            },
                        );
                        for &raw in &new_ops {
                            record_val_use(val_uses, ValueId::new(raw), want_pred, inserted);
                        }
                        cloned_aux.insert((arm, want_pred), new_val);
                        new_val
                    }
                } else {
                    resolve_m_phi(func, arm, want_pred)
                };
                replacements.push((sel_res, rep));
            }
        }
        for (old_v, new_v) in replacements {
            let uses_copy: Vec<(BlockId, InstId)> = val_uses
                .get(old_v.index())
                .cloned()
                .unwrap_or_default();
            let mut seen_iids: FxHashSet<InstId> = FxHashSet::default();
            for (ubb, use_iid) in uses_copy {
                if ubb == m
                    || orphaned[ubb.index()]
                    || !cfg.is_reachable(ubb)
                    || func.inst_links[use_iid.index()].block != ubb
                    || !seen_iids.insert(use_iid)
                {
                    continue;
                }
                crate::passes::util::replace_use_in_inst(func, use_iid, old_v, new_v);
                record_val_use(val_uses, new_v, ubb, use_iid);
            }
        }

        let pn_last = func.blocks[p_null.index()].last_inst;
        let pn_start = func.insts[pn_last.index()].ops_start as usize;
        func.operand_pool[pn_start] = exit_null.raw();

        let pnn_last = func.blocks[p_nonnull.index()].last_inst;
        let pnn_start = func.insts[pnn_last.index()].ops_start as usize;
        func.operand_pool[pnn_start] = exit_nonnull.raw();

        rename_phi_pred(func, exit_null, m, p_null);
        rename_phi_pred(func, exit_nonnull, m, p_nonnull);

        touched[mi] = true;
        orphaned[mi] = true;
        touched[src.index()] = true;
        touched[p_null.index()] = true;
        touched[p_nonnull.index()] = true;
        touched[exit_null.index()] = true;
        touched[exit_nonnull.index()] = true;
        changed = true;
    }

    changed
}

fn is_zero_ptr_const(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    func.insts
        .get(meta.def as usize)
        .is_some_and(|i| i.op == Opcode::ConstZero)
}

fn is_provably_nonnull_ptr(func: &Function, cfg: &CfgInfo, v: ValueId, ptr_bits: u8) -> bool {
    let mut in_stack = FxHashSet::default();
    let mut proven = FxHashSet::default();
    let mut budget = 64usize;
    let mut hit_cycle = false;
    is_provably_nonnull_ptr_rec(
        func,
        cfg,
        v,
        ptr_bits,
        0,
        &mut in_stack,
        &mut proven,
        &mut budget,
        &mut hit_cycle,
    )
}

/// Returns `true` if unsigned integer `val` is provably `<= limit` at `at_bb`, using
/// constants, `value_ranges`, `And` masks, and single-predecessor dominating unsigned
/// range guards (e.g. Rust slice bounds checks `len <= 256` and `start < len`).
fn is_bounded_u64_at(
    func: &Function,
    cfg: &CfgInfo,
    val: ValueId,
    at_bb: BlockId,
    limit: u128,
    depth: u32,
) -> bool {
    if depth > 6 {
        return false;
    }
    if const_int_of(func, val).is_some_and(|(c, _)| c <= limit) {
        return true;
    }
    if func
        .value_ranges
        .iter()
        .any(|&(rv, r)| rv == val && r.hi <= limit)
    {
        return true;
    }
    let def_bb = func
        .value_meta(val)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
        .and_then(|m| {
            let bb = func.inst_links.get(m.def as usize)?.block;
            bb.is_valid().then_some((m.def as usize, bb))
        });
    if let Some((def_idx, val_bb)) = def_bb
        && let Some(inst) = func.insts.get(def_idx)
    {
        match inst.op {
            Opcode::And => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 2 {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if is_bounded_u64_at(func, cfg, a, val_bb, limit, depth + 1)
                        || is_bounded_u64_at(func, cfg, b, val_bb, limit, depth + 1)
                    {
                        return true;
                    }
                }
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 3 {
                    let cond = ValueId::new(ops[0]);
                    let tv = ValueId::new(ops[1]);
                    let fv = ValueId::new(ops[2]);
                    if is_bounded_u64_at(func, cfg, tv, val_bb, limit, depth + 1)
                        && is_bounded_u64_at(func, cfg, fv, val_bb, limit, depth + 1)
                    {
                        return true;
                    }
                    // Recognize unsigned `min(x, C)` (`Select(x >u C, C, x)` / `Select(x <u C, x, C)`).
                    if let Some(cm) = func.value_meta(cond)
                        && !cm.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(ci) = func.insts.get(cm.def as usize)
                        && ci.op == Opcode::ICmp
                        && let Some(cp) = ICmpPred::from_u16(ci.aux)
                    {
                        let cops = func.inst_raw_operands(ci);
                        if cops.len() >= 2 {
                            let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                            let min_const = match cp {
                                ICmpPred::Ugt | ICmpPred::Uge if cl == fv && cr == tv => {
                                    const_int_of(func, tv).map(|(c, _)| c)
                                }
                                ICmpPred::Ult | ICmpPred::Ule if cl == tv && cr == fv => {
                                    const_int_of(func, fv).map(|(c, _)| c)
                                }
                                _ => None,
                            };
                            if min_const.is_some_and(|c| c <= limit) {
                                return true;
                            }
                            // Also match `Select(ICmp(Ugt|Uge, x, C_const), C_const2, x)` when C_const == C_const2.
                            if let (Some((cc, _)), Some((tc, _))) =
                                (const_int_of(func, cr), const_int_of(func, tv))
                                && matches!(cp, ICmpPred::Ugt | ICmpPred::Uge)
                                && cl == fv
                                && cc == tc
                                && tc <= limit
                            {
                                return true;
                            }
                            if let (Some((cc, _)), Some((fc, _))) =
                                (const_int_of(func, cr), const_int_of(func, fv))
                                && matches!(cp, ICmpPred::Ult | ICmpPred::Ule)
                                && cl == tv
                                && cc == fc
                                && fc <= limit
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Walk up single-predecessor edges from `at_bb` (and from `val`'s defining block,
    // which dominates `at_bb`), checking dominating `Branch(ICmp(Ult|Ule|Ugt|Uge, val, bound))`.
    let start_blocks = match def_bb {
        Some((_, vb)) if vb != at_bb => [Some(at_bb), Some(vb)],
        _ => [Some(at_bb), None],
    };
    for start in start_blocks.into_iter().flatten() {
        let mut cur = start;
        for _ in 0..8 {
            if cur == BlockId::new(0) {
                break;
            }
            let preds = cfg.preds(cur);
            if preds.len() != 1 {
                break;
            }
            let pred = preds[0];
            if pred == cur {
                break;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_valid() {
                let p_term = func.insts[p_last.index()];
                if p_term.op == Opcode::Branch {
                    let pops = func.inst_raw_operands(&p_term);
                    if pops.len() >= 3 {
                        let cond_v = ValueId::new(pops[0]);
                        let pt = BlockId::new(pops[1]);
                        let pf = BlockId::new(pops[2]);
                        let taken_true = if pt == cur && pf != cur {
                            Some(true)
                        } else if pf == cur && pt != cur {
                            Some(false)
                        } else {
                            None
                        };
                        if let Some(is_true) = taken_true
                            && let Some(cm) = func.value_meta(cond_v)
                            && !cm.flags.contains(ValueFlags::IS_PARAM)
                            && let Some(ci) = func.insts.get(cm.def as usize)
                            && ci.op == Opcode::ICmp
                            && let Some(cpred) = ICmpPred::from_u16(ci.aux)
                        {
                            let cops = func.inst_raw_operands(ci);
                            if cops.len() >= 2 {
                                let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                                let bound = match (cpred, is_true) {
                                    (ICmpPred::Ult | ICmpPred::Ule, true)
                                    | (ICmpPred::Uge | ICmpPred::Ugt, false)
                                        if cl == val =>
                                    {
                                        Some(cr)
                                    }
                                    (ICmpPred::Ugt | ICmpPred::Uge, true)
                                    | (ICmpPred::Ule | ICmpPred::Ult, false)
                                        if cr == val =>
                                    {
                                        Some(cl)
                                    }
                                    _ => None,
                                };
                                if let Some(b) = bound
                                    && is_bounded_u64_at(func, cfg, b, pred, limit, depth + 1)
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            cur = pred;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn is_provably_nonnull_int_rec(
    func: &Function,
    cfg: &CfgInfo,
    v: ValueId,
    ptr_bits: u8,
    depth: u32,
    in_stack: &mut FxHashSet<ValueId>,
    proven: &mut FxHashSet<ValueId>,
    budget: &mut usize,
    hit_cycle: &mut bool,
) -> bool {
    if proven.contains(&v) {
        return true;
    }
    if *budget == 0 || depth > 12 || !in_stack.insert(v) {
        return false;
    }
    *budget -= 1;
    let mut my_cycle = false;
    let res = (|| {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(&inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        match inst.op {
            Opcode::PtrToInt => {
                // Truncating `PtrToInt` (e.g. PTR -> i8/i32 on 64-bit) can map a non-null
                // aligned pointer to 0; require destination integer width >= pointer width.
                if meta.ty.int_bits().is_none_or(|b| b < ptr_bits) {
                    return false;
                }
                let ops = func.inst_raw_operands(&inst);
                ops.first().is_some_and(|&r| {
                    is_provably_nonnull_ptr_rec(
                        func,
                        cfg,
                        ValueId::new(r),
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    )
                })
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(&inst);
                ops.len() >= 3
                    && is_provably_nonnull_int_rec(
                        func,
                        cfg,
                        ValueId::new(ops[1]),
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    )
                    && is_provably_nonnull_int_rec(
                        func,
                        cfg,
                        ValueId::new(ops[2]),
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    )
            }
            Opcode::Phi => {
                let mut any_base = false;
                let mut all_ok = true;
                func.for_each_phi_incoming(&inst, |_, iv| {
                    if !all_ok {
                        return;
                    }
                    if iv == v || in_stack.contains(&iv) {
                        my_cycle = true;
                        return;
                    }
                    any_base = true;
                    if !is_provably_nonnull_int_rec(
                        func,
                        cfg,
                        iv,
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    ) {
                        all_ok = false;
                    }
                });
                any_base && all_ok
            }
            _ => false,
        }
    })();
    in_stack.remove(&v);
    if my_cycle {
        *hit_cycle = true;
    } else if res {
        proven.insert(v);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn is_provably_nonnull_ptr_rec(
    func: &Function,
    cfg: &CfgInfo,
    v: ValueId,
    ptr_bits: u8,
    depth: u32,
    in_stack: &mut FxHashSet<ValueId>,
    proven: &mut FxHashSet<ValueId>,
    budget: &mut usize,
    hit_cycle: &mut bool,
) -> bool {
    if proven.contains(&v) {
        return true;
    }
    if *budget == 0 || depth > 12 || !in_stack.insert(v) {
        return false;
    }
    *budget -= 1;
    let mut my_cycle = false;
    let res = (|| {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.ty != TypeId::PTR {
            return false;
        }
        if meta.flags.contains(ValueFlags::NON_NULL) {
            return true;
        }
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return func.sig.sret_index() == Some(meta.def as usize);
        }
        let Some(&inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        let inst_bb = func
            .inst_links
            .get(meta.def as usize)
            .map(|l| l.block)
            .unwrap_or(BlockId::INVALID);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::AddrOfGlobal => true,
            Opcode::Bitcast => {
                let ops = func.inst_raw_operands(&inst);
                ops.first().is_some_and(|&r| {
                    is_provably_nonnull_ptr_rec(
                        func,
                        cfg,
                        ValueId::new(r),
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    )
                })
            }
            Opcode::IntToPtr => {
                let ops = func.inst_raw_operands(&inst);
                ops.first().is_some_and(|&r| {
                    is_provably_nonnull_int_rec(
                        func,
                        cfg,
                        ValueId::new(r),
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    )
                })
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    return false;
                }
                let base = ValueId::new(ops[0]);
                let off = ValueId::new(ops[1]);
                // Small bounded non-negative offset from a non-null object pointer cannot wrap to null.
                let small_off = const_int_of(func, off).is_some_and(|(c, _)| c <= 4096)
                    || (inst_bb.is_valid()
                        && is_bounded_u64_at(func, cfg, off, inst_bb, 1u128 << 20, 0))
                    || func
                        .value_meta(off)
                        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                        .and_then(|m| func.insts.get(m.def as usize))
                        .is_some_and(|oi| {
                            let oops = func.inst_raw_operands(oi);
                            match oi.op {
                                Opcode::Shl if oops.len() >= 2 => {
                                    let idx = ValueId::new(oops[0]);
                                    const_int_of(func, ValueId::new(oops[1]))
                                        .is_some_and(|(sh, _)| sh <= 4)
                                        && inst_bb.is_valid()
                                        && is_bounded_u64_at(func, cfg, idx, inst_bb, 1u128 << 20, 0)
                                }
                                Opcode::And if oops.len() >= 2 => {
                                    const_int_of(func, ValueId::new(oops[1]))
                                        .is_some_and(|(m, _)| m <= (1u128 << 20))
                                        || const_int_of(func, ValueId::new(oops[0]))
                                            .is_some_and(|(m, _)| m <= (1u128 << 20))
                                }
                                _ => false,
                            }
                        });
                small_off
                    && (if in_stack.contains(&base) {
                        my_cycle = true;
                        true
                    } else {
                        is_provably_nonnull_ptr_rec(
                            func,
                            cfg,
                            base,
                            ptr_bits,
                            depth + 1,
                            in_stack,
                            proven,
                            budget,
                            &mut my_cycle,
                        )
                    })
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return false;
                }
                let tv = ValueId::new(ops[1]);
                let fv = ValueId::new(ops[2]);
                let arm_ok = |arm: ValueId,
                              my_cycle: &mut bool,
                              in_stack: &mut FxHashSet<ValueId>,
                              proven: &mut FxHashSet<ValueId>,
                              budget: &mut usize|
                 -> bool {
                    if in_stack.contains(&arm) {
                        *my_cycle = true;
                        true
                    } else {
                        is_provably_nonnull_ptr_rec(
                            func,
                            cfg,
                            arm,
                            ptr_bits,
                            depth + 1,
                            in_stack,
                            proven,
                            budget,
                            my_cycle,
                        )
                    }
                };
                arm_ok(tv, &mut my_cycle, in_stack, proven, budget)
                    && arm_ok(fv, &mut my_cycle, in_stack, proven, budget)
            }
            Opcode::Phi => {
                let mut any_base = false;
                let mut all_ok = true;
                func.for_each_phi_incoming(&inst, |_, iv| {
                    if !all_ok {
                        return;
                    }
                    if iv == v || in_stack.contains(&iv) {
                        my_cycle = true;
                        return;
                    }
                    any_base = true;
                    if !is_provably_nonnull_ptr_rec(
                        func,
                        cfg,
                        iv,
                        ptr_bits,
                        depth + 1,
                        in_stack,
                        proven,
                        budget,
                        &mut my_cycle,
                    ) {
                        all_ok = false;
                    }
                });
                any_base && all_ok
            }
            _ => false,
        }
    })();
    in_stack.remove(&v);
    if my_cycle {
        *hit_cycle = true;
    } else if res {
        proven.insert(v);
    }
    res
}

/// Matches `ICmp(Eq|Ne, Select(cond, null, nonnull_ptr), null)` (or swapped arms, or
/// wrapped in `PtrToInt`/`Not`), returning `Some((cond, is_true_when_cond_is_true))`.
fn match_select_null_test(
    func: &Function,
    cfg: &CfgInfo,
    ptr_bits: u8,
    mut v: ValueId,
) -> Option<(ValueId, bool)> {
    let mut inverted = false;
    for _ in 0..2 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(meta.def);
        if func.inst_links.get(iid.index())?.block.is_invalid() {
            return None;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Not && ops.len() == 1 {
            inverted = !inverted;
            v = ValueId::new(ops[0]);
            continue;
        }
        if inst.op != Opcode::ICmp || ops.len() < 2 {
            return None;
        }
        let pred = ICmpPred::from_u16(inst.aux)?;
        let is_eq = match pred {
            ICmpPred::Eq => true,
            ICmpPred::Ne => false,
            _ => return None,
        };
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let cand_sel = if func.value_type(a) == Some(TypeId::PTR) {
            if is_zero_ptr_const(func, b) {
                Some(a)
            } else if is_zero_ptr_const(func, a) {
                Some(b)
            } else {
                None
            }
        } else {
            let other = if const_int_of(func, b).is_some_and(|(c, bits)| c == 0 && bits >= ptr_bits)
            {
                a
            } else if const_int_of(func, a).is_some_and(|(c, bits)| c == 0 && bits >= ptr_bits) {
                b
            } else {
                return None;
            };
            let ometa = func.value_meta(other)?;
            if ometa.flags.contains(ValueFlags::IS_PARAM)
                || ometa.ty.int_bits().is_none_or(|bits| bits < ptr_bits)
            {
                return None;
            }
            let oinst = func.insts.get(ometa.def as usize)?;
            if oinst.op != Opcode::PtrToInt {
                return None;
            }
            func.inst_raw_operands(oinst)
                .first()
                .copied()
                .map(ValueId::new)
        }?;
        if func.value_type(cand_sel) != Some(TypeId::PTR) {
            return None;
        }
        let smeta = func.value_meta(cand_sel)?;
        if smeta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let sinst = func.insts.get(smeta.def as usize)?;
        if sinst.op != Opcode::Select {
            return None;
        }
        let sops = func.inst_raw_operands(sinst);
        if sops.len() < 3 {
            return None;
        }
        let sel_cond = ValueId::new(sops[0]);
        if func.value_type(sel_cond) != Some(TypeId::I1) {
            return None;
        }
        let tv = ValueId::new(sops[1]);
        let fv = ValueId::new(sops[2]);
        if is_zero_ptr_const(func, tv) && is_provably_nonnull_ptr(func, cfg, fv, ptr_bits) {
            return Some((sel_cond, is_eq ^ inverted));
        }
        if is_provably_nonnull_ptr(func, cfg, tv, ptr_bits) && is_zero_ptr_const(func, fv) {
            return Some((sel_cond, !(is_eq ^ inverted)));
        }
        return None;
    }
    None
}

/// Folds `ICmp(Eq|Ne, Select(cond, null, nonnull_ptr), null)` (common in `slice::Iter::next`)
/// directly to `cond` / `!cond`, eliminating redundant `csel` chains before `cbz`.
fn fold_select_null_cmps(
    func: &mut Function,
    ptr_bits: u8,
    shared_cfg: &mut Option<CfgInfo>,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let mut has_select = false;
    let mut has_icmp = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            match func.insts[iid.index()].op {
                Opcode::Select => has_select = true,
                Opcode::ICmp => has_icmp = true,
                _ => {}
            }
            if has_select && has_icmp {
                break;
            }
        }
        if has_select && has_icmp {
            break;
        }
    }
    if !has_select || !has_icmp {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut changed = false;

    // 1. Rewrite `Branch` terminators directly (swapping targets when inverted, zero `Not` inst).
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 || ops[1] == ops[2] {
            continue;
        }
        let cond = ValueId::new(ops[0]);
        let t_bb = BlockId::new(ops[1]);
        let f_bb = BlockId::new(ops[2]);
        let Some((inner_c, same_pol)) = match_select_null_test(func, cfg, ptr_bits, cond) else {
            continue;
        };
        if same_pol {
            let (ops_start, ops_len) = func.push_operands(&[inner_c.raw(), t_bb.raw(), f_bb.raw()]);
            func.insts[last.index()].ops_start = ops_start;
            func.insts[last.index()].ops_len = ops_len;
        } else {
            let (ops_start, ops_len) = func.push_operands(&[inner_c.raw(), f_bb.raw(), t_bb.raw()]);
            func.insts[last.index()].ops_start = ops_start;
            func.insts[last.index()].ops_len = ops_len;
            if let Some((tw, fw)) = func.branch_weight(bb) {
                dirty_bw.remove(&bb);
                func.branch_weights.retain(|&(b, _, _)| b != bb);
                func.set_branch_weight(bb, fw, tw);
            }
        }
        changed = true;
    }

    // 2. Replace any remaining live `ICmp` uses with `inner_c` (or `Not(inner_c)` if still used).
    let use_counts = value_use_counts(func);
    let mut direct_reps: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    let mut inv_reps: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for bi in 0..num_blocks {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            if use_counts.get(inst.result.index()).copied().unwrap_or(0) == 0 {
                continue;
            }
            if let Some((inner_c, same_pol)) =
                match_select_null_test(func, cfg, ptr_bits, inst.result)
            {
                if same_pol {
                    direct_reps.push((iid, inst.result, inner_c));
                } else {
                    inv_reps.push((iid, inst.result, inner_c));
                }
            }
        }
    }
    if !direct_reps.is_empty() || !inv_reps.is_empty() {
        let mut rep_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (iid, old_v, new_v) in direct_reps {
            rep_map.insert(old_v, new_v);
            unlink_inst_clean(func, iid);
        }
        for (iid, old_v, inner_c) in inv_reps {
            let next_id = func.insts.len() as u32;
            let not_v = func.alloc_value(next_id, TypeId::I1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[inner_c.raw()]);
            func.insert_inst_before(
                iid,
                Inst {
                    op: Opcode::Not,
                    flags: InstFlags::NONE,
                    result: not_v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            rep_map.insert(old_v, not_v);
            unlink_inst_clean(func, iid);
        }
        batch_replace_uses(func, &rep_map);
        changed = true;
    }

    changed
}

/// Matches `ICmp(Eq|Ne, ptr, null)` or `ICmp(Eq|Ne, PtrToInt(ptr), 0)` (or commuted, with optional outer `Not`).
/// Returns `Some((ptr, is_true_when_null))`.
fn match_ptr_zero_test(func: &Function, mut v: ValueId) -> Option<(ValueId, bool)> {
    let mut inverted = false;
    for _ in 0..2 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(meta.def);
        if func.inst_links.get(iid.index())?.block.is_invalid() {
            return None;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Not && ops.len() == 1 {
            inverted = !inverted;
            v = ValueId::new(ops[0]);
            continue;
        }
        if inst.op != Opcode::ICmp || ops.len() < 2 {
            return None;
        }
        let pred = ICmpPred::from_u16(inst.aux)?;
        let is_eq = match pred {
            ICmpPred::Eq => true,
            ICmpPred::Ne => false,
            _ => return None,
        };
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if func.value_type(a) == Some(wz_ir::TypeId::PTR) {
            if is_zero_ptr_const(func, b) {
                return Some((a, is_eq ^ inverted));
            }
            if is_zero_ptr_const(func, a) {
                return Some((b, is_eq ^ inverted));
            }
            return None;
        }
        let other = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
            a
        } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
            b
        } else {
            return None;
        };
        let ometa = func.value_meta(other)?;
        if ometa.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let oinst = func.insts.get(ometa.def as usize)?;
        if oinst.op != Opcode::PtrToInt {
            return None;
        }
        let ptr = ValueId::new(*func.inst_raw_operands(oinst).first()?);
        if func.value_type(ptr) != Some(wz_ir::TypeId::PTR) {
            return None;
        }
        return Some((ptr, is_eq ^ inverted));
    }
    None
}

fn determine_threaded_target(
    func: &Function,
    m: BlockId,
    cond: ValueId,
    t_bb: BlockId,
    f_bb: BlockId,
    pred: BlockId,
    p_term: &Inst,
) -> Option<BlockId> {
    // Case A: Correlated branch on the exact same boolean condition.
    if p_term.op == Opcode::Branch {
        let p_ops = func.inst_raw_operands(p_term);
        if p_ops.len() >= 3 && ValueId::new(p_ops[0]) == cond {
            let pt = BlockId::new(p_ops[1]);
            let pf = BlockId::new(p_ops[2]);
            if pt == m && pf != m {
                return Some(t_bb);
            }
            if pf == m && pt != m {
                return Some(f_bb);
            }
        }
    }

    // Case B: Evaluate `cond` symbolically along incoming edge `pred -> m` across `Phi`
    // (including values correlated with `pred`'s own `Branch` terminator), `Select`,
    // casts (`Trunc`/`ZExt`/`SExt`), bitwise (`And(phi, mask)` etc.), wrapping `Add`/`Sub`,
    // `LShr`, and `ICmp` defined inside `m`.
    if let Some((bits, _)) = const_along_pred_with_term(func, m, pred, Some(p_term), cond, 0) {
        return Some(if (bits & 1) != 0 { t_bb } else { f_bb });
    }

    None
}

/// Resolves an `i1` branch condition inside `m` along `Jump(m)` predecessor `pred` to a
/// dominating `i1` value `(c, inverted)` (peeling `Phi`, `Not`, `Xor`, `Trunc`, `And(_, 1)`,
/// `ZExt`/`SExt`, `Select`, and `ICmp(Eq|Ne, _, 0|1)`).
fn resolve_i1_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u32,
) -> Option<(ValueId, bool)> {
    if depth > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.ty != wz_ir::TypeId::I1 {
        return None;
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some((v, false));
    }
    let def_iid = InstId::new(meta.def);
    if func.inst_links.get(def_iid.index())?.block != m {
        return Some((v, false));
    }
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            let inc_v = inc_v?;
            if is_undef_or_poison_val(func, inc_v)
                || func.value_type(inc_v) != Some(wz_ir::TypeId::I1)
            {
                return None;
            }
            Some((inc_v, false))
        }
        Opcode::Not if !ops.is_empty() => {
            let (c, inv) = resolve_i1_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)?;
            Some((c, !inv))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some((k, _)) = const_int_of(func, rhs) {
                let (c, inv) = resolve_i1_along_pred(func, m, pred, lhs, depth + 1)?;
                Some((c, inv ^ ((k & 1) != 0)))
            } else if let Some((k, _)) = const_int_of(func, lhs) {
                let (c, inv) = resolve_i1_along_pred(func, m, pred, rhs, depth + 1)?;
                Some((c, inv ^ ((k & 1) != 0)))
            } else {
                None
            }
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (c, inv, _) =
                resolve_bit0_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)?;
            Some((c, inv))
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let cmp_pred = ICmpPred::from_u16(inst.aux)?;
            if !matches!(cmp_pred, ICmpPred::Eq | ICmpPred::Ne) {
                return None;
            }
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (other, cval) = if let Some((k, _)) = const_int_of(func, rhs) {
                (lhs, k)
            } else if let Some((k, _)) = const_int_of(func, lhs) {
                (rhs, k)
            } else {
                return None;
            };
            let is_eq = cmp_pred == ICmpPred::Eq;
            if cval == 0 {
                let (c, inv, _) = resolve_bit0_along_pred(func, m, pred, other, depth + 1)?;
                Some((c, inv ^ is_eq))
            } else if cval == 1 {
                let (c, inv, is_zero_one) =
                    resolve_bit0_along_pred(func, m, pred, other, depth + 1)?;
                if !is_zero_one {
                    return None;
                }
                Some((c, inv ^ !is_eq))
            } else {
                None
            }
        }
        Opcode::Select if ops.len() >= 3 => {
            let c_op = ValueId::new(ops[0]);
            let (tv, _) = const_int_of(func, ValueId::new(ops[1]))?;
            let (fv, _) = const_int_of(func, ValueId::new(ops[2]))?;
            match (tv & 1, fv & 1) {
                (1, 0) => resolve_i1_along_pred(func, m, pred, c_op, depth + 1),
                (0, 1) => {
                    let (c, inv) = resolve_i1_along_pred(func, m, pred, c_op, depth + 1)?;
                    Some((c, !inv))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Resolves an integer/boolean value inside `m` along `pred` to `(c_i1, inverted, is_zero_one)`.
/// `is_zero_one == true` means the value is strictly `{0, 1}`; `false` means `{0, -1}` (`SExt`).
fn resolve_bit0_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u32,
) -> Option<(ValueId, bool, bool)> {
    if depth > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM)
        || func.inst_links.get(meta.def as usize)?.block != m
    {
        return resolve_bit0_outside(func, v, depth);
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            let inc_v = inc_v?;
            if is_undef_or_poison_val(func, inc_v) {
                return None;
            }
            resolve_bit0_outside(func, inc_v, depth + 1)
        }
        Opcode::ZExt if !ops.is_empty() => {
            let (c, inv, is_zo) =
                resolve_bit0_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)?;
            if !is_zo {
                return None;
            }
            Some((c, inv, true))
        }
        Opcode::SExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(wz_ir::TypeId::I1) {
                let (c, inv) = resolve_i1_along_pred(func, m, pred, src, depth + 1)?;
                Some((c, inv, false))
            } else {
                resolve_bit0_along_pred(func, m, pred, src, depth + 1)
            }
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (c, inv, is_zo) =
                resolve_bit0_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)?;
            Some((c, inv, is_zo || meta.ty == wz_ir::TypeId::I1))
        }
        Opcode::And if ops.len() >= 2 => {
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if const_int_of(func, rhs).is_some_and(|(k, _)| k == 1) {
                lhs
            } else if const_int_of(func, lhs).is_some_and(|(k, _)| k == 1) {
                rhs
            } else {
                return None;
            };
            let (c, inv, _) = resolve_bit0_along_pred(func, m, pred, other, depth + 1)?;
            Some((c, inv, true))
        }
        Opcode::Select if ops.len() >= 3 => {
            let c_op = ValueId::new(ops[0]);
            let (tv, _) = const_int_of(func, ValueId::new(ops[1]))?;
            let (fv, _) = const_int_of(func, ValueId::new(ops[2]))?;
            match (tv, fv) {
                (1, 0) => {
                    let (c, inv) = resolve_i1_along_pred(func, m, pred, c_op, depth + 1)?;
                    Some((c, inv, true))
                }
                (0, 1) => {
                    let (c, inv) = resolve_i1_along_pred(func, m, pred, c_op, depth + 1)?;
                    Some((c, !inv, true))
                }
                _ => None,
            }
        }
        _ if meta.ty == wz_ir::TypeId::I1 => {
            let (c, inv) = resolve_i1_along_pred(func, m, pred, v, depth)?;
            Some((c, inv, true))
        }
        _ => None,
    }
}

/// Peels `ZExt`/`SExt`/`Trunc`/`And(_, 1)`/`Select(c, 1, 0)` on values defined outside `m`.
fn resolve_bit0_outside(func: &Function, v: ValueId, depth: u32) -> Option<(ValueId, bool, bool)> {
    if depth > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.ty == wz_ir::TypeId::I1 {
        return Some((v, false, true));
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let (c, inv, is_zo) = resolve_bit0_outside(func, ValueId::new(ops[0]), depth + 1)?;
            if !is_zo {
                return None;
            }
            Some((c, inv, true))
        }
        Opcode::SExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(wz_ir::TypeId::I1) {
                Some((src, false, false))
            } else {
                resolve_bit0_outside(func, src, depth + 1)
            }
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (c, inv, is_zo) = resolve_bit0_outside(func, ValueId::new(ops[0]), depth + 1)?;
            Some((c, inv, is_zo || meta.ty == wz_ir::TypeId::I1))
        }
        Opcode::And if ops.len() >= 2 => {
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if const_int_of(func, rhs).is_some_and(|(k, _)| k == 1) {
                lhs
            } else if const_int_of(func, lhs).is_some_and(|(k, _)| k == 1) {
                rhs
            } else {
                return None;
            };
            let (c, inv, _) = resolve_bit0_outside(func, other, depth + 1)?;
            Some((c, inv, true))
        }
        Opcode::Select if ops.len() >= 3 => {
            let c_op = ValueId::new(ops[0]);
            if func.value_type(c_op) != Some(wz_ir::TypeId::I1) {
                return None;
            }
            let (tv, _) = const_int_of(func, ValueId::new(ops[1]))?;
            let (fv, _) = const_int_of(func, ValueId::new(ops[2]))?;
            match (tv, fv) {
                (1, 0) => Some((c_op, false, true)),
                (0, 1) => Some((c_op, true, true)),
                _ => None,
            }
        }
        _ => None,
    }
}
// ---------------------------------------------------------------------------
// 11. Intra-function cold trap / panic_in_cleanup tail merging
// ---------------------------------------------------------------------------

#[derive(Clone, Eq, PartialEq, Hash)]
enum ColdSetupSig {
    Int { ty: TypeId, bits: u128 },
    Float { ty: TypeId, bits: u128 },
    Vec { ty: TypeId, bytes: [u8; 64], len: u8 },
    Zero { ty: TypeId },
    Undef { ty: TypeId },
    Poison { ty: TypeId },
    Global { ty: TypeId, is_func: bool, id: u32 },
    Slot { ty: TypeId, slot: u32 },
}

#[derive(Clone, Eq, PartialEq, Hash)]
enum ColdArgSig {
    Local(ColdSetupSig),
    EntryVal(ValueId),
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct ColdCallSig {
    callee: wz_ir::FuncId,
    flags: u16,
    fixed_arg_count: Option<u16>,
    args: Vec<ColdArgSig>,
}

#[derive(Clone, Eq, PartialEq, Hash)]
#[allow(clippy::enum_variant_names)]
enum ColdTrapKey {
    /// Category 1: pure `Unreachable` or `Trap` block (no `Phi`, no EH pad, no `Call`).
    PureTrap {
        funclet_region: RegionId,
        funclet_color: Option<ValueId>,
        term_op: Opcode,
        term_flags: u16,
        term_aux: u16,
    },
    /// Category 2: direct `Call` (0 args or local const/global / entry-block args) + `Unreachable`/`Trap`.
    CallTrap {
        funclet_region: RegionId,
        funclet_color: Option<ValueId>,
        call: ColdCallSig,
        term_op: Opcode,
        term_flags: u16,
        term_aux: u16,
    },
    /// Category 3: cleanup-only Itanium `LandingPad` + direct `Call` + `Unreachable`/`Trap`.
    CleanupLandingPadTrap {
        personality: wz_ir::FuncId,
        lp_ty: Option<TypeId>,
        lp_flags: u16,
        call: ColdCallSig,
        term_op: Opcode,
        term_flags: u16,
        term_aux: u16,
    },
    /// Category 4: cleanup-only Itanium `LandingPad` + optional direct `Call` + `Resume`.
    CleanupLandingPadResume {
        personality: wz_ir::FuncId,
        lp_ty: TypeId,
        lp_flags: u16,
        call: Option<ColdCallSig>,
        term_flags: u16,
        term_aux: u16,
    },
}

/// Computes Windows MSVC SEH per-block funclet color via BFS from `bb0` (mirroring
/// `wz_ir::verify::verify_eh_structure` and `wz_x86_64::seh`), returning `None` when
/// the function contains no SEH pads (`CleanupPad` / `CatchPad` / `CatchSwitch`).
///
/// Each entry is:
/// - `Some(Some(pad))`: block belongs uniquely to SEH funclet `pad`
/// - `Some(None)`: block belongs uniquely to root function scope
/// - `None`: block is unvisited or has conflicting incoming funclet colors (must not merge)
fn compute_seh_funclet_colors(
    func: &Function,
    cfg: &CfgInfo,
) -> Option<Vec<Option<Option<ValueId>>>> {
    let num_blocks = func.blocks.len();
    let mut first_non_phi: Vec<Option<Inst>> = vec![None; num_blocks];
    let mut pad_parent: FxHashMap<ValueId, Option<ValueId>> = FxHashMap::default();
    let mut catch_switch_of_pad: Vec<(ValueId, ValueId)> = Vec::new();
    let mut has_seh = false;

    for (bi, slot) in first_non_phi.iter_mut().enumerate() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if slot.is_none() && inst.op != Opcode::Phi {
                *slot = Some(inst);
            }
            match inst.op {
                Opcode::CatchSwitch => {
                    has_seh = true;
                    if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                        func.aux_eh.get(inst.aux as usize)
                        && inst.result.is_valid()
                    {
                        pad_parent.insert(inst.result, *parent_pad);
                    }
                }
                Opcode::CatchPad => {
                    has_seh = true;
                    if inst.result.is_valid()
                        && let Some(&sw_raw) = func.inst_raw_operands(&inst).first()
                    {
                        catch_switch_of_pad.push((inst.result, ValueId::new(sw_raw)));
                    }
                }
                Opcode::CleanupPad => {
                    has_seh = true;
                    let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                        func.inst_raw_operands(&inst).first().copied().map(ValueId::new)
                    } else {
                        None
                    };
                    if inst.result.is_valid() {
                        pad_parent.insert(inst.result, parent);
                    }
                }
                _ => {}
            }
        }
    }
    if !has_seh {
        return None;
    }
    for (cp_val, sw_val) in catch_switch_of_pad {
        let parent = pad_parent.get(&sw_val).copied().flatten();
        pad_parent.insert(cp_val, parent);
    }

    let mut color: Vec<Option<Option<ValueId>>> = vec![None; num_blocks];
    let mut conflict = vec![false; num_blocks];
    let mut queue: std::collections::VecDeque<BlockId> = std::collections::VecDeque::new();
    color[0] = Some(None);
    queue.push_back(BlockId::new(0));

    let set_color = |target: BlockId,
                     expected: Option<ValueId>,
                     color: &mut [Option<Option<ValueId>>],
                     conflict: &mut [bool],
                     queue: &mut std::collections::VecDeque<BlockId>| {
        if target.index() >= num_blocks {
            return;
        }
        let block_color = match first_non_phi[target.index()] {
            Some(fi) if fi.op == Opcode::CatchPad || fi.op == Opcode::CleanupPad => {
                Some(fi.result)
            }
            _ => expected,
        };
        match color[target.index()] {
            None => {
                color[target.index()] = Some(block_color);
                queue.push_back(target);
            }
            Some(existing) if existing != block_color => {
                conflict[target.index()] = true;
            }
            Some(_) => {}
        }
    };

    while let Some(bb) = queue.pop_front() {
        if !cfg.is_reachable(bb) {
            continue;
        }
        let Some(cur_color) = color[bb.index()] else {
            continue;
        };
        let last_id = func.blocks[bb.index()].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);
        match last.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    set_color(BlockId::new(t), cur_color, &mut color, &mut conflict, &mut queue);
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    set_color(BlockId::new(t), cur_color, &mut color, &mut conflict, &mut queue);
                }
                if let Some(&e) = ops.get(2) {
                    set_color(BlockId::new(e), cur_color, &mut color, &mut conflict, &mut queue);
                }
            }
            Opcode::Switch => {
                if let Some(&d) = ops.get(1) {
                    set_color(BlockId::new(d), cur_color, &mut color, &mut conflict, &mut queue);
                }
                if let Some(sw) = func.aux_switches.get(last.aux as usize) {
                    for &(_, t) in &sw.cases {
                        set_color(t, cur_color, &mut color, &mut conflict, &mut queue);
                    }
                }
            }
            Opcode::Invoke => {
                if let Some(&n) = ops.first() {
                    set_color(BlockId::new(n), cur_color, &mut color, &mut conflict, &mut queue);
                }
                if let Some(&u) = ops.get(1) {
                    set_color(BlockId::new(u), cur_color, &mut color, &mut conflict, &mut queue);
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch {
                    handlers,
                    unwind_dest,
                    ..
                }) = func.aux_eh.get(last.aux as usize)
                {
                    for &h in handlers {
                        set_color(h, cur_color, &mut color, &mut conflict, &mut queue);
                    }
                    if let Some(u) = *unwind_dest {
                        set_color(u, cur_color, &mut color, &mut conflict, &mut queue);
                    }
                }
            }
            Opcode::CatchRet => {
                if let (Some(&tok_raw), Some(&target_raw)) = (ops.first(), ops.get(1)) {
                    let parent = pad_parent.get(&ValueId::new(tok_raw)).copied().flatten();
                    set_color(
                        BlockId::new(target_raw),
                        parent,
                        &mut color,
                        &mut conflict,
                        &mut queue,
                    );
                }
            }
            Opcode::CleanupRet => {
                if last.flags.contains(InstFlags::HAS_UNWIND_DEST)
                    && let (Some(&tok_raw), Some(&u_raw)) = (ops.first(), ops.get(1))
                {
                    let parent = pad_parent.get(&ValueId::new(tok_raw)).copied().flatten();
                    set_color(
                        BlockId::new(u_raw),
                        parent,
                        &mut color,
                        &mut conflict,
                        &mut queue,
                    );
                }
            }
            _ => {}
        }
    }

    for bi in 0..num_blocks {
        if conflict[bi] {
            color[bi] = None;
        }
    }
    Some(color)
}

fn enclosing_funclet_region(func: &Function, mut reg: RegionId) -> RegionId {
    let mut fuel = func.regions.len();
    while reg.is_valid() && reg.index() < func.regions.len() && fuel > 0 {
        let r = &func.regions[reg.index()];
        if matches!(r.kind, RegionKind::EhScope { is_funclet: true, .. }) {
            return reg;
        }
        reg = r.parent;
        fuel -= 1;
    }
    RegionId::INVALID
}

fn extract_cold_setup_sig(func: &Function, inst: &Inst) -> Option<ColdSetupSig> {
    if inst.result.is_invalid() {
        return None;
    }
    let ty = func.value_type(inst.result)?;
    match inst.op {
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(bits) => Some(ColdSetupSig::Int { ty, bits: *bits }),
            _ => None,
        },
        Opcode::ConstFloat => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Float(bits) => Some(ColdSetupSig::Float { ty, bits: *bits }),
            _ => None,
        },
        Opcode::ConstVec => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Vec { bytes, len } => Some(ColdSetupSig::Vec {
                ty,
                bytes: *bytes,
                len: *len,
            }),
            _ => None,
        },
        Opcode::ConstZero => Some(ColdSetupSig::Zero { ty }),
        Opcode::ConstUndef => Some(ColdSetupSig::Undef { ty }),
        Opcode::ConstPoison => Some(ColdSetupSig::Poison { ty }),
        Opcode::AddrOfGlobal => {
            let &raw = func.inst_raw_operands(inst).first()?;
            Some(ColdSetupSig::Global {
                ty,
                is_func: inst.flags.contains(InstFlags::GLOBAL_IS_FUNC),
                id: raw,
            })
        }
        Opcode::AddrOfSlot => {
            let &raw = func.inst_raw_operands(inst).first()?;
            Some(ColdSetupSig::Slot { ty, slot: raw })
        }
        _ => None,
    }
}

fn classify_cold_trap_block(
    func: &Function,
    bb: BlockId,
    use_counts: Option<&[u32]>,
    funclet_color: Option<ValueId>,
    ignore_region: bool,
) -> Option<ColdTrapKey> {
    let blk = func.blocks.get(bb.index())?;
    let last = blk.last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if !matches!(term.op, Opcode::Unreachable | Opcode::Trap | Opcode::Resume) {
        return None;
    }

    let is_resume = term.op == Opcode::Resume;
    let funclet_region = if ignore_region {
        wz_ir::RegionId::INVALID
    } else {
        enclosing_funclet_region(func, blk.region)
    };
    let mut lp_personality: Option<wz_ir::FuncId> = None;
    let mut lp_ty: Option<TypeId> = None;
    let mut lp_flags: u16 = 0;
    let mut lp_result: ValueId = ValueId::INVALID;
    let mut local_setups: FxHashMap<ValueId, (ColdSetupSig, u32)> = FxHashMap::default();
    let mut call_sig: Option<ColdCallSig> = None;
    let mut is_first = true;

    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            return None;
        }
        if is_first && inst.op == Opcode::LandingPad {
            is_first = false;
            if funclet_region.is_valid() || funclet_color.is_some() {
                return None;
            }
            if is_resume {
                if !inst.result.is_valid() {
                    return None;
                }
                if let Some(uc) = use_counts
                    && uc.get(inst.result.index()).copied().unwrap_or(0) != 1
                {
                    return None;
                }
            } else if let Some(uc) = use_counts
                && inst.result.is_valid()
                && uc.get(inst.result.index()).copied().unwrap_or(0) != 0
            {
                return None;
            }
            let Some(EhAux::LandingPad {
                personality,
                is_cleanup: true,
                clauses,
            }) = func.aux_eh.get(inst.aux as usize)
            else {
                return None;
            };
            if !clauses.is_empty() {
                return None;
            }
            lp_personality = Some(*personality);
            lp_ty = if is_resume {
                Some(func.value_type(inst.result)?)
            } else {
                func.value_type(inst.result)
            };
            lp_flags = inst.flags.raw();
            lp_result = inst.result;
            continue;
        }
        is_first = false;

        if call_sig.is_some() {
            return None;
        }
        if inst.op == Opcode::Call {
            if let Some(uc) = use_counts
                && inst.result.is_valid()
                && uc.get(inst.result.index()).copied().unwrap_or(0) != 0
            {
                return None;
            }
            let cd = func.aux_calls.get(inst.aux as usize)?;
            let CallTarget::Direct(callee) = cd.target else {
                return None;
            };
            if cd.funclet.is_some() {
                return None;
            }
            let raw_ops = func.inst_raw_operands(&inst);
            let mut args = Vec::with_capacity(raw_ops.len());
            for &raw in raw_ops {
                let arg_val = ValueId::new(raw);
                if let Some((setup_sig, local_uses)) = local_setups.get_mut(&arg_val) {
                    *local_uses = local_uses.saturating_add(1);
                    args.push(ColdArgSig::Local(setup_sig.clone()));
                } else {
                    let meta = func.value_meta(arg_val)?;
                    let dominates_all = if meta.flags.contains(ValueFlags::IS_PARAM) {
                        true
                    } else {
                        let def_idx = InstId::new(meta.def).index();
                        def_idx < func.inst_links.len()
                            && func.inst_links[def_idx].block == BlockId::new(0)
                            && !func.insts[def_idx].op.is_terminator()
                    };
                    if !dominates_all {
                        return None;
                    }
                    args.push(ColdArgSig::EntryVal(arg_val));
                }
            }
            // Every local setup instruction must be consumed exclusively by this Call.
            if let Some(uc) = use_counts {
                for (val, (_, local_uses)) in &local_setups {
                    let total = uc.get(val.index()).copied().unwrap_or(0);
                    if *local_uses == 0 || *local_uses != total {
                        return None;
                    }
                }
            }
            call_sig = Some(ColdCallSig {
                callee,
                flags: inst.flags.raw(),
                fixed_arg_count: cd.fixed_arg_count,
                args,
            });
            continue;
        }
        let setup_sig = extract_cold_setup_sig(func, &inst)?;
        if local_setups.insert(inst.result, (setup_sig, 0)).is_some() {
            return None;
        }
    }

    if is_resume {
        let (Some(personality), Some(lp_ty)) = (lp_personality, lp_ty) else {
            return None;
        };
        let term_ops = func.inst_raw_operands(&term);
        if term_ops.len() != 1 || ValueId::new(term_ops[0]) != lp_result {
            return None;
        }
        if call_sig.is_none() && !local_setups.is_empty() {
            return None;
        }
        return Some(ColdTrapKey::CleanupLandingPadResume {
            personality,
            lp_ty,
            lp_flags,
            call: call_sig,
            term_flags: term.flags.raw(),
            term_aux: term.aux,
        });
    }

    match (lp_personality, call_sig) {
        (Some(personality), Some(call)) => Some(ColdTrapKey::CleanupLandingPadTrap {
            personality,
            lp_ty,
            lp_flags,
            call,
            term_op: term.op,
            term_flags: term.flags.raw(),
            term_aux: term.aux,
        }),
        (Some(_), None) => None,
        (None, Some(call)) => Some(ColdTrapKey::CallTrap {
            funclet_region,
            funclet_color,
            call,
            term_op: term.op,
            term_flags: term.flags.raw(),
            term_aux: term.aux,
        }),
        (None, None) if local_setups.is_empty() => Some(ColdTrapKey::PureTrap {
            funclet_region,
            funclet_color,
            term_op: term.op,
            term_flags: term.flags.raw(),
            term_aux: term.aux,
        }),
        (None, None) => None,
    }
}

/// Tail-merges identical reachable non-entry trap / `panic_in_cleanup` / cleanup-`Resume`
/// blocks within `func`, keeping normal CFG targets (Categories 1 & 2) strictly disjoint
/// from Itanium `LandingPad` unwind targets (Categories 3 & 4). Parametric multi-site panic
/// folding is performed later by `MergeColdPanicsPass` after loop/heap passes complete.
fn merge_identical_cold_trap_blocks(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
) -> bool {
    // Cheap pre-scan: skip building `CfgInfo` and `value_use_counts` unless at least two
    // non-entry blocks terminate in `Unreachable`, `Trap`, or `Resume`.
    let mut cand_count = 0usize;
    for bi in 1..func.blocks.len() {
        let last = func.blocks[bi].last_inst;
        if last.is_valid()
            && matches!(
                func.insts[last.index()].op,
                Opcode::Unreachable | Opcode::Trap | Opcode::Resume
            )
        {
            cand_count += 1;
            if cand_count >= 2 {
                break;
            }
        }
    }
    if cand_count < 2 {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    // Defer `compute_seh_funclet_colors` and `value_use_counts` until at least two reachable
    // candidate blocks share a matching syntactic setup signature.
    let mut pre_seen: FxHashSet<ColdTrapKey> = FxHashSet::default();
    let mut has_sig_pair = false;
    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        if let Some(pre_key) = classify_cold_trap_block(func, bb, None, None, true)
            && !pre_seen.insert(pre_key)
        {
            has_sig_pair = true;
            break;
        }
    }
    if !has_sig_pair {
        return false;
    }

    let seh_colors = compute_seh_funclet_colors(func, cfg);
    let use_counts = value_use_counts(func);

    let mut canonical: FxHashMap<ColdTrapKey, BlockId> = FxHashMap::default();
    let mut normal_remap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut unwind_remap: FxHashMap<BlockId, BlockId> = FxHashMap::default();

    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        let funclet_color = if let Some(ref colors) = seh_colors {
            let Some(c) = colors[bi] else {
                continue;
            };
            c
        } else {
            None
        };
        let Some(key) = classify_cold_trap_block(func, bb, Some(&use_counts), funclet_color, false)
        else {
            continue;
        };
        let is_unwind = matches!(
            key,
            ColdTrapKey::CleanupLandingPadTrap { .. }
                | ColdTrapKey::CleanupLandingPadResume { .. }
        );
        if let Some(&canon) = canonical.get(&key) {
            if canon != bb {
                if is_unwind {
                    unwind_remap.insert(bb, canon);
                } else {
                    normal_remap.insert(bb, canon);
                }
            }
        } else {
            canonical.insert(key, bb);
        }
    }

    if normal_remap.is_empty() && unwind_remap.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut remapped_switches = vec![false; func.aux_switches.len()];
    for bi in 0..func.blocks.len() {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = func.insts[last.index()];
        let (start, len) = operand_pool_span(func, &inst);
        match inst.op {
            Opcode::Jump if !normal_remap.is_empty() => {
                if len >= 1 {
                    let old_t = BlockId::new(func.operand_pool[start]);
                    if let Some(&new_t) = normal_remap.get(&old_t) {
                        func.operand_pool[start] = new_t.raw();
                        changed = true;
                    }
                }
            }
            Opcode::Branch if !normal_remap.is_empty() => {
                for slot in 1..len.min(3) {
                    let old_t = BlockId::new(func.operand_pool[start + slot]);
                    if let Some(&new_t) = normal_remap.get(&old_t) {
                        func.operand_pool[start + slot] = new_t.raw();
                        changed = true;
                    }
                }
            }
            Opcode::Switch if !normal_remap.is_empty() => {
                if len >= 2 {
                    let old_t = BlockId::new(func.operand_pool[start + 1]);
                    if let Some(&new_t) = normal_remap.get(&old_t) {
                        func.operand_pool[start + 1] = new_t.raw();
                        changed = true;
                    }
                }
                let aux = inst.aux as usize;
                if aux < func.aux_switches.len() && !remapped_switches[aux] {
                    remapped_switches[aux] = true;
                    for (_, tgt) in &mut func.aux_switches[aux].cases {
                        if let Some(&new_t) = normal_remap.get(tgt) {
                            *tgt = new_t;
                            changed = true;
                        }
                    }
                }
            }
            Opcode::Invoke => {
                if !normal_remap.is_empty() && len >= 1 {
                    let old_n = BlockId::new(func.operand_pool[start]);
                    if let Some(&new_n) = normal_remap.get(&old_n) {
                        func.operand_pool[start] = new_n.raw();
                        changed = true;
                    }
                }
                if !unwind_remap.is_empty() && len >= 2 {
                    let old_u = BlockId::new(func.operand_pool[start + 1]);
                    if let Some(&new_u) = unwind_remap.get(&old_u) {
                        func.operand_pool[start + 1] = new_u.raw();
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }

    changed
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct ParametricCallKey {
    callee: wz_ir::FuncId,
    call_flags: u16,
    fixed_arg_count: Option<u16>,
    arg_types: Vec<TypeId>,
}

#[derive(Clone, Eq, PartialEq, Hash)]
struct ParametricPanicKey {
    funclet_region: RegionId,
    funclet_color: Option<ValueId>,
    block_region: RegionId,
    calls: Vec<ParametricCallKey>,
    term_op: Opcode,
    term_flags: u16,
    term_aux: u16,
}

struct ParametricCallSite {
    call_iid: InstId,
    args: Vec<ValueId>,
}

struct ParametricPanicSite {
    bb: BlockId,
    calls: Vec<ParametricCallSite>,
    term_iid: InstId,
}

/// Collapses groups of `>= 2` reachable non-entry cold `Unreachable`/`Trap` blocks calling
/// the exact same sequence of 1–2 direct helpers (e.g. `panic_call` or
/// `cleanup_call; panic_call`) when net-profitable, into a shared cold
/// `Phi* + Call(s) + Unreachable/Trap` block while keeping per-site local setup instructions
/// (such as `AddrOfGlobal(&Location)`) cold in each trampoline block.
fn merge_parametric_cold_panic_blocks(
    func: &mut Function,
    cfg: &CfgInfo,
    seh_colors: &Option<Vec<Option<Option<ValueId>>>>,
    use_counts: &[u32],
) -> bool {
    let mut groups: FxHashMap<ParametricPanicKey, Vec<ParametricPanicSite>> = FxHashMap::default();
    let mut order: Vec<ParametricPanicKey> = Vec::new();

    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        let funclet_color = if let Some(colors) = seh_colors {
            let Some(c) = colors[bi] else {
                continue;
            };
            c
        } else {
            None
        };
        let blk = &func.blocks[bi];
        let last = blk.last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if !matches!(term.op, Opcode::Unreachable | Opcode::Trap) {
            continue;
        }

        let mut local_setups: FxHashMap<ValueId, u32> = FxHashMap::default();
        let mut call_keys: Vec<ParametricCallKey> = Vec::new();
        let mut call_sites: Vec<ParametricCallSite> = Vec::new();
        let mut valid = true;
        for iid in func.block_insts(bb) {
            if iid == last {
                break;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
                valid = false;
                break;
            }
            if inst.op == Opcode::Call {
                if call_sites.len() >= 2 {
                    valid = false;
                    break;
                }
                if inst.result.is_valid()
                    && use_counts.get(inst.result.index()).copied().unwrap_or(0) != 0
                {
                    valid = false;
                    break;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    valid = false;
                    break;
                };
                let CallTarget::Direct(callee) = cd.target else {
                    valid = false;
                    break;
                };
                if cd.funclet.is_some() {
                    valid = false;
                    break;
                }
                let raw_ops = func.inst_raw_operands(&inst);
                if raw_ops.len() > 6 {
                    valid = false;
                    break;
                }
                let mut args = Vec::with_capacity(raw_ops.len());
                let mut arg_types = Vec::with_capacity(raw_ops.len());
                for &raw in raw_ops {
                    let av = ValueId::new(raw);
                    let Some(ty) = func.value_type(av) else {
                        valid = false;
                        break;
                    };
                    if let Some(cnt) = local_setups.get_mut(&av) {
                        *cnt = cnt.saturating_add(1);
                    }
                    args.push(av);
                    arg_types.push(ty);
                }
                if !valid {
                    break;
                }
                call_keys.push(ParametricCallKey {
                    callee,
                    call_flags: inst.flags.raw(),
                    fixed_arg_count: cd.fixed_arg_count,
                    arg_types,
                });
                call_sites.push(ParametricCallSite {
                    call_iid: iid,
                    args,
                });
                continue;
            }
            if extract_cold_setup_sig(func, &inst).is_none() {
                valid = false;
                break;
            }
            if local_setups.insert(inst.result, 0).is_some() {
                valid = false;
                break;
            }
        }
        if !valid || call_sites.is_empty() {
            continue;
        }
        if call_sites.len() == 1 && call_sites[0].args.is_empty() {
            continue;
        }
        if local_setups.iter().any(|(val, &local_uses)| {
            local_uses == 0 || local_uses != use_counts.get(val.index()).copied().unwrap_or(0)
        }) {
            continue;
        }
        let key = ParametricPanicKey {
            funclet_region: enclosing_funclet_region(func, blk.region),
            funclet_color,
            block_region: blk.region,
            calls: call_keys,
            term_op: term.op,
            term_flags: term.flags.raw(),
            term_aux: term.aux,
        };
        let entry = groups.entry(key.clone()).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        entry.push(ParametricPanicSite {
            bb,
            calls: call_sites,
            term_iid: last,
        });
    }

    let mut changed = false;
    for key in order {
        let sites = &groups[&key];
        if sites.len() < 2 {
            continue;
        }
        let num_calls = key.calls.len();
        let mut needs_phi: Vec<Vec<bool>> = Vec::with_capacity(num_calls);
        let mut total_args = 0usize;
        let mut total_diff = 0usize;
        for ci in 0..num_calls {
            let num_args = key.calls[ci].arg_types.len();
            total_args += num_args;
            let mut call_needs_phi = vec![false; num_args];
            for (k, needs) in call_needs_phi.iter_mut().enumerate() {
                let first = sites[0].calls[ci].args[k];
                let all_same = sites.iter().all(|s| s.calls[ci].args[k] == first);
                let dom_all = all_same
                    && func.value_meta(first).is_some_and(|meta| {
                        meta.flags.contains(ValueFlags::IS_PARAM) || {
                            let def_idx = InstId::new(meta.def).index();
                            def_idx < func.inst_links.len()
                                && func.inst_links[def_idx].block == BlockId::new(0)
                                && !func.insts[def_idx].op.is_terminator()
                        }
                    });
                if !dom_all {
                    *needs = true;
                    total_diff += 1;
                }
            }
            needs_phi.push(call_needs_phi);
        }
        let profitable = if sites.len() >= 3 {
            total_diff <= 4 && (total_diff > 0 || num_calls >= 2)
        } else {
            // `sites.len() == 2`: strictly save at least one `bl`+`brk` pair or shared arg setup.
            total_diff <= 2 && (num_calls >= 2 || total_args > total_diff)
        };
        if !profitable {
            continue;
        }

        let shared_bb = func.create_block();
        func.blocks[shared_bb.index()].region = key.block_region;
        func.blocks[shared_bb.index()].cold = true;

        // Emit all Phi nodes before any Call instruction.
        let mut final_call_args: Vec<Vec<u32>> = Vec::with_capacity(num_calls);
        let mut phi_words = Vec::with_capacity(sites.len() * 2);
        for (ci, call_needs) in needs_phi.iter().enumerate() {
            let num_args = key.calls[ci].arg_types.len();
            let mut final_args = Vec::with_capacity(num_args);
            for (k, &need_phi) in call_needs.iter().enumerate() {
                if need_phi {
                    phi_words.clear();
                    for s in sites {
                        phi_words.push(s.bb.raw());
                        phi_words.push(s.calls[ci].args[k].raw());
                    }
                    let next_id = func.insts.len() as u32;
                    let phi_val =
                        func.alloc_value(next_id, key.calls[ci].arg_types[k], ValueFlags::NONE);
                    let (p_start, p_len) = func.push_operands(&phi_words);
                    func.append_inst(
                        shared_bb,
                        Inst {
                            op: Opcode::Phi,
                            flags: InstFlags::NONE,
                            result: phi_val,
                            ops_start: p_start,
                            ops_len: p_len,
                            aux: 0,
                        },
                    );
                    final_args.push(phi_val.raw());
                } else {
                    final_args.push(sites[0].calls[ci].args[k].raw());
                }
            }
            final_call_args.push(final_args);
        }

        for (ci, call_args) in final_call_args.iter().enumerate() {
            let template_call = func.insts[sites[0].calls[ci].call_iid.index()];
            let call_res = if template_call.result.is_valid() {
                if let Some(ret_ty) = func.value_type(template_call.result) {
                    let next_id = func.insts.len() as u32;
                    func.alloc_value(next_id, ret_ty, ValueFlags::NONE)
                } else {
                    ValueId::INVALID
                }
            } else {
                ValueId::INVALID
            };
            let (c_start, c_len) = func.push_operands(call_args);
            func.append_inst(
                shared_bb,
                Inst {
                    op: Opcode::Call,
                    flags: template_call.flags,
                    result: call_res,
                    ops_start: c_start,
                    ops_len: c_len,
                    aux: template_call.aux,
                },
            );
        }
        func.append_inst(
            shared_bb,
            Inst {
                op: key.term_op,
                flags: InstFlags(key.term_flags),
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: key.term_aux,
            },
        );

        for s in sites {
            for c in &s.calls {
                unlink_inst_clean(func, c.call_iid);
            }
            let (j_start, j_len) = func.push_operands(&[shared_bb.raw()]);
            func.insts[s.term_iid.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_start,
                ops_len: j_len,
                aux: 0,
            };
        }
        changed = true;
    }

    changed
}

/// Factors groups of `>= 2` reachable non-entry Itanium EH `Resume(exc)` blocks in the same
/// region into a single cold `Phi + Resume` block while keeping every `LandingPad` intact at
/// the head of its original unwind block.
type SehBlockColor = Option<Option<ValueId>>;

fn merge_shared_resume_blocks(
    func: &mut Function,
    cfg: &CfgInfo,
    seh_colors: &Option<Vec<SehBlockColor>>,
) -> bool {
    type ResumeGroupKey = (RegionId, u16, u16);
    type ResumeSite = (BlockId, InstId, ValueId);
    let mut groups: FxHashMap<ResumeGroupKey, Vec<ResumeSite>> = FxHashMap::default();
    let mut order: Vec<ResumeGroupKey> = Vec::new();

    for bi in 1..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        let blk = &func.blocks[bi];
        if enclosing_funclet_region(func, blk.region).is_valid() {
            continue;
        }
        if let Some(colors) = seh_colors
            && !matches!(colors[bi], Some(None))
        {
            continue;
        }
        let last = blk.last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Resume {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() != 1 {
            continue;
        }
        let exc = ValueId::new(ops[0]);
        if func.value_type(exc) != Some(TypeId::PTR) {
            continue;
        }
        let key = (blk.region, term.flags.raw(), term.aux);
        let entry = groups.entry(key).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        entry.push((bb, last, exc));
    }

    let mut changed = false;
    for key in order {
        let sites = &groups[&key];
        if sites.len() < 2 {
            continue;
        }
        let (region, term_flags, term_aux) = key;
        let first_exc = sites[0].2;
        let shared_exc_dom = sites.iter().all(|&(_, _, e)| e == first_exc)
            && func.value_meta(first_exc).is_some_and(|meta| {
                meta.flags.contains(ValueFlags::IS_PARAM) || {
                    let def_idx = InstId::new(meta.def).index();
                    def_idx < func.inst_links.len()
                        && func.inst_links[def_idx].block == BlockId::new(0)
                        && !func.insts[def_idx].op.is_terminator()
                }
            });

        let shared_bb = func.create_block();
        func.blocks[shared_bb.index()].region = region;
        func.blocks[shared_bb.index()].cold = true;

        let resume_val = if shared_exc_dom {
            first_exc
        } else {
            let mut phi_words = Vec::with_capacity(sites.len() * 2);
            for &(bb, _, exc) in sites {
                phi_words.push(bb.raw());
                phi_words.push(exc.raw());
            }
            let next_id = func.insts.len() as u32;
            let phi_val = func.alloc_value(next_id, TypeId::PTR, ValueFlags::NONE);
            let (p_start, p_len) = func.push_operands(&phi_words);
            func.append_inst(
                shared_bb,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: phi_val,
                    ops_start: p_start,
                    ops_len: p_len,
                    aux: 0,
                },
            );
            phi_val
        };

        let (r_start, r_len) = func.push_operands(&[resume_val.raw()]);
        func.append_inst(
            shared_bb,
            Inst {
                op: Opcode::Resume,
                flags: InstFlags(term_flags),
                result: ValueId::INVALID,
                ops_start: r_start,
                ops_len: r_len,
                aux: term_aux,
            },
        );

        for &(_, term_iid, _) in sites {
            let (j_start, j_len) = func.push_operands(&[shared_bb.raw()]);
            func.insts[term_iid.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_start,
                ops_len: j_len,
                aux: 0,
            };
        }
        changed = true;
    }

    changed
}

fn branch_arm_val_for(
    func: &Function,
    m: BlockId,
    p_term: &Inst,
    v: ValueId,
    depth: u32,
) -> Option<(u128, u8)> {
    if depth > 4 || p_term.op != Opcode::Branch {
        return None;
    }
    let p_ops = func.inst_raw_operands(p_term);
    if p_ops.len() < 3 {
        return None;
    }
    let bc = ValueId::new(p_ops[0]);
    let pt = BlockId::new(p_ops[1]);
    let pf = BlockId::new(p_ops[2]);
    let arm = if pt == m && pf != m {
        1u128
    } else if pf == m && pt != m {
        0u128
    } else {
        return None;
    };
    if v == bc {
        return Some((arm, 1));
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let w = meta.ty.int_bits()?;
            let (b, _) = branch_arm_val_for(func, m, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(b, w), w))
        }
        Opcode::SExt if !ops.is_empty() => {
            let w = meta.ty.int_bits()?;
            let (b, sw) = branch_arm_val_for(func, m, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(sign_extend_bits(b, sw) as u128, w), w))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let w = meta.ty.int_bits()?;
            let (b, _) = branch_arm_val_for(func, m, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(b, w), w))
        }
        Opcode::And if ops.len() >= 2 => {
            let w = meta.ty.int_bits()?;
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            if let Some((cm, _)) = const_int_of(func, rhs) {
                let (b, _) = branch_arm_val_for(func, m, p_term, lhs, depth + 1)?;
                Some((mask_bits(b & cm, w), w))
            } else if let Some((cm, _)) = const_int_of(func, lhs) {
                let (b, _) = branch_arm_val_for(func, m, p_term, rhs, depth + 1)?;
                Some((mask_bits(b & cm, w), w))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_undef_or_poison_val(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    matches!(
        func.insts.get(meta.def as usize).map(|i| i.op),
        Some(Opcode::ConstUndef | Opcode::ConstPoison)
    )
}

/// Ensures no `Undef`/`Poison` value (direct or via a Phi incoming from `pred`) is consumed by
/// a non-`Select` instruction (or the selected arm/condition of a `Select`) inside `m`.
fn m_body_trap_free_along_pred(func: &Function, m: BlockId, pred: BlockId) -> bool {
    let mut bad_phis: FxHashSet<ValueId> = FxHashSet::default();
    for iid in func.block_insts(m) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let mut inc_bad = false;
        func.for_each_phi_incoming(&inst, |p, val| {
            if p == pred && is_undef_or_poison_val(func, val) {
                inc_bad = true;
            }
        });
        if inc_bad && inst.result.is_valid() {
            bad_phis.insert(inst.result);
        }
    }
    let is_bad = |v: ValueId| bad_phis.contains(&v) || is_undef_or_poison_val(func, v);
    let m_last = func.blocks[m.index()].last_inst;
    for iid in func.block_insts(m) {
        if iid == m_last {
            break;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            continue;
        }
        if inst.op == Opcode::Select {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 3 {
                return false;
            }
            let c = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            if is_bad(c) {
                return false;
            }
            let t_bad = is_bad(tv);
            let f_bad = is_bad(fv);
            if t_bad || f_bad {
                let Some((cb, _)) = const_along_pred(func, m, pred, c, 0) else {
                    return false;
                };
                if (cb & 1) != 0 && t_bad {
                    return false;
                }
                if (cb & 1) == 0 && f_bad {
                    return false;
                }
            }
            continue;
        }
        let mut uses_bad = false;
        for_each_inst_value_use(func, &inst, |v| {
            if is_bad(v) {
                uses_bad = true;
            }
        });
        if uses_bad {
            return false;
        }
    }
    true
}

/// Checks whether evaluating `v` inside `m` along `pred` cannot introduce `Poison`/`Undef`
/// (used for short-circuiting `0 & unknown` / `1 | unknown` boolean ops).
fn expr_poison_free_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u32,
) -> bool {
    if depth > 8 {
        return false;
    }
    if const_int_of(func, v).is_some() {
        return true;
    }
    if is_undef_or_poison_val(func, v) {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    if func.inst_links.get(def_iid.index()).map(|l| l.block) != Some(m) {
        // Defined outside `m`: already evaluated before entering `m` along `pred`.
        return true;
    }
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            inc_v.is_some_and(|val| !is_undef_or_poison_val(func, val))
        }
        Opcode::Select if ops.len() >= 3 => {
            let c = ValueId::new(ops[0]);
            if let Some((cb, _)) = const_along_pred(func, m, pred, c, depth + 1) {
                let chosen = if (cb & 1) != 0 {
                    ValueId::new(ops[1])
                } else {
                    ValueId::new(ops[2])
                };
                expr_poison_free_along_pred(func, m, pred, chosen, depth + 1)
            } else {
                expr_poison_free_along_pred(func, m, pred, c, depth + 1)
                    && expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[1]), depth + 1)
                    && expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[2]), depth + 1)
            }
        }
        Opcode::Trunc | Opcode::ZExt | Opcode::SExt | Opcode::Not if !ops.is_empty() => {
            expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)
        }
        Opcode::And | Opcode::Or | Opcode::Xor | Opcode::ICmp if ops.len() >= 2 => {
            expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)
                && expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[1]), depth + 1)
        }
        Opcode::Add | Opcode::Sub if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
            expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)
                && expr_poison_free_along_pred(func, m, pred, ValueId::new(ops[1]), depth + 1)
        }
        _ => false,
    }
}

fn resolve_value_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u32,
) -> Option<ValueId> {
    if depth > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some(v);
    }
    let def_iid = InstId::new(meta.def);
    if func.inst_links.get(def_iid.index())?.block != m {
        return Some(v);
    }
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            inc_v
        }
        Opcode::Select if ops.len() >= 3 => {
            let (cb, _) = const_along_pred(func, m, pred, ValueId::new(ops[0]), depth + 1)?;
            let chosen = if (cb & 1) != 0 {
                ValueId::new(ops[1])
            } else {
                ValueId::new(ops[2])
            };
            resolve_value_along_pred(func, m, pred, chosen, depth + 1)
        }
        _ => None,
    }
}

fn const_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    depth: u32,
) -> Option<(u128, u8)> {
    const_along_pred_with_term(func, m, pred, None, v, depth)
}

fn const_along_pred_with_term(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    p_term: Option<&Inst>,
    v: ValueId,
    depth: u32,
) -> Option<(u128, u8)> {
    if depth > 8 {
        return None;
    }
    if let Some(c) = const_int_of(func, v) {
        return Some(c);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_iid = InstId::new(meta.def);
    if func.inst_links.get(def_iid.index())?.block != m {
        return None;
    }
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred {
                    inc_v = Some(val);
                }
            });
            let inc_v = inc_v?;
            const_int_of(func, inc_v)
                .or_else(|| p_term.and_then(|pt| branch_arm_val_for(func, m, pt, inc_v, 0)))
        }
        Opcode::Select if ops.len() >= 3 => {
            let (cb, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            let chosen = if (cb & 1) != 0 {
                ValueId::new(ops[1])
            } else {
                ValueId::new(ops[2])
            };
            const_along_pred_with_term(func, m, pred, p_term, chosen, depth + 1)
        }
        Opcode::Trunc if !ops.is_empty() => {
            let dw = meta.ty.int_bits()?;
            let (sb, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(sb, dw), dw))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let dw = meta.ty.int_bits()?;
            let (sb, sw) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(mask_bits(sb, sw), dw), dw))
        }
        Opcode::SExt if !ops.is_empty() => {
            let dw = meta.ty.int_bits()?;
            let (sb, sw) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(sign_extend_bits(sb, sw) as u128, dw), dw))
        }
        Opcode::Not if !ops.is_empty() => {
            let w = meta.ty.int_bits()?;
            let (a, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            Some((mask_bits(!a, w), w))
        }
        Opcode::And if ops.len() >= 2 => {
            let w = meta.ty.int_bits()?;
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let ca = const_along_pred_with_term(func, m, pred, p_term, lhs, depth + 1);
            let cb = const_along_pred_with_term(func, m, pred, p_term, rhs, depth + 1);
            match (ca, cb) {
                (Some((a, _)), Some((b, _))) => Some((mask_bits(a & b, w), w)),
                (Some((0, _)), None)
                    if expr_poison_free_along_pred(func, m, pred, rhs, depth + 1) =>
                {
                    Some((0, w))
                }
                (None, Some((0, _)))
                    if expr_poison_free_along_pred(func, m, pred, lhs, depth + 1) =>
                {
                    Some((0, w))
                }
                _ => None,
            }
        }
        Opcode::Or if ops.len() >= 2 => {
            let w = meta.ty.int_bits()?;
            let mask = mask_bits(u128::MAX, w);
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let ca = const_along_pred_with_term(func, m, pred, p_term, lhs, depth + 1);
            let cb = const_along_pred_with_term(func, m, pred, p_term, rhs, depth + 1);
            match (ca, cb) {
                (Some((a, _)), Some((b, _))) => Some((mask_bits(a | b, w), w)),
                (Some((a, _)), None)
                    if mask_bits(a, w) == mask
                        && expr_poison_free_along_pred(func, m, pred, rhs, depth + 1) =>
                {
                    Some((mask, w))
                }
                (None, Some((b, _)))
                    if mask_bits(b, w) == mask
                        && expr_poison_free_along_pred(func, m, pred, lhs, depth + 1) =>
                {
                    Some((mask, w))
                }
                _ => None,
            }
        }
        Opcode::Xor if ops.len() >= 2 => {
            let w = meta.ty.int_bits()?;
            let (a, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[1]), depth + 1)?;
            Some((mask_bits(a ^ b, w), w))
        }
        Opcode::LShr if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
            let w = meta.ty.int_bits()?;
            let (a, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[1]), depth + 1)?;
            if b >= u128::from(w) {
                return None;
            }
            Some((mask_bits(mask_bits(a, w) >> (b as u32), w), w))
        }
        Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            let w = meta.ty.int_bits()?;
            let (a, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[0]), depth + 1)?;
            let (b, _) =
                const_along_pred_with_term(func, m, pred, p_term, ValueId::new(ops[1]), depth + 1)?;
            let ua = mask_bits(a, w);
            let ub = mask_bits(b, w);
            let res = if inst.op == Opcode::Add {
                mask_bits(ua.wrapping_add(ub), w)
            } else {
                mask_bits(ua.wrapping_sub(ub), w)
            };
            if inst.flags.contains(InstFlags::NUW) {
                let overflow = if inst.op == Opcode::Add {
                    if w == 128 {
                        ua.checked_add(ub).is_none()
                    } else {
                        ua + ub > mask_bits(u128::MAX, w)
                    }
                } else {
                    ua < ub
                };
                if overflow {
                    return None;
                }
            }
            if inst.flags.contains(InstFlags::NSW) {
                let sa = sign_extend_bits(ua, w);
                let sb = sign_extend_bits(ub, w);
                let sr = sign_extend_bits(res, w);
                let ok = if inst.op == Opcode::Add {
                    sa.checked_add(sb) == Some(sr)
                } else {
                    sa.checked_sub(sb) == Some(sr)
                };
                if !ok {
                    return None;
                }
            }
            Some((res, w))
        }
        Opcode::ICmp if ops.len() >= 2 && meta.ty == wz_ir::TypeId::I1 => {
            let cmp_pred = ICmpPred::from_u16(inst.aux)?;
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            if func.value_type(lhs) == Some(wz_ir::TypeId::PTR)
                && func.value_type(rhs) == Some(wz_ir::TypeId::PTR)
                && matches!(cmp_pred, ICmpPred::Eq | ICmpPred::Ne)
            {
                let ln = ptr_nullness_along_pred(func, m, pred, p_term, lhs, depth + 1, true);
                let rn = ptr_nullness_along_pred(func, m, pred, p_term, rhs, depth + 1, true);
                let eq_res = match (ln, rn) {
                    (Some(true), Some(true)) => Some(true),
                    (Some(true), Some(false)) | (Some(false), Some(true)) => Some(false),
                    _ => None,
                };
                if let Some(is_eq) = eq_res {
                    let res = if cmp_pred == ICmpPred::Eq {
                        is_eq
                    } else {
                        !is_eq
                    };
                    return Some((u128::from(res), 1));
                }
                return None;
            }
            let (a, wa) = const_along_pred_with_term(func, m, pred, p_term, lhs, depth + 1)?;
            let (b, wb) = const_along_pred_with_term(func, m, pred, p_term, rhs, depth + 1)?;
            if wa != wb {
                return None;
            }
            let ua = mask_bits(a, wa);
            let ub = mask_bits(b, wa);
            let sa = sign_extend_bits(ua, wa);
            let sb = sign_extend_bits(ub, wa);
            let res = match cmp_pred {
                ICmpPred::Eq => ua == ub,
                ICmpPred::Ne => ua != ub,
                ICmpPred::Ult => ua < ub,
                ICmpPred::Ule => ua <= ub,
                ICmpPred::Ugt => ua > ub,
                ICmpPred::Uge => ua >= ub,
                ICmpPred::Slt => sa < sb,
                ICmpPred::Sle => sa <= sb,
                ICmpPred::Sgt => sa > sb,
                ICmpPred::Sge => sa >= sb,
            };
            Some((u128::from(res), 1))
        }
        _ => None,
    }
}

fn is_const_null_ptr(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.ty != wz_ir::TypeId::PTR || meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    func.insts
        .get(meta.def as usize)
        .is_some_and(|i| i.op == Opcode::ConstZero)
}

fn branch_arm_ptr_nullness_for(
    func: &Function,
    m: BlockId,
    p_term: Option<&Inst>,
    v: ValueId,
) -> Option<bool> {
    let pt = p_term?;
    if pt.op != Opcode::Branch {
        return None;
    }
    let p_ops = func.inst_raw_operands(pt);
    if p_ops.len() < 3 {
        return None;
    }
    let bc = ValueId::new(p_ops[0]);
    let t_bb = BlockId::new(p_ops[1]);
    let f_bb = BlockId::new(p_ops[2]);
    let arm_true = if t_bb == m && f_bb != m {
        true
    } else if f_bb == m && t_bb != m {
        false
    } else {
        return None;
    };
    let cm = func.value_meta(bc)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts.get(cm.def as usize)?;
    if ci.op != Opcode::ICmp {
        return None;
    }
    let cmp_pred = ICmpPred::from_u16(ci.aux)?;
    let cops = func.inst_raw_operands(ci);
    if cops.len() < 2 {
        return None;
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let compares_v_to_null =
        (cl == v && is_const_null_ptr(func, cr)) || (cr == v && is_const_null_ptr(func, cl));
    if !compares_v_to_null {
        return None;
    }
    match cmp_pred {
        ICmpPred::Eq => Some(arm_true),
        ICmpPred::Ne => Some(!arm_true),
        _ => None,
    }
}

/// Evaluates whether a `PTR`-typed value `v` is guaranteed null (`Some(true)`) or guaranteed
/// non-null (`Some(false)`) along incoming edge `pred -> m`.
/// `allow_m_phi` is disabled after peeling a `Phi` in `m` so loop-carried `Phi` swaps never
/// conflate the previous iteration's value with the current incoming edge.
fn ptr_nullness_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    p_term: Option<&Inst>,
    v: ValueId,
    depth: u32,
    allow_m_phi: bool,
) -> Option<bool> {
    if depth > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.ty != wz_ir::TypeId::PTR || is_undef_or_poison_val(func, v) {
        return None;
    }
    if meta.flags.contains(ValueFlags::NON_NULL) {
        return Some(false);
    }
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return branch_arm_ptr_nullness_for(func, m, p_term, v);
    }
    let def_iid = InstId::new(meta.def);
    let inst = func.insts.get(def_iid.index())?;
    if inst.op == Opcode::ConstZero {
        return Some(true);
    }
    if matches!(inst.op, Opcode::AddrOfSlot | Opcode::AddrOfGlobal) {
        return Some(false);
    }
    let def_bb = func.inst_links.get(def_iid.index())?.block;
    let ops = func.inst_raw_operands(inst);
    if def_bb == m {
        match inst.op {
            Opcode::Phi if allow_m_phi && pred != m => {
                let mut inc_v = None;
                func.for_each_phi_incoming(inst, |p, val| {
                    if inc_v.is_none() && p == pred {
                        inc_v = Some(val);
                    }
                });
                let inc_v = inc_v?;
                return ptr_nullness_along_pred(func, m, pred, p_term, inc_v, depth + 1, false);
            }
            Opcode::Select if ops.len() >= 3 => {
                let (cb, _) = const_along_pred_with_term(
                    func,
                    m,
                    pred,
                    p_term,
                    ValueId::new(ops[0]),
                    depth + 1,
                )?;
                let chosen = if (cb & 1) != 0 {
                    ValueId::new(ops[1])
                } else {
                    ValueId::new(ops[2])
                };
                return ptr_nullness_along_pred(
                    func,
                    m,
                    pred,
                    p_term,
                    chosen,
                    depth + 1,
                    allow_m_phi,
                );
            }
            Opcode::Bitcast if !ops.is_empty() => {
                return ptr_nullness_along_pred(
                    func,
                    m,
                    pred,
                    p_term,
                    ValueId::new(ops[0]),
                    depth + 1,
                    allow_m_phi,
                );
            }
            _ => {}
        }
    } else if inst.op == Opcode::Bitcast
        && !ops.is_empty()
        && let Some(n) = ptr_nullness_along_pred(
            func,
            m,
            pred,
            p_term,
            ValueId::new(ops[0]),
            depth + 1,
            false,
        )
    {
        return Some(n);
    }
    branch_arm_ptr_nullness_for(func, m, p_term, v)
}

fn block_has_eh_pad(func: &Function, bb: BlockId) -> bool {
    func.block_insts(bb)
        .any(|iid| func.insts[iid.index()].op.is_eh_pad())
}

fn value_dominates_pred_end(
    func: &Function,
    dom: &DomTree,
    val: ValueId,
    pred: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    if def_iid.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_iid.index()].block;
    if def_bb.is_invalid() {
        return false;
    }
    // Conservatively skip Invoke-defined values across threaded edges.
    if func.insts[def_iid.index()].op == Opcode::Invoke {
        return false;
    }
    dom.dominates(def_bb, pred)
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        AsmOperandKind, CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
        Opcode, TargetSpec, TypeId,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::OptPipelineConfig;

    #[test]
    fn cfg_simplify_prunes_unreachable_merges_chain_and_selects_diamond() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "diamond_and_dead",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            let bb_m = fb.create_block();
            let bb_dead = fb.create_block();
            let cond = fb.param(0);
            let x = fb.param(1);

            fb.switch_to_block(bb0);
            fb.set_branch_weight(bb0, 50, 50);
            fb.branch(cond, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let c1 = fb.const_int(TypeId::I64, 10);
            let v1 = fb.binop(Opcode::Add, InstFlags::NSW, x, c1);
            fb.jump(bb_m);

            fb.switch_to_block(bb_f);
            let c2 = fb.const_int(TypeId::I64, 20);
            let v2 = fb.sub(x, c2);
            fb.jump(bb_m);

            fb.switch_to_block(bb_m);
            let (_, phi) = fb.phi(TypeId::I64, &[(bb_t, v1), (bb_f, v2), (bb_dead, x)]);
            fb.ret(&[phi]);

            fb.switch_to_block(bb_dead);
            fb.jump(bb_m);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());

        for cond_bit in [0u128, 1u128] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::int(cond_bit, 1), InterpValue::int(50, 64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass");

            let f = after.defined_func(fid).unwrap();
            assert_eq!(f.blocks.len(), 1, "diamond + dead block should collapse into 1 block");
            let has_select = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select);
            assert!(has_select, "pure diamond should lower to Select");
        }
    }

    #[test]
    fn cfg_simplify_threads_correlated_branch_across_phi() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "thread_phi",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_a = fb.create_block();
            let bb_b = fb.create_block();
            let bb_m = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            let cond = fb.param(0);
            let x = fb.param(1);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb_a, bb_b);

            fb.switch_to_block(bb_a);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.jump(bb_m);

            fb.switch_to_block(bb_b);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(bb_m);

            fb.switch_to_block(bb_m);
            let (_, p) = fb.phi(TypeId::I64, &[(bb_a, c0), (bb_b, c1)]);
            let z = fb.const_int(TypeId::I64, 0);
            let is_z = fb.icmp(ICmpPred::Eq, p, z);
            fb.branch(is_z, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let r1 = fb.add(x, x);
            fb.ret(&[r1]);

            fb.switch_to_block(bb_f);
            let k = fb.const_int(TypeId::I64, 7);
            let r2 = fb.add(x, k);
            fb.ret(&[r2]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());

        for cond_bit in [0u128, 1u128] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::int(cond_bit, 1), InterpValue::int(11, 64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass");

            let f = after.defined_func(fid).unwrap();
            // After threading bb_a -> bb_t and bb_b -> bb_f, bb_m is dead and pruned!
            assert!(
                f.blocks.len() <= 3,
                "correlated phi branch block should be threaded away, got {} blocks",
                f.blocks.len()
            );
        }
    }

    #[test]
    fn cfg_simplify_preserves_invoke_landingpad_and_collapses_normal_chain() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let pers = mb.declare_extern(
            "__gxx_personality_v0",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let callee = mb.declare_function("leaf", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(callee);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c = fb.const_int(TypeId::I64, 42);
            fb.ret(&[c]);
            fb.finish();
        }

        let mut meta = wz_ir::FunctionMeta::new(TargetSpec::host().features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "eh_caller",
            wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_norm = fb.create_block();
            let bb_next = fb.create_block();
            let bb_lpad = fb.create_block();

            fb.switch_to_block(bb0);
            let (_, inv_val) = fb.invoke(callee, &[], TypeId::I64, bb_norm, bb_lpad, None, None);
            let inv_val = inv_val.unwrap();

            fb.switch_to_block(bb_norm);
            fb.jump(bb_next);

            fb.switch_to_block(bb_next);
            let one = fb.const_int(TypeId::I64, 1);
            let res = fb.add(inv_val, one);
            fb.ret(&[res]);

            fb.switch_to_block(bb_lpad);
            let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(lpad_ty, pers, true, vec![]);
            fb.resume(exn);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        let after = diff_check_pass(
            &module,
            &CfgSimplifyPass,
            fid,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("EH invoke + landingpad must remain valid after CFG simplification");

        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.blocks.len(),
            3,
            "bb_norm -> bb_next merges while bb0 (invoke) and bb_lpad (landingpad) remain intact"
        );
    }

    #[test]
    fn prune_dead_cleanup_pad_and_nested_chain() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "dead_nested_cleanup_pads",
            wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_inner = fb.create_block();
            let bb_outer = fb.create_block();

            fb.switch_to_block(bb0);
            let v = fb.const_int(TypeId::I64, 7);
            fb.ret(&[v]);

            // Orphaned inner CleanupPad -> CleanupRet targeting outer CleanupPad.
            fb.switch_to_block(bb_inner);
            let (_, tok_inner) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(tok_inner, Some(bb_outer));

            // Outer CleanupPad only reachable from orphaned inner CleanupPad.
            fb.switch_to_block(bb_outer);
            let (_, tok_outer) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(tok_outer, None);
            fb.finish();
        }
        let mut module = mb.finish();
        assert!(
            wz_ir::verify_module(&module).is_err(),
            "orphaned CleanupPad must fail verifier before pruning"
        );

        let f = module.defined_func_mut(fid).unwrap();
        let remap = prune_dead_blocks_and_eh_pads(f).expect("dead cleanup pads should be pruned");
        assert_eq!(f.blocks.len(), 1, "only bb0 should remain");
        assert_eq!(
            f.meta.personality, None,
            "stale personality must be cleared when all EH pads are pruned"
        );
        assert!(remap[0].is_valid());
        assert!(remap[1].is_invalid());
        assert!(remap[2].is_invalid());
        wz_ir::verify_module(&module).expect("module must verify after dead CleanupPad pruning");
        let encoded = wz_ir::encode_module(&module);
        let decoded = wz_ir::decode_module(&encoded)
            .expect("pruned module must round-trip through WZIR codec with no stale BlockIds");
        wz_ir::verify_module(&decoded).expect("decoded pruned module must verify");
    }

    #[test]
    fn prune_dead_cleanup_pad_targeting_live_outer_cleanup_pad_with_phi() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "dead_pad_into_live_outer",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_dead = fb.create_block();
            let bb_outer = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_outer, None, None);

            fb.switch_to_block(bb_ok);
            fb.ret(&[]);

            // Dead inner CleanupPad that unwinds into live `bb_outer`.
            fb.switch_to_block(bb_dead);
            let (_, dead_tok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(dead_tok, Some(bb_outer));

            // Live outer CleanupPad with a Phi referencing both bb0 and bb_dead.
            fb.switch_to_block(bb_outer);
            let (_, _phi) = fb.phi(TypeId::I64, &[(bb0, c1), (bb_dead, c2)]);
            let (_, outer_tok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(outer_tok, None);
            fb.finish();
        }
        let mut module = mb.finish();
        assert!(
            wz_ir::verify_module(&module).is_err(),
            "dead CleanupPad must fail verifier before pruning"
        );

        let f = module.defined_func_mut(fid).unwrap();
        let remap = prune_dead_blocks_and_eh_pads(f).expect("dead pad must be pruned");
        assert_eq!(f.blocks.len(), 3, "bb0, bb_ok, bb_outer must remain");
        assert!(remap[bb_dead_idx(2)].is_invalid());
        wz_ir::verify_module(&module)
            .expect("live outer CleanupPad and updated Phi must verify cleanly");
    }

    fn bb_dead_idx(i: usize) -> usize {
        i
    }

    #[test]
    fn prune_dead_catchswitch_and_catchpad_updates_live_merge_phi() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "dead_catchswitch",
            wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_merge = fb.create_block();
            let bb_cs = fb.create_block();
            let bb_cp = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 10);
            let c2 = fb.const_int(TypeId::I64, 20);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_cs);
            let (_, sw_tok) = fb.catch_switch(None, vec![bb_cp], None);

            fb.switch_to_block(bb_cp);
            let (_, cp_tok) = fb.catch_pad(sw_tok, &[]);
            fb.catch_ret(cp_tok, bb_merge);

            fb.switch_to_block(bb_merge);
            let (_, merged) = fb.phi(TypeId::I64, &[(bb0, c1), (bb_cp, c2)]);
            fb.ret(&[merged]);
            fb.finish();
        }
        let mut module = mb.finish();
        assert!(wz_ir::verify_module(&module).is_err());

        let f = module.defined_func_mut(fid).unwrap();
        prune_dead_blocks_and_eh_pads(f).expect("dead CatchSwitch and CatchPad must be pruned");
        assert_eq!(f.blocks.len(), 2);
        wz_ir::verify_module(&module).expect("module must verify cleanly after pruning CatchSwitch");
        let encoded = wz_ir::encode_module(&module);
        let decoded = wz_ir::decode_module(&encoded)
            .expect("pruned CatchSwitch module must round-trip through WZIR codec");
        wz_ir::verify_module(&decoded).expect("decoded pruned CatchSwitch module must verify");
    }

    #[test]
    fn cfg_simplify_constant_branch_orphans_invoke_and_cleanup_pad() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "const_br_dead_invoke",
            wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_ret = fb.create_block();
            let bb_inv = fb.create_block();
            let bb_norm = fb.create_block();
            let bb_pad = fb.create_block();

            fb.switch_to_block(bb0);
            let c_true = fb.const_int(TypeId::I1, 1);
            fb.branch(c_true, bb_ret, bb_inv);

            fb.switch_to_block(bb_ret);
            let v = fb.const_int(TypeId::I64, 99);
            fb.ret(&[v]);

            fb.switch_to_block(bb_inv);
            fb.invoke(may_throw, &[], TypeId::VOID, bb_norm, bb_pad, None, None);

            fb.switch_to_block(bb_norm);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);

            fb.switch_to_block(bb_pad);
            let (_, ptok) = fb.cleanup_pad(None, &[]);
            fb.cleanup_ret(ptok, None);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).expect("initial module is valid");

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut analyses = crate::pipeline::FunctionAnalysisCache::new();
        crate::pipeline::OptPipeline::run_single_function_pass(
            &CfgSimplifyPass,
            &mut module,
            fid,
            &cfg,
            &mut analyses,
        )
        .expect("CfgSimplifyPass must fold branch and prune dead Invoke + CleanupPad");

        let f = module.defined_func(fid).unwrap();
        assert_eq!(f.blocks.len(), 1, "only merged entry/return block should remain");
        wz_ir::verify_module(&module).expect("pruned module must verify");
    }

    #[test]
    fn full_opt_pipeline_handles_multi_output_token_inline_asm_and_inlining() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut callee_meta = wz_ir::FunctionMeta::new(target.features);
        callee_meta.always_inline = true;
        let callee = mb.declare_function_with_meta(
            "asm4_helper",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            callee_meta,
        );
        {
            let mut fb = mb.build_function(callee);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p0 = fb.param(0);
            let tok = fb
                .inline_asm(
                    wz_ir::AsmData {
                        template: "/* {0} {1} {2} {3} */".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::InOut {
                                constraint: "reg".to_owned(),
                                in_value: p0,
                                out_ty: TypeId::I64,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                        options: wz_ir::AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            ..wz_ir::AsmOptions::default()
                        },
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let a = fb.extract_result(tok, 0);
            let b = fb.extract_result(tok, 1);
            let c = fb.extract_result(tok, 2);
            let d = fb.extract_result(tok, 3);
            // Duplicate extract of index 0 to also exercise GVN over token ExtractResult.
            let a_dup = fb.extract_result(tok, 0);
            let d64 = fb.cast(Opcode::ZExt, d, TypeId::I64);
            let s1 = fb.add(a, b);
            let s2 = fb.add(c, d64);
            let s3 = fb.add(s1, s2);
            let res = fb.add(s3, a_dup);
            fb.ret(&[res]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "asm4_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p0 = fb.param(0);
            let r = fb.call(callee, &[p0], TypeId::I64, None, None);
            fb.ret(&[r.unwrap()]);
            fb.finish();
        }

        let mut module = mb.finish();
        wz_ir::verify_module(&module).expect("initial multi-output asm module valid");

        let mut pipe = crate::pipeline::OptPipeline::for_level(OptLevel::Default, target);
        pipe.config_mut().verify_each = true;
        pipe.run_module(&mut module, None)
            .expect("full O2 pipeline with verify_each must pass on TOKEN multi-output InlineAsm");

        // Callee should have been inlined into caller, preserving the TOKEN InlineAsm and its live outputs.
        let caller_fn = module.defined_func(caller).unwrap();
        let has_inline_asm = (0..caller_fn.blocks.len()).any(|bi| {
            caller_fn
                .block_insts(BlockId::from_usize(bi))
                .any(|iid| caller_fn.insts[iid.index()].op == Opcode::InlineAsm)
        });
        assert!(
            has_inline_asm,
            "inlined multi-output TOKEN InlineAsm must stay live in caller"
        );
    }

    #[test]
    fn prune_dead_blocks_clears_stale_personality_without_pruning() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::Aapcs64),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "eh_free_with_stale_pers",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }

        let mut module = mb.finish();
        let f = module.defined_func_mut(fid).unwrap();
        assert_eq!(f.meta.personality, Some(pers));
        assert!(prune_dead_blocks_and_eh_pads(f).is_none());
        assert_eq!(
            f.meta.personality, None,
            "EH-free function must have stale meta.personality cleared even when 0 blocks pruned"
        );
        wz_ir::verify_module(&module).unwrap();
    }

    #[test]
    fn cfg_simplify_threads_full_phi_merge_branch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "option_tag_merge",
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (len, val, ptr) = (fb.param(0), fb.param(1), fb.param(2));
            let b: Vec<_> = (0..6).map(|_| fb.create_block()).collect();

            fb.switch_to_block(b[0]);
            let z = fb.const_int(TypeId::I64, 0);
            let c1_8 = fb.const_int(TypeId::I8, 1);
            let c0_8 = fb.const_int(TypeId::I8, 0);
            let c7 = fb.const_int(TypeId::I64, 7);
            let empty = fb.icmp(ICmpPred::Eq, len, z);
            fb.branch(empty, b[1], b[2]);

            fb.switch_to_block(b[1]);
            fb.store(ptr, val, 8);
            let plus7 = fb.binop(Opcode::Add, InstFlags::NONE, val, c7);
            fb.jump(b[3]);

            fb.switch_to_block(b[2]);
            let loaded = fb.load(ptr, TypeId::I64, 8);
            let doubled = fb.binop(Opcode::Add, InstFlags::NONE, loaded, val);
            fb.jump(b[3]);

            // Pure tag+payload Phi merge that immediately dispatches on the tag.
            fb.switch_to_block(b[3]);
            let (_, tag) = fb.phi(TypeId::I8, &[(b[1], c0_8), (b[2], c1_8)]);
            let (_, payload) = fb.phi(TypeId::I64, &[(b[1], plus7), (b[2], doubled)]);
            let is_some = fb.cast(Opcode::Trunc, tag, TypeId::I1);
            fb.branch(is_some, b[4], b[5]);

            fb.switch_to_block(b[4]);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, payload, c7);
            fb.ret(&[out]);

            fb.switch_to_block(b[5]);
            fb.ret(&[payload]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).unwrap();

        let mut pipe = crate::pipeline::OptPipeline::empty(
            crate::pipeline::OptPipelineConfig::for_level(OptLevel::Default, target),
        );
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        let has_trunc = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Trunc)
        });
        assert!(!has_trunc, "full Phi+Trunc+Branch merge should thread away");
    }

    #[test]
    fn cfg_simplify_lowers_two_outcome_switch_to_bit_test() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "is_json_ws",
            vec![TypeId::I8, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let (ch, ptr) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let ws_bb = fb.create_block();
            let other_bb = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                ch,
                other_bb,
                vec![
                    (u128::from(b' '), ws_bb),
                    (u128::from(b'\t'), ws_bb),
                    (u128::from(b'\n'), ws_bb),
                    (u128::from(b'\r'), ws_bb),
                ],
            );

            fb.switch_to_block(ws_bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.store(ptr, c1, 8);
            fb.ret(&[c1]);

            fb.switch_to_block(other_bb);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.store(ptr, c0, 8);
            fb.ret(&[c0]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).unwrap();

        let mut pipe = crate::pipeline::OptPipeline::empty(
            crate::pipeline::OptPipelineConfig::for_level(OptLevel::Aggressive, target),
        );
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let term = f.insts[f.blocks[0].last_inst.index()];
        assert_eq!(term.op, Opcode::Branch, "2-outcome switch must lower to bit-test Branch");
        let has_lshr = f
            .block_insts(BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::LShr);
        assert!(has_lshr, "bit-test lowering must emit LShr on 64-bit mask");
    }

    #[test]
    fn cfg_simplify_bit_test_skips_sub_when_max_under_64_and_keeps_sub_otherwise() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = crate::pipeline::OptPipelineConfig::for_level(OptLevel::Default, target);

        let check_case = |name: &str,
                          ty: TypeId,
                          keys: &[u128],
                          expect_sub: bool,
                          inputs: &[u128]| {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(name, vec![ty], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(fid);
                let ch = fb.param(0);
                let entry = fb.create_block();
                let hit_bb = fb.create_block();
                let miss_bb = fb.create_block();

                fb.switch_to_block(entry);
                let cases = keys.iter().map(|&k| (k, hit_bb)).collect();
                fb.switch(ch, miss_bb, cases);

                fb.switch_to_block(hit_bb);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.ret(&[c1]);

                fb.switch_to_block(miss_bb);
                let c0 = fb.const_int(TypeId::I64, 0);
                fb.ret(&[c0]);
                fb.finish();
            }
            let before = mb.finish();
            wz_ir::verify_module(&before).unwrap();

            let mut after = before.clone();
            let mut analyses = FunctionAnalysisCache::default();
            SwitchBitTestPass
                .run(after.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
                .expect("SwitchBitTestPass must succeed");
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            let term = f.insts[f.blocks[0].last_inst.index()];
            assert_eq!(term.op, Opcode::Branch, "{name}: must lower to Branch");
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::LShr),
                "{name}: must emit LShr"
            );
            let has_sub = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Sub);
            assert_eq!(
                has_sub, expect_sub,
                "{name}: unexpected Sub presence (got {has_sub}, expected {expect_sub})"
            );

            let bits = ty.int_bits().unwrap();
            let mut interp_before = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let mut interp_after = wz_ir::Interpreter::new(&after, InterpConfig::default());
            for &x in inputs {
                let arg = InterpValue::int(x, bits);
                let out_b = interp_before.run(fid, std::slice::from_ref(&arg)).unwrap();
                let out_a = interp_after.run(fid, &[arg]).unwrap();
                assert_eq!(out_b.status, out_a.status, "{name}: mismatch for x={x}");
            }
        };

        let all_u8: Vec<u128> = (0u128..=255).collect();
        // `wz_delimiters`: {0x0a, 0x2c, 0x3a} -> max_v = 58 < 64, must skip Sub.
        check_case("delims_u8", TypeId::I8, &[10, 44, 58], false, &all_u8);
        // Boundary `max_v == 63`: span == 64, still skips Sub and stays poison-free.
        check_case("max63_u8", TypeId::I8, &[0, 1, 63], false, &all_u8);
        // Boundary `max_v == 64`: must keep Sub(x64, min_v).
        check_case("max64_u8", TypeId::I8, &[10, 44, 64], true, &all_u8);
        // Negative signed i8 keys {-3, -2, -1} (masked: 253..=255): must keep Sub(x64, 253).
        check_case(
            "neg_i8",
            TypeId::I8,
            &[(-3i8 as u8) as u128, (-2i8 as u8) as u128, (-1i8 as u8) as u128],
            true,
            &all_u8,
        );
        // i64 switch on {10, 44, 58}: skips Sub and still rejects -1i64 (u64::MAX).
        check_case(
            "delims_i64",
            TypeId::I64,
            &[10, 44, 58],
            false,
            &[0, 9, 10, 43, 44, 57, 58, 59, 63, 64, 255, u128::from(u64::MAX)],
        );
    }

    #[test]
    fn cfg_simplify_threads_option_u8_select_peek_diamond_parse_decimal() {
        // Models `serde_json::de::Deserializer::parse_decimal`:
        // loop checking `idx < len`, `pred_some` loads `b = ptr[idx]`, `pred_none` yields `(0, undef)`,
        // merge `M` computes `val = select(phi_disc, phi_val, 0)`, `digit = val - 0x30`,
        // `is_digit = digit <=u 9`, branching to `digit_bb` (which uses `digit`!) vs `exit_bb`.
        // Threading `pred_none -> exit_bb` collapses `M`'s Phis to constants so `Select` vanishes!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let digits_buf = mb.add_data(
            "DEC_DIGITS",
            1,
            wz_ir::DataSection::Rodata,
            b"12345x".to_vec(),
        );
        let kernel = mb.declare_function(
            "parse_decimal_peek",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);

            let entry = fb.create_block();
            let loop_hdr = fb.create_block();
            let pred_some = fb.create_block();
            let pred_none = fb.create_block();
            let merge_m = fb.create_block();
            let digit_bb = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let z64 = fb.const_zero(TypeId::I64);
            let one64 = fb.const_int(TypeId::I64, 1);
            let ten64 = fb.const_int(TypeId::I64, 10);
            let c1_1 = fb.const_int(TypeId::I1, 1);
            let c0_1 = fb.const_zero(TypeId::I1);
            let c0_8 = fb.const_zero(TypeId::I8);
            let undef_8 = fb.const_undef(TypeId::I8);
            let c30_8 = fb.const_int(TypeId::I8, 0x30);
            let c9_8 = fb.const_int(TypeId::I8, 9);
            fb.jump(loop_hdr);

            fb.switch_to_block(loop_hdr);
            let (idx_id, idx) = fb.phi(TypeId::I64, &[(entry, z64)]);
            let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, z64)]);
            let has = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(has, pred_some, pred_none);

            fb.switch_to_block(pred_some);
            let p = fb.ptr_offset(ptr, idx);
            let b = fb.load(p, TypeId::I8, 1);
            fb.jump(merge_m);

            fb.switch_to_block(pred_none);
            fb.jump(merge_m);

            fb.switch_to_block(merge_m);
            let (_, phi_disc) = fb.phi(TypeId::I1, &[(pred_some, c1_1), (pred_none, c0_1)]);
            let (_, phi_val) = fb.phi(TypeId::I8, &[(pred_some, b), (pred_none, undef_8)]);
            let val = fb.select(phi_disc, phi_val, c0_8);
            let digit = fb.binop(Opcode::Sub, InstFlags::NONE, val, c30_8);
            let is_digit = fb.icmp(ICmpPred::Ule, digit, c9_8);
            fb.branch(is_digit, digit_bb, exit_bb);

            fb.switch_to_block(digit_bb);
            let d64 = fb.cast(Opcode::ZExt, digit, TypeId::I64);
            let acc10 = fb.mul(acc, ten64);
            let acc_next = fb.add(acc10, d64);
            let idx_next = fb.add(idx, one64);
            fb.add_phi_incoming(idx_id, digit_bb, idx_next);
            fb.add_phi_incoming(acc_id, digit_bb, acc_next);
            fb.jump(loop_hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver_parse_dec",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(digits_buf);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for test_len in [0i64, 1, 3, 5, 6] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                driver,
                &[InterpValue::i64(test_len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("parse_decimal Option<u8> select diamond threading must preserve semantics");

            let kfn = after.defined_func(kernel).unwrap();
            // After threading `pred_none -> exit_bb`, `merge_m` merges into `pred_some` and
            // `phi_disc` simplifies to constant `1`, so zero I1 Phis remain!
            let has_i1_phi = (0..kfn.blocks.len()).any(|bi| {
                kfn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    let inst = kfn.insts[iid.index()];
                    inst.op == Opcode::Phi && kfn.value_type(inst.result) == Some(TypeId::I1)
                })
            });
            assert!(
                !has_i1_phi,
                "Option<u8> discriminant Phi should collapse after threading pred_none -> exit_bb"
            );
        }
    }

    #[test]
    fn cfg_simplify_rejects_loop_header_threading_that_breaks_backedge_phi_dominance() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_hdr_backedge_phi",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let limit = fb.param(0);
            let pred = fb.create_block();
            let hdr_m = fb.create_block();
            let tgt = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pred);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr_m);

            fb.switch_to_block(hdr_m);
            let (p_id, p) = fb.phi(TypeId::I64, &[(pred, zero)]);
            let next = fb.add(p, one);
            let is_zero = fb.icmp(ICmpPred::Eq, p, zero);
            fb.branch(is_zero, tgt, exit);

            fb.switch_to_block(tgt);
            let check = fb.icmp(ICmpPred::Ult, zero, limit);
            fb.branch(check, latch, exit);

            fb.switch_to_block(latch);
            fb.add_phi_incoming(p_id, latch, next);
            fb.jump(hdr_m);

            fb.switch_to_block(exit);
            let (_, res) = fb.phi(TypeId::I64, &[(hdr_m, p), (tgt, limit)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for lim in [0i64, 1, 5] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::i64(lim)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("loop header threading must not break backedge Phi dominance");
            wz_ir::verify_function(&after, fid).expect("post-pass IR must verify");
        }
    }

    #[test]
    fn cfg_simplify_threads_and_mask_merge_inside_enclosing_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_inner_option_and_merge",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p_zero, merge, cont_bb, done_bb);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            p_zero = fb.create_block();
            let p_one = fb.create_block();
            merge = fb.create_block();
            cont_bb = fb.create_block();
            done_bb = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let zero_i8 = fb.const_zero(TypeId::I8);
            let one_i8 = fb.const_int(TypeId::I8, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, p_zero, p_one);

            fb.switch_to_block(p_zero);
            fb.jump(merge);

            fb.switch_to_block(p_one);
            fb.jump(merge);

            // Merge inside enclosing loop testing `ICmp(Ne, And(phi_i8, 1), 0)`.
            fb.switch_to_block(merge);
            let (_, tag) = fb.phi(TypeId::I8, &[(p_zero, zero_i8), (p_one, one_i8)]);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, tag, one_i8);
            let nz = fb.icmp(ICmpPred::Ne, masked, zero_i8);
            fb.branch(nz, done_bb, cont_bb);

            fb.switch_to_block(cont_bb);
            let next = fb.add(i, one);
            fb.add_phi_incoming(i_phi, cont_bb, next);
            fb.jump(hdr);

            fb.switch_to_block(done_bb);
            fb.ret(&[i]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for nv in [0i64, 1, 4] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::i64(nv)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("inner-loop merge threading must preserve semantics");
            wz_ir::verify_function(&after, fid).expect("post-pass IR must verify");
            let f = after.defined_func(fid).unwrap();
            let cinfo = CfgInfo::compute(f);
            let _ = (p_zero, cont_bb, done_bb);
            assert!(
                !cinfo.is_reachable(merge),
                "inner-loop And(phi, 1) merge block must be threaded and pruned"
            );
        }
    }

    #[test]
    fn cfg_simplify_threads_result_option_two_stage_merge() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "result_option_two_stage",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p_err, p_none, p_some, err_bb, some_bb, none_bb);
        {
            let mut fb = mb.build_function(fid);
            let kind = fb.param(0);
            let payload = fb.param(1);
            let entry = fb.create_block();
            p_none = fb.create_block();
            p_some = fb.create_block();
            p_err = fb.create_block();
            let m_res = fb.create_block();
            let ok_bb = fb.create_block();
            err_bb = fb.create_block();
            some_bb = fb.create_block();
            none_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_zero(TypeId::I64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c0_i8 = fb.const_zero(TypeId::I8);
            let c1_i8 = fb.const_int(TypeId::I8, 1);
            let c99 = fb.const_int(TypeId::I64, 99);
            fb.switch(kind, p_err, vec![(0, p_none), (1, p_some)]);

            fb.switch_to_block(p_none);
            fb.jump(m_res);

            fb.switch_to_block(p_some);
            fb.jump(m_res);

            fb.switch_to_block(p_err);
            fb.jump(m_res);

            // Stage 1 merge: Result<Option<i64>, ()>
            fb.switch_to_block(m_res);
            let (_, phi_err) = fb.phi(TypeId::I8, &[(p_none, c0_i8), (p_some, c0_i8), (p_err, c1_i8)]);
            let (_, phi_some) = fb.phi(TypeId::I8, &[(p_none, c0_i8), (p_some, c1_i8), (p_err, c0_i8)]);
            let (_, phi_val) = fb.phi(TypeId::I64, &[(p_none, c0), (p_some, payload), (p_err, c0)]);
            let is_err = fb.icmp(ICmpPred::Ne, phi_err, c0_i8);
            fb.branch(is_err, err_bb, ok_bb);

            // Stage 2 merge: Option<i64> (single pred `m_res`).
            fb.switch_to_block(ok_bb);
            let is_some = fb.icmp(ICmpPred::Ne, phi_some, c0_i8);
            fb.branch(is_some, some_bb, none_bb);

            fb.switch_to_block(err_bb);
            fb.ret(&[c99]);

            fb.switch_to_block(some_bb);
            let out = fb.add(phi_val, c1);
            fb.ret(&[out]);

            fb.switch_to_block(none_bb);
            fb.ret(&[c0]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        for (k, p) in [(0i64, 42), (1, 42), (2, 42)] {
            let after_cfg = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::i64(k), InterpValue::i64(p)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("Result<Option<T>, E> two-stage threading must preserve semantics");
            wz_ir::verify_function(&after_cfg, fid).expect("post-pass IR must verify");
            let _ = (p_err, p_none, p_some, err_bb, some_bb, none_bb);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(k), InterpValue::i64(p)],
                InterpConfig::default(),
            )
            .expect("post-cleanup IR must preserve semantics");
            wz_ir::verify_function(&after, fid).expect("post-cleanup IR must verify");
            let f = after.defined_func(fid).unwrap();
            let cinfo = CfgInfo::compute(f);
            let has_phi = cinfo.rpo().iter().any(|&b| {
                f.block_insts(b)
                    .any(|iid| f.insts[iid.index()].op == Opcode::Phi)
            });
            assert!(
                !has_phi,
                "both Result and Option tag Phis should collapse completely after 2-stage threading"
            );
        }
    }

    #[test]
    fn cfg_simplify_folds_sequential_unsigned_and_signed_range_checks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Unsigned range check: b'0'..=b'9' (48..=57) with Phi in exit block.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "is_digit",
                vec![TypeId::I8],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let (bb1, bb2, body, exit);
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                bb1 = fb.create_block();
                bb2 = fb.create_block();
                body = fb.create_block();
                exit = fb.create_block();

                fb.switch_to_block(bb1);
                let zero = fb.const_int(TypeId::I64, 0);
                let lo = fb.const_int(TypeId::I8, u128::from(b'0'));
                let c1 = fb.icmp(ICmpPred::Ult, x, lo);
                fb.branch(c1, exit, bb2);

                fb.switch_to_block(bb2);
                let hi = fb.const_int(TypeId::I8, u128::from(b'9'));
                let c2 = fb.icmp(ICmpPred::Ugt, x, hi);
                fb.branch(c2, exit, body);

                fb.switch_to_block(body);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);

                fb.switch_to_block(exit);
                let (_, pv) = fb.phi(TypeId::I64, &[(bb1, zero), (bb2, zero)]);
                fb.ret(&[pv]);
                fb.finish();
            }
            let module = mb.finish();
            for v in [0u8, 47, 48, 57, 58, 255] {
                let after = diff_check_pass(
                    &module,
                    &CfgSimplifyPass,
                    fid,
                    &[InterpValue::int(u128::from(v), 8)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("unsigned range fold must preserve semantics");
                wz_ir::verify_function(&after, fid).unwrap();
                let f = after.defined_func(fid).unwrap();
                assert_eq!(f.blocks.len(), 3, "bb2 must be folded and pruned");
                assert!(
                    f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::Sub),
                    "folded range check must emit Sub(x, lo)"
                );
            }
            let _ = (bb1, bb2, body, exit);
        }

        // Signed range check: -5..=3 on i8.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "in_signed_range",
                vec![TypeId::I8],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(bb1);
                let lo = fb.const_int(TypeId::I8, (-5i8 as u8) as u128);
                let c1 = fb.icmp(ICmpPred::Slt, x, lo);
                fb.branch(c1, exit, bb2);

                fb.switch_to_block(bb2);
                let hi = fb.const_int(TypeId::I8, 3);
                let c2 = fb.icmp(ICmpPred::Sgt, x, hi);
                fb.branch(c2, exit, body);

                fb.switch_to_block(body);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);

                fb.switch_to_block(exit);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);
                fb.finish();
            }
            let module = mb.finish();
            for v in [-128i8, -6, -5, 0, 3, 4, 127] {
                let after = diff_check_pass(
                    &module,
                    &CfgSimplifyPass,
                    fid,
                    &[InterpValue::int(u128::from(v as u8), 8)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("signed range fold must preserve semantics");
                wz_ir::verify_function(&after, fid).unwrap();
                let f = after.defined_func(fid).unwrap();
                assert_eq!(f.blocks.len(), 3, "signed bb2 must be folded and pruned");
            }
        }

        // Duplicate consecutive branch on identical ICmp (separately materialized constant).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "dup_inf_check",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();
                let inf_bb = fb.create_block();
                let fin_bb = fb.create_block();
                let k_inf = 0x7ff0_0000_0000_0000u64;

                fb.switch_to_block(bb1);
                let c_inf1 = fb.const_int(TypeId::I64, u128::from(k_inf));
                let eq1 = fb.icmp(ICmpPred::Eq, x, c_inf1);
                fb.branch(eq1, inf_bb, bb2);

                fb.switch_to_block(bb2);
                let c_inf2 = fb.const_int(TypeId::I64, u128::from(k_inf));
                let eq2 = fb.icmp(ICmpPred::Eq, x, c_inf2);
                fb.branch(eq2, inf_bb, fin_bb);

                fb.switch_to_block(inf_bb);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);

                fb.switch_to_block(fin_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
                fb.finish();
            }
            let module = mb.finish();
            for v in [0i64, 0x7ff0_0000_0000_0000i64, 42] {
                let after = diff_check_pass(
                    &module,
                    &CfgSimplifyPass,
                    fid,
                    &[InterpValue::i64(v)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("duplicate branch fold must preserve semantics");
                wz_ir::verify_function(&after, fid).unwrap();
                let f = after.defined_func(fid).unwrap();
                assert_eq!(f.blocks.len(), 3, "redundant duplicate branch block must be pruned");
            }
        }
    }

    #[test]
    fn cfg_simplify_forwards_dynamic_i1_through_zext_phi_merge() {
        // Models `SlimNeon<3>::find`:
        //   entry: branch(flag, pred1, pred2)
        //   pred1: c1 = icmp eq x, 7; z1 = zext(c1, i8); jump(m)
        //   pred2: one = const_int(i8, 1); jump(m)
        //   m:     p = phi([pred1: z1, pred2: one]); a = and(p, 1);
        //          cmp = icmp ne a, 0; branch(cmp, found, next)
        // Expect `pred1` -> `Branch(c1, found, next)`, `pred2` -> `Jump(found)`, `m` pruned!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "slim_neon_find_merge",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let flag = fb.param(0);
            let x = fb.param(1);
            let entry = fb.create_block();
            let pred1 = fb.create_block();
            let pred2 = fb.create_block();
            let m = fb.create_block();
            let found = fb.create_block();
            let next = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(flag, pred1, pred2);

            fb.switch_to_block(pred1);
            let seven = fb.const_int(TypeId::I64, 7);
            let c1 = fb.icmp(ICmpPred::Eq, x, seven);
            let z1 = fb.cast(Opcode::ZExt, c1, TypeId::I8);
            fb.jump(m);

            fb.switch_to_block(pred2);
            let one8 = fb.const_int(TypeId::I8, 1);
            fb.jump(m);

            fb.switch_to_block(m);
            let (_, p) = fb.phi(TypeId::I8, &[(pred1, z1), (pred2, one8)]);
            let mask1 = fb.const_int(TypeId::I8, 1);
            let a = fb.binop(Opcode::And, InstFlags::NONE, p, mask1);
            let zero8 = fb.const_int(TypeId::I8, 0);
            let cmp = fb.icmp(ICmpPred::Ne, a, zero8);
            fb.branch(cmp, found, next);

            fb.switch_to_block(found);
            let r1 = fb.const_int(TypeId::I64, 42);
            fb.ret(&[r1]);

            fb.switch_to_block(next);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);
            fb.finish();
        }
        let module = mb.finish();

        for (flag, x) in [(true, 7i64), (true, 9), (false, 7), (false, 9)] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::bool_val(flag), InterpValue::i64(x)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("dynamic i1 forwarding must preserve semantics");
            wz_ir::verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            // Merge block `m` must be eliminated (entry, pred1, pred2, found, next = 5 blocks,
            // and `pred2 -> found` may even fold further depending on simplification).
            let has_phi = (0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Phi)
            });
            assert!(!has_phi, "merge block Phi must be eliminated by i1 forwarding");
            let has_zext = (0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ZExt)
            });
            let pred1_branches_on_c1 = (0..f.blocks.len()).any(|bi| {
                let last = f.blocks[bi].last_inst;
                if last.is_invalid() || f.insts[last.index()].op != Opcode::Branch {
                    return false;
                }
                let cond = ValueId::new(f.inst_raw_operands(&f.insts[last.index()])[0]);
                f.value_meta(cond).is_some_and(|meta| {
                    !meta.flags.contains(ValueFlags::IS_PARAM)
                        && f.insts[meta.def as usize].op == Opcode::ICmp
                        && ICmpPred::from_u16(f.insts[meta.def as usize].aux) == Some(ICmpPred::Eq)
                })
            });
            assert!(
                pred1_branches_on_c1,
                "pred1 must branch directly on c1 = (x == 7), got zext={has_zext}"
            );
            let _ = has_zext;
        }
    }

    #[test]
    fn cfg_simplify_merges_pure_trap_and_unreachable_blocks_and_skips_o0() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "merge_pure_traps",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let entry = fb.create_block();
            let u1 = fb.create_block();
            let u2 = fb.create_block();
            let t_ovf1 = fb.create_block();
            let t_ovf2 = fb.create_block();
            let t_oob = fb.create_block();
            let ok = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                x,
                ok,
                vec![
                    (0, u1),
                    (1, u2),
                    (2, t_ovf1),
                    (3, t_ovf2),
                    (4, t_oob),
                ],
            );

            fb.switch_to_block(u1);
            fb.unreachable();

            fb.switch_to_block(u2);
            fb.unreachable();

            fb.switch_to_block(t_ovf1);
            fb.trap(wz_ir::TrapCode::Overflow);

            fb.switch_to_block(t_ovf2);
            fb.trap(wz_ir::TrapCode::Overflow);

            fb.switch_to_block(t_oob);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(ok);
            fb.ret(&[x]);
            fb.finish();
        }
        let module = mb.finish();
        wz_ir::verify_module(&module).unwrap();

        // `-O0` must keep all 7 blocks distinct.
        let mut o0 = module.clone();
        let cfg_o0 = OptPipelineConfig::for_level(OptLevel::None, target);
        CfgSimplifyPass
            .run(
                o0.defined_func_mut(fid).unwrap(),
                None,
                &cfg_o0,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&o0, fid).unwrap();
        assert_eq!(o0.defined_func(fid).unwrap().blocks.len(), 7);

        // Optimized builds prune pure `Unreachable` arms (`u1`/`u2`) and merge `t_ovf1`/`t_ovf2`
        // while keeping `t_oob` distinct.
        let mut opt = module;
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                opt.defined_func_mut(fid).unwrap(),
                None,
                &cfg_opt,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&opt, fid).unwrap();
        let f = opt.defined_func(fid).unwrap();
        assert_eq!(f.blocks.len(), 4, "expected entry + ok + 1 overflow + 1 bounds");
        let unreachable_cnt = (0..f.blocks.len())
            .filter(|&bi| f.insts[f.blocks[bi].last_inst.index()].op == Opcode::Unreachable)
            .count();
        let trap_cnt = (0..f.blocks.len())
            .filter(|&bi| f.insts[f.blocks[bi].last_inst.index()].op == Opcode::Trap)
            .count();
        assert_eq!(unreachable_cnt, 0);
        assert_eq!(trap_cnt, 2);
    }

    #[test]
    fn cfg_simplify_merges_identical_panic_calls_with_zero_or_local_const_args() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic0 = mb.declare_extern(
            "panic_in_cleanup",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let panic0_other = mb.declare_extern(
            "panic_other",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let panic1 = mb.declare_extern(
            "panic_code",
            wz_ir::Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "merge_call_traps",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let entry = fb.create_block();
            let c0_a = fb.create_block();
            let c0_b = fb.create_block();
            let c0_diff = fb.create_block();
            let c1_a = fb.create_block();
            let c1_b = fb.create_block();
            let c1_diff = fb.create_block();
            let ok = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                x,
                ok,
                vec![
                    (0, c0_a),
                    (1, c0_b),
                    (2, c0_diff),
                    (3, c1_a),
                    (4, c1_b),
                    (5, c1_diff),
                ],
            );

            fb.switch_to_block(c0_a);
            fb.call(panic0, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(c0_b);
            fb.call(panic0, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(c0_diff);
            fb.call(panic0_other, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(c1_a);
            let k42_a = fb.const_int(TypeId::I64, 42);
            fb.call(panic1, &[k42_a], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(c1_b);
            let k42_b = fb.const_int(TypeId::I64, 42);
            fb.call(panic1, &[k42_b], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(c1_diff);
            let k99 = fb.const_int(TypeId::I64, 99);
            fb.call(panic1, &[k99], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(ok);
            fb.ret(&[x]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        // entry + ok + c0_a/b + c0_diff + c1_a/b + c1_diff = 6 blocks.
        assert_eq!(f.blocks.len(), 6);
        let call_blocks = (0..f.blocks.len())
            .filter(|&bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Call)
            })
            .count();
        assert_eq!(call_blocks, 4);
    }

    #[test]
    fn cfg_simplify_merges_cleanup_landing_pads_and_keeps_catch_and_used_separate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let panic_cleanup = mb.declare_extern(
            "panic_in_cleanup",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "merge_cleanup_lpads",
            wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
            meta,
        );
        let lp_pair = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let done = fb.create_block();
            let lp_clean_1 = fb.create_block();
            let lp_clean_2 = fb.create_block();
            let lp_catch = fb.create_block();
            let lp_used = fb.create_block();

            fb.switch_to_block(bb0);
            fb.invoke(may_throw, &[], TypeId::VOID, bb1, lp_clean_1, None, None);

            fb.switch_to_block(bb1);
            fb.invoke(may_throw, &[], TypeId::VOID, bb2, lp_clean_2, None, None);

            fb.switch_to_block(bb2);
            fb.invoke(may_throw, &[], TypeId::VOID, bb3, lp_catch, None, None);

            fb.switch_to_block(bb3);
            fb.invoke(may_throw, &[], TypeId::VOID, done, lp_used, None, None);

            fb.switch_to_block(done);
            fb.ret(&[]);

            fb.switch_to_block(lp_clean_1);
            fb.landingpad(lp_pair, pers, true, vec![]);
            fb.call(panic_cleanup, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(lp_clean_2);
            fb.landingpad(lp_pair, pers, true, vec![]);
            fb.call(panic_cleanup, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(lp_catch);
            fb.landingpad(lp_pair, pers, true, vec![wz_ir::EhClause::CatchAll]);
            fb.call(panic_cleanup, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(lp_used);
            let (_, used_pair) = fb.landingpad(lp_pair, pers, true, vec![]);
            let exn = fb.extract_result(used_pair, 0);
            fb.resume(exn);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        // bb0, bb1, bb2, bb3, done, 1 merged cleanup LP, lp_catch, lp_used = 8 blocks.
        assert_eq!(f.blocks.len(), 8);
        let lp_count = (0..f.blocks.len())
            .filter(|&bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::LandingPad)
            })
            .count();
        assert_eq!(lp_count, 3, "only the two identical pure cleanup pads should merge");
        let u0 = BlockId::new(f.inst_raw_operands(&f.insts[f.blocks[0].last_inst.index()])[1]);
        let u1 = BlockId::new(f.inst_raw_operands(&f.insts[f.blocks[1].last_inst.index()])[1]);
        assert_eq!(u0, u1, "both cleanup invokes must target the canonical cleanup LandingPad");
    }

    #[test]
    fn cfg_simplify_isolates_win64_seh_funclet_pure_traps_without_regions() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb.declare_extern(
            "may_throw_seh",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "seh_funclet_traps",
            wz_ir::Signature::new(vec![TypeId::I1, TypeId::I1], vec![], CallingConv::C),
            meta,
        );
        {
            let mut fb = mb.build_function(fid);
            let c0 = fb.param(0);
            let c1 = fb.param(1);
            let bb0 = fb.create_block();
            let bb_root_trap = fb.create_block();
            let bb_inv = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_cleanup = fb.create_block();
            let bb_pad_trap1 = fb.create_block();
            let bb_pad_trap2 = fb.create_block();
            let bb_pad_ret = fb.create_block();
            let bb_pad_end = fb.create_block();

            fb.switch_to_block(bb0);
            fb.branch(c0, bb_root_trap, bb_inv);

            fb.switch_to_block(bb_root_trap);
            fb.trap(wz_ir::TrapCode::Abort);

            fb.switch_to_block(bb_inv);
            fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_cleanup, None, None);

            fb.switch_to_block(bb_ok);
            fb.ret(&[]);

            fb.switch_to_block(bb_cleanup);
            let (_, pad) = fb.cleanup_pad(None, &[]);
            fb.branch(c1, bb_pad_trap1, bb_pad_ret);

            fb.switch_to_block(bb_pad_trap1);
            fb.trap(wz_ir::TrapCode::Abort);

            fb.switch_to_block(bb_pad_ret);
            fb.branch(c0, bb_pad_trap2, bb_pad_end);

            fb.switch_to_block(bb_pad_trap2);
            fb.trap(wz_ir::TrapCode::Abort);

            fb.switch_to_block(bb_pad_end);
            fb.cleanup_ret(pad, None);
            fb.finish();
        }

        let mut module = mb.finish();
        assert!(
            module.defined_func(fid).unwrap().regions.is_empty(),
            "real MIR-lowered SEH functions have empty regions"
        );
        wz_ir::verify_function(&module, fid).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        // Root PureTrap must remain distinct from CleanupPad PureTrap, while the two
        // PureTraps inside the same CleanupPad merge into 1 (total 2 Trap blocks).
        let trap_count = (0..f.blocks.len())
            .filter(|&bi| {
                let last = f.blocks[bi].last_inst;
                last.is_valid() && f.insts[last.index()].op == Opcode::Trap
            })
            .count();
        assert_eq!(
            trap_count, 2,
            "root and SEH-funclet Trap blocks must stay isolated while same-funclet traps merge"
        );
    }

    #[test]
    fn cfg_simplify_propagates_dominated_branch_cond_into_branch_and_select() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "dom_branch_cond",
            vec![wz_ir::TypeId::I64, wz_ir::TypeId::I64, wz_ir::TypeId::I64],
            vec![wz_ir::TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        let (bb_entry, bb_t, bb_t2, bb_dead, bb_f);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            bb_entry = fb.create_block();
            bb_t = fb.create_block();
            bb_t2 = fb.create_block();
            bb_dead = fb.create_block();
            bb_f = fb.create_block();

            fb.switch_to_block(bb_entry);
            let z = fb.const_zero(wz_ir::TypeId::I64);
            let eq = fb.icmp(ICmpPred::Eq, x, z);
            fb.branch(eq, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let picked = fb.select(eq, a, b);
            fb.branch(eq, bb_t2, bb_dead);

            fb.switch_to_block(bb_t2);
            fb.ret(&[picked]);

            fb.switch_to_block(bb_dead);
            let c99 = fb.const_int(wz_ir::TypeId::I64, 99);
            fb.ret(&[c99]);

            fb.switch_to_block(bb_f);
            let picked_f = fb.select(eq, a, b);
            fb.ret(&[picked_f]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        wz_ir::verify_function(&before, fid).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                after.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&after, fid).unwrap();

        let f = after.defined_func(fid).unwrap();
        assert!(
            !(0..f.blocks.len()).any(|bi| {
                f.block_insts(BlockId::from_usize(bi))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Select)
            }),
            "dominated Select(eq, a, b) must fold away on both true and false arms"
        );
        assert_eq!(
            f.blocks.len(),
            3,
            "redundant dominated branch arm and bb_t single-pred merge must collapse cleanly"
        );
        let _ = (bb_entry, bb_t, bb_t2, bb_dead, bb_f);

        for (x, a, b, exp) in [(0i64, 11, 22, 11), (5, 11, 22, 22)] {
            let mut interp = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            let res = interp
                .run(
                    fid,
                    &[
                        wz_ir::InterpValue::i64(x),
                        wz_ir::InterpValue::i64(a),
                        wz_ir::InterpValue::i64(b),
                    ],
                )
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(exp)])
            );
        }
    }

    #[test]
    fn cfg_simplify_does_not_propagate_cond_across_critical_merge_edge() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "critical_edge_no_prop",
            vec![wz_ir::TypeId::I64, wz_ir::TypeId::I64, wz_ir::TypeId::I64],
            vec![wz_ir::TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let bb0 = fb.create_block();
            let bb_mid = fb.create_block();
            let bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_zero(wz_ir::TypeId::I64);
            let eq = fb.icmp(ICmpPred::Eq, x, z);
            // `bb_merge` is entered via both `eq == true` (from `bb0`) and `eq == false` (from `bb_mid`).
            fb.branch(eq, bb_merge, bb_mid);

            fb.switch_to_block(bb_mid);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let picked = fb.select(eq, a, b);
            fb.ret(&[picked]);
            fb.finish();
        }

        let mut module = mb.finish();
        wz_ir::verify_function(&module, fid).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();

        for (x, a, b, exp) in [(0i64, 11, 22, 11), (5, 11, 22, 22)] {
            let mut interp = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default());
            let res = interp
                .run(
                    fid,
                    &[
                        wz_ir::InterpValue::i64(x),
                        wz_ir::InterpValue::i64(a),
                        wz_ir::InterpValue::i64(b),
                    ],
                )
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(exp)])
            );
        }
    }

    #[test]
    fn cfg_simplify_collapses_same_condition_diamond_with_distinct_consts_and_inverted_cond() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "classify_diamond",
            vec![wz_ir::TypeId::I64, wz_ir::TypeId::I1],
            vec![wz_ir::TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let exp = fb.param(0);
            let flag = fb.param(1);
            let bb0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let v1 = fb.const_int(wz_ir::TypeId::I64, 1);
            let v2 = fb.const_int(wz_ir::TypeId::I64, 2);
            fb.branch(flag, b1, b2);

            // `b1`: tests `exp == 0x7ff` -> `(t_bb, f_bb)`.
            fb.switch_to_block(b1);
            let k1 = fb.const_int(wz_ir::TypeId::I64, 0x7ff);
            let c1 = fb.icmp(ICmpPred::Eq, exp, k1);
            fb.branch(c1, t_bb, f_bb);

            // `b2`: tests inverted `exp != 0x7ff` with distinct ConstInt -> `(f_bb, t_bb)`.
            fb.switch_to_block(b2);
            let k2 = fb.const_int(wz_ir::TypeId::I64, 0x7ff);
            let c2 = fb.icmp(ICmpPred::Ne, exp, k2);
            fb.branch(c2, f_bb, t_bb);

            fb.switch_to_block(t_bb);
            let (_, pt) = fb.phi(wz_ir::TypeId::I64, &[(b1, v1), (b2, v1)]);
            fb.ret(&[pt]);

            fb.switch_to_block(f_bb);
            let (_, pf) = fb.phi(wz_ir::TypeId::I64, &[(b1, v2), (b2, v2)]);
            fb.ret(&[pf]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_function(&module, fid).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();

        let f = module.defined_func(fid).unwrap();
        assert_eq!(f.blocks.len(), 3, "diamond blocks b1/b2 must collapse and prune");
        for (exp, flag, want) in [
            (0x7ff, false, 1i64),
            (0x7ff, true, 1),
            (0x3ff, false, 2),
            (0x3ff, true, 2),
        ] {
            let mut interp = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default());
            let res = interp
                .run(
                    fid,
                    &[
                        wz_ir::InterpValue::i64(exp),
                        wz_ir::InterpValue::bool_val(flag),
                    ],
                )
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
            );
        }
    }

    #[test]
    fn cfg_simplify_keeps_diamond_when_phi_incomings_differ() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "classify_diamond_diff_phi",
            vec![wz_ir::TypeId::I64, wz_ir::TypeId::I1],
            vec![wz_ir::TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let exp = fb.param(0);
            let flag = fb.param(1);
            let bb0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let v1 = fb.const_int(wz_ir::TypeId::I64, 1);
            let v2 = fb.const_int(wz_ir::TypeId::I64, 2);
            let v3 = fb.const_int(wz_ir::TypeId::I64, 3);
            fb.branch(flag, b1, b2);

            fb.switch_to_block(b1);
            let k1 = fb.const_int(wz_ir::TypeId::I64, 0x7ff);
            let c1 = fb.icmp(ICmpPred::Eq, exp, k1);
            fb.branch(c1, t_bb, f_bb);

            fb.switch_to_block(b2);
            let k2 = fb.const_int(wz_ir::TypeId::I64, 0x7ff);
            let c2 = fb.icmp(ICmpPred::Eq, exp, k2);
            fb.branch(c2, t_bb, f_bb);

            fb.switch_to_block(t_bb);
            let (_, pt) = fb.phi(wz_ir::TypeId::I64, &[(b1, v1), (b2, v3)]);
            fb.ret(&[pt]);

            fb.switch_to_block(f_bb);
            fb.ret(&[v2]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        assert_eq!(module.defined_func(fid).unwrap().blocks.len(), 5);
    }

    #[test]
    fn cfg_simplify_folds_diamond_with_local_bitcast_shift_mask_is_finite() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "is_finite_diamond_dup",
            vec![wz_ir::TypeId::F64, wz_ir::TypeId::I1],
            vec![wz_ir::TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let flag = fb.param(1);
            let bb0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let v1 = fb.const_int(wz_ir::TypeId::I64, 1);
            let v2 = fb.const_int(wz_ir::TypeId::I64, 2);
            fb.branch(flag, b1, b2);

            for blk in [b1, b2] {
                fb.switch_to_block(blk);
                let bits = fb.cast(Opcode::Bitcast, x, wz_ir::TypeId::I64);
                let sh52 = fb.const_int(wz_ir::TypeId::I64, 52);
                let shr = fb.binop(Opcode::LShr, InstFlags::EXACT, bits, sh52);
                let m = fb.const_int(wz_ir::TypeId::I64, 0x7ff);
                let exp = fb.binop(Opcode::And, InstFlags::NONE, shr, m);
                let c = fb.icmp(ICmpPred::Eq, exp, m);
                fb.branch(c, t_bb, f_bb);
            }

            fb.switch_to_block(t_bb);
            fb.ret(&[v1]);
            fb.switch_to_block(f_bb);
            fb.ret(&[v2]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert_eq!(f.blocks.len(), 3, "diamond with local bitcast/lshr/and must collapse");
        for (val, flag, want) in [
            (f64::INFINITY, false, 1i64),
            (f64::NAN, true, 1),
            (1.5, false, 2),
            (-3.25, true, 2),
        ] {
            let mut interp = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default());
            let res = interp
                .run(
                    fid,
                    &[
                        wz_ir::InterpValue::f64(val),
                        wz_ir::InterpValue::bool_val(flag),
                    ],
                )
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
            );
        }
    }

    #[test]
    fn cfg_simplify_collapses_identical_load_diamond_and_consensus_branch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // 1. Identical-arm diamond executing non-volatile Load on both arms collapses to 1 block.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "identical_load_diamond",
                vec![wz_ir::TypeId::I1, wz_ir::TypeId::PTR],
                vec![wz_ir::TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c = fb.param(0);
                let p = fb.param(1);
                let bb0 = fb.create_block();
                let t_bb = fb.create_block();
                let f_bb = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(c, t_bb, f_bb);

                fb.switch_to_block(t_bb);
                let c8_t = fb.const_int(wz_ir::TypeId::I64, 8);
                let pt = fb.ptr_offset(p, c8_t);
                let vt = fb.load(pt, wz_ir::TypeId::I64, 8);
                fb.jump(merge);

                fb.switch_to_block(f_bb);
                let c8_f = fb.const_int(wz_ir::TypeId::I64, 8);
                let pf = fb.ptr_offset(p, c8_f);
                let vf = fb.load(pf, wz_ir::TypeId::I64, 8);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let (_, res) = fb.phi(wz_ir::TypeId::I64, &[(t_bb, vt), (f_bb, vf)]);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut module = mb.finish();
            CfgSimplifyPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_function(&module, fid).unwrap();
            assert_eq!(
                module.defined_func(fid).unwrap().blocks.len(),
                1,
                "identical non-volatile Load diamond must collapse cleanly"
            );
        }

        // 2. Sequential consensus `(exp_max && mant_zero) || (exp_max && !mant_zero) -> exp_max`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "consensus_is_finite_branch",
                vec![wz_ir::TypeId::I1, wz_ir::TypeId::I1],
                vec![wz_ir::TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let exp_max = fb.param(0);
                let mant_zero = fb.param(1);
                let bb0 = fb.create_block();
                let bb_nan = fb.create_block();
                let bb_nonfin = fb.create_block();
                let bb_fin = fb.create_block();

                fb.switch_to_block(bb0);
                let is_inf = fb.binop(Opcode::And, InstFlags::NONE, exp_max, mant_zero);
                fb.branch(is_inf, bb_nonfin, bb_nan);

                fb.switch_to_block(bb_nan);
                let mant_nz = fb.unop(Opcode::Not, InstFlags::NONE, mant_zero);
                let is_nan = fb.binop(Opcode::And, InstFlags::NONE, exp_max, mant_nz);
                fb.branch(is_nan, bb_nonfin, bb_fin);

                fb.switch_to_block(bb_nonfin);
                let c0 = fb.const_zero(wz_ir::TypeId::I64);
                fb.ret(&[c0]);

                fb.switch_to_block(bb_fin);
                let c1 = fb.const_int(wz_ir::TypeId::I64, 1);
                fb.ret(&[c1]);
                fb.finish();
            }
            let mut module = mb.finish();
            CfgSimplifyPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_function(&module, fid).unwrap();
            assert_eq!(
                module.defined_func(fid).unwrap().blocks.len(),
                3,
                "sequential consensus branch must collapse bb_nan"
            );
            for (em, mz, want) in [
                (true, true, 0i64),
                (true, false, 0),
                (false, true, 1),
                (false, false, 1),
            ] {
                let mut interp = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default());
                let res = interp
                    .run(
                        fid,
                        &[
                            wz_ir::InterpValue::bool_val(em),
                            wz_ir::InterpValue::bool_val(mz),
                        ],
                    )
                    .unwrap();
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
                );
            }
        }
    }

    #[test]
    fn cfg_simplify_folds_const_expr_branches() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "const_expr_br",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let dead = fb.create_block();
            fb.switch_to_block(bb0);
            let c2 = fb.const_int(TypeId::I64, 2);
            let trunc_false = fb.cast(Opcode::Trunc, c2, TypeId::I1);
            fb.branch(trunc_false, dead, bb1);

            fb.switch_to_block(bb1);
            let c0 = fb.const_zero(TypeId::I1);
            let not_f = fb.unop(Opcode::Not, InstFlags::NONE, c0);
            fb.branch(not_f, bb2, dead);

            fb.switch_to_block(bb2);
            let z_t = fb.cast(Opcode::ZExt, c0, TypeId::I64);
            let c10 = fb.const_int(TypeId::I64, 10);
            let eq_f = fb.icmp(ICmpPred::Eq, z_t, c10);
            fb.branch(eq_f, dead, bb3);

            fb.switch_to_block(bb3);
            let r = fb.add(x, c2);
            fb.ret(&[r]);

            fb.switch_to_block(dead);
            let c99 = fb.const_int(TypeId::I64, 99);
            fb.ret(&[c99]);
            fb.finish();
        }
        let mut module = mb.finish();
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        assert_eq!(
            module.defined_func(fid).unwrap().blocks.len(),
            1,
            "all constant-expr branches must fold to a single block"
        );
    }

    #[test]
    fn cfg_simplify_collapses_identity_switch_arms_and_threads_phi_switch() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. Identity switch arms (`b't' => b't', b'r' => b'r', b'n' => b'n', b'"' => b'"'`).
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "identity_sw",
            vec![TypeId::I8],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let b = fb.param(0);
            let bb0 = fb.create_block();
            let a_t = fb.create_block();
            let a_r = fb.create_block();
            let a_n = fb.create_block();
            let a_q = fb.create_block();
            let def = fb.create_block();
            let merge = fb.create_block();
            fb.switch_to_block(bb0);
            fb.switch(
                b,
                def,
                vec![
                    (u128::from(b't'), a_t),
                    (u128::from(b'r'), a_r),
                    (u128::from(b'n'), a_n),
                    (u128::from(b'"'), a_q),
                ],
            );
            let mut incs = Vec::new();
            for (abb, ch) in [(a_t, b't'), (a_r, b'r'), (a_n, b'n'), (a_q, b'"')] {
                fb.switch_to_block(abb);
                let cv = fb.const_int(TypeId::I8, u128::from(ch));
                incs.push((abb, cv));
                fb.jump(merge);
            }
            fb.switch_to_block(def);
            let cz = fb.const_zero(TypeId::I8);
            incs.push((def, cz));
            fb.jump(merge);
            fb.switch_to_block(merge);
            let (_, out) = fb.phi(TypeId::I8, &incs);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        let before_vals: Vec<_> = b"trn\"x"
            .iter()
            .copied()
            .map(|ch| {
                wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                    .run(fid, &[wz_ir::InterpValue::int(u128::from(ch), 8)])
                    .unwrap()
            })
            .collect();
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        let has_switch = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Switch)
        });
        assert!(
            !has_switch,
            "identity 4-case switch should collapse into 1 shared arm and lower to bit-test"
        );
        for (ch, want) in b"trn\"x".iter().copied().zip(before_vals) {
            let got = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::int(u128::from(ch), 8)])
                .unwrap();
            assert_eq!(got.status, want.status);
            assert_eq!(got.memory_digest, want.memory_digest);
        }

        // 2. `Phi` + `Switch` jump threading (Field-tag dispatch).
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "phi_sw_thread",
            vec![TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let flag = fb.param(0);
            let bb0 = fb.create_block();
            let p1 = fb.create_block();
            let p2 = fb.create_block();
            let disp = fb.create_block();
            let c0_bb = fb.create_block();
            let c1_bb = fb.create_block();
            let def_bb = fb.create_block();
            fb.switch_to_block(bb0);
            fb.branch(flag, p1, p2);
            fb.switch_to_block(p1);
            let t0 = fb.const_int(TypeId::I8, 0);
            fb.jump(disp);
            fb.switch_to_block(p2);
            let t1 = fb.const_int(TypeId::I8, 1);
            fb.jump(disp);
            fb.switch_to_block(disp);
            let (_, tag) = fb.phi(TypeId::I8, &[(p1, t0), (p2, t1)]);
            fb.switch(tag, def_bb, vec![(0, c0_bb), (1, c1_bb)]);
            fb.switch_to_block(c0_bb);
            let r0 = fb.const_int(TypeId::I64, 11);
            fb.ret(&[r0]);
            fb.switch_to_block(c1_bb);
            let r1 = fb.const_int(TypeId::I64, 22);
            fb.ret(&[r1]);
            fb.switch_to_block(def_bb);
            let r2 = fb.const_int(TypeId::I64, 33);
            fb.ret(&[r2]);
            fb.finish();
        }
        let mut mod2 = mb2.finish();
        CfgSimplifyPass
            .run(
                mod2.defined_func_mut(fid2).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&mod2, fid2).unwrap();
        for (fl, want) in [(true, 11i64), (false, 22i64)] {
            let res = wz_ir::Interpreter::new(&mod2, wz_ir::InterpConfig::default())
                .run(fid2, &[wz_ir::InterpValue::bool_val(fl)])
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
            );
        }
        let f2 = mod2.defined_func(fid2).unwrap();
        let has_sw2 = (0..f2.blocks.len()).any(|bi| {
            f2.block_insts(BlockId::from_usize(bi))
                .any(|iid| f2.insts[iid.index()].op == Opcode::Switch)
        });
        assert!(!has_sw2, "Phi+Switch dispatch must thread away completely");
    }

    #[test]
    fn cfg_simplify_folds_mant_zero_first_mixed_is_finite_diamond() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "mant_first_mixed",
            vec![TypeId::F64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let f = fb.param(0);
            let bb0 = fb.create_block();
            let bb_m0 = fb.create_block();
            let bb_m1 = fb.create_block();
            let bb_nonfin = fb.create_block();
            let bb_fin = fb.create_block();

            fb.switch_to_block(bb0);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            let man_mask = fb.const_int(TypeId::I64, 0x000f_ffff_ffff_ffff);
            let mant = fb.binop(Opcode::And, InstFlags::NONE, bits, man_mask);
            let z = fb.const_zero(TypeId::I64);
            let mant_zero = fb.icmp(ICmpPred::Eq, mant, z);
            fb.branch(mant_zero, bb_m0, bb_m1);

            // Arm 1: `(bits & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000`.
            fb.switch_to_block(bb_m0);
            let em1 = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let exp1 = fb.binop(Opcode::And, InstFlags::NONE, bits, em1);
            let c1 = fb.icmp(ICmpPred::Eq, exp1, em1);
            fb.branch(c1, bb_nonfin, bb_fin);

            // Arm 2: `((bits >> 52) & 0x7ff) != 0x7ff` (inverted + shifted shape).
            fb.switch_to_block(bb_m1);
            let sh52 = fb.const_int(TypeId::I64, 52);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, bits, sh52);
            let em2 = fb.const_int(TypeId::I64, 0x7ff);
            let exp2 = fb.binop(Opcode::And, InstFlags::NONE, shr, em2);
            let c2 = fb.icmp(ICmpPred::Ne, exp2, em2);
            fb.branch(c2, bb_fin, bb_nonfin);

            fb.switch_to_block(bb_nonfin);
            let r0 = fb.const_zero(TypeId::I64);
            fb.ret(&[r0]);
            fb.switch_to_block(bb_fin);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
            fb.finish();
        }
        let mut module = mb.finish();
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        assert_eq!(
            module.defined_func(fid).unwrap().blocks.len(),
            3,
            "mant==0-first mixed is_finite diamond must collapse into 1 branch"
        );
        for (v, want) in [
            (0.0f64, 1i64),
            (-1.5, 1),
            (f64::INFINITY, 0),
            (f64::NEG_INFINITY, 0),
            (f64::NAN, 0),
        ] {
            let res = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::f64(v)])
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
            );
        }

        // Negative regression: `ICmp(Uge, 0xffe0..., bits << 1)` is `!is_nan`, NOT `!is_finite`.
        // Must NOT fold with `is_finite` (`±Inf` differs!).
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "neg_is_nan_vs_is_finite_diamond",
            vec![TypeId::F64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let f = fb.param(0);
            let flag = fb.param(1);
            let bb0 = fb.create_block();
            let bb_a = fb.create_block();
            let bb_b = fb.create_block();
            let bb_yes = fb.create_block();
            let bb_no = fb.create_block();

            fb.switch_to_block(bb0);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            fb.branch(flag, bb_a, bb_b);

            // Arm A: `0xffe0_0000_0000_0000 >=u (bits << 1)` -> `!is_nan(f)` (true for ±Inf!)
            fb.switch_to_block(bb_a);
            let one = fb.const_int(TypeId::I64, 1);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, bits, one);
            let thresh = fb.const_int(TypeId::I64, 0x7ffu128 << 53);
            let not_nan = fb.icmp(ICmpPred::Uge, thresh, sh);
            fb.branch(not_nan, bb_yes, bb_no);

            // Arm B: `(bits & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000` -> `is_finite(f)` (false for ±Inf!)
            fb.switch_to_block(bb_b);
            let em = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, em);
            let is_fin = fb.icmp(ICmpPred::Ne, exp, em);
            fb.branch(is_fin, bb_yes, bb_no);

            fb.switch_to_block(bb_yes);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
            fb.switch_to_block(bb_no);
            let r0 = fb.const_zero(TypeId::I64);
            fb.ret(&[r0]);
            fb.finish();
        }
        let mut mod2 = mb2.finish();
        CfgSimplifyPass
            .run(
                mod2.defined_func_mut(fid2).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&mod2, fid2).unwrap();
        for (v, flag, want) in [
            (f64::INFINITY, true, 1i64),
            (f64::INFINITY, false, 0i64),
            (f64::NAN, true, 0i64),
            (f64::NAN, false, 0i64),
            (1.0, true, 1i64),
            (1.0, false, 1i64),
        ] {
            let res = wz_ir::Interpreter::new(&mod2, wz_ir::InterpConfig::default())
                .run(
                    fid2,
                    &[wz_ir::InterpValue::f64(v), wz_ir::InterpValue::bool_val(flag)],
                )
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)]),
                "neg_is_nan_vs_is_finite_diamond mismatch for v={v} flag={flag}"
            );
        }
    }

    #[test]
    fn prune_unreachable_branch_and_switch_arms_and_preserve_trap() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. Branch(cond, ok_bb, pure_unreach_bb) -> Jump(ok_bb), even with pure ops before Unreachable.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "branch_pure_unreach",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let bb0 = fb.create_block();
                let ok_bb = fb.create_block();
                let dead_bb = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(cond, ok_bb, dead_bb);

                fb.switch_to_block(ok_bb);
                let c7 = fb.const_int(TypeId::I64, 7);
                let out = fb.add(x, c7);
                fb.ret(&[out]);

                fb.switch_to_block(dead_bb);
                let c1 = fb.const_int(TypeId::I64, 1);
                let _tmp = fb.add(x, c1);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_branch = (0..f.blocks.len())
                .any(|bi| f.insts[f.blocks[bi].last_inst.index()].op == Opcode::Branch);
            assert!(!has_branch, "Branch to pure Unreachable block must fold away");
            let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::bool_val(true), wz_ir::InterpValue::i64(5)])
                .unwrap();
            assert_eq!(res.status, wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(12)]));
        }

        // 2. Negative: Branch(cond, ok_bb, trap_bb) MUST NOT fold Opcode::Trap as UB.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "branch_trap_kept",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let bb0 = fb.create_block();
                let ok_bb = fb.create_block();
                let trap_bb = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(cond, ok_bb, trap_bb);

                fb.switch_to_block(ok_bb);
                fb.ret(&[x]);

                fb.switch_to_block(trap_bb);
                fb.trap(wz_ir::TrapCode::Abort);
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::bool_val(false), wz_ir::InterpValue::i64(5)])
                .unwrap();
            assert_eq!(res.status, wz_ir::InterpStatus::Trapped(wz_ir::TrapCode::Abort));
        }

        // 3. Negative: Store before Unreachable MUST NOT be pruned as pure unreachable.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "branch_store_unreach_kept",
                vec![TypeId::I1, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let ptr = fb.param(1);
                let x = fb.param(2);
                let bb0 = fb.create_block();
                let ok_bb = fb.create_block();
                let eff_bb = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(cond, ok_bb, eff_bb);

                fb.switch_to_block(ok_bb);
                fb.ret(&[x]);

                fb.switch_to_block(eff_bb);
                fb.store(ptr, x, 8);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.insts[f.blocks[0].last_inst.index()].op,
                Opcode::Branch,
                "Branch to Store+Unreachable must NOT be pruned"
            );
        }

        // 4. Switch with unreachable default + unreachable arm -> Branch(ICmp::Eq(key, 0), t0, t1).
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "switch_unreach_to_branch",
                vec![TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let key = fb.param(0);
                let bb0 = fb.create_block();
                let t0 = fb.create_block();
                let t1 = fb.create_block();
                let dead = fb.create_block();

                fb.switch_to_block(bb0);
                fb.switch(key, dead, vec![(0, t0), (1, dead), (2, t1), (3, t1)]);

                fb.switch_to_block(t0);
                let v10 = fb.const_int(TypeId::I64, 10);
                fb.ret(&[v10]);

                fb.switch_to_block(t1);
                let v20 = fb.const_int(TypeId::I64, 20);
                fb.ret(&[v20]);

                fb.switch_to_block(dead);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_switch = (0..f.blocks.len())
                .any(|bi| f.insts[f.blocks[bi].last_inst.index()].op == Opcode::Switch);
            assert!(!has_switch, "Switch with unreachable default and 2 arms (one single-case) must lower to Branch/Select");
            for (k, want) in [(0, 10), (2, 20), (3, 20)] {
                let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                    .run(fid, &[wz_ir::InterpValue::i64(k)])
                    .unwrap();
                assert_eq!(res.status, wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)]));
            }
        }

        // 5. Constant Switch (key = 8) folds directly to matching arm and cleans Phi edges.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "switch_const_8",
                vec![],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                let t8 = fb.create_block();
                let t_other = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                fb.switch(c8, t_other, vec![(0, t_other), (4, t_other), (8, t8)]);

                fb.switch_to_block(t8);
                let v88 = fb.const_int(TypeId::I64, 88);
                fb.jump(merge);

                fb.switch_to_block(t_other);
                let v99 = fb.const_int(TypeId::I64, 99);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let (_, res) = fb.phi(TypeId::I64, &[(t8, v88), (t_other, v99)]);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(f.blocks.len(), 1, "constant Switch(8) must collapse to single block");
            let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                .run(fid, &[])
                .unwrap();
            assert_eq!(res.status, wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(88)]));
        }

        // 6. Switch with unreachable default + 2 multi-case arms promotes most-frequent to default.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "switch_unreach_promote_default",
                vec![TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let key = fb.param(0);
                let bb0 = fb.create_block();
                let t0 = fb.create_block();
                let t1 = fb.create_block();
                let t2 = fb.create_block();
                let dead = fb.create_block();

                fb.switch_to_block(bb0);
                fb.switch(
                    key,
                    dead,
                    vec![(0, t0), (1, t1), (2, t1), (3, t1), (4, t2), (5, t2)],
                );

                fb.switch_to_block(t0);
                let v0 = fb.const_int(TypeId::I64, 100);
                fb.ret(&[v0]);
                fb.switch_to_block(t1);
                let v1 = fb.const_int(TypeId::I64, 200);
                fb.ret(&[v1]);
                fb.switch_to_block(t2);
                let v2 = fb.const_int(TypeId::I64, 300);
                fb.ret(&[v2]);
                fb.switch_to_block(dead);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(f.blocks.len(), 4, "unreachable default block must be pruned");
            for (k, want) in [(0, 100), (1, 200), (2, 200), (3, 200), (4, 300), (5, 300)] {
                let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                    .run(fid, &[wz_ir::InterpValue::i64(k)])
                    .unwrap();
                assert_eq!(res.status, wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)]));
            }
        }
    }

    #[test]
    fn merge_cleanup_landingpad_resume_and_parametric_cold_panics() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. Two identical cleanup LandingPad + drop Call + Resume blocks collapse to 1.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], wz_target::CallingConv::C),
            );
            let may_throw = mb.declare_extern(
                "may_throw_fn",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let drop_fn = mb.declare_extern(
                "drop_local",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], wz_target::CallingConv::Rust),
            );
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "dedup_lp_resume",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let slot = fb.create_slot(16, 8);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();
                let lp1 = fb.create_block();
                let lp2 = fb.create_block();

                fb.switch_to_block(bb0);
                fb.invoke(may_throw, &[], TypeId::VOID, bb1, lp1, None, None);

                fb.switch_to_block(bb1);
                fb.invoke(may_throw, &[], TypeId::VOID, bb2, lp2, None, None);

                fb.switch_to_block(bb2);
                fb.ret(&[]);

                fb.switch_to_block(lp1);
                let (_, ex1) = fb.landingpad(lpad_ty, pers, true, vec![]);
                let p1 = fb.addr_of_slot(slot);
                fb.call(drop_fn, &[p1], TypeId::VOID, None, None);
                fb.resume(ex1);

                fb.switch_to_block(lp2);
                let (_, ex2) = fb.landingpad(lpad_ty, pers, true, vec![]);
                let p2 = fb.addr_of_slot(slot);
                fb.call(drop_fn, &[p2], TypeId::VOID, None, None);
                fb.resume(ex2);
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let lp_count = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::LandingPad)
                .count();
            assert_eq!(lp_count, 1, "identical cleanup LandingPad+drop+Resume blocks must merge");
        }

        // 2. Three cold Unreachable blocks calling the same panic helper with differing args
        //    collapse from 3 Call sites down to 1 shared Phi+Call+Unreachable block.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let loc0 = mb.add_data("LOC0", 8, wz_ir::DataSection::Rodata, vec![0; 8]);
            let loc1 = mb.add_data("LOC1", 8, wz_ir::DataSection::Rodata, vec![1; 8]);
            let loc2 = mb.add_data("LOC2", 8, wz_ir::DataSection::Rodata, vec![2; 8]);
            let fail_fn = mb.declare_extern(
                "slice_index_fail",
                wz_ir::Signature::new(
                    vec![TypeId::I64, TypeId::I64, TypeId::PTR],
                    vec![],
                    wz_target::CallingConv::Rust,
                ),
            );
            let fid = mb.declare_function(
                "merge_3_panic_calls",
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let len = fb.param(2);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();
                let ok = fb.create_block();
                let p0 = fb.create_block();
                let p1 = fb.create_block();
                let p2 = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.icmp(ICmpPred::Ult, a, len);
                fb.branch(c0, bb1, p0);

                fb.switch_to_block(bb1);
                let c1 = fb.icmp(ICmpPred::Ult, b, len);
                fb.branch(c1, bb2, p1);

                fb.switch_to_block(bb2);
                let sum = fb.add(a, b);
                let c2 = fb.icmp(ICmpPred::Ult, sum, len);
                fb.branch(c2, ok, p2);

                fb.switch_to_block(ok);
                fb.ret(&[sum]);

                fb.switch_to_block(p0);
                let l0 = fb.addr_of_data(loc0);
                fb.call(fail_fn, &[a, len, l0], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(p1);
                let l1 = fb.addr_of_data(loc1);
                fb.call(fail_fn, &[b, len, l1], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(p2);
                let l2 = fb.addr_of_data(loc2);
                fb.call(fail_fn, &[sum, len, l2], TypeId::VOID, None, None);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            let mut shared_cfg = None;
            let early_merged = merge_identical_cold_trap_blocks(
                m.defined_func_mut(fid).unwrap(),
                &mut shared_cfg,
            );
            assert!(
                !early_merged,
                "early CfgSimplifyPass must keep parametric panic blocks intact for HeapOpt/PrefixScan"
            );
            let cfg_opt = OptPipelineConfig::for_level(OptLevel::Default, target);
            let mut analyses = FunctionAnalysisCache::new();
            let preserved = MergeColdPanicsPass
                .run(m.defined_func_mut(fid).unwrap(), None, &cfg_opt, &mut analyses)
                .expect("MergeColdPanicsPass must succeed");
            assert_eq!(
                preserved,
                PreservedAnalyses::NONE,
                "late MergeColdPanicsPass must merge 3 differing slice_index_fail blocks"
            );
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let fail_calls = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Call)
                .count();
            assert_eq!(fail_calls, 1, "3 panic calls must collapse to 1 shared Call");
        }

        // 3. Negative: Trap vs Unreachable calling the same helper MUST NOT merge.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fail_fn = mb.declare_extern(
                "fail_mixed",
                wz_ir::Signature::new(vec![TypeId::I64], vec![], wz_target::CallingConv::Rust),
            );
            let fid = mb.declare_function(
                "no_merge_trap_vs_unreach",
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let y = fb.param(1);
                let z = fb.param(2);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let ok = fb.create_block();
                let p0 = fb.create_block();
                let p1 = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.icmp(ICmpPred::Eq, x, y);
                fb.branch(c0, bb1, p0);

                fb.switch_to_block(bb1);
                let c1 = fb.icmp(ICmpPred::Eq, y, z);
                fb.branch(c1, ok, p1);

                fb.switch_to_block(ok);
                fb.ret(&[x]);

                fb.switch_to_block(p0);
                fb.call(fail_fn, &[x], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(p1);
                fb.call(fail_fn, &[x], TypeId::VOID, None, None);
                fb.trap(wz_ir::TrapCode::Abort);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut shared_cfg = None;
            let merged = merge_identical_cold_trap_blocks(
                m.defined_func_mut(fid).unwrap(),
                &mut shared_cfg,
            );
            assert!(!merged, "Unreachable and Trap blocks must NEVER merge");
            wz_ir::verify_module(&m).unwrap();
        }

        // 4. Negative: cleanup LandingPad+Resume blocks with mismatched result types
        //    `(ptr, i32)` vs `ptr` MUST NOT merge (would corrupt unwind selectors).
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], wz_target::CallingConv::C),
            );
            let may_throw = mb.declare_extern(
                "may_throw_lp_ty",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "no_merge_mismatched_lp_ty",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let lpad_pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let bb2 = fb.create_block();
                let lp_pair = fb.create_block();
                let lp_ptr = fb.create_block();

                fb.switch_to_block(bb0);
                fb.invoke(may_throw, &[], TypeId::VOID, bb1, lp_pair, None, None);

                fb.switch_to_block(bb1);
                fb.invoke(may_throw, &[], TypeId::VOID, bb2, lp_ptr, None, None);

                fb.switch_to_block(bb2);
                fb.ret(&[]);

                fb.switch_to_block(lp_pair);
                let (_, ex1) = fb.landingpad(lpad_pair_ty, pers, true, vec![]);
                fb.resume(ex1);

                fb.switch_to_block(lp_ptr);
                let (_, ex2) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                fb.resume(ex2);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut shared_cfg = None;
            let merged = merge_identical_cold_trap_blocks(
                m.defined_func_mut(fid).unwrap(),
                &mut shared_cfg,
            );
            assert!(!merged, "LandingPad+Resume blocks with mismatched lp_ty must NEVER merge");
            let f = m.defined_func(fid).unwrap();
            let lp_count = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::LandingPad)
                .count();
            assert_eq!(lp_count, 2);
            wz_ir::verify_module(&m).unwrap();
        }
    }

    #[test]
    fn cfg_simplify_folds_nan_or_inf_to_canonical_is_finite() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "nan_or_inf_18b",
            vec![TypeId::F64],
            vec![TypeId::I64],
            wz_target::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let f = fb.param(0);
            let bb0 = fb.create_block();
            let bb_inf = fb.create_block();
            let bb_nonfin = fb.create_block();
            let bb_fin = fb.create_block();

            fb.switch_to_block(bb0);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, bits, one);
            let sh_thresh = fb.const_int(TypeId::I64, 0x7ffu128 << 53);
            let is_nan = fb.icmp(ICmpPred::Ugt, sh, sh_thresh);
            fb.branch(is_nan, bb_nonfin, bb_inf);

            fb.switch_to_block(bb_inf);
            let abs_mask = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
            let abs_bits = fb.binop(Opcode::And, InstFlags::NONE, bits, abs_mask);
            let exp_max = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let is_inf = fb.icmp(ICmpPred::Eq, abs_bits, exp_max);
            fb.branch(is_inf, bb_nonfin, bb_fin);

            fb.switch_to_block(bb_nonfin);
            let r0 = fb.const_zero(TypeId::I64);
            fb.ret(&[r0]);
            fb.switch_to_block(bb_fin);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
            fb.finish();
        }
        let mut module = mb.finish();
        CfgSimplifyPass
            .run(
                module.defined_func_mut(fid).unwrap(),
                None,
                &cfg,
                &mut FunctionAnalysisCache::default(),
            )
            .unwrap();
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert_eq!(f.blocks.len(), 3, "is_nan || is_infinite must collapse to 1 branch");
        let bb0_ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(
            bb0_ops.contains(&Opcode::LShr) && bb0_ops.contains(&Opcode::ICmp),
            "must emit canonical LShr+And+ICmp(Ult) is_finite sequence, got {bb0_ops:?}"
        );
        for (v, want) in [
            (0.0f64, 1i64),
            (-1.5, 1),
            (f64::INFINITY, 0),
            (f64::NEG_INFINITY, 0),
            (f64::NAN, 0),
        ] {
            let res = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::f64(v)])
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)])
            );
        }
    }

    #[test]
    fn cfg_simplify_folds_select_null_cmp_only_for_provably_nonnull_ptr() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let run_case = |mark_nonnull: bool| -> (Opcode, bool) {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "slice_iter_select_null_18b",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::PTR],
                wz_target::CallingConv::Rust,
            );
            let bb_hdr;
            {
                let mut fb = mb.build_function(fid);
                let start = fb.param(0);
                let end = fb.param(1);
                if mark_nonnull {
                    fb.add_value_flags(start, ValueFlags::NON_NULL);
                }
                let pre = fb.create_block();
                bb_hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(pre);
                let step = fb.const_int(TypeId::I64, 8);
                let null_p = fb.const_zero(TypeId::PTR);
                fb.jump(bb_hdr);

                fb.switch_to_block(bb_hdr);
                let (cur_phi, cur) = fb.phi(TypeId::PTR, &[(pre, start)]);
                let eq_end = fb.icmp(ICmpPred::Eq, cur, end);
                let cur_plus = fb.ptr_offset(cur, step);
                let next_cur = fb.select(eq_end, cur, cur_plus);
                let opt = fb.select(eq_end, null_p, cur);
                let is_null = fb.icmp(ICmpPred::Eq, opt, null_p);
                fb.branch(is_null, exit, body);

                fb.switch_to_block(body);
                fb.add_phi_incoming(cur_phi, body, next_cur);
                fb.jump(bb_hdr);

                fb.switch_to_block(exit);
                fb.ret(&[cur]);
                fb.finish();
            }
            let mut module = mb.finish();
            CfgSimplifyPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_function(&module, fid).unwrap();
            let f = module.defined_func(fid).unwrap();
            let term = f.insts[f.blocks[bb_hdr.index()].last_inst.index()];
            let cond_v = ValueId::new(f.inst_raw_operands(&term)[0]);
            let cond_def = f.insts[f.value_meta(cond_v).unwrap().def as usize];
            let compares_opt = f
                .inst_raw_operands(&cond_def)
                .iter()
                .any(|&raw| is_zero_ptr_const(f, ValueId::new(raw)));
            (cond_def.op, compares_opt)
        };

        let (nn_op, nn_compares_null) = run_case(true);
        assert_eq!(nn_op, Opcode::ICmp);
        assert!(
            !nn_compares_null,
            "NON_NULL slice iter Select(eq_end, null, cur) == null must fold to eq_end"
        );

        let (plain_op, plain_compares_null) = run_case(false);
        assert_eq!(plain_op, Opcode::ICmp);
        assert!(
            plain_compares_null,
            "nullable plain param Select(eq_end, null, cur) == null must NOT fold"
        );
    }

    #[test]
    fn merge_cold_panics_collapses_cleanup_pair_and_resumes_and_skips_unprofitable_pair() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Default, target);

        // 1. Positive: 2 `cleanup(); panic(); unreachable` + 2 `LandingPad; drop_x; resume lp`.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0_18b",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], wz_target::CallingConv::C),
            );
            let may_throw = mb.declare_extern(
                "may_throw_18b",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let drop_a = mb.declare_extern(
                "drop_a_18b",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let drop_b = mb.declare_extern(
                "drop_b_18b",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let cleanup_fn = mb.declare_extern(
                "cleanup_18b",
                wz_ir::Signature::new(vec![], vec![], wz_target::CallingConv::Rust),
            );
            let panic_fn = mb.declare_extern(
                "panic_18b",
                wz_ir::Signature::new(vec![TypeId::I64], vec![], wz_target::CallingConv::Rust),
            );
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                "merge_cleanup_panic_and_resume_18b",
                wz_ir::Signature::new(
                    vec![TypeId::I1, TypeId::I1, TypeId::I64, TypeId::I64],
                    vec![],
                    wz_target::CallingConv::Rust,
                ),
                meta,
            );
            {
                let mut fb = mb.build_function(fid);
                let c0 = fb.param(0);
                let c1 = fb.param(1);
                let a = fb.param(2);
                let b = fb.param(3);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let ok0 = fb.create_block();
                let ok1 = fb.create_block();
                let done = fb.create_block();
                let p0 = fb.create_block();
                let p1 = fb.create_block();
                let lp0 = fb.create_block();
                let lp1 = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(c0, bb1, p0);

                fb.switch_to_block(bb1);
                fb.branch(c1, ok0, p1);

                fb.switch_to_block(ok0);
                fb.invoke(may_throw, &[], TypeId::VOID, ok1, lp0, None, None);

                fb.switch_to_block(ok1);
                fb.invoke(may_throw, &[], TypeId::VOID, done, lp1, None, None);

                fb.switch_to_block(done);
                fb.ret(&[]);

                fb.switch_to_block(p0);
                fb.call(cleanup_fn, &[], TypeId::VOID, None, None);
                fb.call(panic_fn, &[a], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(p1);
                fb.call(cleanup_fn, &[], TypeId::VOID, None, None);
                fb.call(panic_fn, &[b], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(lp0);
                let (_, ex0) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                fb.call(drop_a, &[], TypeId::VOID, None, None);
                fb.resume(ex0);

                fb.switch_to_block(lp1);
                let (_, ex1) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                fb.call(drop_b, &[], TypeId::VOID, None, None);
                fb.resume(ex1);
                fb.finish();
            }
            let mut m = mb.finish();
            let preserved = MergeColdPanicsPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg_opt,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            assert_eq!(preserved, PreservedAnalyses::NONE);
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let count_op = |op: Opcode| -> usize {
                (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                    .filter(|&iid| f.insts[iid.index()].op == op)
                    .count()
            };
            assert_eq!(count_op(Opcode::LandingPad), 2, "both LandingPads must stay intact");
            assert_eq!(count_op(Opcode::Resume), 1, "2 Resume terminators must factor to 1");
            assert_eq!(
                count_op(Opcode::Unreachable),
                1,
                "2 cleanup+panic+unreachable blocks must merge to 1"
            );
        }

        // 2. Negative: 2 single-arg panic blocks with 0 shared args must NOT merge.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let panic_fn = mb.declare_extern(
                "panic_one_arg_18b",
                wz_ir::Signature::new(vec![TypeId::I64], vec![], wz_target::CallingConv::Rust),
            );
            let fid = mb.declare_function(
                "no_merge_1arg_pair_18b",
                vec![TypeId::I1, TypeId::I1, TypeId::I64, TypeId::I64],
                vec![],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c0 = fb.param(0);
                let c1 = fb.param(1);
                let a = fb.param(2);
                let b = fb.param(3);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let done = fb.create_block();
                let p0 = fb.create_block();
                let p1 = fb.create_block();

                fb.switch_to_block(bb0);
                fb.branch(c0, bb1, p0);
                fb.switch_to_block(bb1);
                fb.branch(c1, done, p1);
                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.switch_to_block(p0);
                fb.call(panic_fn, &[a], TypeId::VOID, None, None);
                fb.unreachable();
                fb.switch_to_block(p1);
                fb.call(panic_fn, &[b], TypeId::VOID, None, None);
                fb.unreachable();
                fb.finish();
            }
            let mut m = mb.finish();
            let preserved = MergeColdPanicsPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg_opt,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            assert_eq!(
                preserved,
                PreservedAnalyses::ALL,
                "2 single-arg panic blocks with 0 shared args must NOT merge"
            );
            wz_ir::verify_module(&m).unwrap();
        }
    }

    #[test]
    fn wave18b_negative_guards_float_sign_mask_and_truncating_ptrtoint() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg_opt = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. `(bits & 0xffff_ffff_ffff_ffff) >u 0x7ff0_0000_0000_0000` leaves the sign bit set
        //    so negative finite floats (-1.0) satisfy `>u`; must NOT be classified as NaN/Inf.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_float_all_ones_mask_18b",
                vec![TypeId::I64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bits = fb.param(0);
                let bb0 = fb.create_block();
                let bb1 = fb.create_block();
                let nonfin = fb.create_block();
                let fin = fb.create_block();

                fb.switch_to_block(bb0);
                let all_ones = fb.const_int(TypeId::I64, u64::MAX as u128);
                let masked = fb.binop(Opcode::And, InstFlags::NONE, bits, all_ones);
                let inf_bits = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
                let is_gt = fb.icmp(ICmpPred::Ugt, masked, inf_bits);
                fb.branch(is_gt, nonfin, bb1);

                fb.switch_to_block(bb1);
                let is_eq = fb.icmp(ICmpPred::Eq, masked, inf_bits);
                fb.branch(is_eq, nonfin, fin);

                fb.switch_to_block(nonfin);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);

                fb.switch_to_block(fin);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
                fb.finish();
            }
            let mut m = mb.finish();
            let f = m.defined_func(fid).unwrap();
            let cfg = CfgInfo::compute(f);
            let bb0_term = f.insts[f.blocks[0].last_inst.index()];
            let c0 = ValueId::new(f.inst_raw_operands(&bb0_term)[0]);
            assert!(
                match_float_classify_cond(f, c0, 0).is_none(),
                "all-ones mask must NOT be classified as sign-independent FloatClassCond"
            );
            let _ = cfg;
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg_opt,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_lshr = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .any(|iid| f.insts[iid.index()].op == Opcode::LShr);
            assert!(
                !has_lshr,
                "sign-sensitive all-ones mask must NOT fold to sign-independent LShr is_finite"
            );
        }

        // 2. Truncating `PtrToInt(Select(c, null, nonnull)) -> I8 == 0` can be true even when
        //    the non-null pointer is 256-byte aligned; must NOT fold to `c`.
        {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_trunc_ptrtoint_select_18b",
                vec![TypeId::I1, TypeId::PTR],
                vec![TypeId::I1],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let nn = fb.param(1);
                fb.add_value_flags(nn, ValueFlags::NON_NULL);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let null = fb.const_zero(TypeId::PTR);
                let sel = fb.select(cond, null, nn);
                let lo = fb.cast(Opcode::PtrToInt, sel, TypeId::I8);
                let z8 = fb.const_int(TypeId::I8, 0);
                let is_lo_zero = fb.icmp(ICmpPred::Eq, lo, z8);
                fb.ret(&[is_lo_zero]);
                fb.finish();
            }
            let mut m = mb.finish();
            CfgSimplifyPass
                .run(
                    m.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg_opt,
                    &mut FunctionAnalysisCache::new(),
                )
                .unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_icmp = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .any(|iid| f.insts[iid.index()].op == Opcode::ICmp);
            assert!(
                has_icmp,
                "truncating PtrToInt(Select(c, null, nonnull)) -> I8 == 0 must NOT fold to c"
            );
        }
    }

    #[test]
    fn cfg_simplify_folds_number_serialize_four_branch_is_finite() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let test_vals: [(f64, i64); 9] = [
            (0.0, 1),
            (-0.0, 1),
            (1.0, 1),
            (-1.5, 1),
            (f64::INFINITY, 0),
            (f64::NEG_INFINITY, 0),
            (f64::NAN, 0),
            (-f64::NAN, 0),
            (f64::from_bits(1), 1),
        ];

        for variant in 0..2 {
            let mut mb = wz_ir::ModuleBuilder::new(target);
            let fid = mb.declare_function(
                if variant == 0 {
                    "number_serialize_is_finite_uge_eq"
                } else {
                    "number_serialize_is_finite_ugt_ne_shl_lshr"
                },
                vec![TypeId::F64],
                vec![TypeId::I64],
                wz_target::CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let f = fb.param(0);
                let bb0 = fb.create_block();
                let bb_mant0 = fb.create_block();
                let bb_mant_nz = fb.create_block();
                let bb_mant_nz_2 = fb.create_block();
                let bb_nonfin = fb.create_block();
                let bb_fin = fb.create_block();

                fb.switch_to_block(bb0);
                let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
                let man_mask = fb.const_int(TypeId::I64, 0x000f_ffff_ffff_ffff);
                let mant = fb.binop(Opcode::And, InstFlags::NONE, bits, man_mask);
                let z = fb.const_zero(TypeId::I64);
                let mant_zero = fb.icmp(ICmpPred::Eq, mant, z);
                fb.branch(mant_zero, bb_mant0, bb_mant_nz);

                fb.switch_to_block(bb_mant0);
                if variant == 0 {
                    let exp_mask = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
                    let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, exp_mask);
                    let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_mask);
                    fb.branch(is_inf, bb_nonfin, bb_fin);
                } else {
                    let one = fb.const_int(TypeId::I64, 1);
                    let sh53 = fb.const_int(TypeId::I64, 53);
                    let sh1 = fb.binop(Opcode::Shl, InstFlags::NONE, bits, one);
                    let exp = fb.binop(Opcode::LShr, InstFlags::NONE, sh1, sh53);
                    let exp_max = fb.const_int(TypeId::I64, 0x7ff);
                    let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_max);
                    fb.branch(is_inf, bb_nonfin, bb_fin);
                }

                fb.switch_to_block(bb_mant_nz);
                let one = fb.const_int(TypeId::I64, 1);
                let shl1 = fb.binop(Opcode::Shl, InstFlags::NONE, bits, one);
                let shl_thresh = fb.const_int(TypeId::I64, 0x7ffu128 << 53);
                if variant == 0 {
                    let is_not_fin = fb.icmp(ICmpPred::Uge, shl1, shl_thresh);
                    fb.branch(is_not_fin, bb_nonfin, bb_mant_nz_2);
                } else {
                    let is_nan = fb.icmp(ICmpPred::Ugt, shl1, shl_thresh);
                    fb.branch(is_nan, bb_nonfin, bb_mant_nz_2);
                }

                fb.switch_to_block(bb_mant_nz_2);
                let exp_mask = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
                let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, exp_mask);
                if variant == 0 {
                    let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_mask);
                    fb.branch(is_inf, bb_nonfin, bb_fin);
                } else {
                    // Inverted polarity in bb2 (`!= 0x7ff0... -> fin, nonfin`).
                    let is_fin = fb.icmp(ICmpPred::Ne, exp, exp_mask);
                    fb.branch(is_fin, bb_fin, bb_nonfin);
                }

                fb.switch_to_block(bb_nonfin);
                let r0 = fb.const_zero(TypeId::I64);
                fb.ret(&[r0]);
                fb.switch_to_block(bb_fin);
                let r1 = fb.const_int(TypeId::I64, 1);
                fb.ret(&[r1]);
                fb.finish();
            }

            let mut module = mb.finish();
            CfgSimplifyPass
                .run(
                    module.defined_func_mut(fid).unwrap(),
                    None,
                    &cfg,
                    &mut FunctionAnalysisCache::default(),
                )
                .unwrap();
            wz_ir::verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            assert_eq!(
                f.blocks.len(),
                3,
                "variant {variant}: 4-branch Number::serialize is_finite must collapse to 1 branch"
            );
            let bb0_insts: Vec<_> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()])
                .collect();
            assert!(
                bb0_insts.iter().any(|i| i.op == Opcode::LShr)
                    && bb0_insts.iter().any(|i| i.op == Opcode::And)
                    && bb0_insts.iter().any(|i| {
                        i.op == Opcode::ICmp && ICmpPred::from_u16(i.aux) == Some(ICmpPred::Ult)
                    }),
                "variant {variant}: must emit canonical LShr+And+ICmp(Ult)"
            );
            for (v, want) in test_vals {
                let res = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default())
                    .run(fid, &[wz_ir::InterpValue::f64(v)])
                    .unwrap();
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(want)]),
                    "variant {variant}: mismatch for v={v:?}"
                );
            }
        }
    }
}
