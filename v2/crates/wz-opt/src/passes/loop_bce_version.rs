//! Loop-entry bounds-check versioning (`LoopBceVersionPass`).
//!
//! For small innermost counted loops (`for iv in iv_start..iv_end`, `i32` or `i64`,
//! single or multiple latches such as `continue` edges) whose cold-exit bounds checks
//! are monotonic affine (`(iv << shift) + c < len`) or reverse-indexed (`k - iv < len`),
//! hoists a single exact validity guard into the preheader to dispatch between:
//! - a cloned fast loop with every proven bounds-check branch folded into an unconditional `Jump`,
//! - the untouched original checked loop as fallback (preserving exact panic indices on OOB).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, ColdTierMap, DomTree, LoopInfo};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, operand_pool_span, replace_terminator_target,
    replace_use_in_inst,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

#[path = "checked_fill.rs"]
mod checked_fill;
#[path = "cursor_bounds.rs"]
mod cursor_bounds;
#[path = "two_stream_merge.rs"]
mod two_stream_merge;
#[path = "monotone_tail.rs"]
mod monotone_tail;
#[path = "ordered_products.rs"]
mod ordered_products;
#[path = "quotient_loops.rs"]
mod quotient_loops;
#[path = "u8_bound_version.rs"]
mod u8_bound_version;
#[path = "row_checks.rs"]
mod row_checks;

const MAX_LOOP_BLOCKS: usize = 24;
const MAX_LOOP_INSTS: u32 = 140;
const MAX_CONST_OFF: u64 = 64;
const MAX_SCALE_SHIFT: u32 = 8;

/// Versions small innermost counted loops to hoist monotonic affine/reverse slice bounds checks
/// out of hot loops while preserving exact panic semantics via the untouched fallback loop.
pub struct LoopBceVersionPass;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundCheckKind {
    /// `(iv_ext << shift) + const_off <u len`
    ScaledAffine {
        shift: u32,
        const_off: u64,
        len: ValueId,
    },
    /// `(k - iv_ext) <u len` (with loop-invariant `k`)
    Reverse { k: ValueId, len: ValueId },
    Row(row_checks::Row),
}

#[derive(Clone, Debug)]
struct MatchedCheck {
    branch_bb: BlockId,
    hot_succ: BlockId,
    kind: BoundCheckKind,
}

struct FastRotatePlan {
    body_succ: BlockId,
    latch: BlockId,
    iv_next: ValueId,
    /// Maps each `hdr` PHI result to its original incoming value from `latch`.
    hdr_phi_latch_vals: FxHashMap<ValueId, ValueId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitUse {
    Inst(InstId),
    PhiInput(InstId, usize),
}

struct VersionPlan {
    ph: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    loop_blocks: Vec<BlockId>,
    iv_ty: TypeId,
    iv_start: ValueId,
    iv_end: ValueId,
    signed_stride: Option<ValueId>,
    signed_cursor: bool,
    exit_uses: FxHashMap<ValueId, Vec<ExitUse>>,
    check_ty: TypeId,
    checks: Vec<MatchedCheck>,
    rotate_fast: Option<FastRotatePlan>,
}

impl FunctionPass for LoopBceVersionPass {
    fn name(&self) -> &'static str {
        "loop-bce-version"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || crate::optimize_for_size(cfg.level)
            || func.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut claimed: FxHashSet<BlockId> = FxHashSet::default();
        let mut changed = false;

        if cfg.level == OptLevel::Aggressive
            && matches!(cfg.target.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
            && cfg.target.target.max_simd_width().bytes() >= 16
            && func.blocks.len() >= 6
            && crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
            for lp in &loops.loops {
                if func.blocks[lp.header.index()].cold {
                    continue;
                }
                let tier = tiers.tier(lp.header);
                if monotone_tail::run(func, graph, dom, lp, tier).is_some()
                    || two_stream_merge::run(func, graph, dom, lp, tier).is_some()
                    || ordered_products::run(func, graph, lp, tier).is_some()
                    || quotient_loops::run(func, graph, dom, lp, tier).is_some()
                    || super::index_ranges::sparse_scan::run(func, graph, dom, lp, tier, cfg).is_some()
                {
                    changed = true;
                    break;
                }
            }
            if changed {
                func.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
            for lp in loops.loops.iter().rev() {
                let tier = tiers.tier(lp.header);
                if !func.blocks[lp.header.index()].cold
                    && ((lp.blocks.len() == 3 && checked_fill::run(func, graph, dom, lp, tier).is_some())
                        || (cfg.target.target.arch == wz_target::Arch::AArch64
                            && Self::arm_scans(func, module, graph, lp, tier).is_some()))
                {
                    changed = true;
                    func.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    break;
                }
            }
        }

        if !has_cold_bounds_exit(func) {
            return Ok(if changed {
                PreservedAnalyses::NONE
            } else {
                PreservedAnalyses::ALL
            });
        }
        for _ in 0..orig_blocks {
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }
            let plan = {
                let (cfg_info, dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                loops
                    .loops
                    .iter()
                    .rev()
                    .find_map(|lp| {
                        if !lp.children.is_empty()
                            || lp.header.index() >= orig_blocks
                            || claimed.contains(&lp.header)
                        {
                            return None;
                        }
                        analyze_loop_bce_version(func, cfg_info, dom, lp, cold_tiers, cfg)
                    })
            };
            let Some(p) = plan else {
                break;
            };
            claimed.insert(p.hdr);
            apply_loop_bce_version(func, &p);
            func.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }
        changed |= u8_bound_version::try_version_u8_bounds(
            func, module, cfg, analyses, orig_blocks, &mut claimed,
        );

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn has_cold_bounds_exit(func: &Function) -> bool {
    let mut has_cold_term = false;
    let mut has_ult_icmp = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_valid()
            && matches!(
                func.insts[last.index()].op,
                Opcode::Unreachable | Opcode::Trap | Opcode::Invoke
            )
        {
            has_cold_term = true;
        }
        if !has_ult_icmp {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::ICmp
                    && matches!(
                        ICmpPred::from_u16(inst.aux),
                        Some(ICmpPred::Ult | ICmpPred::Uge | ICmpPred::Ugt | ICmpPred::Ule)
                    )
                {
                    has_ult_icmp = true;
                    break;
                }
            }
        }
        if has_cold_term && has_ult_icmp {
            return true;
        }
    }
    false
}

fn invert_icmp(p: ICmpPred) -> ICmpPred {
    match p {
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

fn is_cold_terminal_block(
    func: &Function,
    mut bb: BlockId,
    loop_set: &FxHashSet<BlockId>,
) -> bool {
    for _ in 0..4 {
        if loop_set.contains(&bb) || bb.index() >= func.blocks.len() {
            return false;
        }
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        let ti = func.insts[last.index()];
        match ti.op {
            Opcode::Unreachable | Opcode::Trap => return true,
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&ti);
                if ops.len() >= 2 {
                    bb = BlockId::new(ops[0]);
                    continue;
                }
                return false;
            }
            Opcode::Jump => {
                let ops = func.inst_raw_operands(&ti);
                if let Some(&dst) = ops.first() {
                    bb = BlockId::new(dst);
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn is_iv_or_zext(func: &Function, v: ValueId, iv_phi: ValueId) -> bool {
    if v == iv_phi {
        return true;
    }
    if let Some(m) = func.value_meta(v)
        && !m.flags.contains(ValueFlags::IS_PARAM)
    {
        let inst = func.insts[m.def as usize];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::ZExt && !ops.is_empty() && ValueId::new(ops[0]) == iv_phi {
            return true;
        }
    }
    false
}

fn match_scaled_iv(func: &Function, v: ValueId, iv_phi: ValueId) -> Option<u32> {
    if is_iv_or_zext(func, v, iv_phi) {
        return Some(0);
    }
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Shl if is_iv_or_zext(func, a, iv_phi) => {
            let (sh, _) = const_int_of(func, b)?;
            (sh <= u128::from(MAX_SCALE_SHIFT)).then_some(sh as u32)
        }
        Opcode::Mul => {
            let c = if is_iv_or_zext(func, a, iv_phi) {
                const_int_of(func, b)?.0
            } else if is_iv_or_zext(func, b, iv_phi) {
                const_int_of(func, a)?.0
            } else {
                return None;
            };
            if c.is_power_of_two() && c.trailing_zeros() <= MAX_SCALE_SHIFT {
                Some(c.trailing_zeros())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Matches `(iv_ext << shift) + const_c` or `k - iv_ext`.
fn match_bound_index(
    func: &Function,
    idx: ValueId,
    iv_phi: ValueId,
    len: ValueId,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<BoundCheckKind> {
    if let Some(shift) = match_scaled_iv(func, idx, iv_phi) {
        return Some(BoundCheckKind::ScaledAffine {
            shift,
            const_off: 0,
            len,
        });
    }
    let m = func.value_meta(idx)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Add => {
            if let Some((c, _)) = const_int_of(func, b)
                && c <= u128::from(MAX_CONST_OFF)
                && let Some(shift) = match_scaled_iv(func, a, iv_phi)
            {
                return Some(BoundCheckKind::ScaledAffine {
                    shift,
                    const_off: c as u64,
                    len,
                });
            }
            if let Some((c, _)) = const_int_of(func, a)
                && c <= u128::from(MAX_CONST_OFF)
                && let Some(shift) = match_scaled_iv(func, b, iv_phi)
            {
                return Some(BoundCheckKind::ScaledAffine {
                    shift,
                    const_off: c as u64,
                    len,
                });
            }
            None
        }
        Opcode::Sub => {
            if !loop_defs.contains(&a) && is_iv_or_zext(func, b, iv_phi) {
                Some(BoundCheckKind::Reverse { k: a, len })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_step_one(func: &Function, next_v: ValueId, iv_phi: ValueId) -> bool {
    let Some(m) = func.value_meta(next_v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == iv_phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == iv_phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn analyze_loop_bce_version(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<VersionPlan> {
    if lp.blocks.is_empty() || lp.blocks.len() > MAX_LOOP_BLOCKS || lp.latches.is_empty() {
        return None;
    }
    let hdr = lp.header;
    let tier = cold_tiers.tier(hdr);
    let orig_insts: u32 = lp
        .blocks
        .iter()
        .map(|&b| func.block_insts(b).count() as u32)
        .sum();
    if orig_insts == 0 || orig_insts > MAX_LOOP_INSTS {
        return None;
    }
    let orig_est = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    if !allow_loop_expansion(cfg.level, tier, orig_est, orig_est.saturating_mul(2)) {
        return None;
    }

    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    let mut external_preds = Vec::new();
    for &p in hdr_preds {
        if !loop_set.contains(&p) {
            external_preds.push(p);
        }
    }
    if external_preds.len() != 1 {
        return None;
    }
    let ph = external_preds[0];
    let ph_term = func.blocks[ph.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(
            func.insts[ph_term.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }
    // Every non-header loop block must only be entered from inside `loop_set`.
    for &bb in &lp.blocks {
        if bb == hdr {
            continue;
        }
        if cfg_info.preds(bb).iter().any(|p| !loop_set.contains(p)) {
            return None;
        }
    }

    // Reject loops with calls, EH, inline asm, or stack-slot allocations inside the loop body.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
                    | Opcode::LandingPad
                    | Opcode::Resume
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupPad
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
                    | Opcode::Switch
            ) {
                return None;
            }
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
        }
    }

    // Collect all exits out of `loop_set`, separating cold panic exits from normal exits.
    let mut normal_exits: Vec<(BlockId, BlockId)> = Vec::new();
    let mut cold_exit_branches: Vec<(BlockId, ValueId, BlockId, bool)> = Vec::new();
    for &bb in &lp.blocks {
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() {
            return None;
        }
        let ti = func.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let dst = BlockId::new(func.inst_raw_operands(&ti)[0]);
                if !loop_set.contains(&dst) {
                    if is_cold_terminal_block(func, dst, &loop_set) {
                        return None;
                    }
                    normal_exits.push((bb, dst));
                }
            }
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&ti);
                let (cond, bt, bf) = (
                    ValueId::new(ops[0]),
                    BlockId::new(ops[1]),
                    BlockId::new(ops[2]),
                );
                let t_in = loop_set.contains(&bt);
                let f_in = loop_set.contains(&bf);
                if t_in && f_in {
                    continue;
                }
                if !t_in && !f_in {
                    return None;
                }
                let (out_bb, in_bb, hot_on_true) = if t_in {
                    (bf, bt, true)
                } else {
                    (bt, bf, false)
                };
                if is_cold_terminal_block(func, out_bb, &loop_set) {
                    cold_exit_branches.push((bb, cond, in_bb, hot_on_true));
                } else {
                    normal_exits.push((bb, out_bb));
                }
            }
            _ => return None,
        }
    }

    if cold_exit_branches.is_empty() || normal_exits.is_empty() {
        return None;
    }
    let exit_bb = normal_exits[0].1;
    if normal_exits.iter().any(|&(_, dst)| dst != exit_bb) {
        return None;
    }

    // Find the counted integer IV and its continuation test.
    let (exit_src_bb, _) = if normal_exits.len() == 1 {
        normal_exits[0]
    } else {
        return None;
    };
    let top_tested = exit_src_bb == hdr && !lp.latches.contains(&hdr);
    if !top_tested && (lp.latches.len() != 1 || exit_src_bb != lp.latches[0]) {
        return None;
    }

    let exit_term = func.insts[func.blocks[exit_src_bb.index()].last_inst.index()];
    if exit_term.op != Opcode::Branch {
        return None;
    }
    let eops = func.inst_raw_operands(&exit_term);
    let (exit_cond, ebt, ebf) = (
        ValueId::new(eops[0]),
        BlockId::new(eops[1]),
        BlockId::new(eops[2]),
    );
    let cont_on_true = if ebf == exit_bb {
        true
    } else if ebt == exit_bb {
        false
    } else {
        return None;
    };
    let ecm = func.value_meta(exit_cond)?;
    if ecm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let eci = func.insts[ecm.def as usize];
    if eci.op != Opcode::ICmp {
        return None;
    }
    let eff_pred = if cont_on_true {
        ICmpPred::from_u16(eci.aux)?
    } else {
        invert_icmp(ICmpPred::from_u16(eci.aux)?)
    };
    let ecops = func.inst_raw_operands(&eci);
    let (ecl, ecr) = (ValueId::new(ecops[0]), ValueId::new(ecops[1]));

    let mut matched_iv = None;
    let mut signed_stride = None;
    let mut signed_cursor = false;
    for iid in func.block_insts(hdr) {
        let phi = func.insts[iid.index()];
        if phi.op != Opcode::Phi {
            break;
        }
        let Some(ty) = func.value_type(phi.result) else {
            continue;
        };
        if !matches!(ty, TypeId::I32 | TypeId::I64) {
            continue;
        }
        let incs = func.phi_incomings(&phi);
        let mut iv_start = None;
        let mut iv_next = None;
        let mut ok_phi = true;
        for (pred, val) in incs {
            if pred == ph {
                iv_start = Some(val);
            } else if loop_set.contains(&pred) {
                match iv_next {
                    None => iv_next = Some(val),
                    Some(prev) if prev == val => {}
                    _ => {
                        ok_phi = false;
                        break;
                    }
                }
            } else {
                ok_phi = false;
                break;
            }
        }
        if !ok_phi {
            continue;
        }
        let (Some(iv_start), Some(iv_next)) = (iv_start, iv_next) else {
            continue;
        };
        if loop_defs.contains(&iv_start) {
            continue;
        }
        let tested = if top_tested { phi.result } else { iv_next };
        let mut unit_cursor = false;
        let mut stride = None;
        let iv_end = match eff_pred {
            ICmpPred::Slt
                if top_tested
                    && ecl == tested
                    && lp.latches.len() == 1
                    && is_step_one(func, iv_next, tested) =>
            {
                unit_cursor = true;
                ecr
            }
            ICmpPred::Slt if top_tested && ecl == tested && lp.latches.len() == 1 => {
                // A variable stride is useful for strided memory walks. Keep
                // it invariant, and guard its direction and final increment.
                let meta = func.value_meta(iv_next)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) || !loop_defs.contains(&iv_next) {
                    continue;
                }
                let add = &func.insts[meta.def as usize];
                if add.op != Opcode::Add || add.flags != InstFlags::NONE {
                    continue;
                }
                let &[a, b] = func.inst_raw_operands(add) else {
                    continue;
                };
                let step = if a == tested.raw() {
                    ValueId::new(b)
                } else if b == tested.raw() {
                    ValueId::new(a)
                } else {
                    continue;
                };
                if loop_defs.contains(&step) || const_int_of(func, step).is_some() {
                    continue;
                }
                stride = Some(step);
                ecr
            }
            _ if !is_step_one(func, iv_next, phi.result) => continue,
            ICmpPred::Ult | ICmpPred::Ne if ecl == tested => ecr,
            ICmpPred::Ugt | ICmpPred::Ne if ecr == tested => ecl,
            _ => continue,
        };
        if loop_defs.contains(&iv_end) || func.value_type(iv_end) != Some(ty) {
            continue;
        }
        signed_cursor = unit_cursor;
        signed_stride = stride;
        matched_iv = Some((ty, phi.result, iv_start, iv_end, iv_next));
        break;
    }
    let (iv_ty, iv_phi, iv_start, iv_end, iv_next) = matched_iv?;

    // Every cold exit branch in the loop must match a hoistable monotonic bounds check,
    // and all matched checks must agree on integer width (`I64` or `I32`, >= `iv_ty`).
    let cursor_match = if signed_cursor && cold_exit_branches.len() == 2
        && cfg_info.preds(exit_bb) == [hdr] && func.insts[ph_term.index()].op == Opcode::Jump
        && cursor_bounds::can_rotate(func, lp, iv_next)
    {
        cursor_bounds::find(func, cfg_info, lp, ph, iv_start, iv_end, iv_phi)
    } else { None };
    let row = signed_cursor && cursor_match.is_none();
    if row && (cfg.target.target.arch != wz_target::Arch::AArch64 || tier != crate::Tier::Hot
        || cfg.level != OptLevel::Aggressive || iv_ty != TypeId::I64 || cold_exit_branches.len() > 2
        || row_checks::has_fp(func, &lp.blocks))
    { return None; }
    let mut primary = false;
    let mut secondary = false;
    let mut checks = Vec::with_capacity(cold_exit_branches.len());
    let mut check_ty: Option<TypeId> = None;
    for (branch_bb, cond, hot_succ, hot_on_true) in cold_exit_branches {
        let cm = func.value_meta(cond)?;
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            return None;
        }
        let mut pred = ICmpPred::from_u16(ci.aux)?;
        if !hot_on_true {
            pred = invert_icmp(pred);
        }
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (idx_v, len_v) = match pred {
            ICmpPred::Ult => (cl, cr),
            ICmpPred::Ugt => (cr, cl),
            _ => return None,
        };
        if loop_defs.contains(&len_v) {
            return None;
        }
        let cty = func.value_type(len_v)?;
        if !matches!(cty, TypeId::I32 | TypeId::I64) || cty.int_bits()? < iv_ty.int_bits()? {
            return None;
        }
        match check_ty {
            None => check_ty = Some(cty),
            Some(prev) if prev == cty => {}
            _ => return None,
        }
        let kind = if let Some((cursor, len)) = cursor_match {
            if len != len_v || cty != iv_ty || (idx_v != iv_phi && idx_v != cursor) {
                return None;
            }
            primary |= idx_v == iv_phi;
            secondary |= idx_v == cursor;
            BoundCheckKind::ScaledAffine {
                shift: 0,
                const_off: 0,
                len,
            }
        } else if row {
            row_checks::analyze(func, &loop_defs, iv_phi, idx_v, len_v)?
        } else {
            match_bound_index(func, idx_v, iv_phi, len_v, &loop_defs)?
        };
        checks.push(MatchedCheck {
            branch_bb,
            hot_succ,
            kind,
        });
    }
    let check_ty = check_ty?;
    if cursor_match.is_some() && !(primary && secondary) {
        return None;
    }

    // For a runtime stride handle only the direct bounds check on
    // the counter, with matching widths and no offset.
    if signed_stride.is_some()
        && (iv_ty != check_ty
            || checks.len() != 1
            || !matches!(
                checks[0].kind,
                BoundCheckKind::ScaledAffine {
                    shift: 0,
                    const_off: 0,
                    ..
                }
            ))
    {
        return None;
    }
    let profitable = signed_stride.is_some()
        || checks.len() >= 2
        || checks.iter().any(|c| match c.kind {
            BoundCheckKind::Reverse { .. } | BoundCheckKind::Row(_) => true,
            BoundCheckKind::ScaledAffine { shift, .. } => shift > 0,
        });
    if !profitable {
        return None;
    }

    // Only the normal exit merges the two versions. Bounds panics and their
    // unwind cleanups still read the checked loop's values. Stop at re-entry
    // because a fresh iteration defines those values again.
    let mut after_exit = vec![false; func.blocks.len()];
    let mut pending = vec![exit_bb];
    after_exit[exit_bb.index()] = true;
    while let Some(bb) = pending.pop() {
        for &succ in cfg_info.succs(bb) {
            if !after_exit[succ.index()] && !loop_set.contains(&succ) {
                after_exit[succ.index()] = true;
                pending.push(succ);
            }
        }
    }

    let require_local = signed_stride.is_some()
        || cfg_info.preds(exit_bb).iter().any(|p| !loop_set.contains(p));
    let mut exit_uses: FxHashMap<ValueId, Vec<ExitUse>> = FxHashMap::default();
    for (bi, &reached) in after_exit.iter().enumerate() {
        if !reached {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                // Existing exit phis get new incoming edges during cloning.
                // Other phis read their inputs on the predecessor edges.
                if bb != exit_bb {
                    let (inputs, _) = func.inst_raw_operands(inst).as_chunks::<2>();
                    for (i, &[pred, raw]) in inputs.iter().enumerate() {
                        let pred = BlockId::new(pred);
                        let v = ValueId::new(raw);
                        if after_exit[pred.index()] && loop_defs.contains(&v) {
                            if require_local || !dom.dominates(exit_bb, pred) {
                                return None;
                            }
                            exit_uses.entry(v).or_default().push(ExitUse::PhiInput(iid, i));
                        }
                    }
                }
                continue;
            }
            let mut escapes = false;
            for_each_inst_value_use(func, inst, |v| {
                if loop_defs.contains(&v) {
                    escapes = true;
                    let users = exit_uses.entry(v).or_default();
                    if users.last() != Some(&ExitUse::Inst(iid)) {
                        users.push(ExitUse::Inst(iid));
                    }
                }
            });
            // A join reached both normally and on unwind would need its own phi.
            if escapes && (require_local || !dom.dominates(exit_bb, bb)) {
                return None;
            }
        }
    }

    // For single-latch top-tested loops whose header contains only PHIs and pure non-escaping
    // arithmetic/compare instructions, emit the cloned fast loop directly as bottom-tested:
    // `guard_bb` already proved `iv_start <u iv_end`, eliminating the redundant entry check and
    // letting `iv_next = iv + step` sink to the end of `fast_latch` (eliminating backedge copies).
    let rotate_fast = if top_tested && lp.latches.len() == 1 {
        let latch = lp.latches[0];
        let body_succ = if ebf == exit_bb { ebt } else { ebf };
        let latch_term = func.blocks[latch.index()].last_inst;
        let latch_jumps_to_hdr = latch_term.is_valid()
            && (func.insts[latch_term.index()].op == Opcode::Jump
                && func
                    .inst_raw_operands(&func.insts[latch_term.index()])
                    .first()
                    .copied()
                    == Some(hdr.raw())
                || checks
                    .iter()
                    .any(|c| c.branch_bb == latch && c.hot_succ == hdr));
        let hdr_term = func.blocks[hdr.index()].last_inst;
        let mut hdr_pure = loop_set.contains(&body_succ) && latch_jumps_to_hdr;
        let mut hdr_non_phi_defs: FxHashSet<ValueId> = FxHashSet::default();
        let mut hdr_phi_latch_vals: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        if hdr_pure {
            for iid in func.block_insts(hdr) {
                if iid == hdr_term {
                    continue;
                }
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Phi => {
                        let incs = func.phi_incomings(&inst);
                        if let Some(&(_, lv)) = incs.iter().find(|&&(pred, _)| pred == latch) {
                            hdr_phi_latch_vals.insert(inst.result, lv);
                        } else {
                            hdr_pure = false;
                            break;
                        }
                    }
                    Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::ICmp
                    | Opcode::Add
                    | Opcode::Sub
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Shl
                    | Opcode::LShr
                    | Opcode::AShr
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast => {
                        if inst.result.is_valid() {
                            hdr_non_phi_defs.insert(inst.result);
                        }
                    }
                    _ => {
                        hdr_pure = false;
                        break;
                    }
                }
            }
        }
        if hdr_pure && !hdr_non_phi_defs.is_empty() {
            // Rotation skips the last header visit. Only header phis have
            // a replacement on the fast exit, including in existing exit phis.
            hdr_pure = !exit_uses.keys().any(|v| hdr_non_phi_defs.contains(v));
            for iid in func.block_insts(exit_bb) {
                let inst = &func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                func.for_each_phi_incoming(inst, |pred, v| {
                    if loop_set.contains(&pred) && hdr_non_phi_defs.contains(&v) {
                        hdr_pure = false;
                    }
                });
            }
        }
        hdr_pure.then_some(FastRotatePlan {
            body_succ,
            latch,
            iv_next,
            hdr_phi_latch_vals,
        })
    } else {
        None
    };

    // The empty range bypasses both versions. This needs a pure
    // header, a plain preheader and no live-out to repair.
    if signed_stride.is_some()
        && (rotate_fast.is_none()
            || func.insts[ph_term.index()].op != Opcode::Jump
            || func
                .block_insts(exit_bb)
                .next()
                .is_some_and(|id| func.insts[id.index()].op == Opcode::Phi)
            || !func.block_insts(hdr).all(|id| {
                matches!(
                    func.insts[id.index()].op,
                    Opcode::Phi | Opcode::ICmp | Opcode::Branch
                )
            }))
    {
        return None;
    }
    if signed_cursor && rotate_fast.is_none() {
        return None;
    }
    Some(VersionPlan {
        ph,
        hdr,
        exit_bb,
        loop_blocks: lp.blocks.clone(),
        iv_ty,
        iv_start,
        iv_end,
        signed_stride,
        signed_cursor,
        exit_uses,
        check_ty,
        checks,
        rotate_fast,
    })
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, ops: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn append_const(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let iid = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(iid.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn rename_phi_pred_in_block(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in phis {
        let inst = func.insts[phi_id.index()];
        let (start, len) = operand_pool_span(func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == old_pred.raw() {
                func.operand_pool[start + i] = new_pred.raw();
            }
            i += 2;
        }
    }
}

fn add_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let mut words = func.inst_raw_operands(&inst).to_vec();
    words.push(pred.raw());
    words.push(val.raw());
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = ops_start;
    func.insts[phi_id.index()].ops_len = ops_len;
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let first = func.blocks[bb.index()].first_inst;
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let iid = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: val,
        ops_start,
        ops_len,
        aux: 0,
    };
    if first.is_valid() {
        func.insert_inst_before(first, inst);
    } else {
        func.append_inst(bb, inst);
    }
    val
}

fn apply_loop_bce_version(func: &mut Function, p: &VersionPlan) {
    let check_map: FxHashMap<BlockId, BlockId> = p
        .checks
        .iter()
        .map(|c| (c.branch_bb, c.hot_succ))
        .collect();

    let guard_bb = func.create_block();
    let slow_bridge = func.create_block();
    func.blocks[guard_bb.index()].region = func.blocks[p.ph.index()].region;
    func.blocks[slow_bridge.index()].region = func.blocks[p.ph.index()].region;
    func.blocks[slow_bridge.index()].cold = true;
    // Mark the guard branch heavily biased toward the fast unchecked loop so layout
    // keeps the fast loop contiguous fallthrough and sinks the checked fallback loop.
    func.branch_weights.push((guard_bb, 2000, 1));

    // Create cloned fast blocks.
    let mut block_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &bb in &p.loop_blocks {
        let fbb = func.create_block();
        func.blocks[fbb.index()].cold = func.blocks[bb.index()].cold;
        func.blocks[fbb.index()].region = func.blocks[bb.index()].region;
        block_map.insert(bb, fbb);
    }
    let fast_hdr = block_map[&p.hdr];

    // Rewire `ph -> guard_bb`, `slow_bridge -> hdr`.
    if p.signed_stride.is_some() {
        func.unlink_inst(func.blocks[p.ph.index()].last_inst);
        let run = append_val(
            func,
            p.ph,
            Opcode::ICmp,
            TypeId::I1,
            &[p.iv_start.raw(), p.iv_end.raw()],
            ICmpPred::Slt as u16,
        );
        append_void(
            func,
            p.ph,
            Opcode::Branch,
            &[run.raw(), guard_bb.raw(), p.exit_bb.raw()],
        );
    } else {
        replace_terminator_target(func, p.ph, p.hdr, guard_bb);
    }
    rename_phi_pred_in_block(func, p.hdr, p.ph, slow_bridge);
    append_void(func, slow_bridge, Opcode::Jump, &[p.hdr.raw()]);

    // Build exact preheader validity guard in `guard_bb`.
    let cty = p.check_ty;
    let cbits = cty.int_bits().unwrap_or(64);
    let umax: u128 = if cbits == 64 {
        u128::from(u64::MAX)
    } else {
        u128::from(u32::MAX)
    };
    let iv_start_ext = if p.iv_ty == cty {
        p.iv_start
    } else {
        append_val(func, guard_bb, Opcode::ZExt, cty, &[p.iv_start.raw()], 0)
    };
    let iv_end_ext = if p.iv_ty == cty {
        p.iv_end
    } else {
        append_val(func, guard_bb, Opcode::ZExt, cty, &[p.iv_end.raw()], 0)
    };

    // Require `iv_start <u iv_end` so `iv_end_ext >= 1` (`last = iv_end_ext - 1` never wraps)
    // and empty loops fall directly into the original loop (which exits immediately).
    let mut ok = append_val(
        func,
        guard_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[iv_start_ext.raw(), iv_end_ext.raw()],
        ICmpPred::Ult as u16,
    );
    if p.signed_cursor {
        // Together signed and unsigned start < end imply the same sign.
        // Empty or sign-crossing ranges retain the original checked loop.
        let entered = append_val(
            func,
            guard_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[p.iv_start.raw(), p.iv_end.raw()],
            ICmpPred::Slt as u16,
        );
        ok = append_val(
            func,
            guard_bb,
            Opcode::And,
            TypeId::I1,
            &[ok.raw(), entered.raw()],
            0,
        );
    }
    if let Some(stride) = p.signed_stride {
        // start <u end <= signed_max makes both endpoints nonnegative.
        // stride <= signed_max - end ensures even the update from end-1
        // cannot wrap. Any failed proof falls back to the original loop.
        let max = append_const(
            func,
            guard_bb,
            cty,
            (1u128 << (cty.int_bits().unwrap() - 1)) - 1,
        );
        let zero = append_const(func, guard_bb, cty, 0);
        let slack = append_val(
            func,
            guard_bb,
            Opcode::Sub,
            cty,
            &[max.raw(), p.iv_end.raw()],
            0,
        );
        for (a, b, pred) in [
            (p.iv_end, max, ICmpPred::Ule),
            (stride, zero, ICmpPred::Sgt),
            (stride, slack, ICmpPred::Ule),
        ] {
            let test = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[a.raw(), b.raw()],
                pred as u16,
            );
            ok = append_val(
                func,
                guard_bb,
                Opcode::And,
                TypeId::I1,
                &[ok.raw(), test.raw()],
                0,
            );
        }
    }
    let mut last_val: Option<ValueId> = None;
    let mut get_last = |func: &mut Function| -> ValueId {
        if let Some(lv) = last_val {
            lv
        } else {
            let c1 = append_const(func, guard_bb, cty, 1);
            let lv = append_val(
                func,
                guard_bb,
                Opcode::Sub,
                cty,
                &[iv_end_ext.raw(), c1.raw()],
                0,
            );
            last_val = Some(lv);
            lv
        }
    };

    // Deduplicate affine checks by `(shift, len)` keeping the largest `const_off`.
    let mut affine_groups: Vec<(u32, ValueId, u64)> = Vec::new();
    let mut reverse_checks: Vec<(ValueId, ValueId)> = Vec::new();
    for c in &p.checks {
        match c.kind {
            BoundCheckKind::ScaledAffine {
                shift,
                const_off,
                len,
            } => {
                if let Some(entry) = affine_groups
                    .iter_mut()
                    .find(|(s, l, _)| *s == shift && *l == len)
                {
                    entry.2 = entry.2.max(const_off);
                } else {
                    affine_groups.push((shift, len, const_off));
                }
            }
            BoundCheckKind::Row(r) => ok = row_checks::guard(func, guard_bb, p, r, ok),
            BoundCheckKind::Reverse { k, len } => {
                if !reverse_checks.contains(&(k, len)) {
                    reverse_checks.push((k, len));
                }
            }
        }
    }

    // If `Reverse(k, len)` is checked for `len`, its guard (`(iv_end - 1) <= k && k < len`)
    // already implies `iv_end <= len`, making `ScaledAffine(shift=0, const_off=0, len)` redundant.
    affine_groups.retain(|&(shift, len, max_c)| {
        !(shift == 0 && max_c == 0 && reverse_checks.iter().any(|&(_, rlen)| rlen == len))
    });

    // The incoming edge for the cursor pair already proves end <u len.
    for (shift, len, max_c) in affine_groups {
        if p.signed_cursor {
            continue;
        }
        if shift > 0 && max_c < (1u64 << shift) {
            // Exact single-check fast path: `iv_end_ext <= (len >> shift)`.
            let csh = append_const(func, guard_bb, cty, u128::from(shift));
            let lim = append_val(func, guard_bb, Opcode::LShr, cty, &[len.raw(), csh.raw()], 0);
            let cond = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[iv_end_ext.raw(), lim.raw()],
                ICmpPred::Ule as u16,
            );
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), cond.raw()], 0);
        } else if shift == 0 && max_c == 0 {
            let cond = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[iv_end_ext.raw(), len.raw()],
                ICmpPred::Ule as u16,
            );
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), cond.raw()], 0);
        } else if shift == 0 && max_c == 1 {
            // Since `iv_start < iv_end`, `iv <= iv_end - 1`, so `iv + 1 <= iv_end`;
            // checking `iv_end <u len` proves both no-wrap and `iv + 1 < len` in 1 instruction.
            let cond = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[iv_end_ext.raw(), len.raw()],
                ICmpPred::Ult as u16,
            );
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), cond.raw()], 0);
        } else {
            let last = get_last(func);
            let max_last_val = (umax - u128::from(max_c)) >> shift;
            let c_max_last = append_const(func, guard_bb, cty, max_last_val);
            let nw = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[last.raw(), c_max_last.raw()],
                ICmpPred::Ule as u16,
            );
            let scaled = if shift == 0 {
                last
            } else {
                let csh = append_const(func, guard_bb, cty, u128::from(shift));
                append_val(func, guard_bb, Opcode::Shl, cty, &[last.raw(), csh.raw()], 0)
            };
            let hi = if max_c == 0 {
                scaled
            } else {
                let cc = append_const(func, guard_bb, cty, u128::from(max_c));
                append_val(func, guard_bb, Opcode::Add, cty, &[scaled.raw(), cc.raw()], 0)
            };
            let in_bnd = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[hi.raw(), len.raw()],
                ICmpPred::Ult as u16,
            );
            let both = append_val(
                func,
                guard_bb,
                Opcode::And,
                TypeId::I1,
                &[nw.raw(), in_bnd.raw()],
                0,
            );
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), both.raw()], 0);
        }
    }

    for (k, len) in reverse_checks {
        // When `iv_end == (k + 1) >> 1` and `iv_start < iv_end`, `1 <= k < umax` and
        // `iv_end - 1 < iv_end <= k` holds unconditionally, so `last <= k` is redundant.
        let end_is_half_kp1 = func
            .value_meta(iv_end_ext)
            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
            .is_some_and(|m| {
                let inst = func.insts[m.def as usize];
                let ops = func.inst_raw_operands(&inst);
                if inst.op == Opcode::LShr
                    && ops.len() >= 2
                    && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
                    && let Some(am) = func.value_meta(ValueId::new(ops[0]))
                    && !am.flags.contains(ValueFlags::IS_PARAM)
                {
                    let ai = func.insts[am.def as usize];
                    let aops = func.inst_raw_operands(&ai);
                    if ai.op == Opcode::Add && aops.len() >= 2 {
                        let (a0, a1) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                        return (a0 == k && const_int_of(func, a1).is_some_and(|(c, _)| c == 1))
                            || (a1 == k && const_int_of(func, a0).is_some_and(|(c, _)| c == 1));
                    }
                }
                false
            });
        // `k - iv_start < len` guarantees `k - iv <= k - iv_start < len`.
        let max_rev = if const_int_of(func, iv_start_ext).is_some_and(|(c, _)| c == 0) {
            k
        } else {
            append_val(
                func,
                guard_bb,
                Opcode::Sub,
                cty,
                &[k.raw(), iv_start_ext.raw()],
                0,
            )
        };
        let in_bnd = append_val(
            func,
            guard_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[max_rev.raw(), len.raw()],
            ICmpPred::Ult as u16,
        );
        if end_is_half_kp1 {
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), in_bnd.raw()], 0);
        } else {
            let last = get_last(func);
            // `last <= k` guarantees `k - iv` never underflows for `iv in iv_start..iv_end`.
            let no_uf = append_val(
                func,
                guard_bb,
                Opcode::ICmp,
                TypeId::I1,
                &[last.raw(), k.raw()],
                ICmpPred::Ule as u16,
            );
            let both = append_val(
                func,
                guard_bb,
                Opcode::And,
                TypeId::I1,
                &[no_uf.raw(), in_bnd.raw()],
                0,
            );
            ok = append_val(func, guard_bb, Opcode::And, TypeId::I1, &[ok.raw(), both.raw()], 0);
        }
    }

    append_void(
        func,
        guard_bb,
        Opcode::Branch,
        &[ok.raw(), fast_hdr.raw(), slow_bridge.raw()],
    );

    // Clone all instructions in `loop_blocks` in two phases (allocate ValueIds first so
    // backedge PHI references resolve cleanly across any block order).
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut cloned_insts: Vec<(BlockId, InstId, Inst, Vec<u32>)> = Vec::new();
    for &bb in &p.loop_blocks {
        let fbb = block_map[&bb];
        let term_id = func.blocks[bb.index()].last_inst;
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in bb_insts {
            let orig_inst = func.insts[iid.index()];
            if iid == term_id
                && let Some(&hot_succ) = check_map.get(&bb)
            {
                let dst = block_map[&hot_succ];
                let mut stub = orig_inst;
                stub.op = Opcode::Jump;
                stub.flags = InstFlags::NONE;
                stub.result = ValueId::INVALID;
                stub.aux = 0;
                cloned_insts.push((fbb, iid, stub, vec![dst.raw()]));
                continue;
            }
            let raw_ops = func.inst_raw_operands(&orig_inst).to_vec();
            let mut new_inst = orig_inst;
            if orig_inst.result.is_valid() {
                let ty = func.value_type(orig_inst.result).unwrap();
                let flags = func.values[orig_inst.result.index()].flags;
                let placeholder_iid = func.insts.len() as u32;
                let nv = func.alloc_value(placeholder_iid, ty, flags);
                val_map.insert(orig_inst.result, nv);
                new_inst.result = nv;
            }
            cloned_insts.push((fbb, iid, new_inst, raw_ops));
        }
    }

    let remap_val = |v: ValueId, vm: &FxHashMap<ValueId, ValueId>| -> ValueId {
        vm.get(&v).copied().unwrap_or(v)
    };
    let remap_blk = |b: BlockId, bm: &FxHashMap<BlockId, BlockId>| -> BlockId {
        bm.get(&b).copied().unwrap_or(b)
    };

    for (fbb, _orig_iid, mut inst, mut raw_ops) in cloned_insts {
        match inst.op {
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                // `ops_start` indexes `aux_consts` directly; keep unchanged.
            }
            Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Trap
            | Opcode::Unreachable
            | Opcode::Fence => {
                // Non-ValueId raw operands (`slot`/`global` indices).
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Phi => {
                let mut i = 0;
                while i + 1 < raw_ops.len() {
                    let pred = BlockId::new(raw_ops[i]);
                    let val = ValueId::new(raw_ops[i + 1]);
                    let new_pred = if fbb == fast_hdr && pred == slow_bridge {
                        guard_bb
                    } else {
                        remap_blk(pred, &block_map)
                    };
                    raw_ops[i] = new_pred.raw();
                    raw_ops[i + 1] = remap_val(val, &val_map).raw();
                    i += 2;
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Jump => {
                if !raw_ops.is_empty() {
                    raw_ops[0] = remap_blk(BlockId::new(raw_ops[0]), &block_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Branch => {
                if raw_ops.len() >= 3 {
                    raw_ops[0] = remap_val(ValueId::new(raw_ops[0]), &val_map).raw();
                    raw_ops[1] = remap_blk(BlockId::new(raw_ops[1]), &block_map).raw();
                    raw_ops[2] = remap_blk(BlockId::new(raw_ops[2]), &block_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Load | Opcode::AtomicLoad => {
                if !raw_ops.is_empty() {
                    raw_ops[0] = remap_val(ValueId::new(raw_ops[0]), &val_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                if raw_ops.len() >= 2 {
                    raw_ops[0] = remap_val(ValueId::new(raw_ops[0]), &val_map).raw();
                    raw_ops[1] = remap_val(ValueId::new(raw_ops[1]), &val_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for w in raw_ops.iter_mut().take(3) {
                    *w = remap_val(ValueId::new(*w), &val_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
            _ => {
                for w in &mut raw_ops {
                    *w = remap_val(ValueId::new(*w), &val_map).raw();
                }
                let (ops_start, ops_len) = func.push_operands(&raw_ops);
                inst.ops_start = ops_start;
                inst.ops_len = ops_len;
            }
        }
        let actual_iid = func.append_inst(fbb, inst);
        if inst.result.is_valid() {
            func.values[inst.result.index()].def = actual_iid.raw();
        }
    }

    // Update existing PHIs in `exit_bb` with matching edges from the cloned fast loop.
    let fast_exit_val = |orig_v: ValueId| -> ValueId {
        if let Some(ref rot) = p.rotate_fast
            && let Some(&latch_v) = rot.hdr_phi_latch_vals.get(&orig_v)
        {
            return val_map.get(&latch_v).copied().unwrap_or(latch_v);
        }
        val_map.get(&orig_v).copied().unwrap_or(orig_v)
    };
    if let Some(ref rot) = p.rotate_fast {
        let fast_body = block_map[&rot.body_succ];
        let fast_latch = block_map[&rot.latch];
        let fast_iv_next = val_map[&rot.iv_next];

        // Replace `fast_hdr`'s top-test Branch with an unconditional Jump to `fast_body`
        // (`guard_bb` already verified `iv_start <u iv_end`).
        let fast_hdr_term = func.blocks[fast_hdr.index()].last_inst;
        func.unlink_inst(fast_hdr_term);
        append_void(func, fast_hdr, Opcode::Jump, &[fast_body.raw()]);

        // Remove `fast_latch`'s `Jump(fast_hdr)`.
        let fast_latch_term = func.blocks[fast_latch.index()].last_inst;
        func.unlink_inst(fast_latch_term);

        // Only header phis read the increment on the backedge. An internal phi can read it
        // before the latch, so count that use when deciding whether to sink the increment.
        let fast_set_tmp: FxHashSet<BlockId> = block_map.values().copied().collect();
        let mut iv_next_used_in_body = false;
        'use_scan: for &fbb in &fast_set_tmp {
            for iid in func.block_insts(fbb) {
                let inst = func.insts[iid.index()];
                if fbb == fast_hdr && inst.op == Opcode::Phi {
                    continue;
                }
                for_each_inst_value_use(func, &inst, |u| {
                    if u == fast_iv_next {
                        iv_next_used_in_body = true;
                    }
                });
                if iv_next_used_in_body {
                    break 'use_scan;
                }
            }
        }
        if !iv_next_used_in_body {
            let def_iid = InstId::new(func.values[fast_iv_next.index()].def);
            let def_inst = func.insts[def_iid.index()];
            func.unlink_inst(def_iid);
            let new_iid = func.append_inst(fast_latch, def_inst);
            func.values[fast_iv_next.index()].def = new_iid.raw();
        }

        // Emit bottom-tested exit branch: `br (fast_iv_next <u iv_end), fast_hdr, exit_bb`.
        let cond = append_val(
            func,
            fast_latch,
            Opcode::ICmp,
            TypeId::I1,
            &[fast_iv_next.raw(), p.iv_end.raw()],
            ICmpPred::Ult as u16,
        );
        append_void(
            func,
            fast_latch,
            Opcode::Branch,
            &[cond.raw(), fast_hdr.raw(), p.exit_bb.raw()],
        );
        func.branch_weights.push((fast_latch, 10, 1));
    }

    let exit_phis: Vec<InstId> = func
        .block_insts(p.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        for (pred, orig_v) in incs {
            if let Some(ref rot) = p.rotate_fast
                && pred == p.hdr
            {
                let fast_pred = block_map[&rot.latch];
                let fast_v = fast_exit_val(orig_v);
                add_phi_incoming(func, phi_id, fast_pred, fast_v);
            } else if let Some(&fast_pred) = block_map.get(&pred) {
                let fast_v = fast_exit_val(orig_v);
                add_phi_incoming(func, phi_id, fast_pred, fast_v);
            }
        }
    }

    // Collect loop blocks exiting to `exit_bb` and insert LCSSA PHIs for any direct outside uses
    // of loop-defined values (guaranteed valid since we verified `exit_bb` has no external preds
    // whenever any such direct use exists).
    let mut exit_preds: Vec<(BlockId, BlockId)> = Vec::new();
    if let Some(ref rot) = p.rotate_fast {
        exit_preds.push((p.hdr, block_map[&rot.latch]));
    } else {
        for &bb in &p.loop_blocks {
            let last = func.blocks[bb.index()].last_inst;
            if last.is_valid() {
                let term = func.insts[last.index()];
                if func.terminator_succs(&term).contains(&p.exit_bb) {
                    exit_preds.push((bb, block_map[&bb]));
                }
            }
        }
    }
    for (&orig_v, users) in &p.exit_uses {
        let ty = func.value_type(orig_v).unwrap();
        let fast_v = fast_exit_val(orig_v);
        let mut incs = Vec::with_capacity(exit_preds.len() * 2);
        for &(sp, fp) in &exit_preds {
            incs.push((sp, orig_v));
            incs.push((fp, fast_v));
        }
        let merged_v = insert_phi_at_top(func, p.exit_bb, ty, &incs);
        for &user in users {
            match user {
                ExitUse::Inst(iid) => {
                    replace_use_in_inst(func, iid, orig_v, merged_v);
                }
                ExitUse::PhiInput(iid, i) => {
                    let (start, _) = operand_pool_span(func, &func.insts[iid.index()]);
                    let input = &mut func.operand_pool[start + 2 * i + 1];
                    debug_assert_eq!(*input, orig_v.raw());
                    *input = merged_v.raw();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        TargetSpec, TrapCode, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::LoopBceVersionPass;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn versions_fannkuch_reverse_swap_loop_and_preserves_oob_panic() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Reverses `buf[0..=k]` via `for i in 0..((k+1)>>1)` with bounds checks on `i` and `k-i`.
        let fid = mb.declare_function(
            "flip_prefix",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let len = fb.param(0);
            let k = fb.param(1);
            let slot = fb.create_slot(128, 8);
            let entry = fb.create_block();
            let init_hdr = fb.create_block();
            let init_body = fb.create_block();
            let flip_pre = fb.create_block();
            let flip_hdr = fb.create_block();
            let flip_ok1 = fb.create_block();
            let flip_ok2 = fb.create_block();
            let flip_panic = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            fb.jump(init_hdr);

            fb.switch_to_block(init_hdr);
            let (ip, ii) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let ic = fb.icmp(ICmpPred::Ult, ii, len);
            fb.branch(ic, init_body, flip_pre);

            fb.switch_to_block(init_body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, ii, c3);
            let ptr = fb.ptr_offset(base, off);
            let val = fb.add(ii, c1);
            fb.store(ptr, val, 8);
            let ii_next = fb.add(ii, c1);
            fb.add_phi_incoming(ip, init_body, ii_next);
            fb.jump(init_hdr);

            fb.switch_to_block(flip_pre);
            let kp1 = fb.add(k, c1);
            let k2 = fb.binop(Opcode::LShr, InstFlags::NONE, kp1, c1);
            fb.jump(flip_hdr);

            fb.switch_to_block(flip_hdr);
            let (fp, fi) = fb.phi(TypeId::I64, &[(flip_pre, c0)]);
            let fc = fb.icmp(ICmpPred::Ult, fi, k2);
            fb.branch(fc, flip_ok1, done);

            fb.switch_to_block(flip_ok1);
            let c_i = fb.icmp(ICmpPred::Ult, fi, len);
            fb.branch(c_i, flip_ok2, flip_panic);

            fb.switch_to_block(flip_ok2);
            let rev = fb.sub(k, fi);
            let c_r = fb.icmp(ICmpPred::Ult, rev, len);
            let flip_body = fb.create_block();
            fb.branch(c_r, flip_body, flip_panic);

            fb.switch_to_block(flip_panic);
            fb.trap(TrapCode::BoundsCheck);

            fb.switch_to_block(flip_body);
            let off_a = fb.binop(Opcode::Shl, InstFlags::NONE, fi, c3);
            let off_b = fb.binop(Opcode::Shl, InstFlags::NONE, rev, c3);
            let pa = fb.ptr_offset(base, off_a);
            let pb = fb.ptr_offset(base, off_b);
            let va = fb.load(pa, TypeId::I64, 8);
            let vb = fb.load(pb, TypeId::I64, 8);
            fb.store(pa, vb, 8);
            fb.store(pb, va, 8);
            let fi_next = fb.add(fi, c1);
            fb.add_phi_incoming(fp, flip_body, fi_next);
            fb.jump(flip_hdr);

            fb.switch_to_block(done);
            let v0 = fb.load(base, TypeId::I64, 8);
            fb.ret(&[v0]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);

        for &(len, k) in &[(11i64, 0i64), (11, 1), (11, 5), (11, 10)] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(len), InterpValue::i64(k)],
                InterpConfig::default(),
            )
            .expect("versioned reverse loop must match scalar bit-for-bit");
            verify_module(&after).unwrap();
        }
    }

    #[test]
    fn versions_crows_scaled_multi_latch_loop_eliminating_all_checks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Models `crows::look_around` `for j in from..to` (`u32` IV, `ZExt << 3`, 2 checks, 2 latches).
        let fid = mb.declare_function(
            "scan_slots",
            vec![TypeId::I32, TypeId::I32, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let from = fb.param(0);
            let to = fb.param(1);
            let len = fb.param(2);
            let slot = fb.create_slot(512, 8);

            let entry = fb.create_block();
            let hdr = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let panic_bb = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            let c0_64 = fb.const_int(TypeId::I64, 0);
            let c1_32 = fb.const_int(TypeId::I32, 1);
            let c3_64 = fb.const_int(TypeId::I64, 3);
            let c7_64 = fb.const_int(TypeId::I64, 7);
            let c2_64 = fb.const_int(TypeId::I64, 2);
            // Seed a few bytes in slot[0..64]
            fb.store(base, c7_64, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (jp, j) = fb.phi(TypeId::I32, &[(entry, from)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(entry, c0_64)]);
            let in_rng = fb.icmp(ICmpPred::Ult, j, to);
            fb.branch(in_rng, b0, exit_bb);

            fb.switch_to_block(b0);
            let j64 = fb.cast(Opcode::ZExt, j, TypeId::I64);
            let s = fb.binop(Opcode::Shl, InstFlags::NONE, j64, c3_64);
            let ok0 = fb.icmp(ICmpPred::Ult, s, len);
            fb.branch(ok0, b1, panic_bb);

            fb.switch_to_block(b1);
            let s7 = fb.add(s, c7_64);
            let ok7 = fb.icmp(ICmpPred::Ult, s7, len);
            fb.branch(ok7, b2, panic_bb);

            fb.switch_to_block(panic_bb);
            fb.trap(TrapCode::BoundsCheck);

            fb.switch_to_block(b2);
            let j_next = fb.add(j, c1_32);
            let off0 = fb.binop(Opcode::Shl, InstFlags::NONE, s, c2_64);
            let p0 = fb.ptr_offset(base, off0);
            let v0 = fb.load(p0, TypeId::I32, 4);
            let v0_64 = fb.cast(Opcode::ZExt, v0, TypeId::I64);
            let skip = fb.icmp(ICmpPred::Eq, v0_64, c0_64);
            let b_add = fb.create_block();
            fb.branch(skip, hdr, b_add);

            fb.switch_to_block(b_add);
            let acc_next = fb.add(acc, v0_64);
            fb.jump(hdr);

            fb.add_phi_incoming(jp, b2, j_next);
            fb.add_phi_incoming(ap, b2, acc);
            fb.add_phi_incoming(jp, b_add, j_next);
            fb.add_phi_incoming(ap, b_add, acc_next);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);

        for &(f, t, l) in &[(0i32, 0i32, 64i64), (0, 8, 64), (2, 8, 64)] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[
                    InterpValue::i32(f),
                    InterpValue::i32(t),
                    InterpValue::i64(l),
                ],
                InterpConfig::default(),
            )
            .expect("multi-latch scaled versioned loop must match scalar");
            verify_module(&after).unwrap();
        }
    }
}
