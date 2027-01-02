//! Full unrolling of small constant-trip integer loops (normally up to 8 iterations, step `±1`)
//! before `SroaMem2RegPass` (`-O3`).
//!
//! Targets small counted loops over stack arrays—including 2-level triangular nests such as
//! `for i in 0..5 { for j in (i + 1)..5 { ... } }` (`nbody`)—so constant indices expose
//! `NoEscape` stack slots to full SROA scalarization into registers.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::Tier;
use crate::analysis::{CfgInfo, ColdTierMap, DomTree, LoopInfo};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, remove_phi_incoming,
    replace_terminator_target, replace_use_in_inst,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    cfg_has_rpo_back_edge,
};

mod bit_scan;
mod break_index;
mod byte_word_scan;
mod dispatch;
mod iv_switch;
mod mask_scan;
mod ptr_bound;
mod side_values;
pub(crate) use mask_scan::late_unroll;
mod reverse_product;
#[path = "short_insertion.rs"]
mod short_insertion;
const NORMAL_TRIP: usize = 8;
const MAX_TRIP: usize = 16;
const MAX_DIV_EXPANSION: usize = 384;
const MAX_RECURSIVE_EXPANSION: usize = 512;
const MAX_LOOP_BLOCKS: usize = 16;
// Lowering an inlined switch may leave many short forwarding blocks.
// Permit a wider CFG only when unrolling folds the selector itself.
const MAX_DISPATCH_BLOCKS: usize = 32;
const MAX_LOOP_INSTS: usize = 140;
const MAX_EXPANDED_INSTS: usize = 720;
const MAX_UNROLLS_PER_FN: usize = 40;

/// Fully unrolls small constant-trip integer loops (normally up to 8 iterations) at `-O3`.
#[derive(Copy, Clone, Debug, Default)]
pub struct SmallConstLoopUnrollPass;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum UnrollShape {
    /// `hdr` tests exit condition (`Branch(cond, body0, exit_bb)`), `latch` jumps to `hdr`.
    TopTested { body0: BlockId },
    /// `hdr` holds body + exit test (`Branch(cond, latch, exit_bb)`), `latch` is empty `Jump(hdr)`.
    BottomTestedHdr { body0: BlockId },
    /// `latch` tests backedge condition (`Branch(cond, hdr, exit_bb)`).
    BottomTested,
}

struct SmallUnrollPlan {
    outside_preds: Vec<BlockId>,
    hdr: BlockId,
    latch: BlockId,
    exit_bb: BlockId,
    shape: UnrollShape,
    /// `lp.blocks` in RPO order (`blocks[0] == hdr`).
    blocks: Vec<BlockId>,
    /// Header `Phi`s: `(phi_iid, phi_val, init_val, back_val)`.
    hdr_phis: Vec<(InstId, ValueId, ValueId, ValueId)>,
    iv_idx: usize,
    iv_ty: TypeId,
    iv_init: u128,
    iv_step: i64,
    ptr_iv: Option<ptr_bound::PtrIv>,
    trip: usize,
    clonable_side_exits: FxHashSet<BlockId>,
    dedicated_exit: bool,
    break_index: Option<break_index::Merge>,
    side_values: side_values::Exits,
    masks: Option<mask_scan::Masks>,
}

impl FunctionPass for SmallConstLoopUnrollPass {
    fn name(&self) -> &'static str {
        "small-const-loop-unroll"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg_opt.level != OptLevel::Aggressive
            || func.meta.cold
            || func.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }
        // Cheap syntactic pre-check: must have at least one `ICmp` with a constant operand
        // and at least one backedge.
        let has_const_icmp = (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::ICmp {
                    return false;
                }
                let ops = func.inst_raw_operands(&inst);
                ops.len() >= 2
                    && (const_int_of(func, ValueId::new(ops[0])).is_some()
                        || const_int_of(func, ValueId::new(ops[1])).is_some())
            })
        });
        if !(has_const_icmp || ptr_bound::has_const_ptr_icmp(func))
            || !cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut changed = short_insertion::run(func, analyses);
        if byte_word_scan::run(func, cfg_opt, analyses) { changed = true; }
        // Rebuilding the CFG after an unroll must not refill the mask budget.
        let mut mask_attempts = mask_scan::MAX_ATTEMPTS;
        for _ in 0..MAX_UNROLLS_PER_FN {
            // Drain any dead constant guard branches skipping a loop header (e.g. `5 < 5`
            // exposed after unrolling an outer `0..5` around `(i+1)..5`) without charging
            // them against the unroll budget.
            for _ in 0..16 {
                if analyses.loop_forest(func).loops.is_empty() {
                    break;
                }
                if try_fold_const_preheader_skip(func, analyses) {
                    changed = true;
                    func.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                } else {
                    break;
                }
            }
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }

            let plan = {
                let (cfg, dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found = None;
                // Outer-before-inner order so `0..5` unrolls first, turning `(i+1)..5` into
                // constant-init inner loops on subsequent iterations.
                for lp in &loops.loops {
                    if let Some(mut p) = analyze_loop(
                        func,
                        cfg,
                        dom,
                        lp,
                        cold_tiers,
                        cfg_opt.target.target.arch,
                        false,
                        MaskSearch::Normal(&mut mask_attempts),
                    ) {
                        if cfg_opt.target.target.arch == wz_target::Arch::AArch64 && cold_tiers.tier(lp.header) == Tier::Hot && lp.blocks.len() <= 3 {
                            p.hdr_phis.extend(crate::pipeline::fp_loops::arg_extrema::run(func, cfg, lp));
                        }
                        found = Some(p);
                        break;
                    }
                }
                found
            };
            let Some(plan) = plan else {
                break;
            };
            emit_unrolled_small_loop(func, &plan);
            func.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }

        Ok(if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// Evaluates an integer value to a constant `(value, bit_width)`, folding 1-level constant
/// `Add`/`Sub` (e.g. `Add(ConstInt(k), ConstInt(1))` exposed immediately after outer unroll).
fn eval_const_int(func: &Function, v: ValueId, depth: u8) -> Option<(u128, u8)> {
    if let Some(c) = const_int_of(func, v) {
        return Some(c);
    }
    if depth >= 2 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            let (a, wa) = eval_const_int(func, ValueId::new(ops[0]), depth + 1)?;
            let (b, wb) = eval_const_int(func, ValueId::new(ops[1]), depth + 1)?;
            if wa != wb {
                return None;
            }
            let mask = mask_bits(wa);
            let res = if inst.op == Opcode::Add {
                a.wrapping_add(b) & mask
            } else {
                a.wrapping_sub(b) & mask
            };
            Some((res, wa))
        }
        _ => None,
    }
}

#[inline]
fn mask_bits(width: u8) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    }
}

#[inline]
fn sext(v: u128, width: u8) -> i128 {
    let shift = 128u8.saturating_sub(width);
    ((v << shift) as i128) >> shift
}

fn eval_icmp(pred: ICmpPred, lhs: u128, rhs: u128, width: u8) -> bool {
    let m = mask_bits(width);
    let (a, b) = (lhs & m, rhs & m);
    match pred {
        ICmpPred::Eq => a == b,
        ICmpPred::Ne => a != b,
        ICmpPred::Ult => a < b,
        ICmpPred::Ule => a <= b,
        ICmpPred::Ugt => a > b,
        ICmpPred::Uge => a >= b,
        ICmpPred::Slt => sext(a, width) < sext(b, width),
        ICmpPred::Sle => sext(a, width) <= sext(b, width),
        ICmpPred::Sgt => sext(a, width) > sext(b, width),
        ICmpPred::Sge => sext(a, width) >= sext(b, width),
    }
}

fn swap_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
    }
}

/// If a loop header's unique outside predecessor ends in `Branch(const_icmp, hdr, skip)` where
/// the branch statically takes `skip` (e.g. `5 < 5`), fold it to `Jump(skip)` so the dead
/// 0-trip loop disappears immediately.
fn try_fold_const_preheader_skip(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let fold = {
        let (cfg, _dom, loops) = analyses.cfg_dom_loops(func);
        let mut found = None;
        for lp in &loops.loops {
            let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
            let preds = cfg.preds(lp.header);
            let outside: Vec<BlockId> = preds
                .iter()
                .copied()
                .filter(|p| !loop_set.contains(p))
                .collect();
            if outside.len() != 1 {
                continue;
            }
            let pre = outside[0];
            let term_id = func.blocks[pre.index()].last_inst;
            if !term_id.is_valid() {
                continue;
            }
            let term = func.insts[term_id.index()];
            if term.op != Opcode::Branch {
                continue;
            }
            let ops = func.inst_raw_operands(&term);
            if ops.len() < 3 {
                continue;
            }
            let cond = ValueId::new(ops[0]);
            let t_bb = BlockId::new(ops[1]);
            let f_bb = BlockId::new(ops[2]);
            if (t_bb == lp.header) == (f_bb == lp.header) {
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
            let Some(pred) = ICmpPred::from_u16(cinst.aux) else {
                continue;
            };
            let cops = func.inst_raw_operands(&cinst);
            if cops.len() < 2 {
                continue;
            }
            let Some((a, wa)) = eval_const_int(func, ValueId::new(cops[0]), 0) else {
                continue;
            };
            let Some((b, wb)) = eval_const_int(func, ValueId::new(cops[1]), 0) else {
                continue;
            };
            if wa != wb {
                continue;
            }
            let taken = if eval_icmp(pred, a, b, wa) {
                t_bb
            } else {
                f_bb
            };
            if taken != lp.header {
                found = Some((pre, term_id, lp.header, taken));
                break;
            }
        }
        found
    };
    let Some((pre, term_id, hdr, skip_bb)) = fold else {
        return false;
    };
    let (ops_start, ops_len) = func.push_operands(&[skip_bb.raw()]);
    func.insts[term_id.index()] = Inst {
        op: Opcode::Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start,
        ops_len,
        aux: 0,
    };
    remove_phi_incoming(func, hdr, pre);
    true
}

/// Checks if `back_v` is `iv + step` with `step ∈ {-1, +1}`.
fn match_unit_step(func: &Function, iv: ValueId, back_v: ValueId) -> Option<i64> {
    let meta = func.value_meta(back_v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let other = if a == iv {
                b
            } else if b == iv {
                a
            } else {
                return None;
            };
            let (c, w) = const_int_of(func, other)?;
            let s = sext(c, w);
            (s == 1 || s == -1).then_some(s as i64)
        }
        Opcode::Sub if ops.len() >= 2 && ValueId::new(ops[0]) == iv => {
            let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
            let s = sext(c, w);
            (s == 1 || s == -1).then_some(-(s as i64))
        }
        Opcode::ExtractResult if inst.aux == 0 && !ops.is_empty() => {
            let pm = func.value_meta(ValueId::new(ops[0]))?;
            if pm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let pinst = func.insts[pm.def as usize];
            if pinst.op != Opcode::AddOverflow || pinst.flags.contains(InstFlags::SIGNED) {
                return None;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
            let other = if a == iv {
                b
            } else if b == iv {
                a
            } else {
                return None;
            };
            let (c, _) = const_int_of(func, other)?;
            (c == 1).then_some(1)
        }
        _ => None,
    }
}

fn is_plain_direct_self_call(func: &Function, inst: &Inst) -> bool {
    if inst.op != Opcode::Call || func.sig.variadic || inst.flags != InstFlags::NONE {
        return false;
    }
    matches!(
        func.aux_calls.get(inst.aux as usize),
        Some(CallData {
            target: CallTarget::Direct(callee),
            fixed_arg_count: None,
            funclet: None,
        }) if *callee == func.id
    )
}

fn is_forbidden_unroll_op(op: Opcode) -> bool {
    op.is_eh_pad()
        || matches!(
            op,
            Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::Switch
                | Opcode::Resume
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
        )
}

// Dedicated breaks may carry stores but no definitions. Cloning the edge
// preserves their order and only the taken iteration performs the stores.
fn is_simple_break(
    f: &Function,
    cfg: &CfgInfo,
    from: BlockId,
    bb: BlockId,
    loop_set: &FxHashSet<BlockId>,
    recursive: bool,
) -> bool {
    let b = &f.blocks[bb.index()];
    if cfg.preds(bb) != [from]
        || b.region.is_valid()
        || b.last_inst.is_invalid()
        || (recursive && b.first_inst != b.last_inst)
        || (!recursive
            && (b.first_inst == b.last_inst
                || f.block_insts(bb).take(4).count() > 3
                || !f.block_insts(bb).all(|id| {
                    let i = f.insts[id.index()];
                    id == b.last_inst
                        || (i.op == Opcode::Store
                            && i.flags == InstFlags::NONE
                            && !i.result.is_valid())
                })))
    {
        return false;
    }
    let term = &f.insts[b.last_inst.index()];
    if term.op != Opcode::Jump {
        return false;
    }
    let dest = BlockId::new(f.inst_raw_operands(term)[0]);
    if loop_set.contains(&dest) || f.blocks[dest.index()].region.is_valid() || dest == bb {
        return false;
    }
    f.block_insts(dest)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
        .all(|id| f.insts[id.index()].ops_len <= 1024)
}

fn is_clonable_cold_terminal_block(
    func: &Function,
    bb: BlockId,
    loop_set: &FxHashSet<BlockId>,
) -> bool {
    if loop_set.contains(&bb) {
        return false;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    let term_op = func.insts[last.index()].op;
    // A terminal panic invoke has no normal continuation. Both unchanged
    // destinations must accept another incoming edge without repairing phis.
    if term_op == Opcode::Invoke {
        let invoke = func.insts[last.index()];
        let ops = func.inst_raw_operands(&invoke);
        if func.blocks[bb.index()].first_inst != last
            || !func.blocks[bb.index()].cold
            || func.blocks[bb.index()].region.is_valid()
            || invoke.result.is_valid()
            || ops.len() < 2
            || !matches!(
                func.aux_calls.get(invoke.aux as usize),
                Some(wz_ir::CallData {
                    target: wz_ir::CallTarget::Direct(_),
                    funclet: None,
                    fixed_arg_count: None
                })
            )
        {
            return false;
        }
        let normal = BlockId::new(ops[0]);
        let unwind = BlockId::new(ops[1]);
        return !loop_set.contains(&normal)
            && !loop_set.contains(&unwind)
            && func
                .block_insts(normal)
                .next()
                .is_some_and(|i| func.insts[i.index()].op == Opcode::Unreachable)
            && func
                .block_insts(unwind)
                .next()
                .is_some_and(|i| matches!(func.insts[i.index()].op, Opcode::LandingPad | Opcode::CleanupPad));
    }
    if !matches!(term_op, Opcode::Unreachable | Opcode::Trap) {
        return false;
    }
    let mut n = 0usize;
    for iid in func.block_insts(bb) {
        n += 1;
        if n > 12 {
            return false;
        }
        let op = func.insts[iid.index()].op;
        if op == Opcode::Phi || op.is_eh_pad() || matches!(op, Opcode::Invoke | Opcode::InlineAsm | Opcode::InlineAsmBr) {
            return false;
        }
    }
    true
}

fn analyze_small_const_loop(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    arch: wz_target::Arch,
    late: bool,
) -> Option<SmallUnrollPlan> {
    // Existing late dispatch retries never opt into mask specialization.
    analyze_loop(func, cfg, dom, lp, cold_tiers, arch, late, MaskSearch::Off)
}

enum MaskSearch<'a> {
    Off,
    Normal(&'a mut usize),
    LateOnly,
}

#[allow(clippy::too_many_arguments)]
fn analyze_loop(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    arch: wz_target::Arch,
    late: bool,
    search: MaskSearch<'_>,
) -> Option<SmallUnrollPlan> {
    let hdr = lp.header;
    if hdr.index() == 0
        || func.blocks[hdr.index()].cold
        || cold_tiers.tier(hdr) == Tier::Cold
        || lp.blocks.len() > MAX_DISPATCH_BLOCKS
        || lp.latches.len() != 1
    {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg.preds(hdr);
    let outside_preds: Vec<BlockId> = hdr_preds
        .iter()
        .copied()
        .filter(|&p| !loop_set.contains(&p))
        .collect();
    if outside_preds.is_empty()
        || !hdr_preds.contains(&latch)
        || hdr_preds.len() != outside_preds.len() + 1
    {
        return None;
    }
    for &pre in &outside_preds {
        let pre_term = func.blocks[pre.index()].last_inst;
        if !pre_term.is_valid() {
            return None;
        }
        let pti = func.insts[pre_term.index()];
        match pti.op {
            Opcode::Jump if BlockId::new(func.inst_raw_operands(&pti)[0]) == hdr => {}
            Opcode::Branch => {
                let pops = func.inst_raw_operands(&pti);
                if pops.len() < 3 || (BlockId::new(pops[1]) == hdr) == (BlockId::new(pops[2]) == hdr) {
                    return None;
                }
            }
            _ => return None,
        }
    }

    // Collect loop instruction count and reject forbidden ops.
    let mut total_insts = 0usize;
    // A recursive call is neither duplicated nor skipped dynamically.
    // Keep it in its original conditional block, never in a top test.
    let mut recursive = false;
    let mut has_switch = false;
    let mut loop_def_vals: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            total_insts += 1;
            if total_insts > MAX_LOOP_INSTS {
                return None;
            }
            let inst = func.insts[iid.index()];
            if is_plain_direct_self_call(func, &inst) {
                if bb == hdr || recursive || !lp.children.is_empty() {
                    return None;
                }
                recursive = true;
            } else if inst.op == Opcode::Switch {
                has_switch = true;
            } else if is_forbidden_unroll_op(inst.op) {
                return None;
            }
            if inst.result.is_valid() {
                loop_def_vals.insert(inst.result);
            }
        }
    }

    // Collect header PHIs (all outside predecessors must pass the same incoming value, or
    // the same constant integer for the IV PHI which is re-materialized per unrolled iteration).
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId, ValueId)> = Vec::new();
    let mut phi_const_only: Vec<bool> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() != hdr_preds.len() * 2 {
            return None;
        }
        let (mut back_v, mut init_v, mut init_const, mut same_id) = (None, None, None, true);
        for &[b_raw, v_raw] in ops.as_chunks::<2>().0 {
            let (b, v) = (BlockId::new(b_raw), ValueId::new(v_raw));
            if b == latch {
                if back_v.replace(v).is_some() {
                    return None;
                }
            } else if outside_preds.contains(&b) {
                match init_v {
                    None => {
                        init_v = Some(v);
                        init_const = eval_const_int(func, v, 0);
                    }
                    Some(prev) if prev == v => {}
                    Some(_) => {
                        if init_const != Some(eval_const_int(func, v, 0)?) {
                            return None;
                        }
                        same_id = false;
                    }
                }
            } else {
                return None;
            }
        }
        hdr_phis.push((iid, inst.result, init_v?, back_v?));
        phi_const_only.push(!same_id);
    }
    if hdr_phis.is_empty() {
        return None;
    }

    // Identify TopTested vs BottomTested shape and exit condition.
    let latch_term = func.blocks[latch.index()].last_inst;
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !latch_term.is_valid() || !hdr_term.is_valid() {
        return None;
    }
    let lti = func.insts[latch_term.index()];

    let mut shapes: Vec<(UnrollShape, BlockId, BlockId, ValueId, bool)> = Vec::with_capacity(2);
    if lti.op == Opcode::Jump && BlockId::new(func.inst_raw_operands(&lti)[0]) == hdr {
        if hdr == latch {
            return None;
        }
        let empty_latch = (lp.blocks.len() == 2 && func.blocks[latch.index()].first_inst == latch_term)
            .then_some(latch);
        let (shape, exit_bb, cond, cont_on_true) =
            ptr_bound::match_header_test(func, cfg, &loop_set, hdr, hdr_term, empty_latch)?;
        shapes.push((shape, hdr, exit_bb, cond, cont_on_true));
    } else if lti.op == Opcode::Branch {
        let lops = func.inst_raw_operands(&lti);
        if lops.len() < 3 {
            return None;
        }
        let (cond, t_bb, f_bb) = (
            ValueId::new(lops[0]),
            BlockId::new(lops[1]),
            BlockId::new(lops[2]),
        );
        if t_bb == hdr && !loop_set.contains(&f_bb) {
            shapes.push((UnrollShape::BottomTested, latch, f_bb, cond, true));
        } else if f_bb == hdr && !loop_set.contains(&t_bb) {
            shapes.push((UnrollShape::BottomTested, latch, t_bb, cond, false));
        } else {
            return None;
        }
        // Pre-`LoopRotatePass` early-break loops (e.g. `httparse`'s 8-byte tail loop)
        // test the bound in `hdr` while `latch` branches back to `hdr` or to a break block.
        if hdr != latch
            && let Some((shape, exit_bb, hcond, hcont)) =
                ptr_bound::match_header_test(func, cfg, &loop_set, hdr, hdr_term, None)
        {
            shapes.push((shape, hdr, exit_bb, hcond, hcont));
        }
    } else {
        return None;
    }

    let max_trip = if late || side_values::allow_trip32(func, lp, cold_tiers, total_insts) { 32 } else { MAX_TRIP };
    let mut ptr_iv_opt: Option<ptr_bound::PtrIv> = None;
    let mut matched = None;
    for (shape, exit_src, exit_bb, exit_cond, cont_on_true) in shapes {
        let Some(cmeta) = func.value_meta(exit_cond) else { continue; };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) { continue; }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp { continue; }
        let Some(pred) = ICmpPred::from_u16(cinst.aux) else { continue; };
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 { continue; }
        let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        if let Some((tested_val, end_c, end_w, norm_pred)) = eval_const_int(func, rhs, 0)
            .map(|(c, w)| (lhs, c, w, pred))
            .or_else(|| eval_const_int(func, lhs, 0).map(|(c, w)| (rhs, c, w, swap_pred(pred))))
        {
            for (idx, &(_, phi_val, init_v, back_v)) in hdr_phis.iter().enumerate() {
                let Some(ty) = func.value_type(phi_val) else { continue; };
                let Some(w) = ty.int_bits() else { continue; };
                if w != end_w { continue; }
                let matches_tested = match shape {
                    UnrollShape::TopTested { .. } => tested_val == phi_val,
                    UnrollShape::BottomTested | UnrollShape::BottomTestedHdr { .. } => tested_val == back_v || tested_val == phi_val,
                };
                if !matches_tested { continue; }
                let Some((init_c, iw)) = eval_const_int(func, init_v, 0) else { continue; };
                if iw != w { continue; }
                let Some(step) = match_unit_step(func, phi_val, back_v) else { continue; };
                let mask = mask_bits(w);
                let step_u = if step > 0 { 1u128 } else { mask };
                let trip = match shape {
                    UnrollShape::TopTested { .. } => {
                        let mut cur = init_c & mask;
                        let mut t = None;
                        for k in 0..=max_trip {
                            let cmp = eval_icmp(norm_pred, cur, end_c, w);
                            if !(if cont_on_true { cmp } else { !cmp }) {
                                t = Some(k);
                                break;
                            }
                            cur = cur.wrapping_add(step_u) & mask;
                        }
                        t
                    }
                    UnrollShape::BottomTested | UnrollShape::BottomTestedHdr { .. } => {
                        let tests_next = tested_val == back_v;
                        let mut cur = init_c & mask;
                        let mut t = None;
                        for k in 1..=max_trip {
                            let next = cur.wrapping_add(step_u) & mask;
                            let cmp = eval_icmp(norm_pred, if tests_next { next } else { cur }, end_c, w);
                            if !(if cont_on_true { cmp } else { !cmp }) {
                                t = Some(k);
                                break;
                            }
                            cur = next;
                        }
                        t
                    }
                };
                if let Some(trip) = trip {
                    matched = Some((shape, exit_src, exit_bb, idx, ty, init_c & mask, step, trip));
                    break;
                }
            }
        } else if !recursive && lp.children.is_empty()
            && let Some((idx, piv, trip)) = ptr_bound::match_ptr_iv(func, shape, &hdr_phis, pred, lhs, rhs, cont_on_true, NORMAL_TRIP)
        {
            ptr_iv_opt = Some(piv);
            matched = Some((shape, exit_src, exit_bb, idx, TypeId::PTR, 0, piv.step, trip));
        }
        if matched.is_some() {
            break;
        }
    }
    let (shape, exit_src, exit_bb, iv_idx, iv_ty, iv_init, iv_step, trip) = matched?;
    if phi_const_only.iter().enumerate().any(|(i, &c)| c && i != iv_idx) {
        return None;
    }
    if recursive
        && (total_insts.saturating_mul(trip) > MAX_RECURSIVE_EXPANSION
            || lp
                .blocks
                .iter()
                .any(|b| func.blocks[b.index()].region.is_valid()))
    {
        return None;
    }
    let iv = hdr_phis[iv_idx].1;
    let switch_taken = if has_switch {
        if ptr_iv_opt.is_some() { return None; }
        Some(iv_switch::collect_taken_targets(func, lp, iv, iv_ty, iv_init, iv_step, trip)?)
    } else {
        None
    };
    // A tiny dispatch using the counter as both a shift and a branch
    // selector becomes constant even if it encloses one other loop.
    let shifted_dispatch = trip <= 3
        && lp.children.len() == 1
        && total_insts * trip <= 384
        && lp.blocks.iter().any(|&bb| {
            func.block_insts(bb).any(|id| {
                let i = &func.insts[id.index()];
                i.op == Opcode::ICmp
                    && matches!(ICmpPred::from_u16(i.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                    && func.inst_raw_operands(i).contains(&iv.raw())
            })
        })
        && lp.blocks.iter().any(|&bb| {
            func.block_insts(bb).any(|id| {
                let i = &func.insts[id.index()];
                i.op == Opcode::Shl && func.inst_raw_operands(i)[0] == iv.raw()
            })
        });
    if lp.blocks.len() > MAX_LOOP_BLOCKS
        && !shifted_dispatch
        && !has_switch
        && !(recursive && trip <= 4 && lp.children.is_empty())
        && (trip > 4
            || !lp.children.is_empty()
            || !lp.blocks.iter().any(|&bb| {
                func.block_insts(bb).any(|id| {
                    let i = &func.insts[id.index()];
                    i.op == Opcode::ICmp
                        && i.aux == ICmpPred::Eq as u16
                        && func.inst_raw_operands(i)[0] == iv.raw()
                        && const_int_of(func, ValueId::new(func.inst_raw_operands(i)[1])).is_some()
                })
            }))
    {
        return None;
    }
    let early_exit_32 = !recursive && ptr_iv_opt.is_none() && side_values::wants_early_exit_unroll(func, lp, cold_tiers, arch, total_insts, trip);
    if trip > NORMAL_TRIP && recursive {
        if trip > 12
            || !lp.blocks.iter().any(|&bb| {
                func.block_insts(bb).any(|id| {
                    let i = &func.insts[id.index()];
                    if i.op != Opcode::Shl {
                        return false;
                    }
                    let &[lhs, rhs] = func.inst_raw_operands(i) else {
                        return false;
                    };
                    if !matches!(const_int_of(func, ValueId::new(lhs)), Some((1, _))) {
                        return false;
                    }
                    let Some(m) = func.value_meta(ValueId::new(rhs)) else {
                        return false;
                    };
                    if m.flags.contains(ValueFlags::IS_PARAM) {
                        return false;
                    }
                    let mask = &func.insts[m.def as usize];
                    rhs == iv.raw()
                        || (mask.op == Opcode::And
                            && func.inst_raw_operands(mask)[0] == iv.raw()
                            && const_int_of(func, ValueId::new(func.inst_raw_operands(mask)[1]))
                                .is_some())
                })
            })
        {
            return None;
        }
    } else if trip > NORMAL_TRIP && !late && !early_exit_32
        && !((lp.children.is_empty()
            && cold_tiers.tier(hdr) == Tier::Hot
            && total_insts * trip <= 288
            && matches!(arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
            && (reverse_product::matches(func, lp, iv) || bit_scan::matches(func, lp, iv)))
            || (cold_tiers.tier(hdr) == Tier::Hot
                && dispatch::wants_extended_unroll(func, lp, iv, total_insts, trip)))
    {
        let iv = hdr_phis[iv_idx].1;
        if trip > MAX_TRIP || total_insts.saturating_mul(trip) > MAX_DIV_EXPANSION
            || !lp.children.is_empty()
            || !lp.blocks.iter().any(|&bb| {
                func.block_insts(bb).any(|id| {
                    let inst = &func.insts[id.index()];
                    if !matches!(
                        inst.op,
                        Opcode::SDiv | Opcode::SRem | Opcode::UDiv | Opcode::URem
                    ) {
                        return false;
                    }
                    let &[lhs, rhs] = func.inst_raw_operands(inst) else {
                        return false;
                    };
                    lhs == iv.raw()
                        && const_int_of(func, ValueId::new(rhs)).is_some_and(|(v, w)| {
                            v > 1
                                && (!matches!(inst.op, Opcode::SDiv | Opcode::SRem)
                                    || v < 1u128 << (w - 1))
                        })
                })
            })
        {
            return None;
        }
    }
    if trip == 0 {
        if outside_preds.len() != 1
            || !matches!(shape, UnrollShape::TopTested { .. })
            || cfg.preds(exit_bb).contains(&outside_preds[0])
        {
            return None;
        }
    } else if total_insts.saturating_mul(trip) > if late || early_exit_32 { 864 } else { MAX_EXPANDED_INSTS } {
        return None;
    }

    // Verify all exits out of `loop_set`: normal exit, cold terminals or explicit breaks.
    let mut breaks = FxHashSet::default();
    let mut break_index = None;
    let countdown = !recursive
        && ptr_iv_opt.is_none()
        && (2..=NORMAL_TRIP).contains(&trip)
        && iv_step == -1
        && matches!(shape, UnrollShape::TopTested { .. })
        && hdr_phis.len() == 1
        && lp.children.is_empty()
        && !lp
            .blocks
            .iter()
            .any(|b| func.blocks[b.index()].region.is_valid());
    let can_share = matches!(arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
        && ptr_iv_opt.is_none()
        && lp.children.is_empty()
        && (2..=4).contains(&trip)
        && matches!(shape, UnrollShape::BottomTested)
        && !lp
            .blocks
            .iter()
            .any(|b| func.blocks[b.index()].region.is_valid());
    let mask_only = matches!(search, MaskSearch::LateOnly);
    let masks = if can_share && arch == wz_target::Arch::AArch64
        && iv_step == 1
        && hdr_phis.len() == 1
        && total_insts <= 32
        && mask_scan::candidate(lp)
        && !matches!(search, MaskSearch::Off)
        && !matches!(&search, MaskSearch::Normal(left) if **left == 0)
        && let Some(masks) = mask_scan::Masks::find(func, lp, iv)
    {
        // Charge before validating side exits and scanning all outside uses.
        if let MaskSearch::Normal(left) = search {
            *left -= 1;
        }
        Some(masks)
    } else {
        None
    };
    if mask_only && masks.is_none() {
        return None;
    }
    let share = early_exit_32 || (can_share && (lp.blocks.len() > MAX_LOOP_BLOCKS || masks.is_some()))
        || (has_switch && !lp.blocks.iter().any(|b| func.blocks[b.index()].region.is_valid()))
        || side_values::can_share_ptr_iv(func, arch, lp, ptr_iv_opt.is_some(), trip, total_insts, shape);
    let mut side_values = side_values::Exits::default();
    let mut clonable_side_exits: FxHashSet<BlockId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for &succ in cfg.succs(bb) {
            if loop_set.contains(&succ) {
                continue;
            }
            if bb == exit_src && succ == exit_bb {
                continue;
            }
            if let Some(taken) = switch_taken.as_ref().and_then(|m| m.get(&bb))
                && !taken.contains(&succ)
            {
                continue;
            }
            if trip > 0
                && succ != exit_bb
                && (((recursive || (trip <= 4 && lp.children.is_empty()))
                    && is_simple_break(func, cfg, bb, succ, &loop_set, recursive))
                    || (!countdown
                        && trip <= NORMAL_TRIP
                        && total_insts * trip <= 256
                        && lp.children.is_empty()
                        && is_simple_break(func, cfg, bb, succ, &loop_set, true)))
            {
                breaks.insert(succ);
                clonable_side_exits.insert(succ);
            } else if countdown
                && break_index.is_none()
                && succ != exit_bb
                && is_simple_break(func, cfg, bb, succ, &loop_set, true)
            {
                break_index = Some(break_index::Merge::matching(func, cfg, hdr, exit_bb, succ)?);
                breaks.insert(succ);
                clonable_side_exits.insert(succ);
            } else if share && succ != exit_bb && side_values.add(func, cfg, bb, succ) {
                continue;
            } else if is_clonable_cold_terminal_block(func, succ, &loop_set) {
                clonable_side_exits.insert(succ);
            } else {
                return None;
            }
        }
    }
    // Each cloned call needs its own descriptor. Later passes may
    // mutate call targets or tokens independently for each call site.
    let extra_calls = clonable_side_exits
        .iter()
        .flat_map(|&b| func.block_insts(b))
        .filter(|id| {
            matches!(
                func.insts[id.index()].op,
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke
            )
        })
        .count()
        + usize::from(recursive);
    if func
        .aux_calls
        .len()
        .checked_add(extra_calls.checked_mul(trip)?)?
        > u16::MAX as usize + 1
    {
        return None;
    }
    if func
        .block_insts(exit_bb)
        .any(|iid| func.insts[iid.index()].op.is_eh_pad())
    {
        return None;
    }

    // Verify outside uses of loop-defined values.
    let exit_preds = cfg.preds(exit_bb);
    let dedicated_exit = exit_preds.len() == 1 && exit_preds[0] == exit_src;
    let hdr_phi_vals: FxHashSet<ValueId> = hdr_phis.iter().map(|p| p.1).collect();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || clonable_side_exits.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let ops = func.inst_raw_operands(&inst);
                for &[p_raw, v_raw] in ops.as_chunks::<2>().0 {
                    let pred_bb = BlockId::new(p_raw);
                    let v = ValueId::new(v_raw);
                    if !loop_def_vals.contains(&v) || breaks.contains(&pred_bb) {
                        continue;
                    }
                    if (bb == exit_bb && pred_bb == exit_src)
                        || (dedicated_exit
                            && !loop_set.contains(&pred_bb)
                            && dom.dominates(exit_bb, pred_bb))
                    {
                        if trip == 0 && !hdr_phi_vals.contains(&v) {
                            return None;
                        }
                    } else if share && side_values.record_phi(func, dom, iid, pred_bb, v) {
                        continue;
                    } else {
                        return None;
                    }
                }
                continue;
            }
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |v| {
                if v == iv
                    && let Some(merge) = &mut break_index
                    && dom.dominates(merge.join, bb)
                {
                    merge.users.push(iid);
                    return;
                }
                if loop_def_vals.contains(&v)
                    && (!dedicated_exit
                        || !dom.dominates(exit_bb, bb)
                        || (trip == 0 && !hdr_phi_vals.contains(&v)))
                    && !side_values.record(dom, bb, iid, v)
                {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    // In TopTested mode with `trip >= 1`, reject if any header non-Phi value is used outside.
    if matches!(shape, UnrollShape::TopTested { .. }) && trip >= 1 {
        let mut hdr_non_phi_defs: FxHashSet<ValueId> = FxHashSet::default();
        for iid in func.block_insts(hdr) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi && inst.result.is_valid() {
                hdr_non_phi_defs.insert(inst.result);
            }
        }
        if !hdr_non_phi_defs.is_empty() {
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if loop_set.contains(&bb) {
                    continue;
                }
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    let mut used = false;
                    for_each_inst_value_use(func, &inst, |v| {
                        if hdr_non_phi_defs.contains(&v) {
                            used = true;
                        }
                    });
                    if used {
                        return None;
                    }
                }
            }
        }
    }

    Some(SmallUnrollPlan {
        outside_preds,
        hdr,
        latch,
        exit_bb,
        shape,
        blocks: lp.blocks.clone(),
        hdr_phis,
        iv_idx,
        iv_ty,
        iv_init,
        iv_step,
        ptr_iv: ptr_iv_opt,
        trip,
        clonable_side_exits,
        dedicated_exit,
        break_index,
        side_values,
        masks,
    })
}

/// Clones a single non-Phi, non-terminator instruction using `vmap`.
pub(crate) fn clone_inst_into(
    func: &mut Function,
    dst_bb: BlockId,
    src_inst: Inst,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) -> InstId {
    let new_res = if src_inst.result.is_valid() {
        let ty = func.value_type(src_inst.result).unwrap();
        let next_id = func.insts.len() as u32;
        func.alloc_value(next_id, ty, ValueFlags::NONE)
    } else {
        ValueId::INVALID
    };
    let map_val = |raw: u32| -> u32 {
        let v = ValueId::new(raw);
        vmap.get(&v).copied().unwrap_or(v).raw()
    };
    let (ops_start, ops_len) = match src_inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec => (src_inst.ops_start, 0),
        Opcode::AddrOfSlot | Opcode::AddrOfGlobal | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            let orig = func.inst_raw_operands(&src_inst).to_vec();
            func.push_operands(&orig)
        }
        Opcode::Load => {
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            if !ops.is_empty() {
                ops[0] = map_val(ops[0]);
            }
            func.push_operands(&ops)
        }
        Opcode::Store => {
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            for slot in ops.iter_mut().take(2) {
                *slot = map_val(*slot);
            }
            func.push_operands(&ops)
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            for slot in ops.iter_mut().take(3) {
                *slot = map_val(*slot);
            }
            func.push_operands(&ops)
        }
        Opcode::Invoke => {
            // Normal and unwind labels occupy the first two slots.
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            for slot in ops.iter_mut().skip(2) {
                *slot = map_val(*slot);
            }
            func.push_operands(&ops)
        }
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            for slot in &mut ops {
                *slot = map_val(*slot);
            }
            func.push_operands(&ops)
        }
        _ => {
            let mut ops = func.inst_raw_operands(&src_inst).to_vec();
            for slot in &mut ops {
                *slot = map_val(*slot);
            }
            func.push_operands(&ops)
        }
    };
    let aux = if matches!(
        src_inst.op,
        Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke
    ) {
        let mut data = func.aux_calls[src_inst.aux as usize].clone();
        if let Some(ref mut token) = data.funclet {
            *token = vmap.get(token).copied().unwrap_or(*token);
        }
        let index = func.aux_calls.len() as u16;
        func.aux_calls.push(data);
        index
    } else {
        src_inst.aux
    };
    let new_iid = func.append_inst(
        dst_bb,
        Inst {
            op: src_inst.op,
            flags: src_inst.flags,
            result: new_res,
            ops_start,
            ops_len,
            aux,
        },
    );
    if src_inst.result.is_valid() {
        vmap.insert(src_inst.result, new_res);
    }
    new_iid
}

fn clone_side_exit(
    func: &mut Function,
    orig_bb: BlockId,
    vmap: &FxHashMap<ValueId, ValueId>,
) -> BlockId {
    let new_bb = func.create_block();
    func.blocks[new_bb.index()].region = func.blocks[orig_bb.index()].region;
    let last = func.blocks[orig_bb.index()].last_inst;
    let jump = func.insts[last.index()].op == Opcode::Jump;
    func.blocks[new_bb.index()].cold = !jump || func.blocks[orig_bb.index()].cold;
    let mut local_map = vmap.clone();
    let insts: Vec<InstId> = func.block_insts(orig_bb).collect();
    for iid in insts {
        let inst = func.insts[iid.index()];
        if jump && iid == last {
            let dest = BlockId::new(func.inst_raw_operands(&inst)[0]);
            let phis: Vec<_> = func
                .block_insts(dest)
                .take_while(|id| func.insts[id.index()].op == Opcode::Phi)
                .collect();
            for id in phis {
                let phi = &func.insts[id.index()];
                let mut ops = func.inst_raw_operands(phi).to_vec();
                let v = func
                    .phi_incomings(phi)
                    .into_iter()
                    .find(|p| p.0 == orig_bb)
                    .unwrap()
                    .1;
                ops.extend([new_bb.raw(), vmap.get(&v).copied().unwrap_or(v).raw()]);
                let (start, len) = func.push_operands(&ops);
                func.insts[id.index()].ops_start = start;
                func.insts[id.index()].ops_len = len;
            }
            let (ops_start, ops_len) = func.push_operands(&[dest.raw()]);
            func.append_inst(
                new_bb,
                Inst {
                    ops_start,
                    ops_len,
                    ..inst
                },
            );
        } else {
            clone_inst_into(func, new_bb, inst, &mut local_map);
        }
    }
    new_bb
}

fn emit_unrolled_small_loop(func: &mut Function, plan: &SmallUnrollPlan) {
    if let Some(merge) = &plan.break_index {
        merge.insert(func, plan);
    }
    let loop_set: FxHashSet<BlockId> = plan.blocks.iter().copied().collect();
    let exit_src = match plan.shape {
        UnrollShape::TopTested { .. } | UnrollShape::BottomTestedHdr { .. } => plan.hdr,
        UnrollShape::BottomTested => plan.latch,
    };

    // Fast path for `trip == 0` (TopTested): bypass the loop completely.
    if plan.trip == 0 {
        let pre = plan.outside_preds[0];
        replace_terminator_target(func, pre, plan.hdr, plan.exit_bb);
        remove_phi_incoming(func, plan.hdr, pre);
        let mut init_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &(_, phi_val, init_v, _) in &plan.hdr_phis {
            init_map.insert(phi_val, init_v);
        }
        rewrite_exit_uses(func, &loop_set, plan, exit_src, pre, &init_map);
        return;
    }

    let width = plan.iv_ty.int_bits().unwrap_or(64);
    let mask = mask_bits(width);
    let step_u = if plan.iv_step > 0 { 1u128 } else { mask };

    // Pre-allocate all iteration block maps so each iteration's latch can jump straight to
    // the next iteration's entry block.
    let mut iter_bmaps: Vec<FxHashMap<BlockId, BlockId>> = Vec::with_capacity(plan.trip);
    for _ in 0..plan.trip {
        let mut bmap = FxHashMap::default();
        for &orig_bb in &plan.blocks {
            let nb = func.create_block();
            func.blocks[nb.index()].region = func.blocks[orig_bb.index()].region;
            func.blocks[nb.index()].cold = func.blocks[orig_bb.index()].cold;
            bmap.insert(orig_bb, nb);
        }
        iter_bmaps.push(bmap);
    }

    let iter0_entry = iter_bmaps[0][&plan.hdr];
    for &pre in &plan.outside_preds {
        replace_terminator_target(func, pre, plan.hdr, iter0_entry);
        remove_phi_incoming(func, plan.hdr, pre);
    }

    let exits = plan.side_values.prepare(func);
    let mut cur_iv = plan.iv_init;
    let mut carry_vals: Vec<ValueId> = plan.hdr_phis.iter().map(|p| p.2).collect();
    let mut final_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for k in 0..plan.trip {
        let bmap = &iter_bmaps[k];
        let next_target = if k + 1 < plan.trip {
            iter_bmaps[k + 1][&plan.hdr]
        } else {
            plan.exit_bb
        };

        let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let hdr_clone = bmap[&plan.hdr];
        let iv_const = if let Some(piv) = plan.ptr_iv {
            ptr_bound::append_ptr_at_offset(func, hdr_clone, piv.base, piv.init_off + (k as i64) * piv.step)
        } else {
            let next_id = func.insts.len() as u32;
            let cv = func.alloc_value(next_id, plan.iv_ty, ValueFlags::NONE);
            let ci = if cur_iv == 0 {
                Inst { op: Opcode::ConstZero, flags: InstFlags::NONE, result: cv, ops_start: 0, ops_len: 0, aux: 0 }
            } else {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(cur_iv));
                Inst { op: Opcode::ConstInt, flags: InstFlags::NONE, result: cv, ops_start: cidx, ops_len: 0, aux: 0 }
            };
            func.append_inst(hdr_clone, ci);
            cv
        };
        for (pi, &(_, phi_val, _, _)) in plan.hdr_phis.iter().enumerate() {
            if pi == plan.iv_idx {
                vmap.insert(phi_val, iv_const);
            } else {
                vmap.insert(phi_val, carry_vals[pi]);
            }
        }

        let mut pending_phis: Vec<(InstId, InstId)> = Vec::new();
        let mut cloned_side_exits_this_iter: FxHashMap<BlockId, BlockId> = FxHashMap::default();

        // Pass 1: clone all blocks in RPO order (placeholders for non-header Phis).
        for &orig_bb in &plan.blocks {
            let dst_bb = bmap[&orig_bb];
            let orig_insts: Vec<InstId> = func.block_insts(orig_bb).collect();
            let orig_last = func.blocks[orig_bb.index()].last_inst;
            for iid in orig_insts {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    if orig_bb == plan.hdr {
                        continue;
                    }
                    let ty = func.value_type(inst.result).unwrap();
                    let next_id = func.insts.len() as u32;
                    let new_res = func.alloc_value(next_id, ty, ValueFlags::NONE);
                    let new_phi = func.append_inst(
                        dst_bb,
                        Inst {
                            op: Opcode::Phi,
                            flags: InstFlags::NONE,
                            result: new_res,
                            ops_start: 0,
                            ops_len: 0,
                            aux: 0,
                        },
                    );
                    vmap.insert(inst.result, new_res);
                    pending_phis.push((new_phi, iid));
                    continue;
                }
                if iid == orig_last {
                    // Emit rewritten terminator for `dst_bb`.
                    if orig_bb == plan.hdr
                        && let UnrollShape::TopTested { body0 }
                        | UnrollShape::BottomTestedHdr { body0 } = plan.shape
                    {
                        let tgt = bmap[&body0];
                        let (ops_start, ops_len) = func.push_operands(&[tgt.raw()]);
                        func.append_inst(
                            dst_bb,
                            Inst {
                                op: Opcode::Jump,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start,
                                ops_len,
                                aux: 0,
                            },
                        );
                        continue;
                    }
                    if orig_bb == plan.latch {
                        if inst.op == Opcode::Branch && matches!(plan.shape, UnrollShape::TopTested { .. }) {
                            let bops = func.inst_raw_operands(&inst);
                            let cond_orig = ValueId::new(bops[0]);
                            let cond_new = vmap.get(&cond_orig).copied().unwrap_or(cond_orig);
                            let t_orig = BlockId::new(bops[1]);
                            let f_orig = BlockId::new(bops[2]);
                            let t_new = if t_orig == plan.hdr { next_target } else { map_target(func, t_orig, bmap, &plan.clonable_side_exits, &mut cloned_side_exits_this_iter, &vmap) };
                            let f_new = if f_orig == plan.hdr { next_target } else { map_target(func, f_orig, bmap, &plan.clonable_side_exits, &mut cloned_side_exits_this_iter, &vmap) };
                            let (ops_start, ops_len) = func.push_operands(&[cond_new.raw(), t_new.raw(), f_new.raw()]);
                            func.append_inst(dst_bb, Inst { op: Opcode::Branch, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux: 0 });
                            if let Some((tw, fw)) = func.branch_weight(orig_bb) {
                                func.set_branch_weight(dst_bb, tw, fw);
                            }
                        } else {
                            let (ops_start, ops_len) = func.push_operands(&[next_target.raw()]);
                            func.append_inst(dst_bb, Inst { op: Opcode::Jump, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux: 0 });
                        }
                        continue;
                    }
                    match inst.op {
                        Opcode::Jump => {
                            let orig_t = BlockId::new(func.inst_raw_operands(&inst)[0]);
                            let mapped_t = map_target(
                                func,
                                orig_t,
                                bmap,
                                &plan.clonable_side_exits,
                                &mut cloned_side_exits_this_iter,
                                &vmap,
                            );
                            let (ops_start, ops_len) = func.push_operands(&[mapped_t.raw()]);
                            func.append_inst(
                                dst_bb,
                                Inst {
                                    op: Opcode::Jump,
                                    flags: InstFlags::NONE,
                                    result: ValueId::INVALID,
                                    ops_start,
                                    ops_len,
                                    aux: 0,
                                },
                            );
                        }
                        Opcode::Branch => {
                            let bops = func.inst_raw_operands(&inst);
                            let cond_orig = ValueId::new(bops[0]);
                            let cond_new = vmap.get(&cond_orig).copied().unwrap_or(cond_orig);
                            let t_orig = BlockId::new(bops[1]);
                            let f_orig = BlockId::new(bops[2]);
                            let t_new = map_target(
                                func,
                                t_orig,
                                bmap,
                                &plan.clonable_side_exits,
                                &mut cloned_side_exits_this_iter,
                                &vmap,
                            );
                            let f_new = map_target(
                                func,
                                f_orig,
                                bmap,
                                &plan.clonable_side_exits,
                                &mut cloned_side_exits_this_iter,
                                &vmap,
                            );
                            let (ops_start, ops_len) =
                                func.push_operands(&[cond_new.raw(), t_new.raw(), f_new.raw()]);
                            func.append_inst(
                                dst_bb,
                                Inst {
                                    op: Opcode::Branch,
                                    flags: InstFlags::NONE,
                                    result: ValueId::INVALID,
                                    ops_start,
                                    ops_len,
                                    aux: 0,
                                },
                            );
                            if let Some((tw, fw)) = func.branch_weight(orig_bb) {
                                func.set_branch_weight(dst_bb, tw, fw);
                            }
                        }
                        Opcode::Switch => iv_switch::emit_folded_switch(
                            func, dst_bb, &inst, plan.hdr_phis[plan.iv_idx].1, cur_iv,
                            bmap, &plan.clonable_side_exits, &mut cloned_side_exits_this_iter, &vmap,
                        ),
                        _ => {
                            clone_inst_into(func, dst_bb, inst, &mut vmap);
                        }
                    }
                    continue;
                }
                if let Some(masks) = &plan.masks
                    && let Some(bits) = masks.constant(inst.result, cur_iv)
                {
                    let ty = func.value_type(inst.result).unwrap();
                    let c = crate::passes::heap_opt::append_const_int(func, dst_bb, ty, bits);
                    vmap.insert(inst.result, c);
                    continue;
                }
                clone_inst_into(func, dst_bb, inst, &mut vmap);
            }
        }

        // Pass 2: patch operands of all cloned non-header Phis now that every def is in `vmap`.
        for (new_phi_iid, orig_phi_iid) in pending_phis {
            let orig_ops = func.inst_raw_operands(&func.insts[orig_phi_iid.index()]);
            let mut new_ops = Vec::with_capacity(orig_ops.len());
            for &[p_raw, v_raw] in orig_ops.as_chunks::<2>().0 {
                // A dead inner loop still targets the original exit, never its clone.
                let Some(&mp) = bmap.get(&BlockId::new(p_raw)) else {
                    continue;
                };
                let v = ValueId::new(v_raw);
                let mv = vmap.get(&v).copied().unwrap_or(v);
                new_ops.extend([mp.raw(), mv.raw()]);
            }
            let (ops_start, ops_len) = func.push_operands(&new_ops);
            func.insts[new_phi_iid.index()].ops_start = ops_start;
            func.insts[new_phi_iid.index()].ops_len = ops_len;
        }

        plan.side_values.extend(func, &exits, bmap, &vmap);
        // Advance carried PHI values to next iteration.
        for (pi, &(_, _, _, back_v)) in plan.hdr_phis.iter().enumerate() {
            carry_vals[pi] = vmap.get(&back_v).copied().unwrap_or(back_v);
        }
        cur_iv = cur_iv.wrapping_add(step_u) & mask;

        if k + 1 == plan.trip {
            final_vmap = vmap;
            // In TopTested mode, an outside use of a header PHI sees the post-loop value
            // (i.e. `back_v` from the final iteration, matching the trip-`trip` header exit).
            if matches!(plan.shape, UnrollShape::TopTested { .. }) {
                for (pi, &(_, phi_val, _, _)) in plan.hdr_phis.iter().enumerate() {
                    if pi == plan.iv_idx {
                        let latch_clone = bmap[&plan.latch];
                        let latch_last = func.blocks[latch_clone.index()].last_inst;
                        let final_iv_c = if let Some(piv) = plan.ptr_iv {
                            ptr_bound::insert_ptr_at_offset_before(func, latch_last, piv.base, piv.init_off + (plan.trip as i64) * piv.step)
                        } else {
                            insert_const_int_before(func, latch_last, plan.iv_ty, cur_iv)
                        };
                        final_vmap.insert(phi_val, final_iv_c);
                    } else {
                        final_vmap.insert(phi_val, carry_vals[pi]);
                    }
                }
            }
        }
    }

    let final_latch = iter_bmaps[plan.trip - 1][&plan.latch];
    rewrite_exit_uses(func, &loop_set, plan, exit_src, final_latch, &final_vmap);
}

fn map_target(
    func: &mut Function,
    orig_t: BlockId,
    bmap: &FxHashMap<BlockId, BlockId>,
    clonable_side_exits: &FxHashSet<BlockId>,
    cloned_side_exits: &mut FxHashMap<BlockId, BlockId>,
    vmap: &FxHashMap<ValueId, ValueId>,
) -> BlockId {
    if let Some(&mb) = bmap.get(&orig_t) {
        return mb;
    }
    if clonable_side_exits.contains(&orig_t) {
        if let Some(&cb) = cloned_side_exits.get(&orig_t) {
            return cb;
        }
        let cb = clone_side_exit(func, orig_t, vmap);
        cloned_side_exits.insert(orig_t, cb);
        return cb;
    }
    orig_t
}

fn rewrite_exit_uses(
    func: &mut Function,
    loop_set: &FxHashSet<BlockId>,
    plan: &SmallUnrollPlan,
    old_exit_src: BlockId,
    new_exit_pred: BlockId,
    final_vmap: &FxHashMap<ValueId, ValueId>,
) {
    // The unreachable original loop still contributes an edge until CFG cleanup.
    // Keep its incoming value and add the one for the new exit predecessor.
    let exit_phis: Vec<InstId> = func
        .block_insts(plan.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in exit_phis {
        let mut ops = func
            .inst_raw_operands(&func.insts[phi_iid.index()])
            .to_vec();
        let pairs = ops.as_chunks::<2>().0;
        if let Some(&[_, raw]) = pairs.iter().find(|p| p[0] == old_exit_src.raw()) {
            let v = ValueId::new(raw);
            let mapped = final_vmap.get(&v).copied().unwrap_or(v);
            ops.extend([new_exit_pred.raw(), mapped.raw()]);
            let (ops_start, ops_len) = func.push_operands(&ops);
            func.insts[phi_iid.index()].ops_start = ops_start;
            func.insts[phi_iid.index()].ops_len = ops_len;
        }
    }

    // 2. If `exit_bb` was dedicated, rewrite remaining outside uses of loop-defined values.
    if !plan.dedicated_exit || final_vmap.is_empty() {
        return;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || plan.clonable_side_exits.contains(&bb) {
            continue;
        }
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi && (bb == plan.exit_bb || plan.side_values.destination(bb)) {
                continue;
            }
            let mut pairs: Vec<(ValueId, ValueId)> = Vec::new();
            for_each_inst_value_use(func, &inst, |v| {
                if let Some(&rep) = final_vmap.get(&v) {
                    pairs.push((v, rep));
                }
            });
            for (old_v, new_v) in pairs {
                replace_use_in_inst(func, iid, old_v, new_v);
            }
        }
    }
}

#[cfg(test)]
#[path = "unroll_exit_tests.rs"]
mod unroll_exit_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SroaMem2RegPass};
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn unrolls_triangular_5x5_loop_and_scalarizes_stack_array() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "tri_sum",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x0 = fb.param(0);
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let outer_body = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            let slot = fb.create_slot(40, 8);
            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            for k in 0..5u128 {
                let off = fb.const_int(TypeId::I64, k * 8);
                let p = fb.ptr_offset(base, off);
                fb.store(p, x0, 8);
            }
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c5 = fb.const_int(TypeId::I64, 5);
            let c8 = fb.const_int(TypeId::I64, 8);
            let f0 = fb.const_float_bits(TypeId::F64, u128::from(0.0f64.to_bits()));
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[]);
            let (acc_outer_id, acc_outer) = fb.phi(TypeId::F64, &[]);
            let outer_cmp = fb.icmp(ICmpPred::Ult, i_phi, c5);
            fb.branch(outer_cmp, outer_body, exit);

            fb.switch_to_block(outer_body);
            let i_off = fb.mul(i_phi, c8);
            let pi = fb.ptr_offset(base, i_off);
            let xi = fb.load(pi, TypeId::F64, 8);
            let j_init = fb.add(i_phi, c1);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[]);
            let (acc_inner_id, acc_inner) = fb.phi(TypeId::F64, &[]);
            let inner_cmp = fb.icmp(ICmpPred::Ult, j_phi, c5);
            fb.branch(inner_cmp, inner_body, outer_latch);

            fb.switch_to_block(inner_body);
            let j_off = fb.mul(j_phi, c8);
            let pj = fb.ptr_offset(base, j_off);
            let xj = fb.load(pj, TypeId::F64, 8);
            let diff = fb.binop(Opcode::FAdd, InstFlags::NONE, xi, xj);
            let acc_next = fb.binop(Opcode::FAdd, InstFlags::NONE, acc_inner, diff);
            let j_next = fb.add(j_phi, c1);
            fb.jump(inner_hdr);

            fb.switch_to_block(outer_latch);
            let i_next = fb.add(i_phi, c1);
            fb.jump(outer_hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc_outer]);

            fb.add_phi_incoming(i_phi_id, entry, c0);
            fb.add_phi_incoming(i_phi_id, outer_latch, i_next);
            fb.add_phi_incoming(acc_outer_id, entry, f0);
            fb.add_phi_incoming(acc_outer_id, outer_latch, acc_inner);
            fb.add_phi_incoming(j_phi_id, outer_body, j_init);
            fb.add_phi_incoming(j_phi_id, inner_body, j_next);
            fb.add_phi_incoming(acc_inner_id, outer_body, acc_outer);
            fb.add_phi_incoming(acc_inner_id, inner_body, acc_next);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).expect("initial IR valid");

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).expect("unrolled IR valid");

        let f = &m.functions[fid.index()];
        let loads = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            loads, 0,
            "all 5 stack array loads must scalarize after triangular unroll"
        );
    }
}

#[cfg(test)]
#[test]
fn unrolled_break_stores_only_for_the_first_match() {
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ModuleBuilder::new(target);
    let i = TypeId::I64;
    let id = m.declare_function("find", vec![i], vec![i], CallingConv::C);
    let mut b = m.build_function(id);
    let [pre, h, body, write, latch, exhausted, out] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let slot = b.create_slot(8, 8);
    let addr = b.addr_of_slot(slot);
    let zero = b.const_int(i, 0);
    let one = b.const_int(i, 1);
    let limit = b.const_int(i, 3);
    b.store(addr, limit, 8);
    b.jump(h);
    b.switch_to_block(h);
    let (phi, iv) = b.phi(i, &[(pre, zero)]);
    let more = b.icmp(ICmpPred::Slt, iv, limit);
    b.branch(more, body, exhausted);
    b.switch_to_block(body);
    let next = b.add(iv, one);
    let take = b.icmp(ICmpPred::Sge, iv, b.param(0));
    b.branch(take, write, latch);
    b.switch_to_block(write);
    b.store(addr, iv, 8);
    b.jump(out);
    b.switch_to_block(latch);
    b.add_phi_incoming(phi, latch, next);
    b.jump(h);
    b.switch_to_block(exhausted);
    b.jump(out);
    b.switch_to_block(out);
    let (_, r) = b.phi(i, &[(write, next), (exhausted, limit)]);
    let last = b.load(addr, i, 8);
    let value = b.add(last, r);
    b.ret(&[value]);
    b.finish();
    let before = m.finish();
    for arg in [-1, 0, 1, 2, 3, 4] {
        let after = diff_check_pass(
            &before,
            &SmallConstLoopUnrollPass,
            id,
            &[InterpValue::i64(arg)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        assert!(f.insts.iter().filter(|i| i.op == Opcode::Store).count() >= 4);
    }
}

#[cfg(test)]
#[test]
fn specialize_small_shifted_dispatch_keeps_skips_and_inner_updates() {
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder};
    use wz_target::TargetSpec;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = ModuleBuilder::new(target);
    let t = TypeId::I64;
    let id = m.declare_function("shifted_dispatch", vec![t, t], vec![t], CallingConv::Rust);
    let mut b = m.build_function(id);
    let (skip, n) = (b.param(0), b.param(1));
    let [entry, header, choose, setup, inner, update, latch, done] =
        std::array::from_fn(|_| b.create_block());
    // A long forwarding path makes this loop wider than the normal budget.
    let chain: [_; 12] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let [z, o, three] = [0, 1, 3].map(|x| b.const_int(t, x));
    b.jump(header);
    b.switch_to_block(header);
    let (ii, i) = b.phi(t, &[(entry, z)]);
    let (ss, sum) = b.phi(t, &[(entry, z)]);
    let more = b.icmp(ICmpPred::Slt, i, three);
    b.branch(more, choose, done);
    b.switch_to_block(choose);
    let next = b.add(i, o);
    let selected = b.icmp(ICmpPred::Ne, i, skip);
    b.branch(selected, setup, latch);
    b.switch_to_block(setup);
    let offset = b.binop(Opcode::Shl, InstFlags::NONE, i, three);
    b.jump(chain[0]);
    for (idx, block) in chain.into_iter().enumerate() {
        b.switch_to_block(block);
        b.jump(chain.get(idx + 1).copied().unwrap_or(inner));
    }
    b.switch_to_block(inner);
    let (jj, j) = b.phi(t, &[(chain[11], z)]);
    let (vv, v) = b.phi(t, &[(chain[11], sum)]);
    let less = b.icmp(ICmpPred::Slt, j, n);
    b.branch(less, update, latch);
    b.switch_to_block(update);
    let next_j = b.add(j, o);
    let step = b.add(offset, next_j);
    let new_sum = b.add(v, step);
    b.add_phi_incoming(jj, update, next_j);
    b.add_phi_incoming(vv, update, new_sum);
    b.jump(inner);
    b.switch_to_block(latch);
    let out = b.phi(t, &[(choose, sum), (inner, v)]).1;
    b.add_phi_incoming(ii, latch, next);
    b.add_phi_incoming(ss, latch, out);
    b.jump(header);
    b.switch_to_block(done);
    b.ret(&[sum]);
    b.finish();
    let module = m.finish();
    wz_ir::verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = |skip, n| [InterpValue::i64(skip), InterpValue::i64(n)];
    let after = diff_check_pass(
        &module,
        &SmallConstLoopUnrollPass,
        id,
        &args(1, 2),
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    wz_ir::verify_module(&after).unwrap();
    let f = after.defined_func(id).unwrap();
    // The old loop remains unreachable until CFG simplification.
    let cfg = CfgInfo::compute(f);
    let shifts = cfg
        .rpo()
        .iter()
        .flat_map(|&b| f.block_insts(b))
        .filter(|id| f.insts[id.index()].op == Opcode::Shl)
        .count();
    assert_eq!(shifts, 3);
    for skip in -1..4 {
        for n in [-1, 0, 1, 7] {
            crate::fuzz::diff_check_module(
                &module,
                &after,
                id,
                &args(skip, n),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
