//! Offset-carrying `min`/`max` shortening (`06-wz-opt.md` §5.2).
//!
//! Performs two sound algebraic shortenings on integer `min`/`max` idioms:
//! 1. **Same-offset hoisting**:
//!    `min(x + k, y + k) -> min(x, y) + k` and `max(x + k, y + k) -> max(x, y) + k`
//!    (and matching `Sub`), strictly requiring `NSW` on both ops for signed min/max
//!    or `NUW` on both ops for unsigned min/max.
//! 2. **Linear recurrence offset stripping**:
//!    Rewrites loop-carried accumulator recurrences
//!    `a_{i+1} = min/max(a_i + c_0, rhs_i)` with constant `c_0`, required `NSW`/`NUW`,
//!    and a SCEV exact/bounded trip-count no-wrap proof into the single-instruction
//!    shifted recurrence `r_{i+1} = min/max(r_i, rhs_i - (i + 1) * c_0)` (with
//!    `r_0 = a_0`), reconstructing `a_i = r_i + i * c_0` off the critical cycle
//!    at loop exits.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{BackedgeTakenCount, DomTree, LoopForest, LoopInfo, ScevAnalysis};
use crate::passes::util::{
    block_starts_with_catchswitch, const_int_of, first_non_phi_inst, inst_value_uses, mask_bits,
    operand_pool_span, replace_all_uses_with, replace_use_in_inst, sign_extend_bits,
    unlink_inst_clean, value_use_counts,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Offset-carrying `min`/`max` shortening pass (`06-wz-opt.md` §5.2).
pub struct CarriedValuesPass;

impl FunctionPass for CarriedValuesPass {
    fn name(&self) -> &'static str {
        "carried-values"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: both phases target relational min/max Select(ICmp(...)) idioms.
        let has_minmax_select = (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Select || inst.result.is_invalid() {
                    return false;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return false;
                }
                let Some(cmp_id) = defining_inst_id(func, ValueId::new(ops[0])) else {
                    return false;
                };
                let cmp = func.insts[cmp_id.index()];
                cmp.op == Opcode::ICmp
                    && matches!(
                        ICmpPred::from_u16(cmp.aux),
                        Some(
                            ICmpPred::Slt
                                | ICmpPred::Sle
                                | ICmpPred::Sgt
                                | ICmpPred::Sge
                                | ICmpPred::Ult
                                | ICmpPred::Ule
                                | ICmpPred::Uge
                                | ICmpPred::Ugt
                        )
                    )
            })
        });
        if !has_minmax_select {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut changed = false;

        // Phase 1: Same-offset hoisting `min/max(x + k, y + k) -> min/max(x, y) + k`.
        for _ in 0..8 {
            if !run_same_offset_hoisting(func) {
                break;
            }
            changed = true;
        }

        // Phase 2: Loop-carried linear recurrence offset stripping.
        if func.blocks.len() > 1 && !analyses.loop_forest(func).loops.is_empty() {
            let dom = analyses.dom_tree(func).clone();
            let loops = analyses.loop_forest(func).clone();
            let scev = if changed {
                ScevAnalysis::compute(func, &dom, &loops)
            } else {
                analyses.scev(func).clone()
            };
            if run_recurrence_offset_stripping(func, &dom, &loops, &scev) {
                changed = true;
            }
        }

        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MinMaxKind {
    SMin,
    SMax,
    UMin,
    UMax,
}

impl MinMaxKind {
    #[inline]
    const fn is_signed(self) -> bool {
        matches!(self, Self::SMin | Self::SMax)
    }

    #[inline]
    const fn required_wrap_flag(self) -> InstFlags {
        if self.is_signed() {
            InstFlags::NSW
        } else {
            InstFlags::NUW
        }
    }

    #[inline]
    const fn canonical_pred(self) -> ICmpPred {
        match self {
            Self::SMin => ICmpPred::Slt,
            Self::SMax => ICmpPred::Sgt,
            Self::UMin => ICmpPred::Ult,
            Self::UMax => ICmpPred::Ugt,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct MinMaxMatch {
    kind: MinMaxKind,
    cmp_inst: InstId,
    sel_inst: InstId,
    sel_val: ValueId,
    lhs: ValueId,
    rhs: ValueId,
    ty: TypeId,
}

fn defining_inst_id(func: &Function, v: ValueId) -> Option<InstId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block.is_valid() {
        Some(id)
    } else {
        None
    }
}

/// Recognizes canonical `Select(ICmp(pred, a, b), a, b)` or `Select(ICmp(pred, a, b), b, a)`.
fn match_min_max(func: &Function, sel_inst: InstId) -> Option<MinMaxMatch> {
    let inst = func.insts[sel_inst.index()];
    if inst.op != Opcode::Select || inst.result.is_invalid() {
        return None;
    }
    let ty = func.value_type(inst.result)?;
    if !ty.is_int() {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let t_val = ValueId::new(ops[1]);
    let f_val = ValueId::new(ops[2]);
    if t_val == f_val {
        return None;
    }

    let cmp_inst = defining_inst_id(func, cond)?;
    let cmp = func.insts[cmp_inst.index()];
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cmp_ops = func.inst_raw_operands(&cmp);
    if cmp_ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(cmp_ops[0]);
    let b = ValueId::new(cmp_ops[1]);

    let kind = if t_val == a && f_val == b {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => MinMaxKind::SMin,
            ICmpPred::Sgt | ICmpPred::Sge => MinMaxKind::SMax,
            ICmpPred::Ult | ICmpPred::Ule => MinMaxKind::UMin,
            ICmpPred::Ugt | ICmpPred::Uge => MinMaxKind::UMax,
            ICmpPred::Eq | ICmpPred::Ne => return None,
        }
    } else if t_val == b && f_val == a {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => MinMaxKind::SMax,
            ICmpPred::Sgt | ICmpPred::Sge => MinMaxKind::SMin,
            ICmpPred::Ult | ICmpPred::Ule => MinMaxKind::UMax,
            ICmpPred::Ugt | ICmpPred::Uge => MinMaxKind::UMin,
            ICmpPred::Eq | ICmpPred::Ne => return None,
        }
    } else {
        return None;
    };

    Some(MinMaxMatch {
        kind,
        cmp_inst,
        sel_inst,
        sel_val: inst.result,
        lhs: a,
        rhs: b,
        ty,
    })
}

fn values_match_offset(func: &Function, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return const_int_of(func, a).is_none_or(|(bits, _)| bits != 0);
    }
    if let (Some((ca, wa)), Some((cb, wb))) = (const_int_of(func, a), const_int_of(func, b)) {
        return wa == wb && ca == cb && ca != 0;
    }
    false
}

/// Phase 1: Hoists shared no-wrap offsets out of `min`/`max`.
fn run_same_offset_hoisting(func: &mut Function) -> bool {
    let mut changed = false;
    let live_insts: Vec<InstId> = (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)).collect::<Vec<_>>())
        .collect();

    for sel_inst in live_insts {
        if func.inst_links[sel_inst.index()].block.is_invalid() {
            continue;
        }
        let Some(mm) = match_min_max(func, sel_inst) else {
            continue;
        };
        let Some(a_inst_id) = defining_inst_id(func, mm.lhs) else {
            continue;
        };
        let Some(b_inst_id) = defining_inst_id(func, mm.rhs) else {
            continue;
        };
        let a_inst = func.insts[a_inst_id.index()];
        let b_inst = func.insts[b_inst_id.index()];

        let req_flag = mm.kind.required_wrap_flag();
        if !a_inst.flags.contains(req_flag) || !b_inst.flags.contains(req_flag) {
            continue;
        }

        let a_ops = func.inst_raw_operands(&a_inst);
        let b_ops = func.inst_raw_operands(&b_inst);
        if a_ops.len() < 2 || b_ops.len() < 2 {
            continue;
        }
        let (a0, a1) = (ValueId::new(a_ops[0]), ValueId::new(a_ops[1]));
        let (b0, b1) = (ValueId::new(b_ops[0]), ValueId::new(b_ops[1]));

        let hoisted: Option<(Opcode, ValueId, ValueId, ValueId)> = match (a_inst.op, b_inst.op) {
            (Opcode::Add, Opcode::Add) => {
                if values_match_offset(func, a1, b1) {
                    Some((Opcode::Add, a0, b0, a1))
                } else if values_match_offset(func, a1, b0) {
                    Some((Opcode::Add, a0, b1, a1))
                } else if values_match_offset(func, a0, b1) {
                    Some((Opcode::Add, a1, b0, a0))
                } else if values_match_offset(func, a0, b0) {
                    Some((Opcode::Add, a1, b1, a0))
                } else {
                    None
                }
            }
            (Opcode::Sub, Opcode::Sub) if values_match_offset(func, a1, b1) => {
                Some((Opcode::Sub, a0, b0, a1))
            }
            _ => None,
        };

        let Some((off_op, x, y, k)) = hoisted else {
            continue;
        };

        let new_cmp = insert_val_before(
            func,
            mm.sel_inst,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[x.raw(), y.raw()],
            mm.kind.canonical_pred() as u16,
        );
        let new_mm = insert_val_before(
            func,
            mm.sel_inst,
            Opcode::Select,
            InstFlags::NONE,
            mm.ty,
            &[new_cmp.raw(), x.raw(), y.raw()],
            0,
        );
        let new_res = insert_val_before(
            func,
            mm.sel_inst,
            off_op,
            req_flag,
            mm.ty,
            &[new_mm.raw(), k.raw()],
            0,
        );

        replace_all_uses_with(func, mm.sel_val, new_res);
        unlink_inst_clean(func, mm.sel_inst);

        let uses = value_use_counts(func);
        let cmp_res = func.insts[mm.cmp_inst.index()].result;
        if cmp_res.is_valid() && uses[cmp_res.index()] == 0 {
            unlink_inst_clean(func, mm.cmp_inst);
        }
        let uses_after = value_use_counts(func);
        if uses_after[mm.lhs.index()] == 0
            && func.inst_links[a_inst_id.index()].block.is_valid()
        {
            unlink_inst_clean(func, a_inst_id);
        }
        if a_inst_id != b_inst_id
            && uses_after[mm.rhs.index()] == 0
            && func.inst_links[b_inst_id.index()].block.is_valid()
        {
            unlink_inst_clean(func, b_inst_id);
        }

        changed = true;
    }

    changed
}

// ---------------------------------------------------------------------------
// Phase 2: Linear Recurrence Offset Stripping
// ---------------------------------------------------------------------------

enum ShiftedRhsPlan {
    /// `rhs = e_i + c_1` with `|c_1| >= max_iters * |c_0|` and same sign:
    /// rewrite to `e_i + (c_1 - (i + 1) * c_0)`.
    AbsorbConstOffset {
        e_val: ValueId,
        c1_bits: u128,
        orig_rhs_inst: InstId,
    },
    /// `rhs` is proven within safe bounds so `rhs - (i + 1) * c_0` cannot wrap.
    SubOffset { rhs: ValueId },
}

struct RecurrenceCandidate {
    phi_inst: InstId,
    phi_val: ValueId,
    init_val: ValueId,
    ty: TypeId,
    kind: MinMaxKind,
    c0_bits: u128,
    a_plus_inst: InstId,
    mm: MinMaxMatch,
    sel_bb: BlockId,
    plan: ShiftedRhsPlan,
}

fn run_recurrence_offset_stripping(
    func: &mut Function,
    dom: &DomTree,
    loops: &LoopForest,
    scev: &ScevAnalysis,
) -> bool {
    let mut changed = false;

    for lp in loops.loops.iter().rev() {
        if lp.latches.len() != 1 {
            continue;
        }
        let latch = lp.latches[0];
        let Some(ph) = lp.preheader else {
            continue;
        };
        let Some(ph_term) = preheader_jump_terminator(func, ph, lp.header) else {
            continue;
        };

        let max_iters = match scev.backedge_taken_count(lp.id) {
            BackedgeTakenCount::Exact(btc) | BackedgeTakenCount::Bounded(btc) => {
                let Some(n) = btc.checked_add(1) else {
                    continue;
                };
                if n == 0 || n > (1u128 << 60) {
                    continue;
                }
                n
            }
            BackedgeTakenCount::Unknown => continue,
        };

        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let header_phis: Vec<InstId> = func
            .block_insts(lp.header)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();

        for phi_inst in header_phis {
            let Some(cand) =
                match_recurrence_phi(func, dom, lp, ph, latch, &loop_blocks, phi_inst, max_iters)
            else {
                continue;
            };
            apply_recurrence_strip(func, dom, lp, ph_term, ph, latch, &loop_blocks, &cand);
            changed = true;
        }
    }

    changed
}

#[allow(clippy::too_many_arguments)]
fn match_recurrence_phi(
    func: &Function,
    dom: &DomTree,
    lp: &LoopInfo,
    ph: BlockId,
    latch: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    phi_inst: InstId,
    max_iters: u128,
) -> Option<RecurrenceCandidate> {
    let inst = func.insts[phi_inst.index()];
    if inst.op != Opcode::Phi || inst.result.is_invalid() {
        return None;
    }
    let phi_val = inst.result;
    let ty = func.value_type(phi_val)?;
    let bits = ty.int_bits()?;
    if bits < 8 {
        return None;
    }

    let incs = func.phi_incomings(&inst);
    if incs.len() != 2 {
        return None;
    }
    let mut init_val = None;
    let mut next_val = None;
    for (pred, val) in incs {
        if pred == ph {
            init_val = Some(val);
        } else if pred == latch {
            next_val = Some(val);
        } else {
            return None;
        }
    }
    let (init_val, next_val) = (init_val?, next_val?);
    if next_val == phi_val {
        return None;
    }

    let sel_inst = defining_inst_id(func, next_val)?;
    let sel_bb = func.inst_links[sel_inst.index()].block;
    if !loop_blocks.contains(&sel_bb) || !dom.dominates(sel_bb, latch) {
        return None;
    }
    let mm = match_min_max(func, sel_inst)?;
    let req_flag = mm.kind.required_wrap_flag();

    // One operand of min/max must be `a_phi + c_0` (with required NSW/NUW).
    let (a_plus_inst, c0_bits, rhs) =
        if let Some((add_id, c0)) = match_phi_add_const(func, mm.lhs, phi_val, req_flag, loop_blocks)
        {
            (add_id, c0, mm.rhs)
        } else if let Some((add_id, c0)) =
            match_phi_add_const(func, mm.rhs, phi_val, req_flag, loop_blocks)
        {
            (add_id, c0, mm.lhs)
        } else {
            return None;
        };

    if rhs == phi_val || rhs == func.insts[a_plus_inst.index()].result {
        return None;
    }

    // Verify clean single-cycle dependency structure:
    // - `phi_val` is used inside the loop ONLY by `a_plus_inst`.
    // - `a_plus_val` is used anywhere ONLY by `mm.cmp_inst` and `mm.sel_inst`.
    // - `mm.sel_val` is used inside the loop ONLY by `phi_inst`.
    let a_plus_val = func.insts[a_plus_inst.index()].result;
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        let in_loop = loop_blocks.contains(&bb);
        for iid in func.block_insts(bb) {
            let uinst = func.insts[iid.index()];
            for u in inst_value_uses(func, &uinst) {
                if u == phi_val && in_loop && iid != a_plus_inst {
                    return None;
                }
                if u == a_plus_val && iid != mm.cmp_inst && iid != mm.sel_inst {
                    return None;
                }
                if u == mm.sel_val && in_loop && iid != phi_inst {
                    return None;
                }
            }
        }
    }

    // Ensure `lp.header` isn't a CatchSwitch block (impossible with Phis + loop, defensive check).
    if block_starts_with_catchswitch(func, lp.header) {
        return None;
    }

    let plan = prove_shifted_rhs_nowrap(func, rhs, c0_bits, bits, mm.kind.is_signed(), max_iters)?;

    Some(RecurrenceCandidate {
        phi_inst,
        phi_val,
        init_val,
        ty,
        kind: mm.kind,
        c0_bits,
        a_plus_inst,
        mm,
        sel_bb,
        plan,
    })
}

fn match_phi_add_const(
    func: &Function,
    val: ValueId,
    phi_val: ValueId,
    req_flag: InstFlags,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(InstId, u128)> {
    let add_id = defining_inst_id(func, val)?;
    let bb = func.inst_links[add_id.index()].block;
    if !loop_blocks.contains(&bb) {
        return None;
    }
    let inst = func.insts[add_id.index()];
    if inst.op != Opcode::Add || !inst.flags.contains(req_flag) {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    if a == phi_val
        && let Some((c, _)) = const_int_of(func, b)
        && c != 0
    {
        return Some((add_id, c));
    }
    if b == phi_val
        && let Some((c, _)) = const_int_of(func, a)
        && c != 0
    {
        return Some((add_id, c));
    }
    None
}

fn signed_domain(bits: u8) -> (i128, i128) {
    if bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    }
}

fn unsigned_max(bits: u8) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn prove_shifted_rhs_nowrap(
    func: &Function,
    rhs: ValueId,
    c0_bits: u128,
    bits: u8,
    is_signed: bool,
    max_iters: u128,
) -> Option<ShiftedRhsPlan> {
    let req_flag = if is_signed {
        InstFlags::NSW
    } else {
        InstFlags::NUW
    };

    if is_signed {
        let (smin, smax) = signed_domain(bits);
        let c0_s = sign_extend_bits(c0_bits, bits);
        if c0_s == 0 {
            return None;
        }
        let max_iters_s = i128::try_from(max_iters).ok()?;
        let total_delta = max_iters_s.checked_mul(c0_s)?;
        if total_delta < smin || total_delta > smax {
            return None;
        }

        // Proof path A: `rhs = e_i +nsw c_1` where `c_1` has same sign and `|total_delta| <= |c_1|`.
        if let Some(rhs_id) = defining_inst_id(func, rhs) {
            let rinst = func.insts[rhs_id.index()];
            if rinst.op == Opcode::Add && rinst.flags.contains(req_flag) {
                let rops = func.inst_raw_operands(&rinst);
                if rops.len() >= 2 {
                    let a = ValueId::new(rops[0]);
                    let b = ValueId::new(rops[1]);
                    let pair = if let Some((c1, _)) = const_int_of(func, b) {
                        Some((a, c1))
                    } else if let Some((c1, _)) = const_int_of(func, a) {
                        Some((b, c1))
                    } else {
                        None
                    };
                    if let Some((e_val, c1_bits)) = pair {
                        let c1_s = sign_extend_bits(c1_bits, bits);
                        let absorbs = (c0_s > 0 && c1_s > 0 && total_delta <= c1_s)
                            || (c0_s < 0 && c1_s < 0 && total_delta >= c1_s);
                        if absorbs {
                            return Some(ShiftedRhsPlan::AbsorbConstOffset {
                                e_val,
                                c1_bits,
                                orig_rhs_inst: rhs_id,
                            });
                        }
                    }
                }
            }
        }

        // Proof path B: known signed bounds `[lo, hi]` on `rhs`.
        if let Some((lo, hi)) = known_int_bounds(func, rhs, true, bits, 0) {
            let safe = if c0_s > 0 {
                lo.checked_sub(total_delta).is_some_and(|v| v >= smin)
                    && hi.checked_sub(c0_s).is_some_and(|v| v <= smax)
            } else {
                hi.checked_sub(total_delta).is_some_and(|v| v <= smax)
                    && lo.checked_sub(c0_s).is_some_and(|v| v >= smin)
            };
            if safe {
                return Some(ShiftedRhsPlan::SubOffset { rhs });
            }
        }

        None
    } else {
        let umax = unsigned_max(bits);
        let c0_u = mask_bits(c0_bits, bits);
        if c0_u == 0 {
            return None;
        }
        let total_delta_u = max_iters.checked_mul(c0_u)?;
        if total_delta_u > umax {
            return None;
        }

        // Proof path A: `rhs = e_i +nuw c_1` with `total_delta_u <= c_1`.
        if let Some(rhs_id) = defining_inst_id(func, rhs) {
            let rinst = func.insts[rhs_id.index()];
            if rinst.op == Opcode::Add && rinst.flags.contains(req_flag) {
                let rops = func.inst_raw_operands(&rinst);
                if rops.len() >= 2 {
                    let a = ValueId::new(rops[0]);
                    let b = ValueId::new(rops[1]);
                    let pair = if let Some((c1, _)) = const_int_of(func, b) {
                        Some((a, c1))
                    } else if let Some((c1, _)) = const_int_of(func, a) {
                        Some((b, c1))
                    } else {
                        None
                    };
                    if let Some((e_val, c1_bits)) = pair {
                        let c1_u = mask_bits(c1_bits, bits);
                        if total_delta_u <= c1_u {
                            return Some(ShiftedRhsPlan::AbsorbConstOffset {
                                e_val,
                                c1_bits,
                                orig_rhs_inst: rhs_id,
                            });
                        }
                    }
                }
            }
        }

        // Proof path B: known unsigned lower bound `lo >= total_delta_u`.
        if let Some((lo, _hi)) = known_int_bounds(func, rhs, false, bits, 0)
            && lo >= 0
            && (lo as u128) >= total_delta_u
        {
            return Some(ShiftedRhsPlan::SubOffset { rhs });
        }

        None
    }
}

/// Computes sound inclusive `[lo, hi]` bounds for `v` (in signed or unsigned domain of `bits`).
fn known_int_bounds(
    func: &Function,
    v: ValueId,
    signed: bool,
    bits: u8,
    depth: u32,
) -> Option<(i128, i128)> {
    if depth > 6 {
        return None;
    }

    if let Some((raw, w)) = const_int_of(func, v) {
        if signed {
            let s = sign_extend_bits(raw, w);
            return Some((s, s));
        }
        let u = mask_bits(raw, w);
        return i128::try_from(u).ok().map(|x| (x, x));
    }

    if let Some(vr) = func.value_range(v) {
        if signed {
            let (_, smax) = signed_domain(bits);
            if vr.hi <= smax as u128 {
                return Some((vr.lo as i128, vr.hi as i128));
            }
        } else if let (Ok(lo), Ok(hi)) = (i128::try_from(vr.lo), i128::try_from(vr.hi)) {
            return Some((lo, hi));
        }
    }

    let inst_id = defining_inst_id(func, v)?;
    let inst = func.insts[inst_id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt => {
            let src = ValueId::new(*ops.first()?);
            let src_bits = func.value_type(src)?.int_bits()?;
            if src_bits < bits && src_bits < 127 {
                let hi = (1i128 << src_bits) - 1;
                return Some((0, hi));
            }
            None
        }
        Opcode::SExt if signed => {
            let src = ValueId::new(*ops.first()?);
            let src_bits = func.value_type(src)?.int_bits()?;
            if src_bits < bits && src_bits >= 2 {
                return Some(signed_domain(src_bits));
            }
            None
        }
        Opcode::And if ops.len() >= 2 => {
            let mask = const_int_of(func, ValueId::new(ops[1]))
                .or_else(|| const_int_of(func, ValueId::new(ops[0])))?
                .0;
            if signed {
                let (_, smax) = signed_domain(bits);
                if mask <= smax as u128 {
                    return Some((0, mask as i128));
                }
            } else if let Ok(m) = i128::try_from(mask) {
                return Some((0, m));
            }
            None
        }
        Opcode::LShr if ops.len() >= 2 => {
            let (sh, _) = const_int_of(func, ValueId::new(ops[1]))?;
            if sh > 0 && sh < u128::from(bits) {
                let hi_u = unsigned_max(bits) >> (sh as u32);
                if signed {
                    let (_, smax) = signed_domain(bits);
                    if hi_u <= smax as u128 {
                        return Some((0, hi_u as i128));
                    }
                } else if let Ok(h) = i128::try_from(hi_u) {
                    return Some((0, h));
                }
            }
            None
        }
        Opcode::Add if ops.len() >= 2 => {
            let a = known_int_bounds(func, ValueId::new(ops[0]), signed, bits, depth + 1)?;
            let b = known_int_bounds(func, ValueId::new(ops[1]), signed, bits, depth + 1)?;
            let lo = a.0.checked_add(b.0)?;
            let hi = a.1.checked_add(b.1)?;
            if signed {
                let (smin, smax) = signed_domain(bits);
                if lo >= smin && hi <= smax {
                    return Some((lo, hi));
                }
            } else if lo >= 0 && (hi as u128) <= unsigned_max(bits) {
                return Some((lo, hi));
            }
            None
        }
        Opcode::Select if ops.len() >= 3 => {
            let a = known_int_bounds(func, ValueId::new(ops[1]), signed, bits, depth + 1)?;
            let b = known_int_bounds(func, ValueId::new(ops[2]), signed, bits, depth + 1)?;
            Some((a.0.min(b.0), a.1.max(b.1)))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_recurrence_strip(
    func: &mut Function,
    dom: &DomTree,
    lp: &LoopInfo,
    ph_term: InstId,
    ph: BlockId,
    latch: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    cand: &RecurrenceCandidate,
) {
    // 1. Materialize invariant `0` and `c_0` in preheader.
    let zero_val = insert_const_int_before_local(func, ph_term, cand.ty, 0);
    let c0_val = insert_const_int_before_local(func, ph_term, cand.ty, cand.c0_bits);

    // 2. Insert `off_phi` and `r_phi` at the top of `lp.header` (before `cand.phi_inst`).
    let (off_phi_id, off_phi) = insert_phi_before(
        func,
        cand.phi_inst,
        cand.ty,
        &[(ph, zero_val), (latch, zero_val)],
    );
    let (r_phi_id, r_phi) = insert_phi_before(
        func,
        cand.phi_inst,
        cand.ty,
        &[(ph, cand.init_val), (latch, cand.init_val)],
    );

    // 3. In `cand.sel_bb` before `cand.mm.sel_inst`, emit:
    //    `off_next = off_phi + c_0`
    //    `shifted_rhs = ...`
    //    `r_next = min/max(r_phi, shifted_rhs)`
    let off_next = insert_val_before(
        func,
        cand.mm.sel_inst,
        Opcode::Add,
        InstFlags::NONE,
        cand.ty,
        &[off_phi.raw(), c0_val.raw()],
        0,
    );

    let shifted_rhs = match cand.plan {
        ShiftedRhsPlan::AbsorbConstOffset {
            e_val, c1_bits, ..
        } => {
            let c1_val = insert_const_int_before_local(func, ph_term, cand.ty, c1_bits);
            let adj = insert_val_before(
                func,
                cand.mm.sel_inst,
                Opcode::Sub,
                InstFlags::NONE,
                cand.ty,
                &[c1_val.raw(), off_next.raw()],
                0,
            );
            insert_val_before(
                func,
                cand.mm.sel_inst,
                Opcode::Add,
                InstFlags::NONE,
                cand.ty,
                &[e_val.raw(), adj.raw()],
                0,
            )
        }
        ShiftedRhsPlan::SubOffset { rhs } => insert_val_before(
            func,
            cand.mm.sel_inst,
            Opcode::Sub,
            InstFlags::NONE,
            cand.ty,
            &[rhs.raw(), off_next.raw()],
            0,
        ),
    };

    let r_cmp = insert_val_before(
        func,
        cand.mm.sel_inst,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[r_phi.raw(), shifted_rhs.raw()],
        cand.kind.canonical_pred() as u16,
    );
    let r_next = insert_val_before(
        func,
        cand.mm.sel_inst,
        Opcode::Select,
        InstFlags::NONE,
        cand.ty,
        &[r_cmp.raw(), r_phi.raw(), shifted_rhs.raw()],
        0,
    );

    // Patch backedge incoming values of `off_phi` and `r_phi`.
    set_phi_incoming_val(func, off_phi_id, latch, off_next);
    set_phi_incoming_val(func, r_phi_id, latch, r_next);

    // 4. Reconstruct `a_phi = r_phi + off_phi` and `a_next = r_next + off_next` at external uses.
    reconstruct_uses(
        func,
        dom,
        loop_blocks,
        cand.phi_val,
        lp.header,
        r_phi,
        off_phi,
        cand.ty,
        Some(cand.a_plus_inst),
    );
    reconstruct_uses(
        func,
        dom,
        loop_blocks,
        cand.mm.sel_val,
        cand.sel_bb,
        r_next,
        off_next,
        cand.ty,
        Some(cand.phi_inst),
    );

    // 5. Unlink old cycle instructions cleanly.
    unlink_inst_clean(func, cand.mm.sel_inst);
    unlink_inst_clean(func, cand.a_plus_inst);
    unlink_inst_clean(func, cand.phi_inst);

    let uses = value_use_counts(func);
    let cmp_res = func.insts[cand.mm.cmp_inst.index()].result;
    if cmp_res.is_valid()
        && uses[cmp_res.index()] == 0
        && func.inst_links[cand.mm.cmp_inst.index()].block.is_valid()
    {
        unlink_inst_clean(func, cand.mm.cmp_inst);
    }
    if let ShiftedRhsPlan::AbsorbConstOffset { orig_rhs_inst, .. } = cand.plan {
        let uses2 = value_use_counts(func);
        let rhs_res = func.insts[orig_rhs_inst.index()].result;
        if rhs_res.is_valid()
            && uses2[rhs_res.index()] == 0
            && func.inst_links[orig_rhs_inst.index()].block.is_valid()
        {
            unlink_inst_clean(func, orig_rhs_inst);
        }
    }
}

/// Replaces all uses of `old_val` (except inside `skip_inst`) with `Add(base_val, off_val)`,
/// placing the reconstruction at the top of dominated exit blocks whenever possible so the
/// loop body pays zero reconstruction cost.
#[allow(clippy::too_many_arguments)]
fn reconstruct_uses(
    func: &mut Function,
    dom: &DomTree,
    loop_blocks: &FxHashSet<BlockId>,
    old_val: ValueId,
    def_bb: BlockId,
    base_val: ValueId,
    off_val: ValueId,
    ty: TypeId,
    skip_inst: Option<InstId>,
) {
    let mut use_sites: Vec<(BlockId, InstId, bool)> = Vec::new();
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        for iid in func.block_insts(bb) {
            if Some(iid) == skip_inst {
                continue;
            }
            let inst = func.insts[iid.index()];
            if inst_value_uses(func, &inst).contains(&old_val) {
                use_sites.push((bb, iid, inst.op == Opcode::Phi));
            }
        }
    }
    if use_sites.is_empty() {
        return;
    }

    let mut block_recon: FxHashMap<BlockId, ValueId> = FxHashMap::default();
    let mut fallback_recon: Option<ValueId> = None;

    for (use_bb, use_inst, is_phi) in use_sites {
        let replacement = if !is_phi
            && !loop_blocks.contains(&use_bb)
            && dom.dominates(def_bb, use_bb)
            && !block_starts_with_catchswitch(func, use_bb)
            && let Some(first_non_phi) = first_non_phi_inst(func, use_bb)
        {
            *block_recon.entry(use_bb).or_insert_with(|| {
                insert_val_before(
                    func,
                    first_non_phi,
                    Opcode::Add,
                    InstFlags::NONE,
                    ty,
                    &[base_val.raw(), off_val.raw()],
                    0,
                )
            })
        } else {
            *fallback_recon.get_or_insert_with(|| {
                let term = func.blocks[def_bb.index()].last_inst;
                insert_val_before(
                    func,
                    term,
                    Opcode::Add,
                    InstFlags::NONE,
                    ty,
                    &[base_val.raw(), off_val.raw()],
                    0,
                )
            })
        };

        replace_use_in_inst(func, use_inst, old_val, replacement);
    }
}

fn preheader_jump_terminator(func: &Function, ph: BlockId, header: BlockId) -> Option<InstId> {
    let term_id = func.blocks[ph.index()].last_inst;
    if term_id.is_invalid() || term_id.index() >= func.insts.len() {
        return None;
    }
    let term = func.insts[term_id.index()];
    if term.op != Opcode::Jump {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.first().copied() == Some(header.raw()) {
        Some(term_id)
    } else {
        None
    }
}

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn insert_phi_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(bb, v) in incomings {
        words.push(bb.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let actual = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    (actual, val)
}

fn set_phi_incoming_val(func: &mut Function, phi_id: InstId, pred: BlockId, new_val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let mut i = 0;
    while i + 1 < len {
        if func.operand_pool[start + i] == pred.raw() {
            func.operand_pool[start + i + 1] = new_val.raw();
            return;
        }
        i += 2;
    }
}

fn insert_const_int_before_local(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    raw_bits: u128,
) -> ValueId {
    let bits = ty.int_bits().unwrap_or(64);
    let masked = mask_bits(raw_bits, bits);
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    let inst = if masked == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: val,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(masked));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        }
    };
    func.insert_inst_before(before, inst);
    val
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        TargetSpec, TypeId, ValueRange,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    #[test]
    fn same_offset_hoisting_signed_and_unsigned() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "hoist_min",
            vec![TypeId::I32, TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let k = fb.param(2);
            let xk = fb.binop(Opcode::Add, InstFlags::NSW, x, k);
            let yk = fb.binop(Opcode::Add, InstFlags::NSW, y, k);
            let cmp = fb.icmp(ICmpPred::Slt, xk, yk);
            let m = fb.select(cmp, xk, yk);
            fb.ret(&[m]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut last_after = None;
        for (x, y, k) in [(10, 20, 5), (-50, 30, 12), (7, 7, -3), (100, -100, 1)] {
            let after = diff_check_pass(
                &module,
                &CarriedValuesPass,
                fid,
                &[InterpValue::i32(x), InterpValue::i32(y), InterpValue::i32(k)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }

        let f_after = last_after.unwrap().defined_func(fid).unwrap().clone();
        let add_count = f_after
            .block_insts(BlockId::new(0))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Add)
            .count();
        assert_eq!(add_count, 1, "two NSW adds should collapse to one hoisted add");
    }

    #[test]
    fn same_offset_hoisting_rejects_missing_nsw_nuw() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "no_nsw_min",
            vec![TypeId::I32, TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let y = fb.param(1);
            let k = fb.param(2);
            // Wrapping adds (no NSW!): must NOT hoist!
            let xk = fb.add(x, k);
            let yk = fb.add(y, k);
            let cmp = fb.icmp(ICmpPred::Slt, xk, yk);
            let m = fb.select(cmp, xk, yk);
            fb.ret(&[m]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        // Trigger wraparound: i32::MAX + 1 wraps to i32::MIN, so min(MAX+1, 0+1) = MIN != min(MAX, 0)+1 = 1!
        let after = diff_check_pass(
            &module,
            &CarriedValuesPass,
            fid,
            &[
                InterpValue::i32(i32::MAX),
                InterpValue::i32(0),
                InterpValue::i32(1),
            ],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let add_count = f_after
            .block_insts(BlockId::new(0))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Add)
            .count();
        assert_eq!(add_count, 2, "wrapping adds without NSW must not be hoisted");
    }

    #[test]
    fn linear_recurrence_offset_stripping_shortens_min_cycle() {
        // Loop:
        //   for i in 0..32:
        //     e_i = (i * 3) ^ 17  (range-bounded in 0..=1000 via ZExt/ValueRange)
        //     a = min_s(a +nsw 1, e_i +nsw 100)
        // Expected: `a_phi` rewritten to shifted `r_phi` with NO Add between `r_phi` and `Select`!
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "recurrence_min",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let a0 = fb.param(0);
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I32);
            let one = fb.const_int(TypeId::I32, 1);
            let three = fb.const_int(TypeId::I32, 3);
            let c17 = fb.const_int(TypeId::I32, 17);
            let c100 = fb.const_int(TypeId::I32, 100);
            let n32 = fb.const_int(TypeId::I32, 32);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[(ph, zero)]);
            let (a_phi_id, a_phi) = fb.phi(TypeId::I32, &[(ph, a0)]);
            let prod = fb.mul(i_phi, three);
            let e_i = fb.binop(Opcode::Xor, InstFlags::NONE, prod, c17);
            fb.set_value_range(e_i, ValueRange::new(0, 1000));
            let rhs = fb.binop(Opcode::Add, InstFlags::NSW, e_i, c100);
            let a_plus = fb.binop(Opcode::Add, InstFlags::NSW, a_phi, one);
            let cmp = fb.icmp(ICmpPred::Slt, a_plus, rhs);
            let a_next = fb.select(cmp, a_plus, rhs);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            let cond = fb.icmp(ICmpPred::Ult, i_next, n32);
            fb.add_phi_incoming(i_phi_id, hdr, i_next);
            fb.add_phi_incoming(a_phi_id, hdr, a_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_next]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut last_after = None;
        for a0 in [0, 50, 200, -100, 1000] {
            let after = diff_check_pass(
                &module,
                &CarriedValuesPass,
                fid,
                &[InterpValue::i32(a0)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }

        let f_after = last_after.unwrap().defined_func(fid).unwrap().clone();
        // Verify the shifted recurrence phi feeds DIRECTLY into Select (no Add on the cycle).
        let mut found_direct_min_cycle = false;
        for iid in f_after.block_insts(hdr) {
            let inst = f_after.insts[iid.index()];
            if inst.op == Opcode::Phi {
                for (pred, inc) in f_after.phi_incomings(&inst) {
                    if pred == hdr
                        && let Some(sel_id) = defining_inst_id(&f_after, inc)
                        && f_after.insts[sel_id.index()].op == Opcode::Select
                    {
                        let sops = f_after.inst_raw_operands(&f_after.insts[sel_id.index()]);
                        if sops.len() >= 3
                            && (ValueId::new(sops[1]) == inst.result
                                || ValueId::new(sops[2]) == inst.result)
                        {
                            found_direct_min_cycle = true;
                        }
                    }
                }
            }
        }
        assert!(
            found_direct_min_cycle,
            "expected shifted recurrence phi feeding directly into min Select"
        );
        // Reconstruction add should be placed in exit_bb.
        let exit_adds = f_after
            .block_insts(exit_bb)
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Add)
            .count();
        assert_eq!(exit_adds, 1, "expected exit reconstruction add in exit_bb");
    }

    #[test]
    fn recurrence_stripping_rejects_missing_nsw_and_unsafe_unsigned() {
        // Unsigned UMin with unbounded rhs could underflow `rhs - (i+1)*c0` -> must NOT transform!
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "unsafe_umin",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb);
        {
            let mut fb = mb.build_function(fid);
            let a0 = fb.param(0);
            let e_param = fb.param(1);
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I32);
            let one = fb.const_int(TypeId::I32, 1);
            let n8 = fb.const_int(TypeId::I32, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[(ph, zero)]);
            let (a_phi_id, a_phi) = fb.phi(TypeId::I32, &[(ph, a0)]);
            let a_plus = fb.binop(Opcode::Add, InstFlags::NUW, a_phi, one);
            let cmp = fb.icmp(ICmpPred::Ult, a_plus, e_param);
            let a_next = fb.select(cmp, a_plus, e_param);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            let cond = fb.icmp(ICmpPred::Ult, i_next, n8);
            fb.add_phi_incoming(i_phi_id, hdr, i_next);
            fb.add_phi_incoming(a_phi_id, hdr, a_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_next]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        // e_param = 0 triggers unsigned underflow if improperly shifted!
        let after = diff_check_pass(
            &module,
            &CarriedValuesPass,
            fid,
            &[InterpValue::i32(0), InterpValue::i32(0)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_before = module.defined_func(fid).unwrap();
        let f_after = after.defined_func(fid).unwrap();
        assert_eq!(
            f_before.block_insts(hdr).count(),
            f_after.block_insts(hdr).count(),
            "unsafe unsigned recurrence must not be transformed"
        );
    }

    #[test]
    fn recurrence_stripping_reconstructs_inline_asm_exit_use() {
        use wz_ir::{AsmData, AsmOperandKind, AsmOptions, verify_function};

        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "recurrence_asm_exit",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (ph, hdr, exit_bb, orig_a_next);
        {
            let mut fb = mb.build_function(fid);
            let a0 = fb.param(0);
            ph = fb.create_block();
            hdr = fb.create_block();
            exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I32);
            let one = fb.const_int(TypeId::I32, 1);
            let three = fb.const_int(TypeId::I32, 3);
            let c17 = fb.const_int(TypeId::I32, 17);
            let c100 = fb.const_int(TypeId::I32, 100);
            let n32 = fb.const_int(TypeId::I32, 32);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[(ph, zero)]);
            let (a_phi_id, a_phi) = fb.phi(TypeId::I32, &[(ph, a0)]);
            let prod = fb.mul(i_phi, three);
            let e_i = fb.binop(Opcode::Xor, InstFlags::NONE, prod, c17);
            fb.set_value_range(e_i, ValueRange::new(0, 1000));
            let rhs = fb.binop(Opcode::Add, InstFlags::NSW, e_i, c100);
            let a_plus = fb.binop(Opcode::Add, InstFlags::NSW, a_phi, one);
            let cmp = fb.icmp(ICmpPred::Slt, a_plus, rhs);
            let a_next = fb.select(cmp, a_plus, rhs);
            orig_a_next = a_next;
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            let cond = fb.icmp(ICmpPred::Ult, i_next, n32);
            fb.add_phi_incoming(i_phi_id, hdr, i_next);
            fb.add_phi_incoming(a_phi_id, hdr, a_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands: vec![AsmOperandKind::In {
                        constraint: "r".to_owned(),
                        value: a_next,
                    }],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[a_next]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_function(&module, fid).expect("initial IR must verify");

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = FunctionAnalysisCache::new();
        CarriedValuesPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        verify_function(&module, fid).expect("post-pass IR must verify");

        let f_after = module.defined_func(fid).unwrap();
        let exit_add_val = f_after
            .block_insts(exit_bb)
            .find_map(|iid| {
                let inst = f_after.insts[iid.index()];
                (inst.op == Opcode::Add).then_some(inst.result)
            })
            .expect("expected reconstruction Add in exit_bb");
        assert_ne!(exit_add_val, orig_a_next);

        match &f_after.aux_asm[0].operands[0] {
            AsmOperandKind::In { value, .. } => assert_eq!(
                *value, exit_add_val,
                "InlineAsm operand must be rewritten to reconstructed exit value"
            ),
            other => panic!("unexpected InlineAsm operand: {other:?}"),
        }
    }

    #[test]
    fn carried_values_runs_phase1_and_skips_phase2_on_single_block() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "single_block_smin",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let y = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let k = fb.const_int(TypeId::I32, 7);
            let xk = fb.binop(Opcode::Add, InstFlags::NSW, x, k);
            let yk = fb.binop(Opcode::Add, InstFlags::NSW, y, k);
            let cmp = fb.icmp(ICmpPred::Slt, xk, yk);
            let mm = fb.select(cmp, xk, yk);
            fb.ret(&[mm]);
            fb.finish();
        }
        let mut module = mb.finish();
        wz_ir::verify_function(&module, fid).unwrap();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Default, target);
        let mut cache = FunctionAnalysisCache::new();
        let preserved = CarriedValuesPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        assert_ne!(preserved, PreservedAnalyses::ALL);
        wz_ir::verify_function(&module, fid).unwrap();
        let f = module.defined_func(fid).unwrap();
        let adds = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Add)
            .count();
        assert_eq!(adds, 1, "Phase 1 must hoist shared offset on 1-block function");
    }
}
