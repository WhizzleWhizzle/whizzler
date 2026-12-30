//! After range analysis has removed side exits, give each position in
//! a repeated short dispatch its own branch history. Limit the extra
//! expansion to one inner loop with alternative writes to a common slot.
use super::*;

pub(crate) fn late_unroll(
    f: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let (g, d, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    for lp in &loops.loops {
        if lp.parent.is_none()
            && lp.children.is_empty()
            && lp.blocks.len() <= MAX_LOOP_BLOCKS
            && tiers.tier(lp.header) == Tier::Hot
            && lp.blocks.iter().any(|&bb| {
                f.block_insts(bb)
                    .any(|id| is_plain_direct_self_call(f, &f.insts[id.index()]))
            })
            && let Some(plan) =
                analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && (2..=4).contains(&plan.trip)
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
        if lp.parent.is_some()
            && lp.blocks.len() > MAX_LOOP_BLOCKS
            && lp.children.is_empty()
            && tiers.tier(lp.header) == Tier::Hot
            && let Some(plan) =
                analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && (2..=4).contains(&plan.trip)
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
        if lp.parent.is_none()
            || !lp.children.is_empty()
            || !(4..=12).contains(&lp.blocks.len())
            || tiers.tier(lp.header) != Tier::Hot
        {
            continue;
        }
        if lp.blocks.iter().any(|b| {
            f.blocks[b.index()].region.is_valid()
                || g.succs(*b)
                    .iter()
                    .any(|t| !lp.blocks.contains(t) && !lp.latches.contains(b))
        }) {
            continue;
        }
        let mut slot = None;
        let mut stores = 0;
        let mut branches = 0;
        if lp.blocks.iter().flat_map(|b| f.block_insts(*b)).any(|id| {
            let i = &f.insts[id.index()];
            match i.op {
                Opcode::Branch => {
                    branches += 1;
                    false
                }
                Opcode::Store => {
                    let dest = f.inst_raw_operands(i)[0];
                    stores += 1;
                    *slot.get_or_insert(dest) != dest
                }
                Opcode::Call => true,
                _ => false,
            }
        }) || stores < 2
            || branches < 3
        {
            continue;
        }
        if let Some(plan) =
            analyze_small_const_loop(f, g, d, lp, tiers, wz_target::Arch::AArch64, true)
            && plan.trip > NORMAL_TRIP
            && plan.blocks.len() * plan.trip <= 192
        {
            emit_unrolled_small_loop(f, &plan);
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            return true;
        }
    }
    false
}

/// Returns `true` when an innermost nested hot constant-trip loop (`9..=16`) contains an
/// IV-indexed shift (`Shl`/`LShr`/`AShr` by `iv` or `iv ± const`, turning variable shifts
/// into immediates and exposing invariant loads/divisions and SLP vectorization).
pub(super) fn wants_extended_unroll(
    func: &Function,
    lp: &LoopInfo,
    iv: ValueId,
    total_insts: usize,
    trip: usize,
) -> bool {
    if !lp.children.is_empty() || lp.parent.is_none() || total_insts.saturating_mul(trip) > 448 {
        return false;
    }
    let is_iv_shift_amt = |mut v: ValueId| -> bool {
        // Peel shift-amount bitmasking (`(iv + c) & 63` / `iv & 31`) emitted by Rust shifts.
        if let Some(m) = func.value_meta(v)
            && !m.flags.contains(ValueFlags::IS_PARAM)
            && func.insts[m.def as usize].op == Opcode::And
        {
            let aops = func.inst_raw_operands(&func.insts[m.def as usize]);
            if aops.len() >= 2 {
                if const_int_of(func, ValueId::new(aops[1])).is_some() {
                    v = ValueId::new(aops[0]);
                } else if const_int_of(func, ValueId::new(aops[0])).is_some() {
                    v = ValueId::new(aops[1]);
                }
            }
        }
        if v == iv {
            return true;
        }
        let Some(m) = func.value_meta(v) else {
            return false;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let i = &func.insts[m.def as usize];
        if !matches!(i.op, Opcode::Add | Opcode::Sub) {
            return false;
        }
        let ops = func.inst_raw_operands(i);
        ops.len() >= 2
            && ((ops[0] == iv.raw() && const_int_of(func, ValueId::new(ops[1])).is_some())
                || (i.op == Opcode::Add
                    && ops[1] == iv.raw()
                    && const_int_of(func, ValueId::new(ops[0])).is_some()))
    };
    lp.blocks.iter().any(|&bb| {
        func.block_insts(bb).any(|id| {
            let inst = &func.insts[id.index()];
            if matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr) {
                let ops = func.inst_raw_operands(inst);
                return ops.len() >= 2 && is_iv_shift_amt(ValueId::new(ops[1]));
            }
            false
        })
    })
}
