//! `RangeInclusive` (`start..=end`) overflow/exhausted-flag canonicalization and
//! monotone loop-induction-variable bounds check elimination (`-O2`/`-O3`).
//!
//! 1. **Part A (`RangeInclusive` canonicalization):** When an unsigned `AddOverflow(x, 1)` is
//!    dominated by a check proving `x < u_max` (either `x <u anything` or `x <=u end` with
//!    `end < u_max`, e.g. Rust's `RawVec`/slice `<= isize::MAX` guard), `AddOverflow(x, 1)`
//!    cannot overflow: replace `.0` with `Add(x, 1)` and `.1` with `const.i1 0`. That collapses
//!    `RangeInclusive`'s `exhausted` flag PHI to `0` and lets `LoopRotatePass` rotate the loop.
//!    A strict signed upper bound independently proves the signed +1 case.
//! 2. **Part B (Loop-IV BCE):** For monotone non-wrapping step-+1 loop IVs (`start..end` or
//!    `start..=end` with `end < u_max`), folds dominated slice bounds checks:
//!    - `iv <u end + c` (for inclusive `iv <= end`, `c >= 1`, `end <= u_max - c`),
//!    - `iv - 1 <u end` (when `start >= 1`),
//!    - `iv + k <u end + m` (when `k <= m` strict or `k < m` inclusive and `end <= u_max - m`),
//!    - 2D non-overflowing `r * W + c <u N * W`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, insert_const_int_before,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    cfg_has_rpo_back_edge,
};

#[path = "affine_differences.rs"]
mod affine_differences;
#[path = "conditional_exchange.rs"]
mod conditional_exchange;
#[path = "coordinate_checks.rs"]
mod coordinate_checks;
#[path = "index_ranges.rs"]
mod index_ranges;
#[path = "modular_pipeline.rs"]
mod modular_pipeline;

#[path = "loop_bce_version.rs"]
mod loop_bce_version;
pub use loop_bce_version::LoopBceVersionPass;

/// Canonicalizes provably non-overflowing `RangeInclusive` steps and eliminates dominated
/// loop-IV slice bounds checks.
#[derive(Copy, Clone, Debug, Default)]
pub struct RangeInclusiveOptPass;

#[inline]
fn mask_bits(width: u8) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    }
}

#[inline]
fn sign_bit(width: u8) -> u128 {
    if width == 0 || width > 128 {
        0
    } else {
        1u128 << (width - 1)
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

/// Dominating edge-derived integer range facts collected in one `O(B)` RPO pass.
struct DomFactTable {
    /// A strict signed upper bound excludes the signed maximum, even when
    /// the lower end of the range is unknown. Keep this separate from unsigned slack.
    signed_below_max: FxHashMap<ValueId, Vec<BlockId>>,
    /// `v -> [(guard_bb, max_allowed_slack)]` where `v <= u_max - slack` holds at `guard_bb`
    /// (`slack >= 1` proves `v < u_max`; `slack >= 1 << (w-1)` proves `v <= isize::MAX`).
    max_slack_guards: FxHashMap<ValueId, Vec<(BlockId, u128)>>,
    /// `v -> [(guard_bb, bound, inclusive)]` where `v <u bound` (`!inclusive`) or
    /// `v <=u bound` (`inclusive`) holds at `guard_bb`.
    ub_guards: FxHashMap<ValueId, Vec<(BlockId, ValueId, bool)>>,
    /// `(a, b) -> [guard_bb]` where unsigned `MulOverflow(a, b)` overflow flag is `false` at `guard_bb`.
    mul_no_ovf_guards: FxHashMap<(ValueId, ValueId), Vec<BlockId>>,
    /// `(base, bound) -> [(guard_bb, k_hi)]` where non-wrapping `base + k_hi <u bound` holds at `guard_bb`.
    offset_ub_guards: FxHashMap<(ValueId, ValueId), Vec<(BlockId, u128)>>,
}

impl DomFactTable {
    fn compute(func: &Function, cfg: &CfgInfo) -> Self {
        let mut tbl = Self {
            signed_below_max: FxHashMap::default(),
            max_slack_guards: FxHashMap::default(),
            ub_guards: FxHashMap::default(),
            mul_no_ovf_guards: FxHashMap::default(),
            offset_ub_guards: FxHashMap::default(),
        };
        for &pred in cfg.rpo() {
            let last = func.blocks[pred.index()].last_inst;
            if !last.is_valid() {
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
            let t_bb = BlockId::new(ops[1]);
            let f_bb = BlockId::new(ops[2]);
            if t_bb == f_bb {
                continue;
            }
            if t_bb.index() != 0 && cfg.preds(t_bb) == [pred] {
                tbl.record_cond(func, cond, true, t_bb, 0);
            }
            if f_bb.index() != 0 && cfg.preds(f_bb) == [pred] {
                tbl.record_cond(func, cond, false, f_bb, 0);
            }
        }
        tbl
    }

    fn record_slack(&mut self, v: ValueId, gbb: BlockId, slack: u128) {
        if slack == 0 {
            return;
        }
        let entry = self.max_slack_guards.entry(v).or_default();
        if let Some(existing) = entry.iter_mut().find(|(b, _)| *b == gbb) {
            if slack > existing.1 {
                existing.1 = slack;
            }
        } else {
            entry.push((gbb, slack));
        }
    }

    fn record_ub(&mut self, v: ValueId, gbb: BlockId, bound: ValueId, inclusive: bool) {
        let entry = self.ub_guards.entry(v).or_default();
        if !entry.contains(&(gbb, bound, inclusive)) {
            entry.push((gbb, bound, inclusive));
        }
        if !inclusive {
            // `v <u bound` unconditionally implies `v <= u_max - 1`.
            self.record_slack(v, gbb, 1);
        }
    }

    fn record_cond(
        &mut self,
        func: &Function,
        cond: ValueId,
        holds_true: bool,
        gbb: BlockId,
        depth: u8,
    ) {
        if depth > 3 {
            return;
        }
        let Some(meta) = func.value_meta(cond) else {
            return;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::And if holds_true && ops.len() >= 2 => {
                self.record_cond(func, ValueId::new(ops[0]), true, gbb, depth + 1);
                self.record_cond(func, ValueId::new(ops[1]), true, gbb, depth + 1);
            }
            Opcode::Or if !holds_true && ops.len() >= 2 => {
                self.record_cond(func, ValueId::new(ops[0]), false, gbb, depth + 1);
                self.record_cond(func, ValueId::new(ops[1]), false, gbb, depth + 1);
            }
            Opcode::Not if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
                self.record_cond(func, ValueId::new(ops[0]), !holds_true, gbb, depth + 1);
            }
            Opcode::Xor if ops.len() >= 2 && func.value_type(cond) == Some(TypeId::I1) => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                    self.record_cond(func, a, !holds_true, gbb, depth + 1);
                } else if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                    self.record_cond(func, b, !holds_true, gbb, depth + 1);
                }
            }
            Opcode::ExtractResult if !holds_true && inst.aux == 1 && !ops.is_empty() => {
                let pair = ValueId::new(ops[0]);
                if let Some(pm) = func.value_meta(pair)
                    && !pm.flags.contains(ValueFlags::IS_PARAM)
                {
                    let pinst = func.insts[pm.def as usize];
                    let pops = func.inst_raw_operands(&pinst);
                    if !pinst.flags.contains(InstFlags::SIGNED) && pops.len() >= 2 {
                        let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
                        if pinst.op == Opcode::AddOverflow {
                            if let Some((c, _)) = const_int_of(func, b) {
                                self.record_slack(a, gbb, c);
                            }
                            if let Some((c, _)) = const_int_of(func, a) {
                                self.record_slack(b, gbb, c);
                            }
                        } else if pinst.op == Opcode::MulOverflow {
                            self.mul_no_ovf_guards.entry((a, b)).or_default().push(gbb);
                            self.mul_no_ovf_guards.entry((b, a)).or_default().push(gbb);
                        }
                    }
                }
            }
            Opcode::ICmp if ops.len() >= 2 => {
                let Some(raw_pred) = ICmpPred::from_u16(inst.aux) else {
                    return;
                };
                let pred = if holds_true {
                    raw_pred
                } else {
                    invert_pred(raw_pred)
                };
                let lhs = ValueId::new(ops[0]);
                let rhs = ValueId::new(ops[1]);
                let Some(w) = func.value_type(lhs).and_then(|t| t.int_bits()) else {
                    return;
                };
                let umax = mask_bits(w);

                // Record general upper-bound facts `x <u y` and `x <=u y`.
                match pred {
                    ICmpPred::Ult => {
                        self.record_ub(lhs, gbb, rhs, false);
                        if let Some((base, k_hi)) = non_wrapping_base_offset(func, lhs, w)
                            && (k_hi >= 1 || shl_alignment_shift(func, base, w).is_some())
                        {
                            self.offset_ub_guards
                                .entry((base, rhs))
                                .or_default()
                                .push((gbb, k_hi));
                        }
                    }
                    ICmpPred::Ule => self.record_ub(lhs, gbb, rhs, true),
                    ICmpPred::Ugt => {
                        self.record_ub(rhs, gbb, lhs, false);
                        if let Some((base, k_hi)) = non_wrapping_base_offset(func, rhs, w)
                            && (k_hi >= 1 || shl_alignment_shift(func, base, w).is_some())
                        {
                            self.offset_ub_guards
                                .entry((base, lhs))
                                .or_default()
                                .push((gbb, k_hi));
                        }
                    }
                    ICmpPred::Uge => self.record_ub(rhs, gbb, lhs, true),
                    ICmpPred::Slt => self.signed_below_max.entry(lhs).or_default().push(gbb),
                    ICmpPred::Sgt => self.signed_below_max.entry(rhs).or_default().push(gbb),
                    _ => {}
                }

                // Constant RHS facts (normalized to `v <pred> c`).
                let (v, c, npred) = if let Some((c, _)) = const_int_of(func, rhs) {
                    (lhs, c & umax, pred)
                } else if let Some((c, _)) = const_int_of(func, lhs) {
                    (rhs, c & umax, swap_pred(pred))
                } else {
                    return;
                };
                match npred {
                    ICmpPred::Ult if c > 0 => self.record_slack(v, gbb, umax - (c - 1)),
                    ICmpPred::Ule if c < umax => self.record_slack(v, gbb, umax - c),
                    ICmpPred::Ne if c == umax => self.record_slack(v, gbb, 1),
                    ICmpPred::Sge if c == 0 && w >= 2 => {
                        self.record_slack(v, gbb, sign_bit(w));
                    }
                    ICmpPred::Sgt if c == umax && w >= 2 => {
                        self.record_slack(v, gbb, sign_bit(w));
                    }
                    ICmpPred::Ne | ICmpPred::Ugt if c == 0 => {
                        // Recognize `Add(a, 1) != 0` / `Add(a, 1) >u 0` (e.g. `dp[0]` bounds
                        // check on `vec![0; m + 1]`): `(a + 1) mod 2^W != 0` proves `a < u_max`.
                        if let Some(vm) = func.value_meta(v)
                            && !vm.flags.contains(ValueFlags::IS_PARAM)
                        {
                            let vinst = func.insts[vm.def as usize];
                            if vinst.op == Opcode::Add {
                                let aops = func.inst_raw_operands(&vinst);
                                if aops.len() >= 2 {
                                    let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                                    if const_int_of(func, ab).is_some_and(|(k, _)| k == 1) {
                                        self.record_slack(aa, gbb, 1);
                                    } else if const_int_of(func, aa).is_some_and(|(k, _)| k == 1) {
                                        self.record_slack(ab, gbb, 1);
                                    }
                                }
                            }
                        }
                    }
                    ICmpPred::Uge if c >= 1 => {
                        if let Some(vm) = func.value_meta(v)
                            && !vm.flags.contains(ValueFlags::IS_PARAM)
                        {
                            let vinst = func.insts[vm.def as usize];
                            if vinst.op == Opcode::Add {
                                let aops = func.inst_raw_operands(&vinst);
                                if aops.len() >= 2 {
                                    let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                                    if const_int_of(func, ab).is_some_and(|(k, _)| k == 1) {
                                        self.record_slack(aa, gbb, 1);
                                    } else if const_int_of(func, aa).is_some_and(|(k, _)| k == 1) {
                                        self.record_slack(ab, gbb, 1);
                                    }
                                }
                            }
                        }
                    }
                    ICmpPred::Eq if c == 0 => {
                        // Recognize `(x & mask_c) == 0` -> `x <= umax - (mask_c & umax)`
                        // (e.g. `tst x, #0x8000000000000000; b.ne panic` proves `x <= isize::MAX`).
                        if let Some(vm) = func.value_meta(v)
                            && !vm.flags.contains(ValueFlags::IS_PARAM)
                        {
                            let vinst = func.insts[vm.def as usize];
                            if vinst.op == Opcode::And {
                                let aops = func.inst_raw_operands(&vinst);
                                if aops.len() >= 2 {
                                    let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                                    if let Some((mc, _)) = const_int_of(func, ab) {
                                        let m = mc & umax;
                                        if m != 0 {
                                            self.record_slack(aa, gbb, m);
                                        }
                                    } else if let Some((mc, _)) = const_int_of(func, aa) {
                                        let m = mc & umax;
                                        if m != 0 {
                                            self.record_slack(ab, gbb, m);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Returns the largest proven slack `s` (`v <= u_max - s`) at `use_bb`.
    fn proven_slack(&self, func: &Function, dom: &DomTree, v: ValueId, use_bb: BlockId) -> u128 {
        let Some(w) = func.value_type(v).and_then(|t| t.int_bits()) else {
            return 0;
        };
        let umax = mask_bits(w);
        let mut best = 0u128;

        // 1. Intrinsic definition-based upper bounds + `func.value_ranges` metadata.
        if let Some((c, _)) = const_int_of(func, v) {
            return umax.saturating_sub(c & umax);
        }
        if let Some((_, vr)) = func.value_ranges.iter().find(|(vid, _)| *vid == v)
            && vr.lo <= vr.hi
            && vr.hi < umax
        {
            best = best.max(umax - vr.hi);
        }
        if let Some(meta) = func.value_meta(v)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
        {
            let def = func.insts[meta.def as usize];
            let ops = func.inst_raw_operands(&def);
            match def.op {
                Opcode::ZExt if !ops.is_empty() => {
                    if let Some(sw) = func
                        .value_type(ValueId::new(ops[0]))
                        .and_then(|t| t.int_bits())
                        && sw < w
                    {
                        best = best.max(umax - mask_bits(sw));
                    }
                }
                Opcode::LShr if ops.len() >= 2 => {
                    if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && sh > 0
                        && sh < u128::from(w)
                    {
                        best = best.max(umax - (umax >> (sh as u32)));
                    }
                }
                Opcode::UDiv if ops.len() >= 2 => {
                    if let Some((d, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && d >= 2
                    {
                        best = best.max(umax - (umax / d));
                    }
                }
                Opcode::URem => {
                    best = best.max(1);
                }
                Opcode::And if ops.len() >= 2 => {
                    if let Some((c, _)) = const_int_of(func, ValueId::new(ops[1]))
                        .or_else(|| const_int_of(func, ValueId::new(ops[0])))
                    {
                        best = best.max(umax - (c & umax));
                    }
                }
                _ => {}
            }
        }

        // 2. Dominating branch guards.
        if let Some(guards) = self.max_slack_guards.get(&v) {
            for &(gbb, s) in guards {
                if s > best && dom.dominates(gbb, use_bb) {
                    best = s;
                }
            }
        }

        // 3. One-step transitive `v <= bound` with `bound` having slack.
        if let Some(ubs) = self.ub_guards.get(&v) {
            for &(gbb, bound, inclusive) in ubs {
                if !dom.dominates(gbb, use_bb) {
                    continue;
                }
                let bs = self.direct_slack(func, dom, bound, use_bb);
                let total = if inclusive { bs } else { bs.saturating_add(1) };
                if total > best {
                    best = total;
                }
            }
        }
        best
    }

    /// Non-recursive helper for step 3 above.
    fn direct_slack(&self, func: &Function, dom: &DomTree, v: ValueId, use_bb: BlockId) -> u128 {
        let Some(w) = func.value_type(v).and_then(|t| t.int_bits()) else {
            return 0;
        };
        let umax = mask_bits(w);
        if let Some((c, _)) = const_int_of(func, v) {
            return umax.saturating_sub(c & umax);
        }
        let mut best = 0u128;
        if let Some((_, vr)) = func.value_ranges.iter().find(|(vid, _)| *vid == v)
            && vr.lo <= vr.hi
            && vr.hi < umax
        {
            best = best.max(umax - vr.hi);
        }
        if let Some(guards) = self.max_slack_guards.get(&v) {
            for &(gbb, s) in guards {
                if s > best && dom.dominates(gbb, use_bb) {
                    best = s;
                }
            }
        }
        best
    }

    fn mul_no_overflow(
        &self,
        func: &Function,
        dom: &DomTree,
        a: ValueId,
        b: ValueId,
        bb: BlockId,
    ) -> bool {
        let Some(w) = func.value_type(a).and_then(|t| t.int_bits()) else {
            return false;
        };
        let umax = mask_bits(w);
        if let (Some((ca, _)), Some((cb, _))) = (const_int_of(func, a), const_int_of(func, b))
            && (ca & umax)
                .checked_mul(cb & umax)
                .is_some_and(|p| p <= umax)
        {
            return true;
        }
        if let Some(gbbs) = self.mul_no_ovf_guards.get(&(a, b))
            && gbbs.iter().any(|&gbb| dom.dominates(gbb, bb))
        {
            return true;
        }
        false
    }
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
    }
}

/// Information about a proven non-wrapping monotone step-+1 loop induction variable.
struct MonotoneIv {
    iv: ValueId,
    width: u8,
    start_c: Option<u128>,
    end_val: ValueId,
    inclusive: bool,
    guard_bb: BlockId,
}

impl FunctionPass for RangeInclusiveOptPass {
    fn name(&self) -> &'static str {
        "range-inclusive-opt"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg_opt.level, OptLevel::Default | OptLevel::Aggressive)
            || func.blocks.len() < 3
            || !cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let (cfg, dom, loops) = analyses.cfg_dom_loops(func);
        if loops.loops.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let facts = DomFactTable::compute(func, cfg);

        // Part A: Find signed and unsigned `AddOverflow(x, 1)` proven not to overflow.
        let mut add_ovf_rewrites = Vec::new();
        let mut extracts = FxHashMap::<ValueId, Vec<InstId>>::default();
        for &bb in cfg.rpo() {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::ExtractResult
                    && inst.aux <= 1
                    && inst.result.is_valid()
                    && let Some(&pair) = func.inst_raw_operands(&inst).first()
                {
                    extracts.entry(ValueId::new(pair)).or_default().push(iid);
                }
                if inst.op != Opcode::AddOverflow || !inst.result.is_valid() {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (x, one_v) = if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                    (a, b)
                } else if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                    (b, a)
                } else {
                    continue;
                };
                let Some(ty) = func.value_type(x) else {
                    continue;
                };
                if !ty.is_int() {
                    continue;
                }
                let safe = if inst.flags.contains(InstFlags::SIGNED) {
                    // In i1 the bit pattern 1 means -1, not a positive step.
                    ty != TypeId::I1
                        && facts.signed_below_max.get(&x).is_some_and(|guards| {
                            guards.iter().any(|&guard| dom.dominates(guard, bb))
                        })
                } else {
                    facts.proven_slack(func, dom, x, bb) >= 1
                };
                if safe {
                    add_ovf_rewrites.push((iid, x, one_v, ty));
                }
            }
        }

        add_ovf_rewrites.retain(|&(id, ..)| extracts.contains_key(&func.insts[id.index()].result));

        // Part B: Discover monotone non-wrapping step-+1 loop IVs and fold dominated BCE ICmps.
        let ivs = discover_monotone_ivs(func, cfg, dom, loops, &facts);
        let bce_folds = find_dominated_bce_folds(func, cfg, dom, &facts, &ivs);

        let mut cfg_changed = false;
        let coordinates = coordinate_checks::fold(func, cfg);
        let has_val_edits = coordinates || !add_ovf_rewrites.is_empty() || !bce_folds.is_empty();
        if has_val_edits {
            let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut dead_iids: Vec<InstId> = Vec::new();

            // Apply Part A rewrites.
            for (pair_iid, x, one_v, ty) in add_ovf_rewrites {
                let pair_val = func.insts[pair_iid.index()].result;
                let sum_id = func.insts.len() as u32;
                let sum_val = func.alloc_value(sum_id, ty, ValueFlags::NONE);
                let (ops_start, ops_len) = func.push_operands(&[x.raw(), one_v.raw()]);
                func.insert_inst_before(
                    pair_iid,
                    Inst {
                        op: Opcode::Add,
                        flags: InstFlags::NONE,
                        result: sum_val,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                let zero_i1 = insert_const_int_before(func, pair_iid, TypeId::I1, 0);
                // A tuple may also flow to a phi or return. DCE can remove
                // the producer when all of its projections are gone.
                for &id in &extracts[&pair_val] {
                    let extract = func.insts[id.index()];
                    replacements.insert(
                        extract.result,
                        if extract.aux == 0 { sum_val } else { zero_i1 },
                    );
                    dead_iids.push(id);
                }
            }

            // Apply Part B BCE folds.
            for (iid, old_val, bval) in bce_folds {
                let cval = insert_const_int_before(func, iid, TypeId::I1, u128::from(bval));
                replacements.insert(old_val, cval);
                dead_iids.push(iid);
            }

            batch_replace_uses(func, &replacements);
            batch_unlink_insts_clean(func, &dead_iids);
        }

        let pipelined =
            cfg_opt.level == OptLevel::Aggressive && modular_pipeline::run(func, cfg, dom, loops);
        let strength =
            cfg_opt.level == OptLevel::Aggressive && affine_differences::run(func, dom, loops);
        let indices = index_ranges::simplify(func, cfg, dom, loops);
        if cfg_opt.level == OptLevel::Aggressive
            && matches!(cfg_opt.target.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
            && conditional_exchange::convert(func, cfg, loops)
        {
            cfg_changed = true;
        }

        // Part C: Convert pure empty-arm 3..=4-Phi triangles/diamonds inside loops into `Select`s
        // (e.g. `if score > best { best = score; best_i = i; best_j = j; }`).
        let cfg_for_ifconv = CfgInfo::compute(func);
        if convert_empty_arm_multi_phi_to_select(func, &cfg_for_ifconv) {
            cfg_changed = true;
        }

        if !strength && !pipelined && !indices && !has_val_edits && !cfg_changed {
            return Ok(PreservedAnalyses::ALL);
        }
        if cfg_changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        }
    }
}

fn is_step_plus_one(func: &Function, iv: ValueId, back_v: ValueId) -> bool {
    let Some(m) = func.value_meta(back_v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (a == iv && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == iv && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
        }
        Opcode::ExtractResult if inst.aux == 0 && !ops.is_empty() => {
            let Some(pm) = func.value_meta(ValueId::new(ops[0])) else {
                return false;
            };
            if pm.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let pinst = func.insts[pm.def as usize];
            if pinst.op != Opcode::AddOverflow || pinst.flags.contains(InstFlags::SIGNED) {
                return false;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() < 2 {
                return false;
            }
            let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
            (a == iv && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == iv && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
        }
        _ => false,
    }
}

fn discover_monotone_ivs(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    facts: &DomFactTable,
) -> Vec<MonotoneIv> {
    let mut out = Vec::new();
    for lp in &loops.loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let hdr = lp.header;
        let latch = lp.latches[0];
        let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let preds = cfg.preds(hdr);
        if preds.len() != 2 {
            continue;
        }
        let pre = if preds[0] == latch && !loop_set.contains(&preds[1]) {
            preds[1]
        } else if preds[1] == latch && !loop_set.contains(&preds[0]) {
            preds[0]
        } else {
            continue;
        };
        for iid in func.block_insts(hdr) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() != 4 {
                continue;
            }
            let Some(width) = func.value_type(inst.result).and_then(|t| t.int_bits()) else {
                continue;
            };
            let (b0, v0) = (BlockId::new(ops[0]), ValueId::new(ops[1]));
            let (b1, v1) = (BlockId::new(ops[2]), ValueId::new(ops[3]));
            let (init_v, back_v) = if b0 == pre && b1 == latch {
                (v0, v1)
            } else if b0 == latch && b1 == pre {
                (v1, v0)
            } else {
                continue;
            };
            if !is_step_plus_one(func, inst.result, back_v) {
                continue;
            }
            let Some(ubs) = facts.ub_guards.get(&inst.result) else {
                continue;
            };
            let start_c = const_int_of(func, init_v).map(|(c, _)| c & mask_bits(width));
            for &(gbb, end_val, inclusive) in ubs {
                if !loop_set.contains(&gbb) || !dom.dominates(gbb, latch) {
                    continue;
                }
                // For inclusive `iv <= end`, require `end < u_max` so `iv + 1` never wraps to `0`.
                if inclusive && facts.proven_slack(func, dom, end_val, gbb) < 1 {
                    continue;
                }
                out.push(MonotoneIv {
                    iv: inst.result,
                    width,
                    start_c,
                    end_val,
                    inclusive,
                    guard_bb: gbb,
                });
            }
        }
    }
    out
}

/// Decomposes `v` into `(base, signed_const_offset)` across 0 or 1 `Add`/`Sub` by constant.
fn split_const_offset(func: &Function, v: ValueId, width: u8) -> (ValueId, i128) {
    let Some(m) = func.value_meta(v) else {
        return (v, 0);
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return (v, 0);
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    let mask = mask_bits(width);
    let to_signed = |c: u128| -> i128 {
        let shift = 128u8.saturating_sub(width);
        (((c & mask) << shift) as i128) >> shift
    };
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some((c, _)) = const_int_of(func, b) {
                return (a, to_signed(c));
            }
            if let Some((c, _)) = const_int_of(func, a) {
                return (b, to_signed(c));
            }
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some((c, _)) = const_int_of(func, b) {
                let s = to_signed(c);
                if let Some(neg) = s.checked_neg() {
                    return (a, neg);
                }
            }
        }
        _ => {}
    }
    (v, 0)
}

/// Returns `true` iff `x <u y` is mathematically guaranteed at `bb` given `ivs` and `facts`.
#[allow(clippy::too_many_arguments)]
fn prove_ult(
    func: &Function,
    dom: &DomTree,
    facts: &DomFactTable,
    ivs: &[MonotoneIv],
    x: ValueId,
    y: ValueId,
    width: u8,
    bb: BlockId,
) -> bool {
    let (x_base, x_off) = split_const_offset(func, x, width);
    let (y_base, y_off) = split_const_offset(func, y, width);

    // Rules 1–3: `iv + x_off <u end_val + y_off`.
    for info in ivs {
        if info.width != width || info.iv != x_base || !dom.dominates(info.guard_bb, bb) {
            continue;
        }
        // Check `x = iv + x_off` does not underflow or overflow.
        if x_off < 0 {
            let need = (-x_off) as u128;
            if info.start_c.is_none_or(|s| s < need) {
                continue;
            }
        } else if x_off > 0 {
            let k = x_off as u128;
            let slack = facts.proven_slack(func, dom, info.end_val, bb);
            let need_slack = if info.inclusive {
                k
            } else {
                k.saturating_sub(1)
            };
            if slack < need_slack {
                continue;
            }
        }

        // Case A: `y` is `end_val + y_off` (`y_off >= 0`) and `end_val + y_off` cannot wrap.
        if y_base == info.end_val && y_off >= 0 {
            let m = y_off as u128;
            if m > 0 && facts.proven_slack(func, dom, info.end_val, bb) < m {
                continue;
            }
            // Strict (`iv <= end - 1`): `iv + x_off < end + m` iff `x_off <= m`.
            // Inclusive (`iv <= end`):  `iv + x_off < end + m` iff `x_off < m`.
            let holds = if info.inclusive {
                x_off < y_off
            } else {
                x_off <= y_off
            };
            if holds {
                return true;
            }
        }
    }

    // Rule 4: 2D non-overflowing indexing `r * W + c <u N * W`.
    if let Some(xm) = func.value_meta(x)
        && !xm.flags.contains(ValueFlags::IS_PARAM)
    {
        let xinst = func.insts[xm.def as usize];
        if xinst.op == Opcode::Add {
            let xops = func.inst_raw_operands(&xinst);
            if xops.len() >= 2 {
                let (xa, xb) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
                if prove_2d_ult(func, dom, facts, ivs, xa, xb, y, width, bb)
                    || prove_2d_ult(func, dom, facts, ivs, xb, xa, y, width, bb)
                {
                    return true;
                }
            }
        }
    }

    // Rule 5: Dominated non-wrapping sibling-offset check `base + k_hi <u y => base + k_lo <u y`
    // for `0 <= k_lo <= k_hi` (e.g. `sorted[s + 7]` dominating `sorted[s + 4..6]` where `s = j << 3`).
    // Rule 6: Aligned-stride sibling check `base = v << s` with `y % (1 << s) == 0`: any
    // dominating `base + k_prev <u y` implies `base <= y - (1 << s)`, so `base + k_lo <u y`
    // holds for every `0 <= k_lo < (1 << s)` (e.g. `a[4*j] < 384 => a[4*j+1..3] < 384`).
    if let Some((base, k_lo)) = non_wrapping_base_offset(func, x, width)
        && let Some(guards) = facts.offset_ub_guards.get(&(base, y))
    {
        if guards
            .iter()
            .any(|&(gbb, k_hi)| k_lo <= k_hi && dom.dominates(gbb, bb))
        {
            return true;
        }
        if let Some(s) = shl_alignment_shift(func, base, width)
            && k_lo < (1u128 << s)
            && known_trailing_zeros(func, y, width) >= s
            && guards.iter().any(|&(gbb, _)| dom.dominates(gbb, bb))
        {
            return true;
        }
    }
    false
}

/// If `v` is provably a multiple of `1 << s` (`1 <= s < width`) via `Shl(_, s)` or `Mul(_, c)`, returns `Some(s)`.
fn shl_alignment_shift(func: &Function, v: ValueId, width: u8) -> Option<u32> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    match inst.op {
        Opcode::Shl => {
            let (s, _) = const_int_of(func, ValueId::new(ops[1]))?;
            (s > 0 && s < u128::from(width)).then_some(s as u32)
        }
        Opcode::Mul => {
            let c = const_int_of(func, ValueId::new(ops[1]))
                .or_else(|| const_int_of(func, ValueId::new(ops[0])))?
                .0
                & mask_bits(width);
            let tz = c.trailing_zeros();
            (c != 0 && tz > 0 && tz < u32::from(width)).then_some(tz)
        }
        _ => None,
    }
}

/// Returns a guaranteed lower bound on the trailing zero bits of `v` (0 if unknown or zero).
fn known_trailing_zeros(func: &Function, v: ValueId, width: u8) -> u32 {
    if let Some((c, _)) = const_int_of(func, v) {
        let masked = c & mask_bits(width);
        return if masked == 0 {
            0
        } else {
            masked.trailing_zeros().min(u32::from(width))
        };
    }
    shl_alignment_shift(func, v, width).unwrap_or(0)
}

/// Returns a guaranteed upper bound on unsigned value `v` (at `width` bits) if provably `< u_max`.
fn static_unsigned_max(func: &Function, v: ValueId, width: u8) -> Option<u128> {
    let umax = mask_bits(width);
    if let Some((c, _)) = const_int_of(func, v) {
        return Some(c & umax);
    }
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let sw = func.value_type(ValueId::new(ops[0]))?.int_bits()?;
            (sw < width).then(|| mask_bits(sw))
        }
        Opcode::And if ops.len() >= 2 => {
            let a = const_int_of(func, ValueId::new(ops[0])).map(|(c, _)| c & umax);
            let b = const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c & umax);
            a.or(b)
        }
        Opcode::Shl if ops.len() >= 2 => {
            let (s, _) = const_int_of(func, ValueId::new(ops[1]))?;
            if s >= u128::from(width) {
                return None;
            }
            let inner = static_unsigned_max(func, ValueId::new(ops[0]), width)?;
            let shifted = inner.checked_shl(s as u32)?;
            (shifted <= umax).then_some(shifted)
        }
        Opcode::LShr if ops.len() >= 2 => {
            let (s, _) = const_int_of(func, ValueId::new(ops[1]))?;
            (s > 0 && s < u128::from(width)).then(|| umax >> (s as u32))
        }
        _ => None,
    }
}

/// If `v` is provably `base + k` (unsigned, non-wrapping, `k >= 0`), returns `Some((base, k))`.
fn non_wrapping_base_offset(func: &Function, v: ValueId, width: u8) -> Option<(ValueId, u128)> {
    let umax = mask_bits(width);
    if let Some(m) = func.value_meta(v)
        && !m.flags.contains(ValueFlags::IS_PARAM)
    {
        let inst = func.insts[m.def as usize];
        let ops = func.inst_raw_operands(&inst);
        if matches!(inst.op, Opcode::Add | Opcode::Or) && ops.len() >= 2 {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (base, k) = if let Some((c, _)) = const_int_of(func, b) {
                (a, c & umax)
            } else if let Some((c, _)) = const_int_of(func, a) {
                (b, c & umax)
            } else {
                return Some((v, 0));
            };
            if k == 0 {
                return Some((base, 0));
            }
            let nuw_ok = inst.op == Opcode::Add && inst.flags.contains(InstFlags::NUW);
            let max_ok = static_unsigned_max(func, base, width)
                .is_some_and(|bmax| bmax.checked_add(k).is_some_and(|sum| sum <= umax));
            // `Shl(x, s) | k` (or `+ k`) with `k < (1 << s)` has disjoint bits and never wraps.
            let shl_or_ok = shl_alignment_shift(func, base, width)
                .is_some_and(|s| k < (1u128 << s));
            if nuw_ok || max_ok || shl_or_ok {
                return Some((base, k));
            }
        }
    }
    Some((v, 0))
}

/// Converts empty-arm 3..=4-Phi triangles (`A -> {S, M}, S -> M`) and empty diamonds
/// (`A -> {T, F}, T -> M, F -> M`) into branchless `Select`s.
fn convert_empty_arm_multi_phi_to_select(func: &mut Function, cfg: &CfgInfo) -> bool {
    let num_blocks = func.blocks.len();
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    let is_empty_jump_to = |f: &Function, bb: BlockId| -> Option<BlockId> {
        let first = f.blocks[bb.index()].first_inst;
        if !first.is_valid() || first != f.blocks[bb.index()].last_inst {
            return None;
        }
        let inst = f.insts[first.index()];
        (inst.op == Opcode::Jump).then(|| BlockId::new(f.inst_raw_operands(&inst)[0]))
    };

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if !a_last.is_valid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let aops = func.inst_raw_operands(&a_term);
        if aops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(aops[0]);
        let t_bb = BlockId::new(aops[1]);
        let f_bb = BlockId::new(aops[2]);
        if t_bb == f_bb || t_bb == a || f_bb == a {
            continue;
        }
        // Skip heavily skewed cold branches (`< 1:20`).
        let lopsided = func.branch_weights.iter().any(|&(bb, tw, fw)| {
            if bb != a {
                return false;
            }
            let tot = u64::from(tw) + u64::from(fw);
            tot > 0 && u64::from(tw.min(fw)).saturating_mul(20) < tot
        });
        if lopsided {
            continue;
        }

        // Match either empty triangle or empty diamond -> `(m_bb, pred_t, pred_f, dead_arms)`.
        let matched = if cfg.preds(t_bb) == [a]
            && !touched[t_bb.index()]
            && is_empty_jump_to(func, t_bb) == Some(f_bb)
        {
            Some((f_bb, t_bb, a, vec![t_bb]))
        } else if cfg.preds(f_bb) == [a]
            && !touched[f_bb.index()]
            && is_empty_jump_to(func, f_bb) == Some(t_bb)
        {
            Some((t_bb, a, f_bb, vec![f_bb]))
        } else if cfg.preds(t_bb) == [a]
            && cfg.preds(f_bb) == [a]
            && !touched[t_bb.index()]
            && !touched[f_bb.index()]
            && let Some(mt) = is_empty_jump_to(func, t_bb)
            && is_empty_jump_to(func, f_bb) == Some(mt)
        {
            Some((mt, t_bb, f_bb, vec![t_bb, f_bb]))
        } else {
            None
        };
        let Some((m_bb, pred_t, pred_f, dead_arms)) = matched else {
            continue;
        };
        if m_bb == BlockId::new(0)
            || m_bb == a
            || touched[m_bb.index()]
            || cfg.preds(m_bb).len() != 2
            || !cfg.preds(m_bb).contains(&pred_t)
            || !cfg.preds(m_bb).contains(&pred_f)
        {
            continue;
        }
        if func
            .block_insts(m_bb)
            .any(|i| func.insts[i.index()].op.is_eh_pad())
        {
            continue;
        }
        let m_phis: Vec<InstId> = func
            .block_insts(m_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        if !(3..=4).contains(&m_phis.len()) {
            continue;
        }
        let mut phi_pairs: Vec<(InstId, ValueId, TypeId, ValueId, ValueId)> = Vec::new();
        let mut ok = true;
        for &pid in &m_phis {
            let pinst = func.insts[pid.index()];
            let Some(ty) = func.value_type(pinst.result) else {
                ok = false;
                break;
            };
            if !ty.is_valid() || ty.is_void() || ty.is_token() {
                ok = false;
                break;
            }
            let pops = func.inst_raw_operands(&pinst);
            if pops.len() != 4 {
                ok = false;
                break;
            }
            let (b0, v0) = (BlockId::new(pops[0]), ValueId::new(pops[1]));
            let (b1, v1) = (BlockId::new(pops[2]), ValueId::new(pops[3]));
            let (vt, vf) = if b0 == pred_t && b1 == pred_f {
                (v0, v1)
            } else if b0 == pred_f && b1 == pred_t {
                (v1, v0)
            } else {
                ok = false;
                break;
            };
            phi_pairs.push((pid, pinst.result, ty, vt, vf));
        }
        if !ok {
            continue;
        }

        let mut reps: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead_phis: Vec<InstId> = Vec::with_capacity(phi_pairs.len());
        for (pid, phi_val, ty, vt, vf) in phi_pairs {
            let sel_val = if vt == vf {
                vt
            } else {
                let sv = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
                let (ops_start, ops_len) = func.push_operands(&[cond.raw(), vt.raw(), vf.raw()]);
                func.insert_inst_before(
                    a_last,
                    Inst {
                        op: Opcode::Select,
                        flags: InstFlags::NONE,
                        result: sv,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                sv
            };
            reps.insert(phi_val, sel_val);
            dead_phis.push(pid);
        }
        let (j_start, j_len) = func.push_operands(&[m_bb.raw()]);
        func.insts[a_last.index()] = Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_start,
            ops_len: j_len,
            aux: 0,
        };
        func.branch_weights.retain(|&(bb, _, _)| bb != a);
        batch_replace_uses(func, &reps);
        batch_unlink_insts_clean(func, &dead_phis);

        touched[ai] = true;
        touched[m_bb.index()] = true;
        for d in dead_arms {
            touched[d.index()] = true;
        }
        changed = true;
    }
    changed
}

/// Checks if `row + col <u limit` where `row = r * W` (or `r << s`), `0 <= r < N`,
/// `0 <= col < W`, and `limit = N * W` (or constant `>= N * W`) without overflow.
#[allow(clippy::too_many_arguments)]
fn prove_2d_ult(
    func: &Function,
    dom: &DomTree,
    facts: &DomFactTable,
    ivs: &[MonotoneIv],
    row: ValueId,
    col: ValueId,
    limit: ValueId,
    width: u8,
    bb: BlockId,
) -> bool {
    let Some(rm) = func.value_meta(row) else {
        return false;
    };
    if rm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let rinst = func.insts[rm.def as usize];
    let rops = func.inst_raw_operands(&rinst);
    if rops.len() < 2 {
        return false;
    }

    // Extract candidate `(r_val, w_val)` or `(r_val, w_const)` from `Mul` or `Shl`.
    let mut pairs: Vec<(ValueId, Option<ValueId>, Option<u128>)> = Vec::new();
    match rinst.op {
        Opcode::Mul => {
            let (a, b) = (ValueId::new(rops[0]), ValueId::new(rops[1]));
            pairs.push((a, Some(b), const_int_of(func, b).map(|(c, _)| c)));
            pairs.push((b, Some(a), const_int_of(func, a).map(|(c, _)| c)));
        }
        Opcode::Shl => {
            if let Some((s, _)) = const_int_of(func, ValueId::new(rops[1]))
                && s < u128::from(width)
            {
                pairs.push((ValueId::new(rops[0]), None, Some(1u128 << (s as u32))));
            }
        }
        _ => return false,
    }

    for (r_val, w_val_opt, w_const_opt) in pairs {
        // Prove `0 <= col < W`.
        let col_lt_w = if let Some(wv) = w_val_opt {
            prove_ult_single_iv(func, dom, facts, ivs, col, wv, width, bb)
        } else if let Some(wc) = w_const_opt {
            ivs.iter().any(|info| {
                info.width == width
                    && info.iv == col
                    && dom.dominates(info.guard_bb, bb)
                    && const_int_of(func, info.end_val).is_some_and(|(ec, _)| {
                        let e = ec & mask_bits(width);
                        if info.inclusive { e < wc } else { e <= wc }
                    })
            })
        } else {
            false
        };
        if !col_lt_w {
            continue;
        }

        // Find `N` such that `0 <= r_val < N`.
        let (r_base, r_off) = split_const_offset(func, r_val, width);
        for r_info in ivs {
            if r_info.width != width || r_info.iv != r_base || !dom.dominates(r_info.guard_bb, bb) {
                continue;
            }
            let r_lt_n = if r_off == 0 && !r_info.inclusive {
                true
            } else {
                r_off == -1 && r_info.inclusive && r_info.start_c.is_some_and(|s| s >= 1)
            };
            if !r_lt_n {
                continue;
            }
            let n_val = r_info.end_val;

            // Check `limit >= N * W` with no overflow.
            if let (Some((nc, _)), Some(wc), Some((lc, _))) = (
                const_int_of(func, n_val),
                w_const_opt,
                const_int_of(func, limit),
            ) {
                let m = mask_bits(width);
                if (nc & m)
                    .checked_mul(wc & m)
                    .is_some_and(|prod| prod <= (lc & m))
                {
                    return true;
                }
            }
            if let Some(wv) = w_val_opt
                && let Some(lm) = func.value_meta(limit)
                && !lm.flags.contains(ValueFlags::IS_PARAM)
            {
                let linst = func.insts[lm.def as usize];
                let lops = func.inst_raw_operands(&linst);
                if linst.op == Opcode::Mul
                    && lops.len() >= 2
                    && ((ValueId::new(lops[0]) == n_val && ValueId::new(lops[1]) == wv)
                        || (ValueId::new(lops[1]) == n_val && ValueId::new(lops[0]) == wv))
                    && facts.mul_no_overflow(func, dom, n_val, wv, bb)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Non-recursive single-IV check `x <u y` used inside `prove_2d_ult`.
#[allow(clippy::too_many_arguments)]
fn prove_ult_single_iv(
    func: &Function,
    dom: &DomTree,
    facts: &DomFactTable,
    ivs: &[MonotoneIv],
    x: ValueId,
    y: ValueId,
    width: u8,
    bb: BlockId,
) -> bool {
    let (y_base, y_off) = split_const_offset(func, y, width);
    for info in ivs {
        if info.width != width || info.iv != x || !dom.dominates(info.guard_bb, bb) {
            continue;
        }
        if y_base == info.end_val && y_off >= 0 {
            let m = y_off as u128;
            if m > 0 && facts.proven_slack(func, dom, info.end_val, bb) < m {
                continue;
            }
            if (info.inclusive && y_off > 0) || (!info.inclusive && y_off >= 0) {
                return true;
            }
        }
    }
    false
}

fn find_dominated_bce_folds(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    facts: &DomFactTable,
    ivs: &[MonotoneIv],
) -> Vec<(InstId, ValueId, bool)> {
    if ivs.is_empty() && facts.offset_ub_guards.is_empty() {
        return Vec::new();
    }
    let mut folds = Vec::new();
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp || !inst.result.is_valid() {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            if !matches!(
                pred,
                ICmpPred::Ult
                    | ICmpPred::Ule
                    | ICmpPred::Ugt
                    | ICmpPred::Uge
                    | ICmpPred::Eq
                    | ICmpPred::Ne
            ) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let x = ValueId::new(ops[0]);
            let y = ValueId::new(ops[1]);
            let Some(w) = func.value_type(x).and_then(|t| t.int_bits()) else {
                continue;
            };

            let mut folded = None;
            if prove_ult(func, dom, facts, ivs, x, y, w, bb) {
                folded = match pred {
                    ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ne => Some(true),
                    ICmpPred::Uge | ICmpPred::Ugt | ICmpPred::Eq => Some(false),
                    _ => None,
                };
            } else if prove_ult(func, dom, facts, ivs, y, x, w, bb) {
                folded = match pred {
                    ICmpPred::Ugt | ICmpPred::Uge | ICmpPred::Ne => Some(true),
                    ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Eq => Some(false),
                    _ => None,
                };
            }
            if let Some(b) = folded {
                folds.push((iid, inst.result, b));
            }
        }
    }
    folds
}

#[cfg(test)]
#[path = "checked_steps_tests.rs"]
mod checked_steps_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, SccpPass};
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn eliminates_range_inclusive_overflow_and_gyrase_bounds_checks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_fn = mb.declare_extern(
            "core::panicking::panic_bounds_check",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "range_inc_bce",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let m = fb.param(0);
            let entry = fb.create_block();
            let guard_ok = fb.create_block();
            let hdr = fb.create_block();
            let check_bb = fb.create_block();
            let body = fb.create_block();
            let ok1 = fb.create_block();
            let ok2 = fb.create_block();
            let panic_bb = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let sign_mask = fb.const_int(TypeId::I64, 1u128 << 63);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z1 = fb.const_int(TypeId::I1, 0);
            let hi = fb.binop(Opcode::And, InstFlags::NONE, m, sign_mask);
            let fits_isize = fb.icmp(ICmpPred::Eq, hi, c0);
            fb.branch(fits_isize, guard_ok, panic_bb);

            fb.switch_to_block(guard_ok);
            let m_plus_1 = fb.add(m, c1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[]);
            let (ex_phi_id, ex_phi) = fb.phi(TypeId::I1, &[]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[]);
            fb.branch(ex_phi, exit, check_bb);

            fb.switch_to_block(check_bb);
            let le = fb.icmp(ICmpPred::Ule, j_phi, m);
            fb.branch(le, body, exit);

            fb.switch_to_block(body);
            let pair = fb.int_overflow(Opcode::AddOverflow, false, j_phi, c1);
            let j_next = fb.extract_result(pair, 0);
            let ovf = fb.extract_result(pair, 1);
            // Bounds check 1: `j < m + 1`
            let bc1 = fb.icmp(ICmpPred::Ult, j_phi, m_plus_1);
            fb.branch(bc1, ok1, panic_bb);

            fb.switch_to_block(ok1);
            // Bounds check 2: `j - 1 < m`
            let jm1 = fb.sub(j_phi, c1);
            let bc2 = fb.icmp(ICmpPred::Ult, jm1, m);
            fb.branch(bc2, ok2, panic_bb);

            fb.switch_to_block(ok2);
            let acc_next = fb.add(acc_phi, jm1);
            fb.jump(hdr);

            fb.switch_to_block(panic_bb);
            fb.call(panic_fn, &[m, m], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(exit);
            fb.ret(&[acc_phi]);

            fb.add_phi_incoming(j_phi_id, guard_ok, c1);
            fb.add_phi_incoming(j_phi_id, ok2, j_next);
            fb.add_phi_incoming(ex_phi_id, guard_ok, z1);
            fb.add_phi_incoming(ex_phi_id, ok2, ovf);
            fb.add_phi_incoming(acc_phi_id, guard_ok, c0);
            fb.add_phi_incoming(acc_phi_id, ok2, acc_next);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).expect("initial IR valid");

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(RangeInclusiveOptPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).expect("optimized IR valid");

        let f = m.functions.iter().find(|f| f.id == fid).unwrap();
        let has_add_ovf = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::AddOverflow);
        assert!(!has_add_ovf, "AddOverflow(j, 1) must fold to plain Add");

        // Only 1 branch to `panic_bb` should remain (the entry `fits_isize` guard); both
        // in-loop bounds checks (`j < m + 1` and `j - 1 < m`) must be folded away!
        let icmps = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
            .count();
        assert_eq!(
            icmps, 2,
            "only entry isize guard + loop `j <= m` check should remain; both in-loop BCE checks folded"
        );
    }

    #[test]
    fn eliminates_dominated_sibling_offset_bounds_checks_and_if_converts_three_phi_triangle() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_fn = mb.declare_extern(
            "core::panicking::panic_bounds_check",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "crows_and_gyrase",
            vec![TypeId::I32, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let check4 = fb.create_block();
            let check5 = fb.create_block();
            let then_peak = fb.create_block();
            let merge_peak = fb.create_block();
            let exit = fb.create_block();
            let panic_bb = fb.create_block();

            fb.switch_to_block(entry);
            let (n32, len) = (fb.param(0), fb.param(1));
            let c0_32 = fb.const_int(TypeId::I32, 0);
            let c1_32 = fb.const_int(TypeId::I32, 1);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c5 = fb.const_int(TypeId::I64, 5);
            let c7 = fb.const_int(TypeId::I64, 7);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_id, j) = fb.phi(TypeId::I32, &[]);
            let (p0_id, p0) = fb.phi(TypeId::I64, &[]);
            let (p1_id, p1) = fb.phi(TypeId::I64, &[]);
            let (p2_id, p2) = fb.phi(TypeId::I64, &[]);
            let j64 = fb.cast(Opcode::ZExt, j, TypeId::I64);
            let s = fb.binop(Opcode::Shl, InstFlags::NONE, j64, c3);
            let s7 = fb.binop(Opcode::Add, InstFlags::NONE, s, c7);
            let ok7 = fb.icmp(ICmpPred::Ult, s7, len);
            fb.branch(ok7, check4, panic_bb);

            fb.switch_to_block(check4);
            let s4 = fb.binop(Opcode::Add, InstFlags::NONE, s, c4);
            let ok4 = fb.icmp(ICmpPred::Ult, s4, len);
            fb.branch(ok4, check5, panic_bb);

            fb.switch_to_block(check5);
            let s5 = fb.binop(Opcode::Add, InstFlags::NONE, s, c5);
            let ok5 = fb.icmp(ICmpPred::Ult, s5, len);
            let gt = fb.icmp(ICmpPred::Ugt, s5, p0);
            let comb = fb.binop(Opcode::And, InstFlags::NONE, ok5, gt);
            fb.branch(comb, then_peak, merge_peak);

            fb.switch_to_block(then_peak);
            fb.jump(merge_peak);

            fb.switch_to_block(merge_peak);
            let (_, np0) = fb.phi(TypeId::I64, &[(then_peak, s5), (check5, p0)]);
            let (_, np1) = fb.phi(TypeId::I64, &[(then_peak, s4), (check5, p1)]);
            let (_, np2) = fb.phi(TypeId::I64, &[(then_peak, j64), (check5, p2)]);
            let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j, c1_32);
            let more = fb.icmp(ICmpPred::Ult, j_next, n32);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            let r1 = fb.binop(Opcode::Add, InstFlags::NONE, np0, np1);
            let r2 = fb.binop(Opcode::Add, InstFlags::NONE, r1, np2);
            fb.ret(&[r2]);

            fb.switch_to_block(panic_bb);
            fb.call(panic_fn, &[c0, len], TypeId::VOID, None, None);
            fb.unreachable();

            fb.add_phi_incoming(j_id, entry, c0_32);
            fb.add_phi_incoming(j_id, merge_peak, j_next);
            fb.add_phi_incoming(p0_id, entry, c0);
            fb.add_phi_incoming(p0_id, merge_peak, np0);
            fb.add_phi_incoming(p1_id, entry, c0);
            fb.add_phi_incoming(p1_id, merge_peak, np1);
            fb.add_phi_incoming(p2_id, entry, c0);
            fb.add_phi_incoming(p2_id, merge_peak, np2);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).expect("initial IR valid");

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(RangeInclusiveOptPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).expect("optimized IR valid");

        let f = m.functions.iter().find(|f| f.id == fid).unwrap();
        let selects = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Select)
            .count();
        assert_eq!(selects, 3, "3-Phi empty-arm triangle must become 3 Selects");
        let icmps = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
            .count();
        assert_eq!(
            icmps, 3,
            "s+4 < len and s+5 < len must fold away under dominating s+7 < len (leaving ok7, gt, more)"
        );
    }

    #[test]
    fn eliminates_aligned_stride_sibling_bounds_checks() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_fn = mb.declare_extern(
            "panic_bounds",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "stride4",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let tbl = fb.param(0);
            let n = fb.param(1);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let latch = fb.create_block();
            let done = fb.create_block();
            let panic_bb = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c384 = fb.const_int(TypeId::I64, 384);
            let c383 = fb.const_int(TypeId::I64, 383);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (k_id, k) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, k, c3);
            let p = fb.ptr_offset(tbl, off);
            let idx = fb.load(p, TypeId::I64, 8);
            let base = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c2);
            let ok0 = fb.icmp(ICmpPred::Ult, base, c384);
            fb.branch(ok0, b1, panic_bb);
            fb.switch_to_block(b1);
            let i1 = fb.add(base, c1);
            let ok1 = fb.icmp(ICmpPred::Ult, i1, c384);
            fb.branch(ok1, b2, panic_bb);
            fb.switch_to_block(b2);
            let i3 = fb.add(base, c3);
            let ok3 = fb.icmp(ICmpPred::Ult, i3, c384);
            fb.branch(ok3, b3, panic_bb);
            fb.switch_to_block(b3);
            let ok_unaligned = fb.icmp(ICmpPred::Ult, i3, c383);
            fb.branch(ok_unaligned, latch, panic_bb);
            fb.switch_to_block(latch);
            let acc2 = fb.add(acc, i3);
            let k2 = fb.add(k, c1);
            fb.add_phi_incoming(k_id, latch, k2);
            fb.add_phi_incoming(acc_id, latch, acc2);
            let more = fb.icmp(ICmpPred::Slt, k2, n);
            fb.branch(more, hdr, done);
            fb.switch_to_block(done);
            fb.ret(&[acc2]);
            fb.switch_to_block(panic_bb);
            fb.call(panic_fn, &[base, c384], TypeId::VOID, None, None);
            fb.unreachable();
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(RangeInclusiveOptPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.functions.iter().find(|f| f.id == fid).unwrap();
        let icmps = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
            .count();
        assert_eq!(
            icmps, 3,
            "base+1 < 384 and base+3 < 384 must fold away, leaving ok0, ok_unaligned, and loop exit cmp"
        );
    }
}
