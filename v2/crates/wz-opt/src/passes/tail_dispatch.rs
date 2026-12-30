//! Entry-switch fast tail-call dispatcher splitting (`FastTailDispatchPass`).
//!
//! When a large, call-heavy function (`>= 120` non-cold instructions, which saves
//! many callee-saved registers in its prologue) begins with an entry `Switch`
//! whose scrutinee is computed purely from incoming parameters and `<= 2`
//! non-volatile loads, and one case targets a tiny (`<= 6` instructions, zero
//! stack slots) direct `TailCall` arm (for example `serde_json::Value::serialize`
//! dispatching `Value::Number` to `Number::serialize`), this pass splits the
//! heavy body into an internal `no_inline` helper `"{name}.__wz_slow_body"` and
//! rewrites the entry function into a frameless 2-way leaf dispatcher:
//!
//! ```text
//! if tag == FAST_CASE { tailcall FastCallee(...) }
//! else                { tailcall SlowBody(params...) }
//! ```
//!
//! All callers (including recursive calls inside `SlowBody`) then execute zero
//! frame setup and zero callee-saved spills/reloads on the fast tail-call arm.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode,
    ParamKind, ValueFlags, ValueId, Visibility, verify_function,
};

use crate::analysis::CfgInfo;
use crate::pipeline::{
    AnalysisCache, FunctionAnalysisCache, FunctionPass, ModulePass, OptPipelineConfig,
    PreservedAnalyses,
};
use wz_runtime::ContentCache;
use wz_target::CallingConv;

#[path = "tail_dispatch_leaf.rs"]
mod leaf_extract;

use super::util::for_each_inst_value_use;

const MIN_HEAVY_NON_COLD_INSTS: usize = 120;
const MIN_REMAINING_SLOW_INSTS: usize = 80;
const MIN_OUTLINED_ARM_INSTS: usize = 10;
const MAX_OUTLINED_COMPACT_REC_INSTS: usize = 160;
const MAX_FAST_ARM_INSTS: usize = 6;
const MAX_LEAF_ARM_INSTS: usize = 20;
pub(super) const MAX_DISPATCH_PARAMS: usize = 6;
const MAX_FAST_ARMS: usize = 4;

#[derive(Copy, Clone, Debug, Default)]
pub struct FastTailDispatchPass;

impl ModulePass for FastTailDispatchPass {
    fn name(&self) -> &'static str {
        "fast-tail-dispatch"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg.level.is_optimized() || cfg.level.optimize_for_size() {
            return Ok(PreservedAnalyses::ALL);
        }

        enum DispatchPlan {
            Switch(FastTailPlan),
            GuardedLeaf(leaf_extract::GuardedLeafPlan),
        }

        let candidates: Vec<_> = module
            .functions
            .iter()
            .filter_map(|func| {
                find_fast_tail_dispatch_plan(func)
                    .map(|plan| (func.id, DispatchPlan::Switch(plan)))
                    .or_else(|| {
                        leaf_extract::find_guarded_leaf_extract_plan(module, func)
                            .map(|plan| (func.id, DispatchPlan::GuardedLeaf(plan)))
                    })
            })
            .collect();

        if candidates.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut used_names: FxHashSet<String> = module
            .functions
            .iter()
            .map(|f| f.name.clone())
            .collect();

        let mut mutated: Vec<wz_ir::FuncId> = Vec::new();
        for (fid, plan) in candidates {
            let did = match plan {
                DispatchPlan::Switch(p) => {
                    apply_fast_tail_dispatch(module, fid, &p, cfg, &mut used_names)
                }
                DispatchPlan::GuardedLeaf(p) => {
                    leaf_extract::apply_guarded_leaf_extract(module, fid, &p, cfg, &mut used_names)
                }
            };
            if did {
                mutated.push(fid);
            }
        }

        if !mutated.is_empty() {
            for fid in mutated {
                analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
            }
            Ok(PreservedAnalyses::FUNC_CACHES_MANAGED)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum ArmRetVal {
    Val(ValueId),
    ConstInt(wz_ir::TypeId, u128),
    ConstZero(wz_ir::TypeId),
}

#[derive(Clone, Debug)]
enum FastArmKind {
    /// Tiny pure direct `TailCall` arm (`<= 6` insts); case can be deleted from `slow_fn`.
    TailCall { bb: BlockId },
    /// 1-block pure call-free leaf `Return` arm (directly or via a shared pure `Phi + Return` merge).
    LeafSingle {
        bb: BlockId,
        from_default: bool,
        ret_vals: Vec<ArmRetVal>,
    },
    /// 2-block pure read-only guard `entry_bb` -> `(fast_ret_bb, cold_fallback)` where
    /// `cold_fallback` redirects to `TailCall(slow_fn)` (case retained in `slow_fn`).
    /// `fast_ret_bb` may also be joined by `cold_fallback` (e.g. `Vec::reserve` diamond);
    /// `fast_ret_phis` records `(phi_result, incoming_from_entry_bb)` for its leading Phis.
    LeafGuarded {
        entry_bb: BlockId,
        fast_ret_bb: BlockId,
        cold_on_true: bool,
        fast_ret_phis: Vec<(ValueId, ValueId)>,
        ret_vals: Vec<ArmRetVal>,
    },
    /// Self-contained non-recursive heavy arm (e.g. `Value::String`, `Value::Bool`)
    /// outlined into its own internal `no_inline` sibling `"{name}.__wz_arm_{case_key}"`
    /// and reached via a direct `TailCall` from the frameless dispatcher so it avoids the
    /// recursive slow body's CSR saves and second tag reload.
    Outlined { bb: BlockId },
}

struct FastArm {
    case_key: u128,
    kind: FastArmKind,
}

struct FastTailPlan {
    tag_val: ValueId,
    tag_ty: wz_ir::TypeId,
    arms: Vec<FastArm>,
    bb0_slice: Vec<InstId>,
}

fn find_fast_tail_dispatch_plan(func: &Function) -> Option<FastTailPlan> {
    if func.meta.cold
        || func.meta.calling_conv == CallingConv::Naked
        || func.meta.personality.is_some()
        || func.sig.variadic
        || func.sig.params.len() > MAX_DISPATCH_PARAMS
        || func.blocks.len() < 4
        || func.name.contains(".__wz_slow_body")
        || func.name.contains(".__wz_cold_")
    {
        return None;
    }
    if !func
        .sig
        .param_attrs
        .iter()
        .all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
    {
        return None;
    }

    let bb0 = BlockId::new(0);
    let bb0_last = func.blocks[0].last_inst;
    if bb0_last.is_invalid() || func.insts[bb0_last.index()].op != Opcode::Switch {
        return None;
    }
    let sw_term = func.insts[bb0_last.index()];
    let sw_ops = func.inst_raw_operands(&sw_term);
    if sw_ops.len() < 2 {
        return None;
    }
    let tag_val = ValueId::new(sw_ops[0]);
    let default_bb = BlockId::new(sw_ops[1]);
    let tag_ty = func.value_type(tag_val)?;
    if tag_ty.int_bits().is_none_or(|w| w == 0 || w > 64) {
        return None;
    }
    let sw_data = func.aux_switches.get(sw_term.aux as usize)?;
    if sw_data.cases.len() < 3 {
        return None;
    }
    // Cheap O(cases) pre-check: require at least one tiny pure TailCall case target
    // before scanning the full function body or computing CfgInfo.
    if !sw_data
        .cases
        .iter()
        .any(|&(_, tgt)| tgt != default_bb && tgt != bb0 && is_tiny_pure_tailcall_arm(func, tgt, func.id))
    {
        return None;
    }

    // Require heavy function body (>= 120 non-cold insts and >= 2 non-cold calls, no EH pads).
    let mut non_cold_insts = 0usize;
    let mut non_cold_calls = 0usize;
    let mut is_self_recursive = false;
    for bi in 0..func.blocks.len() {
        let is_cold = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let op = inst.op;
            if op.is_eh_pad() || matches!(op, Opcode::Invoke | Opcode::Resume | Opcode::CatchSwitch)
            {
                return None;
            }
            if matches!(op, Opcode::Call | Opcode::TailCall)
                && func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_some_and(|cd| cd.target == CallTarget::Direct(func.id))
            {
                is_self_recursive = true;
            }
            if !is_cold {
                non_cold_insts += 1;
                if matches!(op, Opcode::Call | Opcode::IndirectCall) {
                    non_cold_calls += 1;
                }
            }
        }
    }
    if non_cold_insts < MIN_HEAVY_NON_COLD_INSTS || non_cold_calls < 2 {
        return None;
    }

    let cfg = CfgInfo::compute(func);

    // Find up to `MAX_FAST_ARMS` single-predecessor fast arms: at least one tiny pure
    // `TailCall` arm plus any additional tiny `TailCall`, 1-2-block call-free leaf `Return`
    // arms (including `default_bb` for key `0` when `0` is not in `sw_data.cases`, e.g.
    // `Value::Null`), or self-contained non-recursive heavy arms (`Value::String`, `Value::Bool`)
    // in a self-recursive dispatcher.
    let mut arms: Vec<FastArm> = Vec::new();
    let mut has_tailcall_arm = false;
    let mut has_key_zero = false;
    let mut other_targets: FxHashSet<BlockId> = FxHashSet::default();
    other_targets.insert(default_bb);
    for &(_, tgt) in &sw_data.cases {
        if tgt != bb0 {
            other_targets.insert(tgt);
        }
    }
    let mut outlined_insts = 0usize;
    for &(k, tgt) in &sw_data.cases {
        if k == 0 {
            has_key_zero = true;
        }
        if tgt == default_bb || tgt == bb0 {
            continue;
        }
        if arms.len() >= MAX_FAST_ARMS || cfg.preds(tgt) != [bb0] {
            continue;
        }
        if is_tiny_pure_tailcall_arm(func, tgt, func.id) {
            has_tailcall_arm = true;
            arms.push(FastArm {
                case_key: k,
                kind: FastArmKind::TailCall { bb: tgt },
            });
        } else if let Some(kind) = classify_fast_leaf_arm(func, tgt, false) {
            arms.push(FastArm { case_key: k, kind });
        } else if is_self_recursive
            && let Some(arm_insts) =
                classify_outlinable_non_recursive_arm(func, &cfg, tgt, bb0, &other_targets)
            && non_cold_insts.saturating_sub(outlined_insts + arm_insts) >= MIN_REMAINING_SLOW_INSTS
        {
            outlined_insts += arm_insts;
            arms.push(FastArm {
                case_key: k,
                kind: FastArmKind::Outlined { bb: tgt },
            });
        }
    }
    if has_tailcall_arm
        && !has_key_zero
        && arms.len() < MAX_FAST_ARMS
        && default_bb != bb0
        && cfg.preds(default_bb) == [bb0]
        && let Some(kind) = classify_fast_leaf_arm(func, default_bb, true)
    {
        arms.push(FastArm { case_key: 0, kind });
    }
    if !has_tailcall_arm || other_targets.len() < 3 {
        return None;
    }

    // Collect the backward slice inside `bb0` required by `tag_val` and values
    // used in any selected fast arm that are defined outside that arm.
    let mut needed: FxHashSet<ValueId> = FxHashSet::default();
    needed.insert(tag_val);
    for arm in &arms {
        let (arm_bbs, fast_ret_phis, ret_vals): (Vec<BlockId>, &[(ValueId, ValueId)], &[ArmRetVal]) = match &arm.kind {
            FastArmKind::TailCall { bb } => (vec![*bb], &[], &[]),
            FastArmKind::LeafSingle { bb, ret_vals, .. } => (vec![*bb], &[], ret_vals),
            FastArmKind::LeafGuarded {
                entry_bb,
                fast_ret_bb,
                fast_ret_phis,
                ret_vals,
                ..
            } => (vec![*entry_bb, *fast_ret_bb], fast_ret_phis, ret_vals),
            FastArmKind::Outlined { .. } => continue,
        };
        let mut arm_defs: FxHashSet<ValueId> = FxHashSet::default();
        for &b in &arm_bbs {
            for iid in func.block_insts(b) {
                let res = func.insts[iid.index()].result;
                if res.is_valid() {
                    arm_defs.insert(res);
                }
            }
        }
        for &b in &arm_bbs {
            let last = func.blocks[b.index()].last_inst;
            for iid in func.block_insts(b) {
                let inst = func.insts[iid.index()];
                // Skip `Phi` in multi-pred `fast_ret_bb` (resolved via `fast_ret_phis`) and
                // `Jump(shared_ret_bb)` (resolved via `ret_vals`).
                if inst.op == Opcode::Phi
                    || (iid == last && !ret_vals.is_empty() && inst.op == Opcode::Jump)
                {
                    continue;
                }
                for_each_inst_value_use(func, &inst, |u| {
                    if !arm_defs.contains(&u) {
                        needed.insert(u);
                    }
                });
            }
        }
        for &(_, inc) in fast_ret_phis {
            if !arm_defs.contains(&inc) {
                needed.insert(inc);
            }
        }
        for rv in ret_vals {
            if let ArmRetVal::Val(v) = *rv
                && !arm_defs.contains(&v)
            {
                needed.insert(v);
            }
        }
    }

    let bb0_insts: Vec<InstId> = func
        .block_insts(bb0)
        .take_while(|&iid| iid != bb0_last)
        .collect();
    let mut slice_set: FxHashSet<InstId> = FxHashSet::default();
    let mut load_count = 0usize;
    for &iid in bb0_insts.iter().rev() {
        let inst = func.insts[iid.index()];
        if !inst.result.is_valid() || !needed.contains(&inst.result) {
            continue;
        }
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) || load_count >= 2 {
                    return None;
                }
                load_count += 1;
            }
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Add
            | Opcode::Sub
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr => {}
            _ => return None,
        }
        slice_set.insert(iid);
        for_each_inst_value_use(func, &inst, |u| {
            needed.insert(u);
        });
    }

    // Every remaining needed value must be a function parameter or defined in `slice_set`.
    let param_set: FxHashSet<ValueId> = func.params.iter().copied().collect();
    let mut slice_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &iid in &bb0_insts {
        if slice_set.contains(&iid) && func.insts[iid.index()].result.is_valid() {
            slice_defs.insert(func.insts[iid.index()].result);
        }
    }
    for &v in &needed {
        if !param_set.contains(&v) && !slice_defs.contains(&v) {
            return None;
        }
    }

    let bb0_slice: Vec<InstId> = bb0_insts
        .into_iter()
        .filter(|iid| slice_set.contains(iid))
        .collect();

    Some(FastTailPlan {
        tag_val,
        tag_ty,
        arms,
        bb0_slice,
    })
}

pub(super) fn is_leaf_op_allowed(inst: &Inst, allow_store: bool) -> bool {
    match inst.op {
        Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::Store => allow_store && !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::PtrOffset
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::Bitcast
        | Opcode::VecSplat
        | Opcode::VecInsertLane
        | Opcode::VecExtractLane
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::Select => true,
        _ => false,
    }
}

pub(super) fn is_slow_or_cold_block(func: &Function, bb: BlockId) -> bool {
    func.blocks[bb.index()].cold
        || func.block_insts(bb).any(|iid| {
            matches!(
                func.insts[iid.index()].op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::Invoke
                    | Opcode::Trap
                    | Opcode::Unreachable
                    | Opcode::Resume
            )
        })
}

/// Resolves the return operands of a leaf arm ending either directly in `Opcode::Return`
/// or via `Opcode::Jump(ret_bb)` into a pure `Phi`/`Const` + `Return` merge block.
pub(super) fn resolve_arm_return(func: &Function, pred_bb: BlockId, last: InstId) -> Option<Vec<ArmRetVal>> {
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Return => Some(
            func.inst_raw_operands(&term)
                .iter()
                .map(|&w| ArmRetVal::Val(ValueId::new(w)))
                .collect(),
        ),
        Opcode::Jump => {
            let ops = func.inst_raw_operands(&term);
            let ret_bb = BlockId::new(*ops.first()?);
            if ret_bb == pred_bb {
                return None;
            }
            let r_last = func.blocks[ret_bb.index()].last_inst;
            if r_last.is_invalid() || func.insts[r_last.index()].op != Opcode::Return {
                return None;
            }
            let mut phi_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut local_consts: FxHashMap<ValueId, ArmRetVal> = FxHashMap::default();
            let mut ret_bb_defs: FxHashSet<ValueId> = FxHashSet::default();
            for iid in func.block_insts(ret_bb) {
                if iid == r_last {
                    break;
                }
                let inst = func.insts[iid.index()];
                if inst.result.is_valid() {
                    ret_bb_defs.insert(inst.result);
                }
                match inst.op {
                    Opcode::Phi => {
                        let inc = func
                            .inst_raw_operands(&inst)
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .find_map(|p| (BlockId::new(p[0]) == pred_bb).then(|| ValueId::new(p[1])))?;
                        phi_map.insert(inst.result, inc);
                    }
                    Opcode::ConstInt => {
                        let ty = func.value_type(inst.result)?;
                        if let wz_ir::ConstData::Int(bits) = func.aux_consts[inst.ops_start as usize] {
                            local_consts.insert(inst.result, ArmRetVal::ConstInt(ty, bits));
                        } else {
                            return None;
                        }
                    }
                    Opcode::ConstZero => {
                        let ty = func.value_type(inst.result)?;
                        local_consts.insert(inst.result, ArmRetVal::ConstZero(ty));
                    }
                    Opcode::LifetimeEnd => {}
                    _ => return None,
                }
            }
            let mut out = Vec::new();
            for &w in func.inst_raw_operands(&func.insts[r_last.index()]) {
                let v = ValueId::new(w);
                if let Some(&inc) = phi_map.get(&v) {
                    out.push(ArmRetVal::Val(inc));
                } else if let Some(c) = local_consts.get(&v) {
                    out.push(c.clone());
                } else if !ret_bb_defs.contains(&v) {
                    out.push(ArmRetVal::Val(v));
                } else {
                    return None;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn classify_fast_leaf_arm(
    func: &Function,
    bb: BlockId,
    from_default: bool,
) -> Option<FastArmKind> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Return | Opcode::Jump => {
            let ret_vals = resolve_arm_return(func, bb, last)?;
            let mut count = 0usize;
            for iid in func.block_insts(bb) {
                count += 1;
                if count > MAX_LEAF_ARM_INSTS {
                    return None;
                }
                if iid == last {
                    break;
                }
                if !is_leaf_op_allowed(&func.insts[iid.index()], true) {
                    return None;
                }
            }
            Some(FastArmKind::LeafSingle {
                bb,
                from_default,
                ret_vals,
            })
        }
        Opcode::Branch => {
            let ops = func.inst_raw_operands(&term);
            if ops.len() < 3 {
                return None;
            }
            let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
            if t_bb == f_bb || t_bb == bb || f_bb == bb {
                return None;
            }
            let t_slow = is_slow_or_cold_block(func, t_bb);
            let f_slow = is_slow_or_cold_block(func, f_bb);
            let (fast_ret_bb, cold_on_true) = if t_slow && !f_slow {
                (f_bb, true)
            } else if f_slow && !t_slow {
                (t_bb, false)
            } else {
                return None;
            };
            // Entry guard block must have ZERO stores (100% pure before branching to cold fallback).
            let mut count = 0usize;
            for iid in func.block_insts(bb) {
                count += 1;
                if count > MAX_LEAF_ARM_INSTS {
                    return None;
                }
                if iid == last {
                    break;
                }
                if !is_leaf_op_allowed(&func.insts[iid.index()], false) {
                    return None;
                }
            }
            let r_last = func.blocks[fast_ret_bb.index()].last_inst;
            if r_last.is_invalid() {
                return None;
            }
            let ret_vals = resolve_arm_return(func, fast_ret_bb, r_last)?;
            let mut fast_ret_phis: Vec<(ValueId, ValueId)> = Vec::new();
            let mut r_count = 0usize;
            for iid in func.block_insts(fast_ret_bb) {
                r_count += 1;
                if r_count > MAX_LEAF_ARM_INSTS {
                    return None;
                }
                if iid == r_last {
                    break;
                }
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let inc = func
                        .inst_raw_operands(&inst)
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .find_map(|p| (BlockId::new(p[0]) == bb).then(|| ValueId::new(p[1])))?;
                    fast_ret_phis.push((inst.result, inc));
                } else if !is_leaf_op_allowed(&inst, true) {
                    return None;
                }
            }
            Some(FastArmKind::LeafGuarded {
                entry_bb: bb,
                fast_ret_bb,
                cold_on_true,
                fast_ret_phis,
                ret_vals,
            })
        }
        _ => None,
    }
}

fn is_tiny_pure_tailcall_arm(func: &Function, bb: BlockId, self_fid: wz_ir::FuncId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::TailCall {
        return false;
    }
    let Some(cd) = func.aux_calls.get(term.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    if callee == self_fid {
        return false;
    }
    let mut count = 0usize;
    for iid in func.block_insts(bb) {
        count += 1;
        if count > MAX_FAST_ARM_INSTS {
            return false;
        }
        if iid == last {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Add
                | Opcode::Sub
        ) {
            return false;
        }
    }
    true
}

fn classify_outlinable_non_recursive_arm(
    func: &Function,
    cfg: &CfgInfo,
    tgt: BlockId,
    bb0: BlockId,
    all_targets: &FxHashSet<BlockId>,
) -> Option<usize> {
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut work = vec![tgt];
    visited.insert(tgt);
    let mut non_cold_insts = 0usize;
    let mut self_rec_calls = 0usize;
    let mut has_loop = false;
    while let Some(bb) = work.pop() {
        let is_cold = func.blocks[bb.index()].cold;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            // Skip arms with dynamic `Memcpy`/`Memmove` (which force full CallClobberSet
            // CSR saves anyway, erasing the outlining benefit while adding a wrapper branch).
            if matches!(inst.op, Opcode::Memcpy | Opcode::Memmove) {
                return None;
            }
            if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
                && func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_some_and(|cd| cd.target == CallTarget::Direct(func.id))
            {
                self_rec_calls += 1;
                if self_rec_calls > 1 {
                    return None;
                }
            }
            if !is_cold {
                non_cold_insts += 1;
            }
        }
        for &succ in cfg.succs(bb) {
            if succ == bb0 || (succ != tgt && all_targets.contains(&succ)) {
                return None;
            }
            if visited.insert(succ) {
                work.push(succ);
            } else if cfg.preds(succ).len() >= 2 {
                let first = func.blocks[succ.index()].first_inst;
                let last = func.blocks[succ.index()].last_inst;
                if first.is_valid()
                    && func.insts[first.index()].op == Opcode::Phi
                    && last.is_valid()
                    && func.insts[last.index()].op != Opcode::Return
                {
                    has_loop = true;
                }
            }
        }
    }
    // Allow either:
    // - A non-recursive, loop-free, memcpy-free arm (`>= 10` non-cold insts), or
    // - A compact single-recursive-call container arm (`10..=95` non-cold insts, zero
    //   `Memcpy`, e.g. `Value::Array`) so it avoids inheriting the heavy sibling arm's
    //   (`Value::Object`) 12-CSR frame and loop-entry parameter spills.
    if non_cold_insts < MIN_OUTLINED_ARM_INSTS {
        return None;
    }
    if (self_rec_calls > 0 || has_loop) && non_cold_insts > MAX_OUTLINED_COMPACT_REC_INSTS {
        return None;
    }
    Some(non_cold_insts)
}

fn cleanup_outlined_func(func: &mut Function, cfg: &OptPipelineConfig) {
    func.recompute_cfg();
    let mut fcache = FunctionAnalysisCache::new();
    let _ = super::CfgSimplifyPass.run(func, None, cfg, &mut fcache);
    fcache.invalidate(PreservedAnalyses::NONE);
    let _ = super::DseAdcePass.run(func, None, cfg, &mut fcache);
    func.recompute_cfg();
}

fn apply_fast_tail_dispatch(
    module: &mut Module,
    fid: wz_ir::FuncId,
    plan: &FastTailPlan,
    cfg: &OptPipelineConfig,
    used_names: &mut FxHashSet<String>,
) -> bool {
    let orig = module.defined_func(fid).unwrap().clone();
    let mut slow_name = format!("{}.__wz_slow_body", orig.name);
    let mut idx = 0u32;
    while !used_names.insert(slow_name.clone()) {
        idx += 1;
        slow_name = format!("{}.__wz_slow_body_{idx}", orig.name);
    }

    // 1. Build `slow_fid` as a clone of `orig` with `Internal` + `no_inline`.
    let mut slow_meta = orig.meta.clone();
    slow_meta.linkage = Linkage::Internal;
    slow_meta.visibility = Visibility::Default;
    slow_meta.no_inline = true;
    slow_meta.inline_hint = false;
    slow_meta.always_inline = false;
    slow_meta.address_significant = false;
    slow_meta.pin_identity = false;

    let slow_fid = module.define_function(slow_name.clone(), orig.sig.clone(), Some(slow_meta.clone()));
    let mut slow_fn = orig.clone();
    slow_fn.id = slow_fid;
    slow_fn.name = slow_name;
    slow_fn.meta = slow_meta.clone();
    // Remove unconditionally-peeled / outlined fast cases from `slow_fn`'s entry switch
    // (guarded leaf arms keep their case in `slow_fn` so cold fallback re-enters cleanly).
    let slow_last = slow_fn.blocks[0].last_inst;
    let sw_aux = slow_fn.insts[slow_last.index()].aux as usize;
    let mut has_outlined = false;
    slow_fn.aux_switches[sw_aux].cases.retain(|&(k, _)| {
        let remove = plan.arms.iter().any(|arm| {
            arm.case_key == k
                && matches!(
                    arm.kind,
                    FastArmKind::TailCall { .. }
                        | FastArmKind::Outlined { .. }
                        | FastArmKind::LeafSingle {
                            from_default: false,
                            ..
                        }
                )
        });
        if remove
            && plan
                .arms
                .iter()
                .any(|a| a.case_key == k && matches!(a.kind, FastArmKind::Outlined { .. }))
        {
            has_outlined = true;
        }
        !remove
    });
    if has_outlined {
        cleanup_outlined_func(&mut slow_fn, cfg);
    } else {
        slow_fn.recompute_cfg();
    }
    *module.defined_func_mut(slow_fid).unwrap() = slow_fn;

    // 1b. Outline each non-recursive heavy arm into its own sibling function `.__wz_arm_{k}`
    // by cloning `orig`, replacing `bb0`'s `Switch` with `Jump(arm_bb)`, and simplifying away
    // all unreachable arms.
    let mut outlined_fids: FxHashMap<u128, wz_ir::FuncId> = FxHashMap::default();
    for arm in &plan.arms {
        let FastArmKind::Outlined { bb } = arm.kind else {
            continue;
        };
        let mut arm_name = format!("{}.__wz_arm_{}", orig.name, arm.case_key);
        let mut aidx = 0u32;
        while !used_names.insert(arm_name.clone()) {
            aidx += 1;
            arm_name = format!("{}.__wz_arm_{}_{aidx}", orig.name, arm.case_key);
        }
        let arm_fid =
            module.define_function(arm_name.clone(), orig.sig.clone(), Some(slow_meta.clone()));
        let mut arm_fn = orig.clone();
        arm_fn.id = arm_fid;
        arm_fn.name = arm_name;
        arm_fn.meta = slow_meta.clone();
        let a_last = arm_fn.blocks[0].last_inst;
        let (j_os, j_ol) = arm_fn.push_operands(&[bb.raw()]);
        arm_fn.insts[a_last.index()] = Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_os,
            ops_len: j_ol,
            aux: 0,
        };
        cleanup_outlined_func(&mut arm_fn, cfg);
        *module.defined_func_mut(arm_fid).unwrap() = arm_fn;
        debug_assert!(
            verify_function(module, arm_fid).is_ok(),
            "fast-tail-dispatch produced invalid outlined arm {}: {:?}",
            arm_fid,
            verify_function(module, arm_fid)
        );
        outlined_fids.insert(arm.case_key, arm_fid);
    }

    // 2. Rebuild `orig` as a frameless leaf dispatcher.
    let mut disp = Function::new(fid, orig.name.clone(), orig.sig.clone(), orig.meta.clone());
    disp.param_deref = orig.param_deref.clone();
    for (p_idx, &old_p) in orig.params.iter().enumerate() {
        if let Some(old_meta) = orig.value_meta(old_p)
            && let Some(&new_p) = disp.params.get(p_idx)
        {
            disp.values[new_p.index()].flags = old_meta.flags;
        }
    }

    let d_bb0 = disp.create_block();
    let d_slow = disp.create_block();
    let mut arm_entry_bbs: Vec<(u128, BlockId)> = Vec::with_capacity(plan.arms.len());
    for arm in &plan.arms {
        arm_entry_bbs.push((arm.case_key, disp.create_block()));
    }

    let mut base_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&op, &np) in orig.params.iter().zip(disp.params.iter()) {
        base_vmap.insert(op, np);
    }
    for &iid in &plan.bb0_slice {
        clone_inst_into(&orig, &mut disp, d_bb0, iid, &mut base_vmap);
    }

    let mapped_tag = base_vmap[&plan.tag_val];
    if arm_entry_bbs.len() == 1 {
        let (key, d_fast) = arm_entry_bbs[0];
        let key_c = append_const_int(&mut disp, d_bb0, plan.tag_ty, key);
        let cmp_iid_est = disp.insts.len() as u32;
        let cmp_v = disp.alloc_value(cmp_iid_est, wz_ir::TypeId::I1, ValueFlags::NONE);
        let (c_os, c_ol) = disp.push_operands(&[mapped_tag.raw(), key_c.raw()]);
        let cmp_iid = disp.append_inst(
            d_bb0,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: cmp_v,
                ops_start: c_os,
                ops_len: c_ol,
                aux: wz_ir::ICmpPred::Eq as u16,
            },
        );
        disp.values[cmp_v.index()].def = cmp_iid.raw();
        let (b_os, b_ol) = disp.push_operands(&[cmp_v.raw(), d_fast.raw(), d_slow.raw()]);
        disp.append_inst(
            d_bb0,
            Inst {
                op: Opcode::Branch,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: b_os,
                ops_len: b_ol,
                aux: 0,
            },
        );
    } else {
        let sw_aux = disp.aux_switches.len() as u16;
        disp.aux_switches.push(wz_ir::SwitchData {
            cases: arm_entry_bbs.clone(),
        });
        let (s_os, s_ol) = disp.push_operands(&[mapped_tag.raw(), d_slow.raw()]);
        disp.append_inst(
            d_bb0,
            Inst {
                op: Opcode::Switch,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: s_os,
                ops_len: s_ol,
                aux: sw_aux,
            },
        );
    }

    // Clone each fast arm cleanly into its dispatcher block(s).
    for (arm, &(_, d_entry)) in plan.arms.iter().zip(&arm_entry_bbs) {
        let mut vmap = base_vmap.clone();
        match &arm.kind {
            FastArmKind::TailCall { bb } => {
                for iid in orig.block_insts(*bb) {
                    clone_inst_into(&orig, &mut disp, d_entry, iid, &mut vmap);
                }
            }
            FastArmKind::LeafSingle { bb, ret_vals, .. } => {
                let last = orig.blocks[bb.index()].last_inst;
                for iid in orig.block_insts(*bb) {
                    if iid == last {
                        emit_resolved_return(&mut disp, d_entry, ret_vals, &vmap);
                    } else {
                        clone_inst_into(&orig, &mut disp, d_entry, iid, &mut vmap);
                    }
                }
            }
            FastArmKind::LeafGuarded {
                entry_bb,
                fast_ret_bb,
                cold_on_true,
                fast_ret_phis,
                ret_vals,
            } => {
                let d_fast_ret = disp.create_block();
                let last = orig.blocks[entry_bb.index()].last_inst;
                for iid in orig.block_insts(*entry_bb) {
                    if iid == last {
                        let cond_orig = ValueId::new(orig.inst_raw_operands(&orig.insts[iid.index()])[0]);
                        let cond_new = vmap[&cond_orig];
                        let (t_tgt, f_tgt) = if *cold_on_true {
                            (d_slow, d_fast_ret)
                        } else {
                            (d_fast_ret, d_slow)
                        };
                        let (b_os, b_ol) = disp.push_operands(&[cond_new.raw(), t_tgt.raw(), f_tgt.raw()]);
                        disp.append_inst(
                            d_entry,
                            Inst {
                                op: Opcode::Branch,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: b_os,
                                ops_len: b_ol,
                                aux: 0,
                            },
                        );
                        if *cold_on_true {
                            disp.set_branch_weight(d_entry, 1, 1000);
                        } else {
                            disp.set_branch_weight(d_entry, 1000, 1);
                        }
                    } else {
                        clone_inst_into(&orig, &mut disp, d_entry, iid, &mut vmap);
                    }
                }
                for &(phi_res, inc) in fast_ret_phis {
                    let mapped = vmap[&inc];
                    vmap.insert(phi_res, mapped);
                }
                let r_last = orig.blocks[fast_ret_bb.index()].last_inst;
                for iid in orig.block_insts(*fast_ret_bb) {
                    if orig.insts[iid.index()].op == Opcode::Phi {
                        continue;
                    }
                    if iid == r_last {
                        emit_resolved_return(&mut disp, d_fast_ret, ret_vals, &vmap);
                    } else {
                        clone_inst_into(&orig, &mut disp, d_fast_ret, iid, &mut vmap);
                    }
                }
            }
            FastArmKind::Outlined { .. } => {
                let arm_fid = outlined_fids[&arm.case_key];
                let arm_aux = disp.aux_calls.len() as u16;
                disp.aux_calls.push(CallData {
                    target: CallTarget::Direct(arm_fid),
                    fixed_arg_count: None,
                    funclet: None,
                });
                let param_raws: Vec<u32> = disp.params.iter().map(|v| v.raw()).collect();
                let (tc_os, tc_ol) = disp.push_operands(&param_raws);
                disp.append_inst(
                    d_entry,
                    Inst {
                        op: Opcode::TailCall,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: tc_os,
                        ops_len: tc_ol,
                        aux: arm_aux,
                    },
                );
            }
        }
    }

    // Emit `TailCall slow_fid(params...)` in `d_slow`.
    let slow_aux = disp.aux_calls.len() as u16;
    disp.aux_calls.push(CallData {
        target: CallTarget::Direct(slow_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let param_raws: Vec<u32> = disp.params.iter().map(|v| v.raw()).collect();
    let (tc_os, tc_ol) = disp.push_operands(&param_raws);
    disp.append_inst(
        d_slow,
        Inst {
            op: Opcode::TailCall,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: tc_os,
            ops_len: tc_ol,
            aux: slow_aux,
        },
    );

    disp.recompute_cfg();
    *module.defined_func_mut(fid).unwrap() = disp;

    debug_assert!(
        verify_function(module, fid).is_ok(),
        "fast-tail-dispatch produced invalid dispatcher {}: {:?}",
        fid,
        verify_function(module, fid)
    );
    debug_assert!(
        verify_function(module, slow_fid).is_ok(),
        "fast-tail-dispatch produced invalid slow body {}: {:?}",
        slow_fid,
        verify_function(module, slow_fid)
    );
    true
}

pub(super) fn emit_resolved_return(
    disp: &mut Function,
    bb: BlockId,
    ret_vals: &[ArmRetVal],
    vmap: &FxHashMap<ValueId, ValueId>,
) {
    let mut mapped = Vec::with_capacity(ret_vals.len());
    for rv in ret_vals {
        let v = match *rv {
            ArmRetVal::Val(ov) => vmap[&ov],
            ArmRetVal::ConstInt(ty, bits) => append_const_int(disp, bb, ty, bits),
            ArmRetVal::ConstZero(ty) => {
                let est = disp.insts.len() as u32;
                let v = disp.alloc_value(est, ty, ValueFlags::CONST);
                let iid = disp.append_inst(
                    bb,
                    Inst {
                        op: Opcode::ConstZero,
                        flags: InstFlags::NONE,
                        result: v,
                        ops_start: 0,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                disp.values[v.index()].def = iid.raw();
                v
            }
        };
        mapped.push(v.raw());
    }
    let (os, ol) = disp.push_operands(&mapped);
    disp.append_inst(
        bb,
        Inst {
            op: Opcode::Return,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: os,
            ops_len: ol,
            aux: 0,
        },
    );
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: wz_ir::TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(bits));
    let est = func.insts.len() as u32;
    let v = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: v,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[v.index()].def = iid.raw();
    v
}

pub(super) fn clone_inst_into(
    orig: &Function,
    dst: &mut Function,
    dst_bb: BlockId,
    iid: InstId,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) {
    let inst = orig.insts[iid.index()];
    let new_res = if inst.result.is_valid() {
        let om = orig.values[inst.result.index()];
        dst.alloc_value(0, om.ty, om.flags.without(ValueFlags::IS_PARAM))
    } else {
        ValueId::INVALID
    };
    let ops = orig.inst_raw_operands(&inst);
    let new_inst = match inst.op {
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
            let cidx = dst.aux_consts.len() as u32;
            dst.aux_consts
                .push(orig.aux_consts[inst.ops_start as usize]);
            Inst {
                op: inst.op,
                flags: inst.flags,
                result: new_res,
                ops_start: cidx,
                ops_len: 0,
                aux: inst.aux,
            }
        }
        Opcode::ConstZero => Inst {
            op: inst.op,
            flags: inst.flags,
            result: new_res,
            ops_start: 0,
            ops_len: 0,
            aux: inst.aux,
        },
        Opcode::Load => {
            let ptr = vmap[&ValueId::new(ops[0])];
            let align = ops.get(1).copied().unwrap_or(1);
            let (os, ol) = dst.push_operands(&[ptr.raw(), align]);
            Inst {
                op: Opcode::Load,
                flags: inst.flags,
                result: new_res,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
        Opcode::Store => {
            let ptr = vmap[&ValueId::new(ops[0])];
            let val = vmap[&ValueId::new(ops[1])];
            let align = ops.get(2).copied().unwrap_or(1);
            let (os, ol) = dst.push_operands(&[ptr.raw(), val.raw(), align]);
            Inst {
                op: Opcode::Store,
                flags: inst.flags,
                result: ValueId::INVALID,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
        Opcode::Memcpy | Opcode::Memset => {
            let dst_p = vmap[&ValueId::new(ops[0])];
            let src_or_val = vmap[&ValueId::new(ops[1])];
            let len = vmap[&ValueId::new(ops[2])];
            let align = ops.get(3).copied().unwrap_or(1);
            let (os, ol) = dst.push_operands(&[dst_p.raw(), src_or_val.raw(), len.raw(), align]);
            Inst {
                op: inst.op,
                flags: inst.flags,
                result: ValueId::INVALID,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
        Opcode::TailCall => {
            let cd = orig.aux_calls[inst.aux as usize].clone();
            let aux = dst.aux_calls.len() as u16;
            dst.aux_calls.push(cd);
            let mapped: Vec<u32> = ops.iter().map(|&w| vmap[&ValueId::new(w)].raw()).collect();
            let (os, ol) = dst.push_operands(&mapped);
            Inst {
                op: Opcode::TailCall,
                flags: inst.flags,
                result: ValueId::INVALID,
                ops_start: os,
                ops_len: ol,
                aux,
            }
        }
        _ => {
            let mapped: Vec<u32> = ops.iter().map(|&w| vmap[&ValueId::new(w)].raw()).collect();
            let (os, ol) = dst.push_operands(&mapped);
            Inst {
                op: inst.op,
                flags: inst.flags,
                result: new_res,
                ops_start: os,
                ops_len: ol,
                aux: inst.aux,
            }
        }
    };
    let actual_iid = dst.append_inst(dst_bb, new_inst);
    if new_res.is_valid() {
        dst.values[new_res.index()].def = actual_iid.raw();
        vmap.insert(inst.result, new_res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn splits_heavy_value_serialize_like_switch_into_frameless_tail_dispatcher() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig2 = wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        let fast_callee = mb.declare_extern("Number_serialize", sig2.clone());
        let slow_helper = mb.declare_extern("slow_write", sig2);
        let fid = mb.declare_function(
            "Value_serialize",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let val_p = fb.param(0);
            let ser_p = fb.param(1);
            let bb0 = fb.create_block();
            let bb_null = fb.create_block();
            let bb_num = fb.create_block();
            let bb_arr = fb.create_block();
            let bb_obj = fb.create_block();

            fb.switch_to_block(bb0);
            let tag = fb.load(val_p, TypeId::I8, 1);
            fb.switch(tag, bb_null, vec![(1, bb_arr), (2, bb_num), (3, bb_obj)]);

            fb.switch_to_block(bb_num);
            let c8 = fb.const_int(TypeId::I64, 8);
            let payload = fb.ptr_offset(val_p, c8);
            fb.tail_call(fast_callee, &[payload, ser_p], None);

            // Heavy slow arms (>= 120 non-cold insts + >= 2 calls).
            for (bb, n_insts) in [(bb_null, 45), (bb_arr, 45), (bb_obj, 45)] {
                fb.switch_to_block(bb);
                let mut acc = fb.const_int(TypeId::I64, 1);
                for k in 0..n_insts {
                    let c = fb.const_int(TypeId::I64, k as u128);
                    acc = fb.add(acc, c);
                }
                let p2 = fb.ptr_offset(val_p, acc);
                let r = fb.call(slow_helper, &[p2, ser_p], TypeId::PTR, None, None).unwrap();
                fb.ret(&[r]);
            }
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert_eq!(disp.blocks.len(), 3, "dispatcher must have exactly 3 blocks");
        let calls = (0..disp.blocks.len())
            .flat_map(|bi| disp.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| disp.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 0, "dispatcher must have zero non-tail calls");
    }

    #[test]
    fn peels_guarded_leaf_null_arm_alongside_number_tailcall_in_frameless_dispatcher() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig2 = wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let fast_num = mb.declare_extern("Number_serialize", sig2.clone());
        let slow_write = mb.declare_extern("slow_write", sig2);
        let fid = mb.declare_function(
            "Value_serialize_multi",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (val_p, ser_p) = (fb.param(0), fb.param(1));
            let bb0 = fb.create_block();
            let bb_null = fb.create_block();
            let bb_null_fast = fb.create_block();
            let bb_null_grow = fb.create_block();
            let bb_num = fb.create_block();
            let bb_arr = fb.create_block();
            let bb_obj = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let tag = fb.load(val_p, TypeId::I8, 1);
            fb.switch(tag, bb_null, vec![(1, bb_arr), (2, bb_num), (3, bb_obj)]);

            // Guarded leaf arm (`Value::Null`): pure load + capacity check -> `Vec::reserve`
            // diamond where grow block rejoins `bb_null_fast`, which jumps to shared Phi+Return.
            fb.switch_to_block(bb_null);
            let len = fb.load(ser_p, TypeId::I64, 8);
            let c4 = fb.const_int(TypeId::I64, 4);
            let need_grow = fb.icmp(wz_ir::ICmpPred::Ult, len, c4);
            fb.branch(need_grow, bb_null_grow, bb_null_fast);

            fb.switch_to_block(bb_null_grow);
            let gr_len = fb.call(slow_write, &[val_p, ser_p], TypeId::I64, None, None).unwrap();
            fb.jump(bb_null_fast);

            fb.switch_to_block(bb_null_fast);
            let (_, cur_len) = fb.phi(TypeId::I64, &[(bb_null, len), (bb_null_grow, gr_len)]);
            let n4 = fb.add(cur_len, c4);
            fb.store(ser_p, n4, 8);
            let z0 = fb.const_int(TypeId::I64, 0);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_num);
            let c8 = fb.const_int(TypeId::I64, 8);
            let payload = fb.ptr_offset(val_p, c8);
            fb.tail_call(fast_num, &[payload, ser_p], None);

            let mut ret_incomings = vec![(bb_null_fast, z0)];
            for (bb, n_insts) in [(bb_arr, 65), (bb_obj, 65)] {
                fb.switch_to_block(bb);
                let mut acc = fb.const_int(TypeId::I64, 1);
                for k in 0..n_insts {
                    let c = fb.const_int(TypeId::I64, k as u128);
                    acc = fb.add(acc, c);
                }
                let p2 = fb.ptr_offset(val_p, acc);
                let r = fb.call(slow_write, &[p2, ser_p], TypeId::I64, None, None).unwrap();
                ret_incomings.push((bb, r));
                fb.jump(bb_ret);
            }
            fb.switch_to_block(bb_ret);
            let (_, merged) = fb.phi(TypeId::I64, &ret_incomings);
            fb.ret(&[merged]);
            fb.finish();
        }
        let mut m = mb.finish();
        // Note: `bb_null_grow.cold` is intentionally left `false` to verify detection BEFORE
        // `MaterializeColdBlocksPass` runs.
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("multi-arm dispatcher IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert_eq!(
            disp.insts[disp.blocks[0].last_inst.index()].op,
            Opcode::Switch,
            "dispatcher must switch over both peeled arms (Null=0 and Number=2)"
        );
        let calls = (0..disp.blocks.len())
            .flat_map(|bi| disp.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| disp.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 0, "multi-arm dispatcher must remain 100% call-free frameless leaf");
    }

    #[test]
    fn outlines_self_contained_non_recursive_arm_from_recursive_dispatcher() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig2 = wz_ir::Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let fast_num = mb.declare_extern("Number_ser", sig2.clone());
        let str_helper = mb.declare_extern("str_write", sig2);
        let fid = mb.declare_function(
            "Value_ser_rec",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (val_p, acc) = (fb.param(0), fb.param(1));
            let bb0 = fb.create_block();
            let bb_null = fb.create_block();
            let bb_num = fb.create_block();
            let bb_str = fb.create_block();
            let bb_obj = fb.create_block();
            let bb_ret = fb.create_block();

            fb.switch_to_block(bb0);
            let tag = fb.load(val_p, TypeId::I8, 1);
            fb.switch(tag, bb_null, vec![(2, bb_num), (3, bb_str), (5, bb_obj)]);

            fb.switch_to_block(bb_null);
            let z0 = fb.const_int(TypeId::I64, 0);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_num);
            let c8 = fb.const_int(TypeId::I64, 8);
            let payload = fb.ptr_offset(val_p, c8);
            fb.tail_call(fast_num, &[payload, acc], None);

            // Non-recursive heavy String arm (>= 10 insts, calls `str_helper` only).
            fb.switch_to_block(bb_str);
            let mut sv = acc;
            for k in 1u128..=15 {
                let c = fb.const_int(TypeId::I64, k);
                sv = fb.add(sv, c);
            }
            let sr = fb.call(str_helper, &[val_p, sv], TypeId::I64, None, None).unwrap();
            fb.jump(bb_ret);

            // Heavy recursive Object arm (>= 90 insts, calls `fid` recursively).
            fb.switch_to_block(bb_obj);
            let mut ov = acc;
            for k in 1u128..=95 {
                let c = fb.const_int(TypeId::I64, k);
                ov = fb.add(ov, c);
            }
            let r1 = fb.call(fid, &[val_p, ov], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(fid, &[val_p, r1], TypeId::I64, None, None).unwrap();
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            let (_, out) = fb.phi(TypeId::I64, &[(bb_null, z0), (bb_str, sr), (bb_obj, r2)]);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("outlined non-recursive arm IR must verify");

        let arm_fn = m
            .functions
            .iter()
            .find(|f| f.name == "Value_ser_rec.__wz_arm_3")
            .expect("non-recursive String arm must be outlined to __wz_arm_3");
        assert!(arm_fn.meta.no_inline);
        // Dispatcher must remain 100% call-free and tail-call `__wz_arm_3`.
        let disp = m.defined_func(fid).unwrap();
        let has_arm_tail = (0..disp.blocks.len())
            .flat_map(|bi| disp.block_insts(BlockId::from_usize(bi)))
            .any(|iid| {
                let i = disp.insts[iid.index()];
                i.op == Opcode::TailCall
                    && disp.aux_calls[i.aux as usize].target == CallTarget::Direct(arm_fn.id)
            });
        assert!(has_arm_tail, "dispatcher must directly tail-call outlined __wz_arm_3");
    }
}
