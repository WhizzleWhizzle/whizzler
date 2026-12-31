//! Guarded leaf-return fast-path extraction for EH-bearing and heavy-frame functions.
//!
//! When a function with exception-handling pads (`personality` / `Invoke` / `LandingPad`) or
//! heavy frame pressure (`slots >= 32B` or `>= 60` insts with calls) begins with a 1..=3-branch
//! pure read-only guard chain whose non-cold path reaches a call-free, slot-free, EH-free leaf
//! return block (e.g. `HeaderMap::try_insert_entry` with cold `grow_one` / drop fallback),
//! clones the full original function into an internal `no_inline` `"{name}.__wz_slow_body"`
//! helper and rewrites the original entry into a frameless, EH-free leaf wrapper that
//! tail-calls the slow body on any guard failure.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, ConstData, Function, ICmpPred, Inst, InstFlags, InstId,
    Linkage, Module, Opcode, ParamKind, SwitchData, TypeId, ValueFlags, ValueId, Visibility,
    verify_function,
};
use wz_target::CallingConv;

use crate::analysis::CfgInfo;

use super::super::util::{const_int_of, for_each_inst_value_use};
use super::{
    ArmRetVal, MAX_DISPATCH_PARAMS, clone_inst_into, emit_resolved_return, is_leaf_op_allowed,
    is_slow_or_cold_block, resolve_arm_return,
};

const MAX_GUARDED_LEAF_STEPS: usize = 3;
const MAX_GUARDED_LEAF_INSTS: usize = 96;
const MAX_GUARDED_LEAF_RAW_INSTS: usize = 240;
const MAX_LEAF_DAG_BLOCKS: usize = 12;
const MAX_INLINE_DYN_MEMCPY_LEN: u128 = 32;
const MIN_GUARDED_SLOW_REMAINING: usize = 15;
const MIN_COLD_CALL_SLOW_REMAINING: usize = 2;

#[inline]
fn counts_toward_leaf_budget(op: Opcode) -> bool {
    !matches!(
        op,
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstVec | Opcode::PtrOffset
    )
}

pub(super) struct GuardStep {
    bb: BlockId,
    slow_on_true: bool,
}

pub(super) enum LeafBody {
    Single {
        leaf_bb: BlockId,
        ret_vals: Vec<ArmRetVal>,
    },
    Dag {
        leaf_rpo: Vec<BlockId>,
        dyn_memcpy: Option<(InstId, ValueId)>,
    },
}

pub(super) struct SwitchLeafArm { orig_target: BlockId, leaf_phis: Vec<(ValueId, ValueId)>, body: LeafBody }
pub(super) enum GuardedLeafPlan {
    Branch { guards: Vec<GuardStep>, leaf_entry: BlockId, leaf_phis: Vec<(ValueId, ValueId)>, body: LeafBody },
    Switch { scrut: ValueId, default_bb: BlockId, cases: Vec<(u128, BlockId)>, leaf_arms: Vec<SwitchLeafArm>, unreach_targets: Vec<BlockId> },
}

fn is_slow_or_cold_block_1hop(func: &Function, bb: BlockId) -> bool {
    if is_slow_or_cold_block(func, bb) {
        return true;
    }
    let last = func.blocks[bb.index()].last_inst;
    if last.is_valid() && func.insts[last.index()].op == Opcode::Jump {
        let ops = func.inst_raw_operands(&func.insts[last.index()]);
        if let Some(&tgt_raw) = ops.first() {
            let tgt = BlockId::new(tgt_raw);
            if tgt != bb {
                return is_slow_or_cold_block(func, tgt);
            }
        }
    }
    false
}

fn is_inline_leaf_memop(func: &Function, inst: &Inst) -> bool {
    if !matches!(inst.op, Opcode::Memcpy | Opcode::Memset)
        || inst.flags.contains(InstFlags::VOLATILE)
    {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    ops.len() >= 3 && const_int_of(func, ValueId::new(ops[2])).is_some_and(|(len, _)| len <= 64)
}

fn inst_uses_all_in(func: &Function, inst: &Inst, defs: &FxHashSet<ValueId>) -> bool {
    if matches!(inst.op, Opcode::Memcpy | Opcode::Memset) {
        let ops = func.inst_raw_operands(inst);
        return ops.len() >= 3 && ops[..3].iter().all(|&w| defs.contains(&ValueId::new(w)));
    }
    let mut ok = true;
    for_each_inst_value_use(func, inst, |u| {
        if !defs.contains(&u) {
            ok = false;
        }
    });
    ok
}

fn direct_callee_is_cold(module: &Module, func: &Function, inst: &Inst) -> bool {
    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
        return false;
    }
    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(callee_id) = cd.target else {
        return false;
    };
    module.defined_func(callee_id).is_some_and(|f| f.meta.cold)
}

pub(super) fn find_guarded_leaf_extract_plan(
    module: &Module,
    func: &Function,
) -> Option<GuardedLeafPlan> {
    if func.meta.cold
        || func.meta.no_inline
        || func.meta.always_inline
        || !matches!(
            func.sig.calling_conv,
            CallingConv::Rust | CallingConv::C | CallingConv::Fast
        )
        || func.sig.variadic
        || func.sig.params.len() > MAX_DISPATCH_PARAMS
        || func.blocks.len() < 3
        || func.name.contains(".__wz_slow_body")
        || func.name.contains(".__wz_cold_")
        || func.name.contains(".__wz_arm_")
        || func.name.contains("9drop_glue")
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
    if bb0_last.is_invalid() { return None; }
    let bb0_op = func.insts[bb0_last.index()].op;
    if !matches!(bb0_op, Opcode::Branch | Opcode::Switch) { return None; }

    let mut total_insts = 0usize;
    let mut has_calls = false;
    let mut has_cold_call_bb = false;
    let mut has_eh = func.meta.personality.is_some();
    for bi in 0..func.blocks.len() {
        let is_cold = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            total_insts += 1;
            if op.is_eh_pad() || matches!(op, Opcode::Invoke | Opcode::Resume | Opcode::CatchSwitch)
            {
                has_eh = true;
            }
            if matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke) {
                has_calls = true;
                if is_cold || direct_callee_is_cold(module, func, &func.insts[iid.index()]) {
                    has_cold_call_bb = true;
                }
            }
        }
    }
    if !has_calls {
        return None;
    }
    let total_slot_bytes: u32 = func.slots.iter().map(|s| s.size).sum();
    let min_plain = if bb0_op == Opcode::Switch { 24 } else { 60 };
    if !has_eh && total_slot_bytes < 32 && total_insts < min_plain && !(has_cold_call_bb && total_insts >= 14)
    {
        return None;
    }

    let cfg = CfgInfo::compute(func);
    if bb0_op == Opcode::Switch { return find_switch_leaf_extract_plan(func, &cfg, total_insts, has_cold_call_bb); }
    let mut defs: FxHashSet<ValueId> = func.params.iter().copied().collect();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut guards: Vec<GuardStep> = Vec::new();
    let mut fast_insts = 0usize;
    let mut raw_fast_insts = 0usize;
    let mut cur = bb0;
    let mut prev_bb = BlockId::INVALID;

    while guards.len() < MAX_GUARDED_LEAF_STEPS {
        if !visited.insert(cur) {
            return None;
        }
        if func.blocks[cur.index()].cold {
            return None;
        }
        let last = func.blocks[cur.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let term = func.insts[last.index()];
        if term.op != Opcode::Branch {
            visited.remove(&cur);
            break;
        }
        if prev_bb.is_valid() && cfg.preds(cur) != [prev_bb] {
            visited.remove(&cur);
            break;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 3 {
            return None;
        }
        let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        if t_bb == f_bb || t_bb == cur || f_bb == cur {
            if !guards.is_empty() {
                visited.remove(&cur);
                break;
            }
            return None;
        }
        let t_slow = is_slow_or_cold_block_1hop(func, t_bb);
        let f_slow = is_slow_or_cold_block_1hop(func, f_bb);
        let (next_fast, slow_on_true) = if t_slow && !f_slow {
            (f_bb, true)
        } else if f_slow && !t_slow {
            (t_bb, false)
        } else if !guards.is_empty() && !t_slow && !f_slow {
            visited.remove(&cur);
            break;
        } else {
            return None;
        };

        let mut step_defs = defs.clone();
        let mut step_fast = fast_insts;
        let mut step_raw = raw_fast_insts;
        let mut step_ok = true;
        for iid in func.block_insts(cur) {
            if iid == last {
                break;
            }
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                continue;
            }
            if !(is_leaf_op_allowed(&inst, false) || inst.op == Opcode::ConstVec)
                || !inst_uses_all_in(func, &inst, &step_defs)
            {
                step_ok = false;
                break;
            }
            step_raw += 1;
            if counts_toward_leaf_budget(inst.op) {
                step_fast += 1;
            }
            if step_fast > MAX_GUARDED_LEAF_INSTS || step_raw > MAX_GUARDED_LEAF_RAW_INSTS {
                step_ok = false;
                break;
            }
            if inst.result.is_valid() {
                step_defs.insert(inst.result);
            }
        }
        if !step_ok || !step_defs.contains(&ValueId::new(ops[0])) {
            if !guards.is_empty() {
                visited.remove(&cur);
                break;
            }
            return None;
        }
        defs = step_defs;
        fast_insts = step_fast;
        raw_fast_insts = step_raw;
        guards.push(GuardStep {
            bb: cur,
            slow_on_true,
        });
        prev_bb = cur;
        cur = next_fast;
    }

    if guards.is_empty() || visited.contains(&cur) || func.blocks[cur.index()].cold {
        return None;
    }
    let leaf_entry = cur;
    let r_last = func.blocks[leaf_entry.index()].last_inst;
    if r_last.is_invalid() {
        return None;
    }
    let last_guard = guards.last().unwrap().bb;
    let min_slow_rem = if has_cold_call_bb {
        MIN_COLD_CALL_SLOW_REMAINING
    } else {
        MIN_GUARDED_SLOW_REMAINING
    };
    let guard_defs = defs.clone();
    let mut leaf_phis: Vec<(ValueId, ValueId)> = Vec::new();
    for iid in func.block_insts(leaf_entry) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let inc = func
            .inst_raw_operands(&inst)
            .as_chunks::<2>()
            .0
            .iter()
            .find_map(|p| (BlockId::new(p[0]) == last_guard).then(|| ValueId::new(p[1])))?;
        if !defs.contains(&inc) {
            return None;
        }
        leaf_phis.push((inst.result, inc));
        defs.insert(inst.result);
    }

    // Fast path A: existing 1-block leaf return (direct or via shared pure merge `Return`).
    if let Some(ret_vals) = resolve_arm_return(func, leaf_entry, r_last) {
        let mut single_defs = defs.clone();
        let mut single_fast = fast_insts;
        let mut single_raw = raw_fast_insts;
        let mut ok = true;
        for iid in func.block_insts(leaf_entry) {
            if iid == r_last {
                break;
            }
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Phi | Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                continue;
            }
            let op_ok = is_leaf_op_allowed(&inst, true)
                || inst.op == Opcode::ConstVec
                || is_inline_leaf_memop(func, &inst);
            if !op_ok || !inst_uses_all_in(func, &inst, &single_defs) {
                ok = false;
                break;
            }
            single_raw += 1;
            if counts_toward_leaf_budget(inst.op) {
                single_fast += 1;
            }
            if single_fast > MAX_GUARDED_LEAF_INSTS || single_raw > MAX_GUARDED_LEAF_RAW_INSTS {
                ok = false;
                break;
            }
            if inst.result.is_valid() {
                single_defs.insert(inst.result);
            }
        }
        if ok
            && ret_vals.iter().all(|rv| match *rv {
                ArmRetVal::Val(v) => single_defs.contains(&v),
                _ => true,
            })
            && total_insts.saturating_sub(single_raw) >= min_slow_rem
        {
            return Some(GuardedLeafPlan::Branch {
                guards,
                leaf_entry,
                leaf_phis,
                body: LeafBody::Single {
                    leaf_bb: leaf_entry,
                    ret_vals,
                },
            });
        }
    }

    // Fast path B: multi-block call-free acyclic leaf DAG (e.g. `String::write_char` ASCII/UTF-8
    // branches or `String::write_str` with an optional `<= 32B` guarded inline dynamic `Memcpy`).
    let n_blocks = func.blocks.len();
    let mut color = vec![0u8; n_blocks];
    let mut post: Vec<BlockId> = Vec::new();
    let mut dfs: Vec<(BlockId, usize)> = vec![(leaf_entry, 0)];
    color[leaf_entry.index()] = 1;
    while let Some((b, si)) = dfs.last_mut() {
        let succs = cfg.succs(*b);
        if *si < succs.len() {
            let s = succs[*si];
            *si += 1;
            if color[s.index()] == 1 {
                return None; // Cycle inside leaf region.
            }
            if color[s.index()] == 0 {
                if visited.contains(&s) || func.blocks[s.index()].cold {
                    return None;
                }
                color[s.index()] = 1;
                dfs.push((s, 0));
            }
        } else {
            color[b.index()] = 2;
            post.push(*b);
            dfs.pop();
        }
    }
    post.reverse();
    let leaf_rpo = post;
    if leaf_rpo.is_empty() || leaf_rpo.len() > MAX_LEAF_DAG_BLOCKS {
        return None;
    }
    let leaf_set: FxHashSet<BlockId> = leaf_rpo.iter().copied().collect();
    let mut has_return = false;
    let mut dyn_memcpy: Option<(InstId, ValueId)> = None;

    for &b in &leaf_rpo {
        if b != leaf_entry && cfg.preds(b).iter().any(|p| visited.contains(p)) {
            return None;
        }
        let last = func.blocks[b.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Return => has_return = true,
            Opcode::Unreachable => {}
            Opcode::Jump | Opcode::Branch | Opcode::Switch => {
                if !func
                    .terminator_succs(&term)
                    .into_iter()
                    .all(|s| leaf_set.contains(&s))
                {
                    return None;
                }
            }
            _ => return None,
        }
        for iid in func.block_insts(b) {
            if iid == last {
                if !inst_uses_all_in(func, &term, &defs) {
                    return None;
                }
                break;
            }
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi => {
                    if b == leaf_entry {
                        continue;
                    }
                    if !inst.result.is_valid() {
                        return None;
                    }
                    let mut ok_phi = true;
                    let mut kept = 0usize;
                    func.for_each_phi_incoming(&inst, |p, v| {
                        if leaf_set.contains(&p) {
                            if !defs.contains(&v) {
                                ok_phi = false;
                            }
                            kept += 1;
                        }
                    });
                    if !ok_phi || kept == 0 {
                        return None;
                    }
                    defs.insert(inst.result);
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Memcpy
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && !is_inline_leaf_memop(func, &inst) =>
                {
                    let ops = func.inst_raw_operands(&inst);
                    if dyn_memcpy.is_some()
                        || ops.len() < 3
                        || !inst_uses_all_in(func, &inst, &defs)
                    {
                        return None;
                    }
                    let len_v = ValueId::new(ops[2]);
                    if !guard_defs.contains(&len_v) || func.value_type(len_v) != Some(TypeId::I64)
                    {
                        return None;
                    }
                    dyn_memcpy = Some((iid, len_v));
                    raw_fast_insts += 1;
                    fast_insts += 1;
                }
                _ => {
                    let op_ok = is_leaf_op_allowed(&inst, true)
                        || inst.op == Opcode::ConstVec
                        || is_inline_leaf_memop(func, &inst);
                    if !op_ok || !inst_uses_all_in(func, &inst, &defs) {
                        return None;
                    }
                    raw_fast_insts += 1;
                    if counts_toward_leaf_budget(inst.op) {
                        fast_insts += 1;
                    }
                    if fast_insts > MAX_GUARDED_LEAF_INSTS
                        || raw_fast_insts > MAX_GUARDED_LEAF_RAW_INSTS
                    {
                        return None;
                    }
                    if inst.result.is_valid() {
                        defs.insert(inst.result);
                    }
                }
            }
        }
    }
    if !has_return || total_insts.saturating_sub(raw_fast_insts) < min_slow_rem {
        return None;
    }

    Some(GuardedLeafPlan::Branch {
        guards,
        leaf_entry,
        leaf_phis,
        body: LeafBody::Dag {
            leaf_rpo,
            dyn_memcpy,
        },
    })
}

fn check_leaf_inst(func: &Function, inst: &Inst, allow_store: bool, defs: &mut FxHashSet<ValueId>, fast: &mut usize, raw: &mut usize) -> bool {
    let op_ok = is_leaf_op_allowed(inst, allow_store) || inst.op == Opcode::ConstVec || (allow_store && is_inline_leaf_memop(func, inst));
    if !op_ok || !inst_uses_all_in(func, inst, defs) { return false; }
    *raw += 1;
    if counts_toward_leaf_budget(inst.op) { *fast += 1; }
    if *fast > MAX_GUARDED_LEAF_INSTS || *raw > MAX_GUARDED_LEAF_RAW_INSTS { return false; }
    if inst.result.is_valid() { defs.insert(inst.result); }
    true
}

fn try_switch_leaf_arm(func: &Function, cfg: &CfgInfo, bb0: BlockId, tgt: BlockId, bb0_defs: &FxHashSet<ValueId>, fast_in: usize, raw_in: usize) -> Option<(SwitchLeafArm, usize, usize)> {
    let (mut base_defs, mut leaf_phis) = (bb0_defs.clone(), Vec::new());
    for iid in func.block_insts(tgt) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi { break; }
        let inc = func.inst_raw_operands(&inst).as_chunks::<2>().0.iter()
            .find_map(|p| (BlockId::new(p[0]) == bb0).then(|| ValueId::new(p[1])))?;
        if !inst.result.is_valid() || !bb0_defs.contains(&inc) { return None; }
        leaf_phis.push((inst.result, inc));
        base_defs.insert(inst.result);
    }
    let r_last = func.blocks[tgt.index()].last_inst;
    if r_last.is_invalid() { return None; }
    if let Some(ret_vals) = resolve_arm_return(func, tgt, r_last) {
        let (mut s_defs, mut s_fast, mut s_raw, mut ok) = (base_defs.clone(), fast_in, raw_in, true);
        for iid in func.block_insts(tgt).take_while(|&i| i != r_last) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Phi | Opcode::LifetimeStart | Opcode::LifetimeEnd) && !check_leaf_inst(func, &inst, true, &mut s_defs, &mut s_fast, &mut s_raw) { ok = false; break; }
        }
        if ok && ret_vals.iter().all(|rv| !matches!(*rv, ArmRetVal::Val(v) if !s_defs.contains(&v))) {
            return Some((SwitchLeafArm { orig_target: tgt, leaf_phis, body: LeafBody::Single { leaf_bb: tgt, ret_vals } }, s_fast, s_raw));
        }
    }
    let (mut color, mut post, mut dfs) = (vec![0u8; func.blocks.len()], Vec::new(), vec![(tgt, 0usize)]);
    color[tgt.index()] = 1;
    while let Some((b, si)) = dfs.last_mut() {
        let succs = cfg.succs(*b);
        if *si < succs.len() {
            let s = succs[*si];
            *si += 1;
            if color[s.index()] == 1 { return None; }
            if color[s.index()] == 0 {
                if s == bb0 || func.blocks[s.index()].cold { return None; }
                color[s.index()] = 1;
                dfs.push((s, 0));
            }
        } else { color[b.index()] = 2; post.push(*b); dfs.pop(); }
    }
    post.reverse();
    if post.is_empty() || post.len() > MAX_LEAF_DAG_BLOCKS { return None; }
    let leaf_set: FxHashSet<BlockId> = post.iter().copied().collect();
    let (mut defs, mut fast, mut raw, mut has_ret) = (base_defs, fast_in, raw_in, false);
    for &b in &post {
        let last = func.blocks[b.index()].last_inst;
        if last.is_invalid() { return None; }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Return => has_ret = true,
            Opcode::Unreachable => {}
            Opcode::Jump | Opcode::Branch | Opcode::Switch if func.terminator_succs(&term).into_iter().all(|s| leaf_set.contains(&s)) => {}
            _ => return None,
        }
        for iid in func.block_insts(b) {
            if iid == last { if !inst_uses_all_in(func, &term, &defs) { return None; } break; }
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi if b == tgt => {}
                Opcode::Phi => {
                    let (mut ok_p, mut kept) = (inst.result.is_valid(), 0usize);
                    func.for_each_phi_incoming(&inst, |p, v| if leaf_set.contains(&p) { ok_p &= defs.contains(&v); kept += 1; });
                    if !ok_p || kept == 0 { return None; }
                    defs.insert(inst.result);
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ if !check_leaf_inst(func, &inst, true, &mut defs, &mut fast, &mut raw) => return None,
                _ => {}
            }
        }
    }
    has_ret.then_some((SwitchLeafArm { orig_target: tgt, leaf_phis, body: LeafBody::Dag { leaf_rpo: post, dyn_memcpy: None } }, fast, raw))
}

fn find_switch_leaf_extract_plan(func: &Function, cfg: &CfgInfo, total_insts: usize, has_cold_call_bb: bool) -> Option<GuardedLeafPlan> {
    let (bb0, bb0_last) = (BlockId::new(0), func.blocks[0].last_inst);
    let sw_term = func.insts[bb0_last.index()];
    let sw_ops = func.inst_raw_operands(&sw_term);
    if func.blocks[0].cold || sw_ops.len() < 2 { return None; }
    let (scrut, default_bb) = (ValueId::new(sw_ops[0]), BlockId::new(sw_ops[1]));
    let sw_data = func.aux_switches.get(sw_term.aux as usize)?;
    if sw_data.cases.is_empty() || default_bb.is_invalid() || default_bb == bb0 || default_bb.index() >= func.blocks.len()
        || sw_data.cases.iter().any(|&(_, t)| t.is_invalid() || t == bb0 || t.index() >= func.blocks.len())
    { return None; }
    let (mut bb0_defs, mut total_fast, mut total_raw) = (func.params.iter().copied().collect::<FxHashSet<_>>(), 0usize, 0usize);
    for iid in func.block_insts(bb0).take_while(|&i| i != bb0_last) {
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) && !check_leaf_inst(func, &inst, false, &mut bb0_defs, &mut total_fast, &mut total_raw) { return None; }
    }
    if !bb0_defs.contains(&scrut) { return None; }
    let mut unique_targets: Vec<BlockId> = Vec::new();
    for &(_, tgt) in &sw_data.cases { if !unique_targets.contains(&tgt) { unique_targets.push(tgt); } }
    if !unique_targets.contains(&default_bb) { unique_targets.push(default_bb); }
    if unique_targets.len() < 2 { return None; }
    let (mut leaf_arms, mut unreach_targets, mut has_slow_edge) = (Vec::new(), Vec::new(), false);
    for tgt in unique_targets {
        let blk = &func.blocks[tgt.index()];
        if blk.first_inst.is_valid() && blk.first_inst == blk.last_inst && func.insts[blk.first_inst.index()].op == Opcode::Unreachable {
            unreach_targets.push(tgt);
        } else if !blk.cold && let Some((arm, nf, nr)) = try_switch_leaf_arm(func, cfg, bb0, tgt, &bb0_defs, total_fast, total_raw) {
            (total_fast, total_raw) = (nf, nr);
            leaf_arms.push(arm);
        } else {
            has_slow_edge = true;
        }
    }
    let min_slow_rem = if has_cold_call_bb { MIN_COLD_CALL_SLOW_REMAINING } else { MIN_GUARDED_SLOW_REMAINING };
    if leaf_arms.is_empty() || !has_slow_edge || total_insts.saturating_sub(total_raw) < min_slow_rem { return None; }
    Some(GuardedLeafPlan::Switch { scrut, default_bb, cases: sw_data.cases.clone(), leaf_arms, unreach_targets })
}

fn append_const_i64(func: &mut Function, bb: BlockId, val: u128) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let res = func.alloc_value(0, TypeId::I64, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: res,
            ops_start: cid,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_op(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let res = if ty.is_void() {
        ValueId::INVALID
    } else {
        func.alloc_value(0, ty, ValueFlags::NONE)
    };
    let (os, ol) = func.push_operands(words);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: res,
            ops_start: os,
            ops_len: ol,
            aux,
        },
    );
    if res.is_valid() {
        func.values[res.index()].def = iid.raw();
    }
    res
}

/// Emits a call-free `0..=32`-byte overlapping `Memcpy(dst, src, len)` inline between
/// `cur_bb` and a fresh `cont_bb`, returning `cont_bb`. Requires `len <= 32` by caller guard.
fn emit_inline_le32_memcpy(
    func: &mut Function,
    cur_bb: BlockId,
    dst: ValueId,
    src: ValueId,
    len: ValueId,
) -> BlockId {
    let bb_ge16_chk = func.create_block();
    let bb_c16 = func.create_block();
    let bb_ge8_chk = func.create_block();
    let bb_c8 = func.create_block();
    let bb_ge4_chk = func.create_block();
    let bb_c4 = func.create_block();
    let bb_c1 = func.create_block();
    let cont_bb = func.create_block();

    let c0 = append_const_i64(func, cur_bb, 0);
    let is_z = append_op(
        func,
        cur_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c0.raw()],
        ICmpPred::Eq as u16,
    );
    append_op(
        func,
        cur_bb,
        Opcode::Branch,
        TypeId::VOID,
        &[is_z.raw(), cont_bb.raw(), bb_ge16_chk.raw()],
        0,
    );

    // 16..=32 bytes: two overlapping `V128_I8` loads then stores.
    let c16 = append_const_i64(func, bb_ge16_chk, 16);
    let ge16 = append_op(
        func,
        bb_ge16_chk,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c16.raw()],
        ICmpPred::Uge as u16,
    );
    append_op(
        func,
        bb_ge16_chk,
        Opcode::Branch,
        TypeId::VOID,
        &[ge16.raw(), bb_c16.raw(), bb_ge8_chk.raw()],
        0,
    );
    let off16 = append_op(func, bb_c16, Opcode::Sub, TypeId::I64, &[len.raw(), c16.raw()], 0);
    let s16_hi = append_op(func, bb_c16, Opcode::PtrOffset, TypeId::PTR, &[src.raw(), off16.raw()], 0);
    let d16_hi = append_op(func, bb_c16, Opcode::PtrOffset, TypeId::PTR, &[dst.raw(), off16.raw()], 0);
    let v16_0 = append_op(func, bb_c16, Opcode::Load, TypeId::V128_I8, &[src.raw(), 1], 0);
    let v16_1 = append_op(func, bb_c16, Opcode::Load, TypeId::V128_I8, &[s16_hi.raw(), 1], 0);
    append_op(func, bb_c16, Opcode::Store, TypeId::VOID, &[dst.raw(), v16_0.raw(), 1], 0);
    append_op(func, bb_c16, Opcode::Store, TypeId::VOID, &[d16_hi.raw(), v16_1.raw(), 1], 0);
    append_op(func, bb_c16, Opcode::Jump, TypeId::VOID, &[cont_bb.raw()], 0);

    // 8..=15 bytes: two overlapping `I64` loads then stores.
    let c8 = append_const_i64(func, bb_ge8_chk, 8);
    let ge8 = append_op(
        func,
        bb_ge8_chk,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c8.raw()],
        ICmpPred::Uge as u16,
    );
    append_op(
        func,
        bb_ge8_chk,
        Opcode::Branch,
        TypeId::VOID,
        &[ge8.raw(), bb_c8.raw(), bb_ge4_chk.raw()],
        0,
    );
    let off8 = append_op(func, bb_c8, Opcode::Sub, TypeId::I64, &[len.raw(), c8.raw()], 0);
    let s8_hi = append_op(func, bb_c8, Opcode::PtrOffset, TypeId::PTR, &[src.raw(), off8.raw()], 0);
    let d8_hi = append_op(func, bb_c8, Opcode::PtrOffset, TypeId::PTR, &[dst.raw(), off8.raw()], 0);
    let v8_0 = append_op(func, bb_c8, Opcode::Load, TypeId::I64, &[src.raw(), 1], 0);
    let v8_1 = append_op(func, bb_c8, Opcode::Load, TypeId::I64, &[s8_hi.raw(), 1], 0);
    append_op(func, bb_c8, Opcode::Store, TypeId::VOID, &[dst.raw(), v8_0.raw(), 1], 0);
    append_op(func, bb_c8, Opcode::Store, TypeId::VOID, &[d8_hi.raw(), v8_1.raw(), 1], 0);
    append_op(func, bb_c8, Opcode::Jump, TypeId::VOID, &[cont_bb.raw()], 0);

    // 4..=7 bytes: two overlapping `I32` loads then stores.
    let c4 = append_const_i64(func, bb_ge4_chk, 4);
    let ge4 = append_op(
        func,
        bb_ge4_chk,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c4.raw()],
        ICmpPred::Uge as u16,
    );
    append_op(
        func,
        bb_ge4_chk,
        Opcode::Branch,
        TypeId::VOID,
        &[ge4.raw(), bb_c4.raw(), bb_c1.raw()],
        0,
    );
    let off4 = append_op(func, bb_c4, Opcode::Sub, TypeId::I64, &[len.raw(), c4.raw()], 0);
    let s4_hi = append_op(func, bb_c4, Opcode::PtrOffset, TypeId::PTR, &[src.raw(), off4.raw()], 0);
    let d4_hi = append_op(func, bb_c4, Opcode::PtrOffset, TypeId::PTR, &[dst.raw(), off4.raw()], 0);
    let v4_0 = append_op(func, bb_c4, Opcode::Load, TypeId::I32, &[src.raw(), 1], 0);
    let v4_1 = append_op(func, bb_c4, Opcode::Load, TypeId::I32, &[s4_hi.raw(), 1], 0);
    append_op(func, bb_c4, Opcode::Store, TypeId::VOID, &[dst.raw(), v4_0.raw(), 1], 0);
    append_op(func, bb_c4, Opcode::Store, TypeId::VOID, &[d4_hi.raw(), v4_1.raw(), 1], 0);
    append_op(func, bb_c4, Opcode::Jump, TypeId::VOID, &[cont_bb.raw()], 0);

    // 1..=3 bytes: three overlapping `I8` loads then stores (`0`, `len >> 1`, `len - 1`).
    let c1 = append_const_i64(func, bb_c1, 1);
    let mid = append_op(func, bb_c1, Opcode::LShr, TypeId::I64, &[len.raw(), c1.raw()], 0);
    let last = append_op(func, bb_c1, Opcode::Sub, TypeId::I64, &[len.raw(), c1.raw()], 0);
    let s_mid = append_op(func, bb_c1, Opcode::PtrOffset, TypeId::PTR, &[src.raw(), mid.raw()], 0);
    let s_last = append_op(func, bb_c1, Opcode::PtrOffset, TypeId::PTR, &[src.raw(), last.raw()], 0);
    let d_mid = append_op(func, bb_c1, Opcode::PtrOffset, TypeId::PTR, &[dst.raw(), mid.raw()], 0);
    let d_last = append_op(func, bb_c1, Opcode::PtrOffset, TypeId::PTR, &[dst.raw(), last.raw()], 0);
    let b0 = append_op(func, bb_c1, Opcode::Load, TypeId::I8, &[src.raw(), 1], 0);
    let b1 = append_op(func, bb_c1, Opcode::Load, TypeId::I8, &[s_mid.raw(), 1], 0);
    let b2 = append_op(func, bb_c1, Opcode::Load, TypeId::I8, &[s_last.raw(), 1], 0);
    append_op(func, bb_c1, Opcode::Store, TypeId::VOID, &[dst.raw(), b0.raw(), 1], 0);
    append_op(func, bb_c1, Opcode::Store, TypeId::VOID, &[d_mid.raw(), b1.raw(), 1], 0);
    append_op(func, bb_c1, Opcode::Store, TypeId::VOID, &[d_last.raw(), b2.raw(), 1], 0);
    append_op(func, bb_c1, Opcode::Jump, TypeId::VOID, &[cont_bb.raw()], 0);

    cont_bb
}

pub(super) fn apply_guarded_leaf_extract(
    module: &mut Module,
    fid: wz_ir::FuncId,
    plan: &GuardedLeafPlan,
    cfg: &super::OptPipelineConfig,
    used_names: &mut FxHashSet<String>,
) -> bool {
    let orig = module.defined_func(fid).unwrap().clone();
    let mut slow_name = format!("{}.__wz_slow_body", orig.name);
    let mut idx = 0u32;
    while !used_names.insert(slow_name.clone()) {
        idx += 1;
        slow_name = format!("{}.__wz_slow_body_{idx}", orig.name);
    }

    let mut slow_meta = orig.meta.clone();
    slow_meta.linkage = Linkage::Internal;
    slow_meta.visibility = Visibility::Default;
    slow_meta.no_inline = true;
    slow_meta.inline_hint = false;
    slow_meta.always_inline = false;
    slow_meta.address_significant = false;
    slow_meta.pin_identity = false;

    let slow_fid =
        module.define_function(slow_name.clone(), orig.sig.clone(), Some(slow_meta.clone()));
    let mut slow_fn = orig.clone();
    slow_fn.id = slow_fid;
    slow_fn.name = slow_name;
    slow_fn.meta = slow_meta;
    // Only the wrapper enters this clone. One pure integer guard and
    // a single leaf imply a unique known outcome at the slow entry.
    if let GuardedLeafPlan::Branch { guards, body: LeafBody::Single { .. }, .. } = plan
        && let [step] = guards.as_slice()
        && matches!(cfg.target.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
        && orig.aux_calls.iter().any(|c| c.target == CallTarget::Direct(fid))
        && CfgInfo::compute(&orig).preds(step.bb).is_empty()
        && orig.block_insts(step.bb).all(|id| matches!(orig.insts[id.index()].op,
            Opcode::Sub | Opcode::Add | Opcode::ICmp | Opcode::ConstInt
                | Opcode::ConstZero | Opcode::Branch))
    {
        let end = slow_fn.blocks[step.bb.index()].last_inst;
        let test = ValueId::new(slow_fn.inst_raw_operands(&slow_fn.insts[end.index()])[0]);
        let known = super::super::util::insert_const_int_before(
            &mut slow_fn, end, TypeId::I1, step.slow_on_true as u128,
        );
        super::super::util::replace_use_in_inst(&mut slow_fn, end, test, known);
        super::cleanup_outlined_func(&mut slow_fn, cfg);
    } else {
        slow_fn.recompute_cfg();
    }
    *module.defined_func_mut(slow_fid).unwrap() = slow_fn;

    let mut disp_meta = orig.meta.clone();
    disp_meta.personality = None;
    let mut disp = Function::new(fid, orig.name.clone(), orig.sig.clone(), disp_meta);
    disp.param_deref = orig.param_deref.clone();
    for (p_idx, &old_p) in orig.params.iter().enumerate() {
        if let Some(old_meta) = orig.value_meta(old_p)
            && let Some(&new_p) = disp.params.get(p_idx)
        {
            disp.values[new_p.index()].flags = old_meta.flags;
        }
    }

    if let GuardedLeafPlan::Switch { scrut, default_bb, cases, leaf_arms, unreach_targets } = plan {
        let (d_bb0, d_slow) = (disp.create_block(), disp.create_block());
        disp.blocks[d_slow.index()].cold = true;
        let mut base_vmap: FxHashMap<ValueId, ValueId> = orig.params.iter().copied().zip(disp.params.iter().copied()).collect();
        let bb0_last = orig.blocks[0].last_inst;
        for iid in orig.block_insts(BlockId::new(0)).take_while(|&i| i != bb0_last) {
            if !matches!(orig.insts[iid.index()].op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                clone_inst_into(&orig, &mut disp, d_bb0, iid, &mut base_vmap);
            }
        }
        let mut tmap: FxHashMap<BlockId, BlockId> = leaf_arms.iter().map(|a| (a.orig_target, disp.create_block())).collect();
        for &u_bb in unreach_targets {
            let du = disp.create_block();
            append_op(&mut disp, du, Opcode::Unreachable, TypeId::VOID, &[], 0);
            tmap.insert(u_bb, du);
        }
        let map_t = |b: BlockId| tmap.get(&b).copied().unwrap_or(d_slow);
        let sw_aux = disp.aux_switches.len() as u16;
        disp.aux_switches.push(SwitchData { cases: cases.iter().map(|&(k, t)| (k, map_t(t))).collect() });
        append_op(&mut disp, d_bb0, Opcode::Switch, TypeId::VOID, &[base_vmap[scrut].raw(), map_t(*default_bb).raw()], sw_aux);
        for arm in leaf_arms {
            disp = emit_leaf_body(&orig, disp, tmap[&arm.orig_target], arm.orig_target, &arm.leaf_phis, &arm.body, base_vmap.clone());
        }
        return finish_guarded_leaf_disp(module, fid, slow_fid, disp, d_slow);
    }
    let GuardedLeafPlan::Branch { guards, leaf_entry, leaf_phis, body } = plan else { unreachable!() };
    // Create entry guard block first so `BlockId::new(0)` is the entry.
    let d_guards: Vec<BlockId> = (0..guards.len()).map(|_| disp.create_block()).collect();
    let dyn_memcpy_info = match body {
        LeafBody::Dag { dyn_memcpy, .. } => *dyn_memcpy,
        LeafBody::Single { .. } => None,
    };
    let d_len_guard = dyn_memcpy_info.map(|_| disp.create_block());
    let d_leaf_entry = disp.create_block();
    let d_slow = disp.create_block();
    disp.blocks[d_slow.index()].cold = true;

    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (&op, &np) in orig.params.iter().zip(disp.params.iter()) {
        vmap.insert(op, np);
    }

    let after_guards_tgt = d_len_guard.unwrap_or(d_leaf_entry);
    for (gi, step) in guards.iter().enumerate() {
        let d_bb = d_guards[gi];
        let next_fast = if gi + 1 < d_guards.len() {
            d_guards[gi + 1]
        } else {
            after_guards_tgt
        };
        let last = orig.blocks[step.bb.index()].last_inst;
        for iid in orig.block_insts(step.bb) {
            let op = orig.insts[iid.index()].op;
            if matches!(op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                continue;
            }
            if iid == last {
                let cond_orig = ValueId::new(orig.inst_raw_operands(&orig.insts[iid.index()])[0]);
                let cond_new = vmap[&cond_orig];
                let (t_tgt, f_tgt) = if step.slow_on_true {
                    (d_slow, next_fast)
                } else {
                    (next_fast, d_slow)
                };
                let (b_os, b_ol) = disp.push_operands(&[cond_new.raw(), t_tgt.raw(), f_tgt.raw()]);
                disp.append_inst(
                    d_bb,
                    Inst {
                        op: Opcode::Branch,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: b_os,
                        ops_len: b_ol,
                        aux: 0,
                    },
                );
                if step.slow_on_true {
                    disp.set_branch_weight(d_bb, 1, 1000);
                } else {
                    disp.set_branch_weight(d_bb, 1000, 1);
                }
            } else {
                clone_inst_into(&orig, &mut disp, d_bb, iid, &mut vmap);
            }
        }
    }

    if let (Some(lg_bb), Some((_, len_orig))) = (d_len_guard, dyn_memcpy_info) {
        let len_new = vmap[&len_orig];
        let c_max = append_const_i64(&mut disp, lg_bb, MAX_INLINE_DYN_MEMCPY_LEN);
        let too_big = append_op(
            &mut disp,
            lg_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[len_new.raw(), c_max.raw()],
            ICmpPred::Ugt as u16,
        );
        append_op(
            &mut disp,
            lg_bb,
            Opcode::Branch,
            TypeId::VOID,
            &[too_big.raw(), d_slow.raw(), d_leaf_entry.raw()],
            0,
        );
        disp.set_branch_weight(lg_bb, 1, 1000);
    }

    disp = emit_leaf_body(&orig, disp, d_leaf_entry, *leaf_entry, leaf_phis, body, vmap);
    finish_guarded_leaf_disp(module, fid, slow_fid, disp, d_slow)
}

fn emit_leaf_body(
    orig: &Function, mut disp: Function, d_leaf_entry: BlockId, leaf_entry: BlockId,
    leaf_phis: &[(ValueId, ValueId)], body: &LeafBody, mut vmap: FxHashMap<ValueId, ValueId>,
) -> Function {
    for &(phi_res, inc) in leaf_phis {
        let mapped = vmap[&inc];
        vmap.insert(phi_res, mapped);
    }

    match body {
        LeafBody::Single { leaf_bb, ret_vals } => {
            let r_last = orig.blocks[leaf_bb.index()].last_inst;
            for iid in orig.block_insts(*leaf_bb) {
                let op = orig.insts[iid.index()].op;
                if matches!(op, Opcode::Phi | Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                    continue;
                }
                if iid == r_last {
                    emit_resolved_return(&mut disp, d_leaf_entry, ret_vals, &vmap);
                } else {
                    clone_inst_into(orig, &mut disp, d_leaf_entry, iid, &mut vmap);
                }
            }
        }
        LeafBody::Dag { leaf_rpo, dyn_memcpy } => {
            let leaf_set_orig: FxHashSet<BlockId> = leaf_rpo.iter().copied().collect();
            let mut entry_bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
            let mut exit_bmap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
            for &ob in leaf_rpo {
                let db = if ob == leaf_entry {
                    d_leaf_entry
                } else {
                    disp.create_block()
                };
                entry_bmap.insert(ob, db);
            }
            let dyn_iid = dyn_memcpy.map(|(id, _)| id);
            for &ob in leaf_rpo {
                let mut cur_bb = entry_bmap[&ob];
                let last = orig.blocks[ob.index()].last_inst;
                for iid in orig.block_insts(ob) {
                    let inst = orig.insts[iid.index()];
                    if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                        continue;
                    }
                    if inst.op == Opcode::Phi {
                        if ob == leaf_entry {
                            continue;
                        }
                        let mut kept: Vec<(BlockId, ValueId)> = Vec::new();
                        orig.for_each_phi_incoming(&inst, |p, v| {
                            if leaf_set_orig.contains(&p) {
                                kept.push((exit_bmap[&p], vmap[&v]));
                            }
                        });
                        if kept.len() == 1 {
                            vmap.insert(inst.result, kept[0].1);
                            continue;
                        }
                        let mut words = Vec::with_capacity(kept.len() * 2);
                        for (pb, vv) in kept {
                            words.push(pb.raw());
                            words.push(vv.raw());
                        }
                        let om = orig.values[inst.result.index()];
                        let new_res = disp.alloc_value(0, om.ty, om.flags.without(ValueFlags::IS_PARAM));
                        let (os, ol) = disp.push_operands(&words);
                        let new_iid = disp.append_inst(
                            cur_bb,
                            Inst {
                                op: Opcode::Phi,
                                flags: InstFlags::NONE,
                                result: new_res,
                                ops_start: os,
                                ops_len: ol,
                                aux: 0,
                            },
                        );
                        disp.values[new_res.index()].def = new_iid.raw();
                        vmap.insert(inst.result, new_res);
                        continue;
                    }
                    if iid == last {
                        let ops = orig.inst_raw_operands(&inst);
                        match inst.op {
                            Opcode::Return => {
                                let mapped: Vec<u32> =
                                    ops.iter().map(|&w| vmap[&ValueId::new(w)].raw()).collect();
                                append_op(&mut disp, cur_bb, Opcode::Return, TypeId::VOID, &mapped, 0);
                            }
                            Opcode::Unreachable => {
                                append_op(&mut disp, cur_bb, Opcode::Unreachable, TypeId::VOID, &[], 0);
                            }
                            Opcode::Jump => {
                                let tgt = entry_bmap[&BlockId::new(ops[0])];
                                append_op(&mut disp, cur_bb, Opcode::Jump, TypeId::VOID, &[tgt.raw()], 0);
                            }
                            Opcode::Branch => {
                                let cond = vmap[&ValueId::new(ops[0])];
                                let t = entry_bmap[&BlockId::new(ops[1])];
                                let f = entry_bmap[&BlockId::new(ops[2])];
                                append_op(
                                    &mut disp,
                                    cur_bb,
                                    Opcode::Branch,
                                    TypeId::VOID,
                                    &[cond.raw(), t.raw(), f.raw()],
                                    0,
                                );
                                if let Some((tw, fw)) = orig.branch_weight(ob) {
                                    disp.set_branch_weight(cur_bb, tw, fw);
                                }
                            }
                            Opcode::Switch => {
                                let scrut = vmap[&ValueId::new(ops[0])];
                                let def_bb = entry_bmap[&BlockId::new(ops[1])];
                                let orig_sd = &orig.aux_switches[inst.aux as usize];
                                let new_cases: Vec<(u128, BlockId)> = orig_sd
                                    .cases
                                    .iter()
                                    .map(|&(k, tb)| (k, entry_bmap[&tb]))
                                    .collect();
                                let s_aux = disp.aux_switches.len() as u16;
                                disp.aux_switches.push(SwitchData { cases: new_cases });
                                append_op(
                                    &mut disp,
                                    cur_bb,
                                    Opcode::Switch,
                                    TypeId::VOID,
                                    &[scrut.raw(), def_bb.raw()],
                                    s_aux,
                                );
                            }
                            _ => unreachable!(),
                        }
                        break;
                    }
                    if Some(iid) == dyn_iid {
                        let ops = orig.inst_raw_operands(&inst);
                        let dst_p = vmap[&ValueId::new(ops[0])];
                        let src_p = vmap[&ValueId::new(ops[1])];
                        let len_v = vmap[&ValueId::new(ops[2])];
                        cur_bb = emit_inline_le32_memcpy(&mut disp, cur_bb, dst_p, src_p, len_v);
                    } else {
                        clone_inst_into(orig, &mut disp, cur_bb, iid, &mut vmap);
                    }
                }
                exit_bmap.insert(ob, cur_bb);
            }
        }
    }
    disp
}

fn finish_guarded_leaf_disp(module: &mut Module, fid: wz_ir::FuncId, slow_fid: wz_ir::FuncId, mut disp: Function, d_slow: BlockId) -> bool {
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
        "fast-tail-dispatch guarded leaf produced invalid dispatcher {}: {:?}",
        fid,
        verify_function(module, fid)
    );
    debug_assert!(
        verify_function(module, slow_fid).is_ok(),
        "fast-tail-dispatch guarded leaf produced invalid slow body {}: {:?}",
        slow_fid,
        verify_function(module, slow_fid)
    );
    true
}

#[cfg(test)]
mod tests {
    use super::super::FastTailDispatchPass;
    use crate::passes::HotFastPathSplitPass;
    use crate::passes::hot_split::verify_cold_fragment_invariants;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};
    use wz_ir::{
        BlockId, CallTarget, EhClause, ExternAction, ExternHandler, ICmpPred, InterpConfig,
        InterpValue, Interpreter, ModuleBuilder, Opcode, Pointer, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn extracts_guarded_leaf_fast_path_from_eh_function() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let grow = mb.declare_extern(
            "raw_vec_grow_one",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_fn = mb.declare_extern(
            "drop_slot",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "try_insert_entry_like",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (p, val) = (fb.param(0), fb.param(1));
            let [bb0, bb1, bb_leaf, bb_ovf, bb_grow, bb_pad, bb_after] =
                std::array::from_fn(|_| fb.create_block());
            let slot = fb.create_slot(32, 8);

            fb.switch_to_block(bb0);
            fb.lifetime_start(slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let z0 = fb.const_int(TypeId::I64, 0);
            let len_p = fb.ptr_offset(p, c16);
            let len = fb.load(len_p, TypeId::I64, 8);
            let max_c = fb.const_int(TypeId::I64, 32768);
            let is_ovf = fb.icmp(ICmpPred::Uge, len, max_c);
            fb.branch(is_ovf, bb_ovf, bb1);

            fb.switch_to_block(bb1);
            let cap = fb.load(p, TypeId::I64, 8);
            let need_grow = fb.icmp(ICmpPred::Eq, len, cap);
            fb.branch(need_grow, bb_grow, bb_leaf);

            fb.switch_to_block(bb_leaf);
            let buf_p = fb.ptr_offset(p, c8);
            let buf = fb.load(buf_p, TypeId::PTR, 8);
            let z8 = fb.const_int(TypeId::I8, 0);
            fb.memset(buf, z8, c16, 8, false);
            fb.store(buf, val, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let next_len = fb.add(len, one);
            fb.store(len_p, next_len, 8);
            fb.lifetime_end(slot);
            fb.ret(&[z0]);

            fb.switch_to_block(bb_ovf);
            let sp = fb.addr_of_slot(slot);
            let _ = fb.call(drop_fn, &[sp], TypeId::VOID, None, None);
            let err_one = fb.const_int(TypeId::I64, 1);
            fb.ret(&[err_one]);

            fb.switch_to_block(bb_grow);
            let _ = fb.invoke(grow, &[p], TypeId::VOID, bb_after, bb_pad, None, None);

            fb.switch_to_block(bb_after);
            let mut acc = len;
            for k in 1u128..=16 {
                let c = fb.const_int(TypeId::I64, k);
                acc = fb.add(acc, c);
            }
            fb.store(len_p, acc, 8);
            fb.jump(bb_leaf);

            fb.switch_to_block(bb_pad);
            let (_, exn) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
            let sp2 = fb.addr_of_slot(slot);
            let _ = fb.call(drop_fn, &[sp2], TypeId::VOID, None, None);
            fb.resume(exn);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("extracted EH leaf dispatcher IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert!(disp.meta.personality.is_none() && disp.slots.is_empty());
        assert!(
            !disp
                .insts
                .iter()
                .any(|i| matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::LandingPad))
        );
        let slow = m
            .functions
            .iter()
            .find(|f| f.name == "try_insert_entry_like.__wz_slow_body")
            .expect("slow body clone must exist");
        assert!(slow.meta.no_inline && slow.meta.personality == Some(pers));
        let has_slow_tail = disp.insts.iter().any(|i| {
            i.op == Opcode::TailCall
                && disp.aux_calls[i.aux as usize].target == CallTarget::Direct(slow.id)
        });
        assert!(has_slow_tail, "dispatcher must tail-call slow body on guard failure");
    }

    #[test]
    fn extracts_cold_reserve_write_str_with_inline_le32_memcpy_dag() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let reserve = mb.declare_extern(
            "raw_vec_do_reserve",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "string_write_str_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (s_ptr, src_ptr, add_len) = (fb.param(0), fb.param(1), fb.param(2));
            let [bb0, bb_cold, bb_copy_chk, bb_copy, bb_ret] =
                std::array::from_fn(|_| fb.create_block());
            fb.set_block_cold(bb_cold, true);

            fb.switch_to_block(bb0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let z0 = fb.const_int(TypeId::I64, 0);
            let len_p = fb.ptr_offset(s_ptr, c16);
            let len = fb.load(len_p, TypeId::I64, 8);
            let cap = fb.load(s_ptr, TypeId::I64, 8);
            let spare = fb.sub(cap, len);
            let need_grow = fb.icmp(ICmpPred::Ugt, add_len, spare);
            fb.branch(need_grow, bb_cold, bb_copy_chk);

            fb.switch_to_block(bb_cold);
            let _ = fb.call(reserve, &[s_ptr, len, add_len], TypeId::VOID, None, None);
            let c1_cold = fb.const_int(TypeId::I64, 1);
            let _ = fb.add(len, c1_cold);
            let len_after = fb.load(len_p, TypeId::I64, 8);
            fb.jump(bb_copy_chk);

            fb.switch_to_block(bb_copy_chk);
            let (_, cur_len) = fb.phi(TypeId::I64, &[(bb0, len), (bb_cold, len_after)]);
            let is_empty = fb.icmp(ICmpPred::Eq, add_len, z0);
            fb.branch(is_empty, bb_ret, bb_copy);

            fb.switch_to_block(bb_copy);
            let buf_p = fb.ptr_offset(s_ptr, c8);
            let buf = fb.load(buf_p, TypeId::PTR, 8);
            let dst = fb.ptr_offset(buf, cur_len);
            fb.memcpy(dst, src_ptr, add_len, 1, false);
            let new_len = fb.add(cur_len, add_len);
            fb.store(len_p, new_len, 8);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            let ok = fb.const_int(TypeId::I8, 0);
            fb.ret(&[ok]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("extracted write_str dispatcher IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert!(
            !disp
                .insts
                .iter()
                .any(|i| matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::Memcpy)),
            "fast dispatcher must be 0-call leaf with <=32B inline memcpy"
        );
        let slow = m
            .functions
            .iter()
            .find(|f| f.name == "string_write_str_like.__wz_slow_body")
            .expect("slow body clone must exist");
        assert!(slow.meta.no_inline);
    }

    #[test]
    fn extracts_real_write_str_with_cold_jump_into_inner_dag_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let reserve = mb.declare_extern(
            "raw_vec_do_reserve",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "real_string_write_str",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (s_ptr, src_ptr, add_len) = (fb.param(0), fb.param(1), fb.param(2));
            let [bb0, bb_cold, bb_copy_chk, bb_copy, bb_ret] =
                std::array::from_fn(|_| fb.create_block());
            fb.set_block_cold(bb_cold, true);

            fb.switch_to_block(bb0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let z0 = fb.const_int(TypeId::I64, 0);
            let len_p = fb.ptr_offset(s_ptr, c16);
            let len = fb.load(len_p, TypeId::I64, 8);
            let cap = fb.load(s_ptr, TypeId::I64, 8);
            let spare = fb.sub(cap, len);
            let need_grow = fb.icmp(ICmpPred::Ugt, add_len, spare);
            fb.branch(need_grow, bb_cold, bb_copy_chk);

            // Real `String::write_str`: `bb_cold` jumps directly to inner `bb_copy` (not `bb_copy_chk`)!
            fb.switch_to_block(bb_cold);
            let _ = fb.call(reserve, &[s_ptr, len, add_len], TypeId::VOID, None, None);
            let len_after = fb.load(len_p, TypeId::I64, 8);
            fb.jump(bb_copy);

            fb.switch_to_block(bb_copy_chk);
            let is_empty = fb.icmp(ICmpPred::Eq, add_len, z0);
            fb.branch(is_empty, bb_ret, bb_copy);

            fb.switch_to_block(bb_copy);
            let (_, cur_len) = fb.phi(TypeId::I64, &[(bb_copy_chk, len), (bb_cold, len_after)]);
            let buf_p = fb.ptr_offset(s_ptr, c8);
            let buf = fb.load(buf_p, TypeId::PTR, 8);
            let dst = fb.ptr_offset(buf, cur_len);
            fb.memcpy(dst, src_ptr, add_len, 1, false);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            let (_, final_len) = fb.phi(TypeId::I64, &[(bb_copy_chk, len), (bb_copy, cur_len)]);
            let new_len = fb.add(final_len, add_len);
            fb.store(len_p, new_len, 8);
            let ok = fb.const_int(TypeId::I8, 0);
            fb.ret(&[ok]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("extracted real write_str dispatcher IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert!(
            !disp
                .insts
                .iter()
                .any(|i| matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::Memcpy)),
            "real write_str fast dispatcher must be 0-call leaf with <=32B inline memcpy"
        );
        assert!(
            m.functions
                .iter()
                .any(|f| f.name == "real_string_write_str.__wz_slow_body")
        );
    }

    #[test]
    fn extracts_write_char_with_cold_callee_not_yet_marked_cold_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let reserve = mb.declare_function(
            "raw_vec_cold_reserve",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(reserve);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }
        let fid = mb.declare_function(
            "real_string_write_char",
            vec![TypeId::PTR, TypeId::I32],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (s_ptr, ch) = (fb.param(0), fb.param(1));
            let [bb0, bb_cold, bb_fast, bb_ascii, bb_utf8, bb_ret] =
                std::array::from_fn(|_| fb.create_block());

            fb.switch_to_block(bb0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c80 = fb.const_int(TypeId::I32, 0x80);
            let len_p = fb.ptr_offset(s_ptr, c16);
            let len = fb.load(len_p, TypeId::I64, 8);
            let is_ascii = fb.icmp(ICmpPred::Ult, ch, c80);
            let need = fb.select(is_ascii, c1, c2);
            let cap = fb.load(s_ptr, TypeId::I64, 8);
            let spare = fb.sub(cap, len);
            let grow = fb.icmp(ICmpPred::Ugt, need, spare);
            fb.branch(grow, bb_cold, bb_fast);

            // Notice `bb_cold` is NOT marked `block.cold`, only the callee is `#[cold]`!
            fb.switch_to_block(bb_cold);
            let _ = fb.call(reserve, &[s_ptr, len, need], TypeId::VOID, None, None);
            fb.jump(bb_fast);

            fb.switch_to_block(bb_fast);
            let buf_p = fb.ptr_offset(s_ptr, c8);
            let buf = fb.load(buf_p, TypeId::PTR, 8);
            let dst = fb.ptr_offset(buf, len);
            fb.branch(is_ascii, bb_ascii, bb_utf8);

            fb.switch_to_block(bb_ascii);
            let b0 = fb.cast(Opcode::Trunc, ch, TypeId::I8);
            fb.store(dst, b0, 1);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_utf8);
            let b_hi = fb.cast(Opcode::Trunc, ch, TypeId::I8);
            fb.store(dst, b_hi, 1);
            let dst1 = fb.ptr_offset(dst, c1);
            fb.store(dst1, b_hi, 1);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            let nlen = fb.add(len, need);
            fb.store(len_p, nlen, 8);
            let ok = fb.const_int(TypeId::I8, 0);
            fb.ret(&[ok]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(reserve).unwrap().meta.cold = true;
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        FastTailDispatchPass.run(&mut m, &cfg, &mut cache, None).unwrap();
        verify_module(&m).expect("extracted write_char dispatcher IR must verify");

        let disp = m.defined_func(fid).unwrap();
        assert!(
            !disp
                .insts
                .iter()
                .any(|i| matches!(i.op, Opcode::Call | Opcode::Invoke)),
            "write_char fast dispatcher must be 0-call frameless leaf"
        );
        assert!(
            m.functions
                .iter()
                .any(|f| f.name == "real_string_write_char.__wz_slow_body")
        );
    }

    fn has_live_op(f: &wz_ir::Function, op: Opcode) -> bool {
        (0..f.blocks.len()).flat_map(|bi| f.block_insts(BlockId::from_usize(bi))).any(|i| f.insts[i.index()].op == op)
    }

    #[test]
    fn hot_split_extracts_non_eh_cold_branch_from_eh_function() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern("rust_eh_personality", Signature::new(vec![], vec![TypeId::I32], CallingConv::C));
        let may_throw = mb.declare_extern("may_throw", Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust));
        let fid = mb.declare_function("eh_with_cold_branch", vec![TypeId::I64, TypeId::I1], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (x, is_cold) = (fb.param(0), fb.param(1));
            let [bb0, bb_cold, bb_norm, bb_pad, bb_merge] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut pre = x;
            for _ in 0..20 { pre = fb.add(pre, c1); }
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(is_cold, bb_cold, bb_norm);
            fb.switch_to_block(bb_cold);
            fb.set_block_cold(bb_cold, true);
            let mut cv = pre;
            for _ in 0..45 { cv = fb.add(cv, c1); }
            fb.jump(bb_merge);
            fb.switch_to_block(bb_norm);
            let (_, nv) = fb.invoke(may_throw, &[pre], TypeId::I64, bb_merge, bb_pad, None, None);
            fb.switch_to_block(bb_pad);
            let (_, exn) = fb.landingpad(TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(), pers, true, vec![EhClause::CatchAll]);
            fb.resume(exn);
            fb.switch_to_block(bb_merge);
            let (_, res) = fb.phi(TypeId::I64, &[(bb_cold, cv), (bb_norm, nv.unwrap())]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
        verify_module(&m).unwrap();
        let run_case = |module: &wz_ir::Module, x: i64, cold: bool| {
            let mut interp = Interpreter::new(module, InterpConfig::default());
            let h: ExternHandler = |_, args| {
                let v = args[0].as_i64().unwrap();
                if v == 999 { Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 7 }) } else { Ok(ExternAction::Return(vec![InterpValue::i64(v + 100)])) }
            };
            interp.register_extern("may_throw", h);
            interp.run(fid, &[InterpValue::i64(x), InterpValue::bool_val(cold)]).unwrap()
        };
        let inputs = [(10, false), (10, true), (979, false)];
        let before: Vec<_> = inputs.iter().map(|&(x, c)| run_case(&m, x, c)).collect();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        assert_eq!(HotFastPathSplitPass.run(&mut m, &cfg, &mut AnalysisCache::new(), None).unwrap(), PreservedAnalyses::NONE);
        verify_module(&m).unwrap();
        verify_cold_fragment_invariants(&m).unwrap();
        assert_eq!(m.functions.len(), 2);
        let caller = m.defined_func(fid).unwrap();
        assert!(caller.meta.personality == Some(pers) && has_live_op(caller, Opcode::Invoke) && has_live_op(caller, Opcode::LandingPad) && has_live_op(caller, Opcode::Resume));
        let helper = m.functions.iter().find(|f| f.name.contains(".__wz_cold_")).unwrap();
        assert!(helper.meta.cold && helper.meta.no_inline && helper.meta.personality.is_none() && !has_live_op(helper, Opcode::Invoke));
        for (&(x, c), exp) in inputs.iter().zip(&before) {
            let after = run_case(&m, x, c);
            assert_eq!((&after.status, after.memory_digest), (&exp.status, exp.memory_digest));
        }
    }

    #[test]
    fn hot_split_never_extracts_cold_invoke_landingpad() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern("rust_eh_personality", Signature::new(vec![], vec![TypeId::I32], CallingConv::C));
        let may_throw = mb.declare_extern("may_throw", Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust));
        let fid = mb.declare_function("invoke_cold_landingpad", vec![TypeId::I64, TypeId::I1], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (x, flag) = (fb.param(0), fb.param(1));
            let [bb0, bb_norm, bb_pad, bb_clean_a, bb_clean_b, bb_res] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let mut pre = x;
            for _ in 0..20 { pre = fb.add(pre, c1); }
            let _ = fb.invoke(may_throw, &[pre], TypeId::VOID, bb_norm, bb_pad, None, None);
            fb.switch_to_block(bb_norm);
            fb.ret(&[pre]);
            fb.switch_to_block(bb_pad);
            fb.set_block_cold(bb_pad, true);
            let (_, exn) = fb.landingpad(TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(), pers, true, vec![EhClause::CatchAll]);
            fb.branch(flag, bb_clean_a, bb_clean_b);
            fb.switch_to_block(bb_clean_a);
            fb.set_block_cold(bb_clean_a, true);
            let mut acc = pre;
            for _ in 0..45 { acc = fb.add(acc, c1); }
            let _ = acc;
            fb.jump(bb_res);
            fb.switch_to_block(bb_clean_b);
            fb.set_block_cold(bb_clean_b, true);
            fb.jump(bb_res);
            fb.switch_to_block(bb_res);
            fb.resume(exn);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.personality = Some(pers);
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        assert_eq!(HotFastPathSplitPass.run(&mut m, &cfg, &mut AnalysisCache::new(), None).unwrap(), PreservedAnalyses::ALL);
        assert_eq!(m.functions.len(), 1);
        verify_module(&m).unwrap();
    }

    #[test]
    fn extracts_switch_dispatched_leaf_arms_and_preserves_semantics() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let heavy_callee = mb.declare_function("decode_chunked_helper", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(heavy_callee);
            let p0 = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (c3, c7) = (fb.const_int(TypeId::I64, 3), fb.const_int(TypeId::I64, 7));
            let p = fb.mul(p0, c3);
            let r = fb.add(p, c7);
            fb.ret(&[r]);
            fb.finish();
        }
        let fid = mb.declare_function("decode_switch_like", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let (tag, val) = (fb.param(0), fb.param(1));
            let [bb0, bb_light, bb_heavy, bb_def, bb_ret] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(bb0);
            let (c1, c10) = (fb.const_int(TypeId::I64, 1), fb.const_int(TypeId::I64, 10));
            fb.switch(tag, bb_def, vec![(0, bb_light), (1, bb_heavy)]);
            fb.switch_to_block(bb_light);
            let lv = fb.add(val, c10);
            fb.jump(bb_ret);
            fb.switch_to_block(bb_heavy);
            let mut acc = val;
            for _ in 0..20 { acc = fb.add(acc, c1); }
            let hv = fb.call(heavy_callee, &[acc], TypeId::I64, None, None).unwrap();
            fb.jump(bb_ret);
            fb.switch_to_block(bb_def);
            let dv = fb.add(val, c1);
            fb.jump(bb_ret);
            fb.switch_to_block(bb_ret);
            let (_, out) = fb.phi(TypeId::I64, &[(bb_light, lv), (bb_heavy, hv), (bb_def, dv)]);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cases = [[0, 5], [1, 5], [2, 5], [99, 5]];
        let before: Vec<_> = cases.iter().map(|&[t, v]| Interpreter::new(&m, InterpConfig::default()).run(fid, &[InterpValue::i64(t), InterpValue::i64(v)]).unwrap()).collect();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        FastTailDispatchPass.run(&mut m, &cfg, &mut AnalysisCache::new(), None).unwrap();
        verify_module(&m).expect("extracted switch dispatcher IR must verify");
        let slow = m.functions.iter().find(|f| f.name == "decode_switch_like.__wz_slow_body").expect("slow body clone must exist");
        assert!(slow.meta.no_inline);
        let disp = m.defined_func(fid).unwrap();
        assert_eq!(disp.insts[disp.blocks[0].last_inst.index()].op, Opcode::Switch);
        assert!(!has_live_op(disp, Opcode::Call) && !has_live_op(disp, Opcode::Invoke));
        assert!(disp.insts.iter().any(|i| i.op == Opcode::TailCall && disp.aux_calls[i.aux as usize].target == CallTarget::Direct(slow.id)));
        for (&[t, v], exp) in cases.iter().zip(&before) {
            let after = Interpreter::new(&m, InterpConfig::default()).run(fid, &[InterpValue::i64(t), InterpValue::i64(v)]).unwrap();
            assert_eq!((&after.status, after.memory_digest), (&exp.status, exp.memory_digest));
        }
    }
}
