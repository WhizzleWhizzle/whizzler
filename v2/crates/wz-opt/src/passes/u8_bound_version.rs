//! IV-agnostic preheader versioning for bounded (`u8` / masked `<= 511`) slice bounds checks.

use super::*;
use crate::analysis::Tier;

const MAX_U8_BLOCKS: usize = 24;
const MAX_U8_INSTS: u32 = 160;
const MAX_U8_BOUND: u64 = 511;

enum BoundGuard {
    /// `len > max_off` and (if `base` is `Some(b)`) `b < len - max_off`.
    U8Base { base: Option<ValueId>, len: ValueId, ty: TypeId, max_off: u64 },
    /// Counted IV `iv < end` -> `end <= len` (plus `start < end` when bottom-tested).
    RangeEnd { start: Option<ValueId>, end: ValueId, len: ValueId, ty: TypeId },
}

struct IvBound {
    iv: ValueId,
    end: ValueId,
    ty: TypeId,
    start_guard: Option<ValueId>,
    dom_bb: Option<BlockId>,
}

struct MatchedU8Check {
    branch_bb: BlockId,
    hot_succ: BlockId,
    guard: BoundGuard,
}

struct U8VersionPlan {
    ph: BlockId,
    hdr: BlockId,
    loop_blocks: Vec<BlockId>,
    checks: Vec<MatchedU8Check>,
    retained_exits: FxHashSet<(BlockId, BlockId)>,
    retained_exit_targets: Vec<BlockId>,
    exit_uses: Vec<(BlockId, ValueId, Vec<ExitUse>)>,
    exit_loop_preds: FxHashMap<BlockId, Vec<BlockId>>,
}

pub(super) fn try_version_u8_bounds(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
    orig_blocks: usize,
    claimed: &mut FxHashSet<BlockId>,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
    {
        return false;
    }
    let mut changed = false;
    for _ in 0..orig_blocks {
        if analyses.loop_forest(func).loops.is_empty() {
            break;
        }
        let plan = {
            let (cfg_info, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
            loops.loops.iter().rev().find_map(|lp| {
                if !lp.children.is_empty()
                    || lp.header.index() >= orig_blocks
                    || claimed.contains(&lp.header)
                {
                    return None;
                }
                analyze(func, cfg_info, dom, lp, tiers, cfg)
            })
        };
        let Some(p) = plan else { break };
        claimed.insert(p.hdr);
        apply(func, &p);
        func.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

fn as_add_ops(func: &Function, v: ValueId) -> Option<(ValueId, ValueId)> {
    let m = func.value_meta(v).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
        Opcode::ExtractResult if inst.aux == 0 && !ops.is_empty() => {
            let am = func
                .value_meta(ValueId::new(ops[0]))
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
            let ai = func.insts[am.def as usize];
            let aops = func.inst_raw_operands(&ai);
            (ai.op == Opcode::AddOverflow && aops.len() >= 2)
                .then(|| (ValueId::new(aops[0]), ValueId::new(aops[1])))
        }
        _ => None,
    }
}

/// Proves unsigned `0 <= v <= M` (`M <= 511`); never accepts `SExt`.
fn bounded_u_offset(func: &Function, v: ValueId, depth: u8) -> Option<u64> {
    if depth >= 4 {
        return None;
    }
    let m = func.value_meta(v).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            match func.value_type(src)? {
                TypeId::I1 => Some(1),
                TypeId::I8 => Some(bounded_u_offset(func, src, depth + 1).unwrap_or(255).min(255)),
                _ => None,
            }
        }
        Opcode::And if ops.len() >= 2 => [ops[1], ops[0]].into_iter().find_map(|r| {
            const_int_of(func, ValueId::new(r)).filter(|&(c, _)| c <= 255).map(|(c, _)| c as u64)
        }),
        _ => {
            if func.value_type(v).and_then(|t| t.int_bits()).unwrap_or(0) < 16 {
                return None;
            }
            let (a, b) = if inst.op == Opcode::Or && ops.len() >= 2 {
                (ValueId::new(ops[0]), ValueId::new(ops[1]))
            } else {
                as_add_ops(func, v)?
            };
            [(a, b), (b, a)].into_iter().find_map(|(x, y)| {
                let (c, _) = const_int_of(func, y)?;
                let bm = bounded_u_offset(func, x, depth + 1)?;
                (c <= u128::from(MAX_U8_BOUND) && bm.saturating_add(c as u64) <= MAX_U8_BOUND)
                    .then_some(bm + c as u64)
            })
        }
    }
}

fn match_inv_base(
    func: &Function,
    other: ValueId,
    m: u64,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<(Option<ValueId>, u64)> {
    if let Some((c, _)) = const_int_of(func, other)
        && c <= u128::from(MAX_U8_BOUND)
        && m.saturating_add(c as u64) <= MAX_U8_BOUND
    {
        return Some((None, m + c as u64));
    }
    if let Some((a, b)) = as_add_ops(func, other) {
        for (base, cval) in [(a, b), (b, a)] {
            if let Some((c, _)) = const_int_of(func, cval)
                && c <= u128::from(MAX_U8_BOUND)
                && m.saturating_add(c as u64) <= MAX_U8_BOUND
                && !loop_defs.contains(&base)
            {
                return Some((Some(base), m + c as u64));
            }
        }
    }
    (!loop_defs.contains(&other)).then_some((Some(other), m))
}

fn match_cold_u8_check(
    func: &Function,
    branch_bb: BlockId,
    cond: ValueId,
    hot_succ: BlockId,
    hot_on_true: bool,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<MatchedU8Check> {
    let cm = func.value_meta(cond).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let mut pred = ICmpPred::from_u16(ci.aux)?;
    if !hot_on_true {
        pred = invert_icmp(pred);
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(*cops.first()?), ValueId::new(*cops.get(1)?));
    let (idx_v, len_v) = match pred {
        ICmpPred::Ult => (cl, cr),
        ICmpPred::Ugt => (cr, cl),
        _ => return None,
    };
    if loop_defs.contains(&len_v) {
        return None;
    }
    let ty = func.value_type(len_v)?;
    if !matches!(ty, TypeId::I32 | TypeId::I64) || func.value_type(idx_v) != Some(ty) {
        return None;
    }
    let (base, max_off) = as_add_ops(func, idx_v)
        .and_then(|(a, b)| {
            [(a, b), (b, a)].into_iter().find_map(|(bc, xc)| {
                let m = bounded_u_offset(func, xc, 0)?;
                match_inv_base(func, bc, m, loop_defs)
            })
        })
        .or_else(|| bounded_u_offset(func, idx_v, 0).map(|m| (None, m)))?;
    if base.is_some_and(|b| func.value_type(b) != Some(ty)) {
        return None;
    }
    Some(MatchedU8Check {
        branch_bb,
        hot_succ,
        guard: BoundGuard::U8Base { base, len: len_v, ty, max_off },
    })
}

/// Collects counted `+1`-stepping integer IV bounds from non-cold loop exit branches.
fn collect_counted_iv_bounds(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    ph: BlockId,
    loop_set: &FxHashSet<BlockId>,
    loop_defs: &FxHashSet<ValueId>,
) -> Vec<IvBound> {
    let hdr = lp.header;
    let mut phis: Vec<(ValueId, ValueId, ValueId, TypeId)> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let Some(ty) = func.value_type(inst.result) else {
            continue;
        };
        if !matches!(ty, TypeId::I32 | TypeId::I64) {
            continue;
        }
        let mut back_step = None;
        let mut iv_start = None;
        let mut ok = true;
        for (pred, v) in func.phi_incomings(&inst) {
            if !loop_set.contains(&pred) {
                if pred == ph && !loop_defs.contains(&v) && iv_start.is_none() {
                    iv_start = Some(v);
                } else {
                    ok = false;
                    break;
                }
                continue;
            }
            let Some((a, b)) = as_add_ops(func, v) else {
                ok = false;
                break;
            };
            let is_step1 = (a == inst.result && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == inst.result && const_int_of(func, a).is_some_and(|(c, _)| c == 1));
            if !is_step1 {
                ok = false;
                break;
            }
            if let Some(prev) = back_step && prev != v {
                ok = false;
                break;
            }
            back_step = Some(v);
        }
        if ok && let (Some(start_v), Some(step_v)) = (iv_start, back_step) {
            phis.push((inst.result, start_v, step_v, ty));
        }
    }
    if phis.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &bb in &lp.blocks {
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        let (cond, bt, bf) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
        let (t_in, f_in) = (loop_set.contains(&bt), loop_set.contains(&bf));
        if t_in == f_in {
            continue;
        }
        let (out_bb, in_bb) = if t_in { (bf, bt) } else { (bt, bf) };
        if is_cold_terminal_block(func, out_bb, loop_set) {
            continue;
        }
        let Some(cm) = func.value_meta(cond).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM)) else {
            continue;
        };
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(mut pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        if !t_in {
            pred = invert_icmp(pred);
        }
        let cops = func.inst_raw_operands(&ci);
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        for &(iv, start_v, step_v, ty) in &phis {
            let (bound, is_step) = match pred {
                ICmpPred::Ult if cl == iv => (Some(cr), false),
                ICmpPred::Ult if cl == step_v => (Some(cr), true),
                ICmpPred::Ugt if cr == iv => (Some(cl), false),
                ICmpPred::Ugt if cr == step_v => (Some(cl), true),
                _ => (None, false),
            };
            if let Some(end_v) = bound && !loop_defs.contains(&end_v) && func.value_type(end_v) == Some(ty) {
                if !is_step {
                    if cfg_info.preds(in_bb) == [bb] {
                        out.push(IvBound { iv, end: end_v, ty, start_guard: None, dom_bb: Some(in_bb) });
                    }
                } else if lp.latches.as_slice() == [bb] {
                    out.push(IvBound { iv, end: end_v, ty, start_guard: Some(start_v), dom_bb: None });
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn match_counted_iv_check(
    func: &Function,
    dom: &DomTree,
    branch_bb: BlockId,
    cond: ValueId,
    hot_succ: BlockId,
    hot_on_true: bool,
    iv_bounds: &[IvBound],
    loop_defs: &FxHashSet<ValueId>,
) -> Option<MatchedU8Check> {
    if iv_bounds.is_empty() {
        return None;
    }
    let cm = func.value_meta(cond).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let mut pred = ICmpPred::from_u16(ci.aux)?;
    if !hot_on_true {
        pred = invert_icmp(pred);
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(*cops.first()?), ValueId::new(*cops.get(1)?));
    let (idx_v, len_v) = match pred {
        ICmpPred::Ult => (cl, cr),
        ICmpPred::Ugt => (cr, cl),
        _ => return None,
    };
    if loop_defs.contains(&len_v) {
        return None;
    }
    let bound = iv_bounds.iter().find(|b| {
        b.iv == idx_v
            && func.value_type(len_v) == Some(b.ty)
            && b.dom_bb.is_none_or(|d| dom.dominates(d, branch_bb))
    })?;
    Some(MatchedU8Check {
        branch_bb,
        hot_succ,
        guard: BoundGuard::RangeEnd {
            start: bound.start_guard,
            end: bound.end,
            len: len_v,
            ty: bound.ty,
        },
    })
}

fn analyze(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<U8VersionPlan> {
    if lp.blocks.is_empty() || lp.blocks.len() > MAX_U8_BLOCKS || lp.latches.is_empty() {
        return None;
    }
    let hdr = lp.header;
    if !dom.dominates(hdr, hdr) {
        return None;
    }
    let tier = tiers.tier(hdr);
    let orig_insts: u32 = lp.blocks.iter().map(|&b| func.block_insts(b).count() as u32).sum();
    let est = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    if orig_insts == 0
        || orig_insts > MAX_U8_INSTS
        || !allow_loop_expansion(cfg.level, tier, est, est.saturating_mul(2))
    {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let ext_preds: Vec<BlockId> =
        cfg_info.preds(hdr).iter().copied().filter(|p| !loop_set.contains(p)).collect();
    if ext_preds.len() != 1 {
        return None;
    }
    let ph = ext_preds[0];
    let ph_term = func.blocks[ph.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(func.insts[ph_term.index()].op, Opcode::Jump | Opcode::Branch)
        || lp.blocks.iter().any(|&b| b != hdr && cfg_info.preds(b).iter().any(|p| !loop_set.contains(p)))
    {
        return None;
    }
    let mut loop_defs = FxHashSet::default();
    let mut loop_calls = 0usize;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Call {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                if !matches!(cd.target, wz_ir::CallTarget::Direct(_)) || cd.funclet.is_some() {
                    return None;
                }
                loop_calls += 1;
            } else if matches!(
                inst.op,
                Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke
                    | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::LandingPad | Opcode::Resume
                    | Opcode::CatchSwitch | Opcode::CatchPad | Opcode::CleanupPad
                    | Opcode::CatchRet | Opcode::CleanupRet | Opcode::Switch
            ) {
                return None;
            }
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
        }
    }
    if func.aux_calls.len() + loop_calls >= u16::MAX as usize {
        return None;
    }
    let iv_bounds = collect_counted_iv_bounds(func, cfg_info, lp, ph, &loop_set, &loop_defs);
    let mut checks = Vec::new();
    let mut retained_exits = FxHashSet::default();
    let mut retained_exit_targets = Vec::new();
    let mut has_normal_exit = false;
    let mut record_retained = |src: BlockId, dst: BlockId| {
        if retained_exits.insert((src, dst)) && !retained_exit_targets.contains(&dst) {
            retained_exit_targets.push(dst);
        }
    };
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
                    if !is_cold_terminal_block(func, dst, &loop_set) {
                        has_normal_exit = true;
                    }
                    record_retained(bb, dst);
                }
            }
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&ti);
                let (cond, bt, bf) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
                let (t_in, f_in) = (loop_set.contains(&bt), loop_set.contains(&bf));
                if t_in && f_in {
                    continue;
                }
                if !t_in && !f_in {
                    return None;
                }
                let (out_bb, in_bb, hot_t) = if t_in { (bf, bt, true) } else { (bt, bf, false) };
                if is_cold_terminal_block(func, out_bb, &loop_set) {
                    if let Some(chk) = match_cold_u8_check(func, bb, cond, in_bb, hot_t, &loop_defs)
                        .or_else(|| match_counted_iv_check(func, dom, bb, cond, in_bb, hot_t, &iv_bounds, &loop_defs))
                    {
                        checks.push(chk);
                    } else {
                        record_retained(bb, out_bb);
                    }
                } else {
                    has_normal_exit = true;
                    record_retained(bb, out_bb);
                }
            }
            _ => return None,
        }
    }
    if checks.len() < if tier == Tier::Hot { 1 } else { 2 } || !has_normal_exit {
        return None;
    }
    let lcssa_ok: Vec<BlockId> = retained_exit_targets
        .iter()
        .copied()
        .filter(|&eb| cfg_info.preds(eb).iter().all(|p| loop_set.contains(p)))
        .collect();
    let mut reached = vec![false; func.blocks.len()];
    let mut work = Vec::new();
    for &eb in &retained_exit_targets {
        if !reached[eb.index()] {
            reached[eb.index()] = true;
            work.push(eb);
        }
    }
    while let Some(bb) = work.pop() {
        for &s in cfg_info.succs(bb) {
            if !reached[s.index()] && !loop_set.contains(&s) {
                reached[s.index()] = true;
                work.push(s);
            }
        }
    }
    let mut uses_map: FxHashMap<(BlockId, ValueId), Vec<ExitUse>> = FxHashMap::default();
    let owner_of = |site: BlockId| -> Option<BlockId> {
        let mut hit = None;
        for &eb in &lcssa_ok {
            if dom.dominates(eb, site) {
                if hit.is_some() {
                    return None;
                }
                hit = Some(eb);
            }
        }
        hit
    };
    for (bi, &r) in reached.iter().enumerate() {
        if !r {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let is_ret_tgt = retained_exit_targets.contains(&bb);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let (inputs, _) = func.inst_raw_operands(inst).as_chunks::<2>();
                for (i, &[pr, vr]) in inputs.iter().enumerate() {
                    let (pred, v) = (BlockId::new(pr), ValueId::new(vr));
                    if is_ret_tgt && loop_set.contains(&pred) {
                        continue;
                    }
                    if reached[pred.index()] && loop_defs.contains(&v) {
                        uses_map.entry((owner_of(pred)?, v)).or_default().push(ExitUse::PhiInput(iid, i));
                    }
                }
                continue;
            }
            let mut esc = Vec::new();
            for_each_inst_value_use(func, inst, |v| {
                if loop_defs.contains(&v) && !esc.contains(&v) {
                    esc.push(v);
                }
            });
            if !esc.is_empty() {
                let eb = owner_of(bb)?;
                for v in esc {
                    uses_map.entry((eb, v)).or_default().push(ExitUse::Inst(iid));
                }
            }
        }
    }
    let mut exit_uses: Vec<(BlockId, ValueId, Vec<ExitUse>)> =
        uses_map.into_iter().map(|((eb, v), u)| (eb, v, u)).collect();
    exit_uses.sort_by_key(|&(eb, v, _)| (eb.raw(), v.raw()));
    let mut exit_loop_preds = FxHashMap::default();
    for &(eb, _, _) in &exit_uses {
        exit_loop_preds.entry(eb).or_insert_with(|| cfg_info.preds(eb).to_vec());
    }
    Some(U8VersionPlan {
        ph,
        hdr,
        loop_blocks: lp.blocks.clone(),
        checks,
        retained_exits,
        retained_exit_targets,
        exit_uses,
        exit_loop_preds,
    })
}

fn apply(func: &mut Function, p: &U8VersionPlan) {
    let check_map: FxHashMap<BlockId, BlockId> =
        p.checks.iter().map(|c| (c.branch_bb, c.hot_succ)).collect();
    let (guard_bb, slow_bridge) = (func.create_block(), func.create_block());
    func.blocks[guard_bb.index()].region = func.blocks[p.ph.index()].region;
    func.blocks[slow_bridge.index()].region = func.blocks[p.ph.index()].region;
    func.blocks[slow_bridge.index()].cold = true;
    func.branch_weights.push((guard_bb, 2000, 1));

    let mut block_map = FxHashMap::default();
    for &bb in &p.loop_blocks {
        let fbb = func.create_block();
        func.blocks[fbb.index()].cold = func.blocks[bb.index()].cold;
        func.blocks[fbb.index()].region = func.blocks[bb.index()].region;
        block_map.insert(bb, fbb);
    }
    let fast_hdr = block_map[&p.hdr];
    replace_terminator_target(func, p.ph, p.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.hdr, p.ph, slow_bridge);
    append_void(func, slow_bridge, Opcode::Jump, &[p.hdr.raw()]);

    let mut u8_guards: Vec<(Option<ValueId>, ValueId, TypeId, u64)> = Vec::new();
    let mut range_guards: Vec<(Option<ValueId>, ValueId, ValueId, TypeId)> = Vec::new();
    for c in &p.checks {
        match c.guard {
            BoundGuard::U8Base { base, len, ty, max_off } => {
                if let Some(e) = u8_guards.iter_mut().find(|g| g.0 == base && g.1 == len && g.2 == ty) {
                    e.3 = e.3.max(max_off);
                } else {
                    u8_guards.push((base, len, ty, max_off));
                }
            }
            BoundGuard::RangeEnd { start, end, len, ty } => {
                if !range_guards.contains(&(start, end, len, ty)) {
                    range_guards.push((start, end, len, ty));
                }
            }
        }
    }
    let mut ok: Option<ValueId> = None;
    for (base, len, ty, max_off) in u8_guards {
        let cm = append_const(func, guard_bb, ty, u128::from(max_off));
        let len_ok = append_val(func, guard_bb, Opcode::ICmp, TypeId::I1, &[len.raw(), cm.raw()], ICmpPred::Ugt as u16);
        let cond = if let Some(bv) = base {
            let lim = append_val(func, guard_bb, Opcode::Sub, ty, &[len.raw(), cm.raw()], 0);
            let bok = append_val(func, guard_bb, Opcode::ICmp, TypeId::I1, &[bv.raw(), lim.raw()], ICmpPred::Ult as u16);
            append_val(func, guard_bb, Opcode::And, TypeId::I1, &[len_ok.raw(), bok.raw()], 0)
        } else {
            len_ok
        };
        ok = Some(match ok {
            None => cond,
            Some(prev) => append_val(func, guard_bb, Opcode::And, TypeId::I1, &[prev.raw(), cond.raw()], 0),
        });
    }
    for (start, end, len, _) in range_guards {
        let end_ok = append_val(func, guard_bb, Opcode::ICmp, TypeId::I1, &[end.raw(), len.raw()], ICmpPred::Ule as u16);
        let cond = if let Some(sv) = start {
            let start_ok = append_val(func, guard_bb, Opcode::ICmp, TypeId::I1, &[sv.raw(), end.raw()], ICmpPred::Ult as u16);
            append_val(func, guard_bb, Opcode::And, TypeId::I1, &[start_ok.raw(), end_ok.raw()], 0)
        } else {
            end_ok
        };
        ok = Some(match ok {
            None => cond,
            Some(prev) => append_val(func, guard_bb, Opcode::And, TypeId::I1, &[prev.raw(), cond.raw()], 0),
        });
    }
    append_void(func, guard_bb, Opcode::Branch, &[ok.unwrap().raw(), fast_hdr.raw(), slow_bridge.raw()]);

    let mut val_map = FxHashMap::default();
    let mut cloned = Vec::new();
    for &bb in &p.loop_blocks {
        let (fbb, term_id) = (block_map[&bb], func.blocks[bb.index()].last_inst);
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let orig = func.insts[iid.index()];
            if iid == term_id
                && let Some(&hot_succ) = check_map.get(&bb)
            {
                let stub = Inst { op: Opcode::Jump, flags: InstFlags::NONE, result: ValueId::INVALID, aux: 0, ..orig };
                cloned.push((fbb, stub, vec![hot_succ.raw()]));
                continue;
            }
            let raw_ops = func.inst_raw_operands(&orig).to_vec();
            let mut ni = orig;
            if orig.op == Opcode::Call {
                let cd = func.aux_calls[orig.aux as usize].clone();
                ni.aux = func.aux_calls.len() as u16;
                func.aux_calls.push(cd);
            }
            if orig.result.is_valid() {
                let ty = func.value_type(orig.result).unwrap();
                let flags = func.values[orig.result.index()].flags;
                let nv = func.alloc_value(func.insts.len() as u32, ty, flags);
                val_map.insert(orig.result, nv);
                ni.result = nv;
            }
            cloned.push((fbb, ni, raw_ops));
        }
    }
    let rv = |v: ValueId| val_map.get(&v).copied().unwrap_or(v);
    let rb = |b: BlockId| block_map.get(&b).copied().unwrap_or(b);
    for (fbb, mut inst, mut raw_ops) in cloned {
        if !matches!(inst.op, Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec) {
            match inst.op {
                Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal | Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::Trap
                | Opcode::Unreachable | Opcode::Fence => {}
                Opcode::Phi => {
                    for pair in raw_ops.as_chunks_mut::<2>().0 {
                        let pred = BlockId::new(pair[0]);
                        pair[0] = if fbb == fast_hdr && pred == slow_bridge { guard_bb } else { rb(pred) }.raw();
                        pair[1] = rv(ValueId::new(pair[1])).raw();
                    }
                }
                Opcode::Jump => {
                    if let Some(w) = raw_ops.first_mut() { *w = rb(BlockId::new(*w)).raw(); }
                }
                Opcode::Branch => {
                    if raw_ops.len() >= 3 {
                        raw_ops[0] = rv(ValueId::new(raw_ops[0])).raw();
                        raw_ops[1] = rb(BlockId::new(raw_ops[1])).raw();
                        raw_ops[2] = rb(BlockId::new(raw_ops[2])).raw();
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    if let Some(w) = raw_ops.first_mut() { *w = rv(ValueId::new(*w)).raw(); }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    for w in raw_ops.iter_mut().take(2) { *w = rv(ValueId::new(*w)).raw(); }
                }
                Opcode::Memcpy | Opcode::Memmove | Opcode::Memset | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait | Opcode::VecMaskedLoad | Opcode::VecMaskedStore => {
                    for w in raw_ops.iter_mut().take(3) { *w = rv(ValueId::new(*w)).raw(); }
                }
                _ => for w in &mut raw_ops { *w = rv(ValueId::new(*w)).raw(); },
            }
            let (s, l) = func.push_operands(&raw_ops);
            inst.ops_start = s;
            inst.ops_len = l;
        }
        let actual_iid = func.append_inst(fbb, inst);
        if inst.result.is_valid() {
            func.values[inst.result.index()].def = actual_iid.raw();
        }
    }
    for &eb in &p.retained_exit_targets {
        let phis: Vec<InstId> = func.block_insts(eb).take_while(|&id| func.insts[id.index()].op == Opcode::Phi).collect();
        for phi_id in phis {
            for (pred, orig_v) in func.phi_incomings(&func.insts[phi_id.index()]) {
                if p.retained_exits.contains(&(pred, eb)) {
                    add_phi_incoming(func, phi_id, block_map[&pred], rv(orig_v));
                }
            }
        }
    }
    for (eb, orig_v, users) in &p.exit_uses {
        let ty = func.value_type(*orig_v).unwrap();
        let fast_v = rv(*orig_v);
        let preds = &p.exit_loop_preds[eb];
        let mut incs = Vec::with_capacity(preds.len() * 2);
        for &sp in preds {
            incs.push((sp, *orig_v));
            if p.retained_exits.contains(&(sp, *eb)) {
                incs.push((block_map[&sp], fast_v));
            }
        }
        let merged = insert_phi_at_top(func, *eb, ty, &incs);
        for &u in users {
            match u {
                ExitUse::Inst(iid) => { replace_use_in_inst(func, iid, *orig_v, merged); }
                ExitUse::PhiInput(iid, i) => {
                    let (start, _) = operand_pool_span(func, &func.insts[iid.index()]);
                    func.operand_pool[start + 2 * i + 1] = merged.raw();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashSet;
    use wz_ir::{
        BlockId, CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        TargetSpec, TrapCode, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::super::LoopBceVersionPass;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::{DseAdcePass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn versions_ptr_iv_u8_bounds_and_preserves_wraparound_oob() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "scan_trans",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (base, len, n) = (fb.param(0), fb.param(1), fb.param(2));
            let (inp, trans) = (fb.create_slot(16, 8), fb.create_slot(512, 8));
            let (entry, hdr, b0, b1, b2, panic_bb, exit_bb) = (
                fb.create_block(), fb.create_block(), fb.create_block(), fb.create_block(),
                fb.create_block(), fb.create_block(), fb.create_block(),
            );
            fb.switch_to_block(entry);
            let (inp_p, trans_p) = (fb.addr_of_slot(inp), fb.addr_of_slot(trans));
            let (c0, c1, c23, c512) = (
                fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 23), fb.const_int(TypeId::I64, 512),
            );
            let (c7_8, c19_8) = (fb.const_int(TypeId::I8, 7), fb.const_int(TypeId::I8, 19));
            fb.memset(trans_p, c7_8, c512, 8, false);
            let pt23 = fb.ptr_offset(trans_p, c23);
            fb.store(pt23, c19_8, 1);
            let pat = fb.const_int(TypeId::I64, 0x00_ff_02_01_00_05_04_03);
            fb.store(inp_p, pat, 8);
            let end_p = fb.ptr_offset(inp_p, n);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (pp, p) = fb.phi(TypeId::PTR, &[(entry, inp_p)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let cont = fb.icmp(ICmpPred::Ne, p, end_p);
            fb.branch(cont, b0, exit_bb);

            fb.switch_to_block(b0);
            let b = fb.load(p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let idx1 = fb.add(base, b64);
            let ok1 = fb.icmp(ICmpPred::Ult, idx1, len);
            fb.branch(ok1, b1, panic_bb);

            fb.switch_to_block(b1);
            let pt1 = fb.ptr_offset(trans_p, idx1);
            let t1 = fb.load(pt1, TypeId::I8, 1);
            let t1_64 = fb.cast(Opcode::ZExt, t1, TypeId::I64);
            let idx2 = fb.add(t1_64, base);
            let ok2 = fb.icmp(ICmpPred::Ugt, len, idx2);
            fb.branch(ok2, b2, panic_bb);

            fb.switch_to_block(b2);
            let pt2 = fb.ptr_offset(trans_p, idx2);
            let t2 = fb.load(pt2, TypeId::I8, 1);
            let t2_64 = fb.cast(Opcode::ZExt, t2, TypeId::I64);
            let acc_n = fb.add(acc, t2_64);
            let p_n = fb.ptr_offset(p, c1);
            fb.add_phi_incoming(pp, b2, p_n);
            fb.add_phi_incoming(ap, b2, acc_n);
            fb.jump(hdr);

            fb.switch_to_block(panic_bb);
            fb.trap(TrapCode::BoundsCheck);
            fb.switch_to_block(exit_bb);
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);

        let cases = [
            (16i64, 512i64, 8i64),
            (256, 512, 8),
            (257, 512, 8),
            (0, 255, 8),
            ((u64::MAX - 2) as i64, 512, 3),
            ((u64::MAX - 2) as i64, 512, 8),
        ];
        for &(b, l, n) in &cases {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(b), InterpValue::i64(l), InterpValue::i64(n)],
                InterpConfig::default(),
            )
            .expect("u8 bound versioned loop must match scalar");
            verify_module(&after).unwrap();
            let fa = after.defined_func(fid).unwrap();
            let guard_bb = fa
                .branch_weights
                .iter()
                .find_map(|&(bb, tw, fw)| (tw == 2000 && fw == 1).then_some(bb))
                .expect("expected preheader guard with (2000, 1) branch weights");
            let gt = fa.insts[fa.blocks[guard_bb.index()].last_inst.index()];
            let fast_hdr = BlockId::new(fa.inst_raw_operands(&gt)[1]);
            let (mut seen, mut work) = (FxHashSet::default(), vec![fast_hdr]);
            while let Some(bb) = work.pop() {
                if !seen.insert(bb) {
                    continue;
                }
                let ti = fa.insts[fa.blocks[bb.index()].last_inst.index()];
                assert_ne!(ti.op, Opcode::Trap, "fast loop must have 0 matched panic exits");
                if ti.op != Opcode::Return {
                    for s in fa.terminator_succs(&ti) {
                        work.push(s);
                    }
                }
            }
        }
    }

    #[test]
    fn versions_dfa_loop_with_direct_call_and_counted_haystack_bce() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let helper = mb.declare_function("rare_step", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(helper);
            let bb = b.create_block(); b.switch_to_block(bb);
            let (x, c1) = (b.param(0), b.const_int(TypeId::I64, 1));
            let r = b.add(x, c1);
            b.ret(&[r]); b.finish();
        }
        let fid = mb.declare_function(
            "dfa_with_call",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (end, hlen, tlen) = (b.param(0), b.param(1), b.param(2));
            let [entry, hdr, b1, b2, b_call, latch, panic_bb, exit_bb] = std::array::from_fn(|_| b.create_block());
            let (hs, ts) = (b.create_slot(32, 1), b.create_slot(256, 1));
            b.switch_to_block(entry);
            let (hp, tp) = (b.addr_of_slot(hs), b.addr_of_slot(ts));
            let (c0, c1, c5, z8) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 5), b.const_int(TypeId::I8, 3));
            let (c32, c256) = (b.const_int(TypeId::I64, 32), b.const_int(TypeId::I64, 256));
            b.memset(hp, z8, c32, 1, false);
            b.memset(tp, z8, c256, 1, false);
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ip, at) = b.phi(TypeId::I64, &[(entry, c0)]);
            let (ap, acc) = b.phi(TypeId::I64, &[(entry, c0)]);
            let more = b.icmp(ICmpPred::Ult, at, end);
            b.branch(more, b1, exit_bb);
            b.switch_to_block(b1);
            let h_ok = b.icmp(ICmpPred::Ult, at, hlen);
            b.branch(h_ok, b2, panic_bb);
            b.switch_to_block(b2);
            let ph = b.ptr_offset(hp, at);
            let byte = b.load(ph, TypeId::I8, 1);
            let idx = b.cast(Opcode::ZExt, byte, TypeId::I64);
            let t_ok = b.icmp(ICmpPred::Ult, idx, tlen);
            b.branch(t_ok, b_call, panic_bb);
            b.switch_to_block(b_call);
            let pt = b.ptr_offset(tp, idx);
            let tv = b.load(pt, TypeId::I8, 1);
            let tv64 = b.cast(Opcode::ZExt, tv, TypeId::I64);
            let need_call = b.icmp(ICmpPred::Eq, at, c5);
            let sum = b.add(acc, tv64);
            let called = b.call(helper, &[sum], TypeId::I64, None, None).unwrap();
            let next_acc = b.select(need_call, called, sum);
            b.jump(latch);
            b.switch_to_block(latch);
            let next_at = b.add(at, c1);
            b.add_phi_incoming(ip, latch, next_at);
            b.add_phi_incoming(ap, latch, next_acc);
            b.jump(hdr);
            b.switch_to_block(panic_bb);
            b.trap(TrapCode::BoundsCheck);
            b.switch_to_block(exit_bb);
            b.ret(&[acc]);
            b.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(LoopBceVersionPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        for &(end, hlen, tlen) in &[(8i64, 16i64, 256i64), (8, 8, 256), (8, 6, 256), (4, 16, 128)] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(end), InterpValue::i64(hlen), InterpValue::i64(tlen)],
                InterpConfig::default(),
            )
            .expect("versioned DFA loop with Call + haystack BCE must match scalar");
            verify_module(&after).unwrap();
            let fa = after.defined_func(fid).unwrap();
            assert!(fa.branch_weights.iter().any(|&(_, tw, fw)| tw == 2000 && fw == 1));
        }
    }
}
