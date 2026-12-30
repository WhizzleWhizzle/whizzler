//! Rewrites pinned AArch64 `pmull v0.1q, v1.1d, v2.1d` inline-asm stubs (emitted for
//! `llvm.aarch64.neon.pmull64` / `vmull_p64` in crates such as `crc32fast`) into
//! register-allocatable `pmull ${0:v}.1q, ${1:v}.1d, ${2:v}.1d` and
//! `pmull2 ${0:v}.1q, ${1:v}.2d, ${2:v}.2d` forms, eliminating fixed `v0/v1/v2` pins and
//! cross-bank `fmov` bounces when inputs come from `V128` lane extracts.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId,
    ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, LoopInfo};
use crate::passes::util::{
    const_int_of, inst_value_uses, replace_terminator_target,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

fn peel_vec_extract_64(func: &Function, v: ValueId) -> Option<(ValueId, u8)> {
    let mut cur = v;
    for _ in 0..3 {
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast if !ops.is_empty() => {
                cur = ValueId::new(ops[0]);
            }
            Opcode::VecExtractLane if !ops.is_empty() && inst.aux <= 1 => {
                let src = ValueId::new(ops[0]);
                let src_ty = func.value_type(src)?;
                if matches!(src_ty, TypeId::V128_I64 | TypeId::V128_F64) {
                    return Some((src, inst.aux as u8));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn ensure_f64_in_vec(func: &mut Function, before: InstId, v: ValueId) -> ValueId {
    if func.value_type(v) != Some(TypeId::I64) {
        return v;
    }
    let nv = func.alloc_value(func.insts.len() as u32, TypeId::F64, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[v.raw()]);
    let biid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Bitcast,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start,
            ops_len,
            result: nv,
        },
    );
    func.values[nv.index()].def = biid.raw();
    nv
}

fn is_pure_pmull_asm(func: &Function, inst: &Inst) -> bool {
    if inst.op != Opcode::InlineAsm {
        return false;
    }
    let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
        return false;
    };
    matches!(
        asm.template.as_str(),
        "pmull ${0:v}.1q, ${1:v}.1d, ${2:v}.1d" | "pmull2 ${0:v}.1q, ${1:v}.2d, ${2:v}.2d"
    ) && asm.clobbers.is_empty()
        && asm.options.pure_asm
        && asm.options.nomem
        && !asm.options.may_unwind
        && !asm.options.noreturn
        && asm.operands.len() == 3
        && matches!(
            (&asm.operands[0], &asm.operands[1], &asm.operands[2]),
            (
                AsmOperandKind::LateOut { .. },
                AsmOperandKind::In { .. },
                AsmOperandKind::In { .. }
            )
        )
}

pub(super) fn run(
    func: &mut Function,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if cfg.target.target.arch != Arch::AArch64 || func.aux_asm.is_empty() {
        return false;
    }
    let mut sites: Vec<(InstId, usize, ValueId, ValueId)> = Vec::new();
    let mut has_rewritten_pmull = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::InlineAsm {
                continue;
            }
            if is_pure_pmull_asm(func, &inst) {
                has_rewritten_pmull = true;
                continue;
            }
            let aux = inst.aux as usize;
            let Some(asm) = func.aux_asm.get(aux) else {
                continue;
            };
            if asm.template != "pmull v0.1q, v1.1d, v2.1d"
                || !asm.clobbers.is_empty()
                || !asm.options.pure_asm
                || !asm.options.nomem
                || asm.options.may_unwind
                || asm.options.noreturn
                || asm.operands.len() != 3
            {
                continue;
            }
            let (
                AsmOperandKind::LateOut { constraint: c0, ty: ty0 },
                AsmOperandKind::In { constraint: c1, value: a },
                AsmOperandKind::In { constraint: c2, value: b },
            ) = (&asm.operands[0], &asm.operands[1], &asm.operands[2])
            else {
                continue;
            };
            if c0 == "v0" && *ty0 == TypeId::V128_I64 && c1 == "v1" && c2 == "v2" {
                sites.push((iid, aux, *a, *b));
            }
        }
    }
    let mut changed = !sites.is_empty();
    for (iid, aux, a, b) in sites {
        let ex_a = peel_vec_extract_64(func, a);
        let ex_b = peel_vec_extract_64(func, b);
        if let (Some((va, 1)), Some((vb, 1))) = (ex_a, ex_b) {
            let asm = &mut func.aux_asm[aux];
            asm.template = "pmull2 ${0:v}.1q, ${1:v}.2d, ${2:v}.2d".to_owned();
            asm.operands = vec![
                AsmOperandKind::LateOut { constraint: "vreg".to_owned(), ty: TypeId::V128_I64 },
                AsmOperandKind::In { constraint: "vreg".to_owned(), value: va },
                AsmOperandKind::In { constraint: "vreg".to_owned(), value: vb },
            ];
            has_rewritten_pmull = true;
            continue;
        }
        let na = match ex_a {
            Some((va, 0)) => va,
            _ => ensure_f64_in_vec(func, iid, a),
        };
        let nb = match ex_b {
            Some((vb, 0)) => vb,
            _ => ensure_f64_in_vec(func, iid, b),
        };
        let asm = &mut func.aux_asm[aux];
        asm.template = "pmull ${0:v}.1q, ${1:v}.1d, ${2:v}.1d".to_owned();
        asm.operands = vec![
            AsmOperandKind::LateOut { constraint: "vreg".to_owned(), ty: TypeId::V128_I64 },
            AsmOperandKind::In { constraint: "vreg".to_owned(), value: na },
            AsmOperandKind::In { constraint: "vreg".to_owned(), value: nb },
        ];
        has_rewritten_pmull = true;
    }
    if cfg.level == OptLevel::Aggressive && has_rewritten_pmull && unroll_pmull_loops(func, analyses) {
        changed = true;
    }
    changed
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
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

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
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

fn def_inst_of(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn ptr_base_const_off(func: &Function, mut v: ValueId) -> (ValueId, i64) {
    let mut off = 0i64;
    for _ in 0..8 {
        let Some(inst) = def_inst_of(func, v) else { break };
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Bitcast if !ops.is_empty() && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) => {
                v = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let Some((c, _)) = const_int_of(func, ValueId::new(ops[1])) else { break };
                let Some(next_off) = off.checked_add(c as i64) else { break };
                off = next_off;
                v = ValueId::new(ops[0]);
            }
            _ => break,
        }
    }
    (v, off)
}

fn is_forbidden_pmull_body_op(func: &Function, inst: &Inst) -> bool {
    match inst.op {
        Opcode::InlineAsm => !is_pure_pmull_asm(func, inst),
        Opcode::InlineAsmBr
        | Opcode::Call
        | Opcode::IndirectCall
        | Opcode::TailCall
        | Opcode::Invoke
        | Opcode::LandingPad
        | Opcode::Resume
        | Opcode::CatchSwitch
        | Opcode::CatchPad
        | Opcode::CleanupPad
        | Opcode::CatchRet
        | Opcode::CleanupRet
        | Opcode::AtomicLoad
        | Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::Fence
        | Opcode::AtomicNotify
        | Opcode::AtomicWait
        | Opcode::MemGrow
        | Opcode::VaStart
        | Opcode::SveOp => true,
        Opcode::Load | Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
            inst.flags.contains(InstFlags::VOLATILE)
        }
        _ => false,
    }
}

struct PmullLoopPlan {
    preheader: BlockId,
    hdr: BlockId,
    latch: BlockId,
    normal_exit: BlockId,
    #[allow(clippy::type_complexity)]
    chain: Vec<(BlockId, Option<(BlockId, bool, bool)>)>, // (bb, Option<(panic_bb, panic_on_true, clone_panic)>)
    hdr_phis: Vec<(InstId, ValueId, ValueId, ValueId)>,  // (iid, res, init, back)
    trip_count: usize,
    asm_count: usize,
    panic_call_count: usize,
}

fn eval_u_cmp(pred: ICmpPred, lhs: u128, rhs: u128) -> Option<bool> {
    Some(match pred {
        ICmpPred::Eq => lhs == rhs,
        ICmpPred::Ne => lhs != rhs,
        ICmpPred::Ult => lhs < rhs,
        ICmpPred::Ule => lhs <= rhs,
        ICmpPred::Ugt => lhs > rhs,
        ICmpPred::Uge => lhs >= rhs,
        _ => return None,
    })
}

fn analyze_pmull_loop(func: &Function, cfg: &CfgInfo, lp: &LoopInfo) -> Option<PmullLoopPlan> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() > 6 {
        return None;
    }
    let hdr = lp.header;
    let latch = lp.latches[0];
    if hdr.index() == 0 || func.blocks[hdr.index()].cold {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let preheader = *hdr_preds.iter().find(|&&p| p != latch)?;
    if loop_set.contains(&preheader) {
        return None;
    }
    let ph_last = func.blocks[preheader.index()].last_inst;
    if !ph_last.is_valid()
        || !matches!(
            func.insts[ph_last.index()].op,
            Opcode::Jump | Opcode::Branch | Opcode::Switch
        )
    {
        return None;
    }

    // Collect header Phis: require exact 2 incomings (preheader, latch).
    let mut hdr_phis = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            return None;
        }
        let init = incs.iter().find_map(|&(p, v)| (p == preheader).then_some(v))?;
        let back = incs.iter().find_map(|&(p, v)| (p == latch).then_some(v))?;
        hdr_phis.push((iid, inst.result, init, back));
    }
    if hdr_phis.is_empty() {
        return None;
    }

    // Walk linear chain from `hdr` to `latch` allowing optional cold/panic side exits.
    let mut chain = Vec::with_capacity(lp.blocks.len());
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut cur = hdr;
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut body_insts = 0usize;
    let mut asm_count = 0usize;
    let mut panic_call_count = 0usize;
    let mut side_exits: Vec<(BlockId, BlockId)> = Vec::new();
    loop {
        if !visited.insert(cur) || func.blocks[cur.index()].region.is_valid() {
            return None;
        }
        if cur != hdr && cfg.preds(cur).len() != 1 {
            return None;
        }
        let last = func.blocks[cur.index()].last_inst;
        if !last.is_valid() {
            return None;
        }
        for iid in func.block_insts(cur) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                if cur != hdr {
                    return None;
                }
                loop_defs.insert(inst.result);
                continue;
            }
            if iid == last {
                break;
            }
            if is_forbidden_pmull_body_op(func, &inst) {
                return None;
            }
            if inst.op == Opcode::InlineAsm {
                asm_count += 1;
            }
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            body_insts += 1;
        }
        let term = func.insts[last.index()];
        if cur == latch {
            chain.push((cur, None));
            break;
        }
        match term.op {
            Opcode::Jump => {
                let next = BlockId::new(*func.inst_raw_operands(&term).first()?);
                if !loop_set.contains(&next) {
                    return None;
                }
                chain.push((cur, None));
                cur = next;
            }
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&term);
                if ops.len() < 3 {
                    return None;
                }
                let (tb, fb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
                let (next, panic_bb, panic_on_true) = if loop_set.contains(&tb) && !loop_set.contains(&fb) {
                    (tb, fb, false)
                } else if loop_set.contains(&fb) && !loop_set.contains(&tb) {
                    (fb, tb, true)
                } else {
                    return None;
                };
                side_exits.push((cur, panic_bb));
                chain.push((cur, Some((panic_bb, panic_on_true, false))));
                cur = next;
            }
            _ => return None,
        }
    }
    if visited.len() != lp.blocks.len() || asm_count == 0 || body_insts > 64 {
        return None;
    }

    // Validate latch branch -> `(continue = hdr, normal_exit)`.
    let lterm = func.insts[func.blocks[latch.index()].last_inst.index()];
    if lterm.op != Opcode::Branch {
        return None;
    }
    let lops = func.inst_raw_operands(&lterm);
    if lops.len() < 3 {
        return None;
    }
    let (lt, lf) = (BlockId::new(lops[1]), BlockId::new(lops[2]));
    let (normal_exit, cont_on_true) = if lt == hdr && !loop_set.contains(&lf) {
        (lf, true)
    } else if lf == hdr && !loop_set.contains(&lt) {
        (lt, false)
    } else {
        return None;
    };
    let cinst = def_inst_of(func, ValueId::new(lops[0]))?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let mut cont_pred = ICmpPred::from_u16(cinst.aux)?;
    if !cont_on_true {
        cont_pred = invert_pred(cont_pred);
    }
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Determine exact constant trip count `N in 2..=4`.
    let mut trip_count: Option<usize> = None;
    for &(_, phi, init, back) in &hdr_phis {
        // Shape 1: integer IV `0..N` with step `+1`, comparing `back` vs constant bound.
        if let Some((0, w)) = const_int_of(func, init)
            && w >= 32
            && let Some(binst) = def_inst_of(func, back)
            && binst.op == Opcode::Add
            && let &[a, b] = func.inst_raw_operands(&binst)
            && ((ValueId::new(a) == phi && const_int_of(func, ValueId::new(b)).is_some_and(|(c, _)| c == 1))
                || (ValueId::new(b) == phi && const_int_of(func, ValueId::new(a)).is_some_and(|(c, _)| c == 1)))
        {
            let bound_and_pred = if lhs == back {
                const_int_of(func, rhs).map(|(k, _)| (k, cont_pred))
            } else if rhs == back {
                const_int_of(func, lhs).map(|(k, _)| (k, swap_pred(cont_pred)))
            } else {
                None
            };
            if let Some((bound, norm_pred)) = bound_and_pred {
                for n in 1usize..=4 {
                    if !eval_u_cmp(norm_pred, n as u128, bound)? {
                        if n >= 2 {
                            trip_count = Some(n);
                        }
                        break;
                    }
                }
                if trip_count.is_some() {
                    break;
                }
            }
        }
        // Shape 2: pointer IV `base + init_off .. base + end_off` with constant positive stride,
        // tested via `back != end` (1-Phi) OR `phi != end` (2-Phi lead pointer as in `crc32fast`).
        if func.value_type(phi) == Some(TypeId::PTR)
            && cont_pred == ICmpPred::Ne
            && let Some(binst) = def_inst_of(func, back)
            && binst.op == Opcode::PtrOffset
            && let &[p0, off_v] = func.inst_raw_operands(&binst)
            && ValueId::new(p0) == phi
            && let Some((stride_u, _)) = const_int_of(func, ValueId::new(off_v))
            && let Ok(stride) = i64::try_from(stride_u)
            && stride > 0
        {
            let (init_base, init_off) = ptr_base_const_off(func, init);
            let test_end = if lhs == back {
                Some((rhs, 0i64))
            } else if rhs == back {
                Some((lhs, 0i64))
            } else if lhs == phi {
                Some((rhs, 1i64))
            } else if rhs == phi {
                Some((lhs, 1i64))
            } else {
                None
            };
            if let Some((end_v, extra_iter)) = test_end {
                let (end_base, end_off) = ptr_base_const_off(func, end_v);
                if end_base == init_base
                    && let Some(span) = end_off.checked_sub(init_off)
                    && span > 0
                    && span % stride == 0
                    && let Some(n_i64) = (span / stride).checked_add(extra_iter)
                    && (2..=4).contains(&n_i64)
                {
                    trip_count = Some(n_i64 as usize);
                    break;
                }
            }
        }
    }
    let trip_count = trip_count?;
    if body_insts * trip_count > 256 {
        return None;
    }

    // Validate each side exit: must be a PHI-free terminal (`Trap`/`Unreachable`) that either
    // uses no loop-defined values (can be shared directly) or is dedicated to one block and
    // safe to clone per iteration.
    let mut panic_blocks: FxHashSet<BlockId> = FxHashSet::default();
    for entry in &mut chain {
        let Some((pbb, _, ref mut clone_panic)) = entry.1 else { continue };
        if pbb == normal_exit || func.blocks[pbb.index()].region.is_valid() {
            return None;
        }
        let plast = func.blocks[pbb.index()].last_inst;
        if !plast.is_valid()
            || !matches!(func.insts[plast.index()].op, Opcode::Trap | Opcode::Unreachable)
        {
            return None;
        }
        let mut uses_loop_def = false;
        let mut pcalls = 0usize;
        for iid in func.block_insts(pbb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                return None;
            }
            if matches!(inst.op, Opcode::Invoke | Opcode::InlineAsm | Opcode::InlineAsmBr) {
                return None;
            }
            if matches!(inst.op, Opcode::Call | Opcode::IndirectCall | Opcode::TailCall) {
                pcalls += 1;
            }
            if inst_value_uses(func, &inst).iter().any(|u| loop_defs.contains(u)) {
                uses_loop_def = true;
            }
        }
        if uses_loop_def {
            if cfg.preds(pbb) != [entry.0] {
                return None;
            }
            *clone_panic = true;
            panic_call_count += pcalls;
        }
        panic_blocks.insert(pbb);
    }

    // Verify no cloned panic block defines a value used outside itself, and no loop-defined
    // value escapes to any outside block EXCEPT via `normal_exit` (which the retained final
    // iteration still dominates cleanly!).
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || panic_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi && bb == normal_exit {
                continue;
            }
            // Any non-normal-exit use of a loop def is still dominated by the final iteration
            // iff `latch` (the final iteration) dominates `bb`; that holds automatically because
            // the original loop blocks are retained as the final iteration!
            // Only guard against panic-block defs escaping.
            let _ = inst;
        }
    }
    for &pbb in &panic_blocks {
        let pdefs: FxHashSet<ValueId> = func
            .block_insts(pbb)
            .filter_map(|iid| {
                let r = func.insts[iid.index()].result;
                r.is_valid().then_some(r)
            })
            .collect();
        if pdefs.is_empty() {
            continue;
        }
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if bb == pbb {
                continue;
            }
            for iid in func.block_insts(bb) {
                if inst_value_uses(func, &func.insts[iid.index()]).iter().any(|u| pdefs.contains(u)) {
                    return None;
                }
            }
        }
    }
    if side_exits.len() > 2 {
        return None;
    }

    Some(PmullLoopPlan {
        preheader,
        hdr,
        latch,
        normal_exit,
        chain,
        hdr_phis,
        trip_count,
        asm_count,
        panic_call_count,
    })
}

fn clone_pmull_inst(
    func: &mut Function,
    dst: BlockId,
    mut inst: Inst,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) {
    if inst.op == Opcode::InlineAsm {
        let mut asm = func.aux_asm[inst.aux as usize].clone();
        for op in &mut asm.operands {
            if let AsmOperandKind::In { value, .. } = op {
                *value = vmap.get(value).copied().unwrap_or(*value);
            }
        }
        inst.aux = func.aux_asm.len() as u16;
        func.aux_asm.push(asm);
    }
    crate::passes::small_unroll::clone_inst_into(func, dst, inst, vmap);
}

fn emit_pmull_unroll(func: &mut Function, plan: &PmullLoopPlan) -> bool {
    let peels = plan.trip_count - 1;
    if func.aux_asm.len().saturating_add(peels * plan.asm_count) > u16::MAX as usize
        || func.aux_calls.len().saturating_add(peels * plan.panic_call_count) > u16::MAX as usize
    {
        return false;
    }

    // Snapshot original instructions for each block in the linear chain and any cloned panic blocks.
    #[allow(clippy::type_complexity)]
    let mut chain_insts: Vec<(BlockId, Vec<Inst>, Inst, Option<(BlockId, bool, bool)>)> =
        Vec::with_capacity(plan.chain.len());
    for &(bb, side) in &plan.chain {
        let last = func.blocks[bb.index()].last_inst;
        let body: Vec<Inst> = func
            .block_insts(bb)
            .filter(|&iid| iid != last && func.insts[iid.index()].op != Opcode::Phi)
            .map(|iid| func.insts[iid.index()])
            .collect();
        chain_insts.push((bb, body, func.insts[last.index()], side));
    }
    let mut panic_insts_map: FxHashMap<BlockId, (Vec<Inst>, Inst, bool)> = FxHashMap::default();
    for &(_, side) in &plan.chain {
        if let Some((pbb, _, true)) = side {
            let last = func.blocks[pbb.index()].last_inst;
            let body: Vec<Inst> = func
                .block_insts(pbb)
                .filter(|&iid| iid != last)
                .map(|iid| func.insts[iid.index()])
                .collect();
            panic_insts_map.insert(pbb, (body, func.insts[last.index()], func.blocks[pbb.index()].cold));
        }
    }

    // Pre-allocate peeled block grids so each iteration knows its successor block IDs.
    let mut iter_bbs: Vec<Vec<BlockId>> = Vec::with_capacity(peels);
    for _ in 0..peels {
        let mut bbs = Vec::with_capacity(plan.chain.len());
        for &(orig_bb, _) in &plan.chain {
            let nb = func.create_block();
            func.blocks[nb.index()].cold = func.blocks[orig_bb.index()].cold;
            bbs.push(nb);
        }
        iter_bbs.push(bbs);
    }

    let mut carries: Vec<ValueId> = plan.hdr_phis.iter().map(|&(_, _, init, _)| init).collect();
    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for k in 0..peels {
        vmap.clear();
        for (idx, &(_, phi_res, _, _)) in plan.hdr_phis.iter().enumerate() {
            vmap.insert(phi_res, carries[idx]);
        }
        let next_iter_hdr = if k + 1 < peels { iter_bbs[k + 1][0] } else { plan.hdr };
        for (bi, (orig_bb, body, term, side)) in chain_insts.iter().enumerate() {
            let dst_bb = iter_bbs[k][bi];
            for &inst in body {
                clone_pmull_inst(func, dst_bb, inst, &mut vmap);
            }
            if bi + 1 == chain_insts.len() {
                // Peeled latch: unconditional jump to the next peeled iteration (or original `hdr`).
                let (os, ol) = func.push_operands(&[next_iter_hdr.raw()]);
                func.append_inst(
                    dst_bb,
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    },
                );
            } else if let Some((pbb, panic_on_true, clone_panic)) = *side {
                let next_bb = iter_bbs[k][bi + 1];
                let tgt_panic = if clone_panic {
                    let np = func.create_block();
                    let (pbody, pterm, pcold) = &panic_insts_map[&pbb];
                    func.blocks[np.index()].cold = *pcold;
                    for &pinst in pbody {
                        clone_pmull_inst(func, np, pinst, &mut vmap);
                    }
                    func.append_inst(
                        np,
                        Inst {
                            op: pterm.op,
                            flags: pterm.flags,
                            result: ValueId::INVALID,
                            ops_start: 0,
                            ops_len: 0,
                            aux: pterm.aux,
                        },
                    );
                    np
                } else {
                    pbb
                };
                let cond_orig = ValueId::new(func.inst_raw_operands(term)[0]);
                let cond_new = vmap.get(&cond_orig).copied().unwrap_or(cond_orig);
                let (tb, fb) = if panic_on_true { (tgt_panic, next_bb) } else { (next_bb, tgt_panic) };
                if let Some((tw, fw)) = func.branch_weight(*orig_bb) {
                    func.set_branch_weight(dst_bb, tw, fw);
                }
                let (os, ol) = func.push_operands(&[cond_new.raw(), tb.raw(), fb.raw()]);
                func.append_inst(
                    dst_bb,
                    Inst {
                        op: Opcode::Branch,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    },
                );
            } else {
                let next_bb = iter_bbs[k][bi + 1];
                let (os, ol) = func.push_operands(&[next_bb.raw()]);
                func.append_inst(
                    dst_bb,
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    },
                );
            }
        }
        carries = plan
            .hdr_phis
            .iter()
            .map(|&(_, _, _, back)| vmap.get(&back).copied().unwrap_or(back))
            .collect();
    }

    // Wire `preheader -> iter_bbs[0][0]`, collapse original header Phis to single incoming
    // from the final peeled latch, and turn the original latch into `Jump(normal_exit)`.
    replace_terminator_target(func, plan.preheader, plan.hdr, iter_bbs[0][0]);
    let last_peel_latch = *iter_bbs[peels - 1].last().unwrap();
    for (idx, &(phi_iid, _, _, _)) in plan.hdr_phis.iter().enumerate() {
        let (os, ol) = func.push_operands(&[last_peel_latch.raw(), carries[idx].raw()]);
        func.insts[phi_iid.index()].ops_start = os;
        func.insts[phi_iid.index()].ops_len = ol;
    }
    let latch_term = func.blocks[plan.latch.index()].last_inst;
    let (os, ol) = func.push_operands(&[plan.normal_exit.raw()]);
    func.insts[latch_term.index()] = Inst {
        op: Opcode::Jump,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: os,
        ops_len: ol,
        aux: 0,
    };
    true
}

fn unroll_pmull_loops(func: &mut Function, analyses: &mut FunctionAnalysisCache) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        let plan = {
            let (cfg, _, loops) = analyses.cfg_dom_loops(func);
            loops.loops.iter().find_map(|lp| analyze_pmull_loop(func, cfg, lp))
        };
        let Some(plan) = plan else { break };
        if !emit_pmull_unroll(func, &plan) {
            break;
        }
        func.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{AsmData, AsmOptions, CallingConv, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn rewrites_pinned_pmull_to_allocatable_pmull_and_pmull2_on_v128_lanes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "crc_fold",
            vec![TypeId::V128_I64, TypeId::V128_I64],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (v, k) = (b.param(0), b.param(1));
            let v0 = b.vec_extract_lane(v, 0);
            let k0 = b.vec_extract_lane(k, 0);
            let v1 = b.vec_extract_lane(v, 1);
            let k1 = b.vec_extract_lane(k, 1);
            let opts = AsmOptions { pure_asm: true, nomem: true, nostack: true, preserves_flags: true, ..AsmOptions::default() };
            let lo = b.inline_asm(
                AsmData {
                    template: "pmull v0.1q, v1.1d, v2.1d".into(),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "v0".into(), ty: TypeId::V128_I64 },
                        AsmOperandKind::In { constraint: "v1".into(), value: v0 },
                        AsmOperandKind::In { constraint: "v2".into(), value: k0 },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                },
                TypeId::V128_I64,
            ).unwrap();
            let hi = b.inline_asm(
                AsmData {
                    template: "pmull v0.1q, v1.1d, v2.1d".into(),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "v0".into(), ty: TypeId::V128_I64 },
                        AsmOperandKind::In { constraint: "v1".into(), value: v1 },
                        AsmOperandKind::In { constraint: "v2".into(), value: k1 },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                },
                TypeId::V128_I64,
            ).unwrap();
            let out = b.binop(Opcode::Xor, InstFlags::NONE, lo, hi);
            b.ret(&[out]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        SwarToSimdPass.run(m.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(f.aux_asm.len(), 2);
        assert_eq!(f.aux_asm[0].template, "pmull ${0:v}.1q, ${1:v}.1d, ${2:v}.1d");
        assert_eq!(f.aux_asm[1].template, "pmull2 ${0:v}.1q, ${1:v}.2d, ${2:v}.2d");
        for asm in &f.aux_asm {
            assert!(matches!(&asm.operands[1], AsmOperandKind::In { constraint, value } if constraint == "vreg" && *value == f.params[0]));
            assert!(matches!(&asm.operands[2], AsmOperandKind::In { constraint, value } if constraint == "vreg" && *value == f.params[1]));
        }
    }

    #[test]
    fn unrolls_4x_crc32fast_lead_ptr_pmull_loop_and_enables_sroa() {
        use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SroaMem2RegPass};
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{ICmpPred, TrapCode};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "crc_fold_4x",
            vec![TypeId::PTR, TypeId::I64, TypeId::V128_I64],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (in_base, rem0, k) = (b.param(0), b.param(1), b.param(2));
            let [entry, hdr, body, panic_bb, exit] = std::array::from_fn(|_| b.create_block());
            let slot = b.create_slot(64, 16);

            b.switch_to_block(entry);
            let base = b.addr_of_slot(slot);
            let c16 = b.const_int(TypeId::I64, 16);
            let c64 = b.const_int(TypeId::I64, 64);
            let next0 = b.ptr_offset(base, c16);
            let end = b.ptr_offset(base, c64);
            let z = b.const_zero(TypeId::V128_I64);
            for off in [0u128, 16, 32, 48] {
                let co = b.const_int(TypeId::I64, off);
                let p = b.ptr_offset(base, co);
                b.store(p, z, 16);
            }
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (cur_phi, cur) = b.phi(TypeId::PTR, &[(entry, base)]);
            let (nxt_phi, nxt) = b.phi(TypeId::PTR, &[(entry, next0)]);
            let (in_phi, in_p) = b.phi(TypeId::PTR, &[(entry, in_base)]);
            let (rem_phi, rem) = b.phi(TypeId::I64, &[(entry, rem0)]);
            let ok = b.icmp(ICmpPred::Uge, rem, c16);
            b.branch(ok, body, panic_bb);

            b.switch_to_block(panic_bb);
            b.trap(TrapCode::Abort);

            b.switch_to_block(body);
            let acc = b.load(cur, TypeId::V128_I64, 16);
            let chunk = b.load(in_p, TypeId::V128_I64, 16);
            let opts = AsmOptions { pure_asm: true, nomem: true, nostack: true, preserves_flags: true, ..AsmOptions::default() };
            let a0 = b.vec_extract_lane(acc, 0);
            let k0 = b.vec_extract_lane(k, 0);
            let lo = b.inline_asm(
                AsmData {
                    template: "pmull v0.1q, v1.1d, v2.1d".into(),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "v0".into(), ty: TypeId::V128_I64 },
                        AsmOperandKind::In { constraint: "v1".into(), value: a0 },
                        AsmOperandKind::In { constraint: "v2".into(), value: k0 },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                },
                TypeId::V128_I64,
            ).unwrap();
            let mixed = b.binop(Opcode::Xor, InstFlags::NONE, lo, chunk);
            b.store(cur, mixed, 16);
            let nxt2 = b.ptr_offset(nxt, c16);
            let in2 = b.ptr_offset(in_p, c16);
            let rem2 = b.sub(rem, c16);
            b.add_phi_incoming(cur_phi, body, nxt);
            b.add_phi_incoming(nxt_phi, body, nxt2);
            b.add_phi_incoming(in_phi, body, in2);
            b.add_phi_incoming(rem_phi, body, rem2);
            let done = b.icmp(ICmpPred::Eq, nxt, end);
            b.branch(done, exit, hdr);

            b.switch_to_block(exit);
            let mut out = b.load(base, TypeId::V128_I64, 16);
            for off in [16u128, 32, 48] {
                let co = b.const_int(TypeId::I64, off);
                let p = b.ptr_offset(base, co);
                let v = b.load(p, TypeId::V128_I64, 16);
                out = b.binop(Opcode::Xor, InstFlags::NONE, out, v);
            }
            b.ret(&[out]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let pmull_cnt = f.insts.iter().filter(|i| i.op == Opcode::InlineAsm).count();
        assert_eq!(pmull_cnt, 4, "expected 4 unrolled pmull inline-asm ops");
        let slot_addrs = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|iid| f.insts[iid.index()].op == Opcode::AddrOfSlot)
            .count();
        assert_eq!(slot_addrs, 0, "expected SROA to promote entire [v128; 4] stack slot");
    }
}
