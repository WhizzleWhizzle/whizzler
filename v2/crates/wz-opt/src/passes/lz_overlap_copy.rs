//! 16-byte SIMD vectorization of overlapping byte-by-byte (step-1) and 4-byte
//! (`I32` / 4B `Memcpy`/`Memmove` step-4) LZ match-copy loops (e.g.
//! `miniz_oxide::inflate::core::{decompress, transfer}`, `lz4_flex` match copy).
//! Dispatches on `(len, fwd_dist, rev_dist)`: 16B copy (`dist >= 16`), 16B splat RLE
//! (`fwd_dist ∈ {1, 2, 4, 8}` / `{4, 8}`), or the original scalar loop for tails / other overlaps.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, DomTree, LoopInfo};
use crate::passes::util::{const_int_of, for_each_inst_value_use, operand_pool_span, replace_terminator_target, replace_use_in_inst, sign_extend_bits};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

#[derive(Clone, Copy, PartialEq, Eq)] enum PhiKind { IntStep(i64), PtrStep(i64), Invariant }
#[derive(Clone, Copy)] struct HdrPhi { iid: InstId, val: ValueId, init: ValueId, step_val: ValueId, kind: PhiKind }
#[derive(Clone, Copy)] struct AddrInit { base: ValueId, off_a: Option<ValueId>, off_b: Option<ValueId>, neg: bool, const_off: i64 }
#[derive(Clone, Copy)] struct TripCount { lo: ValueId, hi: ValueId, is_ptr: bool, pre_guard: Option<ICmpPred> }
#[derive(Clone, Copy, PartialEq, Eq, Hash)] enum FinalSpec { Invariant(ValueId), PhiAtLen(usize), PhiAtLenMinus1(usize), ConstInt(u128, TypeId) }
struct LzCopyPlan {
    preheader: BlockId, header: BlockId, exit_pred: BlockId, exit_bb: BlockId,
    loop_blocks: FxHashSet<BlockId>, phis: Vec<HdrPhi>, src_init: AddrInit, dst_init: AddrInit,
    trip: TripCount, exit_phis: Vec<(InstId, FinalSpec)>, lcssa_live_outs: Vec<(ValueId, FinalSpec)>,
}
struct LoopCtx<'a> { func: &'a Function, dom: &'a DomTree, preheader: BlockId, loop_defs: &'a FxHashSet<ValueId>, phis: &'a [HdrPhi] }

enum CopyPlan { Step1(LzCopyPlan), Step4(Step4CopyPlan) }

pub(super) fn run(
    func: &mut Function, _module: Option<&Module>, cfg: &OptPipelineConfig, analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || cfg.target.target.pointer_bytes() != 8 || cfg.target.target.max_simd_width().bytes() < 16
        || func.meta.cold || func.blocks.len() < 3 || !has_copy_candidate(func)
    { return false; }
    let (mut seen, mut changed) = (FxHashSet::default(), false);
    while func.aux_switches.len() < (u16::MAX as usize) - 1 {
        let (cfg_info, dom, loops) = analyses.cfg_dom_loops(func);
        let found = loops.loops.iter().filter(|lp| !seen.contains(&lp.header)).find_map(|lp| {
            match_lz_copy_loop(func, cfg_info, dom, lp).map(CopyPlan::Step1)
                .or_else(|| match_step4_copy_loop(func, cfg_info, dom, lp).map(CopyPlan::Step4))
        });
        let Some(plan) = found else { break };
        match plan {
            CopyPlan::Step1(p) => { seen.insert(p.header); seen.extend(emit_lz_overlap_copy(func, p)); }
            CopyPlan::Step4(p) => { seen.insert(p.header); seen.extend(emit_step4_overlap_copy(func, p)); }
        }
        func.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

fn has_copy_candidate(func: &Function) -> bool {
    let (mut ld1, mut st1, mut ld4, mut st4) = (false, false, false, false);
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let i = func.insts[iid.index()];
            if i.flags.contains(InstFlags::VOLATILE) { continue; }
            if matches!(i.op, Opcode::Memcpy | Opcode::Memmove) { return true; }
            if i.op == Opcode::Load {
                match func.value_type(i.result) {
                    Some(TypeId::I8) => ld1 = true,
                    Some(TypeId::I32) => ld4 = true,
                    _ => {}
                }
            } else if i.op == Opcode::Store {
                match func.inst_raw_operands(&i).get(1).and_then(|&v| func.value_type(ValueId::new(v))) {
                    Some(TypeId::I8) => st1 = true,
                    Some(TypeId::I32) => st4 = true,
                    _ => {}
                }
            }
            if (ld1 && st1) || (ld4 && st4) { return true; }
        }
    }
    false
}

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    func.value_meta(v).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM)).and_then(|m| func.insts.get(m.def as usize).copied())
}

fn value_dominates(func: &Function, dom: &DomTree, val: ValueId, target: BlockId) -> bool {
    func.value_meta(val).is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM)
        || func.inst_links.get(m.def as usize).is_some_and(|l| l.block.is_valid() && dom.dominates(l.block, target)))
}

fn peel_ptr_const(func: &Function, mut p: ValueId) -> Option<(ValueId, i64)> {
    let mut off = 0i64;
    for _ in 0..4 {
        let Some(i) = def_inst(func, p) else { break };
        let ops = func.inst_raw_operands(&i);
        if i.op == Opcode::Bitcast && !ops.is_empty() && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) {
            p = ValueId::new(ops[0]);
        } else if i.op == Opcode::PtrOffset && ops.len() >= 2 && let Some((c, w)) = const_int_of(func, ValueId::new(ops[1])) {
            off = off.checked_add(i64::try_from(sign_extend_bits(c, w)).ok()?)?;
            p = ValueId::new(ops[0]);
        } else { break; }
    }
    Some((p, off))
}

fn match_int_unit_step(func: &Function, step_val: ValueId, phi_val: ValueId) -> Option<i64> {
    let i = def_inst(func, step_val)?;
    let ops = func.inst_raw_operands(&i);
    if ops.len() < 2 { return None; }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let sc = |v| const_int_of(func, v).map(|(c, w)| sign_extend_bits(c, w));
    match i.op {
        Opcode::Add if a == phi_val => match sc(b) { Some(1) => Some(1), Some(-1) => Some(-1), _ => None },
        Opcode::Add if b == phi_val => match sc(a) { Some(1) => Some(1), Some(-1) => Some(-1), _ => None },
        Opcode::Sub if a == phi_val => match sc(b) { Some(1) => Some(-1), Some(-1) => Some(1), _ => None },
        _ => None,
    }
}

fn resolve_inv(ctx: &LoopCtx<'_>, v: ValueId) -> Option<ValueId> {
    if !ctx.loop_defs.contains(&v) { return value_dominates(ctx.func, ctx.dom, v, ctx.preheader).then_some(v); }
    ctx.phis.iter().find(|p| p.val == v && matches!(p.kind, PhiKind::Invariant)).map(|p| p.init)
}

fn match_unit_addr(ctx: &LoopCtx<'_>, ptr: ValueId) -> Option<AddrInit> {
    let (cur, const_off) = peel_ptr_const(ctx.func, ptr)?;
    let ptr_phi = |v| ctx.phis.iter().find(|p| p.val == v && matches!(p.kind, PhiKind::PtrStep(1)));
    if let Some(p) = ptr_phi(cur) { return Some(AddrInit { base: p.init, off_a: None, off_b: None, neg: false, const_off }); }
    let i = def_inst(ctx.func, cur)?;
    let ops = ctx.func.inst_raw_operands(&i);
    if i.op != Opcode::PtrOffset || ops.len() < 2 { return None; }
    let (base_raw, off_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if ctx.func.value_type(off_v) != Some(TypeId::I64) { return None; }
    let (base_p, base_c) = peel_ptr_const(ctx.func, base_raw)?;
    if let Some(p) = ptr_phi(base_p) && let Some(inv) = resolve_inv(ctx, off_v) {
        return Some(AddrInit { base: p.init, off_a: Some(inv), off_b: None, neg: false, const_off: const_off.checked_add(base_c)? });
    }
    let base = resolve_inv(ctx, base_raw)?;
    let p1 = |v| ctx.phis.iter().find(|p| p.val == v && matches!(p.kind, PhiKind::IntStep(1))).map(|p| p.init);
    let mk = |init, off_b, neg, d: i64| -> Option<AddrInit> {
        let off_a = (const_int_of(ctx.func, init) != Some((0, 64))).then_some(init);
        Some(AddrInit { base, off_a, off_b, neg, const_off: const_off.checked_add(d)? })
    };
    if let Some(init) = p1(off_v) { return mk(init, None, false, 0); }
    let oi = def_inst(ctx.func, off_v)?;
    let oops = ctx.func.inst_raw_operands(&oi);
    if oops.len() < 2 { return None; }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    match oi.op {
        Opcode::Add => [(a, b), (b, a)].into_iter().find_map(|(x, y)| {
            let init = p1(x)?;
            if let Some((c, w)) = const_int_of(ctx.func, y) { mk(init, None, false, i64::try_from(sign_extend_bits(c, w)).ok()?) }
            else { mk(init, Some(resolve_inv(ctx, y)?), false, 0) }
        }),
        Opcode::Sub => {
            let init = p1(a)?;
            if let Some((c, w)) = const_int_of(ctx.func, b) { mk(init, None, false, i64::try_from(sign_extend_bits(c, w)).ok()?.checked_neg()?) }
            else { mk(init, Some(resolve_inv(ctx, b)?), true, 0) }
        }
        _ => None,
    }
}

fn match_trip_count(ctx: &LoopCtx<'_>, cond_val: ValueId, stay_on_true: bool, bottom: bool) -> Option<TripCount> {
    use ICmpPred::*;
    let cmp = def_inst(ctx.func, cond_val)?;
    let ops = ctx.func.inst_raw_operands(&cmp);
    if cmp.op != Opcode::ICmp || ops.len() < 2 { return None; }
    let raw = ICmpPred::from_u16(cmp.aux)?;
    let pred = if stay_on_true { raw } else { match raw { Eq => Ne, Ne => Eq, Ult => Uge, Uge => Ult, Ule => Ugt, Ugt => Ule, Slt => Sge, Sge => Slt, Sle => Sgt, Sgt => Sle } };
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let find_iv = |v| ctx.phis.iter().find(|p| (if bottom { p.step_val } else { p.val }) == v);
    let (phi, stay, bound) = if let Some(p) = find_iv(lhs) && let Some(b) = resolve_inv(ctx, rhs) { (p, pred, b) }
        else if let Some(p) = find_iv(rhs) && let Some(b) = resolve_inv(ctx, lhs) {
            (p, match pred { Eq => Eq, Ne => Ne, Ult => Ugt, Ugt => Ult, Ule => Uge, Uge => Ule, Slt => Sgt, Sgt => Slt, Sle => Sge, Sge => Sle }, b)
        } else { return None };
    let nz = |v| const_int_of(ctx.func, v) != Some((0, 64));
    let tc = |lo, hi, is_ptr, pre_guard| Some(TripCount { lo, hi, is_ptr, pre_guard });
    match (phi.kind, stay) {
        (PhiKind::IntStep(1), Ult | Ne) => tc(phi.init, bound, false, nz(phi.init).then_some(Ult)),
        (PhiKind::IntStep(1), Slt) => tc(phi.init, bound, false, Some(Slt)),
        (PhiKind::IntStep(-1), Ugt | Ne) => tc(bound, phi.init, false, nz(bound).then_some(Ult)),
        (PhiKind::IntStep(-1), Sgt) => tc(bound, phi.init, false, Some(Slt)),
        (PhiKind::PtrStep(1), Ult | Ne) => tc(phi.init, bound, true, Some(Ult)),
        _ => None,
    }
}

fn match_lz_copy_loop(func: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<LzCopyPlan> {
    let (header, latch) = (lp.header, *lp.latches.first()?);
    if !lp.children.is_empty() || lp.latches.len() != 1 || !(1..=2).contains(&lp.blocks.len())
        || header == BlockId::new(0) || !cfg.is_reachable(header) || func.blocks[header.index()].cold
        || lp.blocks.iter().any(|&b| func.blocks[b.index()].region.is_valid()) { return None; }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let mut out_preds = cfg.preds(header).iter().copied().filter(|p| !loop_blocks.contains(p));
    let preheader = out_preds.next()?;
    let ph_term = func.blocks[preheader.index()].last_inst;
    if out_preds.next().is_some() || func.blocks[preheader.index()].region.is_valid()
        || ph_term.is_invalid() || !matches!(func.insts[ph_term.index()].op, Opcode::Jump | Opcode::Branch) { return None; }
    let pick_exit = |br: Inst, stay_bb: BlockId| -> Option<(BlockId, bool, ValueId)> {
        let ops = func.inst_raw_operands(&br);
        if br.op != Opcode::Branch || ops.len() < 3 { return None; }
        let (c, t, f) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
        if t == stay_bb && !loop_blocks.contains(&f) { Some((f, true, c)) }
        else if f == stay_bb && !loop_blocks.contains(&t) { Some((t, false, c)) } else { None }
    };
    let (body_bb, exit_pred, exit_bb, stay_on_true, is_bottom_tested, cond_val) = if lp.blocks.len() == 1 && latch == header {
        let (ex, st, c) = pick_exit(*func.insts.get(func.blocks[header.index()].last_inst.index())?, header)?;
        (header, header, ex, st, true, c)
    } else if lp.blocks.len() == 2 && latch != header && cfg.preds(latch) == [header] {
        let (hi, li) = (*func.insts.get(func.blocks[header.index()].last_inst.index())?, *func.insts.get(func.blocks[latch.index()].last_inst.index())?);
        if li.op == Opcode::Jump && func.inst_raw_operands(&li).first().copied() == Some(header.raw()) {
            let (ex, st, c) = pick_exit(hi, latch)?; (latch, header, ex, st, false, c)
        } else if hi.op == Opcode::Jump && func.inst_raw_operands(&hi).first().copied() == Some(latch.raw()) {
            let (ex, st, c) = pick_exit(li, header)?; (latch, latch, ex, st, true, c)
        } else { return None; }
    } else { return None; };
    if !func.blocks[exit_bb.index()].first_inst.is_valid() || func.block_insts(exit_bb).any(|id| func.insts[id.index()].op.is_eh_pad()) { return None; }
    let (mut loop_defs, mut hdr_phi_iids, mut load_info, mut store_info) = (FxHashSet::default(), Vec::new(), None, None);
    let is_vec = |v| func.value_type(v).is_some_and(|t| t.is_vec() || t.is_scalable());
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() { if is_vec(inst.result) { return None; } loop_defs.insert(inst.result); }
            let mut vec_use = false; for_each_inst_value_use(func, &inst, |u| vec_use |= is_vec(u));
            if vec_use { return None; }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi if bb == header => hdr_phi_iids.push(iid),
                Opcode::Jump | Opcode::Branch if iid == last => {}
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() && func.value_type(inst.result) == Some(TypeId::I8)
                    && (is_bottom_tested || bb == body_bb) && load_info.is_none() => load_info = Some((inst.result, ValueId::new(ops[0]))),
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2
                    && (is_bottom_tested || bb == body_bb) && store_info.is_none() => store_info = Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
                Opcode::ConstInt | Opcode::ConstZero | Opcode::Add | Opcode::Sub | Opcode::PtrOffset | Opcode::ICmp | Opcode::Bitcast
                | Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::PtrToInt | Opcode::IntToPtr | Opcode::And | Opcode::Or | Opcode::Xor
                | Opcode::Not | Opcode::Neg | Opcode::Select | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return None,
            }
        }
    }
    let ((load_val, src_ptr), (dst_ptr, store_val)) = (load_info?, store_info?);
    if store_val != load_val || hdr_phi_iids.is_empty() { return None; }
    let mut phis = Vec::with_capacity(hdr_phi_iids.len());
    for iid in hdr_phi_iids {
        let inst = func.insts[iid.index()];
        let (val, ty, incs) = (inst.result, func.value_type(inst.result)?, func.phi_incomings(&inst));
        if incs.len() != 2 { return None; }
        let init = incs.iter().find_map(|&(p, v)| (p == preheader).then_some(v))?;
        let step_val = incs.iter().find_map(|&(p, v)| (p == latch).then_some(v))?;
        if !value_dominates(func, dom, init, preheader) { return None; }
        let kind = if step_val == val { PhiKind::Invariant }
            else if ty == TypeId::I64 { PhiKind::IntStep(match_int_unit_step(func, step_val, val)?) }
            else if ty == TypeId::PTR && peel_ptr_const(func, step_val) == Some((val, 1)) { PhiKind::PtrStep(1) }
            else { return None };
        phis.push(HdrPhi { iid, val, init, step_val, kind });
    }
    let ctx = LoopCtx { func, dom, preheader, loop_defs: &loop_defs, phis: &phis };
    let (src_init, dst_init) = (match_unit_addr(&ctx, src_ptr)?, match_unit_addr(&ctx, dst_ptr)?);
    let trip = match_trip_count(&ctx, cond_val, stay_on_true, is_bottom_tested)?;
    let resolve_final = |v: ValueId| -> Option<FinalSpec> {
        if let Some(inv) = resolve_inv(&ctx, v) { return Some(FinalSpec::Invariant(inv)); }
        if let Some(i) = phis.iter().position(|p| p.val == v) { return Some(if is_bottom_tested { FinalSpec::PhiAtLenMinus1(i) } else { FinalSpec::PhiAtLen(i) }); }
        if is_bottom_tested && let Some(i) = phis.iter().position(|p| p.step_val == v) { return Some(FinalSpec::PhiAtLen(i)); }
        Some(FinalSpec::ConstInt(const_int_of(func, v)?.0, func.value_type(v)?))
    };
    let (mut exit_phis, mut lcssa_live_outs, mut seen_lcssa) = (Vec::new(), Vec::new(), FxHashSet::default());
    let single_exit = cfg.preds(exit_bb) == [exit_pred];
    let mut record_lcssa = |u: ValueId, dom_bb: BlockId| -> bool {
        if !loop_defs.contains(&u) { return true; }
        if !single_exit || !dom.dominates(exit_bb, dom_bb) { return false; }
        if seen_lcssa.insert(u) { let Some(s) = resolve_final(u) else { return false }; lcssa_live_outs.push((u, s)); }
        true
    };
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) { continue; }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if bb == exit_bb && inst.op == Opcode::Phi {
                let mut inc = None;
                for (pred, v) in func.phi_incomings(&inst) { if pred == exit_pred { inc = Some(v); } else if loop_defs.contains(&v) { return None; } }
                exit_phis.push((iid, resolve_final(inc?)?));
            } else if inst.op == Opcode::Phi {
                for (pred, u) in func.phi_incomings(&inst) { if !record_lcssa(u, pred) { return None; } }
            } else {
                let mut ok = true; for_each_inst_value_use(func, &inst, |u| { if ok { ok = record_lcssa(u, bb); } });
                if !ok { return None; }
            }
        }
    }
    Some(LzCopyPlan { preheader, header, exit_pred, exit_bb, loop_blocks, phis, src_init, dst_init, trip, exit_phis, lcssa_live_outs })
}

fn emit_addr_init(b: &mut FunctionBuilder<'_>, a: AddrInit) -> ValueId {
    let mut off = a.off_a;
    if let Some(x) = a.off_b {
        off = Some(match (off, a.neg) { (Some(c), false) => b.add(c, x), (None, false) => x, (Some(c), true) => b.sub(c, x), (None, true) => b.neg(x) });
    }
    if a.const_off != 0 { let k = b.const_int(TypeId::I64, u128::from(a.const_off as u64)); off = Some(off.map_or(k, |c| b.add(c, k))); }
    off.map_or(a.base, |o| b.ptr_offset(a.base, o))
}

fn advance_phi(b: &mut FunctionBuilder<'_>, p: HdrPhi, delta: ValueId) -> ValueId {
    match p.kind { PhiKind::IntStep(1) => b.add(p.init, delta), PhiKind::IntStep(-1) => b.sub(p.init, delta), PhiKind::PtrStep(1) => b.ptr_offset(p.init, delta), _ => p.init }
}

fn emit_step16_loop<'f>(b: &mut FunctionBuilder<'f>, bbs: [BlockId; 3], vals: [ValueId; 3], body: impl FnOnce(&mut FunctionBuilder<'f>, ValueId)) -> ValueId {
    let ([entry_bb, loop_bb, done_bb], [c0, c16, len]) = (bbs, vals);
    b.switch_to_block(loop_bb);
    let (phi, off) = b.phi(TypeId::I64, &[(entry_bb, c0)]);
    body(b, off);
    let next = b.add(off, c16); b.add_phi_incoming(phi, loop_bb, next);
    let rem = b.sub(len, next); let more = b.icmp(ICmpPred::Uge, rem, c16); b.branch(more, loop_bb, done_bb);
    next
}

fn emit_lz_overlap_copy(func: &mut Function, plan: LzCopyPlan) -> [BlockId; 2] {
    let orig_blocks = func.blocks.len();
    let (dispatch_bb, scalar_entry_bb, fast_exit_bb, wide_loop_bb, rle_loop_bb, updated_inits, lcssa_pairs) = {
        let mut b = FunctionBuilder::new(func);
        let dispatch_bb = b.create_block();
        let len_chk_bb = if plan.trip.pre_guard.is_some() { b.create_block() } else { dispatch_bb };
        let [dist_bb, wide_loop_bb, wide_done_bb, wide_tail_bb, rle_sw_bb, d1_bb, d2_bb, d4_bb, d8_bb,
             rle_merge_bb, rle_loop_bb, rle_done_bb, rle_tchk_bb, rle_d1_tail_bb, fast_exit_bb, scalar_entry_bb] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(dispatch_bb);
        let (c0, c16) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 16));
        let (lo_v, hi_v) = if plan.trip.is_ptr {
            (b.cast(Opcode::PtrToInt, plan.trip.lo, TypeId::I64), b.cast(Opcode::PtrToInt, plan.trip.hi, TypeId::I64))
        } else { (plan.trip.lo, plan.trip.hi) };
        if let Some(pg) = plan.trip.pre_guard { let ok = b.icmp(pg, lo_v, hi_v); b.branch(ok, len_chk_bb, scalar_entry_bb); b.switch_to_block(len_chk_bb); }
        let len = if !plan.trip.is_ptr && const_int_of(b.func(), lo_v) == Some((0, 64)) { hi_v } else { b.sub(hi_v, lo_v) };
        let ge16 = b.icmp(ICmpPred::Uge, len, c16); b.branch(ge16, dist_bb, scalar_entry_bb);
        b.switch_to_block(dist_bb);
        let (src0, dst0) = (emit_addr_init(&mut b, plan.src_init), emit_addr_init(&mut b, plan.dst_init));
        let (src_i, dst_i) = (b.cast(Opcode::PtrToInt, src0, TypeId::I64), b.cast(Opcode::PtrToInt, dst0, TypeId::I64));
        let (fwd_dist, rev_dist) = (b.sub(dst_i, src_i), b.sub(src_i, dst_i));
        let (fwd_ok, rev_ok) = (b.icmp(ICmpPred::Uge, fwd_dist, c16), b.icmp(ICmpPred::Uge, rev_dist, c16));
        let is_wide = b.binop(Opcode::And, InstFlags::NONE, fwd_ok, rev_ok); b.branch(is_wide, wide_loop_bb, rle_sw_bb);
        let w_next = emit_step16_loop(&mut b, [dist_bb, wide_loop_bb, wide_done_bb], [c0, c16, len], |b, off| {
            let (sp, dp) = (b.ptr_offset(src0, off), b.ptr_offset(dst0, off));
            let v = b.load(sp, TypeId::V128_I8, 1); b.store(dp, v, 1);
        });
        b.switch_to_block(wide_done_bb);
        let w_exact = b.icmp(ICmpPred::Eq, w_next, len); b.branch(w_exact, fast_exit_bb, wide_tail_bb);
        b.switch_to_block(wide_tail_bb);
        let w_last = b.sub(len, c16); let (sp_l, dp_l) = (b.ptr_offset(src0, w_last), b.ptr_offset(dst0, w_last));
        let v_l = b.load(sp_l, TypeId::V128_I8, 1); b.store(dp_l, v_l, 1); b.jump(fast_exit_bb);
        b.switch_to_block(rle_sw_bb);
        b.switch(fwd_dist, scalar_entry_bb, vec![(1, d1_bb), (2, d2_bb), (4, d4_bb), (8, d8_bb)]);
        let mut rle_incs = Vec::with_capacity(4);
        for (bb, sty, vty) in [(d1_bb, TypeId::I8, TypeId::V128_I8), (d2_bb, TypeId::I16, TypeId::V128_I16), (d4_bb, TypeId::I32, TypeId::V128_I32), (d8_bb, TypeId::I64, TypeId::V128_I64)] {
            b.switch_to_block(bb);
            let elem = b.load(src0, sty, 1); let sp = b.vec_splat(elem, vty);
            let v8 = if vty == TypeId::V128_I8 { sp } else { b.cast(Opcode::Bitcast, sp, TypeId::V128_I8) };
            b.jump(rle_merge_bb); rle_incs.push((bb, v8));
        }
        b.switch_to_block(rle_merge_bb);
        let (_, splat_v) = b.phi(TypeId::V128_I8, &rle_incs); b.jump(rle_loop_bb);
        let r_next = emit_step16_loop(&mut b, [rle_merge_bb, rle_loop_bb, rle_done_bb], [c0, c16, len], |b, off| {
            let dp = b.ptr_offset(dst0, off); b.store(dp, splat_v, 1);
        });
        b.switch_to_block(rle_done_bb);
        let r_exact = b.icmp(ICmpPred::Eq, r_next, len); b.branch(r_exact, fast_exit_bb, rle_tchk_bb);
        b.switch_to_block(rle_tchk_bb);
        let c1 = b.const_int(TypeId::I64, 1); let is_d1 = b.icmp(ICmpPred::Eq, fwd_dist, c1); b.branch(is_d1, rle_d1_tail_bb, scalar_entry_bb);
        b.switch_to_block(rle_d1_tail_bb);
        let r_last = b.sub(len, c16); let r_dp_l = b.ptr_offset(dst0, r_last); b.store(r_dp_l, splat_v, 1); b.jump(fast_exit_bb);
        b.switch_to_block(fast_exit_bb);
        let (mut len_m1, mut cache, mut lcssa_pairs) = (None, FxHashMap::default(), Vec::new());
        let mut mat = |b: &mut FunctionBuilder<'_>, spec: FinalSpec| -> ValueId {
            if let Some(&v) = cache.get(&spec) { return v; }
            let v = match spec {
                FinalSpec::Invariant(inv) => inv, FinalSpec::PhiAtLen(i) => advance_phi(b, plan.phis[i], len),
                FinalSpec::PhiAtLenMinus1(i) => { let d = *len_m1.get_or_insert_with(|| { let o = b.const_int(TypeId::I64, 1); b.sub(len, o) }); advance_phi(b, plan.phis[i], d) }
                FinalSpec::ConstInt(bits, ty) => b.const_int(ty, bits),
            };
            cache.insert(spec, v); v
        };
        for &(phi_iid, spec) in &plan.exit_phis { let fv = mat(&mut b, spec); b.add_phi_incoming(phi_iid, fast_exit_bb, fv); }
        for &(orig_v, spec) in &plan.lcssa_live_outs { lcssa_pairs.push((orig_v, mat(&mut b, spec))); }
        b.jump(plan.exit_bb);
        b.switch_to_block(scalar_entry_bb);
        let mut sc_incs = Vec::with_capacity(4);
        if len_chk_bb != dispatch_bb { sc_incs.push((dispatch_bb, c0)); }
        sc_incs.extend([(len_chk_bb, c0), (rle_sw_bb, c0), (rle_tchk_bb, r_next)]);
        let (_, sc_off) = b.phi(TypeId::I64, &sc_incs);
        let updated_inits: Vec<_> = plan.phis.iter().map(|&p| (p.iid, advance_phi(&mut b, p, sc_off))).collect();
        b.jump(plan.header);
        (dispatch_bb, scalar_entry_bb, fast_exit_bb, wide_loop_bb, rle_loop_bb, updated_inits, lcssa_pairs)
    };
    replace_terminator_target(func, plan.preheader, plan.header, dispatch_bb);
    for (phi_iid, new_init) in updated_inits {
        let (start, len) = operand_pool_span(func, &func.insts[phi_iid.index()]);
        for i in (0..len.saturating_sub(1)).step_by(2) {
            if func.operand_pool[start + i] == plan.preheader.raw() {
                func.operand_pool[start + i] = scalar_entry_bb.raw(); func.operand_pool[start + i + 1] = new_init.raw();
            }
        }
    }
    for (orig_v, final_v) in lcssa_pairs {
        let (ty, first) = (func.value_type(orig_v).expect("live-out type"), func.blocks[plan.exit_bb.index()].first_inst);
        let (ops_start, ops_len) = func.push_operands(&[plan.exit_pred.raw(), orig_v.raw(), fast_exit_bb.raw(), final_v.raw()]);
        let lcssa_v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        func.insert_inst_before(first, Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: lcssa_v, ops_start, ops_len, aux: 0 });
        for bi in 0..orig_blocks {
            let bb = BlockId::from_usize(bi);
            if plan.loop_blocks.contains(&bb) { continue; }
            let mut cur = func.blocks[bi].first_inst;
            while cur.is_valid() {
                let next = func.inst_links[cur.index()].next;
                if bb != plan.exit_bb || func.insts[cur.index()].op != Opcode::Phi { replace_use_in_inst(func, cur, orig_v, lcssa_v); }
                cur = next;
            }
        }
    }
    [wide_loop_bb, rle_loop_bb]
}

#[derive(Clone, Copy)]
enum Step4Trip {
    Step4Ult { lo: ValueId, hi: ValueId, is_ptr: bool, signed: bool },
    Step4Exact { lo: ValueId, hi: ValueId, is_ptr: bool },
    Step4DownGe4 { init: ValueId },
    Iters { lo: ValueId, hi: ValueId, signed: bool },
}

#[derive(Clone, Copy)]
enum GuardBound { Inv(ValueId), Const(u64) }

#[derive(Clone, Copy)]
enum Step4Guard {
    PhiPlusLe { phi_idx: usize, add_k: u64, bound: GuardBound },
    InvUgeConst { bound: ValueId, c: u64 },
    InvCmp { pred: ICmpPred, lhs: ValueId, rhs: ValueId },
}

#[derive(Clone, Copy)]
enum LcssaSite { Inst(InstId), PhiPred(InstId, BlockId) }

struct Step4CopyPlan {
    preheader: BlockId, header: BlockId, exit_pred: BlockId, exit_bb: BlockId,
    phis: Vec<HdrPhi>, src_init: AddrInit, dst_init: AddrInit, trip: Step4Trip,
    guards: Vec<Step4Guard>, exit_phis: Vec<(InstId, FinalSpec)>,
    lcssa_live_outs: Vec<(ValueId, FinalSpec)>, lcssa_rewrites: Vec<(usize, LcssaSite)>,
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    use ICmpPred::*;
    match p { Eq => Ne, Ne => Eq, Ult => Uge, Uge => Ult, Ule => Ugt, Ugt => Ule, Slt => Sge, Sge => Slt, Sle => Sgt, Sgt => Sle }
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
    use ICmpPred::*;
    match p { Eq => Eq, Ne => Ne, Ult => Ugt, Ugt => Ult, Ule => Uge, Uge => Ule, Slt => Sgt, Sgt => Slt, Sle => Sge, Sge => Sle }
}

fn unwrap_arith_op(func: &Function, v: ValueId) -> Option<(Opcode, ValueId, ValueId)> {
    let i = def_inst(func, v)?;
    let ops = func.inst_raw_operands(&i);
    match i.op {
        Opcode::Add | Opcode::Sub if ops.len() >= 2 => Some((i.op, ValueId::new(ops[0]), ValueId::new(ops[1]))),
        Opcode::ExtractResult if i.aux == 0 && !ops.is_empty() => {
            let p = def_inst(func, ValueId::new(ops[0]))?;
            let pops = func.inst_raw_operands(&p);
            if pops.len() < 2 { return None; }
            let op = match p.op { Opcode::AddOverflow => Opcode::Add, Opcode::SubOverflow => Opcode::Sub, _ => return None };
            Some((op, ValueId::new(pops[0]), ValueId::new(pops[1])))
        }
        _ => None,
    }
}

fn is_cold_exit(func: &Function, mut bb: BlockId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    for _ in 0..4 {
        if loop_blocks.contains(&bb) || bb.index() >= func.blocks.len() { return false; }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() { return false; }
        let ti = func.insts[last.index()];
        match ti.op {
            Opcode::Unreachable | Opcode::Trap => return true,
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&ti);
                if ops.len() >= 2 { bb = BlockId::new(ops[0]); continue; }
                return false;
            }
            Opcode::Jump => {
                if let Some(&dst) = func.inst_raw_operands(&ti).first() { bb = BlockId::new(dst); continue; }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn collect_cold_blocks(
    func: &Function, dom: &DomTree, header: BlockId, loop_blocks: &FxHashSet<BlockId>, seeds: &[BlockId],
) -> FxHashSet<BlockId> {
    let mut cold = FxHashSet::default();
    for &seed in seeds {
        let mut bb = seed;
        for _ in 0..4 {
            if loop_blocks.contains(&bb) || bb.index() >= func.blocks.len()
                || !dom.dominates(header, bb) || !is_cold_exit(func, bb, loop_blocks) || !cold.insert(bb)
            { break; }
            let last = func.blocks[bb.index()].last_inst;
            if last.is_invalid() { break; }
            let ti = func.insts[last.index()];
            if matches!(ti.op, Opcode::Jump | Opcode::Invoke)
                && let Some(&d) = func.inst_raw_operands(&ti).first()
            { bb = BlockId::new(d); } else { break; }
        }
    }
    cold
}

fn const_len_eq_4(func: &Function, v: ValueId) -> bool {
    if const_int_of(func, v).is_some_and(|(c, _)| c == 4) { return true; }
    let Some((Opcode::Sub, mut cur, b)) = unwrap_arith_op(func, v) else { return false };
    let mut total = 0i128;
    for _ in 0..3 {
        if cur == b { return total == 4; }
        let Some((Opcode::Add, x, y)) = unwrap_arith_op(func, cur) else { return false };
        if let Some((c, w)) = const_int_of(func, y) { total += sign_extend_bits(c, w); cur = x; }
        else if let Some((c, w)) = const_int_of(func, x) { total += sign_extend_bits(c, w); cur = y; }
        else { return false; }
    }
    cur == b && total == 4
}

fn small_const_or_len4(func: &Function, v: ValueId) -> Option<u64> {
    if let Some((c, _)) = const_int_of(func, v) && c <= 16 { return Some(c as u64); }
    const_len_eq_4(func, v).then_some(4)
}

fn match_step4_int_step(func: &Function, step_val: ValueId, phi_val: ValueId) -> Option<i64> {
    let (op, a, b) = unwrap_arith_op(func, step_val)?;
    let sc = |v| const_int_of(func, v).map(|(c, w)| sign_extend_bits(c, w));
    let ok = |d: i128| matches!(d, 1 | -1 | 4 | -4).then_some(d as i64);
    match op {
        Opcode::Add if a == phi_val => sc(b).and_then(ok),
        Opcode::Add if b == phi_val => sc(a).and_then(ok),
        Opcode::Sub if a == phi_val => sc(b).and_then(|d| ok(d.checked_neg()?)),
        _ => None,
    }
}

fn match_step4_addr(ctx: &LoopCtx<'_>, ptr: ValueId) -> Option<AddrInit> {
    let (cur, const_off) = peel_ptr_const(ctx.func, ptr)?;
    let ptr_phi = |v| ctx.phis.iter().find(|p| p.val == v && p.kind == PhiKind::PtrStep(4));
    if let Some(p) = ptr_phi(cur) { return Some(AddrInit { base: p.init, off_a: None, off_b: None, neg: false, const_off }); }
    let i = def_inst(ctx.func, cur)?;
    let ops = ctx.func.inst_raw_operands(&i);
    if i.op != Opcode::PtrOffset || ops.len() < 2 { return None; }
    let (base_raw, off_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if ctx.func.value_type(off_v) != Some(TypeId::I64) { return None; }
    let (base_p, base_c) = peel_ptr_const(ctx.func, base_raw)?;
    if let Some(p) = ptr_phi(base_p) && let Some(inv) = resolve_inv(ctx, off_v) {
        return Some(AddrInit { base: p.init, off_a: Some(inv), off_b: None, neg: false, const_off: const_off.checked_add(base_c)? });
    }
    let base = resolve_inv(ctx, base_raw)?;
    let p4 = |v| ctx.phis.iter().find(|p| p.val == v && p.kind == PhiKind::IntStep(4)).map(|p| p.init);
    let mk = |init, off_b, neg, d: i64| -> Option<AddrInit> {
        let off_a = (const_int_of(ctx.func, init) != Some((0, 64))).then_some(init);
        Some(AddrInit { base, off_a, off_b, neg, const_off: const_off.checked_add(d)? })
    };
    if let Some(init) = p4(off_v) { return mk(init, None, false, 0); }
    if let Some((op, a, b)) = unwrap_arith_op(ctx.func, off_v) {
        return match op {
            Opcode::Add => [(a, b), (b, a)].into_iter().find_map(|(x, y)| {
                let init = p4(x)?;
                if let Some((c, w)) = const_int_of(ctx.func, y) { mk(init, None, false, i64::try_from(sign_extend_bits(c, w)).ok()?) }
                else { mk(init, Some(resolve_inv(ctx, y)?), false, 0) }
            }),
            Opcode::Sub => {
                let init = p4(a)?;
                if let Some((c, w)) = const_int_of(ctx.func, b) { mk(init, None, false, i64::try_from(sign_extend_bits(c, w)).ok()?.checked_neg()?) }
                else { mk(init, Some(resolve_inv(ctx, b)?), true, 0) }
            }
            _ => None,
        };
    }
    let oi = def_inst(ctx.func, off_v)?;
    let oops = ctx.func.inst_raw_operands(&oi);
    if oops.len() < 2 { return None; }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    let scaled_iv = match oi.op {
        Opcode::Shl if const_int_of(ctx.func, b).is_some_and(|(c, _)| c == 2) => Some(a),
        Opcode::Mul if const_int_of(ctx.func, b).is_some_and(|(c, _)| c == 4) => Some(a),
        Opcode::Mul if const_int_of(ctx.func, a).is_some_and(|(c, _)| c == 4) => Some(b),
        _ => None,
    }?;
    let p1 = ctx.phis.iter().find(|p| p.val == scaled_iv && p.kind == PhiKind::IntStep(1))?;
    (const_int_of(ctx.func, p1.init) == Some((0, 64))).then_some(AddrInit { base, off_a: None, off_b: None, neg: false, const_off })
}

fn match_phi4_plus_const(func: &Function, mut v: ValueId, phis: &[HdrPhi]) -> Option<(usize, u64)> {
    let mut acc = 0u64;
    for _ in 0..4 {
        if let Some(idx) = phis.iter().position(|p| p.val == v && p.kind == PhiKind::IntStep(4)) {
            return (acc <= 16).then_some((idx, acc));
        }
        let (Opcode::Add, a, b) = unwrap_arith_op(func, v)? else { return None };
        if let Some((c, _)) = const_int_of(func, b) && c <= 16 { acc = acc.checked_add(c as u64)?; v = a; }
        else if let Some((c, _)) = const_int_of(func, a) && c <= 16 { acc = acc.checked_add(c as u64)?; v = b; }
        else { return None; }
    }
    None
}

fn match_step4_guard(ctx: &LoopCtx<'_>, cond: ValueId, want_true: bool, out: &mut Vec<Step4Guard>, depth: u8) -> bool {
    if depth > 4 { return false; }
    let Some(i) = def_inst(ctx.func, cond) else { return false };
    let ops = ctx.func.inst_raw_operands(&i);
    match i.op {
        Opcode::And if want_true && ops.len() >= 2 => {
            match_step4_guard(ctx, ValueId::new(ops[0]), true, out, depth + 1)
                && match_step4_guard(ctx, ValueId::new(ops[1]), true, out, depth + 1)
        }
        Opcode::Or if !want_true && ops.len() >= 2 => {
            match_step4_guard(ctx, ValueId::new(ops[0]), false, out, depth + 1)
                && match_step4_guard(ctx, ValueId::new(ops[1]), false, out, depth + 1)
        }
        Opcode::Not if !ops.is_empty() => match_step4_guard(ctx, ValueId::new(ops[0]), !want_true, out, depth + 1),
        Opcode::Xor if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if const_int_of(ctx.func, b).is_some_and(|(c, _)| c == 1) { match_step4_guard(ctx, a, !want_true, out, depth + 1) }
            else if const_int_of(ctx.func, a).is_some_and(|(c, _)| c == 1) { match_step4_guard(ctx, b, !want_true, out, depth + 1) }
            else { false }
        }
        Opcode::ExtractResult if i.aux == 1 && !want_true && !ops.is_empty() => {
            let Some(p) = def_inst(ctx.func, ValueId::new(ops[0])) else { return false };
            let pops = ctx.func.inst_raw_operands(&p);
            if p.flags.contains(InstFlags::SIGNED) || pops.len() < 2 { return false; }
            let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
            match p.op {
                Opcode::AddOverflow => {
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some((phi_idx, k1)) = match_phi4_plus_const(ctx.func, x, ctx.phis)
                            && let Some((k2, _)) = const_int_of(ctx.func, y) && k2 <= 16
                        {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k1 + k2 as u64, bound: GuardBound::Const(u64::MAX) });
                            return true;
                        }
                    }
                    false
                }
                Opcode::SubOverflow => {
                    let Some(inv) = resolve_inv(ctx, a) else { return false };
                    if let Some(c) = small_const_or_len4(ctx.func, b) {
                        out.push(Step4Guard::InvUgeConst { bound: inv, c }); return true;
                    }
                    if let Some((phi_idx, add_k)) = match_phi4_plus_const(ctx.func, b, ctx.phis) {
                        out.push(Step4Guard::PhiPlusLe { phi_idx, add_k, bound: GuardBound::Inv(inv) }); return true;
                    }
                    false
                }
                _ => false,
            }
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let Some(raw) = ICmpPred::from_u16(i.aux) else { return false };
            let pred = if want_true { raw } else { invert_pred(raw) };
            let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let (Some(la), Some(rb)) = (resolve_inv(ctx, lhs), resolve_inv(ctx, rhs)) {
                out.push(Step4Guard::InvCmp { pred, lhs: la, rhs: rb }); return true;
            }
            for (a, p, b) in [(lhs, pred, rhs), (rhs, swap_pred(pred), lhs)] {
                match p {
                    ICmpPred::Ule | ICmpPred::Ult => {
                        let extra = u64::from(p == ICmpPred::Ult);
                        let Some((phi_idx, k)) = match_phi4_plus_const(ctx.func, a, ctx.phis) else { continue };
                        if let Some((c, 64)) = const_int_of(ctx.func, b) {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k + extra, bound: GuardBound::Const(c as u64) }); return true;
                        }
                        if let Some(inv) = resolve_inv(ctx, b) {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k + extra, bound: GuardBound::Inv(inv) }); return true;
                        }
                        if let Some((Opcode::Sub, sb_a, sb_b)) = unwrap_arith_op(ctx.func, b)
                            && let Some(inv) = resolve_inv(ctx, sb_a)
                            && let Some(c) = small_const_or_len4(ctx.func, sb_b)
                        {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k + extra + c, bound: GuardBound::Inv(inv) }); return true;
                        }
                        if let Some((phi_idx2, k2)) = match_phi4_plus_const(ctx.func, b, ctx.phis)
                            && phi_idx2 == phi_idx && k2 >= k + extra
                        {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k2, bound: GuardBound::Const(u64::MAX) }); return true;
                        }
                    }
                    ICmpPred::Uge | ICmpPred::Ugt => {
                        if let Some((Opcode::Sub, sb_a, sb_b)) = unwrap_arith_op(ctx.func, a)
                            && let Some(inv) = resolve_inv(ctx, sb_a)
                            && let Some((phi_idx, k)) = match_phi4_plus_const(ctx.func, sb_b, ctx.phis)
                            && let Some(c) = small_const_or_len4(ctx.func, b)
                        {
                            let min_c = c + u64::from(p == ICmpPred::Ugt);
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k + min_c, bound: GuardBound::Inv(inv) }); return true;
                        }
                    }
                    ICmpPred::Ne => {
                        let Some((phi_idx, k)) = match_phi4_plus_const(ctx.func, a, ctx.phis) else { continue };
                        if const_int_of(ctx.func, b) == Some((u64::MAX as u128, 64)) {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k + 1, bound: GuardBound::Const(u64::MAX) }); return true;
                        }
                        if k >= 1 && const_int_of(ctx.func, b) == Some((0, 64)) {
                            out.push(Step4Guard::PhiPlusLe { phi_idx, add_k: k, bound: GuardBound::Const(u64::MAX) }); return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        _ => false,
    }
}

fn match_step4_trip_count(ctx: &LoopCtx<'_>, cond_val: ValueId, stay_on_true: bool, bottom: bool) -> Option<Step4Trip> {
    use ICmpPred::*;
    let cmp = def_inst(ctx.func, cond_val)?;
    let ops = ctx.func.inst_raw_operands(&cmp);
    if cmp.op != Opcode::ICmp || ops.len() < 2 { return None; }
    let raw = ICmpPred::from_u16(cmp.aux)?;
    let pred = if stay_on_true { raw } else { invert_pred(raw) };
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let find_iv = |v| ctx.phis.iter().find(|p| (if bottom { p.step_val } else { p.val }) == v);
    let (phi, stay, bound_raw) = if let Some(p) = find_iv(lhs) { (p, pred, rhs) }
        else { (find_iv(rhs)?, swap_pred(pred), lhs) };
    if phi.kind == PhiKind::IntStep(-4)
        && ((stay == Uge && const_int_of(ctx.func, bound_raw).is_some_and(|(c, _)| c == 4))
            || (stay == Ugt && const_int_of(ctx.func, bound_raw).is_some_and(|(c, _)| c == 3)))
    {
        return Some(Step4Trip::Step4DownGe4 { init: phi.init });
    }
    let bound = resolve_inv(ctx, bound_raw)?;
    match (phi.kind, stay) {
        (PhiKind::IntStep(4), Ult) => Some(Step4Trip::Step4Ult { lo: phi.init, hi: bound, is_ptr: false, signed: false }),
        (PhiKind::IntStep(4), Slt) => Some(Step4Trip::Step4Ult { lo: phi.init, hi: bound, is_ptr: false, signed: true }),
        (PhiKind::IntStep(4), Ne) => Some(Step4Trip::Step4Exact { lo: phi.init, hi: bound, is_ptr: false }),
        (PhiKind::PtrStep(4), Ult) => Some(Step4Trip::Step4Ult { lo: phi.init, hi: bound, is_ptr: true, signed: false }),
        (PhiKind::PtrStep(4), Ne) => Some(Step4Trip::Step4Exact { lo: phi.init, hi: bound, is_ptr: true }),
        (PhiKind::IntStep(-4), Ugt | Ne) => Some(Step4Trip::Step4Exact { lo: bound, hi: phi.init, is_ptr: false }),
        (PhiKind::IntStep(1), Ult | Ne) => Some(Step4Trip::Iters { lo: phi.init, hi: bound, signed: false }),
        (PhiKind::IntStep(1), Slt) => Some(Step4Trip::Iters { lo: phi.init, hi: bound, signed: true }),
        (PhiKind::IntStep(-1), Ugt | Ne) => Some(Step4Trip::Iters { lo: bound, hi: phi.init, signed: false }),
        (PhiKind::IntStep(-1), Sgt) => Some(Step4Trip::Iters { lo: bound, hi: phi.init, signed: true }),
        _ => None,
    }
}

fn match_step4_copy_loop(func: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Step4CopyPlan> {
    let (header, latch) = (lp.header, *lp.latches.first()?);
    if !lp.children.is_empty() || lp.latches.len() != 1 || !(1..=6).contains(&lp.blocks.len())
        || header == BlockId::new(0) || !cfg.is_reachable(header)
        || lp.blocks.iter().any(|&b| func.blocks[b.index()].cold || func.blocks[b.index()].region.is_valid())
    { return None; }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let mut out_preds = cfg.preds(header).iter().copied().filter(|p| !loop_blocks.contains(p));
    let preheader = out_preds.next()?;
    let ph_term = func.blocks[preheader.index()].last_inst;
    if out_preds.next().is_some() || func.blocks[preheader.index()].region.is_valid()
        || ph_term.is_invalid() || !matches!(func.insts[ph_term.index()].op, Opcode::Jump | Opcode::Branch)
    { return None; }
    // Skip scalar fallback tails already fed by a 16B SIMD copy/RLE loop (idempotence).
    if cfg.preds(preheader).iter().any(|&p| {
        cfg.preds(p).iter().any(|&gp| {
            func.block_insts(gp).any(|id| {
                let i = func.insts[id.index()];
                i.op == Opcode::Store
                    && func.inst_raw_operands(&i).get(1)
                        .and_then(|&v| func.value_type(ValueId::new(v)))
                        .is_some_and(|t| t.is_vec())
            })
        })
    }) { return None; }
    let (mut chain, mut visited, mut raw_guards, mut cold_seeds) = (Vec::with_capacity(lp.blocks.len()), FxHashSet::default(), Vec::new(), Vec::new());
    let mut normal_exit: Option<(BlockId, BlockId, ValueId, bool, bool)> = None;
    let mut cur = header;
    loop {
        if !visited.insert(cur) { return None; }
        chain.push(cur);
        let last = func.blocks[cur.index()].last_inst;
        if last.is_invalid() { return None; }
        let term = func.insts[last.index()];
        let ops = func.inst_raw_operands(&term);
        match term.op {
            Opcode::Jump => {
                let dst = BlockId::new(*ops.first()?);
                if cur == latch { if dst != header { return None; } break; }
                if !loop_blocks.contains(&dst) || dst == header { return None; }
                cur = dst;
            }
            Opcode::Branch if ops.len() >= 3 => {
                let (c, t, f) = (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2]));
                let (in_bb, out_bb, stay_t) = if loop_blocks.contains(&t) && !loop_blocks.contains(&f) { (t, f, true) }
                    else if loop_blocks.contains(&f) && !loop_blocks.contains(&t) { (f, t, false) }
                    else { return None };
                if is_cold_exit(func, out_bb, &loop_blocks) {
                    raw_guards.push((c, stay_t)); cold_seeds.push(out_bb);
                } else {
                    if normal_exit.is_some() { return None; }
                    if cur == latch && in_bb == header { normal_exit = Some((cur, out_bb, c, stay_t, true)); }
                    else if cur == header && in_bb != header { normal_exit = Some((cur, out_bb, c, stay_t, false)); }
                    else { return None; }
                }
                if cur == latch { if in_bb != header { return None; } break; }
                if in_bb == header { return None; }
                cur = in_bb;
            }
            _ => return None,
        }
    }
    if chain.len() != lp.blocks.len() || chain.windows(2).any(|w| cfg.preds(w[1]) != [w[0]]) { return None; }
    let (exit_pred, exit_bb, cond_val, stay_on_true, is_bottom_tested) = normal_exit?;
    if !func.blocks[exit_bb.index()].first_inst.is_valid() || func.block_insts(exit_bb).any(|id| func.insts[id.index()].op.is_eh_pad()) { return None; }
    let (mut loop_defs, mut hdr_phi_iids, mut load_info, mut store_info, mut copy_op) = (FxHashSet::default(), Vec::new(), None, None, None);
    let is_vec = |v| func.value_type(v).is_some_and(|t| t.is_vec() || t.is_scalable());
    for &bb in &chain {
        let last = func.blocks[bb.index()].last_inst;
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() { if is_vec(inst.result) { return None; } loop_defs.insert(inst.result); }
            let mut vec_use = false; for_each_inst_value_use(func, &inst, |u| vec_use |= is_vec(u));
            if vec_use { return None; }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi if bb == header => hdr_phi_iids.push(iid),
                Opcode::Jump | Opcode::Branch if iid == last => {}
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 && (1..=4).contains(&ops[1])
                    && func.value_type(inst.result) == Some(TypeId::I32) && (is_bottom_tested || bb != header) && load_info.is_none() =>
                    load_info = Some((inst.result, ValueId::new(ops[0]))),
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2
                    && (is_bottom_tested || bb != header) && store_info.is_none() =>
                    store_info = Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
                Opcode::Memcpy | Opcode::Memmove if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3
                    && const_len_eq_4(func, ValueId::new(ops[2])) && (is_bottom_tested || bb != header) && copy_op.is_none() =>
                    copy_op = Some((ValueId::new(ops[0]), ValueId::new(ops[1]))),
                Opcode::ConstInt | Opcode::ConstZero | Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl
                | Opcode::AddOverflow | Opcode::SubOverflow | Opcode::ExtractResult | Opcode::PtrOffset | Opcode::ICmp
                | Opcode::Bitcast | Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::PtrToInt | Opcode::IntToPtr
                | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Not | Opcode::Neg | Opcode::Select
                | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return None,
            }
        }
    }
    let (src_ptr, dst_ptr) = if let Some((dp, sp)) = copy_op {
        if load_info.is_some() || store_info.is_some() { return None; }
        (sp, dp)
    } else if let (Some((lv, sp)), Some((dp, sv))) = (load_info, store_info) {
        if sv != lv { return None; }
        (sp, dp)
    } else { return None };
    if hdr_phi_iids.is_empty() { return None; }
    let mut phis = Vec::with_capacity(hdr_phi_iids.len());
    for iid in hdr_phi_iids {
        let inst = func.insts[iid.index()];
        let (val, ty, incs) = (inst.result, func.value_type(inst.result)?, func.phi_incomings(&inst));
        if incs.len() != 2 { return None; }
        let init = incs.iter().find_map(|&(p, v)| (p == preheader).then_some(v))?;
        let step_val = incs.iter().find_map(|&(p, v)| (p == latch).then_some(v))?;
        if !value_dominates(func, dom, init, preheader) { return None; }
        let kind = if step_val == val { PhiKind::Invariant }
            else if ty == TypeId::I64 { PhiKind::IntStep(match_step4_int_step(func, step_val, val)?) }
            else if ty == TypeId::PTR && peel_ptr_const(func, step_val) == Some((val, 4)) { PhiKind::PtrStep(4) }
            else { return None };
        phis.push(HdrPhi { iid, val, init, step_val, kind });
    }
    let ctx = LoopCtx { func, dom, preheader, loop_defs: &loop_defs, phis: &phis };
    let (src_init, dst_init) = (match_step4_addr(&ctx, src_ptr)?, match_step4_addr(&ctx, dst_ptr)?);
    let trip = match_step4_trip_count(&ctx, cond_val, stay_on_true, is_bottom_tested)?;
    let mut guards = Vec::with_capacity(raw_guards.len());
    for (gcond, want_true) in raw_guards {
        if !match_step4_guard(&ctx, gcond, want_true, &mut guards, 0) { return None; }
    }
    let resolve_final = |v: ValueId| -> Option<FinalSpec> {
        if let Some(inv) = resolve_inv(&ctx, v) { return Some(FinalSpec::Invariant(inv)); }
        if let Some(i) = phis.iter().position(|p| p.val == v) { return Some(if is_bottom_tested { FinalSpec::PhiAtLenMinus1(i) } else { FinalSpec::PhiAtLen(i) }); }
        if is_bottom_tested && let Some(i) = phis.iter().position(|p| p.step_val == v) { return Some(FinalSpec::PhiAtLen(i)); }
        Some(FinalSpec::ConstInt(const_int_of(func, v)?.0, func.value_type(v)?))
    };
    let cold_blocks = collect_cold_blocks(func, dom, header, &loop_blocks, &cold_seeds);
    let (mut exit_phis, mut lcssa_live_outs, mut lcssa_rewrites) = (Vec::new(), Vec::new(), Vec::new());
    let mut lcssa_idx: FxHashMap<ValueId, usize> = FxHashMap::default();
    let single_exit = cfg.preds(exit_bb) == [exit_pred];
    let mut record_lcssa = |u: ValueId, dom_bb: BlockId, site: LcssaSite| -> bool {
        if !loop_defs.contains(&u) { return true; }
        if !single_exit || !dom.dominates(exit_bb, dom_bb) { return false; }
        let idx = match lcssa_idx.get(&u) {
            Some(&i) => i,
            None => {
                let Some(s) = resolve_final(u) else { return false };
                let i = lcssa_live_outs.len();
                lcssa_live_outs.push((u, s));
                lcssa_idx.insert(u, i);
                i
            }
        };
        lcssa_rewrites.push((idx, site));
        true
    };
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) || cold_blocks.contains(&bb) { continue; }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if bb == exit_bb && inst.op == Opcode::Phi {
                let mut inc = None;
                for (pred, v) in func.phi_incomings(&inst) { if pred == exit_pred { inc = Some(v); } else if loop_defs.contains(&v) { return None; } }
                exit_phis.push((iid, resolve_final(inc?)?));
            } else if inst.op == Opcode::Phi {
                for (pred, u) in func.phi_incomings(&inst) {
                    if loop_blocks.contains(&pred) || cold_blocks.contains(&pred) { continue; }
                    if !record_lcssa(u, pred, LcssaSite::PhiPred(iid, pred)) { return None; }
                }
            } else {
                let mut ok = true; for_each_inst_value_use(func, &inst, |u| { if ok { ok = record_lcssa(u, bb, LcssaSite::Inst(iid)); } });
                if !ok { return None; }
            }
        }
    }
    Some(Step4CopyPlan { preheader, header, exit_pred, exit_bb, phis, src_init, dst_init, trip, guards, exit_phis, lcssa_live_outs, lcssa_rewrites })
}

fn advance_step4_phi(b: &mut FunctionBuilder<'_>, p: HdrPhi, delta_bytes: ValueId) -> ValueId {
    match p.kind {
        PhiKind::IntStep(4) => b.add(p.init, delta_bytes),
        PhiKind::IntStep(-4) => b.sub(p.init, delta_bytes),
        PhiKind::PtrStep(4) => b.ptr_offset(p.init, delta_bytes),
        PhiKind::IntStep(1) => { let c2 = b.const_int(TypeId::I64, 2); let it = b.binop(Opcode::LShr, InstFlags::NONE, delta_bytes, c2); b.add(p.init, it) }
        PhiKind::IntStep(-1) => { let c2 = b.const_int(TypeId::I64, 2); let it = b.binop(Opcode::LShr, InstFlags::NONE, delta_bytes, c2); b.sub(p.init, it) }
        _ => p.init,
    }
}

fn emit_step4_overlap_copy(func: &mut Function, plan: Step4CopyPlan) -> [BlockId; 2] {
    let (dispatch_bb, fast_scalar_bb, scalar_entry_bb, fast_exit_bb, wide_loop_bb, rle_loop_bb, updated_inits, lcssa_pairs) = {
        let mut b = FunctionBuilder::new(func);
        let [dispatch_bb, len_chk_bb, dist_bb, wide_loop_bb, wide_done_bb, rle_sw_bb, d4_bb, d8_bb,
             rle_merge_bb, rle_loop_bb, rle_done_bb, fast_exit_bb, fast_scalar_bb, scalar_entry_bb] =
            std::array::from_fn(|_| b.create_block());
        let guard_chk_bb = (!plan.guards.is_empty()).then(|| b.create_block());
        b.switch_to_block(dispatch_bb);
        let (c0, c3, c4, c16) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 3), b.const_int(TypeId::I64, 4), b.const_int(TypeId::I64, 16));
        let mask4 = b.const_int(TypeId::I64, u128::from(!3u64));
        let (trip_ok, aux_v) = match plan.trip {
            Step4Trip::Step4Ult { lo, hi, is_ptr, signed } => {
                let (lv, hv) = if is_ptr { (b.cast(Opcode::PtrToInt, lo, TypeId::I64), b.cast(Opcode::PtrToInt, hi, TypeId::I64)) } else { (lo, hi) };
                let ok1 = b.icmp(if signed { ICmpPred::Slt } else { ICmpPred::Ult }, lv, hv);
                let max_hi = b.const_int(TypeId::I64, u128::from(if signed { (i64::MAX as u64) - 3 } else { u64::MAX - 3 }));
                let ok2 = b.icmp(if signed { ICmpPred::Sle } else { ICmpPred::Ule }, hv, max_hi);
                (b.binop(Opcode::And, InstFlags::NONE, ok1, ok2), b.sub(hv, lv))
            }
            Step4Trip::Step4Exact { lo, hi, is_ptr } => {
                let (lv, hv) = if is_ptr { (b.cast(Opcode::PtrToInt, lo, TypeId::I64), b.cast(Opcode::PtrToInt, hi, TypeId::I64)) } else { (lo, hi) };
                let ok1 = b.icmp(ICmpPred::Ult, lv, hv);
                let diff = b.sub(hv, lv);
                let rem3 = b.binop(Opcode::And, InstFlags::NONE, diff, c3);
                let ok2 = b.icmp(ICmpPred::Eq, rem3, c0);
                (b.binop(Opcode::And, InstFlags::NONE, ok1, ok2), diff)
            }
            Step4Trip::Step4DownGe4 { init } => (b.icmp(ICmpPred::Uge, init, c16), init),
            Step4Trip::Iters { lo, hi, signed } => {
                let ok1 = b.icmp(if signed { ICmpPred::Slt } else { ICmpPred::Ult }, lo, hi);
                let iters = b.sub(hi, lo);
                let max_it = b.const_int(TypeId::I64, u128::from(u64::MAX >> 2));
                let ok2 = b.icmp(ICmpPred::Ule, iters, max_it);
                (b.binop(Opcode::And, InstFlags::NONE, ok1, ok2), iters)
            }
        };
        b.branch(trip_ok, len_chk_bb, fast_scalar_bb);
        b.switch_to_block(len_chk_bb);
        let total_bytes = match plan.trip {
            Step4Trip::Step4Ult { .. } => { let d3 = b.add(aux_v, c3); b.binop(Opcode::And, InstFlags::NONE, d3, mask4) }
            Step4Trip::Step4Exact { .. } => aux_v,
            Step4Trip::Step4DownGe4 { .. } => b.binop(Opcode::And, InstFlags::NONE, aux_v, mask4),
            Step4Trip::Iters { .. } => { let c2 = b.const_int(TypeId::I64, 2); b.binop(Opcode::Shl, InstFlags::NONE, aux_v, c2) }
        };
        let ge16 = b.icmp(ICmpPred::Uge, total_bytes, c16);
        b.branch(ge16, guard_chk_bb.unwrap_or(dist_bb), fast_scalar_bb);
        if let Some(gbb) = guard_chk_bb {
            b.switch_to_block(gbb);
            let mut all_ok: Option<ValueId> = None;
            for &g in &plan.guards {
                let ok = match g {
                    Step4Guard::PhiPlusLe { phi_idx, add_k, bound } => {
                        let p0 = plan.phis[phi_idx].init;
                        let bv = match bound { GuardBound::Inv(v) => v, GuardBound::Const(c) => b.const_int(TypeId::I64, u128::from(c)) };
                        let ok_le = b.icmp(ICmpPred::Ule, p0, bv);
                        let space = b.sub(bv, p0);
                        let ok_fit = if add_k <= 4 {
                            let need = if add_k == 4 { total_bytes } else { let d = b.const_int(TypeId::I64, u128::from(4 - add_k)); b.sub(total_bytes, d) };
                            b.icmp(ICmpPred::Ule, need, space)
                        } else {
                            let ex = b.const_int(TypeId::I64, u128::from(add_k - 4));
                            let ok_ex = b.icmp(ICmpPred::Uge, space, ex);
                            let rem_sp = b.sub(space, ex);
                            let ok_tb = b.icmp(ICmpPred::Ule, total_bytes, rem_sp);
                            b.binop(Opcode::And, InstFlags::NONE, ok_ex, ok_tb)
                        };
                        b.binop(Opcode::And, InstFlags::NONE, ok_le, ok_fit)
                    }
                    Step4Guard::InvUgeConst { bound, c } => { let cc = b.const_int(TypeId::I64, u128::from(c)); b.icmp(ICmpPred::Uge, bound, cc) }
                    Step4Guard::InvCmp { pred, lhs, rhs } => b.icmp(pred, lhs, rhs),
                };
                all_ok = Some(match all_ok { Some(prev) => b.binop(Opcode::And, InstFlags::NONE, prev, ok), None => ok });
            }
            b.branch(all_ok.unwrap(), dist_bb, fast_scalar_bb);
        }
        b.switch_to_block(dist_bb);
        let (src0, dst0) = (emit_addr_init(&mut b, plan.src_init), emit_addr_init(&mut b, plan.dst_init));
        let (src_i, dst_i) = (b.cast(Opcode::PtrToInt, src0, TypeId::I64), b.cast(Opcode::PtrToInt, dst0, TypeId::I64));
        let (fwd_dist, rev_dist) = (b.sub(dst_i, src_i), b.sub(src_i, dst_i));
        let (fwd_ok, rev_ok) = (b.icmp(ICmpPred::Uge, fwd_dist, c16), b.icmp(ICmpPred::Uge, rev_dist, c16));
        let is_wide = b.binop(Opcode::And, InstFlags::NONE, fwd_ok, rev_ok);
        b.branch(is_wide, wide_loop_bb, rle_sw_bb);
        let w_next = emit_step16_loop(&mut b, [dist_bb, wide_loop_bb, wide_done_bb], [c0, c16, total_bytes], |b, off| {
            let (sp, dp) = (b.ptr_offset(src0, off), b.ptr_offset(dst0, off));
            let v = b.load(sp, TypeId::V128_I8, 1); b.store(dp, v, 1);
        });
        b.switch_to_block(wide_done_bb);
        // Since `|dst0 - src0| >= 16` and `total_bytes >= 16`, a single overlapping trailing 16B
        // vector copy at `total_bytes - 16` finishes any 4/8/12B remainder without scalar reentry.
        let w_tail_bb = b.create_block();
        let w_exact = b.icmp(ICmpPred::Eq, w_next, total_bytes);
        b.branch(w_exact, fast_exit_bb, w_tail_bb);
        b.switch_to_block(w_tail_bb);
        let last_off = b.sub(total_bytes, c16);
        let (sp_last, dp_last) = (b.ptr_offset(src0, last_off), b.ptr_offset(dst0, last_off));
        let v_last = b.load(sp_last, TypeId::V128_I8, 1);
        b.store(dp_last, v_last, 1);
        b.jump(fast_exit_bb);
        b.switch_to_block(rle_sw_bb);
        b.switch(fwd_dist, fast_scalar_bb, vec![(4, d4_bb), (8, d8_bb)]);
        b.switch_to_block(d4_bb);
        let w4 = b.load(src0, TypeId::I32, 1); let sp4 = b.vec_splat(w4, TypeId::V128_I32);
        let v4 = b.cast(Opcode::Bitcast, sp4, TypeId::V128_I8); b.jump(rle_merge_bb);
        b.switch_to_block(d8_bb);
        let w8 = b.load(src0, TypeId::I64, 1); let sp8 = b.vec_splat(w8, TypeId::V128_I64);
        let v8 = b.cast(Opcode::Bitcast, sp8, TypeId::V128_I8); b.jump(rle_merge_bb);
        b.switch_to_block(rle_merge_bb);
        let (_, splat_v) = b.phi(TypeId::V128_I8, &[(d4_bb, v4), (d8_bb, v8)]); b.jump(rle_loop_bb);
        let r_next = emit_step16_loop(&mut b, [rle_merge_bb, rle_loop_bb, rle_done_bb], [c0, c16, total_bytes], |b, off| {
            let dp = b.ptr_offset(dst0, off); b.store(dp, splat_v, 1);
        });
        b.switch_to_block(rle_done_bb);
        let r_exact = b.icmp(ICmpPred::Eq, r_next, total_bytes);
        b.branch(r_exact, fast_exit_bb, scalar_entry_bb);
        b.switch_to_block(fast_exit_bb);
        let (mut len_m4, mut cache, mut lcssa_pairs) = (None, FxHashMap::default(), Vec::new());
        let mut mat = |b: &mut FunctionBuilder<'_>, spec: FinalSpec| -> ValueId {
            if let Some(&v) = cache.get(&spec) { return v; }
            let v = match spec {
                FinalSpec::Invariant(inv) => inv,
                FinalSpec::PhiAtLen(i) => advance_step4_phi(b, plan.phis[i], total_bytes),
                FinalSpec::PhiAtLenMinus1(i) => { let d = *len_m4.get_or_insert_with(|| b.sub(total_bytes, c4)); advance_step4_phi(b, plan.phis[i], d) }
                FinalSpec::ConstInt(bits, ty) => b.const_int(ty, bits),
            };
            cache.insert(spec, v); v
        };
        for &(phi_iid, spec) in &plan.exit_phis { let fv = mat(&mut b, spec); b.add_phi_incoming(phi_iid, fast_exit_bb, fv); }
        for &(orig_v, spec) in &plan.lcssa_live_outs { lcssa_pairs.push((orig_v, mat(&mut b, spec))); }
        b.jump(plan.exit_bb);
        b.switch_to_block(fast_scalar_bb);
        b.jump(plan.header);
        b.switch_to_block(scalar_entry_bb);
        let updated_inits: Vec<_> = plan.phis.iter().map(|&p| (p.iid, p.init, advance_step4_phi(&mut b, p, r_next))).collect();
        b.jump(plan.header);
        (dispatch_bb, fast_scalar_bb, scalar_entry_bb, fast_exit_bb, wide_loop_bb, rle_loop_bb, updated_inits, lcssa_pairs)
    };
    replace_terminator_target(func, plan.preheader, plan.header, dispatch_bb);
    for (phi_iid, orig_init, new_init) in updated_inits {
        let (start, len) = operand_pool_span(func, &func.insts[phi_iid.index()]);
        let mut new_ops = Vec::with_capacity(len + 2);
        for i in (0..len.saturating_sub(1)).step_by(2) {
            let p_raw = func.operand_pool[start + i];
            let v_raw = func.operand_pool[start + i + 1];
            if p_raw == plan.preheader.raw() {
                new_ops.push(fast_scalar_bb.raw());
                new_ops.push(orig_init.raw());
                new_ops.push(scalar_entry_bb.raw());
                new_ops.push(new_init.raw());
            } else {
                new_ops.push(p_raw);
                new_ops.push(v_raw);
            }
        }
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[phi_iid.index()].ops_start = os;
        func.insts[phi_iid.index()].ops_len = ol;
    }
    let mut lcssa_vals = Vec::with_capacity(lcssa_pairs.len());
    for (orig_v, final_v) in lcssa_pairs {
        let (ty, first) = (func.value_type(orig_v).expect("live-out type"), func.blocks[plan.exit_bb.index()].first_inst);
        let (ops_start, ops_len) = func.push_operands(&[plan.exit_pred.raw(), orig_v.raw(), fast_exit_bb.raw(), final_v.raw()]);
        let lcssa_v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        let piid = func.insert_inst_before(first, Inst { op: Opcode::Phi, flags: InstFlags::NONE, result: lcssa_v, ops_start, ops_len, aux: 0 });
        func.values[lcssa_v.index()].def = piid.raw();
        lcssa_vals.push(lcssa_v);
    }
    for (idx, site) in plan.lcssa_rewrites {
        let (old_v, new_v) = (plan.lcssa_live_outs[idx].0, lcssa_vals[idx]);
        match site {
            LcssaSite::Inst(iid) => { replace_use_in_inst(func, iid, old_v, new_v); }
            LcssaSite::PhiPred(iid, pred) => {
                let (start, len) = operand_pool_span(func, &func.insts[iid.index()]);
                for i in (0..len.saturating_sub(1)).step_by(2) {
                    if func.operand_pool[start + i] == pred.raw() && func.operand_pool[start + i + 1] == old_v.raw() {
                        func.operand_pool[start + i + 1] = new_v.raw();
                    }
                }
            }
        }
    }
    [wide_loop_bb, rle_loop_bb]
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FuncId, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter, Module, ModuleBuilder, Opcode, TrapCode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    use super::run;
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

    fn build_case(target: TargetSpec, variant: u8) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("lz", vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let (buf, s_off, d_off, len) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let [entry, hdr, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (c0, c1) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1));
            match variant {
                0 => { // 2-block top-tested single-buffer (buf, src_idx, dst_idx, rem) + direct live-out
                    let body = b.create_block(); b.jump(hdr); b.switch_to_block(hdr);
                    let ((ps, si), (pd, di), (pr, rem)) = (b.phi(TypeId::I64, &[(entry, s_off)]), b.phi(TypeId::I64, &[(entry, d_off)]), b.phi(TypeId::I64, &[(entry, len)]));
                    let more = b.icmp(ICmpPred::Ne, rem, c0); b.branch(more, body, exit); b.switch_to_block(body);
                    let (sp, dp) = (b.ptr_offset(buf, si), b.ptr_offset(buf, di));
                    let v = b.load(sp, TypeId::I8, 1); b.store(dp, v, 1);
                    let (sn, dn, rn) = (b.add(si, c1), b.add(di, c1), b.sub(rem, c1));
                    b.add_phi_incoming(ps, body, sn); b.add_phi_incoming(pd, body, dn); b.add_phi_incoming(pr, body, rn);
                    b.jump(hdr); b.switch_to_block(exit); b.ret(&[di]);
                }
                1 => { // 1-block bottom-tested rotated ptr-IV loop + Branch preheader + PtrDiff + exit Phi
                    let (src0, dst0) = (b.ptr_offset(buf, s_off), b.ptr_offset(buf, d_off));
                    let dst_end = b.ptr_offset(dst0, len);
                    let z = b.icmp(ICmpPred::Eq, len, c0); b.branch(z, exit, hdr); b.switch_to_block(hdr);
                    let ((ps, sp), (pd, dp)) = (b.phi(TypeId::PTR, &[(entry, src0)]), b.phi(TypeId::PTR, &[(entry, dst0)]));
                    let v = b.load(sp, TypeId::I8, 1); b.store(dp, v, 1);
                    let (sn, dn) = (b.ptr_offset(sp, c1), b.ptr_offset(dp, c1));
                    b.add_phi_incoming(ps, hdr, sn); b.add_phi_incoming(pd, hdr, dn);
                    let more = b.icmp(ICmpPred::Ult, dn, dst_end); b.branch(more, hdr, exit); b.switch_to_block(exit);
                    let (_, out_dp) = b.phi(TypeId::PTR, &[(entry, dst0), (hdr, dn)]);
                    let (oi, bi) = (b.cast(Opcode::PtrToInt, out_dp, TypeId::I64), b.cast(Opcode::PtrToInt, buf, TypeId::I64));
                    let res = b.sub(oi, bi); b.ret(&[res]);
                }
                _ => { // 2-block top-tested separate (src_base, dst_base) + shared idx (0..len)
                    let (src0, dst0, body) = (b.ptr_offset(buf, s_off), b.ptr_offset(buf, d_off), b.create_block());
                    b.jump(hdr); b.switch_to_block(hdr);
                    let (pi, idx) = b.phi(TypeId::I64, &[(entry, c0)]);
                    let more = b.icmp(ICmpPred::Ult, idx, len); b.branch(more, body, exit); b.switch_to_block(body);
                    let (sp, dp) = (b.ptr_offset(src0, idx), b.ptr_offset(dst0, idx));
                    let v = b.load(sp, TypeId::I8, 1); b.store(dp, v, 1);
                    let inx = b.add(idx, c1); b.add_phi_incoming(pi, body, inx); b.jump(hdr);
                    b.switch_to_block(exit); let res = b.add(d_off, idx); b.ret(&[res]);
                }
            }
            b.finish();
        }
        let m = mb.finish(); verify_module(&m).unwrap(); (m, fid)
    }

    fn run_interp(m: &Module, fid: FuncId, init: &[u8], s_off: usize, d_off: usize, len: usize) -> (u64, Vec<u8>) {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let ptr = interp.memory_mut().alloc_external(init, 1, true);
        let out = interp.run(fid, &[InterpValue::Ptr(ptr), InterpValue::i64(s_off as i64), InterpValue::i64(d_off as i64), InterpValue::i64(len as i64)]).unwrap();
        let InterpStatus::Returned(vals) = out.status else { panic!("unexpected {:?}", out.status) };
        let InterpValue::Int { bits, width: 64 } = vals[0] else { panic!("expected i64") };
        (bits as u64, interp.memory_mut().read_alloc_bytes(ptr.alloc.unwrap()).unwrap().to_vec())
    }

    #[test]
    fn lz_overlap_copy_differential_parity_and_verify() {
        let (a64, x64) = (TargetSpec::parse("aarch64-apple-darwin").unwrap(), TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let lens = [0usize, 1, 7, 15, 16, 17, 24, 31, 32, 33, 47, 64];
        let fwd_dists = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32];
        let rev_dists = [1usize, 4, 8, 15, 16, 17, 32];
        for (variant, target, level) in [(0u8, a64, OptLevel::Aggressive), (1, a64, OptLevel::Aggressive), (2, x64, OptLevel::Default)] {
            let (orig, fid) = build_case(target, variant);
            let mut os_mod = orig.clone();
            let os_cfg = OptPipelineConfig::for_level(OptLevel::Size, target);
            assert!(!run(os_mod.defined_func_mut(fid).unwrap(), None, &os_cfg, &mut FunctionAnalysisCache::default()));
            let mut opt = orig.clone();
            let cfg = OptPipelineConfig::for_level(level, target);
            assert!(run(opt.defined_func_mut(fid).unwrap(), None, &cfg, &mut FunctionAnalysisCache::default()));
            verify_module(&opt).expect("vectorized lz_overlap_copy IR must verify");
            let f = opt.defined_func(fid).unwrap();
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecSplat));
            assert!(f.insts.iter().any(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::V128_I8)));
            for &len in &lens {
                for &d in &fwd_dists {
                    let init: Vec<u8> = (0..(d + len).max(1)).map(|i| i.wrapping_mul(37).wrapping_add(13) as u8).collect();
                    assert_eq!(run_interp(&opt, fid, &init, 0, d, len), run_interp(&orig, fid, &init, 0, d, len), "fwd v={variant} len={len} d={d}");
                }
                for &d in &rev_dists {
                    let init: Vec<u8> = (0..(d + len).max(1)).map(|i| i.wrapping_mul(53).wrapping_add(7) as u8).collect();
                    assert_eq!(run_interp(&opt, fid, &init, d, 0, len), run_interp(&orig, fid, &init, d, 0, len), "rev v={variant} len={len} d={d}");
                }
            }
        }
    }

    fn build_step4_case(target: TargetSpec, use_memmove: bool, bottom_tested: bool) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("transfer4", vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let (buf, buf_len, s_off, d_off, end_pos) = (b.param(0), b.param(1), b.param(2), b.param(3), b.param(4));
            let [entry, hdr, chk2, body, trap_bb, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let c4 = b.const_int(TypeId::I64, 4);
            if bottom_tested {
                let enter = b.icmp(ICmpPred::Ult, d_off, end_pos);
                b.branch(enter, hdr, exit);
                b.switch_to_block(hdr);
                let ((ps, si), (pd, di)) = (b.phi(TypeId::I64, &[(entry, s_off)]), b.phi(TypeId::I64, &[(entry, d_off)]));
                let s_end = b.add(si, c4); let s_ok = b.icmp(ICmpPred::Ule, s_end, buf_len); b.branch(s_ok, chk2, trap_bb);
                b.switch_to_block(chk2);
                let max_d = b.sub(buf_len, c4); let d_ok = b.icmp(ICmpPred::Ule, di, max_d); b.branch(d_ok, body, trap_bb);
                b.switch_to_block(body);
                let (sp, dp) = (b.ptr_offset(buf, si), b.ptr_offset(buf, di));
                if use_memmove { b.memmove(dp, sp, c4, 1, false); } else { let v = b.load(sp, TypeId::I32, 1); b.store(dp, v, 1); }
                let (sn, dn) = (b.add(si, c4), b.add(di, c4));
                b.add_phi_incoming(ps, body, sn); b.add_phi_incoming(pd, body, dn);
                let more = b.icmp(ICmpPred::Ult, dn, end_pos); b.branch(more, hdr, exit);
                b.switch_to_block(trap_bb); b.trap(TrapCode::BoundsCheck);
                b.switch_to_block(exit);
                let (_, res) = b.phi(TypeId::I64, &[(entry, d_off), (body, dn)]); b.ret(&[res]);
            } else {
                let chk1 = b.create_block();
                b.jump(hdr); b.switch_to_block(hdr);
                let ((ps, si), (pd, di)) = (b.phi(TypeId::I64, &[(entry, s_off)]), b.phi(TypeId::I64, &[(entry, d_off)]));
                let more = b.icmp(ICmpPred::Ult, di, end_pos); b.branch(more, chk1, exit);
                b.switch_to_block(chk1);
                let s_end = b.add(si, c4); let s_ok = b.icmp(ICmpPred::Ule, s_end, buf_len); b.branch(s_ok, chk2, trap_bb);
                b.switch_to_block(chk2);
                let d_end = b.add(di, c4); let d_ok = b.icmp(ICmpPred::Ule, d_end, buf_len); b.branch(d_ok, body, trap_bb);
                b.switch_to_block(body);
                let (sp, dp) = (b.ptr_offset(buf, si), b.ptr_offset(buf, di));
                if use_memmove { b.memmove(dp, sp, c4, 1, false); } else { let v = b.load(sp, TypeId::I32, 1); b.store(dp, v, 1); }
                let (sn, dn) = (b.add(si, c4), b.add(di, c4));
                b.add_phi_incoming(ps, body, sn); b.add_phi_incoming(pd, body, dn); b.jump(hdr);
                b.switch_to_block(trap_bb); b.trap(TrapCode::BoundsCheck);
                b.switch_to_block(exit); b.ret(&[di]);
            }
            b.finish();
        }
        let m = mb.finish(); verify_module(&m).unwrap(); (m, fid)
    }

    fn run_step4_interp(m: &Module, fid: FuncId, init: &[u8], buf_len: usize, s_off: usize, d_off: usize, end_pos: usize) -> (Option<u64>, Vec<u8>) {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let ptr = interp.memory_mut().alloc_external(init, 1, true);
        let out = interp.run(fid, &[InterpValue::Ptr(ptr), InterpValue::i64(buf_len as i64), InterpValue::i64(s_off as i64), InterpValue::i64(d_off as i64), InterpValue::i64(end_pos as i64)]).unwrap();
        let ret = match out.status {
            InterpStatus::Returned(vals) => Some(vals[0].as_u64().unwrap()),
            InterpStatus::Trapped(TrapCode::BoundsCheck) => None,
            other => panic!("unexpected {other:?}"),
        };
        (ret, interp.memory_mut().read_alloc_bytes(ptr.alloc.unwrap()).unwrap().to_vec())
    }

    #[test]
    fn step4_overlap_copy_differential_parity_and_bounds_traps() {
        let (a64, x64) = (TargetSpec::parse("aarch64-apple-darwin").unwrap(), TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let dists = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 32];
        let lens = [0usize, 4, 12, 16, 20, 48, 100];
        for (use_memmove, bottom, target) in [(true, false, a64), (false, true, a64), (true, true, x64)] {
            let (orig, fid) = build_step4_case(target, use_memmove, bottom);
            let mut opt = orig.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut ac = FunctionAnalysisCache::default();
            assert!(run(opt.defined_func_mut(fid).unwrap(), None, &cfg, &mut ac));
            verify_module(&opt).expect("step-4 vectorized IR must verify");
            assert!(!run(opt.defined_func_mut(fid).unwrap(), None, &cfg, &mut ac));
            let f = opt.defined_func(fid).unwrap();
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecSplat && f.value_type(i.result) == Some(TypeId::V128_I32)));
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecSplat && f.value_type(i.result) == Some(TypeId::V128_I64)));
            assert!(f.insts.iter().any(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::V128_I8)));
            for &len in &lens {
                for &d in &dists {
                    let cap = (d + len + 8).max(16);
                    let init: Vec<u8> = (0..cap).map(|i| i.wrapping_mul(41).wrapping_add(19) as u8).collect();
                    assert_eq!(run_step4_interp(&opt, fid, &init, cap, 0, d, d + len), run_step4_interp(&orig, fid, &init, cap, 0, d, d + len), "fwd mm={use_memmove} b={bottom} len={len} d={d}");
                    assert_eq!(run_step4_interp(&opt, fid, &init, cap, d, 0, len), run_step4_interp(&orig, fid, &init, cap, d, 0, len), "rev mm={use_memmove} b={bottom} len={len} d={d}");
                }
            }
            let oob_init: Vec<u8> = (0..32).map(|i| (i * 7 + 3) as u8).collect();
            for (blen, s, d, end) in [(20, 0, 4, 24), (20, 16, 0, 20), (18, 0, 4, 17)] {
                let (got, want) = (run_step4_interp(&opt, fid, &oob_init, blen, s, d, end), run_step4_interp(&orig, fid, &oob_init, blen, s, d, end));
                assert_eq!(got.0, None, "expected BoundsCheck trap");
                assert_eq!(got, want, "OOB parity blen={blen} s={s} d={d} end={end}");
            }
        }
    }
}
