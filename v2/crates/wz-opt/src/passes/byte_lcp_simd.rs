//! 16-byte SIMD + 8-byte SWAR vectorizer for byte-equality prefix (LCP) loops.
//! Prepends 16B `V128_I8` `ICmp(Ne)` + `VecMovemask(I16)` (off Phis for AArch64 `shrn.8b+fmov`),
//! 8B `I64` `Xor` + `Ctz >> 3`, and an exact `< 8` B tail (`rem == 0` -> `bound_exit`, else scalar).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};
use wz_target::{Arch, OptLevel};
use crate::analysis::{CfgInfo, DomTree, LoopInfo, Tier};
use crate::passes::util::{const_int_of, for_each_inst_value_use, mask_bits, operand_pool_span, replace_terminator_target, replace_use_in_inst};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

#[derive(Clone, Copy, PartialEq, Eq)]
enum IvStep { AddOne, SubOne, PtrAddOne, Invariant }
struct IvInfo { phi_iid: InstId, phi_val: ValueId, next_val: ValueId, ty: TypeId, step: IvStep }
#[derive(Clone, Copy)]
enum BoundVal { Inv(ValueId), Const(TypeId, u128) }
#[derive(Clone, Copy)]
enum BoundKind { IntUpper { iv_idx: usize, limit: BoundVal, signed: bool }, Countdown { iv_idx: usize, limit: BoundVal, signed: bool }, PtrUpper { iv_idx: usize, end_ptr: ValueId } }
#[derive(Clone, Copy)]
enum ByteAddr { PtrPhi { iv_idx: usize, inv_off: Option<BoundVal> }, BaseIdx { base: ValueId, iv_idx: usize, inv_off: Option<BoundVal> } }
#[derive(Clone, Copy)]
enum ExitExpr { Inv(ValueId), Const(TypeId, u128), Iv { iv_idx: usize, delta: i8 }, CmpBool(bool) }
#[derive(Clone, Copy)]
enum RewriteUse { Inst(InstId), PhiPred(InstId, BlockId) }
type LcssaEntry = (BlockId, ValueId, Option<ExitExpr>, Option<ExitExpr>);
struct LcpLoop {
    hdr: BlockId, latch: BlockId, cmp_bb: BlockId, bound_bb: BlockId, mismatch_exit: BlockId, bound_exit: BlockId,
    outside_preds: Vec<BlockId>, ivs: Vec<IvInfo>, addr1: ByteAddr, addr2: ByteAddr, bound: BoundKind,
    mismatch_phis: Vec<(InstId, ExitExpr)>, bound_phis: Vec<(InstId, ExitExpr)>,
    lcssa_entries: Vec<LcssaEntry>, lcssa_rewrites: Vec<(usize, RewriteUse)>,
}

pub(super) fn run(func: &mut Function, module: Option<&Module>, cfg: &OptPipelineConfig, analyses: &mut FunctionAnalysisCache) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) || crate::optimize_for_size(cfg.level) || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) || func.meta.cold || func.blocks.len() < 3 { return false; }
    let mut i8_loads = 0u8;
    'scan: for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE) && func.value_type(inst.result) == Some(TypeId::I8) {
                i8_loads += 1; if i8_loads >= 2 { break 'scan; }
            }
        }
    }
    if i8_loads < 2 { return false; }
    let (mut transformed, mut changed) = (FxHashSet::default(), false);
    for _ in 0..8 {
        let next = {
            let (cfg_info, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
            loops.loops.iter().find_map(|lp| (!transformed.contains(&lp.header) && !func.blocks[lp.header.index()].cold && tiers.tier(lp.header) != Tier::Cold).then(|| match_lcp_loop(func, cfg_info, dom, lp)).flatten())
        };
        let Some(m) = next else { break };
        transformed.insert(m.hdr);
        apply_lcp_simd(func, &m);
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let m = func.value_meta(v)?; (!m.flags.contains(ValueFlags::IS_PARAM)).then(|| func.insts.get(m.def as usize).copied()).flatten()
}
fn is_loop_inv(func: &Function, dom: &DomTree, hdr: BlockId, v: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else { return false };
    m.flags.contains(ValueFlags::IS_PARAM) || ((m.def as usize) < func.inst_links.len() && { let bb = func.inst_links[m.def as usize].block; bb != hdr && dom.dominates(bb, hdr) })
}
fn as_bound_val(func: &Function, dom: &DomTree, hdr: BlockId, v: ValueId) -> Option<BoundVal> { if is_loop_inv(func, dom, hdr, v) { Some(BoundVal::Inv(v)) } else { Some(BoundVal::Const(func.value_type(v)?, const_int_of(func, v)?.0)) } }
fn match_step_int(func: &Function, next: ValueId, phi: ValueId, inc: bool) -> bool {
    let (Some(inst), Some(w)) = (def_inst(func, next), func.value_type(phi).and_then(TypeId::int_bits)) else { return false };
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || w < 32 { return false; }
    let (a, b, neg1) = (ValueId::new(ops[0]), ValueId::new(ops[1]), mask_bits(u128::MAX, w));
    let is_k = |v, want| const_int_of(func, v).is_some_and(|(c, _)| mask_bits(c, w) == want);
    match inst.op {
        Opcode::Add => { let k = if inc { 1 } else { neg1 }; (a == phi && is_k(b, k)) || (b == phi && is_k(a, k)) }
        Opcode::Sub => a == phi && is_k(b, if inc { neg1 } else { 1 }), _ => false,
    }
}
fn match_byte_eq(func: &Function, cond: ValueId, b1: ValueId, b2: ValueId) -> Option<bool> {
    let inst = def_inst(func, cond)?;
    let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::ICmp || ops.len() < 2 { return None; }
    let strip = |v| def_inst(func, v).filter(|i| i.op == Opcode::ZExt).and_then(|i| func.inst_raw_operands(&i).first().copied().map(ValueId::new)).filter(|&s| func.value_type(s) == Some(TypeId::I8)).unwrap_or(v);
    let (a, b) = (strip(ValueId::new(ops[0])), strip(ValueId::new(ops[1])));
    if !((a == b1 && b == b2) || (a == b2 && b == b1)) { return None; }
    match ICmpPred::from_u16(inst.aux)? { ICmpPred::Eq => Some(true), ICmpPred::Ne => Some(false), _ => None }
}
fn branch_of(func: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst; let term = last.is_valid().then(|| func.insts[last.index()])?;
    let ops = func.inst_raw_operands(&term);
    (term.op == Opcode::Branch && ops.len() >= 3).then(|| (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2])))
}
fn exit_branch(func: &Function, bb: BlockId, cont: BlockId, lb: &FxHashSet<BlockId>) -> Option<(ValueId, bool, BlockId)> {
    let (c, bt, bf) = branch_of(func, bb)?;
    if bt == cont && !lb.contains(&bf) { Some((c, true, bf)) } else if bf == cont && !lb.contains(&bt) { Some((c, false, bt)) } else { None }
}
fn match_byte_addr(func: &Function, dom: &DomTree, hdr: BlockId, ivs: &[IvInfo], ptr: ValueId) -> Option<ByteAddr> {
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::PtrAddOne && iv.phi_val == ptr) { return Some(ByteAddr::PtrPhi { iv_idx: k, inv_off: None }); }
    let inst = def_inst(func, ptr)?; let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::PtrOffset || ops.len() < 2 { return None; }
    let (base, off) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if func.value_type(off) != Some(TypeId::I64) { return None; }
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::PtrAddOne && iv.phi_val == base) { return Some(ByteAddr::PtrPhi { iv_idx: k, inv_off: Some(as_bound_val(func, dom, hdr, off)?) }); }
    if !is_loop_inv(func, dom, hdr, base) { return None; }
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::AddOne && iv.phi_val == off) { return Some(ByteAddr::BaseIdx { base, iv_idx: k, inv_off: None }); }
    let oinst = def_inst(func, off)?; let oops = func.inst_raw_operands(&oinst);
    if oinst.op != Opcode::Add || oops.len() < 2 { return None; }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    [(a, b), (b, a)].into_iter().find_map(|(iv_v, extra)| {
        let k = ivs.iter().position(|iv| iv.step == IvStep::AddOne && iv.phi_val == iv_v)?;
        Some(ByteAddr::BaseIdx { base, iv_idx: k, inv_off: Some(as_bound_val(func, dom, hdr, extra)?) })
    })
}
fn match_bound_cond(func: &Function, dom: &DomTree, hdr: BlockId, ivs: &[IvInfo], cond: ValueId, test_next: bool, cont_t: bool) -> Option<BoundKind> {
    let inst = def_inst(func, cond)?; let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::ICmp || ops.len() < 2 { return None; }
    let raw = ICmpPred::from_u16(inst.aux)?;
    let p = if cont_t { raw } else { match raw { ICmpPred::Eq => ICmpPred::Ne, ICmpPred::Ne => ICmpPred::Eq, ICmpPred::Slt => ICmpPred::Sge, ICmpPred::Sge => ICmpPred::Slt, ICmpPred::Sle => ICmpPred::Sgt, ICmpPred::Sgt => ICmpPred::Sle, ICmpPred::Ult => ICmpPred::Uge, ICmpPred::Uge => ICmpPred::Ult, ICmpPred::Ule => ICmpPred::Ugt, ICmpPred::Ugt => ICmpPred::Ule } };
    let swapped = match p { ICmpPred::Slt => ICmpPred::Sgt, ICmpPred::Sgt => ICmpPred::Slt, ICmpPred::Sle => ICmpPred::Sge, ICmpPred::Sge => ICmpPred::Sle, ICmpPred::Ult => ICmpPred::Ugt, ICmpPred::Ugt => ICmpPred::Ult, ICmpPred::Ule => ICmpPred::Uge, ICmpPred::Uge => ICmpPred::Ule, o => o };
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    for (a, b, pred) in [(lhs, rhs, p), (rhs, lhs, swapped)] {
        for (iv_idx, iv) in ivs.iter().enumerate() {
            let tgt = if test_next { iv.next_val } else { iv.phi_val };
            if a != tgt || func.value_type(b) != Some(iv.ty) { continue; }
            match iv.step {
                IvStep::AddOne if matches!(pred, ICmpPred::Ult | ICmpPred::Ne | ICmpPred::Slt) => { if let Some(limit) = as_bound_val(func, dom, hdr, b) { return Some(BoundKind::IntUpper { iv_idx, limit, signed: pred == ICmpPred::Slt }); } }
                IvStep::SubOne if matches!(pred, ICmpPred::Ugt | ICmpPred::Ne | ICmpPred::Sgt) => { if let Some(limit) = as_bound_val(func, dom, hdr, b) { return Some(BoundKind::Countdown { iv_idx, limit, signed: pred == ICmpPred::Sgt }); } }
                IvStep::PtrAddOne if matches!(pred, ICmpPred::Ult | ICmpPred::Ne) && is_loop_inv(func, dom, hdr, b) => return Some(BoundKind::PtrUpper { iv_idx, end_ptr: b }),
                _ => {}
            }
        }
    }
    None
}

fn match_lcp_loop(func: &Function, cfg_info: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<LcpLoop> {
    if !lp.children.is_empty() || !(1..=3).contains(&lp.blocks.len()) { return None; }
    let [latch] = *lp.latches.as_slice() else { return None };
    let hdr = lp.header;
    if hdr.index() == 0 || func.blocks[hdr.index()].cold { return None; }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if !hdr_preds.contains(&latch) { return None; }
    let outside_preds: Vec<BlockId> = hdr_preds.iter().copied().filter(|&p| p != latch).collect();
    if outside_preds.is_empty() || outside_preds.iter().any(|&p| loop_blocks.contains(&p) || !cfg_info.is_reachable(p)) { return None; }
    let has_mv = |bb| func.block_insts(bb).any(|i| func.insts[i.index()].op == Opcode::VecMovemask);
    for &op in &outside_preds {
        let last = func.blocks[op.index()].last_inst;
        if last.is_invalid() || !matches!(func.insts[last.index()].op, Opcode::Jump | Opcode::Branch | Opcode::Switch) { return None; }
        if cfg_info.succs(op).iter().any(|&s1| s1 != hdr && (has_mv(s1) || cfg_info.succs(s1).iter().any(|&s2| s2 != hdr && has_mv(s2)))) { return None; }
    }
    let (mut non_const, mut loads) = (0usize, Vec::with_capacity(2));
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() && func.value_type(inst.result).is_some_and(TypeId::is_vec) { return None; }
            match inst.op {
                Opcode::Phi if bb == hdr => {}
                Opcode::Branch | Opcode::Jump => {}
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && func.value_type(inst.result) == Some(TypeId::I8) => {
                    if loads.len() >= 2 { return None; }
                    loads.push((bb, inst.result, ValueId::new(*func.inst_raw_operands(&inst).first()?)));
                }
                Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::PtrOffset
                | Opcode::PtrToInt | Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Not
                | Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::Bitcast | Opcode::ICmp | Opcode::Select
                | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return None,
            }
            if !matches!(inst.op, Opcode::Phi | Opcode::ConstInt | Opcode::ConstZero | Opcode::LifetimeStart | Opcode::LifetimeEnd) { non_const += 1; if non_const > 40 { return None; } }
        }
    }
    if loads.len() != 2 || loads[0].0 != loads[1].0 { return None; }
    let ((cmp_bb, b1, ptr1), (_, b2, ptr2)) = (loads[0], loads[1]);
    let mut ivs = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi { break; }
        let incs = func.phi_incomings(&inst);
        if incs.len() != outside_preds.len() + 1 || !outside_preds.iter().all(|&op| incs.iter().any(|&(p, _)| p == op)) { return None; }
        let (_, next_val) = incs.iter().copied().find(|&(p, _)| p == latch)?;
        let ty = func.value_type(inst.result)?;
        let step = if next_val == inst.result { IvStep::Invariant }
        else if ty == TypeId::PTR && def_inst(func, next_val).is_some_and(|i| { let o = func.inst_raw_operands(&i); i.op == Opcode::PtrOffset && o.len() >= 2 && ValueId::new(o[0]) == inst.result && const_int_of(func, ValueId::new(o[1])).is_some_and(|(c, _)| c == 1) }) { IvStep::PtrAddOne }
        else if matches!(ty, TypeId::I32 | TypeId::I64) && match_step_int(func, next_val, inst.result, true) { IvStep::AddOne }
        else if matches!(ty, TypeId::I32 | TypeId::I64) && match_step_int(func, next_val, inst.result, false) { IvStep::SubOne }
        else { return None };
        ivs.push(IvInfo { phi_iid: iid, phi_val: inst.result, next_val, ty, step });
    }
    if ivs.is_empty() { return None; }
    let (addr1, addr2) = (match_byte_addr(func, dom, hdr, &ivs, ptr1)?, match_byte_addr(func, dom, hdr, &ivs, ptr2)?);
    let jump_to = |bb: BlockId| { let l = func.blocks[bb.index()].last_inst; l.is_valid().then(|| func.insts[l.index()]).filter(|t| t.op == Opcode::Jump).and_then(|t| func.inst_raw_operands(&t).first().copied().map(BlockId::new)) };
    let (is_top, bound_bb, bound, mismatch_exit, bound_exit, cmp_bool) = if lp.blocks.len() == 1 {
        if latch != hdr || cmp_bb != hdr { return None; }
        let (cond, cont_t, exit_bb) = exit_branch(func, hdr, hdr, &loop_blocks)?;
        let cinst = def_inst(func, cond)?; let cops = func.inst_raw_operands(&cinst);
        let want = if cont_t { Opcode::And } else { Opcode::Or };
        if cinst.op != want || cops.len() < 2 { return None; }
        let (x, y) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (bk, bc) = [(x, y), (y, x)].into_iter().find_map(|(bc, lc)| (match_byte_eq(func, bc, b1, b2) == Some(cont_t)).then(|| match_bound_cond(func, dom, hdr, &ivs, lc, true, cont_t).map(|bk| (bk, bc))).flatten())?;
        (false, hdr, bk, exit_bb, exit_bb, Some((bc, cont_t)))
    } else if cmp_bb != hdr {
        if cfg_info.preds(cmp_bb) != [hdr] { return None; }
        let (bcond, cont_t, bound_exit) = exit_branch(func, hdr, cmp_bb, &loop_blocks)?;
        let bk = match_bound_cond(func, dom, hdr, &ivs, bcond, false, cont_t)?;
        let (ccond, ct, cf) = branch_of(func, cmp_bb)?;
        let (mt, mis_exit) = if match_byte_eq(func, ccond, b1, b2)? { (ct, cf) } else { (cf, ct) };
        let ok = !loop_blocks.contains(&mis_exit) && if lp.blocks.len() == 2 { cmp_bb == latch && mt == hdr } else { mt == latch && latch != cmp_bb && cfg_info.preds(latch) == [cmp_bb] && jump_to(latch) == Some(hdr) };
        if !ok { return None; }
        (true, hdr, bk, mis_exit, bound_exit, None)
    } else {
        if latch == hdr { return None; }
        let (ccond, ct, cf) = branch_of(func, hdr)?;
        let (mt, mis_exit) = if match_byte_eq(func, ccond, b1, b2)? { (ct, cf) } else { (cf, ct) };
        let ok = !loop_blocks.contains(&mis_exit) && if lp.blocks.len() == 2 { mt == latch && cfg_info.preds(latch) == [hdr] } else { mt != hdr && mt != latch && cfg_info.preds(mt) == [hdr] && cfg_info.preds(latch) == [mt] && jump_to(mt) == Some(latch) };
        if !ok { return None; }
        let (bcond, cont_t, bound_exit) = exit_branch(func, latch, hdr, &loop_blocks)?;
        let bk = match_bound_cond(func, dom, hdr, &ivs, bcond, true, cont_t)?;
        (false, latch, bk, mis_exit, bound_exit, None)
    };
    let is_eh = |bb| func.block_insts(bb).find(|&i| func.insts[i.index()].op != Opcode::Phi).is_some_and(|i| matches!(func.insts[i.index()].op, Opcode::LandingPad | Opcode::CatchPad | Opcode::CleanupPad | Opcode::CatchSwitch));
    if is_eh(mismatch_exit) || is_eh(bound_exit) { return None; }
    let classify = |v: ValueId, is_mis: bool| -> Option<ExitExpr> {
        if is_loop_inv(func, dom, hdr, v) { return Some(ExitExpr::Inv(v)); }
        if let Some((bits, _)) = const_int_of(func, v) { return Some(ExitExpr::Const(func.value_type(v)?, bits)); }
        for (k, iv) in ivs.iter().enumerate() {
            if v == iv.phi_val { return Some(ExitExpr::Iv { iv_idx: k, delta: if is_mis || is_top { 0 } else { -1 } }); }
            if v == iv.next_val { return Some(ExitExpr::Iv { iv_idx: k, delta: if is_mis || is_top { 1 } else { 0 } }); }
        }
        cmp_bool.filter(|&(cv, _)| cv == v).map(|(_, eq)| ExitExpr::CmpBool(eq))
    };
    let is_loop_def = |v: ValueId| func.value_meta(v).is_some_and(|m| !m.flags.contains(ValueFlags::IS_PARAM) && (m.def as usize) < func.inst_links.len() && loop_blocks.contains(&func.inst_links[m.def as usize].block));
    let (mut mis_phis, mut bnd_phis, mut lcssa_entries, mut lcssa_rewrites) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut lcssa_idx: FxHashMap<(BlockId, ValueId), usize> = FxHashMap::default();
    let mut record_lcssa = |check_bb: BlockId, v: ValueId, site: RewriteUse| -> bool {
        let def_bb = func.inst_links[func.value_meta(v).unwrap().def as usize].block;
        let (exit_bb, em, eb) = if mismatch_exit != bound_exit {
            if cfg_info.preds(mismatch_exit) == [cmp_bb] && dom.dominates(mismatch_exit, check_bb) { let Some(e) = classify(v, true) else { return false }; (mismatch_exit, Some(e), None) }
            else if cfg_info.preds(bound_exit) == [bound_bb] && dom.dominates(bound_exit, check_bb) { let Some(e) = classify(v, false) else { return false }; (bound_exit, None, Some(e)) }
            else { return false; }
        } else if !cfg_info.preds(mismatch_exit).is_empty() && cfg_info.preds(mismatch_exit).iter().all(|&p| p == cmp_bb || p == bound_bb) && dom.dominates(mismatch_exit, check_bb) && dom.dominates(def_bb, cmp_bb) && dom.dominates(def_bb, bound_bb) {
            let (Some(em), Some(eb)) = (classify(v, true), classify(v, false)) else { return false }; (mismatch_exit, Some(em), Some(eb))
        } else { return false; };
        let idx = *lcssa_idx.entry((exit_bb, v)).or_insert_with(|| { lcssa_entries.push((exit_bb, v, em, eb)); lcssa_entries.len() - 1 });
        lcssa_rewrites.push((idx, site)); true
    };
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) { continue; }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                for (pred, val) in func.phi_incomings(&inst) {
                    if loop_blocks.contains(&pred) {
                        let mut hit = false;
                        if bb == mismatch_exit && pred == cmp_bb { mis_phis.push((iid, classify(val, true)?)); hit = true; }
                        if bb == bound_exit && pred == bound_bb { bnd_phis.push((iid, classify(val, false)?)); hit = true; }
                        if !hit { return None; }
                    } else if is_loop_def(val) && !record_lcssa(pred, val, RewriteUse::PhiPred(iid, pred)) { return None; }
                }
            } else {
                let mut ok = true;
                for_each_inst_value_use(func, &inst, |v| if ok && is_loop_def(v) { ok = record_lcssa(bb, v, RewriteUse::Inst(iid)); });
                if !ok { return None; }
            }
        }
    }
    Some(LcpLoop { hdr, latch, cmp_bb, bound_bb, mismatch_exit, bound_exit, outside_preds, ivs, addr1, addr2, bound, mismatch_phis: mis_phis, bound_phis: bnd_phis, lcssa_entries, lcssa_rewrites })
}

fn insert_phi_at_top(func: &mut Function, bb: BlockId, ty: TypeId, incs: &[(BlockId, ValueId)]) -> (InstId, ValueId) {
    let mut w = Vec::with_capacity(incs.len() * 2);
    for &(p, v) in incs { w.push(p.raw()); w.push(v.raw()); }
    let (ops_start, ops_len) = func.push_operands(&w);
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let inst = Inst { op: Opcode::Phi, flags: InstFlags::NONE, aux: 0, ops_len, ops_start, result: vid };
    let first = func.blocks[bb.index()].first_inst;
    (if first.is_valid() { func.insert_inst_before(first, inst) } else { func.append_inst(bb, inst) }, vid)
}
fn mat_bound(b: &mut FunctionBuilder<'_>, bv: BoundVal) -> ValueId { match bv { BoundVal::Inv(v) => v, BoundVal::Const(ty, bits) => b.const_int(ty, bits) } }
fn emit_init_ptr(b: &mut FunctionBuilder<'_>, addr: ByteAddr, init_vals: &[ValueId]) -> ValueId {
    match addr {
        ByteAddr::PtrPhi { iv_idx, inv_off } => match inv_off { Some(o) => { let ov = mat_bound(b, o); b.ptr_offset(init_vals[iv_idx], ov) } None => init_vals[iv_idx] },
        ByteAddr::BaseIdx { base, iv_idx, inv_off } => { let mut i = init_vals[iv_idx]; if let Some(o) = inv_off { let ov = mat_bound(b, o); i = b.add(i, ov); } b.ptr_offset(base, i) }
    }
}
fn advance_iv(b: &mut FunctionBuilder<'_>, init: ValueId, step: IvStep, ty: TypeId, adv: ValueId, delta: i8) -> ValueId {
    if step == IvStep::Invariant { return init; }
    let eff = match delta { 1 => { let c1 = b.const_int(TypeId::I64, 1); b.add(adv, c1) } -1 => { let c1 = b.const_int(TypeId::I64, 1); b.sub(adv, c1) } _ => adv };
    match step {
        IvStep::Invariant => init, IvStep::PtrAddOne => b.ptr_offset(init, eff),
        IvStep::AddOne => { let d = if ty == TypeId::I64 { eff } else { b.cast(Opcode::Trunc, eff, ty) }; b.add(init, d) }
        IvStep::SubOne => { let d = if ty == TypeId::I64 { eff } else { b.cast(Opcode::Trunc, eff, ty) }; b.sub(init, d) }
    }
}
fn emit_exit_jump(b: &mut FunctionBuilder<'_>, from: BlockId, phis: &[(InstId, ExitExpr)], m: &LcpLoop, init_vals: &[ValueId], adv: ValueId, is_mis: bool) {
    for &(piid, expr) in phis {
        let val = match expr {
            ExitExpr::Inv(v) => v, ExitExpr::Const(ty, bits) => b.const_int(ty, bits),
            ExitExpr::CmpBool(eq) => b.const_int(TypeId::I1, u128::from(if is_mis { !eq } else { eq })),
            ExitExpr::Iv { iv_idx, delta } => advance_iv(b, init_vals[iv_idx], m.ivs[iv_idx].step, m.ivs[iv_idx].ty, adv, delta),
        };
        b.add_phi_incoming(piid, from, val);
    }
    b.jump(if is_mis { m.mismatch_exit } else { m.bound_exit });
}

fn apply_lcp_simd(func: &mut Function, m: &LcpLoop) {
    let (mut mis_phis, mut bnd_phis, mut lcssa_vals) = (m.mismatch_phis.clone(), m.bound_phis.clone(), Vec::with_capacity(m.lcssa_entries.len()));
    for &(exit_bb, val, em, eb) in &m.lcssa_entries {
        let incs: &[(BlockId, ValueId)] = match (em.is_some(), eb.is_some()) {
            (true, true) if m.cmp_bb != m.bound_bb => &[(m.cmp_bb, val), (m.bound_bb, val)],
            (true, _) => &[(m.cmp_bb, val)], (false, true) => &[(m.bound_bb, val)], (false, false) => unreachable!(),
        };
        let (piid, pval) = insert_phi_at_top(func, exit_bb, func.value_type(val).unwrap(), incs);
        if let Some(e) = em { mis_phis.push((piid, e)); }
        if let Some(e) = eb { bnd_phis.push((piid, e)); }
        lcssa_vals.push(pval);
    }
    for &(idx, site) in &m.lcssa_rewrites {
        let (old_v, new_v) = (m.lcssa_entries[idx].1, lcssa_vals[idx]);
        match site {
            RewriteUse::Inst(iid) => { replace_use_in_inst(func, iid, old_v, new_v); }
            RewriteUse::PhiPred(iid, pred) => {
                let (start, len) = operand_pool_span(func, &func.insts[iid.index()]);
                for i in (0..len.saturating_sub(1)).step_by(2) {
                    if func.operand_pool[start + i] == pred.raw() && func.operand_pool[start + i + 1] == old_v.raw() { func.operand_pool[start + i + 1] = new_v.raw(); }
                }
            }
        }
    }
    let region = func.blocks[m.hdr.index()].region;
    let pre_bb = func.create_block(); func.blocks[pre_bb.index()].region = region;
    let mut init_vals = Vec::with_capacity(m.ivs.len());
    for iv in &m.ivs {
        let out: Vec<_> = func.phi_incomings(&func.insts[iv.phi_iid.index()]).into_iter().filter(|&(p, _)| p != m.latch).collect();
        init_vals.push(if out.len() == 1 { out[0].1 } else { insert_phi_at_top(func, pre_bb, iv.ty, &out).1 });
        let (ops_start, ops_len) = func.push_operands(&[m.latch.raw(), iv.next_val.raw()]);
        let p = &mut func.insts[iv.phi_iid.index()]; (p.ops_start, p.ops_len) = (ops_start, ops_len);
    }
    for &op in &m.outside_preds { replace_terminator_target(func, op, m.hdr, pre_bb); }
    let mut b = FunctionBuilder::new(func);
    let [guard_bb, setup_bb, vec_bb, vec_step_bb, vec_hit_bb, swar_chk_bb, swar_bb, swar_hit_bb, swar_step_bb, tail_bb, tail_zero_bb, tail_scalar_bb] =
        std::array::from_fn(|_| { let bb = b.create_block(); b.set_block_region(bb, region); bb });
    b.switch_to_block(pre_bb);
    let (ordered, lim_opt) = match m.bound {
        BoundKind::IntUpper { iv_idx, limit, signed } => { let l = mat_bound(&mut b, limit); (b.icmp(if signed { ICmpPred::Slt } else { ICmpPred::Ult }, init_vals[iv_idx], l), Some(l)) }
        BoundKind::Countdown { iv_idx, limit, signed } => { let l = mat_bound(&mut b, limit); (b.icmp(if signed { ICmpPred::Sgt } else { ICmpPred::Ugt }, init_vals[iv_idx], l), Some(l)) }
        BoundKind::PtrUpper { iv_idx, end_ptr } => (b.icmp(ICmpPred::Ult, init_vals[iv_idx], end_ptr), None),
    };
    b.branch(ordered, guard_bb, m.hdr);
    for (k, iv) in m.ivs.iter().enumerate() { b.add_phi_incoming(iv.phi_iid, pre_bb, init_vals[k]); }
    b.switch_to_block(guard_bb);
    let rem_0 = match m.bound {
        BoundKind::IntUpper { iv_idx, .. } => { let d = b.sub(lim_opt.unwrap(), init_vals[iv_idx]); if m.ivs[iv_idx].ty == TypeId::I64 { d } else { b.cast(Opcode::ZExt, d, TypeId::I64) } }
        BoundKind::Countdown { iv_idx, .. } => { let d = b.sub(init_vals[iv_idx], lim_opt.unwrap()); if m.ivs[iv_idx].ty == TypeId::I64 { d } else { b.cast(Opcode::ZExt, d, TypeId::I64) } }
        BoundKind::PtrUpper { iv_idx, end_ptr } => { let (e, s) = (b.cast(Opcode::PtrToInt, end_ptr, TypeId::I64), b.cast(Opcode::PtrToInt, init_vals[iv_idx], TypeId::I64)); b.sub(e, s) }
    };
    let c8 = b.const_int(TypeId::I64, 8); let ge8 = b.icmp(ICmpPred::Uge, rem_0, c8); b.branch(ge8, setup_bb, m.hdr);
    for (k, iv) in m.ivs.iter().enumerate() { b.add_phi_incoming(iv.phi_iid, guard_bb, init_vals[k]); }
    b.switch_to_block(setup_bb);
    let (p1_0, p2_0) = (emit_init_ptr(&mut b, m.addr1, &init_vals), emit_init_ptr(&mut b, m.addr2, &init_vals));
    let (c16, c0_16, c0_64, c3_64) = (b.const_int(TypeId::I64, 16), b.const_int(TypeId::I16, 0), b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 3));
    let ge16 = b.icmp(ICmpPred::Uge, rem_0, c16); b.branch(ge16, vec_bb, swar_bb);
    b.switch_to_block(vec_bb);
    let ((vp1_p, vp1), (vp2_p, vp2), (vrem_p, vrem)) = (b.phi(TypeId::PTR, &[(setup_bb, p1_0)]), b.phi(TypeId::PTR, &[(setup_bb, p2_0)]), b.phi(TypeId::I64, &[(setup_bb, rem_0)]));
    let (v1, v2) = (b.load(vp1, TypeId::V128_I8, 1), b.load(vp2, TypeId::V128_I8, 1));
    let neq = b.icmp(ICmpPred::Ne, v1, v2); let mask = b.vec_movemask(neq, TypeId::I16); let vhit = b.icmp(ICmpPred::Ne, mask, c0_16); b.branch(vhit, vec_hit_bb, vec_step_bb);
    b.switch_to_block(vec_step_bb);
    let (vp1_n, vp2_n, vrem_n) = (b.ptr_offset(vp1, c16), b.ptr_offset(vp2, c16), b.sub(vrem, c16));
    b.add_phi_incoming(vp1_p, vec_step_bb, vp1_n); b.add_phi_incoming(vp2_p, vec_step_bb, vp2_n); b.add_phi_incoming(vrem_p, vec_step_bb, vrem_n);
    let more16 = b.icmp(ICmpPred::Uge, vrem_n, c16); b.branch(more16, vec_bb, swar_chk_bb);
    b.switch_to_block(vec_hit_bb);
    let lane16 = b.unop(Opcode::Ctz, InstFlags::NONE, mask); let (lane, before_v) = (b.cast(Opcode::ZExt, lane16, TypeId::I64), b.sub(rem_0, vrem));
    let adv_v = b.add(before_v, lane); emit_exit_jump(&mut b, vec_hit_bb, &mis_phis, m, &init_vals, adv_v, true);
    b.switch_to_block(swar_chk_bb); let has8 = b.icmp(ICmpPred::Uge, vrem_n, c8); b.branch(has8, swar_bb, tail_bb);
    b.switch_to_block(swar_bb);
    let ((_, sp1), (_, sp2), (_, srem)) = (b.phi(TypeId::PTR, &[(setup_bb, p1_0), (swar_chk_bb, vp1_n)]), b.phi(TypeId::PTR, &[(setup_bb, p2_0), (swar_chk_bb, vp2_n)]), b.phi(TypeId::I64, &[(setup_bb, rem_0), (swar_chk_bb, vrem_n)]));
    let (w1, w2) = (b.load(sp1, TypeId::I64, 1), b.load(sp2, TypeId::I64, 1));
    let diff = b.binop(Opcode::Xor, InstFlags::NONE, w1, w2); let swar_hit = b.icmp(ICmpPred::Ne, diff, c0_64); b.branch(swar_hit, swar_hit_bb, swar_step_bb);
    b.switch_to_block(swar_hit_bb);
    let tz = b.unop(Opcode::Ctz, InstFlags::NONE, diff); let (slane, before_s) = (b.binop(Opcode::LShr, InstFlags::NONE, tz, c3_64), b.sub(rem_0, srem));
    let adv_s = b.add(before_s, slane); emit_exit_jump(&mut b, swar_hit_bb, &mis_phis, m, &init_vals, adv_s, true);
    b.switch_to_block(swar_step_bb); let srem_n = b.sub(srem, c8); b.jump(tail_bb);
    b.switch_to_block(tail_bb); let (_, trem) = b.phi(TypeId::I64, &[(swar_chk_bb, vrem_n), (swar_step_bb, srem_n)]); let is_zero = b.icmp(ICmpPred::Eq, trem, c0_64); b.branch(is_zero, tail_zero_bb, tail_scalar_bb);
    b.switch_to_block(tail_zero_bb); emit_exit_jump(&mut b, tail_zero_bb, &bnd_phis, m, &init_vals, rem_0, false);
    b.switch_to_block(tail_scalar_bb); let adv_t = b.sub(rem_0, trem);
    for (k, iv) in m.ivs.iter().enumerate() { let u = advance_iv(&mut b, init_vals[k], iv.step, iv.ty, adv_t, 0); b.add_phi_incoming(iv.phi_iid, tail_scalar_bb, u); }
    b.jump(m.hdr); b.finish();
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FuncId, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter, Module, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};
    #[derive(Clone, Copy)]
    enum Shape { TopIdx, BottomPtr, TopPtrEnd }
    fn build_lcp(target: TargetSpec, shape: Shape) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("lcp", vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (p1, p2, limit) = (b.param(0), b.param(1), b.param(2));
        match shape {
            Shape::TopIdx => {
                let [entry, hdr, body, latch, exit] = std::array::from_fn(|_| b.create_block());
                b.switch_to_block(entry); let (z, one) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1)); b.jump(hdr);
                b.switch_to_block(hdr); let (i_phi, i) = b.phi(TypeId::I64, &[(entry, z)]); let ok = b.icmp(ICmpPred::Ult, i, limit); b.branch(ok, body, exit);
                b.switch_to_block(body); let (a1, a2) = (b.ptr_offset(p1, i), b.ptr_offset(p2, i)); let (b1, b2) = (b.load(a1, TypeId::I8, 1), b.load(a2, TypeId::I8, 1)); let eq = b.icmp(ICmpPred::Eq, b1, b2); b.branch(eq, latch, exit);
                b.switch_to_block(latch); let i_n = b.add(i, one); b.add_phi_incoming(i_phi, latch, i_n); b.jump(hdr);
                b.switch_to_block(exit); b.ret(&[i]);
            }
            Shape::BottomPtr => {
                let [entry, hdr, latch, mis, bnd] = std::array::from_fn(|_| b.create_block());
                b.switch_to_block(entry); let (z, one) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1)); let emp = b.icmp(ICmpPred::Eq, limit, z); b.branch(emp, bnd, hdr);
                b.switch_to_block(hdr);
                let ((p1_p, cp1), (p2_p, cp2)) = (b.phi(TypeId::PTR, &[(entry, p1)]), b.phi(TypeId::PTR, &[(entry, p2)]));
                let ((r_p, rem), (i_p, i)) = (b.phi(TypeId::I64, &[(entry, limit)]), b.phi(TypeId::I64, &[(entry, z)]));
                let (b1, b2) = (b.load(cp1, TypeId::I8, 1), b.load(cp2, TypeId::I8, 1)); let ne = b.icmp(ICmpPred::Ne, b1, b2); b.branch(ne, mis, latch);
                b.switch_to_block(latch);
                let (p1_n, p2_n, r_n, i_n) = (b.ptr_offset(cp1, one), b.ptr_offset(cp2, one), b.sub(rem, one), b.add(i, one));
                b.add_phi_incoming(p1_p, latch, p1_n); b.add_phi_incoming(p2_p, latch, p2_n); b.add_phi_incoming(r_p, latch, r_n); b.add_phi_incoming(i_p, latch, i_n);
                let c0 = b.const_int(TypeId::I64, 0); let more = b.icmp(ICmpPred::Ne, r_n, c0); b.branch(more, hdr, bnd);
                b.switch_to_block(mis); b.ret(&[i]);
                b.switch_to_block(bnd); let (_, res) = b.phi(TypeId::I64, &[(entry, z), (latch, i_n)]); b.ret(&[res]);
            }
            Shape::TopPtrEnd => {
                let [entry, hdr, body, exit] = std::array::from_fn(|_| b.create_block());
                b.switch_to_block(entry); let one = b.const_int(TypeId::I64, 1); let end1 = b.ptr_offset(p1, limit); b.jump(hdr);
                b.switch_to_block(hdr); let ((p1_p, cp1), (p2_p, cp2)) = (b.phi(TypeId::PTR, &[(entry, p1)]), b.phi(TypeId::PTR, &[(entry, p2)])); let more = b.icmp(ICmpPred::Ne, cp1, end1); b.branch(more, body, exit);
                b.switch_to_block(body); let (b1, b2) = (b.load(cp1, TypeId::I8, 1), b.load(cp2, TypeId::I8, 1)); let (p1_n, p2_n) = (b.ptr_offset(cp1, one), b.ptr_offset(cp2, one));
                b.add_phi_incoming(p1_p, body, p1_n); b.add_phi_incoming(p2_p, body, p2_n); let eq = b.icmp(ICmpPred::Eq, b1, b2); b.branch(eq, hdr, exit);
                b.switch_to_block(exit); let (ci, bi) = (b.cast(Opcode::PtrToInt, cp1, TypeId::I64), b.cast(Opcode::PtrToInt, p1, TypeId::I64)); let d = b.sub(ci, bi); b.ret(&[d]);
            }
        }
        b.finish(); let m = mb.finish(); verify_module(&m).unwrap(); (m, fid)
    }
    fn eval_lcp(m: &Module, fid: FuncId, a: &[u8], b: &[u8], limit: usize) -> u64 {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        let (pa, pb) = (vm.memory_mut().alloc_external(a, 1, false), vm.memory_mut().alloc_external(b, 1, false));
        let InterpStatus::Returned(out) = vm.run(fid, &[InterpValue::Ptr(pa), InterpValue::Ptr(pb), InterpValue::i64(limit as i64)]).unwrap().status else { panic!("trap") };
        out[0].as_u64().unwrap()
    }
    #[test]
    fn byte_lcp_simd_matches_scalar_with_exact_bounds() {
        let limits = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 50];
        for (triple, shapes) in [("aarch64-apple-darwin", &[Shape::TopIdx, Shape::BottomPtr, Shape::TopPtrEnd][..]), ("x86_64-unknown-linux-gnu", &[Shape::TopIdx, Shape::BottomPtr][..])] {
            let target = TargetSpec::parse(triple).unwrap(); let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            for &shape in shapes {
                let (mut opt, fid) = build_lcp(target, shape); let orig = opt.clone(); let mut ac = FunctionAnalysisCache::default();
                assert!(super::run(opt.defined_func_mut(fid).unwrap(), Some(&orig), &cfg, &mut ac));
                verify_module(&opt).unwrap();
                assert!(!super::run(opt.defined_func_mut(fid).unwrap(), Some(&orig), &cfg, &mut ac));
                let f = opt.defined_func(fid).unwrap();
                let mv: Vec<_> = f.insts.iter().filter(|i| i.op == Opcode::VecMovemask).map(|i| i.result).collect();
                assert_eq!(mv.len(), 1);
                assert!(f.insts.iter().all(|i| i.op != Opcode::Phi || !f.phi_incomings(i).iter().any(|&(_, v)| mv.contains(&v))));
                for &limit in &limits {
                    let a: Vec<u8> = (0..limit).map(|i| (i as u8).wrapping_mul(31).wrapping_add(7)).collect();
                    for pos in 0..=limit {
                        let mut b = a.clone(); if pos < limit { b[pos] ^= 1; }
                        let (got, want) = (eval_lcp(&opt, fid, &a, &b, limit), eval_lcp(&orig, fid, &a, &b, limit));
                        assert_eq!(got, pos as u64, "{triple} limit={limit} pos={pos}");
                        assert_eq!(got, want, "{triple} limit={limit} pos={pos}");
                    }
                }
            }
        }
    }
}
