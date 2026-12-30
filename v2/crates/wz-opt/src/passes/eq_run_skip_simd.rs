//! General 16-byte SIMD equal-byte run-skip vectorizer (`eq_run_skip_simd`).
//!
//! Recognizes side-effect-free single-latch inner loops (1–3 blocks) scanning forward
//! over contiguous bytes while `ptr[i] == inv_byte` (both index-IV `ptr_offset(base, i)`
//! and pointer-IV `p = ptr_offset(p, 1)` forms, including inclusive `u8`/`i64` ranges
//! like `for b in start..=255`). Prepends a 16-byte `V128_I8` (`Load` + `VecSplat` +
//! `ICmp::Ne` + `VecMovemask` + `Ctz`) fast path and always re-enters the original scalar
//! header at the first differing byte or tail so all exit Phis and dominance stay exact.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, DomTree, LoopInfo, Tier};
use crate::passes::util::{const_int_of, mask_bits, replace_terminator_target};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

const MAX_EQ_RUN_LOOPS_PER_FN: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum IvStep {
    AddOne,
    SubOne,
    PtrAddOne,
    Invariant,
}

struct IvInfo {
    phi_iid: InstId,
    phi_val: ValueId,
    next_val: ValueId,
    ty: TypeId,
    step: IvStep,
}

#[derive(Clone, Copy)]
enum BoundVal {
    Inv(ValueId),
    Const(TypeId, u128),
}

#[derive(Clone, Copy)]
enum BoundKind {
    IntUpper {
        iv_idx: usize,
        limit: BoundVal,
        is_signed: bool,
        is_inclusive: bool,
    },
    Countdown {
        iv_idx: usize,
        limit: BoundVal,
        is_signed: bool,
    },
    PtrUpper {
        iv_idx: usize,
        end_ptr: ValueId,
        is_inclusive: bool,
    },
}

#[derive(Clone, Copy)]
enum ByteAddr {
    PtrPhi {
        iv_idx: usize,
        inv_off: Option<BoundVal>,
    },
    BaseIdx {
        base: ValueId,
        iv_idx: usize,
        inv_off: Option<BoundVal>,
        zext_idx: bool,
    },
}

#[derive(Clone, Copy)]
enum InvByte {
    ValI8(ValueId),
    Const(u8),
    TruncInv(ValueId),
}

struct EqRunLoop {
    hdr: BlockId,
    latch: BlockId,
    is_top_tested: bool,
    outside_preds: Vec<BlockId>,
    ivs: Vec<IvInfo>,
    addr: ByteAddr,
    inv_byte: InvByte,
    bound: BoundKind,
}

pub(super) fn run(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }
    let has_i8_load = func.insts.iter().any(|i| {
        i.op == Opcode::Load
            && !i.flags.contains(InstFlags::VOLATILE)
            && i.result.is_valid()
            && func.value_type(i.result) == Some(TypeId::I8)
    });
    if !has_i8_load {
        return false;
    }
    let mut transformed: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;
    for _ in 0..MAX_EQ_RUN_LOOPS_PER_FN {
        let next = {
            let (cfg_info, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
            loops.loops.iter().find_map(|lp| {
                (!transformed.contains(&lp.header)
                    && !func.blocks[lp.header.index()].cold
                    && tiers.tier(lp.header) != Tier::Cold)
                    .then(|| match_eq_run_skip(func, cfg_info, dom, lp))
                    .flatten()
            })
        };
        let Some(m) = next else { break };
        transformed.insert(m.hdr);
        apply_eq_run_skip(func, &m);
        analyses.invalidate(PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let m = func.value_meta(v)?;
    (!m.flags.contains(ValueFlags::IS_PARAM))
        .then(|| func.insts.get(m.def as usize).copied())
        .flatten()
}

fn is_loop_inv(func: &Function, dom: &DomTree, hdr: BlockId, v: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else { return false };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let idx = m.def as usize;
    idx < func.inst_links.len() && {
        let bb = func.inst_links[idx].block;
        bb.is_valid() && bb != hdr && dom.dominates(bb, hdr)
    }
}

fn as_bound_val(func: &Function, dom: &DomTree, hdr: BlockId, v: ValueId) -> Option<BoundVal> {
    if let Some((bits, _)) = const_int_of(func, v) {
        Some(BoundVal::Const(func.value_type(v)?, bits))
    } else if is_loop_inv(func, dom, hdr, v) {
        Some(BoundVal::Inv(v))
    } else {
        None
    }
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
    }
}

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Uge => ICmpPred::Ule,
        other => other,
    }
}

fn branch_of(func: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    let term = last.is_valid().then(|| func.insts[last.index()])?;
    let ops = func.inst_raw_operands(&term);
    (term.op == Opcode::Branch && ops.len() >= 3)
        .then(|| (ValueId::new(ops[0]), BlockId::new(ops[1]), BlockId::new(ops[2])))
}

fn exit_branch(
    func: &Function,
    bb: BlockId,
    cont: BlockId,
    lb: &FxHashSet<BlockId>,
) -> Option<(ValueId, bool)> {
    let (c, bt, bf) = branch_of(func, bb)?;
    if bt == cont && !lb.contains(&bf) {
        Some((c, true))
    } else if bf == cont && !lb.contains(&bt) {
        Some((c, false))
    } else {
        None
    }
}

fn match_step_int(func: &Function, next: ValueId, phi: ValueId, inc: bool) -> bool {
    let (Some(inst), Some(w)) = (
        def_inst(func, next),
        func.value_type(phi).and_then(TypeId::int_bits),
    ) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || !matches!(w, 8 | 16 | 32 | 64) {
        return false;
    }
    let (a, b, neg1) = (ValueId::new(ops[0]), ValueId::new(ops[1]), mask_bits(u128::MAX, w));
    let is_k = |v, want| const_int_of(func, v).is_some_and(|(c, _)| mask_bits(c, w) == want);
    match inst.op {
        Opcode::Add => {
            let k = if inc { 1 } else { neg1 };
            (a == phi && is_k(b, k)) || (b == phi && is_k(a, k))
        }
        Opcode::Sub => a == phi && is_k(b, if inc { neg1 } else { 1 }),
        _ => false,
    }
}

fn strip_idx_iv(func: &Function, ivs: &[IvInfo], v: ValueId) -> Option<(usize, bool)> {
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::AddOne && iv.phi_val == v) {
        return (ivs[k].ty == TypeId::I64).then_some((k, false));
    }
    let zi = def_inst(func, v)?;
    if zi.op != Opcode::ZExt {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(&zi).first()?);
    let k = ivs.iter().position(|iv| iv.step == IvStep::AddOne && iv.phi_val == src)?;
    matches!(ivs[k].ty, TypeId::I8 | TypeId::I16 | TypeId::I32).then_some((k, true))
}

fn match_byte_addr(
    func: &Function,
    dom: &DomTree,
    hdr: BlockId,
    ivs: &[IvInfo],
    ptr: ValueId,
) -> Option<ByteAddr> {
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::PtrAddOne && iv.phi_val == ptr) {
        return Some(ByteAddr::PtrPhi { iv_idx: k, inv_off: None });
    }
    let inst = def_inst(func, ptr)?;
    let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::PtrOffset || ops.len() < 2 {
        return None;
    }
    let (base, off) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if func.value_type(off) != Some(TypeId::I64) {
        return None;
    }
    if let Some(k) = ivs.iter().position(|iv| iv.step == IvStep::PtrAddOne && iv.phi_val == base) {
        return Some(ByteAddr::PtrPhi {
            iv_idx: k,
            inv_off: Some(as_bound_val(func, dom, hdr, off)?),
        });
    }
    if !is_loop_inv(func, dom, hdr, base) {
        return None;
    }
    if let Some((k, zext_idx)) = strip_idx_iv(func, ivs, off) {
        return Some(ByteAddr::BaseIdx { base, iv_idx: k, inv_off: None, zext_idx });
    }
    let oinst = def_inst(func, off)?;
    let oops = func.inst_raw_operands(&oinst);
    if oinst.op != Opcode::Add || oops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    [(a, b), (b, a)].into_iter().find_map(|(iv_v, extra)| {
        let (k, zext_idx) = strip_idx_iv(func, ivs, iv_v)?;
        Some(ByteAddr::BaseIdx {
            base,
            iv_idx: k,
            inv_off: Some(as_bound_val(func, dom, hdr, extra)?),
            zext_idx,
        })
    })
}

fn match_inv_byte_cmp(
    func: &Function,
    dom: &DomTree,
    hdr: BlockId,
    cond: ValueId,
    load_byte: ValueId,
) -> Option<(InvByte, bool)> {
    let inst = def_inst(func, cond)?;
    let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::ICmp || ops.len() < 2 {
        return None;
    }
    let eq_on_true = match ICmpPred::from_u16(inst.aux)? {
        ICmpPred::Eq => true,
        ICmpPred::Ne => false,
        _ => return None,
    };
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let is_load_byte = |v: ValueId| -> Option<bool> {
        if v == load_byte {
            return Some(false);
        }
        let mut cur = v;
        if let Some(ai) = def_inst(func, cur)
            && ai.op == Opcode::And
        {
            let aops = func.inst_raw_operands(&ai);
            if aops.len() >= 2 {
                let (x, y) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                if const_int_of(func, y).is_some_and(|(c, _)| c == 0xff) {
                    cur = x;
                } else if const_int_of(func, x).is_some_and(|(c, _)| c == 0xff) {
                    cur = y;
                }
            }
        }
        let zi = def_inst(func, cur)?;
        (zi.op == Opcode::ZExt
            && func.inst_raw_operands(&zi).first().copied() == Some(load_byte.raw()))
        .then_some(true)
    };
    let (other, widened) = if let Some(w) = is_load_byte(lhs) {
        (rhs, w)
    } else {
        (lhs, is_load_byte(rhs)?)
    };
    let inv = if !widened {
        if let Some((c, _)) = const_int_of(func, other) {
            InvByte::Const((c & 0xff) as u8)
        } else if is_loop_inv(func, dom, hdr, other)
            && func.value_type(other) == Some(TypeId::I8)
        {
            InvByte::ValI8(other)
        } else {
            return None;
        }
    } else if let Some((c, _)) = const_int_of(func, other) {
        if c > 0xff {
            return None;
        }
        InvByte::Const(c as u8)
    } else if let Some(oi) = def_inst(func, other)
        && oi.op == Opcode::ZExt
        && let Some(&src_raw) = func.inst_raw_operands(&oi).first()
        && func.value_type(ValueId::new(src_raw)) == Some(TypeId::I8)
        && is_loop_inv(func, dom, hdr, ValueId::new(src_raw))
    {
        InvByte::ValI8(ValueId::new(src_raw))
    } else if is_loop_inv(func, dom, hdr, other)
        && let Some(oi) = def_inst(func, other)
        && oi.op == Opcode::And
        && {
            let aops = func.inst_raw_operands(&oi);
            aops.len() >= 2
                && (const_int_of(func, ValueId::new(aops[0])).is_some_and(|(c, _)| c <= 0xff)
                    || const_int_of(func, ValueId::new(aops[1])).is_some_and(|(c, _)| c <= 0xff))
        }
    {
        InvByte::TruncInv(other)
    } else {
        return None;
    };
    Some((inv, eq_on_true))
}

fn match_bound_cond(
    func: &Function,
    dom: &DomTree,
    hdr: BlockId,
    ivs: &[IvInfo],
    cond: ValueId,
    is_top_tested: bool,
    cont_on_true: bool,
) -> Option<BoundKind> {
    let inst = def_inst(func, cond)?;
    let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::ICmp || ops.len() < 2 {
        return None;
    }
    let raw = ICmpPred::from_u16(inst.aux)?;
    let p = if cont_on_true { raw } else { invert_pred(raw) };
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    for (a, b, pred) in [(lhs, rhs, p), (rhs, lhs, swap_pred(p))] {
        for (iv_idx, iv) in ivs.iter().enumerate() {
            if func.value_type(b) != Some(iv.ty) {
                continue;
            }
            if is_top_tested {
                if a != iv.phi_val {
                    continue;
                }
                match iv.step {
                    IvStep::AddOne => {
                        let (is_signed, is_inclusive) = match pred {
                            ICmpPred::Ult | ICmpPred::Ne => (false, false),
                            ICmpPred::Ule => (false, true),
                            ICmpPred::Slt => (true, false),
                            ICmpPred::Sle => (true, true),
                            _ => continue,
                        };
                        if let Some(limit) = as_bound_val(func, dom, hdr, b) {
                            return Some(BoundKind::IntUpper {
                                iv_idx, limit, is_signed, is_inclusive,
                            });
                        }
                    }
                    IvStep::SubOne if matches!(pred, ICmpPred::Ugt | ICmpPred::Ne | ICmpPred::Sgt) => {
                        if let Some(limit) = as_bound_val(func, dom, hdr, b) {
                            return Some(BoundKind::Countdown {
                                iv_idx, limit, is_signed: pred == ICmpPred::Sgt,
                            });
                        }
                    }
                    IvStep::PtrAddOne
                        if matches!(pred, ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ne)
                            && is_loop_inv(func, dom, hdr, b) =>
                    {
                        return Some(BoundKind::PtrUpper {
                            iv_idx, end_ptr: b, is_inclusive: pred == ICmpPred::Ule,
                        });
                    }
                    _ => {}
                }
            } else if a == iv.next_val {
                match iv.step {
                    IvStep::AddOne => {
                        let (is_signed, is_inclusive) = match pred {
                            ICmpPred::Ult | ICmpPred::Ne => (false, false),
                            ICmpPred::Ule => (false, true),
                            ICmpPred::Slt => (true, false),
                            ICmpPred::Sle => (true, true),
                            _ => continue,
                        };
                        if let Some(limit) = as_bound_val(func, dom, hdr, b) {
                            return Some(BoundKind::IntUpper {
                                iv_idx, limit, is_signed, is_inclusive,
                            });
                        }
                    }
                    IvStep::SubOne if matches!(pred, ICmpPred::Ugt | ICmpPred::Ne | ICmpPred::Sgt) => {
                        if let Some(limit) = as_bound_val(func, dom, hdr, b) {
                            return Some(BoundKind::Countdown {
                                iv_idx, limit, is_signed: pred == ICmpPred::Sgt,
                            });
                        }
                    }
                    IvStep::PtrAddOne
                        if matches!(pred, ICmpPred::Ult | ICmpPred::Ne)
                            && is_loop_inv(func, dom, hdr, b) =>
                    {
                        return Some(BoundKind::PtrUpper {
                            iv_idx, end_ptr: b, is_inclusive: false,
                        });
                    }
                    _ => {}
                }
            } else if a == iv.phi_val {
                match iv.step {
                    IvStep::AddOne if matches!(pred, ICmpPred::Ult | ICmpPred::Ne | ICmpPred::Slt) => {
                        if let Some(limit) = as_bound_val(func, dom, hdr, b) {
                            return Some(BoundKind::IntUpper {
                                iv_idx,
                                limit,
                                is_signed: pred == ICmpPred::Slt,
                                is_inclusive: true,
                            });
                        }
                    }
                    IvStep::PtrAddOne
                        if matches!(pred, ICmpPred::Ult | ICmpPred::Ne)
                            && is_loop_inv(func, dom, hdr, b) =>
                    {
                        return Some(BoundKind::PtrUpper {
                            iv_idx, end_ptr: b, is_inclusive: true,
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

fn match_eq_run_skip(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<EqRunLoop> {
    if !lp.children.is_empty() || !(1..=3).contains(&lp.blocks.len()) {
        return None;
    }
    let [latch] = *lp.latches.as_slice() else { return None };
    let hdr = lp.header;
    if hdr.index() == 0 || func.blocks[hdr.index()].cold {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if !hdr_preds.contains(&latch) {
        return None;
    }
    let outside_preds: Vec<BlockId> = hdr_preds.iter().copied().filter(|&p| p != latch).collect();
    if outside_preds.is_empty()
        || outside_preds.iter().any(|&p| loop_blocks.contains(&p) || !cfg_info.is_reachable(p))
    {
        return None;
    }
    let has_mv = |bb: BlockId| func.block_insts(bb).any(|i| func.insts[i.index()].op == Opcode::VecMovemask);
    for &op in &outside_preds {
        let last = func.blocks[op.index()].last_inst;
        if last.is_invalid()
            || !matches!(func.insts[last.index()].op, Opcode::Jump | Opcode::Branch | Opcode::Switch)
        {
            return None;
        }
        if has_mv(op)
            || cfg_info.succs(op).iter().any(|&s1| {
                s1 != hdr
                    && (has_mv(s1) || cfg_info.succs(s1).iter().any(|&s2| s2 != hdr && has_mv(s2)))
            })
        {
            return None;
        }
    }

    let (mut non_const, mut load_info) = (0usize, None);
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() && func.value_type(inst.result).is_some_and(TypeId::is_vec) {
                return None;
            }
            match inst.op {
                Opcode::Phi if bb == hdr => {}
                Opcode::Branch | Opcode::Jump => {}
                Opcode::Load
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && func.value_type(inst.result) == Some(TypeId::I8) =>
                {
                    if load_info.is_some() {
                        return None;
                    }
                    let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                    load_info = Some((bb, inst.result, ptr));
                }
                Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::PtrOffset
                | Opcode::PtrToInt
                | Opcode::Add
                | Opcode::Sub
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Bitcast
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                _ => return None,
            }
            if !matches!(
                inst.op,
                Opcode::Phi | Opcode::ConstInt | Opcode::ConstZero | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                non_const += 1;
                if non_const > 32 {
                    return None;
                }
            }
        }
    }
    let (load_bb, load_byte, load_ptr) = load_info?;

    let mut ivs = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != outside_preds.len() + 1
            || !outside_preds.iter().all(|&op| incs.iter().any(|&(p, _)| p == op))
        {
            return None;
        }
        let (_, next_val) = incs.iter().copied().find(|&(p, _)| p == latch)?;
        let ty = func.value_type(inst.result)?;
        let step = if next_val == inst.result {
            IvStep::Invariant
        } else if ty == TypeId::PTR
            && def_inst(func, next_val).is_some_and(|i| {
                let o = func.inst_raw_operands(&i);
                i.op == Opcode::PtrOffset
                    && o.len() >= 2
                    && ValueId::new(o[0]) == inst.result
                    && const_int_of(func, ValueId::new(o[1])).is_some_and(|(c, _)| c == 1)
            })
        {
            IvStep::PtrAddOne
        } else if matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
            && match_step_int(func, next_val, inst.result, true)
        {
            IvStep::AddOne
        } else if matches!(ty, TypeId::I32 | TypeId::I64)
            && match_step_int(func, next_val, inst.result, false)
        {
            IvStep::SubOne
        } else {
            return None;
        };
        ivs.push(IvInfo { phi_iid: iid, phi_val: inst.result, next_val, ty, step });
    }
    if ivs.is_empty() {
        return None;
    }
    let addr = match_byte_addr(func, dom, hdr, &ivs, load_ptr)?;
    let jump_to = |bb: BlockId| {
        let l = func.blocks[bb.index()].last_inst;
        l.is_valid()
            .then(|| func.insts[l.index()])
            .filter(|t| t.op == Opcode::Jump)
            .and_then(|t| func.inst_raw_operands(&t).first().copied().map(BlockId::new))
    };
    let (is_top_tested, bound, inv_byte) = if lp.blocks.len() == 1 {
        if latch != hdr || load_bb != hdr {
            return None;
        }
        let (cond, cont_t) = exit_branch(func, hdr, hdr, &loop_blocks)?;
        let cinst = def_inst(func, cond)?;
        let cops = func.inst_raw_operands(&cinst);
        if cinst.op != (if cont_t { Opcode::And } else { Opcode::Or }) || cops.len() < 2 {
            return None;
        }
        let (x, y) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (bk, inv) = [(x, y), (y, x)].into_iter().find_map(|(bc, lc)| {
            let (inv, eq_t) = match_inv_byte_cmp(func, dom, hdr, bc, load_byte)?;
            (eq_t == cont_t).then(|| {
                match_bound_cond(func, dom, hdr, &ivs, lc, false, cont_t).map(|bk| (bk, inv))
            })?
        })?;
        (false, bk, inv)
    } else if load_bb != hdr {
        if cfg_info.preds(load_bb) != [hdr] {
            return None;
        }
        let (bcond, cont_t) = exit_branch(func, hdr, load_bb, &loop_blocks)?;
        let bk = match_bound_cond(func, dom, hdr, &ivs, bcond, true, cont_t)?;
        let (ccond, ct, cf) = branch_of(func, load_bb)?;
        let (inv, eq_t) = match_inv_byte_cmp(func, dom, hdr, ccond, load_byte)?;
        let (eq_tgt, diff_exit) = if eq_t { (ct, cf) } else { (cf, ct) };
        let ok = !loop_blocks.contains(&diff_exit)
            && if lp.blocks.len() == 2 {
                load_bb == latch && eq_tgt == hdr
            } else {
                eq_tgt == latch
                    && latch != load_bb
                    && cfg_info.preds(latch) == [load_bb]
                    && jump_to(latch) == Some(hdr)
            };
        if !ok {
            return None;
        }
        (true, bk, inv)
    } else {
        if latch == hdr {
            return None;
        }
        let (ccond, ct, cf) = branch_of(func, hdr)?;
        let (inv, eq_t) = match_inv_byte_cmp(func, dom, hdr, ccond, load_byte)?;
        let (eq_tgt, diff_exit) = if eq_t { (ct, cf) } else { (cf, ct) };
        let ok = !loop_blocks.contains(&diff_exit)
            && if lp.blocks.len() == 2 {
                eq_tgt == latch && cfg_info.preds(latch) == [hdr]
            } else {
                eq_tgt != hdr
                    && eq_tgt != latch
                    && cfg_info.preds(eq_tgt) == [hdr]
                    && cfg_info.preds(latch) == [eq_tgt]
                    && jump_to(eq_tgt) == Some(latch)
            };
        if !ok {
            return None;
        }
        let (bcond, cont_t) = exit_branch(func, latch, hdr, &loop_blocks)?;
        let bk = match_bound_cond(func, dom, hdr, &ivs, bcond, false, cont_t)?;
        (false, bk, inv)
    };
    if let ByteAddr::BaseIdx { iv_idx, zext_idx: true, .. } = addr {
        match bound {
            BoundKind::IntUpper { iv_idx: b_iv, is_signed: false, .. } if b_iv == iv_idx => {}
            _ => return None,
        }
    }
    Some(EqRunLoop { hdr, latch, is_top_tested, outside_preds, ivs, addr, inv_byte, bound })
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incs: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let mut w = Vec::with_capacity(incs.len() * 2);
    for &(p, v) in incs {
        w.push(p.raw());
        w.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&w);
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let inst = Inst { op: Opcode::Phi, flags: InstFlags::NONE, aux: 0, ops_len, ops_start, result: vid };
    let first = func.blocks[bb.index()].first_inst;
    let iid = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    };
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn mat_bound(b: &mut FunctionBuilder<'_>, bv: BoundVal) -> ValueId {
    match bv {
        BoundVal::Inv(v) => v,
        BoundVal::Const(ty, bits) => b.const_int(ty, bits),
    }
}

fn emit_init_ptr(
    b: &mut FunctionBuilder<'_>,
    addr: ByteAddr,
    ivs: &[IvInfo],
    init_vals: &[ValueId],
) -> ValueId {
    match addr {
        ByteAddr::PtrPhi { iv_idx, inv_off } => match inv_off {
            Some(o) => {
                let ov = mat_bound(b, o);
                b.ptr_offset(init_vals[iv_idx], ov)
            }
            None => init_vals[iv_idx],
        },
        ByteAddr::BaseIdx { base, iv_idx, inv_off, .. } => {
            let mut i = if ivs[iv_idx].ty == TypeId::I64 {
                init_vals[iv_idx]
            } else {
                b.cast(Opcode::ZExt, init_vals[iv_idx], TypeId::I64)
            };
            if let Some(o) = inv_off {
                let ov = mat_bound(b, o);
                i = b.add(i, ov);
            }
            b.ptr_offset(base, i)
        }
    }
}

fn advance_iv(b: &mut FunctionBuilder<'_>, init: ValueId, step: IvStep, ty: TypeId, adv: ValueId) -> ValueId {
    match step {
        IvStep::Invariant => init,
        IvStep::PtrAddOne => b.ptr_offset(init, adv),
        IvStep::AddOne => {
            let d = if ty == TypeId::I64 { adv } else { b.cast(Opcode::Trunc, adv, ty) };
            b.add(init, d)
        }
        IvStep::SubOne => {
            let d = if ty == TypeId::I64 { adv } else { b.cast(Opcode::Trunc, adv, ty) };
            b.sub(init, d)
        }
    }
}

fn apply_eq_run_skip(func: &mut Function, m: &EqRunLoop) {
    let region = func.blocks[m.hdr.index()].region;
    let pre_bb = func.create_block();
    func.blocks[pre_bb.index()].region = region;
    let mut init_vals = Vec::with_capacity(m.ivs.len());
    for iv in &m.ivs {
        let out: Vec<_> = func
            .phi_incomings(&func.insts[iv.phi_iid.index()])
            .into_iter()
            .filter(|&(p, _)| p != m.latch)
            .collect();
        init_vals.push(if out.len() == 1 {
            out[0].1
        } else {
            insert_phi_at_top(func, pre_bb, iv.ty, &out).1
        });
        let (ops_start, ops_len) = func.push_operands(&[m.latch.raw(), iv.next_val.raw()]);
        let p = &mut func.insts[iv.phi_iid.index()];
        (p.ops_start, p.ops_len) = (ops_start, ops_len);
    }
    for &op in &m.outside_preds {
        replace_terminator_target(func, op, m.hdr, pre_bb);
    }
    let is_inclusive = match m.bound {
        BoundKind::IntUpper { is_inclusive, .. } | BoundKind::PtrUpper { is_inclusive, .. } => {
            is_inclusive
        }
        BoundKind::Countdown { .. } => false,
    };
    let min_rem: u128 = if !m.is_top_tested && !is_inclusive { 17 } else { 16 };
    let mut b = FunctionBuilder::new(func);
    let [guard_bb, simd_pre, simd_body, simd_step, simd_hit, simd_tail] =
        std::array::from_fn(|_| {
            let bb = b.create_block();
            b.set_block_region(bb, region);
            bb
        });
    b.switch_to_block(pre_bb);
    let (ordered, lim_opt) = match m.bound {
        BoundKind::IntUpper { iv_idx, limit, is_signed, is_inclusive } => {
            let lim = mat_bound(&mut b, limit);
            let pred = match (is_signed, is_inclusive) {
                (false, false) => ICmpPred::Ult,
                (false, true) => ICmpPred::Ule,
                (true, false) => ICmpPred::Slt,
                (true, true) => ICmpPred::Sle,
            };
            (b.icmp(pred, init_vals[iv_idx], lim), Some(lim))
        }
        BoundKind::Countdown { iv_idx, limit, is_signed } => {
            let lim = mat_bound(&mut b, limit);
            (b.icmp(if is_signed { ICmpPred::Sgt } else { ICmpPred::Ugt }, init_vals[iv_idx], lim), Some(lim))
        }
        BoundKind::PtrUpper { iv_idx, end_ptr, is_inclusive } => {
            (b.icmp(if is_inclusive { ICmpPred::Ule } else { ICmpPred::Ult }, init_vals[iv_idx], end_ptr), None)
        }
    };
    b.branch(ordered, guard_bb, m.hdr);
    for (k, iv) in m.ivs.iter().enumerate() {
        b.add_phi_incoming(iv.phi_iid, pre_bb, init_vals[k]);
    }
    b.switch_to_block(guard_bb);
    let rem_0 = match m.bound {
        BoundKind::IntUpper { iv_idx, .. } => {
            let d = b.sub(lim_opt.unwrap(), init_vals[iv_idx]);
            if m.ivs[iv_idx].ty == TypeId::I64 { d } else { b.cast(Opcode::ZExt, d, TypeId::I64) }
        }
        BoundKind::Countdown { iv_idx, .. } => {
            let d = b.sub(init_vals[iv_idx], lim_opt.unwrap());
            if m.ivs[iv_idx].ty == TypeId::I64 { d } else { b.cast(Opcode::ZExt, d, TypeId::I64) }
        }
        BoundKind::PtrUpper { iv_idx, end_ptr, .. } => {
            let (e, s) = (
                b.cast(Opcode::PtrToInt, end_ptr, TypeId::I64),
                b.cast(Opcode::PtrToInt, init_vals[iv_idx], TypeId::I64),
            );
            b.sub(e, s)
        }
    };
    let c_min = b.const_int(TypeId::I64, min_rem);
    let has16 = b.icmp(ICmpPred::Uge, rem_0, c_min);
    b.branch(has16, simd_pre, m.hdr);
    for (k, iv) in m.ivs.iter().enumerate() {
        b.add_phi_incoming(iv.phi_iid, guard_bb, init_vals[k]);
    }
    b.switch_to_block(simd_pre);
    let start_ptr = emit_init_ptr(&mut b, m.addr, &m.ivs, &init_vals);
    let inv_u8 = match m.inv_byte {
        InvByte::ValI8(v) => v,
        InvByte::Const(c) => b.const_int(TypeId::I8, u128::from(c)),
        InvByte::TruncInv(v) => b.cast(Opcode::Trunc, v, TypeId::I8),
    };
    let splat = b.vec_splat(inv_u8, TypeId::V128_I8);
    let (c16, c0_16) = (b.const_int(TypeId::I64, 16), b.const_int(TypeId::I16, 0));
    b.jump(simd_body);
    b.switch_to_block(simd_body);
    let ((ptr_p, cur_ptr), (rem_p, cur_rem)) = (
        b.phi(TypeId::PTR, &[(simd_pre, start_ptr)]),
        b.phi(TypeId::I64, &[(simd_pre, rem_0)]),
    );
    let v = b.load(cur_ptr, TypeId::V128_I8, 1);
    let ne = b.icmp(ICmpPred::Ne, v, splat);
    let mask = b.vec_movemask(ne, TypeId::I16);
    let hit = b.icmp(ICmpPred::Ne, mask, c0_16);
    b.branch(hit, simd_hit, simd_step);
    b.switch_to_block(simd_step);
    let (next_ptr, rem_next) = (b.ptr_offset(cur_ptr, c16), b.sub(cur_rem, c16));
    b.add_phi_incoming(ptr_p, simd_step, next_ptr);
    b.add_phi_incoming(rem_p, simd_step, rem_next);
    let more16 = b.icmp(ICmpPred::Uge, rem_next, c_min);
    b.branch(more16, simd_body, simd_tail);
    b.switch_to_block(simd_hit);
    let tz16 = b.unop(Opcode::Ctz, InstFlags::NONE, mask);
    let (tz64, skipped) = (b.cast(Opcode::ZExt, tz16, TypeId::I64), b.sub(rem_0, cur_rem));
    let adv_hit = b.add(skipped, tz64);
    for (k, iv) in m.ivs.iter().enumerate() {
        let u = advance_iv(&mut b, init_vals[k], iv.step, iv.ty, adv_hit);
        b.add_phi_incoming(iv.phi_iid, simd_hit, u);
    }
    b.jump(m.hdr);
    b.switch_to_block(simd_tail);
    let adv_tail = b.sub(rem_0, rem_next);
    for (k, iv) in m.ivs.iter().enumerate() {
        let u = advance_iv(&mut b, init_vals[k], iv.step, iv.ty, adv_tail);
        b.add_phi_incoming(iv.phi_iid, simd_tail, u);
    }
    b.jump(m.hdr);
    b.finish();
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FuncId, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        Module, ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

    fn build_index_loop(target: TargetSpec, u8_inc: bool) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eq_run_idx",
            vec![TypeId::PTR, TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (base, start, prev) = (b.param(0), b.param(1), b.param(2));
        let [entry, hdr, latch, diff, eof] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        if u8_inc {
            let s8 = b.cast(Opcode::Trunc, start, TypeId::I8);
            let (c1, c255) = (b.const_int(TypeId::I8, 1), b.const_int(TypeId::I8, 255));
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ip, iv) = b.phi(TypeId::I8, &[(entry, s8)]);
            let iv64 = b.cast(Opcode::ZExt, iv, TypeId::I64);
            let p = b.ptr_offset(base, iv64);
            let ch = b.load(p, TypeId::I8, 1);
            let same = b.icmp(ICmpPred::Eq, ch, prev);
            b.branch(same, latch, diff);
            b.switch_to_block(latch);
            let more = b.icmp(ICmpPred::Ult, iv, c255);
            let nxt = b.add(iv, c1);
            b.add_phi_incoming(ip, latch, nxt);
            b.branch(more, hdr, eof);
            b.switch_to_block(diff);
            b.ret(&[iv64]);
            b.switch_to_block(eof);
            let c256 = b.const_int(TypeId::I64, 256);
            b.ret(&[c256]);
        } else {
            let body = b.create_block();
            let (c1, c256) = (b.const_int(TypeId::I64, 1), b.const_int(TypeId::I64, 256));
            b.jump(hdr);
            b.switch_to_block(hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(entry, start)]);
            let more = b.icmp(ICmpPred::Ult, iv, c256);
            b.branch(more, body, eof);
            b.switch_to_block(body);
            let p = b.ptr_offset(base, iv);
            let ch = b.load(p, TypeId::I8, 1);
            let same = b.icmp(ICmpPred::Eq, ch, prev);
            b.branch(same, latch, diff);
            b.switch_to_block(latch);
            let nxt = b.add(iv, c1);
            b.add_phi_incoming(ip, latch, nxt);
            b.jump(hdr);
            b.switch_to_block(diff);
            b.ret(&[iv]);
            b.switch_to_block(eof);
            b.ret(&[c256]);
        }
        b.finish();
        (mb.finish(), fid)
    }

    fn build_ptr_loop(target: TargetSpec) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eq_run_ptr",
            vec![TypeId::PTR, TypeId::I64, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (base, len, prev) = (b.param(0), b.param(1), b.param(2));
        let [entry, hdr, body, diff, eof] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let (c0, c1) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1));
        let end = b.ptr_offset(base, len);
        b.jump(hdr);
        b.switch_to_block(hdr);
        let (pp, cur) = b.phi(TypeId::PTR, &[(entry, base)]);
        let (ip, idx) = b.phi(TypeId::I64, &[(entry, c0)]);
        let more = b.icmp(ICmpPred::Ult, cur, end);
        b.branch(more, body, eof);
        b.switch_to_block(body);
        let ch = b.load(cur, TypeId::I8, 1);
        let same = b.icmp(ICmpPred::Eq, ch, prev);
        let np = b.ptr_offset(cur, c1);
        let ni = b.add(idx, c1);
        b.add_phi_incoming(pp, body, np);
        b.add_phi_incoming(ip, body, ni);
        b.branch(same, hdr, diff);
        b.switch_to_block(diff);
        b.ret(&[idx]);
        b.switch_to_block(eof);
        b.ret(&[len]);
        b.finish();
        (mb.finish(), fid)
    }

    #[test]
    fn eq_run_skip_vectorizes_index_u8_inclusive_and_ptr_loops_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for mode in 0..3 {
            let (orig, fid) = match mode {
                0 => build_index_loop(target, false),
                1 => build_index_loop(target, true),
                _ => build_ptr_loop(target),
            };
            verify_module(&orig).unwrap();
            let mut opt = orig.clone();
            let mut cache = FunctionAnalysisCache::new();
            let changed = super::run(opt.defined_func_mut(fid).unwrap(), Some(&orig), &cfg, &mut cache);
            assert!(changed, "mode={mode} must vectorize");
            verify_module(&opt).unwrap();
            assert!(opt.defined_func(fid).unwrap().insts.iter().any(|i| i.op == Opcode::VecMovemask));
            for start in [0usize, 7, 239, 240, 255] {
                let arg1 = if mode == 2 { 256 - start } else { start };
                for mis in [None, Some(0), Some(1), Some(15), Some(16), Some(17), Some(63), Some(255)] {
                    let mut buf = vec![0x42u8; 256];
                    if let Some(p) = mis { buf[p] = 0x99; }
                    let run = |m: &Module| {
                        let mut vm = Interpreter::new(m, InterpConfig::default());
                        let p = vm.memory_mut().alloc_external(&buf, 1, false);
                        let InterpStatus::Returned(vs) = vm.run(fid, &[
                            InterpValue::Ptr(p), InterpValue::i64(arg1 as i64), InterpValue::int(0x42, 8),
                        ]).unwrap().status else { panic!() };
                        vs[0].as_i64().unwrap()
                    };
                    assert_eq!(run(&opt), run(&orig), "mode={mode} start={start} mis={mis:?}");
                }
            }
        }
    }
}
