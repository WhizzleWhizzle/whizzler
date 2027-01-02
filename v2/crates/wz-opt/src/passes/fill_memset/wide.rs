//! Fill four i64 elements at a time with two adjacent 128-bit stores.
//! Sharing the scalar loop for both short fills and the tail preserves
//! the original exit edge, including the zero-length path.
use super::*;
use crate::passes::util::{replace_terminator_target, unlink_inst_clean};
use wz_ir::{ConstData, FunctionBuilder, LaneType, VecWidth};
use wz_target::{Arch, OptLevel};

pub(super) fn eligible(f: &Function, lp: &LoopInfo, cfg: &OptPipelineConfig) -> bool {
    if cfg.level != wz_target::OptLevel::Aggressive
        || !matches!(
            cfg.target.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        )
        || cfg.target.target.max_simd_width().bytes() < 16
        || f.meta.cold
        || f.blocks[lp.header.index()].cold
    {
        return false;
    }
    // The original recognizer has verified a zero-based i64 index, unit
    // step and a single contiguous invariant write. Only that index may
    // need a new incoming value when we rejoin the scalar loop.
    let mut phis = 0;
    for &bb in &lp.blocks {
        if f.blocks[bb.index()].region.is_valid() {
            return false;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            match i.op {
                Opcode::Phi if bb == lp.header => phis += 1,
                Opcode::Add
                | Opcode::Mul
                | Opcode::Shl
                | Opcode::ConstInt
                | Opcode::ICmp
                | Opcode::PtrOffset
                | Opcode::Store
                | Opcode::Branch
                | Opcode::Jump => {}
                _ => return false,
            }
        }
    }
    phis == 1
}

pub(super) fn lower(f: &mut Function, p: &FillPattern, word: ValueId) {
    let iv_phi = f.blocks[p.header.index()].first_inst;
    let term = f.blocks[p.preheader.index()].last_inst;
    unlink_inst_clean(f, term);
    let mut b = FunctionBuilder::new(f);
    let body = b.create_block();
    b.switch_to_block(p.preheader);
    let zero = b.const_int(TypeId::I64, 0);
    let step = b.const_int(TypeId::I64, 4);
    let mask = b.const_int(TypeId::I64, u128::from(!3u64));
    let end = b.binop(Opcode::And, InstFlags::NONE, p.count, mask);
    // Test 4 <= count <= isize::MAX / 8 with one unsigned comparison.
    let excess = b.binop(Opcode::Sub, InstFlags::NONE, p.count, step);
    let max = b.const_int(TypeId::I64, (i64::MAX as u128 / 8) - 4);
    let bulk = b.icmp(ICmpPred::Ule, excess, max);
    let v = b.vec_splat(word, TypeId::V128_I64);
    b.branch(bulk, body, p.header);
    b.switch_to_block(body);
    let (phi, idx) = b.phi(TypeId::I64, &[(p.preheader, zero)]);
    let shift = b.const_int(TypeId::I64, 3);
    let bytes = b.binop(Opcode::Shl, InstFlags::NONE, idx, shift);
    let pos = b.ptr_offset(p.base, bytes);
    let stride = b.const_int(TypeId::I64, 16);
    let second = b.ptr_offset(pos, stride);
    b.store(pos, v, p.align.min(8));
    b.store(second, v, p.align.min(8));
    let next = b.add(idx, step);
    b.add_phi_incoming(phi, body, next);
    let more = b.icmp(ICmpPred::Ult, next, end);
    b.add_phi_incoming(iv_phi, body, next);
    b.branch(more, body, p.header);
}

// ---------------------------------------------------------------------------
// 16-byte constant-pair fill loops (e.g. `[IoSlice::new(&[]); 64]`, `[Header; 16]`)
// ---------------------------------------------------------------------------

#[path = "dead_prefix_init.rs"]
mod dead_prefix_init;

pub(super) fn is_dead_prefix_init(
    f: &Function, m: &Module, cfg: &CfgInfo, dom: &DomTree, plan: &ConstPair16Plan,
) -> bool {
    dead_prefix_init::prove(f, m, cfg, dom, plan)
}

pub(super) fn eliminate_dead_vec_prefix_inits(
    f: &mut Function, m: &Module, cfg: &CfgInfo, dom: &DomTree, loops: &crate::analysis::LoopForest,
) -> bool {
    dead_prefix_init::eliminate_lowered_vec_inits(f, m, cfg, dom, loops)
}

pub(super) struct ConstPair16Plan {
    preheader: BlockId,
    header: BlockId,
    exit_bb: BlockId,
    is_bottom_tested: bool,
    is_ptr_iv: bool,
    iv_phi: InstId,
    base_root: ValueId,
    base_off: i128,
    count_val: Option<ValueId>,
    const_count: Option<u64>,
    c0: u64,
    c1: u64,
    align: u32,
    exit_phis: Vec<(InstId, ValueId)>,
}

pub(super) fn const_pair16_eligible(f: &Function, cfg: &OptPipelineConfig) -> bool {
    cfg.level == OptLevel::Aggressive
        && !crate::optimize_for_size(cfg.level)
        && matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        && cfg.target.target.pointer_bytes() == 8
        && cfg.target.target.max_simd_width().bytes() >= 16
        && !f.meta.cold
}

fn const_elem_splat_u64(func: &Function, v: ValueId) -> Option<(u64, u64)> {
    let ty = func.value_type(v)?;
    if matches!(ty, TypeId::I64 | TypeId::PTR) {
        return const_u64_bits(func, v).map(|w| (8, w));
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let raw = if func.insts.get(meta.def as usize).is_some_and(|i| i.op == Opcode::ConstZero) {
        0u128
    } else {
        const_int_of(func, v)?.0
    };
    match ty {
        TypeId::I8 => Some((1, u64::from(raw as u8).wrapping_mul(0x0101_0101_0101_0101))),
        TypeId::I16 => Some((2, u64::from(raw as u16).wrapping_mul(0x0001_0001_0001_0001))),
        TypeId::I32 => {
            let w = u64::from(raw as u32);
            Some((4, w | (w << 32)))
        }
        _ => None,
    }
}

fn const_u32_bits(func: &Function, v: ValueId) -> Option<u32> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::I32 {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => Some(const_int_of(func, v)?.0 as u32),
        _ => None,
    }
}

/// Returns `true` when `base_root` is a local non-scalable `StackSlot` covering
/// `[base_off .. base_off + count * 16)` with no non-lifetime memory uses outside `loop_blocks`
/// that aren't dominated by `exit_bb` — proving any 4-byte padding gap (`WSABUF`) cannot hold
/// live pre-existing values.
fn fresh_slot_covers_pair16(
    func: &Function,
    dom: &DomTree,
    base_root: ValueId,
    base_off: i128,
    count: u64,
    loop_blocks: &FxHashSet<BlockId>,
    exit_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(base_root) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(def) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if def.op != Opcode::AddrOfSlot {
        return false;
    }
    let Some(&sraw) = func.inst_raw_operands(def).first() else {
        return false;
    };
    let slot = SlotId::new(sraw);
    let Some(sinfo) = func.slots.get(slot.index()) else {
        return false;
    };
    if sinfo.scalable || base_off < 0 {
        return false;
    }
    let Some(end) = (base_off as u64).checked_add(count.saturating_mul(16)) else {
        return false;
    };
    if end > u64::from(sinfo.size) {
        return false;
    }
    // Collect all AddrOfSlot + PtrOffset/Bitcast values rooted at `slot`.
    let mut derived = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && func.inst_raw_operands(inst).first() == Some(&sraw)
                && inst.result.is_valid()
            {
                derived.insert(inst.result);
            }
        }
    }
    for _ in 0..4 {
        let mut added = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && inst.result.is_valid()
                    && func
                        .inst_raw_operands(inst)
                        .first()
                        .is_some_and(|&r| derived.contains(&ValueId::new(r)))
                    && derived.insert(inst.result)
                {
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) || dom.dominates(exit_bb, bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::AddrOfSlot
                    | Opcode::PtrOffset
                    | Opcode::Bitcast
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst_value_uses(func, inst).into_iter().any(|u| derived.contains(&u)) {
                return false;
            }
        }
    }
    true
}

fn const_u64_bits(func: &Function, mut v: ValueId) -> Option<u64> {
    for _ in 0..4 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstZero if matches!(meta.ty, TypeId::I64 | TypeId::PTR) => return Some(0),
            Opcode::ConstInt if meta.ty == TypeId::I64 => {
                let (raw, _) = const_int_of(func, v)?;
                return Some(raw as u64);
            }
            Opcode::IntToPtr | Opcode::Bitcast if !ops.is_empty() => {
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn sext_i128(raw: u128, bits: u32) -> i128 {
    if bits == 0 || bits >= 128 {
        raw as i128
    } else {
        let sh = 128 - bits;
        ((raw << sh) as i128) >> sh
    }
}

fn peel_ptr_const(func: &Function, mut p: ValueId) -> (ValueId, i128) {
    let mut off: i128 = 0;
    for _ in 0..4 {
        let Some(meta) = func.value_meta(p) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            break;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast
                if !ops.is_empty()
                    && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) =>
            {
                p = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                if let Some((c, w)) = const_int_of(func, ValueId::new(ops[1])) {
                    off += sext_i128(c, u32::from(w));
                    p = ValueId::new(ops[0]);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (p, off)
}

fn match_scaled16_plus_const(func: &Function, off_v: ValueId, iv: ValueId) -> Option<i128> {
    if match_scaled_index(func, off_v, 16) == Some(iv) {
        return Some(0);
    }
    let meta = func.value_meta(off_v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Add => {
            if match_scaled_index(func, a, 16) == Some(iv)
                && let Some((c, w)) = const_int_of(func, b)
            {
                return Some(sext_i128(c, u32::from(w)));
            }
            if match_scaled_index(func, b, 16) == Some(iv)
                && let Some((c, w)) = const_int_of(func, a)
            {
                return Some(sext_i128(c, u32::from(w)));
            }
        }
        Opcode::Or => {
            if match_scaled_index(func, a, 16) == Some(iv)
                && let Some((c, _)) = const_int_of(func, b)
                && c < 16
            {
                return Some(c as i128);
            }
            if match_scaled_index(func, b, 16) == Some(iv)
                && let Some((c, _)) = const_int_of(func, a)
                && c < 16
            {
                return Some(c as i128);
            }
        }
        _ => {}
    }
    None
}

fn decompose_idx16_ptr(
    func: &Function,
    ptr: ValueId,
    iv: ValueId,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<(ValueId, i128)> {
    let (inner, outer_off) = peel_ptr_const(func, ptr);
    let meta = func.value_meta(inner)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base_raw = ValueId::new(ops[0]);
    let dyn_off = ValueId::new(ops[1]);
    if loop_defs.contains(&base_raw) || func.value_type(dyn_off) != Some(TypeId::I64) {
        return None;
    }
    let mid_off = match_scaled16_plus_const(func, dyn_off, iv)?;
    let (root, root_off) = peel_ptr_const(func, base_raw);
    Some((root, root_off + mid_off + outer_off))
}

fn invert_cmp_pred(pred: ICmpPred) -> Option<ICmpPred> {
    Some(match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        _ => return None,
    })
}

pub(super) fn plan_const_pair16_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<ConstPair16Plan> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() > 2 {
        return None;
    }
    let header = lp.header;
    let latch = lp.latches[0];
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if func.blocks[header.index()].cold || cfg_info.preds(header).len() != 2 {
        return None;
    }
    let mut outside_iter = cfg_info
        .preds(header)
        .iter()
        .copied()
        .filter(|p| !loop_blocks.contains(p));
    let preheader = outside_iter.next()?;
    if outside_iter.next().is_some() {
        return None;
    }
    for &bb in &lp.blocks {
        if func.blocks[bb.index()].region.is_valid() {
            return None;
        }
    }
    let ph_term = func.blocks[preheader.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(
            func.insts[ph_term.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }
    let is_bottom_tested = lp.blocks.len() == 1 && latch == header;
    let (body_bb, stay_on_true, exit_bb, cond_val) = if is_bottom_tested {
        let term = func.blocks[header.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        if ops.len() < 3 {
            return None;
        }
        let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        if t_bb == header && !loop_blocks.contains(&f_bb) {
            (header, true, f_bb, ValueId::new(ops[0]))
        } else if f_bb == header && !loop_blocks.contains(&t_bb) {
            (header, false, t_bb, ValueId::new(ops[0]))
        } else {
            return None;
        }
    } else {
        if lp.blocks.len() != 2 || latch == header {
            return None;
        }
        let h_term = func.blocks[header.index()].last_inst;
        let l_term = func.blocks[latch.index()].last_inst;
        if !h_term.is_valid() || !l_term.is_valid() {
            return None;
        }
        if func.insts[h_term.index()].op != Opcode::Branch
            || func.insts[l_term.index()].op != Opcode::Jump
        {
            return None;
        }
        if func.inst_raw_operands(&func.insts[l_term.index()]).first().copied()
            != Some(header.raw())
        {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[h_term.index()]);
        if ops.len() < 3 {
            return None;
        }
        let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        if t_bb == latch && !loop_blocks.contains(&f_bb) {
            (latch, true, f_bb, ValueId::new(ops[0]))
        } else if f_bb == latch && !loop_blocks.contains(&t_bb) {
            (latch, false, t_bb, ValueId::new(ops[0]))
        } else {
            return None;
        }
    };

    // Collect loop defs, require exactly 1 header Phi and 2 non-volatile 8-byte constant Stores.
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut stores: Vec<InstId> = Vec::new();
    let mut hdr_phis: Vec<InstId> = Vec::new();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            if inst.op == Opcode::Phi {
                if bb != header {
                    return None;
                }
                hdr_phis.push(iid);
                continue;
            }
            if inst.op.is_terminator() {
                continue;
            }
            if inst.op.is_eh_pad() {
                return None;
            }
            match inst.op {
                Opcode::Store => {
                    if bb != body_bb || inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    stores.push(iid);
                }
                _ => {
                    if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                        return None;
                    }
                }
            }
        }
    }
    if !(stores.len() == 1 || stores.len() == 2) || !(hdr_phis.len() == 1 || (stores.len() == 2 && hdr_phis.len() == 2)) {
        return None;
    }

    // Reject if any loop-defined value escapes outside the loop.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            for u in inst_value_uses(func, &func.insts[iid.index()]) {
                if loop_defs.contains(&u) {
                    return None;
                }
            }
        }
    }

    // Check `exit_bb` Phis: every incoming from `header` must dominate `preheader`.
    let mut exit_phis = Vec::new();
    for iid in func
        .block_insts(exit_bb)
        .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
    {
        let inst = func.insts[iid.index()];
        let (_, inc_val) = func
            .phi_incomings(&inst)
            .into_iter()
            .find(|&(p, _)| p == header)?;
        if !value_dominates_block(func, dom, inc_val, preheader) {
            return None;
        }
        exit_phis.push((iid, inc_val));
    }

    // Match loop-continue `ICmp`.
    let cmp_meta = func.value_meta(cond_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let cmp_ops = func.inst_raw_operands(&cmp_inst);
    if cmp_ops.len() < 2 {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let pred = if stay_on_true {
        raw_pred
    } else {
        invert_cmp_pred(raw_pred)?
    };
    let (lhs, rhs) = (ValueId::new(cmp_ops[0]), ValueId::new(cmp_ops[1]));

    let (iv_phi_iid, aux_ptr_phi) = if hdr_phis.len() == 1 {
        (hdr_phis[0], None)
    } else {
        // Support 2-Phi `(idx: I64, ptr: PTR)` loops (e.g. after `PtrIvFoldPass`).
        let (p0, p1) = (hdr_phis[0], hdr_phis[1]);
        let (t0, t1) = (
            func.value_type(func.insts[p0.index()].result)?,
            func.value_type(func.insts[p1.index()].result)?,
        );
        if t0 == TypeId::I64 && t1 == TypeId::PTR {
            (p0, Some(p1))
        } else if t1 == TypeId::I64 && t0 == TypeId::PTR {
            (p1, Some(p0))
        } else {
            return None;
        }
    };
    let iv_val = func.insts[iv_phi_iid.index()].result;
    let iv_ty = func.value_type(iv_val)?;
    let (init_val, step_val) = match_simple_loop_phi(func, iv_val, preheader, latch)?;
    let want_cmp_iv = if is_bottom_tested { step_val } else { iv_val };
    let limit = match pred {
        ICmpPred::Ult | ICmpPred::Ne if lhs == want_cmp_iv && !loop_defs.contains(&rhs) => rhs,
        ICmpPred::Ugt | ICmpPred::Ne if rhs == want_cmp_iv && !loop_defs.contains(&lhs) => lhs,
        _ => return None,
    };

    // Single-store constant-element fill (e.g. `miniz_oxide::inflate::core::init_tree`'s
    // 1-block rotated `u16` fills of 2048B (`0x031e`), 1152B (`0`), or `576B` `huff.count`).
    // Strictly requires an exact multiple-of-16 constant byte count handled directly by
    // Fast Path 2 (`1..=16` chunks) or Fast Path 3 (`>16` chunks: 128B/iter loop + 0..7 16B tail)
    // so the original scalar loop is never re-entered with a mismatched stride.
    if stores.len() == 1 {
        let s0_ops = func.inst_raw_operands(&func.insts[stores[0].index()]);
        if s0_ops.len() < 3 {
            return None;
        }
        let (p0, v0, a0) = (ValueId::new(s0_ops[0]), ValueId::new(s0_ops[1]), s0_ops[2]);
        let (elem_bytes, word) = const_elem_splat_u64(func, v0)?;
        let align = a0.clamp(1, 8);
        if iv_ty == TypeId::PTR {
            if !is_ptr_step(func, step_val, iv_val, elem_bytes)
                || !value_dominates_block(func, dom, init_val, preheader)
                || peel_ptr_const(func, p0) != (iv_val, 0)
            {
                return None;
            }
            let (s_root, s_off) = peel_ptr_const(func, init_val);
            let (e_root, e_off) = peel_ptr_const(func, limit);
            let total_bytes = if s_root == e_root && e_off > s_off {
                u64::try_from(e_off - s_off).ok()?
            } else if let Some(cv) = match_ptr_end_count(func, limit, init_val, elem_bytes)
                && let Some((c, _)) = const_int_of(func, cv)
            {
                u64::try_from(c).ok()?.checked_mul(elem_bytes)?
            } else {
                return None;
            };
            if total_bytes < 16 || !total_bytes.is_multiple_of(16) {
                return None;
            }
            let n = total_bytes / 16;
            if n > (i64::MAX as u64) / 16 {
                return None;
            }
            if !value_dominates_block(func, dom, s_root, preheader) {
                return None;
            }
            return Some(ConstPair16Plan {
                preheader,
                header,
                exit_bb,
                is_bottom_tested,
                is_ptr_iv: true,
                iv_phi: iv_phi_iid,
                base_root: s_root,
                base_off: s_off,
                count_val: None,
                const_count: Some(n),
                c0: word,
                c1: word,
                align,
                exit_phis,
            });
        }
        if iv_ty == TypeId::I64 {
            if const_int_of(func, init_val)?.0 != 0 || !is_unit_int_step(func, step_val, iv_val) {
                return None;
            }
            let (c, _) = const_int_of(func, limit)?;
            let total_bytes = u64::try_from(c).ok()?.checked_mul(elem_bytes)?;
            if total_bytes < 16 || !total_bytes.is_multiple_of(16) {
                return None;
            }
            let n = total_bytes / 16;
            if n > (i64::MAX as u64) / 16 {
                return None;
            }
            let base = match_indexed_ptr(func, p0, iv_val, elem_bytes, &loop_defs)?;
            let (base_root, base_off) = peel_ptr_const(func, base);
            if !value_dominates_block(func, dom, base_root, preheader) {
                return None;
            }
            return Some(ConstPair16Plan {
                preheader,
                header,
                exit_bb,
                is_bottom_tested,
                is_ptr_iv: false,
                iv_phi: iv_phi_iid,
                base_root,
                base_off,
                count_val: None,
                const_count: Some(n),
                c0: word,
                c1: word,
                align,
                exit_phis,
            });
        }
        return None;
    }

    // Decode the two constant stores: either two 8-byte (`I64`/`PTR`) stores (Unix `iovec`)
    // or one 4-byte (`I32`) + one 8-byte (`I64`/`PTR`) store into a fresh local `StackSlot`
    // (Windows `WSABUF` `[IoSlice::new(&[]); 64/16]`: `{ len: u32 = 0, pad[4], buf: *mut u8 = 1 }`).
    let s0_ops = func.inst_raw_operands(&func.insts[stores[0].index()]);
    let s1_ops = func.inst_raw_operands(&func.insts[stores[1].index()]);
    if s0_ops.len() < 3 || s1_ops.len() < 3 {
        return None;
    }
    let (p0, v0, a0) = (ValueId::new(s0_ops[0]), ValueId::new(s0_ops[1]), s0_ops[2]);
    let (p1, v1, a1) = (ValueId::new(s1_ops[0]), ValueId::new(s1_ops[1]), s1_ops[2]);
    let (b0, b1, needs_fresh_slot) = match (const_u64_bits(func, v0), const_u64_bits(func, v1)) {
        (Some(x0), Some(x1)) => (x0, x1, false),
        (Some(x0), None) => (x0, u64::from(const_u32_bits(func, v1)?), true),
        (None, Some(x1)) => (u64::from(const_u32_bits(func, v0)?), x1, true),
        (None, None) => return None,
    };
    let align = a0.min(a1).clamp(1, 8);

    if iv_ty == TypeId::I64 {
        if const_int_of(func, init_val)?.0 != 0 || !is_unit_int_step(func, step_val, iv_val) {
            return None;
        }
        if func.value_type(limit) != Some(TypeId::I64)
            || !value_dominates_block(func, dom, limit, preheader)
        {
            return None;
        }
        let (r0, off0, r1, off1) = if let Some(ptr_phi_iid) = aux_ptr_phi {
            let ptr_val = func.insts[ptr_phi_iid.index()].result;
            let (p_init, p_step) = match_simple_loop_phi(func, ptr_val, preheader, latch)?;
            if !is_ptr_step(func, p_step, ptr_val, 16)
                || !value_dominates_block(func, dom, p_init, preheader)
            {
                return None;
            }
            let (pr0, po0) = peel_ptr_const(func, p0);
            let (pr1, po1) = peel_ptr_const(func, p1);
            if pr0 != ptr_val || pr1 != ptr_val {
                return None;
            }
            let (root, base_o) = peel_ptr_const(func, p_init);
            (root, base_o + po0, root, base_o + po1)
        } else {
            let (r0, off0) = decompose_idx16_ptr(func, p0, iv_val, &loop_defs)?;
            let (r1, off1) = decompose_idx16_ptr(func, p1, iv_val, &loop_defs)?;
            (r0, off0, r1, off1)
        };
        if r0 != r1 || off0.abs_diff(off1) != 8 || !value_dominates_block(func, dom, r0, preheader)
        {
            return None;
        }
        let (base_off, c0, c1) = if off0 < off1 {
            (off0, b0, b1)
        } else {
            (off1, b1, b0)
        };
        let const_count = const_int_of(func, limit).and_then(|(c, _)| u64::try_from(c).ok());
        // On 1-block bottom-tested loops with constant `count == 0`, skip to preserve 1-trip semantics.
        if is_bottom_tested && const_count == Some(0) {
            return None;
        }
        if needs_fresh_slot
            && !const_count.is_some_and(|n| {
                fresh_slot_covers_pair16(func, dom, r0, base_off, n, &loop_blocks, exit_bb)
            })
        {
            return None;
        }
        // Only lower 2-Phi loops when `const_count` is known so the original loop is bypassed completely.
        if aux_ptr_phi.is_some() && const_count.is_none() {
            return None;
        }
        return Some(ConstPair16Plan {
            preheader,
            header,
            exit_bb,
            is_bottom_tested,
            is_ptr_iv: false,
            iv_phi: iv_phi_iid,
            base_root: r0,
            base_off,
            count_val: Some(limit),
            const_count,
            c0,
            c1,
            align,
            exit_phis,
        });
    }

    if iv_ty == TypeId::PTR {
        if aux_ptr_phi.is_some()
            || !is_ptr_step(func, step_val, iv_val, 16)
            || !value_dominates_block(func, dom, init_val, preheader)
        {
            return None;
        }
        let (r0, off0) = peel_ptr_const(func, p0);
        let (r1, off1) = peel_ptr_const(func, p1);
        if r0 != iv_val || r1 != iv_val || !((off0 == 0 && off1 == 8) || (off0 == 8 && off1 == 0)) {
            return None;
        }
        let (c0, c1) = if off0 == 0 { (b0, b1) } else { (b1, b0) };
        let (count_val, const_count) = if let Some(cv) = match_ptr_end_count(func, limit, init_val, 16) {
            if !value_dominates_block(func, dom, cv, preheader) {
                return None;
            }
            let cc = const_int_of(func, cv).and_then(|(c, _)| u64::try_from(c).ok());
            (Some(cv), cc)
        } else {
            let (end_root, end_off) = peel_ptr_const(func, limit);
            if end_root != init_val || end_off <= 0 || end_off % 16 != 0 {
                return None;
            }
            let n = u64::try_from(end_off / 16).ok()?;
            (None, Some(n))
        };
        if is_bottom_tested && const_count == Some(0) {
            return None;
        }
        let (base_root, base_off) = peel_ptr_const(func, init_val);
        if !value_dominates_block(func, dom, base_root, preheader) {
            return None;
        }
        if needs_fresh_slot
            && !const_count.is_some_and(|n| {
                fresh_slot_covers_pair16(func, dom, base_root, base_off, n, &loop_blocks, exit_bb)
            })
        {
            return None;
        }
        return Some(ConstPair16Plan {
            preheader,
            header,
            exit_bb,
            is_bottom_tested,
            is_ptr_iv: true,
            iv_phi: iv_phi_iid,
            base_root,
            base_off,
            count_val,
            const_count,
            c0,
            c1,
            align,
            exit_phis,
        });
    }

    None
}

fn append_const_vec_pair16(func: &mut Function, bb: BlockId, c0: u64, c1: u64) -> ValueId {
    let mut arr = [0u8; 64];
    arr[..8].copy_from_slice(&c0.to_le_bytes());
    arr[8..16].copy_from_slice(&c1.to_le_bytes());
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes: arr, len: 16 });
    let vty = TypeId::vec(VecWidth::V128, LaneType::I64);
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, vty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cid,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn append_const_vec_pair32(func: &mut Function, bb: BlockId, c0: u64, c1: u64) -> ValueId {
    let mut arr = [0u8; 64];
    arr[0..8].copy_from_slice(&c0.to_le_bytes());
    arr[8..16].copy_from_slice(&c1.to_le_bytes());
    arr[16..24].copy_from_slice(&c0.to_le_bytes());
    arr[24..32].copy_from_slice(&c1.to_le_bytes());
    let cid = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes: arr, len: 32 });
    let vty = TypeId::vec(VecWidth::V256, LaneType::I64);
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, vty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cid,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

fn add_exit_phi_incomings(func: &mut Function, exit_phis: &[(InstId, ValueId)], pred: BlockId) {
    for &(phi_id, inc_val) in exit_phis {
        let inst = func.insts[phi_id.index()];
        let mut words = Vec::with_capacity(inst.ops_len as usize + 2);
        for (p, v) in func.phi_incomings(&inst) {
            words.push(p.raw());
            words.push(v.raw());
        }
        words.push(pred.raw());
        words.push(inc_val.raw());
        let (os, ol) = func.push_operands(&words);
        func.insts[phi_id.index()].ops_start = os;
        func.insts[phi_id.index()].ops_len = ol;
    }
}

pub(super) fn lower_const_pair16_loop(
    func: &mut Function, plan: ConstPair16Plan, dead_prefix_init: bool, use_avx2: bool,
) {
    // Bump local StackSlot alignment to 16 when `base` is 16-byte aligned within the slot so
    // ARM64 pairs consecutive 16B stores into 32B `stp q, q` instructions.
    let mut store_align = plan.align.clamp(1, 8);
    if plan.base_off % 16 == 0
        && let Some(meta) = func.value_meta(plan.base_root)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
        && let Some(def) = func.insts.get(meta.def as usize)
        && def.op == Opcode::AddrOfSlot
        && let Some(&raw) = func.inst_raw_operands(def).first()
    {
        let slot = SlotId::new(raw);
        if !func.slots[slot.index()].scalable {
            func.slots[slot.index()].align = func.slots[slot.index()].align.max(16);
            store_align = 16;
        }
    }

    let outside_pred = plan.preheader;
    let ph = func.create_block();
    func.blocks[ph.index()].region = func.blocks[plan.header.index()].region;
    replace_terminator_target(func, outside_pred, plan.header, ph);

    // Zero trips and proven dead initializations share the exit-phi repair.
    if dead_prefix_init || plan.const_count == Some(0) {
        let mut b = FunctionBuilder::new(func);
        b.switch_to_block(ph);
        b.jump(plan.exit_bb);
        b.finish();
        remove_phi_incoming(func, plan.header, outside_pred);
        add_exit_phi_incomings(func, &plan.exit_phis, ph);
        return;
    }

    let v_const = append_const_vec_pair16(func, ph, plan.c0, plan.c1);
    let base = if plan.base_off == 0 {
        plan.base_root
    } else {
        let mut b = FunctionBuilder::new(func);
        b.switch_to_block(ph);
        let off_c = b.const_int(TypeId::I64, (plan.base_off as i64) as u64 as u128);
        let p = b.ptr_offset(plan.base_root, off_c);
        b.finish();
        p
    };

    // Fast path 2: small constant `1 <= count <= 16` -> straight-line 16B `ConstVec` stores.
    if let Some(n) = plan.const_count
        && (1..=16).contains(&n)
    {
        let mut b = FunctionBuilder::new(func);
        b.switch_to_block(ph);
        for k in 0..n {
            let ptr = if k == 0 {
                base
            } else {
                let off = b.const_int(TypeId::I64, u128::from(k * 16));
                b.ptr_offset(base, off)
            };
            b.store(ptr, v_const, store_align);
        }
        b.jump(plan.exit_bb);
        b.finish();
        remove_phi_incoming(func, plan.header, outside_pred);
        add_exit_phi_incomings(func, &plan.exit_phis, ph);
        return;
    }

    // Fast path 3: constant `count > 16` -> 128B/iter SIMD loop (4x 32B AVX2 or 8x 16B) + tail.
    if let Some(n) = plan.const_count
        && n > 16
        && n <= (i64::MAX as u64) / 16
    {
        let loop_chunks = n & !7;
        let tail_chunks = n & 7;
        let v_loop = if use_avx2 {
            append_const_vec_pair32(func, ph, plan.c0, plan.c1)
        } else {
            v_const
        };
        let (stores_per_iter, store_stride) = if use_avx2 { (4u128, 32u128) } else { (8u128, 16u128) };
        let exit_pred = {
            let mut b = FunctionBuilder::new(func);
            let vec_bb = b.create_block();
            let tail_bb = if tail_chunks > 0 { Some(b.create_block()) } else { None };
            b.switch_to_block(ph);
            let zero = b.const_int(TypeId::I64, 0);
            let end_bytes = b.const_int(TypeId::I64, u128::from(loop_chunks * 16));
            let step_bytes = b.const_int(TypeId::I64, 128);
            b.jump(vec_bb);

            b.switch_to_block(vec_bb);
            let (off_phi, off) = b.phi(TypeId::I64, &[(ph, zero)]);
            let p = b.ptr_offset(base, off);
            for k in 0..stores_per_iter {
                let pk = if k == 0 {
                    p
                } else {
                    let delta = b.const_int(TypeId::I64, k * store_stride);
                    b.ptr_offset(p, delta)
                };
                b.store(pk, v_loop, store_align);
            }
            let next_off = b.add(off, step_bytes);
            b.add_phi_incoming(off_phi, vec_bb, next_off);
            let more = b.icmp(ICmpPred::Ult, next_off, end_bytes);
            let loop_exit = tail_bb.unwrap_or(plan.exit_bb);
            b.branch(more, vec_bb, loop_exit);

            if let Some(tbb) = tail_bb {
                b.switch_to_block(tbb);
                for k in 0..tail_chunks {
                    let delta = b.const_int(TypeId::I64, u128::from((loop_chunks + k) * 16));
                    let pk = b.ptr_offset(base, delta);
                    b.store(pk, v_const, store_align);
                }
                b.jump(plan.exit_bb);
                b.finish();
                tbb
            } else {
                b.finish();
                vec_bb
            }
        };
        remove_phi_incoming(func, plan.header, outside_pred);
        add_exit_phi_incomings(func, &plan.exit_phis, exit_pred);
        return;
    }

    // Fast path 4: runtime `count` (or non-multiple-of-8 constant > 16) -> guarded 4x (64B/iter)
    // NEON pre-loop rejoining the original scalar loop for the `< 4` element tail.
    rename_phi_pred(func, plan.header, outside_pred, ph);
    let count = if let Some(cv) = plan.count_val {
        cv
    } else {
        let mut b = FunctionBuilder::new(func);
        b.switch_to_block(ph);
        let c = b.const_int(TypeId::I64, u128::from(plan.const_count.unwrap()));
        b.finish();
        c
    };

    let tail_check_bb_opt = {
        let mut b = FunctionBuilder::new(func);
        let vec_bb = b.create_block();
        let tail_bb = if plan.is_bottom_tested {
            Some(b.create_block())
        } else {
            None
        };

        b.switch_to_block(ph);
        let zero = b.const_int(TypeId::I64, 0);
        let step4 = b.const_int(TypeId::I64, 4);
        let mask = b.const_int(TypeId::I64, u128::from(!3u64));
        let end = b.binop(Opcode::And, InstFlags::NONE, count, mask);
        let excess = b.binop(Opcode::Sub, InstFlags::NONE, count, step4);
        let max_safe = b.const_int(TypeId::I64, (i64::MAX as u128 / 16) - 4);
        let bulk = b.icmp(ICmpPred::Ule, excess, max_safe);
        b.branch(bulk, vec_bb, plan.header);

        b.switch_to_block(vec_bb);
        let (idx_phi, idx) = b.phi(TypeId::I64, &[(ph, zero)]);
        let sh4 = b.const_int(TypeId::I64, 4);
        let byte_off = b.binop(Opcode::Shl, InstFlags::NONE, idx, sh4);
        let p = b.ptr_offset(base, byte_off);
        for k in 0..4u128 {
            let pk = if k == 0 {
                p
            } else {
                let d = b.const_int(TypeId::I64, k * 16);
                b.ptr_offset(p, d)
            };
            b.store(pk, v_const, store_align);
        }
        let next = b.add(idx, step4);
        b.add_phi_incoming(idx_phi, vec_bb, next);
        let more = b.icmp(ICmpPred::Ult, next, end);

        let resume_val = if plan.is_ptr_iv {
            let next_bytes = b.binop(Opcode::Shl, InstFlags::NONE, next, sh4);
            b.ptr_offset(base, next_bytes)
        } else {
            next
        };

        if let Some(tbb) = tail_bb {
            b.branch(more, vec_bb, tbb);
            b.switch_to_block(tbb);
            let has_tail = b.icmp(ICmpPred::Ult, end, count);
            b.add_phi_incoming(plan.iv_phi, tbb, resume_val);
            b.branch(has_tail, plan.header, plan.exit_bb);
        } else {
            b.add_phi_incoming(plan.iv_phi, vec_bb, resume_val);
            b.branch(more, vec_bb, plan.header);
        }
        b.finish();
        tail_bb
    };

    if let Some(tbb) = tail_check_bb_opt {
        add_exit_phi_incomings(func, &plan.exit_phis, tbb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_pass;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};

    #[test]
    fn arbitrary_patterns_keep_the_tail_and_neighboring_words() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let i = TypeId::I64;
        let id = m.declare_function("repeat", vec![i, i], vec![i], CallingConv::C);
        let mut b = m.build_function(id);
        let [entry, h, body, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let n = b.param(0);
        let value = b.param(1);
        let slot = b.create_slot(160, 8);
        let buffer = b.addr_of_slot(slot);
        let size = b.const_int(i, 160);
        let guard = b.const_int(TypeId::I8, 0x5a);
        b.memset(buffer, guard, size, 8, false);
        let zero = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        let eight = b.const_int(i, 8);
        let base = b.ptr_offset(buffer, eight);
        b.jump(h);
        b.switch_to_block(h);
        let (phi, iv) = b.phi(i, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(more, body, exit);
        b.switch_to_block(body);
        let off = b.mul(iv, eight);
        let pos = b.ptr_offset(base, off);
        b.store(pos, value, 8);
        let next = b.add(iv, one);
        b.add_phi_incoming(phi, body, next);
        b.jump(h);
        b.switch_to_block(exit);
        let mut result = zero;
        let factor = b.const_int(i, 31);
        for j in 0..20 {
            let off = b.const_int(i, j * 8);
            let ptr = b.ptr_offset(buffer, off);
            let x = b.load(ptr, i, 8);
            let prev = b.mul(result, factor);
            result = b.add(prev, x);
        }
        b.ret(&[result]);
        b.finish();
        let before = m.finish();
        for level in [
            wz_target::OptLevel::Aggressive,
            wz_target::OptLevel::Default,
        ] {
            let cfg = OptPipelineConfig::for_level(level, target);
            for n in 0..=18 {
                for v in [1, -5, 0x102030405060708, i64::MIN] {
                    let args = [n, v].map(InterpValue::i64);
                    let after = diff_check_pass(
                        &before,
                        &FillMemsetPass,
                        id,
                        &args,
                        cfg.clone(),
                        InterpConfig::default(),
                    )
                    .unwrap();
                    let f = after.defined_func(id).unwrap();
                    assert_eq!(
                        f.insts.iter().any(|i| i.op == Opcode::VecSplat),
                        level == wz_target::OptLevel::Aggressive
                    );
                }
            }
        }
    }

    #[test]
    fn const_pair16_bottom_and_top_tested_loops_vectorize_and_match_scalar() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;

        // 1. Constant 16 (straight-line) & constant 64 (8x loop) bottom-tested `[IoSlice; N]`.
        for n in [16u64, 64u64] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("fill_ioslice", vec![], vec![i], CallingConv::Rust);
            let mut b = m.build_function(id);
            let [entry, hdr, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let slot = b.create_slot((n * 16) as u32, 8);
            let base = b.addr_of_slot(slot);
            let z = b.const_int(i, 0);
            let one = b.const_int(i, 1);
            let c_n = b.const_int(i, u128::from(n));
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (phi, iv) = b.phi(i, &[(entry, z)]);
            let sh4 = b.const_int(i, 4);
            let c8 = b.const_int(i, 8);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, iv, sh4);
            let p0 = b.ptr_offset(base, off);
            let p1 = b.ptr_offset(p0, c8);
            let dangling = b.cast(Opcode::IntToPtr, one, TypeId::PTR);
            b.store(p0, dangling, 8);
            b.store(p1, z, 8);
            let next = b.add(iv, one);
            b.add_phi_incoming(phi, hdr, next);
            let more = b.icmp(ICmpPred::Ult, next, c_n);
            b.branch(more, hdr, exit);

            b.switch_to_block(exit);
            let mut acc = z;
            for k in 0..(n * 2) {
                let off = b.const_int(i, u128::from(k * 8));
                let p = b.ptr_offset(base, off);
                let v = b.load(p, i, 8);
                acc = b.add(acc, v);
            }
            b.ret(&[acc]);
            b.finish();
            let before = m.finish();
            let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FillMemsetPass,
                id,
                &[],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            assert!(
                f.insts.iter().any(|inst| inst.op == Opcode::ConstVec),
                "n={n} must lower to ConstVec V128 stores"
            );
            assert_eq!(f.slots[slot.index()].align, 16, "local slot align must bump to 16");
        }

        // 2. Runtime count 0..=18 on 2-block top-tested loop preserves guard words & tail.
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("fill_pair16_dyn", vec![i], vec![i], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [entry, hdr, body, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let n = b.param(0);
        let slot = b.create_slot(320, 8);
        let buf = b.addr_of_slot(slot);
        let sz = b.const_int(i, 320);
        let guard = b.const_int(TypeId::I8, 0x3c);
        b.memset(buf, guard, sz, 8, false);
        let z = b.const_int(i, 0);
        let one = b.const_int(i, 1);
        let c16 = b.const_int(i, 16);
        let base = b.ptr_offset(buf, c16);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (phi, iv) = b.phi(i, &[(entry, z)]);
        let more = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(more, body, exit);

        b.switch_to_block(body);
        let sh4 = b.const_int(i, 4);
        let c8 = b.const_int(i, 8);
        let off = b.binop(Opcode::Shl, InstFlags::NONE, iv, sh4);
        let p0 = b.ptr_offset(base, off);
        let p1 = b.ptr_offset(p0, c8);
        let magic = b.const_int(i, 0x1122_3344_5566_7788);
        b.store(p0, magic, 8);
        b.store(p1, z, 8);
        let next = b.add(iv, one);
        b.add_phi_incoming(phi, body, next);
        b.jump(hdr);

        b.switch_to_block(exit);
        let mut acc = z;
        let mul_k = b.const_int(i, 31);
        for k in 0..40u128 {
            let off = b.const_int(i, k * 8);
            let p = b.ptr_offset(buf, off);
            let v = b.load(p, i, 8);
            let prev = b.mul(acc, mul_k);
            acc = b.add(prev, v);
        }
        b.ret(&[acc]);
        b.finish();
        let before = m.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for cnt in 0..=18i64 {
            let after = diff_check_pass(
                &before,
                &FillMemsetPass,
                id,
                &[InterpValue::i64(cnt)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            assert!(
                after
                    .defined_func(id)
                    .unwrap()
                    .insts
                    .iter()
                    .any(|inst| inst.op == Opcode::ConstVec)
            );
        }
    }

    #[test]
    fn rotated_const_u16_fill_loops_lower_to_v128_and_preserve_semantics() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        // Models `miniz_oxide::inflate::core::init_tree`: two sequential 1-block rotated
        // pointer-IV u16 fills (2048B of `0x031e` + 1152B of `0`) with surrounding guards.
        let mut m = ModuleBuilder::new(target);
        let id = m.declare_function("init_tree_u16_fills", vec![], vec![i], CallingConv::Rust);
        let mut b = m.build_function(id);
        let [entry, loop1, mid, loop2, exit] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(entry);
        let total = 3232u32; // 16B guard + 2048B + 1152B + 16B guard
        let slot = b.create_slot(total, 2);
        let buf = b.addr_of_slot(slot);
        let sz = b.const_int(i, u128::from(total));
        let guard = b.const_int(TypeId::I8, 0x5a);
        b.memset(buf, guard, sz, 2, false);
        let c16 = b.const_int(i, 16);
        let c2048 = b.const_int(i, 2048);
        let c1152 = b.const_int(i, 1152);
        let c2 = b.const_int(i, 2);
        let start1 = b.ptr_offset(buf, c16);
        let end1 = b.ptr_offset(start1, c2048);
        let fill1 = b.const_int(TypeId::I16, 0x031e);
        b.jump(loop1);

        b.switch_to_block(loop1);
        let (p1_phi, p1) = b.phi(TypeId::PTR, &[(entry, start1)]);
        b.store(p1, fill1, 2);
        let p1_next = b.ptr_offset(p1, c2);
        b.add_phi_incoming(p1_phi, loop1, p1_next);
        let more1 = b.icmp(ICmpPred::Ne, p1_next, end1);
        b.branch(more1, loop1, mid);

        b.switch_to_block(mid);
        let end2 = b.ptr_offset(end1, c1152);
        let fill2 = b.const_zero(TypeId::I16);
        b.jump(loop2);

        b.switch_to_block(loop2);
        let (p2_phi, p2) = b.phi(TypeId::PTR, &[(mid, end1)]);
        b.store(p2, fill2, 2);
        let p2_next = b.ptr_offset(p2, c2);
        b.add_phi_incoming(p2_phi, loop2, p2_next);
        let more2 = b.icmp(ICmpPred::Ne, p2_next, end2);
        b.branch(more2, loop2, exit);

        b.switch_to_block(exit);
        let mut acc = b.const_int(i, 0);
        let mul_k = b.const_int(i, 131);
        for off in [0u128, 16, 1024, 2062, 2064, 2600, 3214, 3216, 3224] {
            let co = b.const_int(i, off);
            let p = b.ptr_offset(buf, co);
            let v = b.load(p, i, 2);
            let prev = b.mul(acc, mul_k);
            acc = b.add(prev, v);
        }
        b.ret(&[acc]);
        b.finish();

        let before = m.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FillMemsetPass,
            id,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        let const_vecs = f.insts.iter().filter(|inst| inst.op == Opcode::ConstVec).count();
        assert_eq!(const_vecs, 2, "both rotated u16 fill loops must lower to 128B/iter ConstVec loops");
    }

    #[test]
    fn widens_non_multiple_of_128_const_fills_576b_and_400b() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ModuleBuilder::new(target);
        let i = TypeId::I64;
        let id = m.declare_function("fill_576_400", vec![], vec![i], CallingConv::Rust);
        let mut b = m.build_function(id);
        let entry = b.create_block();
        let loop1 = b.create_block();
        let mid = b.create_block();
        let loop2 = b.create_block();
        let exit = b.create_block();
        let total = 1040u32;
        let slot = b.create_slot(total, 16);

        b.switch_to_block(entry);
        let buf = b.addr_of_slot(slot);
        let sz = b.const_int(i, u128::from(total));
        let guard = b.const_int(TypeId::I8, 0x5a);
        b.memset(buf, guard, sz, 4, false);
        let c16 = b.const_int(i, 16);
        let c576 = b.const_int(i, 576);
        let c2 = b.const_int(i, 2);
        let start1 = b.ptr_offset(buf, c16);
        let end1 = b.ptr_offset(start1, c576);
        let zero16 = b.const_zero(TypeId::I16);
        b.jump(loop1);

        // Ptr-IV 576B zero fill (288 x u16 = 4 x 128B + 4 x 16B, e.g. huff.count)
        b.switch_to_block(loop1);
        let (p1_phi, p1) = b.phi(TypeId::PTR, &[(entry, start1)]);
        b.store(p1, zero16, 2);
        let p1_next = b.ptr_offset(p1, c2);
        b.add_phi_incoming(p1_phi, loop1, p1_next);
        let more1 = b.icmp(ICmpPred::Ne, p1_next, end1);
        b.branch(more1, loop1, mid);

        // Int-IV 400B u32 fill (100 x u32 = 3 x 128B + 1 x 16B)
        b.switch_to_block(mid);
        let c608 = b.const_int(i, 608);
        let start2 = b.ptr_offset(buf, c608);
        let zero64 = b.const_int(i, 0);
        let one64 = b.const_int(i, 1);
        let c4 = b.const_int(i, 4);
        let lim2 = b.const_int(i, 100);
        let fill32 = b.const_int(TypeId::I32, 0x1234_5678);
        b.jump(loop2);

        b.switch_to_block(loop2);
        let (iv_phi, iv) = b.phi(i, &[(mid, zero64)]);
        let off2 = b.mul(iv, c4);
        let p2 = b.ptr_offset(start2, off2);
        b.store(p2, fill32, 4);
        let iv_next = b.add(iv, one64);
        b.add_phi_incoming(iv_phi, loop2, iv_next);
        let more2 = b.icmp(ICmpPred::Ult, iv_next, lim2);
        b.branch(more2, loop2, exit);

        b.switch_to_block(exit);
        let mut acc = b.const_int(i, 0);
        let mul_k = b.const_int(i, 131);
        for off in [0u128, 16, 520, 528, 584, 592, 600, 608, 984, 992, 1000, 1008] {
            let co = b.const_int(i, off);
            let p = b.ptr_offset(buf, co);
            let v = b.load(p, i, 4);
            let prev = b.mul(acc, mul_k);
            acc = b.add(prev, v);
        }
        b.ret(&[acc]);
        b.finish();

        let before = m.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FillMemsetPass,
            id,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(id).unwrap();
        let const_vecs = f.insts.iter().filter(|inst| inst.op == Opcode::ConstVec).count();
        assert_eq!(const_vecs, 2, "576B and 400B fills must lower to 128B loop + 16B tail ConstVec stores");
    }
}
