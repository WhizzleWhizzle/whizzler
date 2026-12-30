//! Guard contiguous unit-stride i64 and f64 copies for 64-byte NEON transfers.
//! Fall back to the scalar loop for possible overlap, overflow, short
//! counts, and the last one to seven elements. Reject volatile accesses.
#[path = "copy/backward.rs"]
mod backward;

use super::*;
use crate::analysis::{CfgInfo, ColdTierMap, LoopForest};
use crate::passes::util::{const_int_of, rename_phi_pred, replace_terminator_target};
use wz_ir::{FunctionBuilder, ICmpPred};

const I: TypeId = TypeId::I64;
const V: TypeId = TypeId::V128_I64;
const MAX_LOOP_INSTS: usize = 16;
const STEP_ELEMS: u64 = 8;
/// Largest element count whose byte length (`count << 3`) fits in positive `i64`
/// without signed or unsigned overflow.
const MAX_SAFE_ELEMS: u64 = (i64::MAX as u64) >> 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopCmp {
    SignedLt,
    UnsignedLt,
}

#[derive(Clone, Copy)]
enum IndexOffset {
    Zero,
    Add(ValueId),
    Sub(ValueId),
}

struct CopyPlan {
    pre: BlockId,
    header: BlockId,
    exit: BlockId,
    iv_phi: InstId,
    first: ValueId,
    first_const: Option<u64>,
    end: ValueId,
    cmp: LoopCmp,
    const_count: Option<u64>,
    src_base: ValueId,
    src_off: IndexOffset,
    src_align: u32,
    dst_base: ValueId,
    dst_off: IndexOffset,
    dst_align: u32,
    exit_phis: Vec<(InstId, ValueId)>,
}

#[inline]
fn allow_wrap_flags(flags: InstFlags) -> bool {
    (flags.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw())) == 0
}

fn is_outside(f: &Function, header: BlockId, v: ValueId) -> bool {
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[m.def as usize].block != header
    })
}

// Vector loads and stores only transfer bytes. The source value must
// feed the store directly, so no conversion can alter NaNs or signed zero.
fn copy_element(ty: Option<TypeId>) -> bool {
    matches!(ty, Some(I | TypeId::F64))
}

/// Fast zero-allocation pre-scan: returns `true` only if `f` has a non-cold,
/// non-EH single-block self-loop with a non-volatile i64 or f64 load and store.
pub(super) fn has_candidate(f: &Function) -> bool {
    for (bi, blk) in f.blocks.iter().enumerate() {
        if blk.cold || blk.region.is_valid() || blk.last_inst.is_invalid() {
            continue;
        }
        let term = &f.insts[blk.last_inst.index()];
        if term.op != Opcode::Branch || term.flags != InstFlags::NONE {
            continue;
        }
        let &[_, t, e] = f.inst_raw_operands(term) else {
            continue;
        };
        let self_raw = bi as u32;
        if (t == self_raw) == (e == self_raw) {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let mut count = 0usize;
        let mut has_load = false;
        let mut has_store = false;
        for id in f.block_insts(bb) {
            count += 1;
            if count > MAX_LOOP_INSTS {
                has_load = false;
                break;
            }
            let inst = &f.insts[id.index()];
            if inst.flags != InstFlags::NONE {
                continue;
            }
            if inst.op == Opcode::Load && copy_element(f.value_type(inst.result)) {
                has_load = true;
            } else if inst.op == Opcode::Store {
                let ops = f.inst_raw_operands(inst);
                if ops.len() >= 2 && copy_element(f.value_type(ValueId::new(ops[1]))) {
                    has_store = true;
                }
            }
        }
        if has_load && has_store {
            return true;
        }
    }
    false
}

fn match_unit_i64_ptr(
    f: &Function,
    header: BlockId,
    iv: ValueId,
    ptr: ValueId,
) -> Option<(ValueId, IndexOffset)> {
    let ptr_inst = def(f, ptr)?;
    if ptr_inst.op != Opcode::PtrOffset || ptr_inst.flags != InstFlags::NONE {
        return None;
    }
    let &[base_raw, off_raw] = f.inst_raw_operands(&ptr_inst) else {
        return None;
    };
    let base = ValueId::new(base_raw);
    let off = ValueId::new(off_raw);
    if !is_outside(f, header, base) || f.value_type(base) != Some(TypeId::PTR) {
        return None;
    }
    let scale = def(f, off)?;
    if !allow_wrap_flags(scale.flags) || f.value_type(off) != Some(I) {
        return None;
    }
    let &[sa_raw, sb_raw] = f.inst_raw_operands(&scale) else {
        return None;
    };
    let (sa, sb) = (ValueId::new(sa_raw), ValueId::new(sb_raw));
    let idx = match scale.op {
        Opcode::Shl if const_int_of(f, sb) == Some((3, 64)) => sa,
        Opcode::Mul if const_int_of(f, sb) == Some((8, 64)) => sa,
        Opcode::Mul if const_int_of(f, sa) == Some((8, 64)) => sb,
        _ => return None,
    };
    if f.value_type(idx) != Some(I) {
        return None;
    }
    if idx == iv {
        return Some((base, IndexOffset::Zero));
    }
    let idx_inst = def(f, idx)?;
    if !allow_wrap_flags(idx_inst.flags) {
        return None;
    }
    let &[ia_raw, ib_raw] = f.inst_raw_operands(&idx_inst) else {
        return None;
    };
    let (ia, ib) = (ValueId::new(ia_raw), ValueId::new(ib_raw));
    match idx_inst.op {
        Opcode::Add if ia == iv && is_outside(f, header, ib) => Some((base, IndexOffset::Add(ib))),
        Opcode::Add if ib == iv && is_outside(f, header, ia) => Some((base, IndexOffset::Add(ia))),
        Opcode::Sub if ia == iv && is_outside(f, header, ib) => Some((base, IndexOffset::Sub(ib))),
        _ => None,
    }
}

fn analyze(
    f: &Function,
    graph: &CfgInfo,
    lp: &LoopInfo,
    escaping: &mut Option<Vec<bool>>,
) -> Option<CopyPlan> {
    let header = lp.header;
    if lp.blocks.len() != 1 || lp.latches.as_slice() != [header] {
        return None;
    }
    let preds = graph.preds(header);
    if preds.len() != 2 || !preds.contains(&header) {
        return None;
    }
    let pre = *preds.iter().find(|&&p| p != header)?;
    if f.blocks[pre.index()].region.is_valid() || f.blocks[pre.index()].last_inst.is_invalid() {
        return None;
    }
    let pre_term = f.insts[f.blocks[pre.index()].last_inst.index()];
    let pre_ops = f.inst_raw_operands(&pre_term);
    match pre_term.op {
        Opcode::Jump if pre_ops == [header.raw()] => {}
        Opcode::Branch
            if pre_ops.len() == 3
                && (pre_ops[1] == header.raw()) != (pre_ops[2] == header.raw()) =>
        {
            // Avoid re-vectorizing the scalar fallback of an already-guarded copy.
            let sibling = BlockId::new(if pre_ops[1] == header.raw() {
                pre_ops[2]
            } else {
                pre_ops[1]
            });
            if f.block_insts(sibling).take(MAX_LOOP_INSTS + 8).any(|id| {
                let inst = &f.insts[id.index()];
                inst.op == Opcode::Load && f.value_type(inst.result) == Some(V)
            }) {
                return None;
            }
        }
        _ => return None,
    }

    let iv_phi = f.blocks[header.index()].first_inst;
    if iv_phi.is_invalid() {
        return None;
    }
    let phi = f.insts[iv_phi.index()];
    let iv = phi.result;
    if phi.op != Opcode::Phi
        || phi.flags != InstFlags::NONE
        || f.value_type(iv) != Some(I)
        || f.inst_raw_operands(&phi).len() != 4
    {
        return None;
    }
    let first = incoming(f, phi, pre)?;
    let next = incoming(f, phi, header)?;
    if !is_outside(f, header, first) {
        return None;
    }
    let next_meta = f.value_meta(next)?;
    if next_meta.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links[next_meta.def as usize].block != header
    {
        return None;
    }
    let next_inst = f.insts[next_meta.def as usize];
    if next_inst.op != Opcode::Add || !allow_wrap_flags(next_inst.flags) {
        return None;
    }
    let &[na, nb] = f.inst_raw_operands(&next_inst) else {
        return None;
    };
    let (na, nb) = (ValueId::new(na), ValueId::new(nb));
    if !((na == iv && const_int_of(f, nb) == Some((1, 64)))
        || (nb == iv && const_int_of(f, na) == Some((1, 64))))
    {
        return None;
    }

    let last_inst = f.blocks[header.index()].last_inst;
    if last_inst.is_invalid() {
        return None;
    }
    let term = f.insts[last_inst.index()];
    if term.op != Opcode::Branch || term.flags != InstFlags::NONE {
        return None;
    }
    let &[cond_raw, t_raw, e_raw] = f.inst_raw_operands(&term) else {
        return None;
    };
    let (t_bb, e_bb) = (BlockId::new(t_raw), BlockId::new(e_raw));
    let (exit, invert) = if t_bb == header && e_bb != header {
        (e_bb, false)
    } else if e_bb == header && t_bb != header {
        (t_bb, true)
    } else {
        return None;
    };
    let cond_val = ValueId::new(cond_raw);
    let cond_meta = f.value_meta(cond_val)?;
    if cond_meta.flags.contains(ValueFlags::IS_PARAM)
        || f.inst_links[cond_meta.def as usize].block != header
    {
        return None;
    }
    let cond_inst = f.insts[cond_meta.def as usize];
    if cond_inst.op != Opcode::ICmp || cond_inst.flags != InstFlags::NONE {
        return None;
    }
    let mut pred = ICmpPred::from_u16(cond_inst.aux)?;
    if invert {
        pred = invert_pred(pred);
    }
    let &[ca_raw, cb_raw] = f.inst_raw_operands(&cond_inst) else {
        return None;
    };
    let (ca, cb) = (ValueId::new(ca_raw), ValueId::new(cb_raw));
    let end = if ca == next {
        cb
    } else if cb == next {
        pred = swap_pred(pred);
        ca
    } else {
        return None;
    };
    if !is_outside(f, header, end) || f.value_type(end) != Some(I) {
        return None;
    }
    let cmp = match pred {
        ICmpPred::Slt => LoopCmp::SignedLt,
        ICmpPred::Ult | ICmpPred::Ne => LoopCmp::UnsignedLt,
        _ => return None,
    };

    let first_const = const_int_of(f, first).and_then(|(v, bits)| (bits == 64).then_some(v as u64));
    let end_const = const_int_of(f, end).and_then(|(v, bits)| (bits == 64).then_some(v as u64));
    let const_count = if let (Some(s), Some(e)) = (first_const, end_const) {
        let ordered = match cmp {
            LoopCmp::SignedLt => (s as i64) < (e as i64),
            LoopCmp::UnsignedLt => s < e,
        };
        if !ordered {
            return None;
        }
        let count = e.wrapping_sub(s);
        if !(STEP_ELEMS..=MAX_SAFE_ELEMS).contains(&count) {
            return None;
        }
        Some(count)
    } else {
        None
    };

    let mut load_info = None;
    let mut store_info = None;
    let mut header_defs = [ValueId::INVALID; MAX_LOOP_INSTS];
    let mut def_len = 0usize;
    let mut inst_count = 0usize;
    for id in f.block_insts(header) {
        inst_count += 1;
        if inst_count > MAX_LOOP_INSTS {
            return None;
        }
        let inst = f.insts[id.index()];
        if inst.result.is_valid() {
            header_defs[def_len] = inst.result;
            def_len += 1;
        }
        match inst.op {
            Opcode::Phi => {
                if id != iv_phi || inst.flags != InstFlags::NONE {
                    return None;
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Shl | Opcode::Mul => {
                if !allow_wrap_flags(inst.flags) {
                    return None;
                }
            }
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::ICmp
            | Opcode::Branch => {
                if inst.flags != InstFlags::NONE {
                    return None;
                }
            }
            Opcode::Load => {
                if inst.flags != InstFlags::NONE
                    || load_info.is_some()
                    || store_info.is_some()
                    || !copy_element(f.value_type(inst.result))
                {
                    return None;
                }
                let &[ptr_raw, align] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                if align == 0 || !align.is_power_of_two() {
                    return None;
                }
                load_info = Some((inst.result, ValueId::new(ptr_raw), align));
            }
            Opcode::Store => {
                if inst.flags != InstFlags::NONE || store_info.is_some() || load_info.is_none() {
                    return None;
                }
                let &[ptr_raw, val_raw, align] = f.inst_raw_operands(&inst) else {
                    return None;
                };
                if align == 0 || !align.is_power_of_two() {
                    return None;
                }
                store_info = Some((ValueId::new(ptr_raw), ValueId::new(val_raw), align));
            }
            _ => return None,
        }
    }
    let (load_res, src_ptr, src_align) = load_info?;
    let (dst_ptr, store_val, dst_align) = store_info?;
    if store_val != load_res || src_ptr == dst_ptr {
        return None;
    }
    let (src_base, src_off) = match_unit_i64_ptr(f, header, iv, src_ptr)?;
    let (dst_base, dst_off) = match_unit_i64_ptr(f, header, iv, dst_ptr)?;

    let defs = &header_defs[..def_len];
    if escaping.get_or_insert_with(|| live_out_blocks(f))[header.index()] {
        return None;
    }
    let mut exit_phis = Vec::new();
    for id in f.block_insts(exit) {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let inc = incoming(f, inst, header)?;
        if defs.contains(&inc) {
            return None;
        }
        exit_phis.push((id, inc));
    }

    Some(CopyPlan {
        pre,
        header,
        exit,
        iv_phi,
        first,
        first_const,
        end,
        cmp,
        const_count,
        src_base,
        src_off,
        src_align,
        dst_base,
        dst_off,
        dst_align,
        exit_phis,
    })
}

fn shift_three(b: &mut FunctionBuilder<'_>, cache: &mut Option<ValueId>) -> ValueId {
    *cache.get_or_insert_with(|| b.const_int(I, 3))
}

fn start_ptr(
    b: &mut FunctionBuilder<'_>,
    base: ValueId,
    first: ValueId,
    first_const: Option<u64>,
    off: IndexOffset,
    three: &mut Option<ValueId>,
) -> ValueId {
    let idx0 = match off {
        IndexOffset::Zero => {
            if first_const == Some(0) {
                return base;
            }
            first
        }
        IndexOffset::Add(k) => b.add(first, k),
        IndexOffset::Sub(k) => b.sub(first, k),
    };
    let sh = shift_three(b, three);
    let bytes0 = b.binop(Opcode::Shl, InstFlags::NONE, idx0, sh);
    b.ptr_offset(base, bytes0)
}

fn emit(f: &mut Function, p: CopyPlan, arch: wz_target::Arch) {
    let const_rem = p.const_count.map_or(0, |n| n % STEP_ELEMS);
    let full_const_v128_tail =
        arch == wz_target::Arch::X86_64 && p.const_count.is_some() && const_rem != 0;
    let guard_bb = f.create_block();
    let vec_loop = f.create_block();
    let vec_done = p.const_count.is_none().then(|| f.create_block());
    let vec_tail = full_const_v128_tail.then(|| f.create_block());

    replace_terminator_target(f, p.pre, p.header, guard_bb);
    rename_phi_pred(f, p.header, p.pre, guard_bb);

    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(guard_bb);
    let mut three = None;

    let (vec_elems, guard_bytes, next_iv, count_ok) = if let Some(n) = p.const_count {
        let ve = n & !(STEP_ELEMS - 1);
        let gb = if full_const_v128_tail { n << 3 } else { ve << 3 };
        let vec_elems = b.const_int(I, u128::from(ve));
        let guard_bytes = b.const_int(I, u128::from(gb));
        let next_iv = if ve == n || full_const_v128_tail {
            p.end
        } else {
            let s = p.first_const.expect("const_count implies const first");
            b.const_int(I, u128::from(s.wrapping_add(ve)))
        };
        (vec_elems, guard_bytes, next_iv, None)
    } else {
        let ordered = b.icmp(
            match p.cmp {
                LoopCmp::SignedLt => ICmpPred::Slt,
                LoopCmp::UnsignedLt => ICmpPred::Ult,
            },
            p.first,
            p.end,
        );
        let count = b.sub(p.end, p.first);
        let min_elems = b.const_int(I, u128::from(STEP_ELEMS));
        let max_excess = b.const_int(I, u128::from(MAX_SAFE_ELEMS - STEP_ELEMS));
        let excess = b.sub(count, min_elems);
        let len_ok = b.icmp(ICmpPred::Ule, excess, max_excess);
        let count_ok = b.binop(Opcode::And, InstFlags::NONE, ordered, len_ok);
        let mask = b.const_int(I, u128::from(!(STEP_ELEMS - 1)));
        let vec_elems = b.binop(Opcode::And, InstFlags::NONE, count, mask);
        let sh = shift_three(&mut b, &mut three);
        let vec_bytes = b.binop(Opcode::Shl, InstFlags::NONE, vec_elems, sh);
        let next_iv = b.add(p.first, vec_elems);
        (vec_elems, vec_bytes, next_iv, Some(count_ok))
    };

    let src_start = start_ptr(
        &mut b,
        p.src_base,
        p.first,
        p.first_const,
        p.src_off,
        &mut three,
    );
    let dst_start = start_ptr(
        &mut b,
        p.dst_base,
        p.first,
        p.first_const,
        p.dst_off,
        &mut three,
    );

    let mem_ok = crate::passes::util::aarch64_ranges_disjoint(
        &mut b, src_start, dst_start, guard_bytes, guard_bytes,
    );
    let ok = match count_ok {
        Some(c) => b.binop(Opcode::And, InstFlags::NONE, c, mem_ok),
        None => mem_ok,
    };

    let c0 = b.const_int(I, 0);
    let c8 = b.const_int(I, u128::from(STEP_ELEMS));
    let c16 = b.const_int(I, 16);
    let c32 = b.const_int(I, 32);
    let c48 = b.const_int(I, 48);
    let c64 = b.const_int(I, 64);
    b.branch(ok, vec_loop, p.header);
    b.set_branch_weight(guard_bb, 16, 1);

    let vec_exit = if let Some(done) = vec_done {
        done
    } else if let Some(tail) = vec_tail {
        tail
    } else if p.const_count.is_some_and(|n| n.is_multiple_of(STEP_ELEMS)) {
        p.exit
    } else {
        p.header
    };

    b.switch_to_block(vec_loop);
    let (sp_phi, sp) = b.phi(TypeId::PTR, &[(guard_bb, src_start)]);
    let (dp_phi, dp) = b.phi(TypeId::PTR, &[(guard_bb, dst_start)]);
    let (rem_phi, rem) = b.phi(I, &[(guard_bb, vec_elems)]);
    let src_align = p.src_align.min(8);
    let dst_align = p.dst_align.min(8);
    let q0 = b.load(sp, V, src_align);
    let s16 = b.ptr_offset(sp, c16);
    let q1 = b.load(s16, V, src_align);
    let s32 = b.ptr_offset(sp, c32);
    let q2 = b.load(s32, V, src_align);
    let s48 = b.ptr_offset(sp, c48);
    let q3 = b.load(s48, V, src_align);
    b.store(dp, q0, dst_align);
    let d16 = b.ptr_offset(dp, c16);
    b.store(d16, q1, dst_align);
    let d32 = b.ptr_offset(dp, c32);
    b.store(d32, q2, dst_align);
    let d48 = b.ptr_offset(dp, c48);
    b.store(d48, q3, dst_align);
    let sp_next = b.ptr_offset(sp, c64);
    let dp_next = b.ptr_offset(dp, c64);
    let rem_next = b.sub(rem, c8);
    b.add_phi_incoming(sp_phi, vec_loop, sp_next);
    b.add_phi_incoming(dp_phi, vec_loop, dp_next);
    b.add_phi_incoming(rem_phi, vec_loop, rem_next);
    let more = b.icmp(ICmpPred::Ne, rem_next, c0);
    b.branch(more, vec_loop, vec_exit);
    b.set_branch_weight(vec_loop, 16, 1);

    if let Some(tail) = vec_tail {
        // Complete `const_rem in 1..=7` with 1..=4 `V128_I64` copies (final overlapping at
        // `end - 16`, safe because `n >= 8` and `mem_ok` proves full `[0, 8*n)` disjointness).
        // Keeping XMM avoids introducing YMM state / `vzeroupper` into XMM-only functions.
        b.switch_to_block(tail);
        let full_pairs = const_rem / 2;
        for k in 0..full_pairs {
            let (s_p, d_p) = if k == 0 {
                (sp_next, dp_next)
            } else {
                let off_v = b.const_int(I, u128::from(k * 16));
                (b.ptr_offset(sp_next, off_v), b.ptr_offset(dp_next, off_v))
            };
            let tk = b.load(s_p, V, src_align);
            b.store(d_p, tk, dst_align);
        }
        if const_rem % 2 != 0 {
            let end_off = (const_rem as i64 - 2) * 8;
            let off_v = b.const_int(I, end_off as u64 as u128);
            let s_end = b.ptr_offset(sp_next, off_v);
            let d_end = b.ptr_offset(dp_next, off_v);
            let t_end = b.load(s_end, V, src_align);
            b.store(d_end, t_end, dst_align);
        }
        b.jump(p.exit);
        for &(phi_id, inc_val) in &p.exit_phis {
            b.add_phi_incoming(phi_id, tail, inc_val);
        }
    } else if let Some(done) = vec_done {
        b.switch_to_block(done);
        let has_tail = b.icmp(ICmpPred::Ne, next_iv, p.end);
        b.branch(has_tail, p.header, p.exit);
        b.add_phi_incoming(p.iv_phi, done, next_iv);
        for &(phi_id, inc_val) in &p.exit_phis {
            b.add_phi_incoming(phi_id, done, inc_val);
        }
    } else if vec_exit == p.header {
        b.add_phi_incoming(p.iv_phi, vec_loop, next_iv);
    } else {
        for &(phi_id, inc_val) in &p.exit_phis {
            b.add_phi_incoming(phi_id, vec_loop, inc_val);
        }
    }
}

pub(super) fn transform_all(
    f: &mut Function,
    graph: &CfgInfo,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> bool {
    let mut plans = Vec::new();
    let mut shifts = Vec::new();
    let mut escaping = None;
    for lp in loops.loops.iter().rev() {
        let tier = tiers.tier(lp.header);
        if lp.children.is_empty()
            && lp.blocks.len() == 1
            && tier == crate::Tier::Hot
            && !f.blocks[lp.header.index()].cold
            && !f.blocks[lp.header.index()].region.is_valid()
            && allow_loop_expansion(cfg.level, tier, 64, 128)
        {
            if let Some(plan) = analyze(f, graph, lp, &mut escaping) {
                plans.push(plan);
            } else if let Some(shift) = backward::analyze(f, graph, lp.header) {
                shifts.push(shift);
            }
        }
    }
    let mut emitted_headers = FxHashSet::default();
    let mut emitted_exits = FxHashSet::default();
    let mut changed = false;
    for plan in plans {
        if emitted_exits.contains(&plan.header) || emitted_headers.contains(&plan.exit) {
            continue;
        }
        emitted_headers.insert(plan.header);
        emitted_exits.insert(plan.exit);
        emit(f, plan, cfg.target.target.arch);
        changed = true;
    }
    for shift in shifts {
        // Forward copies can add an edge to the next header.
        if !emitted_exits.contains(&shift.head) {
            backward::emit(f, shift);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass, diff_check_pipeline};
    use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass, LoopRotatePass};
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    fn test_pipeline(target: TargetSpec) -> OptPipeline {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(FpLoops);
        pipe.add_function_pass(LoopRotatePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe
    }

    fn has_vec_copy(f: &Function) -> bool {
        let mut has_load = false;
        let mut has_store = false;
        for (inst, link) in f.insts.iter().zip(&f.inst_links) {
            if !link.block.is_valid() {
                continue;
            }
            if inst.op == Opcode::Load && f.value_type(inst.result) == Some(V) {
                has_load = true;
            } else if inst.op == Opcode::Store {
                let ops = f.inst_raw_operands(inst);
                if ops.len() >= 2 && f.value_type(ValueId::new(ops[1])) == Some(V) {
                    has_store = true;
                }
            }
        }
        has_load && has_store
    }

    #[test]
    fn guarded_i64_copy_handles_disjoint_overlap_tails_and_rejects_hazards() {
        exercise_guarded_copy(I);
    }

    #[test]
    fn guarded_f64_copy_preserves_nan_payloads_zeros_and_overlapping_tails() {
        exercise_guarded_copy(TypeId::F64);
    }

    fn exercise_guarded_copy(ty: TypeId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for (volatile, extra_store, add_one) in [
            (false, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid =
                mb.declare_function("copy_window", vec![I, I, I, I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            let (src_off, dst_off, start, end) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
            let slot = b.create_slot(96 * 8, 8);
            b.switch_to_block(entry);
            let one = b.const_int(I, 1);
            let three = b.const_int(I, 3);
            let base = b.addr_of_slot(slot);
            let mut ptrs = Vec::with_capacity(96);
            for j in 0u64..96 {
                let off = b.const_int(I, u128::from(j * 8));
                let p = b.ptr_offset(base, off);
                let bits = match (ty, j % 5) {
                    (TypeId::F64, 0) => 0x7ff8_0000_0000_0000 | j,
                    (TypeId::F64, 1) => 0x7ff0_0000_0000_0001 | j,
                    (TypeId::F64, 2) => (-0.0f64).to_bits(),
                    (TypeId::F64, 3) => 0,
                    _ => j * 65537 + 7,
                };
                let val = b.const_int(I, u128::from(bits));
                b.store(p, val, 8);
                ptrs.push(p);
            }
            let step = if ty == I {
                one
            } else {
                b.const_float_bits(ty, 1.0f64.to_bits() as u128)
            };
            b.jump(head);
            b.switch_to_block(head);
            let (phi, iv) = b.phi(I, &[]);
            let next = b.add(iv, one);
            let s_idx = b.add(src_off, iv);
            let s_bytes = b.binop(Opcode::Shl, InstFlags::NONE, s_idx, three);
            let s_ptr = b.ptr_offset(base, s_bytes);
            let loaded = b.load_with_flags(
                s_ptr,
                ty,
                8,
                if volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                },
            );
            let d_idx = b.add(iv, dst_off);
            let d_bytes = b.binop(Opcode::Shl, InstFlags::NONE, d_idx, three);
            let d_ptr = b.ptr_offset(base, d_bytes);
            let stored = if add_one {
                let op = if ty == I { Opcode::Add } else { Opcode::FAdd };
                b.binop(op, InstFlags::NONE, loaded, step)
            } else {
                loaded
            };
            b.store(d_ptr, stored, 8);
            if extra_store {
                b.store(d_ptr, loaded, 8);
            }
            let again = b.icmp(ICmpPred::Slt, next, end);
            b.branch(again, head, exit);
            b.add_phi_incoming(phi, entry, start);
            b.add_phi_incoming(phi, head, next);
            b.switch_to_block(exit);
            let mut acc = b.const_int(I, 0);
            let factor = b.const_int(I, 131);
            for p in ptrs {
                let v = b.load(p, I, 8);
                let m = b.mul(acc, factor);
                acc = b.add(m, v);
            }
            b.ret(&[acc]);
            b.finish();
            let before = mb.finish();
            verify_module(&before).unwrap();
            let init_args = [0, 48, 0, 35].map(InterpValue::i64);
            let after = diff_check_pipeline(
                &before,
                &test_pipeline(target),
                fid,
                &init_args,
                InterpConfig::default(),
            )
            .unwrap();
            let vectorized = has_vec_copy(after.defined_func(fid).unwrap());
            assert_eq!(vectorized, !volatile && !extra_store && !add_one);
            if !vectorized {
                continue;
            }
            for (s, d) in [
                (0, 48),
                (48, 0),
                (0, 32),
                (32, 0),
                (0, 0),
                (0, 1),
                (1, 0),
                (0, 3),
                (3, 0),
                (0, 7),
                (7, 0),
                (0, 15),
            ] {
                for (a, z) in [
                    (0, 32),
                    (0, 35),
                    (0, 8),
                    (0, 9),
                    (0, 7),
                    (0, 1),
                    (3, 21),
                    (5, 5),
                    (8, 2),
                ] {
                    let args = [s, d, a, z].map(InterpValue::i64);
                    diff_check_module(&before, &after, fid, &args, InterpConfig::default())
                        .unwrap();
                }
            }
            for (a, z) in [(-16, 0), (-13, 0), (-5, 0)] {
                let args = [32, 64, a, z].map(InterpValue::i64);
                diff_check_module(&before, &after, fid, &args, InterpConfig::default()).unwrap();
            }
        }
    }

    fn build_const_copy_module(target: TargetSpec, count: u64) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "const_copy",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (src, dst) = (b.param(0), b.param(1));
        let [entry, head, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let end = b.const_int(I, u128::from(count));
        b.jump(head);
        b.switch_to_block(head);
        let (phi, iv) = b.phi(I, &[(entry, zero)]);
        let next = b.add(iv, one);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, iv, three);
        let s_ptr = b.ptr_offset(src, bytes);
        let val = b.load(s_ptr, I, 8);
        let d_ptr = b.ptr_offset(dst, bytes);
        b.store(d_ptr, val, 8);
        let again = b.icmp(ICmpPred::Slt, next, end);
        b.branch(again, head, exit);
        b.add_phi_incoming(phi, head, next);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid)
    }

    #[test]
    fn constant_bound_nested_copy_is_vectorized_idempotent_and_gates_overflow() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("two_buffer_step", vec![], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [entry, outer, step, pre, copy, latch, exit] =
            std::array::from_fn(|_| b.create_block());
        let cur_slot = b.create_slot(64 * 8, 8);
        let next_slot = b.create_slot(64 * 8, 8);
        b.switch_to_block(entry);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let three = b.const_int(I, 3);
        let n = b.const_int(I, 64);
        let rounds = b.const_int(I, 4);
        let cur_base = b.addr_of_slot(cur_slot);
        let next_base = b.addr_of_slot(next_slot);
        for j in 0u64..64 {
            let off = b.const_int(I, u128::from(j * 8));
            let p = b.ptr_offset(cur_base, off);
            let v = b.const_int(I, u128::from(j * 17 + 3));
            b.store(p, v, 8);
        }
        b.jump(outer);
        b.switch_to_block(outer);
        let (t_phi, t) = b.phi(I, &[(entry, zero)]);
        let t_next = b.add(t, one);
        b.jump(step);
        b.switch_to_block(step);
        let (si_phi, si) = b.phi(I, &[(outer, zero)]);
        let si_next = b.add(si, one);
        let s_off = b.binop(Opcode::Shl, InstFlags::NONE, si, three);
        let s_cur = b.ptr_offset(cur_base, s_off);
        let s_val = b.load(s_cur, I, 8);
        let s_upd = b.add(s_val, t_next);
        let s_dst = b.ptr_offset(next_base, s_off);
        b.store(s_dst, s_upd, 8);
        b.add_phi_incoming(si_phi, step, si_next);
        let s_more = b.icmp(ICmpPred::Slt, si_next, n);
        b.branch(s_more, step, pre);
        b.switch_to_block(pre);
        b.jump(copy);
        b.switch_to_block(copy);
        let (ci_phi, ci) = b.phi(I, &[(pre, zero)]);
        let ci_next = b.add(ci, one);
        let c_off = b.binop(Opcode::Shl, InstFlags::NONE, ci, three);
        let c_src = b.ptr_offset(next_base, c_off);
        let c_val = b.load(c_src, I, 8);
        let c_dst = b.ptr_offset(cur_base, c_off);
        b.store(c_dst, c_val, 8);
        b.add_phi_incoming(ci_phi, copy, ci_next);
        let c_more = b.icmp(ICmpPred::Slt, ci_next, n);
        b.branch(c_more, copy, latch);
        b.switch_to_block(latch);
        b.add_phi_incoming(t_phi, latch, t_next);
        let t_more = b.icmp(ICmpPred::Slt, t_next, rounds);
        b.branch(t_more, outer, exit);
        b.switch_to_block(exit);
        let mut acc = zero;
        let factor = b.const_int(I, 31);
        for j in 0u64..64 {
            let off = b.const_int(I, u128::from(j * 8));
            let p = b.ptr_offset(cur_base, off);
            let v = b.load(p, I, 8);
            let m = b.mul(acc, factor);
            acc = b.add(m, v);
        }
        b.ret(&[acc]);
        b.finish();
        let before = mb.finish();
        verify_module(&before).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after_pass = diff_check_pass(
            &before,
            &FpLoops,
            fid,
            &[],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        assert!(has_vec_copy(after_pass.defined_func(fid).unwrap()));

        // Idempotency: running FpLoops again must not re-vectorize the scalar fallback.
        let mut again = after_pass.defined_func(fid).unwrap().clone();
        let mut cache = FunctionAnalysisCache::new();
        let preserved = FpLoops
            .run(&mut again, Some(&after_pass), &cfg, &mut cache)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);

        let after_pipe = diff_check_pipeline(
            &before,
            &test_pipeline(target),
            fid,
            &[],
            InterpConfig::default(),
        )
        .unwrap();
        assert!(has_vec_copy(after_pipe.defined_func(fid).unwrap()));

        // x86-64 `-O3` also vectorizes contiguous 64-byte copies cleanly via SSE2/AVX `V128_I64`.
        let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let (x86_before, x86_id) = build_const_copy_module(x86, 64);
        let x86_after = diff_check_pipeline(
            &x86_before,
            &test_pipeline(x86),
            x86_id,
            &[],
            InterpConfig::default(),
        )
        .unwrap();
        assert!(has_vec_copy(x86_after.defined_func(x86_id).unwrap()));

        // Short count (< 8), overflowing count (> MAX_SAFE_ELEMS), -O2, and wasm32 stay scalar.
        let wasm = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
        for (spec, level, count) in [
            (target, OptLevel::Aggressive, 4),
            (target, OptLevel::Aggressive, MAX_SAFE_ELEMS + 1),
            (target, OptLevel::Default, 64),
            (wasm, OptLevel::Aggressive, 64),
        ] {
            let (mut m, id) = build_const_copy_module(spec, count);
            let run_cfg = OptPipelineConfig::for_level(level, spec);
            let mut c = FunctionAnalysisCache::new();
            let mut f = m.defined_func(id).unwrap().clone();
            let pres = FpLoops.run(&mut f, Some(&m), &run_cfg, &mut c).unwrap();
            assert_eq!(pres, PreservedAnalyses::ALL);
            assert!(!has_vec_copy(&f));
            *m.defined_func_mut(id).unwrap() = f;
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn inverted_eq_mul_scale_exit_phi_and_tail_overlap_boundary() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for count in [27u64, 32u64] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "copy_with_exit_phi",
                vec![I, I, I],
                vec![I],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            let (do_copy, src_off, dst_off) = (b.param(0), b.param(1), b.param(2));
            let [entry, pre, head, exit] = std::array::from_fn(|_| b.create_block());
            let slot = b.create_slot(64 * 8, 8);
            b.switch_to_block(entry);
            let zero = b.const_int(I, 0);
            let one = b.const_int(I, 1);
            let eight = b.const_int(I, 8);
            let end = b.const_int(I, u128::from(count));
            let skip_tag = b.const_int(I, 11);
            let copy_tag = b.const_int(I, 29);
            let base = b.addr_of_slot(slot);
            let mut ptrs = Vec::with_capacity(64);
            for j in 0u64..64 {
                let off = b.const_int(I, u128::from(j * 8));
                let p = b.ptr_offset(base, off);
                let v = b.const_int(I, u128::from(j * 257 + 5));
                b.store(p, v, 8);
                ptrs.push(p);
            }
            let run = b.icmp(ICmpPred::Ne, do_copy, zero);
            b.branch(run, pre, exit);
            b.switch_to_block(pre);
            b.jump(head);
            b.switch_to_block(head);
            let (phi, iv) = b.phi(I, &[(pre, zero)]);
            let next = b.add(iv, one);
            let s_idx = b.add(iv, src_off);
            let s_bytes = b.mul(s_idx, eight);
            let s_ptr = b.ptr_offset(base, s_bytes);
            let val = b.load(s_ptr, I, 8);
            let d_idx = b.add(iv, dst_off);
            let d_bytes = b.mul(d_idx, eight);
            let d_ptr = b.ptr_offset(base, d_bytes);
            b.store(d_ptr, val, 8);
            b.add_phi_incoming(phi, head, next);
            let done = b.icmp(ICmpPred::Eq, next, end);
            b.branch(done, exit, head);
            b.switch_to_block(exit);
            let (_, tag) = b.phi(I, &[(entry, skip_tag), (head, copy_tag)]);
            let mut acc = tag;
            let factor = b.const_int(I, 97);
            for p in ptrs {
                let v = b.load(p, I, 8);
                let m = b.mul(acc, factor);
                acc = b.add(m, v);
            }
            b.ret(&[acc]);
            b.finish();
            let before = mb.finish();
            verify_module(&before).unwrap();
            let init_args = [1, 0, 32].map(InterpValue::i64);
            let after = diff_check_pipeline(
                &before,
                &test_pipeline(target),
                fid,
                &init_args,
                InterpConfig::default(),
            )
            .unwrap();
            assert!(has_vec_copy(after.defined_func(fid).unwrap()));
            for args in [
                [0, 0, 32],
                [1, 0, 32],
                [1, 32, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 0, 24],
            ] {
                let vals = args.map(InterpValue::i64);
                diff_check_module(&before, &after, fid, &vals, InterpConfig::default()).unwrap();
            }
        }
    }
}
