//! Empty jump-trampoline target threading for [`CfgSimplifyPass`](super::cfg_simplify::CfgSimplifyPass).
//!
//! Rewrites `Jump`, `Branch`, and `Switch` terminator targets that point to an
//! empty jump-only block (`Jump(dest)`) directly to `dest` whenever `dest` has
//! no `Phi` nodes and no EH pad. Unlike `collapse_single_pred_merges`, this
//! threads **multi-predecessor** empty trampolines as well (such as `bb7`/`bb8`
//! in `core::f64::classify`), collapsing distinct trampoline `BlockId`s to their
//! shared destination so `fold_trivial_terminators` and diamond branch folders
//! can reduce 3-target switches to a single `is_finite` branch.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use super::cfg_simplify::{
    LazyValUses, ValUses, block_has_eh_pad, determine_threaded_target,
    m_body_trap_free_along_pred, record_val_use, value_dominates_pred_end,
};
use super::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, remove_phi_incoming,
    rename_phi_pred, replace_use_in_inst,
};

/// Returns `true` iff two instructions from the true/false arms of a diamond
/// `Branch(cond, t_bb, f_bb)` are semantically identical (under `val_map`) and
/// safe to fold into a single unconditional execution before the merge.
/// Supports pure ops, non-volatile `Load`/`VecMaskedLoad`/`Store`,
/// `LifetimeStart`/`LifetimeEnd`, and identical direct non-funclet `Call`s
/// (e.g. `match reference { Borrowed(s) => visit(s), Copied(s) => visit(s) }`).
pub(super) fn diamond_arm_inst_matches(
    func: &Function,
    ti_inst: &Inst,
    fi_inst: &Inst,
    val_map: &FxHashMap<ValueId, ValueId>,
) -> bool {
    if ti_inst.op != fi_inst.op
        || ti_inst.flags != fi_inst.flags
        || ti_inst.result.is_valid() != fi_inst.result.is_valid()
    {
        return false;
    }
    if ti_inst.op != Opcode::Call && ti_inst.aux != fi_inst.aux {
        return false;
    }
    if ti_inst.result.is_valid()
        && func.value_type(ti_inst.result) != func.value_type(fi_inst.result)
    {
        return false;
    }
    let op_allowed = match ti_inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::PtrOffset
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Neg
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::ICmp
        | Opcode::FCmp
        | Opcode::Select => true,
        Opcode::Load | Opcode::VecMaskedLoad | Opcode::Store => {
            !ti_inst.flags.contains(InstFlags::VOLATILE)
        }
        Opcode::Call => {
            matches!(
                (
                    func.aux_calls.get(ti_inst.aux as usize),
                    func.aux_calls.get(fi_inst.aux as usize)
                ),
                (Some(tc), Some(fc))
                    if tc == fc
                        && tc.funclet.is_none()
                        && matches!(tc.target, CallTarget::Direct(_))
            )
        }
        _ => false,
    };
    if !op_allowed {
        return false;
    }
    let eq_val = |tr: u32, fr: u32| {
        let tv = ValueId::new(tr);
        let fv = ValueId::new(fr);
        val_map.get(&tv).copied().unwrap_or(tv) == fv
    };
    match ti_inst.op {
        Opcode::ConstInt => {
            const_int_of(func, ti_inst.result) == const_int_of(func, fi_inst.result)
        }
        Opcode::ConstFloat | Opcode::ConstVec => {
            func.aux_consts.get(ti_inst.ops_start as usize)
                == func.aux_consts.get(fi_inst.ops_start as usize)
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => true,
        Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd => {
            func.inst_raw_operands(ti_inst) == func.inst_raw_operands(fi_inst)
        }
        Opcode::Load => {
            let to = func.inst_raw_operands(ti_inst);
            let fo = func.inst_raw_operands(fi_inst);
            to.len() == 2 && fo.len() == 2 && to[1] == fo[1] && eq_val(to[0], fo[0])
        }
        Opcode::Store => {
            let to = func.inst_raw_operands(ti_inst);
            let fo = func.inst_raw_operands(fi_inst);
            to.len() == 3
                && fo.len() == 3
                && to[2] == fo[2]
                && eq_val(to[0], fo[0])
                && eq_val(to[1], fo[1])
        }
        Opcode::VecMaskedLoad => {
            let to = func.inst_raw_operands(ti_inst);
            let fo = func.inst_raw_operands(fi_inst);
            to.len() == 4
                && fo.len() == 4
                && to[3] == fo[3]
                && (0..3).all(|k| eq_val(to[k], fo[k]))
        }
        _ => {
            let to = func.inst_raw_operands(ti_inst);
            let fo = func.inst_raw_operands(fi_inst);
            to.len() == fo.len() && to.iter().zip(fo.iter()).all(|(&tr, &fr)| eq_val(tr, fr))
        }
    }
}

/// Matches sparse in-loop byte `Or`-chains (`(ch == 32 | ch == 10) | (ch == 9 | ch == 13)`)
/// feeding a `Branch` terminator and lowers them to the 2-step range + bit-test guard via
/// [`emit_loop_byte_switch_two_step`].
pub(crate) fn try_lower_loop_byte_or_chain_two_step(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let num_blocks = func.blocks.len();
    if num_blocks < 2 {
        return false;
    }

    // Cheap O(B) pre-scan: collect blocks with a matching sparse byte `Or`-chain
    // before computing CfgInfo / DomTree / LoopForest.
    let mut candidates: Vec<(BlockId, InstId, ValueId, u64, u64, BlockId, BlockId)> = Vec::new();
    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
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
        let target_bb = BlockId::new(ops[1]);
        let default_bb = BlockId::new(ops[2]);
        if target_bb == default_bb {
            continue;
        }
        let Some(meta) = func.value_meta(cond) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM)
            || meta.ty != TypeId::I1
            || (meta.def as usize) >= func.insts.len()
            || func.insts[meta.def as usize].op != Opcode::Or
        {
            continue;
        }
        if let Some((scrut, max_v, bitmask)) = match_sparse_byte_or_chain(func, bb, cond) {
            candidates.push((bb, last, scrut, max_v, bitmask, target_bb, default_bb));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let cfg = CfgInfo::compute(func);
    if !crate::pipeline::cfg_has_rpo_back_edge(&cfg) {
        return false;
    }
    let dom = DomTree::compute(func, &cfg);
    let loops = LoopForest::compute(func, &cfg, &dom);
    if loops.loops.is_empty() {
        return false;
    }
    let loop_blocks: FxHashSet<BlockId> = loops
        .loops
        .iter()
        .flat_map(|lp| lp.blocks.iter().copied())
        .collect();

    let mut changed = false;
    for (bb, last, scrut, max_v, bitmask, target_bb, default_bb) in candidates {
        if !loop_blocks.contains(&bb) {
            continue;
        }
        emit_loop_byte_switch_two_step(
            func, bb, last, scrut, max_v, bitmask, target_bb, default_bb, dirty_bw,
        );
        changed = true;
    }
    changed
}

fn match_sparse_byte_or_chain(
    func: &Function,
    bb: BlockId,
    root: ValueId,
) -> Option<(ValueId, u64, u64)> {
    let mut stack = vec![(root, 0u8)];
    let mut scrut: Option<ValueId> = None;
    let mut vals: Vec<u64> = Vec::with_capacity(8);
    while let Some((v, depth)) = stack.pop() {
        if depth > 6 || vals.len() > 8 {
            return None;
        }
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::I1 {
            return None;
        }
        let def_id = InstId::new(meta.def);
        if def_id.index() >= func.insts.len() || func.inst_links[def_id.index()].block != bb {
            return None;
        }
        let inst = func.insts[def_id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Or if ops.len() >= 2 => {
                stack.push((ValueId::new(ops[0]), depth + 1));
                stack.push((ValueId::new(ops[1]), depth + 1));
            }
            Opcode::ICmp
                if ops.len() >= 2 && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Eq) =>
            {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (x, k) = if let Some((c, _)) = const_int_of(func, b) {
                    (a, c)
                } else if let Some((c, _)) = const_int_of(func, a) {
                    (b, c)
                } else {
                    return None;
                };
                if func.value_type(x) != Some(TypeId::I8) {
                    return None;
                }
                match scrut {
                    None => scrut = Some(x),
                    Some(prev) if prev == x => {}
                    Some(_) => return None,
                }
                vals.push((k & 0xff) as u64);
            }
            _ => return None,
        }
    }
    let scrut = scrut?;
    vals.sort_unstable();
    vals.dedup();
    if !(3..=8).contains(&vals.len()) {
        return None;
    }
    let max_v = *vals.last()?;
    if max_v >= 64 {
        return None;
    }
    let mut bitmask = 0u64;
    for &v in &vals {
        bitmask |= 1u64 << v;
    }
    let full_mask = u64::MAX >> (63 - max_v);
    if bitmask == full_mask {
        return None;
    }
    Some((scrut, max_v, bitmask))
}

/// Lowers a sparse in-loop byte switch (`bits == 8`, `0 <= max_v < 64`, `vals.len() <= 8`,
/// e.g. `serde_json` whitespace `b' ' | b'\n' | b'\t' | b'\r'`) to a 2-step range + bit-test:
///
/// ```text
/// bb:
///   in_rng = icmp.ule scrut, max_v
///   br in_rng, test_bb, default_bb     // `cmp w, #0x20; b.hi default_bb`
/// test_bb:
///   shr = lshr bitmask, zext(scrut)    // `lsr x, mask, x`
///   bit = and shr, 1
///   is_set = icmp.ne bit, 0
///   br is_set, target_bb, default_bb   // `tbz w, #0, default_bb`
/// ```
///
/// Compared to a branchless `Select + LShr + And + Ccmp` test, this short-circuits
/// all `scrut > max_v` bytes in 2 instructions instead of 5 and avoids `and #1` on
/// matching bytes (4 instructions instead of 5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_loop_byte_switch_two_step(
    func: &mut Function,
    bb: BlockId,
    last: InstId,
    scrut: ValueId,
    max_v: u64,
    bitmask: u64,
    target_bb: BlockId,
    default_bb: BlockId,
    dirty_bw: &mut FxHashSet<BlockId>,
) {
    let k_max = insert_const_int_before(func, last, TypeId::I8, u128::from(max_v));
    let in_rng_est = func.insts.len() as u32;
    let in_rng = func.alloc_value(in_rng_est, TypeId::I1, ValueFlags::NONE);
    let (c_os, c_ol) = func.push_operands(&[scrut.raw(), k_max.raw()]);
    let in_rng_iid = func.insert_inst_before(
        last,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: in_rng,
            ops_start: c_os,
            ops_len: c_ol,
            aux: ICmpPred::Ule as u16,
        },
    );
    func.values[in_rng.index()].def = in_rng_iid.raw();

    let test_bb = func.create_block();
    func.blocks[test_bb.index()].region = func.blocks[bb.index()].region;
    func.blocks[test_bb.index()].cold = func.blocks[bb.index()].cold;

    // Rewrite `bb`'s `Switch` into `Branch(in_rng, test_bb, default_bb)`.
    let (b1_os, b1_ol) = func.push_operands(&[in_rng.raw(), test_bb.raw(), default_bb.raw()]);
    let term_slot = &mut func.insts[last.index()];
    term_slot.op = Opcode::Branch;
    term_slot.flags = InstFlags::NONE;
    term_slot.result = ValueId::INVALID;
    term_slot.ops_start = b1_os;
    term_slot.ops_len = b1_ol;
    term_slot.aux = 0;

    // Populate `test_bb`: zext, lshr, and 1, icmp ne 0, br.
    let x64_est = func.insts.len() as u32;
    let x64 = func.alloc_value(x64_est, TypeId::I64, ValueFlags::NONE);
    let (z_os, z_ol) = func.push_operands(&[scrut.raw()]);
    let x64_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::ZExt,
            flags: InstFlags::NONE,
            result: x64,
            ops_start: z_os,
            ops_len: z_ol,
            aux: 0,
        },
    );
    func.values[x64.index()].def = x64_iid.raw();

    let append_c64 = |f: &mut Function, bits: u64| -> ValueId {
        let cidx = f.aux_consts.len() as u32;
        f.aux_consts.push(wz_ir::ConstData::Int(u128::from(bits)));
        let est = f.insts.len() as u32;
        let v = f.alloc_value(est, TypeId::I64, ValueFlags::CONST);
        let iid = f.append_inst(
            test_bb,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                result: v,
                ops_start: cidx,
                ops_len: 0,
                aux: 0,
            },
        );
        f.values[v.index()].def = iid.raw();
        v
    };
    let k_mask = append_c64(func, bitmask);
    let k_one = append_c64(func, 1);
    let k_zero = append_c64(func, 0);

    let shr_est = func.insts.len() as u32;
    let shr = func.alloc_value(shr_est, TypeId::I64, ValueFlags::NONE);
    let (s_os, s_ol) = func.push_operands(&[k_mask.raw(), x64.raw()]);
    let shr_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::LShr,
            flags: InstFlags::NONE,
            result: shr,
            ops_start: s_os,
            ops_len: s_ol,
            aux: 0,
        },
    );
    func.values[shr.index()].def = shr_iid.raw();

    let bit_est = func.insts.len() as u32;
    let bit = func.alloc_value(bit_est, TypeId::I64, ValueFlags::NONE);
    let (a_os, a_ol) = func.push_operands(&[shr.raw(), k_one.raw()]);
    let bit_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::And,
            flags: InstFlags::NONE,
            result: bit,
            ops_start: a_os,
            ops_len: a_ol,
            aux: 0,
        },
    );
    func.values[bit.index()].def = bit_iid.raw();

    let set_est = func.insts.len() as u32;
    let is_set = func.alloc_value(set_est, TypeId::I1, ValueFlags::NONE);
    let (n_os, n_ol) = func.push_operands(&[bit.raw(), k_zero.raw()]);
    let set_iid = func.append_inst(
        test_bb,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: is_set,
            ops_start: n_os,
            ops_len: n_ol,
            aux: ICmpPred::Ne as u16,
        },
    );
    func.values[is_set.index()].def = set_iid.raw();

    let (b2_os, b2_ol) = func.push_operands(&[is_set.raw(), target_bb.raw(), default_bb.raw()]);
    func.append_inst(
        test_bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: b2_os,
            ops_len: b2_ol,
            aux: 0,
        },
    );

    // Update Phis in `target_bb` (`bb -> test_bb`) and `default_bb` (add `test_bb` alongside `bb`).
    rename_phi_pred(func, target_bb, bb, test_bb);
    let mut cur = func.blocks[default_bb.index()].first_inst;
    while cur.is_valid() {
        if func.insts[cur.index()].op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&func.insts[cur.index()]).to_vec();
        let mut extra = None;
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == bb {
                extra = Some(ops[i + 1]);
                break;
            }
            i += 2;
        }
        if let Some(val_raw) = extra {
            let mut new_ops = ops;
            new_ops.push(test_bb.raw());
            new_ops.push(val_raw);
            let (os, ol) = func.push_operands(&new_ops);
            func.insts[cur.index()].ops_start = os;
            func.insts[cur.index()].ops_len = ol;
        }
        cur = func.inst_links[cur.index()].next;
    }

    dirty_bw.insert(bb);
}

fn ensure_pred_count<'a>(pc: &'a mut Option<Vec<u32>>, f: &Function) -> &'a [u32] {
    pc.get_or_insert_with(|| {
        let n = f.blocks.len();
        let mut counts = vec![0u32; n];
        for bi in 0..n {
            let last = f.blocks[bi].last_inst;
            if last.is_valid() {
                let term = f.insts[last.index()];
                for succ in f.terminator_succs(&term) {
                    if succ.index() < n {
                        counts[succ.index()] = counts[succ.index()].saturating_add(1);
                    }
                }
            }
        }
        counts
    })
}

/// Threads `Jump`, `Branch`, and `Switch` targets past pure empty jump-only
/// blocks whose final destination has no `Phi` instructions or EH pads.
pub(crate) fn thread_empty_jump_targets(
    func: &mut Function,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    let n = func.blocks.len();
    if n < 3 {
        return false;
    }

    // Zero-allocation fast pre-scan: skip immediately when no non-entry block is a
    // single-instruction `Jump(dst)` trampoline.
    let mut first_empty = None;
    for bi in 1..n {
        let blk = &func.blocks[bi];
        if blk.first_inst.is_valid() && blk.first_inst == blk.last_inst {
            let inst = &func.insts[blk.first_inst.index()];
            if inst.op == Opcode::Jump
                && let Some(&raw_dst) = func.inst_raw_operands(inst).first()
            {
                let dst = BlockId::new(raw_dst);
                if dst.index() < n && dst.index() != bi {
                    first_empty = Some((bi, dst));
                    break;
                }
            }
        }
    }
    let Some((first_bi, first_dst)) = first_empty else {
        return false;
    };

    // Identify all single-instruction `Jump(dst)` blocks (excluding entry block 0).
    let mut direct_jump: Vec<Option<BlockId>> = vec![None; n];
    direct_jump[first_bi] = Some(first_dst);
    for (bi, target) in direct_jump.iter_mut().enumerate().skip(first_bi + 1) {
        let blk = &func.blocks[bi];
        if blk.first_inst.is_valid() && blk.first_inst == blk.last_inst {
            let inst = &func.insts[blk.first_inst.index()];
            if inst.op == Opcode::Jump
                && let Some(&raw_dst) = func.inst_raw_operands(inst).first()
            {
                let dst = BlockId::new(raw_dst);
                if dst.index() < n && dst.index() != bi {
                    *target = Some(dst);
                }
            }
        }
    }

    let block_has_phi_or_eh = |f: &Function, b: BlockId| -> bool {
        let first = f.blocks[b.index()].first_inst;
        first.is_valid() && {
            let op = f.insts[first.index()].op;
            op == Opcode::Phi || op.is_eh_pad() || op == Opcode::CatchSwitch
        }
    };

    let resolve = |f: &Function, start: BlockId| -> BlockId {
        let mut cur = start;
        let mut best = start;
        for _ in 0..8 {
            let Some(next) = direct_jump.get(cur.index()).copied().flatten() else {
                break;
            };
            if next == start || next == cur {
                break;
            }
            cur = next;
            if !block_has_phi_or_eh(f, cur) {
                best = cur;
            } else {
                break;
            }
        }
        best
    };

    let mut pred_count: Option<Vec<u32>> = None;

    let branch_or_switch_has_succ = |f: &Function, blk: BlockId, target: BlockId| -> bool {
        let last = f.blocks[blk.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = f.insts[last.index()];
        matches!(term.op, Opcode::Branch | Opcode::Switch)
            && f.terminator_succs(&term).into_iter().any(|s| s == target)
    };

    let mut changed = false;
    for bi in 0..n {
        let bb = BlockId::from_usize(bi);
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Branch => {
                let raw = func.inst_raw_operands(&term);
                if raw.len() >= 3 {
                    let cond_raw = raw[0];
                    let old_t = BlockId::new(raw[1]);
                    let old_f = BlockId::new(raw[2]);
                    let has_t = direct_jump.get(old_t.index()).copied().flatten().is_some();
                    let has_f = direct_jump.get(old_f.index()).copied().flatten().is_some();
                    if !has_t && !has_f {
                        continue;
                    }
                    let cand_t = if has_t { resolve(func, old_t) } else { old_t };
                    let cand_f = if has_f { resolve(func, old_f) } else { old_f };
                    if cand_t == old_t && cand_f == old_f {
                        continue;
                    }
                    let collapse_same = cand_t == cand_f;
                    // Preserve dedicated single-predecessor loop-exit blocks and if-else
                    // diamonds (whose sibling ends in `Jump`, needed by `try_if_convert_diamond`):
                    // only thread a `Branch` arm past an empty trampoline when it collapses both
                    // arms to the same destination, shares a multi-pred trampoline, or joins a
                    // target already reached by a sibling `Branch`/`Switch` test.
                    let new_t = if cand_t != old_t
                        && (collapse_same
                            || ensure_pred_count(&mut pred_count, func)[old_t.index()] >= 2
                            || branch_or_switch_has_succ(func, old_f, cand_t))
                    {
                        cand_t
                    } else {
                        old_t
                    };
                    let new_f = if cand_f != old_f
                        && (collapse_same
                            || ensure_pred_count(&mut pred_count, func)[old_f.index()] >= 2
                            || branch_or_switch_has_succ(func, old_t, cand_f))
                    {
                        cand_f
                    } else {
                        old_f
                    };
                    if new_t != old_t || new_f != old_f {
                        let (os, ol) = func.push_operands(&[cond_raw, new_t.raw(), new_f.raw()]);
                        func.insts[last.index()].ops_start = os;
                        func.insts[last.index()].ops_len = ol;
                        if new_t == new_f {
                            dirty_bw.insert(bb);
                        }
                        changed = true;
                    }
                }
            }
            Opcode::Switch => {
                let raw = func.inst_raw_operands(&term);
                let aux = term.aux as usize;
                if raw.len() >= 2 && aux < func.aux_switches.len() {
                    let scrut_raw = raw[0];
                    let old_def = BlockId::new(raw[1]);
                    let new_def = resolve(func, old_def);
                    let any_case = func.aux_switches[aux]
                        .cases
                        .iter()
                        .any(|&(_, tgt)| resolve(func, tgt) != tgt);
                    if new_def != old_def || any_case {
                        if any_case {
                            let len = func.aux_switches[aux].cases.len();
                            for ci in 0..len {
                                let tgt = func.aux_switches[aux].cases[ci].1;
                                let nt = resolve(func, tgt);
                                if nt != tgt {
                                    func.aux_switches[aux].cases[ci].1 = nt;
                                }
                            }
                        }
                        if new_def != old_def {
                            let (os, ol) = func.push_operands(&[scrut_raw, new_def.raw()]);
                            func.insts[last.index()].ops_start = os;
                            func.insts[last.index()].ops_len = ol;
                        }
                        dirty_bw.insert(bb);
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

/// Checks whether `arm_bb` (either sole-pred `[m]` or shared with other predecessors and
/// existing `Phi`s, e.g. a shared `return Err(e)` block in Rust `?` chains) can safely
/// receive `arm_edges` when `m` is fully jump-threaded and orphaned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn arm_phis_threadable(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    m: BlockId,
    arm_bb: BlockId,
    arm_edges: &[BlockId],
    m_phi_map: &FxHashMap<ValueId, Vec<(BlockId, ValueId)>>,
    val_dominates_pred_end: impl Fn(&Function, &DomTree, ValueId, BlockId) -> bool,
) -> bool {
    let arm_preds = cfg.preds(arm_bb);
    let sole = arm_preds == [m];
    if !sole
        && arm_edges
            .iter()
            .any(|&p| p == arm_bb || arm_preds.contains(&p))
    {
        return false;
    }
    for iid in func.block_insts(arm_bb) {
        let inst = &func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let mut val_from_m: Option<ValueId> = None;
        func.for_each_phi_incoming(inst, |inc_bb, inc_v| {
            if inc_bb == m {
                val_from_m = Some(inc_v);
            }
        });
        let Some(v_m) = val_from_m else {
            return false;
        };
        if let Some(incs) = m_phi_map.get(&v_m) {
            for &p in arm_edges {
                if !incs.iter().any(|&(b, _)| b == p) {
                    return false;
                }
            }
        } else {
            let def_in_m = func.value_meta(v_m).is_some_and(|meta| {
                !meta.flags.contains(ValueFlags::IS_PARAM)
                    && func
                        .inst_links
                        .get(meta.def as usize)
                        .is_some_and(|l| l.block == m)
            });
            if def_in_m {
                return false;
            }
            for &p in arm_edges {
                if !val_dominates_pred_end(func, dom, v_m, p) {
                    return false;
                }
            }
        }
    }
    true
}

/// Expands every existing `Phi` in `arm_bb` by replacing its `(m, v_m)` incoming with
/// `(p, resolved_v)` for each threaded predecessor `p` in `arm_edges`.
pub(crate) fn expand_arm_phis_for_threaded_edges(
    func: &mut Function,
    m: BlockId,
    arm_bb: BlockId,
    arm_edges: &[BlockId],
    m_phi_map: &FxHashMap<ValueId, Vec<(BlockId, ValueId)>>,
    out_uses: &mut Vec<(ValueId, BlockId, InstId)>,
) {
    let phi_iids: Vec<InstId> = func
        .block_insts(arm_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in phi_iids {
        let inst = func.insts[phi_iid.index()];
        let old_ops = func.inst_raw_operands(&inst).to_vec();
        let mut new_words = Vec::with_capacity(old_ops.len() + arm_edges.len() * 2);
        let mut i = 0;
        while i + 1 < old_ops.len() {
            let inc_bb = BlockId::new(old_ops[i]);
            let inc_v = ValueId::new(old_ops[i + 1]);
            if inc_bb == m {
                for &p in arm_edges {
                    let resolved = if let Some(incs) = m_phi_map.get(&inc_v) {
                        incs.iter().find(|&&(b, _)| b == p).expect("validated pred").1
                    } else {
                        inc_v
                    };
                    new_words.push(p.raw());
                    new_words.push(resolved.raw());
                    out_uses.push((resolved, arm_bb, phi_iid));
                }
            } else {
                new_words.push(inc_bb.raw());
                new_words.push(inc_v.raw());
            }
            i += 2;
        }
        let (ops_start, ops_len) = func.push_operands(&new_words);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }
}

/// Folds a block `b` that holds only `Phi`s and a `Jump(s)` into its successor's `Phi`s, sending
/// every predecessor of `b` straight to `s`. Nested `match` lowering leaves such chains behind,
/// and they hide the constants that the phi-merge threading below needs to see on each edge.
pub(super) fn fold_forwarding_phi_blocks(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut candidates: Vec<(BlockId, BlockId)> = Vec::new();
    for bi in 1..num_blocks {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() || func.insts[last.index()].op != Opcode::Jump {
            continue;
        }
        let first = func.blocks[bi].first_inst;
        if first == last {
            continue;
        }
        let b = BlockId::from_usize(bi);
        let s = BlockId::new(func.inst_raw_operands(&func.insts[last.index()])[0]);
        if s == b || s.index() == 0 || s.index() >= num_blocks {
            continue;
        }
        let s_first = func.blocks[s.index()].first_inst;
        if s_first.is_invalid() || func.insts[s_first.index()].op != Opcode::Phi {
            continue;
        }
        let only_phis = func
            .block_insts(b)
            .all(|iid| iid == last || func.insts[iid.index()].op == Opcode::Phi);
        if only_phis {
            candidates.push((b, s));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let val_uses = shared_val_uses.get_or_build(func);
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for (b, s) in candidates {
        if !cfg.is_reachable(b) || touched[b.index()] || touched[s.index()] {
            continue;
        }
        let b_preds = cfg.preds(b);
        let s_preds = cfg.preds(s);
        if b_preds.len() < 2
            || b_preds.len() + s_preds.len() > 64
            || s_preds.iter().any(|&p| dom.dominates(s, p))
            || b_preds.iter().any(|&p| {
                !cfg.is_reachable(p)
                    || touched[p.index()]
                    || dom.dominates(b, p)
                    || s_preds.contains(&p)
                    || !has_single_plain_edge(func, p, b)
            })
        {
            continue;
        }
        let b_phis: Vec<InstId> = func
            .block_insts(b)
            .filter(|iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        let s_phis: Vec<InstId> = func
            .block_insts(s)
            .take_while(|iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        let mut incoming: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
        let mut is_foldable = true;
        for &iid in &b_phis {
            let inst = func.insts[iid.index()];
            let mut incs = Vec::with_capacity(b_preds.len());
            func.for_each_phi_incoming(&inst, |p, v| incs.push((p, v)));
            let used_only_by_successor_phis = val_uses
                .get(inst.result.index())
                .is_none_or(|uses| uses.iter().all(|&(_, user)| s_phis.contains(&user)));
            is_foldable &= used_only_by_successor_phis
                && incs.len() == b_preds.len()
                && b_preds.iter().all(|p| incs.iter().any(|(from, _)| from == p));
            incoming.insert(inst.result, incs);
        }
        for &iid in &s_phis {
            let inst = func.insts[iid.index()];
            let mut from_b = 0usize;
            func.for_each_phi_incoming(&inst, |p, v| {
                if p == b {
                    from_b += 1;
                } else if incoming.contains_key(&v) {
                    is_foldable = false;
                }
            });
            is_foldable &= from_b == 1;
        }
        if !is_foldable {
            continue;
        }

        for &iid in &s_phis {
            let inst = func.insts[iid.index()];
            let mut words: Vec<u32> = Vec::new();
            func.for_each_phi_incoming(&inst, |p, v| {
                if p != b {
                    words.extend([p.raw(), v.raw()]);
                } else if let Some(incs) = incoming.get(&v) {
                    words.extend(incs.iter().flat_map(|&(from, value)| [from.raw(), value.raw()]));
                } else {
                    words.extend(b_preds.iter().flat_map(|from| [from.raw(), v.raw()]));
                }
            });
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[iid.index()].ops_start = ops_start;
            func.insts[iid.index()].ops_len = ops_len;
        }
        for &p in b_preds {
            let term = func.insts[func.blocks[p.index()].last_inst.index()];
            let start = term.ops_start as usize;
            let targets = if term.op == Opcode::Jump { 0..1 } else { 1..3 };
            for slot in targets {
                if func.operand_pool[start + slot] == b.raw() {
                    func.operand_pool[start + slot] = s.raw();
                }
            }
            touched[p.index()] = true;
        }
        touched[b.index()] = true;
        touched[s.index()] = true;
        changed = true;
    }
    changed
}

fn has_single_plain_edge(func: &Function, from: BlockId, to: BlockId) -> bool {
    let last = func.blocks[from.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    let ops = func.inst_raw_operands(&term);
    match term.op {
        Opcode::Jump => ops.first() == Some(&to.raw()),
        Opcode::Branch => ops.len() >= 3 && (ops[1] == to.raw()) != (ops[2] == to.raw()),
        _ => false,
    }
}

/// Partial Phi-merge jump-threading: when a pure Phi-merge `Branch(cond, t_bb, f_bb)` block `m`
/// has BOTH constant-resolving predecessors (e.g. hot `Ok(Some)`/`Ok(None)` arms of
/// `has_next_key`) AND remaining dynamic predecessors (e.g. cold outlined `sret` error helpers),
/// threads ONLY the constant-resolving predecessors directly into `t_bb`/`f_bb` while leaving `m`
/// alive for the dynamic predecessors and preserving 100% exact SSA dominance.
pub(super) fn thread_partial_phi_merge_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut candidate_merges: Vec<BlockId> = Vec::new();
    for mi in 1..num_blocks {
        let first = func.blocks[mi].first_inst;
        if first.is_invalid() || func.insts[first.index()].op != Opcode::Phi {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        if m_last.is_invalid() {
            continue;
        }
        let m_term = func.insts[m_last.index()];
        if m_term.op != Opcode::Branch {
            continue;
        }
        let m_ops = func.inst_raw_operands(&m_term);
        if m_ops.len() < 3 {
            continue;
        }
        let m = BlockId::from_usize(mi);
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);
        if t_bb == f_bb
            || t_bb == m
            || f_bb == m
            || t_bb == BlockId::new(0)
            || f_bb == BlockId::new(0)
            || t_bb.index() >= num_blocks
            || f_bb.index() >= num_blocks
        {
            continue;
        }
        let mut pure_ok = true;
        let mut cur = first;
        while cur.is_valid() && cur != m_last {
            let op = func.insts[cur.index()].op;
            if op.is_eh_pad()
                || !matches!(
                    op,
                    Opcode::Phi
                        | Opcode::ICmp
                        | Opcode::Trunc
                        | Opcode::ZExt
                        | Opcode::SExt
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Not
                        | Opcode::LShr
                        | Opcode::Bitcast
                        | Opcode::PtrToInt
                        | Opcode::IntToPtr
                        | Opcode::Select
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                        | Opcode::AddrOfSlot
                        | Opcode::AddrOfGlobal
                        | Opcode::PtrOffset
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                )
            {
                pure_ok = false;
                break;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if pure_ok {
            candidate_merges.push(m);
        }
    }
    if candidate_merges.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for &m in &candidate_merges {
        let mi = m.index();
        if !cfg.is_reachable(m) || touched[mi] {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() < 2
            || preds.len() > 64
            || preds.contains(&m)
            || preds.iter().any(|&p| touched[p.index()])
        {
            continue;
        }
        let m_last = func.blocks[mi].last_inst;
        let m_term = func.insts[m_last.index()];
        let m_ops = func.inst_raw_operands(&m_term);
        let cond = ValueId::new(m_ops[0]);
        let t_bb = BlockId::new(m_ops[1]);
        let f_bb = BlockId::new(m_ops[2]);
        if touched[t_bb.index()]
            || touched[f_bb.index()]
            || block_has_eh_pad(func, t_bb)
            || block_has_eh_pad(func, f_bb)
        {
            continue;
        }
        #[derive(Copy, Clone)]
        enum EdgeKind {
            Jump,
            BrTrue,
            BrFalse,
        }
        let mut t_edges: Vec<(BlockId, EdgeKind)> = Vec::new();
        let mut f_edges: Vec<(BlockId, EdgeKind)> = Vec::new();
        let mut rem_preds: Vec<BlockId> = Vec::new();
        for &pred in preds {
            if !cfg.is_reachable(pred) {
                rem_preds.push(pred);
                continue;
            }
            let p_last = func.blocks[pred.index()].last_inst;
            if p_last.is_invalid() {
                rem_preds.push(pred);
                continue;
            }
            let p_term = func.insts[p_last.index()];
            let p_ops = func.inst_raw_operands(&p_term);
            let kind = match p_term.op {
                Opcode::Jump if p_ops.first() == Some(&m.raw()) => Some(EdgeKind::Jump),
                Opcode::Branch if p_ops.len() >= 3 => {
                    let pt = BlockId::new(p_ops[1]);
                    let pf = BlockId::new(p_ops[2]);
                    if pt == m && pf != m {
                        Some(EdgeKind::BrTrue)
                    } else if pf == m && pt != m {
                        Some(EdgeKind::BrFalse)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(k) = kind
                && m_body_trap_free_along_pred(func, m, pred)
                && let Some(tgt) = determine_threaded_target(func, m, cond, t_bb, f_bb, pred, &p_term)
            {
                if tgt == t_bb && !cfg.preds(t_bb).contains(&pred) {
                    t_edges.push((pred, k));
                    continue;
                } else if tgt == f_bb && !cfg.preds(f_bb).contains(&pred) {
                    f_edges.push((pred, k));
                    continue;
                }
            }
            rem_preds.push(pred);
        }
        if t_edges.is_empty() && f_edges.is_empty() {
            continue;
        }
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        if preds.iter().any(|&p| dom.dominates(m, p)) {
            continue;
        }

        let t_sole = cfg.preds(t_bb) == [m];
        let f_sole = cfg.preds(f_bb) == [m];
        let m_insts: Vec<InstId> = func.block_insts(m).collect();

        struct PartialPhi {
            orig: ValueId,
            ty: TypeId,
            t_incomings: Vec<(BlockId, ValueId)>,
            f_incomings: Vec<(BlockId, ValueId)>,
            used_in_t: bool,
            used_in_f: bool,
        }
        let mut raw_phis: Vec<(ValueId, TypeId, FxHashMap<BlockId, ValueId>)> = Vec::new();
        let mut non_phi_defs: Vec<ValueId> = Vec::new();
        let mut defs_ok = true;
        for &iid in &m_insts[..m_insts.len() - 1] {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if inst.op == Opcode::Phi {
                let Some(ty) = func.value_type(inst.result) else {
                    defs_ok = false;
                    break;
                };
                let mut inc_map: FxHashMap<BlockId, ValueId> = FxHashMap::default();
                func.for_each_phi_incoming(&inst, |p, v| {
                    inc_map.entry(p).or_insert(v);
                });
                raw_phis.push((inst.result, ty, inc_map));
            } else {
                non_phi_defs.push(inst.result);
            }
        }
        if !defs_ok {
            continue;
        }
        // Filter out individual predecessors whose Phi incoming is Invoke-defined or fails
        // dominance (moving them back to `rem_preds`) so remaining hot constant edges still thread.
        let pred_phis_ok = |p: BlockId| -> bool {
            raw_phis.iter().all(|(_, _, inc_map)| {
                let Some(&v) = inc_map.get(&p) else {
                    return false;
                };
                let def_in_m = func.value_meta(v).is_some_and(|meta| {
                    !meta.flags.contains(ValueFlags::IS_PARAM)
                        && func
                            .inst_links
                            .get(meta.def as usize)
                            .is_some_and(|l| l.block == m)
                });
                !def_in_m && value_dominates_pred_end(func, dom, v, p)
            })
        };
        t_edges.retain(|&(p, _)| {
            if pred_phis_ok(p) {
                true
            } else {
                rem_preds.push(p);
                false
            }
        });
        f_edges.retain(|&(p, _)| {
            if pred_phis_ok(p) {
                true
            } else {
                rem_preds.push(p);
                false
            }
        });
        if rem_preds.is_empty() || (t_edges.is_empty() && f_edges.is_empty()) {
            continue;
        }
        let mut phi_list: Vec<PartialPhi> = raw_phis
            .into_iter()
            .map(|(orig, ty, inc_map)| PartialPhi {
                orig,
                ty,
                t_incomings: t_edges.iter().map(|&(p, _)| (p, inc_map[&p])).collect(),
                f_incomings: f_edges.iter().map(|&(p, _)| (p, inc_map[&p])).collect(),
                used_in_t: false,
                used_in_f: false,
            })
            .collect();

        let t_edge_bbs: Vec<BlockId> = t_edges.iter().map(|&(p, _)| p).collect();
        let f_edge_bbs: Vec<BlockId> = f_edges.iter().map(|&(p, _)| p).collect();
        let t_phi_map: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = phi_list
            .iter()
            .map(|tp| (tp.orig, tp.t_incomings.clone()))
            .collect();
        let f_phi_map: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = phi_list
            .iter()
            .map(|tp| (tp.orig, tp.f_incomings.clone()))
            .collect();
        if (!t_edge_bbs.is_empty()
            && !arm_phis_threadable(
                func, cfg, dom, m, t_bb, &t_edge_bbs, &t_phi_map, value_dominates_pred_end,
            ))
            || (!f_edge_bbs.is_empty()
                && !arm_phis_threadable(
                    func, cfg, dom, m, f_bb, &f_edge_bbs, &f_phi_map, value_dominates_pred_end,
                ))
        {
            continue;
        }

        let val_uses = shared_val_uses.get_or_build(func);
        let mut all_uses_ok = true;
        'check_nonphi: for &v in &non_phi_defs {
            if let Some(uses) = val_uses.get(v.index()) {
                for &(ubb, iid) in uses {
                    if ubb == m || !cfg.is_reachable(ubb) || func.inst_links[iid.index()].block != ubb {
                        continue;
                    }
                    all_uses_ok = false;
                    break 'check_nonphi;
                }
            }
        }
        if all_uses_ok {
            'check_phi: for tp in &mut phi_list {
                let v = tp.orig;
                let Some(uses) = val_uses.get(v.index()) else {
                    continue;
                };
                for &(ubb, iid) in uses {
                    if ubb == m || !cfg.is_reachable(ubb) || func.inst_links[iid.index()].block != ubb {
                        continue;
                    }
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::Phi {
                        func.for_each_phi_incoming(&inst, |inc_bb, inc_v| {
                            if !all_uses_ok || inc_v != v {
                                return;
                            }
                            if (ubb == t_bb || ubb == f_bb) && inc_bb == m {
                                // Handled by appending threaded incoming edges to `arm_bb` Phis.
                            } else if t_sole && dom.dominates(t_bb, inc_bb) {
                                tp.used_in_t = true;
                            } else if f_sole && dom.dominates(f_bb, inc_bb) {
                                tp.used_in_f = true;
                            } else {
                                all_uses_ok = false;
                            }
                        });
                    } else if t_sole && dom.dominates(t_bb, ubb) {
                        tp.used_in_t = true;
                    } else if f_sole && dom.dominates(f_bb, ubb) {
                        tp.used_in_f = true;
                    } else {
                        all_uses_ok = false;
                    }
                    if !all_uses_ok {
                        break 'check_phi;
                    }
                }
            }
        }
        if !all_uses_ok {
            continue;
        }

        // Append threaded edges to existing Phis in `t_bb` / `f_bb` while keeping `m`.
        let append_arm_phis = |func: &mut Function,
                               val_uses: &mut ValUses,
                               arm_bb: BlockId,
                               edge_bbs: &[BlockId],
                               phi_map: &FxHashMap<ValueId, Vec<(BlockId, ValueId)>>| {
            if edge_bbs.is_empty() {
                return;
            }
            let phis: Vec<InstId> = func
                .block_insts(arm_bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for pid in phis {
                let pinst = func.insts[pid.index()];
                let mut cur_words: Vec<u32> = Vec::with_capacity((pinst.ops_len as usize) + edge_bbs.len() * 2);
                let mut val_from_m = None;
                func.for_each_phi_incoming(&pinst, |inc_bb, inc_v| {
                    cur_words.push(inc_bb.raw());
                    cur_words.push(inc_v.raw());
                    if inc_bb == m && val_from_m.is_none() {
                        val_from_m = Some(inc_v);
                    }
                });
                let Some(vm) = val_from_m else { continue };
                if let Some(m_incs) = phi_map.get(&vm) {
                    for &(ep, ev) in m_incs {
                        cur_words.push(ep.raw());
                        cur_words.push(ev.raw());
                        record_val_use(val_uses, ev, arm_bb, pid);
                    }
                } else {
                    for &ep in edge_bbs {
                        cur_words.push(ep.raw());
                        cur_words.push(vm.raw());
                        record_val_use(val_uses, vm, arm_bb, pid);
                    }
                }
                let (os, ol) = func.push_operands(&cur_words);
                func.insts[pid.index()].ops_start = os;
                func.insts[pid.index()].ops_len = ol;
            }
        };
        append_arm_phis(func, val_uses, t_bb, &t_edge_bbs, &t_phi_map);
        append_arm_phis(func, val_uses, f_bb, &f_edge_bbs, &f_phi_map);

        // Insert fresh Phis at the top of `t_bb` / `f_bb` for any `m`-Phi used under a threaded sole arm.
        let mut new_arm_phis: FxHashSet<InstId> = FxHashSet::default();
        let insert_partial_phi = |func: &mut Function,
                                  val_uses: &mut ValUses,
                                  arm_bb: BlockId,
                                  orig: ValueId,
                                  ty: TypeId,
                                  incomings: &[(BlockId, ValueId)],
                                  created: &mut FxHashSet<InstId>|
         -> ValueId {
            let mut words = Vec::with_capacity((incomings.len() + 1) * 2);
            words.push(m.raw());
            words.push(orig.raw());
            for &(p, v) in incomings {
                words.push(p.raw());
                words.push(v.raw());
            }
            let next_iid = func.insts.len() as u32;
            let new_val = func.alloc_value(next_iid, ty, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&words);
            let anchor = func.blocks[arm_bb.index()].first_inst;
            let new_iid = func.insert_inst_before(
                anchor,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: new_val,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            func.values[new_val.index()].def = new_iid.raw();
            record_val_use(val_uses, orig, arm_bb, new_iid);
            for &(_, v) in incomings {
                record_val_use(val_uses, v, arm_bb, new_iid);
            }
            created.insert(new_iid);
            new_val
        };

        let mut phi_lookup: FxHashMap<ValueId, (Option<ValueId>, Option<ValueId>)> = FxHashMap::default();
        for tp in &phi_list {
            let vt = if tp.used_in_t && !t_edges.is_empty() {
                Some(insert_partial_phi(func, val_uses, t_bb, tp.orig, tp.ty, &tp.t_incomings, &mut new_arm_phis))
            } else {
                None
            };
            let vf = if tp.used_in_f && !f_edges.is_empty() {
                Some(insert_partial_phi(func, val_uses, f_bb, tp.orig, tp.ty, &tp.f_incomings, &mut new_arm_phis))
            } else {
                None
            };
            if vt.is_some() || vf.is_some() {
                phi_lookup.insert(tp.orig, (vt, vf));
            }
        }

        if !phi_lookup.is_empty() {
            let mut seen_iids: FxHashSet<InstId> = FxHashSet::default();
            let mut target_iids: Vec<(BlockId, InstId)> = Vec::new();
            for &orig_v in phi_lookup.keys() {
                if let Some(uses) = val_uses.get(orig_v.index()) {
                    for &(ubb, iid) in uses {
                        if ubb != m
                            && !new_arm_phis.contains(&iid)
                            && cfg.is_reachable(ubb)
                            && func.inst_links[iid.index()].block == ubb
                            && seen_iids.insert(iid)
                        {
                            target_iids.push((ubb, iid));
                        }
                    }
                }
            }
            for (ubb, iid) in target_iids {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let start = inst.ops_start as usize;
                    let len = inst.ops_len as usize;
                    let mut i = 0;
                    while i + 1 < len {
                        let inc_bb = BlockId::new(func.operand_pool[start + i]);
                        let inc_v = ValueId::new(func.operand_pool[start + i + 1]);
                        if inc_bb != m && let Some(&(vt, vf)) = phi_lookup.get(&inc_v) {
                            let repl = if t_sole && dom.dominates(t_bb, inc_bb) { vt } else if f_sole && dom.dominates(f_bb, inc_bb) { vf } else { None };
                            if let Some(r) = repl {
                                func.operand_pool[start + i + 1] = r.raw();
                                record_val_use(val_uses, r, ubb, iid);
                            }
                        }
                        i += 2;
                    }
                } else {
                    let mut repl_map: Vec<(ValueId, ValueId)> = Vec::new();
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(&(vt, vf)) = phi_lookup.get(&v) {
                            let repl = if t_sole && dom.dominates(t_bb, ubb) { vt } else if f_sole && dom.dominates(f_bb, ubb) { vf } else { None };
                            if let Some(r) = repl {
                                repl_map.push((v, r));
                            }
                        }
                    });
                    for (old_v, new_v) in repl_map {
                        replace_use_in_inst(func, iid, old_v, new_v);
                        record_val_use(val_uses, new_v, ubb, iid);
                    }
                }
            }
        }

        // Redirect threaded predecessors and remove their incomings from `m`'s Phis.
        let redirect = |func: &mut Function, pred: BlockId, kind: EdgeKind, dst: BlockId| {
            let p_last = func.blocks[pred.index()].last_inst;
            let start = func.insts[p_last.index()].ops_start as usize;
            match kind {
                EdgeKind::Jump => func.operand_pool[start] = dst.raw(),
                EdgeKind::BrTrue => func.operand_pool[start + 1] = dst.raw(),
                EdgeKind::BrFalse => func.operand_pool[start + 2] = dst.raw(),
            }
            remove_phi_incoming(func, m, pred);
        };
        for &(pred, kind) in &t_edges {
            redirect(func, pred, kind, t_bb);
            touched[pred.index()] = true;
        }
        for &(pred, kind) in &f_edges {
            redirect(func, pred, kind, f_bb);
            touched[pred.index()] = true;
        }
        touched[mi] = true;
        touched[t_bb.index()] = true;
        touched[f_bb.index()] = true;
        changed = true;
    }

    changed
}


/// Computes `(known_zeros, known_ones, width)` for an integer SSA value `v` along incoming
/// edge `pred -> m`, propagating known bits through `Phi` nodes in `m` and through shifts,
/// masks, and casts (e.g., packed Rust `Result<u32, E>` values `(val << 32) | 0`).
///
/// What a `Phi` of `m` takes from `pred` was computed before `m` is entered again, so on a loop's
/// back edge a `Phi` of `m` found inside it (`in_pred`) still holds the previous iteration's value.
fn known_bits_along_pred(
    func: &Function,
    m: BlockId,
    pred: BlockId,
    v: ValueId,
    in_pred: bool,
    depth: u8,
) -> Option<(u128, u128, u8)> {
    let bits = func.value_type(v)?.int_bits()?;
    let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    if let Some((c, _)) = const_int_of(func, v) {
        let cv = c & mask;
        return Some(((!cv) & mask, cv, bits));
    }
    if depth >= 8 { return Some((0, 0, bits)); }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) { return Some((0, 0, bits)); }
    let def_iid = InstId::new(meta.def);
    let def_bb = func.inst_links.get(def_iid.index())?.block;
    let inst = func.insts[def_iid.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Phi if def_bb == m && !in_pred => {
            let mut inc_v = None;
            func.for_each_phi_incoming(&inst, |p, val| {
                if inc_v.is_none() && p == pred { inc_v = Some(val); }
            });
            known_bits_along_pred(func, m, pred, inc_v?, true, depth + 1)
        }
        Opcode::Shl if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(bits)
            {
                let sh32 = sh as u32;
                let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
                let lo = if sh32 == 0 { 0 } else { (1u128 << sh32) - 1 };
                return Some((((az << sh32) | lo) & mask, (ao << sh32) & mask, bits));
            }
            Some((0, 0, bits))
        }
        Opcode::LShr if ops.len() >= 2 => {
            if let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1]))
                && sh < u128::from(bits)
            {
                let sh32 = sh as u32;
                let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
                let hi = if sh32 == 0 { 0 } else { mask & !(mask >> sh32) };
                return Some((((az >> sh32) | hi) & mask, (ao >> sh32) & mask, bits));
            }
            Some((0, 0, bits))
        }
        Opcode::And if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            let (bz, bo, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[1]), in_pred, depth + 1)?;
            Some(((az | bz) & mask, (ao & bo) & mask, bits))
        }
        Opcode::Or if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            let (bz, bo, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[1]), in_pred, depth + 1)?;
            Some(((az & bz) & mask, (ao | bo) & mask, bits))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            let (bz, bo, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[1]), in_pred, depth + 1)?;
            Some((((az & bz) | (ao & bo)) & mask, ((az & bo) | (ao & bz)) & mask, bits))
        }
        Opcode::Not if !ops.is_empty() => {
            let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            Some((ao & mask, az & mask, bits))
        }
        Opcode::Trunc if !ops.is_empty() => {
            let (az, ao, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            Some((az & mask, ao & mask, bits))
        }
        Opcode::ZExt if !ops.is_empty() => {
            let (az, ao, sw) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            let smask = if sw >= 128 { u128::MAX } else { (1u128 << sw) - 1 };
            Some(((az | (mask & !smask)) & mask, ao & smask, bits))
        }
        Opcode::ICmp if ops.len() >= 2 && def_bb == m => {
            let pred_cmp = ICmpPred::from_u16(inst.aux)?;
            let (lz, lo, lw) = known_bits_along_pred(func, m, pred, ValueId::new(ops[0]), in_pred, depth + 1)?;
            let (rz, ro, _) = known_bits_along_pred(func, m, pred, ValueId::new(ops[1]), in_pred, depth + 1)?;
            let lmask = if lw >= 128 { u128::MAX } else { (1u128 << lw) - 1 };
            let must_ne = ((lo & rz) | (lz & ro)) != 0;
            let must_eq = (lz | lo) == lmask && (rz | ro) == lmask && lo == ro;
            Some(match pred_cmp {
                ICmpPred::Eq if must_eq => (0, 1, 1),
                ICmpPred::Eq if must_ne => (1, 0, 1),
                ICmpPred::Ne if must_ne => (0, 1, 1),
                ICmpPred::Ne if must_eq => (1, 0, 1),
                _ => (0, 0, 1),
            })
        }
        _ => Some((0, 0, bits)),
    }
}

/// Evaluates an `i1` branch condition `cond` in `m` along `pred -> m` using known bits.
pub(super) fn eval_known_bits_cond_along_pred(func: &Function, m: BlockId, pred: BlockId, cond: ValueId) -> Option<bool> {
    let (kz, ko, _) = known_bits_along_pred(func, m, pred, cond, false, 0)?;
    if (ko & 1) != 0 { Some(true) } else if (kz & 1) != 0 { Some(false) } else { None }
}

#[cfg(test)]
mod tests {
    use super::super::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn a_shift_on_the_back_edge_is_applied_once_per_iteration() {
        let text = r#"target = "aarch64-apple-darwin"
func @halves(%n0: i64) -> i64 {
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %half: i64 = const.i64 32
  jmp bb1
bb1:
  %n: i64 = phi [bb0: %n0], [bb2: %rest]
  %seen: i64 = phi [bb0: %zero], [bb2: %more]
  %left: i1 = icmp.ne %n, %zero
  br %left, bb2, bb3
bb2:
  %more: i64 = add %seen, %one
  %rest: i64 = lshr %n, %half
  jmp bb1
bb3:
  ret %seen
}
"#;
        let before = wz_ir::parse_module(text).unwrap();
        let mut after = before.clone();
        let mut pipe = crate::OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            before.target,
        ));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut after, None).unwrap();
        for n in [0, 5, 7 << 32, 7 << 32 | 5, -1] {
            crate::fuzz::diff_check_module(
                &before,
                &after,
                before.functions[0].id,
                &[wz_ir::InterpValue::i64(n)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap_or_else(|err| panic!("{err:?} for {n}"));
        }
    }

    #[test]
    fn forwarding_phi_blocks_expose_a_constant_tag_to_the_compare_behind_them() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let read = mb.declare_extern(
            "read_payload",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let fid = mb.declare_function(
            "tag_behind_forwarding_block",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (raw, other) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let split = fb.create_block();
            let table = fb.create_block();
            let string = fb.create_block();
            let float = fb.create_block();
            let forward = fb.create_block();
            let merge = fb.create_block();
            let is_table = fb.create_block();
            let is_other = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let two = fb.const_int(TypeId::I64, 2);
            let five = fb.const_int(TypeId::I64, 5);
            let is_float = fb.icmp(ICmpPred::Eq, raw, zero);
            fb.branch(is_float, float, split);

            fb.switch_to_block(split);
            let picks_table = fb.icmp(ICmpPred::Eq, raw, one);
            fb.branch(picks_table, table, string);

            fb.switch_to_block(table);
            let table_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
            fb.jump(forward);
            fb.switch_to_block(string);
            let string_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
            fb.jump(forward);
            fb.switch_to_block(float);
            let float_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
            fb.jump(merge);

            fb.switch_to_block(forward);
            let (_, tag) = fb.phi(TypeId::I64, &[(table, five), (string, two)]);
            let (_, payload) =
                fb.phi(TypeId::I64, &[(table, table_payload), (string, string_payload)]);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, merged_tag) = fb.phi(TypeId::I64, &[(forward, tag), (float, two)]);
            let (_, merged) = fb.phi(TypeId::I64, &[(forward, payload), (float, float_payload)]);
            let matches = fb.icmp(ICmpPred::Eq, merged_tag, five);
            fb.branch(matches, is_table, is_other);

            fb.switch_to_block(is_table);
            fb.ret(&[merged]);
            fb.switch_to_block(is_other);
            let negated = fb.binop(Opcode::Sub, InstFlags::NONE, zero, merged);
            fb.ret(&[negated]);
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::default();
        CfgSimplifyPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        verify_module(&module).unwrap();

        let func = module.defined_func(fid).unwrap();
        let reachable = crate::analysis::CfgInfo::compute(func);
        let tag_compares = reachable
            .rpo()
            .iter()
            .flat_map(|&bb| func.block_insts(bb))
            .filter(|iid| func.insts[iid.index()].op == Opcode::ICmp)
            .count();
        let dump = wz_ir::print::print_function(&module, func);
        assert!(tag_compares <= 2, "the tag compare must thread away:\n{dump}");
    }

    #[test]
    fn threads_shared_empty_switch_trampolines_and_collapses_f64_classify() {
        // Exact CFG shape of `serde_json::Serializer::serialize_f64` after mem2reg:
        // bb1 splits on mant == 0 -> (bb2, bb3); bb2 tests exp == 0x7ff0 -> (bb4->bb6, bb5);
        // bb3 and bb5 are switches sharing multi-pred empty trampolines bb7(->bb12) & bb8(->bb6),
        // plus single-pred empty trampolines bb9(->bb12) & bb11(->bb12).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "serialize_f64_classify_shape",
            vec![TypeId::F64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let f = fb.param(0);
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let bb4 = fb.create_block();
            let bb5 = fb.create_block();
            let bb6 = fb.create_block();
            let bb7 = fb.create_block();
            let bb8 = fb.create_block();
            let bb9 = fb.create_block();
            let bb11 = fb.create_block();
            let bb12 = fb.create_block();

            fb.switch_to_block(bb1);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            let man_m = fb.const_int(TypeId::I64, 0x000f_ffff_ffff_ffff);
            let exp_m = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let zero = fb.const_int(TypeId::I64, 0);
            let mant = fb.binop(Opcode::And, InstFlags::NONE, bits, man_m);
            let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, exp_m);
            let mant_z = fb.icmp(ICmpPred::Eq, mant, zero);
            fb.branch(mant_z, bb2, bb3);

            fb.switch_to_block(bb2);
            let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_m);
            fb.branch(is_inf, bb4, bb5);

            fb.switch_to_block(bb3);
            fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb11)]);

            fb.switch_to_block(bb4);
            fb.jump(bb6);

            fb.switch_to_block(bb5);
            fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb9)]);

            fb.switch_to_block(bb7);
            fb.jump(bb12);

            fb.switch_to_block(bb8);
            fb.jump(bb6);

            fb.switch_to_block(bb9);
            fb.jump(bb12);

            fb.switch_to_block(bb11);
            fb.jump(bb12);

            fb.switch_to_block(bb6);
            let r0 = fb.const_int(TypeId::I64, 0);
            fb.ret(&[r0]);

            fb.switch_to_block(bb12);
            let r1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[r1]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        CfgSimplifyPass
            .run(&mut func, Some(&m), &cfg, &mut cache)
            .unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let branch_or_switch_count = (0..f.blocks.len())
            .filter(|&bi| {
                let last = f.blocks[bi].last_inst;
                last.is_valid()
                    && matches!(f.insts[last.index()].op, Opcode::Branch | Opcode::Switch)
            })
            .count();
        assert_eq!(
            branch_or_switch_count, 1,
            "entire f64::classify diamond must collapse into a single is_finite branch"
        );
    }

    #[test]
    fn lowers_loop_whitespace_switch_to_two_step_guard() {
        use crate::pipeline::OptPipeline;
        use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, ValueFlags};
        use wz_target::{CallingConv, OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_loop_two_step",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let idx_p = fb.param(2);
            fb.add_value_flags(ptr, ValueFlags::READ_ONLY);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let exit_eof = fb.create_block();
            let exit_ch = fb.create_block();

            fb.switch_to_block(entry);
            let i0 = fb.load(idx_p, TypeId::I64, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_iid, idx) = fb.phi(TypeId::I64, &[(entry, i0)]);
            let inb = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(inb, body, exit_eof);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(ptr, idx);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            fb.switch(ch, exit_ch, vec![(32, latch), (10, latch), (9, latch), (13, latch)]);

            fb.switch_to_block(latch);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx, c1);
            fb.store(idx_p, idx1, 8);
            fb.add_phi_incoming(i_iid, latch, idx1);
            fb.jump(hdr);

            fb.switch_to_block(exit_ch);
            fb.ret(&[ch]);

            fb.switch_to_block(exit_eof);
            let z = fb.const_int(TypeId::I8, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        let pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let has_lshr = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::LShr);
        let has_select = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::Select);
        assert!(has_lshr && !has_select, "loop whitespace switch must lower to 2-step LShr guard without Select");
    }

    #[test]
    fn threads_result_option_merge_into_shared_err_block_with_phi() {
        use crate::passes::CfgSimplifyPass;
        use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
        use wz_ir::{CallingConv, ModuleBuilder, verify_module};
        use wz_target::{OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "shared_err_thread",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let err_bb;
        let ok_elem;
        let ok_done;
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let c = fb.param(2);
            let bb0 = fb.create_block();
            let p_ok1 = fb.create_block();
            let p_done = fb.create_block();
            let p_err1 = fb.create_block();
            let m_tag = fb.create_block();
            let m_opt = fb.create_block();
            ok_elem = fb.create_block();
            ok_done = fb.create_block();
            err_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c0_i1 = fb.const_int(TypeId::I1, 0);
            let c1_i1 = fb.const_int(TypeId::I1, 1);
            let c99 = fb.const_int(TypeId::I64, 99);
            let c42 = fb.const_int(TypeId::I64, 42);
            fb.switch(a, p_err1, vec![(0, p_ok1), (1, p_done)]);

            fb.switch_to_block(p_ok1);
            fb.jump(m_tag);

            fb.switch_to_block(p_done);
            fb.jump(m_tag);

            fb.switch_to_block(p_err1);
            fb.jump(m_tag);

            // Merge block `m_tag`: Result<Option<()>, i64> check targeting shared `err_bb`!
            fb.switch_to_block(m_tag);
            let (_, is_err) = fb.phi(TypeId::I1, &[(p_ok1, c0_i1), (p_done, c0_i1), (p_err1, c1_i1)]);
            let (_, has_elem) = fb.phi(TypeId::I1, &[(p_ok1, c1_i1), (p_done, c0_i1), (p_err1, c0_i1)]);
            let (_, err_val) = fb.phi(TypeId::I64, &[(p_ok1, c0), (p_done, c0), (p_err1, b)]);
            fb.branch(is_err, err_bb, m_opt);

            fb.switch_to_block(m_opt);
            fb.branch(has_elem, ok_elem, ok_done);

            // `ok_elem` can ALSO branch to shared `err_bb` (second `?` site)!
            fb.switch_to_block(ok_elem);
            let bad = fb.icmp(ICmpPred::Eq, c, c0);
            let ok_res = fb.add(c, c1);
            let ok_ret = fb.create_block();
            fb.branch(bad, err_bb, ok_ret);

            fb.switch_to_block(ok_ret);
            let r = fb.add(ok_res, c2);
            fb.ret(&[r]);

            fb.switch_to_block(ok_done);
            fb.ret(&[c42]);

            fb.switch_to_block(err_bb);
            let (_, final_err) = fb.phi(TypeId::I64, &[(m_tag, err_val), (ok_elem, c99)]);
            fb.ret(&[final_err]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        CfgSimplifyPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        // Both `m_tag` and `m_opt` must be completely threaded away: `err_bb` phi must take `b` and `c99`.
        let i1_phis = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| {
                f.insts[iid.index()].op == Opcode::Phi
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I1)
            })
            .count();
        assert_eq!(i1_phis, 0, "both Result and Option i1 tag Phis must thread cleanly into shared err_bb");
    }

    #[test]
    fn folds_identical_diamond_direct_call_arms() {
        use crate::passes::CfgSimplifyPass;
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{CallingConv, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
        use wz_target::{OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let visit = mb.declare_extern(
            "visit_str_ext",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let fid = mb.declare_function(
            "diamond_call_merge",
            vec![TypeId::I1, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (cond, sret, ptr, len) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let entry = fb.create_block();
            let arm_t = fb.create_block();
            let arm_f = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(cond, arm_t, arm_f);

            fb.switch_to_block(arm_t);
            let r1 = fb.call(visit, &[sret, ptr, len], TypeId::I64, None, None).unwrap();
            fb.jump(merge);

            fb.switch_to_block(arm_f);
            let r2 = fb.call(visit, &[sret, ptr, len], TypeId::I64, None, None).unwrap();
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(arm_t, r1), (arm_f, r2)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let calls: usize = f
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, _)| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|iid| f.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 1, "identical diamond Call arms must fold to a single Call");
    }

    #[test]
    fn partial_phi_merge_threads_hot_constant_preds_past_dynamic_cold_error_preds() {
        use crate::analysis::CfgInfo;
        use crate::passes::CfgSimplifyPass;
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{CallingConv, ModuleBuilder, Signature, TypeId, verify_module};
        use wz_target::{OptLevel, TargetSpec};

        // Models serde_json::has_next_key merged into visit_map:
        // - hot1 (comma + '"'): is_err=0, is_some=1, err=0 -> jumps to m_err
        // - hot2 (first + '"'): is_err=0, is_some=1, err=0 -> jumps to m_err
        // - hot3 ('}'):         is_err=0, is_some=0, err=0 -> jumps to m_err
        // - cold_dyn (error):   calls cold sret helper & loads dynamic is_err/is_some/err -> jumps to m_err
        // Partial phi-merge threading must thread hot1/hot2 directly to parse_key and hot3
        // directly to empty_obj while leaving cold_dyn going through m_err -> check_some.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let cold_err = mb.declare_extern(
            "cold_err_helper",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "visit_map_has_next_key",
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let parse_key_bb;
        {
            let mut fb = mb.build_function(fid);
            let (kind, x, sret) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let hot1 = fb.create_block();
            let hot2 = fb.create_block();
            let hot3 = fb.create_block();
            let cold_dyn = fb.create_block();
            let m_err = fb.create_block();
            let err_ret = fb.create_block();
            let check_some = fb.create_block();
            let parse_key = fb.create_block();
            let empty_obj = fb.create_block();
            parse_key_bb = parse_key;

            fb.switch_to_block(entry);
            fb.switch(kind, cold_dyn, vec![(1, hot1), (2, hot2), (3, hot3)]);

            fb.switch_to_block(hot1);
            let f0 = fb.const_int(TypeId::I1, 0);
            let t1 = fb.const_int(TypeId::I1, 1);
            let z0 = fb.const_int(TypeId::I64, 0);
            let x1 = fb.add(x, z0);
            fb.jump(m_err);

            fb.switch_to_block(hot2);
            let f0b = fb.const_int(TypeId::I1, 0);
            let t1b = fb.const_int(TypeId::I1, 1);
            let z0b = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let x2 = fb.add(x, c1);
            fb.jump(m_err);

            fb.switch_to_block(hot3);
            let f0c = fb.const_int(TypeId::I1, 0);
            let f0d = fb.const_int(TypeId::I1, 0);
            let z0c = fb.const_int(TypeId::I64, 0);
            fb.jump(m_err);

            fb.switch_to_block(cold_dyn);
            fb.call(cold_err, &[sret, x], TypeId::VOID, None, None);
            let c_err = fb.load(sret, TypeId::I1, 1);
            let o1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(sret, o1);
            let c_some = fb.load(p1, TypeId::I1, 1);
            let o8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(sret, o8);
            let c_code = fb.load(p8, TypeId::I64, 8);
            fb.jump(m_err);

            fb.switch_to_block(m_err);
            let (_, p_err) = fb.phi(TypeId::I1, &[(hot1, f0), (hot2, f0b), (hot3, f0c), (cold_dyn, c_err)]);
            let (_, p_some) = fb.phi(TypeId::I1, &[(hot1, t1), (hot2, t1b), (hot3, f0d), (cold_dyn, c_some)]);
            let (_, p_code) = fb.phi(TypeId::I64, &[(hot1, z0), (hot2, z0b), (hot3, z0c), (cold_dyn, c_code)]);
            let (_, p_x) = fb.phi(TypeId::I64, &[(hot1, x1), (hot2, x2), (hot3, x), (cold_dyn, x)]);
            fb.branch(p_err, err_ret, check_some);

            fb.switch_to_block(err_ret);
            let (_, err_val) = fb.phi(TypeId::I64, &[(m_err, p_code)]);
            fb.ret(&[err_val]);

            fb.switch_to_block(check_some);
            fb.branch(p_some, parse_key, empty_obj);

            fb.switch_to_block(parse_key);
            let c7 = fb.const_int(TypeId::I64, 7);
            let out = fb.add(p_x, c7);
            fb.ret(&[out]);

            fb.switch_to_block(empty_obj);
            let c9 = fb.const_int(TypeId::I64, 9);
            fb.ret(&[c9]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        // After compaction, `m_err` merged into `cold_dyn`, and the `parse_key` block (the unique
        // block with an `I64` Phi returning `p_x + 7`) must have >= 3 predecessors (`hot1`, `hot2`, `check_some`).
        let parse_key_after = (0..f.blocks.len())
            .map(wz_ir::BlockId::from_usize)
            .find(|&b| {
                f.block_insts(b).any(|iid| {
                    f.insts[iid.index()].op == wz_ir::Opcode::Phi
                        && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I64)
                        && cfg.preds(b).len() >= 3
                })
            });
        assert!(
            parse_key_after.is_some(),
            "hot1 and hot2 must jump-thread directly into parse_key alongside check_some"
        );
        let _ = parse_key_bb;
    }

    /// Regression test for `helix` ICE: when `t_bb` is a loop header dominating `m` (`t_sole == false`)
    /// while `f_bb` is a sole-pred loop exit (`f_sole == true`), `dom.dominates(t_bb, exit_use)` is
    /// still true, so rewriting `m`'s Phis MUST check `t_sole && dom.dominates(t_bb, ...)` rather than
    /// `dom.dominates(t_bb, ...)` (which panicked on `vt.unwrap()`).
    #[test]
    fn thread_phi_merge_loop_header_true_arm_does_not_panic_on_exit_phi_use() {
        use wz_ir::{ICmpPred, InterpConfig, InterpValue, Interpreter};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_header_thread",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let cont_arm = fb.create_block();
            let exit_arm = fb.create_block();
            let m = fb.create_block();
            let exit_bb = fb.create_block();
            let done_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let done = fb.icmp(ICmpPred::Uge, i_phi, n);
            fb.branch(done, exit_arm, cont_arm);

            fb.switch_to_block(cont_arm);
            let c1 = fb.const_int(TypeId::I64, 1);
            let next_i = fb.add(i_phi, c1);
            let t_flag = fb.const_int(TypeId::I1, 1);
            fb.jump(m);

            fb.switch_to_block(exit_arm);
            let c42 = fb.const_int(TypeId::I64, 42);
            let exit_v = fb.add(i_phi, c42);
            let f_flag = fb.const_int(TypeId::I1, 0);
            fb.jump(m);

            // `m` branches back to `hdr` (`t_sole == false`, dominates `m` & `exit_bb`) or to
            // `exit_bb` (`f_sole == true`), carrying `p_val` used under `exit_bb` and in `done_bb`'s Phi.
            fb.switch_to_block(m);
            let (_, p_flag) = fb.phi(TypeId::I1, &[(cont_arm, t_flag), (exit_arm, f_flag)]);
            let (_, p_val) = fb.phi(TypeId::I64, &[(cont_arm, next_i), (exit_arm, exit_v)]);
            fb.branch(p_flag, hdr, exit_bb);

            fb.add_phi_incoming(i_phi_id, m, p_val);

            fb.switch_to_block(exit_bb);
            let c7 = fb.const_int(TypeId::I64, 7);
            let adjusted = fb.add(p_val, c7);
            fb.jump(done_bb);

            fb.switch_to_block(done_bb);
            let (_, out_phi) = fb.phi(TypeId::I64, &[(exit_bb, p_val)]);
            let total = fb.add(out_phi, adjusted);
            fb.ret(&[total]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            target,
        ));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        for n_val in [0i64, 1, 5] {
            let args = [InterpValue::i64(n_val)];
            let r_orig = Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status;
            let r_opt = Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status;
            assert_eq!(r_opt, r_orig, "mismatch for n={n_val}");
        }
    }
}
