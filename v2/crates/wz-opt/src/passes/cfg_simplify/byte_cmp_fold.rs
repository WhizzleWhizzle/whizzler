//! Bit-exact word-byte-extract equality folding (`(w & m1) == v1 && (w & m2) == v2` ->
//! `(w & (m1 | m2)) == (v1 | v2)`).
//!
//! Collapses byte-by-byte comparisons extracted from an already-loaded `I32`/`I64` word
//! (including Rust `Option<[u8; 4]>` packed `Shl(ZExt(w), 8)` + `LShr`/`Trunc`/`And` patterns
//! such as `httparse::Request::parse_method` matching `"GET "` / `"POST"`):
//! 1. Intra-block `And` of disjoint `Eq` checks (or `Or` of disjoint `Ne` checks) -> single `ICmp`.
//! 2. Cross-block pure `Branch` chains testing disjoint slices of the same word with a shared
//!    failure target (or a disjoint-prefix sibling test whose failure lands on the same target)
//!    -> single word-wide `ICmp` + `Branch`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_before, remove_phi_incoming, rename_phi_pred,
};

const MAX_EXTRACT_DEPTH: u8 = 8;
const MAX_LOGIC_DEPTH: u8 = 4;
const MAX_BRANCH_CHAIN: usize = 8;

#[inline]
fn all_bits_u64(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[inline]
fn word_ty(bits: u8) -> TypeId {
    if bits == 32 { TypeId::I32 } else { TypeId::I64 }
}

#[inline]
fn def_inst(func: &Function, v: ValueId) -> Option<&Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize)
}

/// Expresses `zext_u64(val)` as `(zext_u64(base) >> lo) & local_mask` where `base` is an
/// `I32` or `I64` word and `local_mask` selects a strict non-empty subset of `base`'s bits.
/// Returns `(base, word_bits, shifted_mask_in_base, lo)`.
fn extract_word_slice(func: &Function, val: ValueId) -> Option<(ValueId, u8, u64, u8)> {
    let w0 = func.value_type(val)?.int_bits()?;
    if !matches!(w0, 8 | 16 | 32 | 64) {
        return None;
    }
    let mut cur_v = val;
    let mut cur_bits = w0;
    let mut lo: u8 = 0;
    let mut hi: u8 = w0;
    let mut local_mask: u64 = all_bits_u64(w0);

    for _ in 0..MAX_EXTRACT_DEPTH {
        let Some(inst) = def_inst(func, cur_v) else {
            break;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ZExt if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                let Some(ws) = func.value_type(src).and_then(|t| t.int_bits()) else {
                    break;
                };
                if !matches!(ws, 8 | 16 | 32 | 64) || hi > ws {
                    break;
                }
                cur_v = src;
                cur_bits = ws;
            }
            Opcode::Trunc if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                let Some(ws) = func.value_type(src).and_then(|t| t.int_bits()) else {
                    break;
                };
                if !matches!(ws, 16 | 32 | 64) || hi > cur_bits || cur_bits >= ws {
                    break;
                }
                cur_v = src;
                cur_bits = ws;
            }
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (src, k) = if let Some((k, _)) = const_int_of(func, b) {
                    (a, k)
                } else if let Some((k, _)) = const_int_of(func, a) {
                    (b, k)
                } else {
                    break;
                };
                let shifted_k = (k as u64).checked_shr(u32::from(lo)).unwrap_or(0);
                let new_mask = local_mask & shifted_k;
                if new_mask == 0 {
                    return None;
                }
                local_mask = new_mask;
                cur_v = src;
            }
            Opcode::LShr if ops.len() >= 2 => {
                let src = ValueId::new(ops[0]);
                let Some((s_raw, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    break;
                };
                if s_raw >= u128::from(cur_bits) {
                    return None;
                }
                let s = s_raw as u8;
                let new_lo = u16::from(lo) + u16::from(s);
                if new_lo >= u16::from(cur_bits) {
                    return None;
                }
                let new_hi = (u16::from(hi) + u16::from(s)).min(u16::from(cur_bits));
                let span = (new_hi - new_lo) as u8;
                local_mask &= all_bits_u64(span);
                if local_mask == 0 {
                    return None;
                }
                lo = new_lo as u8;
                hi = new_hi as u8;
                cur_v = src;
            }
            Opcode::Shl if ops.len() >= 2 => {
                let src = ValueId::new(ops[0]);
                let Some((s_raw, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    break;
                };
                if s_raw >= u128::from(cur_bits) || u128::from(lo) < s_raw {
                    break;
                }
                let s = s_raw as u8;
                lo -= s;
                hi -= s;
                cur_v = src;
            }
            Opcode::Or if ops.len() >= 2 => {
                // `Or(src, k)` where `k` only sets bits strictly below `lo` does not affect
                // bits `[lo, hi)` (e.g. enum niche/tag insertion into low shifted-zero bits).
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (src, k) = if let Some((k, _)) = const_int_of(func, b) {
                    (a, k)
                } else if let Some((k, _)) = const_int_of(func, a) {
                    (b, k)
                } else {
                    break;
                };
                if lo == 0 || (k >> u32::from(lo)) != 0 {
                    break;
                }
                cur_v = src;
            }
            Opcode::Add if ops.len() >= 2 => {
                // `Add(Shl(inner, s), k)` where `k < 2^s` and `lo >= s` cannot carry into bit
                // `>= s` (e.g. Rust `Option<[u8; 4]>` tag `((zext(w) << 8) + 1)`).
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (lhs, k) = if let Some((k, _)) = const_int_of(func, b) {
                    (a, k)
                } else if let Some((k, _)) = const_int_of(func, a) {
                    (b, k)
                } else {
                    break;
                };
                let Some(linst) = def_inst(func, lhs) else {
                    break;
                };
                let lops = func.inst_raw_operands(linst);
                if linst.op != Opcode::Shl || lops.len() < 2 {
                    break;
                }
                let Some((s_raw, _)) = const_int_of(func, ValueId::new(lops[1])) else {
                    break;
                };
                if s_raw == 0
                    || s_raw >= u128::from(cur_bits)
                    || u128::from(lo) < s_raw
                    || (k >> (s_raw as u32)) != 0
                {
                    break;
                }
                let s = s_raw as u8;
                lo -= s;
                hi -= s;
                cur_v = ValueId::new(lops[0]);
            }
            _ => break,
        }
    }

    if !matches!(cur_bits, 32 | 64) || local_mask == 0 {
        return None;
    }
    let shifted_mask = local_mask.checked_shl(u32::from(lo))?;
    if shifted_mask == 0 || (shifted_mask & !all_bits_u64(cur_bits)) != 0 {
        return None;
    }
    if cur_v == val && shifted_mask == all_bits_u64(cur_bits) {
        return None;
    }
    Some((cur_v, cur_bits, shifted_mask, lo))
}

#[derive(Copy, Clone, Debug)]
struct WordEqTest {
    base: ValueId,
    word_bits: u8,
    mask: u64,
    val: u64,
    inverted: bool, // false => `(base & mask) == val`, true => `(base & mask) != val`
    parts: u8,
}

fn extract_word_eq_test(func: &Function, cond: ValueId, depth: u8) -> Option<WordEqTest> {
    if depth == 0 {
        return None;
    }
    let inst = def_inst(func, cond)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Not if ops.len() == 1 => {
            let mut inner = extract_word_eq_test(func, ValueId::new(ops[0]), depth - 1)?;
            inner.inverted = !inner.inverted;
            Some(inner)
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let inverted = match pred {
                ICmpPred::Eq => false,
                ICmpPred::Ne => true,
                _ => return None,
            };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (slice_v, c_raw) = if let Some((k, _)) = const_int_of(func, b) {
                (a, k)
            } else if let Some((k, _)) = const_int_of(func, a) {
                (b, k)
            } else {
                return None;
            };
            let (base, word_bits, mask, lo) = extract_word_slice(func, slice_v)?;
            let local_mask = mask >> u32::from(lo);
            let c_u64 = c_raw as u64;
            if c_raw > u128::from(u64::MAX) || (c_u64 & !local_mask) != 0 {
                return None;
            }
            Some(WordEqTest {
                base,
                word_bits,
                mask,
                val: c_u64 << u32::from(lo),
                inverted,
                parts: 1,
            })
        }
        Opcode::And if ops.len() >= 2 && func.value_type(cond) == Some(TypeId::I1) => {
            let l = extract_word_eq_test(func, ValueId::new(ops[0]), depth - 1)?;
            let r = extract_word_eq_test(func, ValueId::new(ops[1]), depth - 1)?;
            if !l.inverted
                && !r.inverted
                && l.base == r.base
                && l.word_bits == r.word_bits
                && (l.mask & r.mask) == 0
            {
                Some(WordEqTest {
                    base: l.base,
                    word_bits: l.word_bits,
                    mask: l.mask | r.mask,
                    val: l.val | r.val,
                    inverted: false,
                    parts: l.parts.saturating_add(r.parts),
                })
            } else {
                None
            }
        }
        Opcode::Or if ops.len() >= 2 && func.value_type(cond) == Some(TypeId::I1) => {
            let l = extract_word_eq_test(func, ValueId::new(ops[0]), depth - 1)?;
            let r = extract_word_eq_test(func, ValueId::new(ops[1]), depth - 1)?;
            if l.inverted
                && r.inverted
                && l.base == r.base
                && l.word_bits == r.word_bits
                && (l.mask & r.mask) == 0
            {
                Some(WordEqTest {
                    base: l.base,
                    word_bits: l.word_bits,
                    mask: l.mask | r.mask,
                    val: l.val | r.val,
                    inverted: true,
                    parts: l.parts.saturating_add(r.parts),
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn emit_word_eq_before(func: &mut Function, before: InstId, t: WordEqTest) -> ValueId {
    let ty = word_ty(t.word_bits);
    let lhs = if t.mask == all_bits_u64(t.word_bits) {
        t.base
    } else {
        let mask_c = insert_const_int_before(func, before, ty, u128::from(t.mask));
        let est = func.insts.len() as u32;
        let masked = func.alloc_value(est, ty, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[t.base.raw(), mask_c.raw()]);
        let aiid = func.insert_inst_before(
            before,
            Inst {
                op: Opcode::And,
                flags: InstFlags::NONE,
                result: masked,
                ops_start: os,
                ops_len: ol,
                aux: 0,
            },
        );
        func.values[masked.index()].def = aiid.raw();
        masked
    };
    let val_c = insert_const_int_before(func, before, ty, u128::from(t.val));
    let est = func.insts.len() as u32;
    let cmp_v = func.alloc_value(est, TypeId::I1, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[lhs.raw(), val_c.raw()]);
    let pred = if t.inverted { ICmpPred::Ne } else { ICmpPred::Eq };
    let ciid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: cmp_v,
            ops_start: os,
            ops_len: ol,
            aux: pred as u16,
        },
    );
    func.values[cmp_v.index()].def = ciid.raw();
    cmp_v
}

#[inline]
fn is_pure_branch_chain_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::LShr
            | Opcode::Shl
            | Opcode::ICmp
    )
}

fn block_is_pure_word_test(
    func: &Function,
    bb: BlockId,
) -> Option<(WordEqTest, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    for iid in func.block_insts(bb) {
        if iid == last {
            break;
        }
        if !is_pure_branch_chain_op(func.insts[iid.index()].op) {
            return None;
        }
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 || ops[1] == ops[2] {
        return None;
    }
    let test = extract_word_eq_test(func, ValueId::new(ops[0]), MAX_LOGIC_DEPTH)?;
    let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    let (ok_bb, fail_bb) = if test.inverted {
        (f_bb, t_bb)
    } else {
        (t_bb, f_bb)
    };
    Some((
        WordEqTest {
            inverted: false,
            ..test
        },
        ok_bb,
        fail_bb,
    ))
}

fn phi_incoming_of(func: &Function, inst: &Inst, pred: BlockId) -> Option<ValueId> {
    let ops = func.inst_raw_operands(inst);
    ops.as_chunks::<2>()
        .0
        .iter()
        .find_map(|p| (BlockId::new(p[0]) == pred).then(|| ValueId::new(p[1])))
}

fn fail_phis_compatible(
    func: &Function,
    fail_bb: BlockId,
    kept_pred: BlockId,
    removed_preds: &[BlockId],
) -> bool {
    for iid in func.block_insts(fail_bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let Some(kept_v) = phi_incoming_of(func, &inst, kept_pred) else {
            return false;
        };
        for &rp in removed_preds {
            if phi_incoming_of(func, &inst, rp) != Some(kept_v) {
                return false;
            }
        }
    }
    true
}

fn chain_defs_escape(func: &Function, removed_blocks: &[BlockId]) -> bool {
    let mut def_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut rem_set: FxHashSet<BlockId> = FxHashSet::default();
    for &b in removed_blocks {
        rem_set.insert(b);
        for iid in func.block_insts(b) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                def_set.insert(r);
            }
        }
    }
    if def_set.is_empty() {
        return false;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if rem_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut escaped = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if def_set.contains(&u) {
                    escaped = true;
                }
            });
            if escaped {
                return true;
            }
        }
    }
    false
}

pub(super) fn fold_word_byte_cmps(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    merged_blocks: &mut bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut changed = false;

    // 1. Intra-block `And` / `Or` collapse of disjoint byte-slice equality tests on one word.
    let mut logic_folds: Vec<(InstId, ValueId, WordEqTest)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::And | Opcode::Or)
                || func.value_type(inst.result) != Some(TypeId::I1)
            {
                continue;
            }
            if let Some(t) = extract_word_eq_test(func, inst.result, MAX_LOGIC_DEPTH)
                && t.parts >= 2
            {
                logic_folds.push((iid, inst.result, t));
            }
        }
    }
    if !logic_folds.is_empty() {
        let mut repls: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead: Vec<InstId> = Vec::with_capacity(logic_folds.len());
        for (iid, old_v, t) in logic_folds {
            let new_v = emit_word_eq_before(func, iid, t);
            repls.insert(old_v, new_v);
            dead.push(iid);
        }
        batch_replace_uses(func, &repls);
        batch_unlink_insts_clean(func, &dead);
        changed = true;
    }

    // 2. Cross-block pure `Branch` chain collapse (e.g. `"GET "` / `"POST"` 4-byte checks).
    if func.blocks.len() < 3 {
        return changed;
    }
    let mut cfg_dirty = false;
    let mut skip_blocks: FxHashSet<BlockId> = FxHashSet::default();
    {
        let cfg_snap = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));

        for bi in 0..func.blocks.len() {
        let bb0 = BlockId::from_usize(bi);
        if skip_blocks.contains(&bb0) {
            continue;
        }
        let last0 = func.blocks[bb0.index()].last_inst;
        if last0.is_invalid() {
            continue;
        }
        let term0 = func.insts[last0.index()];
        if term0.op != Opcode::Branch {
            continue;
        }
        let ops0 = func.inst_raw_operands(&term0);
        if ops0.len() < 3 || ops0[1] == ops0[2] {
            continue;
        }
        let Some(mut acc) = extract_word_eq_test(func, ValueId::new(ops0[0]), MAX_LOGIC_DEPTH) else {
            continue;
        };
        let (t0, f0) = (BlockId::new(ops0[1]), BlockId::new(ops0[2]));
        let (mut next_bb, fail0) = if acc.inverted { (f0, t0) } else { (t0, f0) };
        acc.inverted = false;

        let mut chain: Vec<BlockId> = vec![bb0];
        let mut expected_fail = fail0;
        let mut used_disjoint_sibling = false;

        while chain.len() < MAX_BRANCH_CHAIN {
            if next_bb == bb0
                || next_bb == fail0
                || next_bb == expected_fail
                || skip_blocks.contains(&next_bb)
                || chain.contains(&next_bb)
            {
                break;
            }
            let prev = *chain.last().unwrap();
            if cfg_snap.preds(next_bb) != [prev] {
                break;
            }
            let Some((step, step_ok, step_fail)) = block_is_pure_word_test(func, next_bb) else {
                break;
            };
            if step.base != acc.base
                || step.word_bits != acc.word_bits
                || (acc.mask & step.mask) != 0
            {
                break;
            }
            if step_fail != expected_fail {
                // Disjoint-sibling theorem for the first step (`bb0` -> `fail0` vs `bb1` -> `step_fail`):
                // if `fail0` is pure, tests the same word requiring `(w & acc.mask) != acc.val`,
                // and falls through on failure to `step_fail`, then redirecting `bb0`'s combined
                // failure to `fail0` preserves exact semantics across all inputs!
                if chain.len() == 1
                    && !used_disjoint_sibling
                    && let Some((sib, _, sib_fail)) = block_is_pure_word_test(func, fail0)
                    && sib.base == acc.base
                    && sib.word_bits == acc.word_bits
                    && (sib.mask & acc.mask) == acc.mask
                    && (sib.val & acc.mask) != acc.val
                    && sib_fail == step_fail
                {
                    expected_fail = step_fail;
                    used_disjoint_sibling = true;
                } else {
                    break;
                }
            }
            acc.mask |= step.mask;
            acc.val |= step.val;
            acc.parts = acc.parts.saturating_add(step.parts);
            chain.push(next_bb);
            next_bb = step_ok;
        }

        if chain.len() < 2 {
            continue;
        }
        let succ_bb = next_bb;
        let tail_bb = *chain.last().unwrap();
        let removed = &chain[1..];
        if succ_bb == bb0
            || succ_bb == fail0
            || cfg_snap.preds(succ_bb).contains(&bb0)
            || chain_defs_escape(func, removed)
        {
            continue;
        }
        let kept_fail_pred = if used_disjoint_sibling { fail0 } else { bb0 };
        if !fail_phis_compatible(func, expected_fail, kept_fail_pred, removed) {
            continue;
        }

        let new_cond = emit_word_eq_before(func, last0, acc);
        let (os, ol) = func.push_operands(&[new_cond.raw(), succ_bb.raw(), fail0.raw()]);
        func.insts[last0.index()].ops_start = os;
        func.insts[last0.index()].ops_len = ol;

        for &rb in removed {
            remove_phi_incoming(func, expected_fail, rb);
            skip_blocks.insert(rb);
        }
        rename_phi_pred(func, succ_bb, tail_bb, bb0);
        skip_blocks.insert(bb0);
        if used_disjoint_sibling {
            skip_blocks.insert(fail0);
        }
        changed = true;
        cfg_dirty = true;
        }
    }

    if cfg_dirty {
        func.recompute_cfg();
        *shared_cfg = None;
        *shared_dom = None;
        *merged_blocks = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_httparse_get_and_post_word_byte_branch_chains() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_method_like",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let p = b.param(0);
            let [b0, b_g1, b_g2, b_get_ok, b_p0, b_p1, b_p2, b_post_ok, b_fail] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let w = b.load(p, TypeId::I32, 1);
            let zw = b.cast(Opcode::ZExt, w, TypeId::I64);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c24 = b.const_int(TypeId::I64, 24);
            let c32 = b.const_int(TypeId::I64, 32);
            let shifted = b.binop(Opcode::Shl, InstFlags::NONE, zw, c8);
            let packed = b.add(shifted, c1);
            let b0_v = b.cast(Opcode::Trunc, w, TypeId::I8);
            let b1_s = b.binop(Opcode::LShr, InstFlags::NONE, packed, c16);
            let b2_s = b.binop(Opcode::LShr, InstFlags::NONE, packed, c24);
            let b3_s = b.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
            let b1_v = b.cast(Opcode::Trunc, b1_s, TypeId::I8);
            let b2_v = b.cast(Opcode::Trunc, b2_s, TypeId::I8);
            let b3_v = b.cast(Opcode::Trunc, b3_s, TypeId::I8);
            let cg = b.const_int(TypeId::I8, b'G' as u128);
            let is_g = b.icmp(ICmpPred::Eq, b0_v, cg);
            b.branch(is_g, b_g1, b_p0);

            b.switch_to_block(b_g1);
            let ce = b.const_int(TypeId::I8, b'E' as u128);
            let is_e = b.icmp(ICmpPred::Eq, b1_v, ce);
            b.branch(is_e, b_g2, b_fail);

            b.switch_to_block(b_g2);
            let ct = b.const_int(TypeId::I8, b'T' as u128);
            let csp = b.const_int(TypeId::I8, b' ' as u128);
            let is_t = b.icmp(ICmpPred::Eq, b2_v, ct);
            let is_sp = b.icmp(ICmpPred::Eq, b3_v, csp);
            let is_tsp = b.binop(Opcode::And, InstFlags::NONE, is_t, is_sp);
            b.branch(is_tsp, b_get_ok, b_fail);

            b.switch_to_block(b_p0);
            let cp = b.const_int(TypeId::I8, b'P' as u128);
            let is_p = b.icmp(ICmpPred::Eq, b0_v, cp);
            b.branch(is_p, b_p1, b_fail);

            b.switch_to_block(b_p1);
            let co = b.const_int(TypeId::I8, b'O' as u128);
            let is_o = b.icmp(ICmpPred::Eq, b1_v, co);
            b.branch(is_o, b_p2, b_fail);

            b.switch_to_block(b_p2);
            let cs = b.const_int(TypeId::I8, b'S' as u128);
            let ct2 = b.const_int(TypeId::I8, b'T' as u128);
            let is_s = b.icmp(ICmpPred::Eq, b2_v, cs);
            let is_t2 = b.icmp(ICmpPred::Eq, b3_v, ct2);
            let is_st = b.binop(Opcode::And, InstFlags::NONE, is_s, is_t2);
            b.branch(is_st, b_post_ok, b_fail);

            b.switch_to_block(b_get_ok);
            let r1 = b.const_int(TypeId::I64, 1);
            b.ret(&[r1]);

            b.switch_to_block(b_post_ok);
            let r2 = b.const_int(TypeId::I64, 2);
            b.ret(&[r2]);

            b.switch_to_block(b_fail);
            let r0 = b.const_int(TypeId::I64, 0);
            b.ret(&[r0]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let mut eq_consts: Vec<u128> = Vec::new();
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::ICmp && inst.aux == ICmpPred::Eq as u16 {
                    let ops = f.inst_raw_operands(&inst);
                    if let Some((k, 32)) =
                        crate::passes::util::const_int_of(f, wz_ir::ValueId::new(ops[1]))
                    {
                        eq_consts.push(k);
                    }
                }
            }
        }
        let get_magic = u32::from_le_bytes(*b"GET ") as u128;
        let post_magic = u32::from_le_bytes(*b"POST") as u128;
        assert!(
            eq_consts.contains(&get_magic),
            "GET 4-byte chain must fold to single 32-bit compare 0x{get_magic:x}; got {eq_consts:?}"
        );
        assert!(
            eq_consts.contains(&post_magic),
            "POST 4-byte chain must fold to single 32-bit compare 0x{post_magic:x}; got {eq_consts:?}"
        );
    }

    #[test]
    fn folded_bit_tests_leave_no_block_behind() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let params = vec![TypeId::I64, TypeId::PTR];
        let fid = mb.declare_function("bits", params, vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [first, second, body, exit] = std::array::from_fn(|_| b.create_block());
        let (word, out) = (b.param(0), b.param(1));
        for (block, next, bit) in [(first, second, 46), (second, body, 41)] {
            b.switch_to_block(block);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let shift = b.const_int(TypeId::I64, bit);
            let shifted = b.binop(Opcode::LShr, InstFlags::NONE, word, shift);
            let bit = b.binop(Opcode::And, InstFlags::NONE, shifted, one);
            let is_unset = b.icmp(ICmpPred::Eq, bit, zero);
            b.branch(is_unset, next, exit);
        }
        b.switch_to_block(body);
        let seven = b.const_int(TypeId::I64, 7);
        b.store(out, seven, 8);
        b.jump(exit);
        b.switch_to_block(exit);
        let incoming = [(first, word), (second, word), (body, seven)];
        let (_, result) = b.phi(TypeId::I64, &incoming);
        b.ret(&[result]);
        b.finish();
        let mut module = mb.finish();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();
        assert_eq!(module.defined_func(fid).unwrap().blocks.len(), 3);
    }
}
