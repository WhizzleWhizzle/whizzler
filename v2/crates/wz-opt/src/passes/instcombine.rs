//! Instruction combining, forward known-bits analysis, algebraic peepholes,
//! power-of-two strength reduction, redundant cast elimination, and canonical
//! min/max recognition (`06-wz-opt.md` §3.5).

use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, ConstData, EhAux, FCmpPred, FuncEntry, Function,
    ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, mask_bits,
    match_immutable_rodata_identity_byte_load, read_immutable_rodata_le,
    read_immutable_rodata_le_at, resolve_immutable_rodata_slice, sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[path = "instcombine_mul.rs"]
mod mul_fold;
#[path = "instcombine_pack_fold.rs"]
mod pack_fold;
#[path = "instcombine_sub_fold.rs"]
mod sub_fold;

/// Forward known-bits algebraic peephole, strength-reduction, cast-simplification,
/// and min/max canonicalization pass.
pub struct InstCombinePass;

#[derive(Default)]
struct KnownBits {
    zero: Vec<u128>,
    one: Vec<u128>,
    /// `Ctz`/`Clz` instructions whose input is provably non-zero at the instruction's block
    /// via a dominating unique-predecessor branch guard (e.g. `br (bb == 0), exit, body`).
    nonzero_ctz_clz: rustc_hash::FxHashSet<InstId>,
}

/// Returns `true` if branch condition `cond` taking edge `taken_true` proves `x != 0`.
fn cond_proves_nonzero(func: &Function, mut cond: ValueId, mut taken_true: bool, x: ValueId) -> bool {
    for _ in 0..4 {
        let Some(cdef) = defining_inst(func, cond) else {
            return false;
        };
        if cdef.op == Opcode::Not {
            let Some(&inner) = func.inst_raw_operands(&cdef).first() else {
                return false;
            };
            cond = ValueId::new(inner);
            taken_true = !taken_true;
            continue;
        }
        if cdef.op != Opcode::ICmp {
            return false;
        }
        let Some(raw_pred) = ICmpPred::from_u16(cdef.aux) else {
            return false;
        };
        let cops = func.inst_raw_operands(&cdef);
        if cops.len() < 2 {
            return false;
        }
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (pred, rhs) = if cl == x {
            (raw_pred, cr)
        } else if cr == x {
            (swap_icmp_pred(raw_pred), cl)
        } else {
            return false;
        };
        let Some((c_raw, c_bits)) = const_int_of(func, rhs) else {
            return false;
        };
        let mask = mask_bits(u128::MAX, c_bits);
        let c_u = c_raw & mask;
        let eff_pred = if taken_true {
            pred
        } else {
            invert_icmp_pred(pred)
        };
        return match eff_pred {
            ICmpPred::Ne => c_u == 0,
            ICmpPred::Ugt => true,
            ICmpPred::Uge => c_u >= 1,
            ICmpPred::Sgt => sign_extend_bits(c_u, c_bits) >= 0,
            ICmpPred::Sge => sign_extend_bits(c_u, c_bits) >= 1,
            ICmpPred::Slt => sign_extend_bits(c_u, c_bits) <= 0,
            ICmpPred::Sle => sign_extend_bits(c_u, c_bits) < 0,
            _ => false,
        };
    }
    false
}

/// Checks whether SSA integer value `x` is provably non-zero at `bb` via a dominating
/// unique-predecessor `Branch` edge (e.g. `bb_hdr: br (x == 0), exit, body`).
fn is_known_nonzero_at_block(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    dom: &crate::analysis::DomTree,
    bb: BlockId,
    x: ValueId,
) -> bool {
    let mut cur = bb;
    for _ in 0..16 {
        let preds = cfg.preds(cur);
        if preds.len() == 1 {
            let p = preds[0];
            let term = func.blocks[p.index()].last_inst;
            if term.is_valid() && func.insts[term.index()].op == Opcode::Branch {
                let bops = func.inst_raw_operands(&func.insts[term.index()]);
                if bops.len() >= 3 {
                    let cond = ValueId::new(bops[0]);
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb != f_bb {
                        let taken = if cur == t_bb {
                            Some(true)
                        } else if cur == f_bb {
                            Some(false)
                        } else {
                            None
                        };
                        if let Some(taken_true) = taken
                            && cond_proves_nonzero(func, cond, taken_true, x)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        if cur == BlockId::new(0) {
            break;
        }
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom.is_invalid() || idom == cur {
            break;
        }
        cur = idom;
    }
    false
}

/// Returns `Some(hi)` (inclusive unsigned upper bound `x <= hi` at width `bits`) if branch
/// condition `cond` taking edge `taken_true` proves `x <= hi`.
fn cond_proves_uupper(
    func: &Function,
    mut cond: ValueId,
    mut taken_true: bool,
    x: ValueId,
    bits: u8,
    exclude_iid: InstId,
) -> Option<u128> {
    for _ in 0..4 {
        let vm = func.value_meta(cond)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let c_iid = InstId::new(vm.def);
        if c_iid == exclude_iid {
            return None;
        }
        let cdef = *func.insts.get(c_iid.index())?;
        if cdef.op == Opcode::Not {
            let &inner = func.inst_raw_operands(&cdef).first()?;
            cond = ValueId::new(inner);
            taken_true = !taken_true;
            continue;
        }
        if cdef.op != Opcode::ICmp {
            return None;
        }
        let raw_pred = ICmpPred::from_u16(cdef.aux)?;
        let cops = func.inst_raw_operands(&cdef);
        if cops.len() < 2 {
            return None;
        }
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (pred, rhs) = if cl == x {
            (raw_pred, cr)
        } else if cr == x {
            (swap_icmp_pred(raw_pred), cl)
        } else {
            return None;
        };
        let (c_raw, c_bits) = const_int_of(func, rhs)?;
        if c_bits != bits {
            return None;
        }
        let c_u = c_raw & mask_bits(u128::MAX, bits);
        let eff_pred = if taken_true {
            pred
        } else {
            invert_icmp_pred(pred)
        };
        return match eff_pred {
            ICmpPred::Ult => c_u.checked_sub(1),
            ICmpPred::Ule | ICmpPred::Eq => Some(c_u),
            _ => None,
        };
    }
    None
}

/// Folds an unsigned `ICmp(Ult|Ule|Ugt|Uge, lhs, C)` (or swapped) where `lhs` is `x` or
/// `Add(x, K)` when a dominating unique-predecessor branch proves `x <= hi` and `hi + K`
/// cannot wrap modulo `2^bits`.
#[allow(clippy::too_many_arguments)]
fn try_fold_icmp_by_dom_uupper(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    dom: &crate::analysis::DomTree,
    iid: InstId,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    op_ty: TypeId,
    bits: u8,
    mask: u128,
) -> Option<bool> {
    let (lhs, eff_pred, c_u) = if let Some((c_raw, c_bits)) = const_int_of(func, b)
        && c_bits == bits
    {
        (a, pred, c_raw & mask)
    } else if let Some((c_raw, c_bits)) = const_int_of(func, a)
        && c_bits == bits
    {
        (b, swap_icmp_pred(pred), c_raw & mask)
    } else {
        return None;
    };
    if !matches!(
        eff_pred,
        ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
    ) {
        return None;
    }

    // Match `lhs` as `Add(x, k_u)` (or `Add(k_u, x)`) with same bit width, or `x` with `k_u = 0`.
    let (x, k_u) = if let Some(ldef) = defining_inst(func, lhs)
        && ldef.op == Opcode::Add
    {
        let lops = func.inst_raw_operands(&ldef);
        if lops.len() >= 2 {
            let (l0, l1) = (ValueId::new(lops[0]), ValueId::new(lops[1]));
            if let Some((k_raw, k_bits)) = const_int_of(func, l1)
                && k_bits == bits
                && func.value_type(l0) == Some(op_ty)
            {
                (l0, k_raw & mask)
            } else if let Some((k_raw, k_bits)) = const_int_of(func, l0)
                && k_bits == bits
                && func.value_type(l1) == Some(op_ty)
            {
                (l1, k_raw & mask)
            } else {
                (lhs, 0)
            }
        } else {
            (lhs, 0)
        }
    } else {
        (lhs, 0)
    };

    let bb = func.inst_links[iid.index()].block;
    if bb.is_invalid() {
        return None;
    }
    let mut best_hi: Option<u128> = None;
    let mut cur = bb;
    for _ in 0..8 {
        let preds = cfg.preds(cur);
        if preds.len() == 1 {
            let p = preds[0];
            let term = func.blocks[p.index()].last_inst;
            if term.is_valid() && func.insts[term.index()].op == Opcode::Branch {
                let bops = func.inst_raw_operands(&func.insts[term.index()]);
                if bops.len() >= 3 {
                    let cond = ValueId::new(bops[0]);
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb != f_bb {
                        let taken = if cur == t_bb {
                            Some(true)
                        } else if cur == f_bb {
                            Some(false)
                        } else {
                            None
                        };
                        if let Some(taken_true) = taken
                            && let Some(hi) =
                                cond_proves_uupper(func, cond, taken_true, x, bits, iid)
                        {
                            best_hi = Some(best_hi.map_or(hi, |prev| prev.min(hi)));
                        }
                    }
                }
            }
        }
        if cur == BlockId::new(0) {
            break;
        }
        let Some(idom) = dom.idom(cur) else {
            break;
        };
        if idom.is_invalid() || idom == cur {
            break;
        }
        cur = idom;
    }

    let hi = best_hi?;
    // Require `hi + k_u <= mask` so `x + k_u` cannot wrap modulo `2^bits`, giving
    // exact range `lhs in [k_u, sum_hi]`.
    let sum_hi = hi.checked_add(k_u)?;
    if sum_hi > mask {
        return None;
    }
    match eff_pred {
        ICmpPred::Ult => {
            if sum_hi < c_u {
                Some(true)
            } else if c_u <= k_u {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ule => {
            if sum_hi <= c_u {
                Some(true)
            } else if c_u < k_u {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Uge => {
            if sum_hi < c_u {
                Some(false)
            } else if c_u <= k_u {
                Some(true)
            } else {
                None
            }
        }
        ICmpPred::Ugt => {
            if sum_hi <= c_u {
                Some(false)
            } else if c_u < k_u {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

impl KnownBits {
    fn recompute(
        &mut self,
        func: &Function,
        rpo: &[BlockId],
        cfg_dom: Option<(&crate::analysis::CfgInfo, &crate::analysis::DomTree)>,
        removed_vr: &[bool],
    ) {
        let n = func.values.len();
        self.zero.clear();
        self.zero.resize(n, 0);
        self.one.clear();
        self.one.resize(n, 0);
        self.nonzero_ctz_clz.clear();

        if let Some((cfg, dom)) = cfg_dom {
            for &bb in rpo {
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    if matches!(inst.op, Opcode::Ctz | Opcode::Clz)
                        && let Some(&x_raw) = func.inst_raw_operands(&inst).first()
                        && is_known_nonzero_at_block(func, cfg, dom, bb, ValueId::new(x_raw))
                    {
                        self.nonzero_ctz_clz.insert(iid);
                    }
                }
            }
        }

        // Seed from `value_ranges` metadata (skipping any entries invalidated earlier in this pass).
        for &(vid, range) in &func.value_ranges {
            if vid.is_valid()
                && vid.index() < n
                && !removed_vr.get(vid.index()).copied().unwrap_or(false)
                && let Some(bits) = func.values[vid.index()].ty.int_bits()
            {
                let (rz, ro) = known_bits_from_range(range.lo, range.hi, bits);
                self.merge_refine(vid, rz, ro, bits);
            }
        }

        // Forward monotone propagation in RPO order: 1 pass suffices on Phi-free CFGs;
        // 2nd pass runs only when Phis exist and pass 1 refined any bit.
        let has_phi = (1..func.blocks.len()).any(|bi| {
            let first = func.blocks[bi].first_inst;
            first.is_valid() && func.insts[first.index()].op == Opcode::Phi
        });
        let max_passes = if has_phi { 2 } else { 1 };
        for _ in 0..max_passes {
            let mut changed = false;
            for &bb in rpo {
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    let res = inst.result;
                    if res.is_invalid() || res.index() >= n {
                        continue;
                    }
                    let Some(bits) = func.values[res.index()].ty.int_bits() else {
                        continue;
                    };
                    let (nz, no) = self.eval_inst(func, iid, &inst, bits);
                    if self.merge_refine(res, nz, no, bits) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn eval_inst(&self, func: &Function, iid: InstId, inst: &Inst, bits: u8) -> (u128, u128) {
        let mask = mask_bits(u128::MAX, bits);
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstZero => (mask, 0),
            Opcode::ConstInt => {
                if let Some((c, _)) = const_int_of(func, inst.result) {
                    (mask & !c, c & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::And if ops.len() >= 2 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let (bz, bo) = self.get(ValueId::new(ops[1]), mask);
                ((az | bz) & mask, (ao & bo) & mask)
            }
            Opcode::Or if ops.len() >= 2 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let (bz, bo) = self.get(ValueId::new(ops[1]), mask);
                ((az & bz) & mask, (ao | bo) & mask)
            }
            Opcode::Xor if ops.len() >= 2 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let (bz, bo) = self.get(ValueId::new(ops[1]), mask);
                (((az & bz) | (ao & bo)) & mask, ((az & bo) | (ao & bz)) & mask)
            }
            Opcode::Not if !ops.is_empty() => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                (ao & mask, az & mask)
            }
            Opcode::Shl if ops.len() >= 2 => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if let Some((k, _)) = const_int_of(func, b)
                    && k < u128::from(bits)
                {
                    let shift = k as u32;
                    let (az, ao) = self.get(a, mask);
                    let low_zeros = if shift == 0 {
                        0
                    } else {
                        (1u128 << shift) - 1
                    };
                    (((az << shift) | low_zeros) & mask, (ao << shift) & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::LShr if ops.len() >= 2 => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if let Some((k, _)) = const_int_of(func, b)
                    && k < u128::from(bits)
                {
                    let shift = k as u32;
                    let (az, ao) = self.get(a, mask);
                    let high_zeros = mask & !(mask >> shift);
                    (((az >> shift) | high_zeros) & mask, (ao >> shift) & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::AShr if ops.len() >= 2 => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if let Some((k, _)) = const_int_of(func, b)
                    && k < u128::from(bits)
                {
                    let shift = k as u32;
                    let (az, ao) = self.get(a, mask);
                    let sign_bit = 1u128 << (bits - 1);
                    let high_mask = mask & !(mask >> shift);
                    let hz = if (az & sign_bit) != 0 { high_mask } else { 0 };
                    let ho = if (ao & sign_bit) != 0 { high_mask } else { 0 };
                    (((az >> shift) | hz) & mask, ((ao >> shift) | ho) & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::ZExt if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if let Some(src_w) = func.value_type(src).and_then(TypeId::int_bits) {
                    let src_mask = mask_bits(u128::MAX, src_w);
                    let (sz, so) = self.get(src, src_mask);
                    let high_zeros = mask & !src_mask;
                    ((sz | high_zeros) & mask, so & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::SExt if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if let Some(src_w) = func.value_type(src).and_then(TypeId::int_bits) {
                    let src_mask = mask_bits(u128::MAX, src_w);
                    let (sz, so) = self.get(src, src_mask);
                    let sign_bit = 1u128 << (src_w - 1);
                    let high_mask = mask & !src_mask;
                    let hz = if (sz & sign_bit) != 0 { high_mask } else { 0 };
                    let ho = if (so & sign_bit) != 0 { high_mask } else { 0 };
                    ((sz | hz) & mask, (so | ho) & mask)
                } else {
                    (0, 0)
                }
            }
            Opcode::Trunc if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                let (sz, so) = self.get(src, mask);
                (sz & mask, so & mask)
            }
            Opcode::Select if ops.len() >= 3 => {
                let (tz, to) = self.get(ValueId::new(ops[1]), mask);
                let (fz, fo) = self.get(ValueId::new(ops[2]), mask);
                ((tz & fz) & mask, (to & fo) & mask)
            }
            Opcode::Add if ops.len() >= 2 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let (bz, bo) = self.get(ValueId::new(ops[1]), mask);
                known_bits_add(az, ao, bz, bo, mask)
            }
            Opcode::Popcnt if !ops.is_empty() && bits >= 8 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let min_v = u128::from(ao.count_ones());
                let max_v = u128::from(((!az) & mask).count_ones());
                known_bits_from_range(min_v, max_v, bits)
            }
            Opcode::Ctz if !ops.is_empty() && bits >= 8 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let possible = (!az) & mask;
                let min_v = possible.trailing_zeros().min(u32::from(bits));
                let max_v = if ao != 0 {
                    ao.trailing_zeros().min(u32::from(bits) - 1)
                } else if self.nonzero_ctz_clz.contains(&iid) {
                    u32::from(bits) - 1
                } else {
                    u32::from(bits)
                };
                if min_v <= max_v {
                    known_bits_from_range(u128::from(min_v), u128::from(max_v), bits)
                } else {
                    (0, 0)
                }
            }
            Opcode::Clz if !ops.is_empty() && bits >= 8 => {
                let (az, ao) = self.get(ValueId::new(ops[0]), mask);
                let possible = (!az) & mask;
                let min_v = if possible == 0 {
                    u32::from(bits)
                } else {
                    u32::from(bits).saturating_sub(128 - possible.leading_zeros())
                };
                let max_v = if ao != 0 {
                    u32::from(bits).saturating_sub(128 - ao.leading_zeros())
                } else if self.nonzero_ctz_clz.contains(&iid) {
                    u32::from(bits) - 1
                } else {
                    u32::from(bits)
                };
                if min_v <= max_v {
                    known_bits_from_range(u128::from(min_v), u128::from(max_v), bits)
                } else {
                    (0, 0)
                }
            }
            Opcode::PtrToInt if !ops.is_empty() => (
                super::instcombine_nonnull::ptr_known_zero_low_bits(func, ValueId::new(ops[0]))
                    & mask,
                0,
            ),
            Opcode::Phi => {
                let mut z = mask;
                let mut o = mask;
                let mut any = false;
                func.for_each_phi_incoming(inst, |_, inc_v| {
                    let (iz, io) = self.get(inc_v, mask);
                    z &= iz;
                    o &= io;
                    any = true;
                });
                if any { (z, o) } else { (0, 0) }
            }
            _ => (0, 0),
        }
    }

    #[inline]
    fn ensure_len(&mut self, n: usize) {
        if self.zero.len() < n {
            self.zero.resize(n, 0);
            self.one.resize(n, 0);
        }
    }

    #[inline]
    fn set_const(&mut self, v: ValueId, val: u128, ty: TypeId) {
        if v.is_invalid() {
            return;
        }
        let Some(bits) = ty.int_bits() else {
            return;
        };
        self.ensure_len(v.index() + 1);
        let mask = mask_bits(u128::MAX, bits);
        let masked = val & mask;
        self.zero[v.index()] = mask & !masked;
        self.one[v.index()] = masked;
    }

    #[inline]
    fn clear_val(&mut self, v: ValueId) {
        if v.is_valid() && v.index() < self.zero.len() {
            self.zero[v.index()] = 0;
            self.one[v.index()] = 0;
        }
    }

    /// Incrementally refines known bits forward along `users` from `seed_iids` after a local
    /// rewrite, invoking `on_refined` for every user whose operand gained new known bits.
    fn propagate_from(
        &mut self,
        func: &Function,
        users: &[Vec<InstId>],
        seed_iids: &[InstId],
        on_refined: &mut impl FnMut(InstId),
    ) {
        self.ensure_len(func.values.len());
        let mut queue: Vec<InstId> = Vec::new();
        for &iid in seed_iids {
            if iid.is_valid()
                && iid.index() < func.insts.len()
                && func.inst_links[iid.index()].block.is_valid()
            {
                queue.push(iid);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let iid = queue[head];
            head += 1;
            if func.inst_links[iid.index()].block.is_invalid() {
                continue;
            }
            let inst = func.insts[iid.index()];
            let res = inst.result;
            if res.is_invalid() || res.index() >= self.zero.len() {
                continue;
            }
            let Some(bits) = func.values[res.index()].ty.int_bits() else {
                continue;
            };
            let (nz, no) = self.eval_inst(func, iid, &inst, bits);
            if self.merge_refine(res, nz, no, bits) && res.index() < users.len() {
                for &u_iid in &users[res.index()] {
                    if func.inst_links[u_iid.index()].block.is_valid() {
                        on_refined(u_iid);
                        queue.push(u_iid);
                    }
                }
            }
        }
    }

    #[inline]
    fn get(&self, v: ValueId, mask: u128) -> (u128, u128) {
        if v.is_invalid() || v.index() >= self.zero.len() {
            return (0, 0);
        }
        (self.zero[v.index()] & mask, self.one[v.index()] & mask)
    }

    fn merge_refine(&mut self, v: ValueId, nz: u128, no: u128, bits: u8) -> bool {
        let mask = mask_bits(u128::MAX, bits);
        let idx = v.index();
        let cand_z = (self.zero[idx] | nz) & mask;
        let cand_o = (self.one[idx] | no) & mask;
        // Defensive consistency: never allow conflicting known-zero and known-one bits.
        let conflict = cand_z & cand_o;
        let final_z = cand_z & !conflict;
        let final_o = cand_o & !conflict;
        if final_z != self.zero[idx] || final_o != self.one[idx] {
            self.zero[idx] = final_z;
            self.one[idx] = final_o;
            true
        } else {
            false
        }
    }
}

/// Computes `KnownBits` lazily on the first query and preserves it across rounds via
/// incremental propagation.
struct LazyKnownBits<'a> {
    kb: &'a mut KnownBits,
    computed: &'a mut bool,
    rpo: &'a [BlockId],
    cfg_dom: Option<(&'a crate::analysis::CfgInfo, &'a crate::analysis::DomTree)>,
    removed_vr: &'a [bool],
}

impl<'a> LazyKnownBits<'a> {
    #[inline]
    fn get(&mut self, func: &Function, v: ValueId, mask: u128) -> (u128, u128) {
        if !*self.computed {
            self.kb
                .recompute(func, self.rpo, self.cfg_dom, self.removed_vr);
            *self.computed = true;
        }
        self.kb.get(v, mask)
    }
}

fn known_bits_from_range(lo: u128, hi: u128, bits: u8) -> (u128, u128) {
    let mask = mask_bits(u128::MAX, bits);
    let lo = lo & mask;
    let hi = hi & mask;
    if lo > hi {
        return (0, 0);
    }
    let diff = lo ^ hi;
    let prefix_mask = if diff == 0 {
        u128::MAX
    } else {
        let lz = diff.leading_zeros();
        if lz == 0 {
            0
        } else {
            !((1u128 << (128 - lz)) - 1)
        }
    };
    ((!lo & prefix_mask) & mask, (lo & prefix_mask) & mask)
}

fn known_bits_add(az: u128, ao: u128, bz: u128, bo: u128, mask: u128) -> (u128, u128) {
    let possible_a = (!az) & mask;
    let possible_b = (!bz) & mask;
    let min_carry = (ao.wrapping_add(bo) ^ ao ^ bo) & mask;
    let max_carry = (possible_a.wrapping_add(possible_b) ^ possible_a ^ possible_b) & mask;
    let known_carry = !(min_carry ^ max_carry) & mask;
    let known_a = (az | ao) & mask;
    let known_b = (bz | bo) & mask;
    let known_res = known_a & known_b & known_carry;
    let sum = (ao ^ bo ^ min_carry) & mask;
    ((known_res & !sum) & mask, (known_res & sum) & mask)
}

enum Action {
    ReplaceWithValue(ValueId),
    ReplaceWithConst(TypeId, u128),
    RewriteBinary {
        op: Opcode,
        flags: InstFlags,
        lhs: ValueId,
        rhs_const: u128,
        ty: TypeId,
    },
    RewriteBinaryVals {
        op: Opcode,
        flags: InstFlags,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Rewrites `Select(c, false, other)` -> `And(!c, other)` or `Select(c, other, true)`
    /// -> `Or(!c, other)`, inverting same-block `ICmp` directly to feed ARM64 `ccmp`.
    RewriteInvertedCondBinop {
        op: Opcode,
        cond: ValueId,
        other: ValueId,
    },
    RewriteUnary {
        op: Opcode,
        src: ValueId,
    },
    RewriteICmp {
        pred: ICmpPred,
        lhs: ValueId,
        rhs: ValueId,
    },
    RewriteICmpConst {
        pred: ICmpPred,
        lhs: ValueId,
        rhs_const: u128,
        op_ty: TypeId,
    },
    /// Rewrites `And`/`Or` of two constant-bound `ICmp`s into `ICmp(Ule|Ugt, Sub(x, lo), span)`.
    RewriteRangeCheck {
        x: ValueId,
        op_ty: TypeId,
        lo: u128,
        span: u128,
        pred: ICmpPred,
    },
    /// Rewrites `FCmp(Olt|Ogt|Uge|Ule, FAbs(x), +inf)` into `ICmp(Ult|Uge, Shl(Bitcast(x), 1), thresh)`.
    RewriteFloatIsFinite {
        x: ValueId,
        int_ty: TypeId,
        threshold: u128,
        pred: ICmpPred,
    },
    /// Rewrites contiguous little-endian `Or`-pack of `VecExtractLane(vec, 0..N)` covering
    /// the low 64 bits of a `V128_*` vector into `VecExtractLane(Bitcast(vec, V128_I64), 0)`.
    RewriteVecPackLo64 {
        vec: ValueId,
    },
    /// Rewrites `Or(FCmp(Oeq, x, +inf), FCmp(Oeq, x, -inf))` into `FCmp(Oeq, FAbs(x), +inf)`.
    RewriteFloatIsInf {
        x: ValueId,
        fty: TypeId,
        pos_inf: ValueId,
    },
    RewriteMemcpyToConstStore {
        dst: ValueId,
        ty: TypeId,
        val_bits: u128,
    },
    RewriteMemcpyToConstStores2 {
        dst: ValueId,
        off2: u32,
        ty1: TypeId,
        val1: u128,
        ty2: TypeId,
        val2: u128,
    },
    RewriteMemcpyToConstStoresWords {
        dst: ValueId,
        words: Vec<u64>,
    },
    RewriteShiftedMaskICmp {
        pred: ICmpPred,
        x: ValueId,
        op_ty: TypeId,
        lsb: u32,
        width_mask: u128,
        shifted_cmp: u128,
    },
    LowerMemcmpEqZero {
        p1: ValueId,
        p2: ValueId,
        len: usize,
        res_ty: TypeId,
    },
    /// Combines SWAR `((a & !x) | (b & !(x ^ C)) | ...) & M` (with `(C & M) == 0`)
    /// into `(((a | b | ...) & !x) | unmatched_or) & M`.
    FoldSwarNotMask {
        matched_terms: Vec<ValueId>,
        unmatched_terms: Vec<ValueId>,
        x: ValueId,
        existing_not_x: Option<ValueId>,
        mask: u128,
        ty: TypeId,
    },
    CanonicalizeMinMax {
        cmp_id: InstId,
        new_pred: ICmpPred,
        new_t: ValueId,
        new_f: ValueId,
    },
    RewriteSelect {
        cond: ValueId,
        t_val: ValueId,
        f_val: ValueId,
    },
    /// Strength-reduces constant `I32` `UDiv`/`URem` into magic multiply + shift (skipped under `-Oz`).
    RewriteUDivMagicI32 {
        lhs: ValueId,
        mult: u64,
        shift: u32,
        is_rem: bool,
        divisor: u32,
    },
}

#[derive(Default)]
struct LazyUsers {
    lists: Vec<Vec<InstId>>,
    built: bool,
}

impl LazyUsers {
    #[inline]
    fn reset(&mut self) {
        self.built = false;
    }

    fn get_or_build(&mut self, func: &Function) -> &mut Vec<Vec<InstId>> {
        if !self.built {
            for v in &mut self.lists {
                v.clear();
            }
            let n = func.values.len();
            if self.lists.len() < n {
                self.lists.resize_with(n, Vec::new);
            }
            for bi in 0..func.blocks.len() {
                let mut iid = func.blocks[bi].first_inst;
                while iid.is_valid() {
                    let next = func.inst_links[iid.index()].next;
                    let inst = func.insts[iid.index()];
                    for_each_inst_value_use(func, &inst, |v| {
                        record_user(&mut self.lists, v, iid);
                    });
                    iid = next;
                }
            }
            self.built = true;
        }
        &mut self.lists
    }

    fn trim(&mut self) {
        for v in &mut self.lists {
            v.clear();
        }
        self.built = false;
        if self.lists.len() > 4096 {
            self.lists.truncate(4096);
            self.lists.shrink_to_fit();
        }
    }
}

#[derive(Default)]
struct InstCombineScratch {
    kb_storage: KnownBits,
    users: LazyUsers,
    seen_stamp: Vec<u32>,
    use_stamp: u32,
    removed_vr: Vec<bool>,
    cur_dirty: Vec<InstId>,
    next_dirty: Vec<InstId>,
    dirty_stamp: Vec<u32>,
    cur_dirty_stamp: u32,
    touched_buf: Vec<InstId>,
    sibling_vals_buf: Vec<ValueId>,
}

impl InstCombineScratch {
    fn reset_and_trim(&mut self) {
        self.users.trim();
        self.removed_vr.clear();
        self.cur_dirty.clear();
        self.next_dirty.clear();
        self.touched_buf.clear();
        self.sibling_vals_buf.clear();
        self.kb_storage.nonzero_ctz_clz.clear();

        const MAX_KEEP: usize = 8192;
        if self.kb_storage.zero.capacity() > MAX_KEEP {
            self.kb_storage.zero = Vec::new();
            self.kb_storage.one = Vec::new();
        }
        if self.seen_stamp.capacity() > MAX_KEEP {
            self.seen_stamp = Vec::new();
            self.use_stamp = 0;
        }
        if self.dirty_stamp.capacity() > MAX_KEEP {
            self.dirty_stamp = Vec::new();
            self.cur_dirty_stamp = 0;
        }
        if self.removed_vr.capacity() > MAX_KEEP {
            self.removed_vr = Vec::new();
        }
        if self.cur_dirty.capacity() > MAX_KEEP {
            self.cur_dirty = Vec::new();
        }
        if self.next_dirty.capacity() > MAX_KEEP {
            self.next_dirty = Vec::new();
        }
    }
}

std::thread_local! {
    static INSTCOMBINE_SCRATCH_TLS: std::cell::RefCell<InstCombineScratch> =
        std::cell::RefCell::new(InstCombineScratch::default());
}

struct InstCombineScratchGuard(Option<InstCombineScratch>);

impl InstCombineScratchGuard {
    #[inline]
    fn take() -> Self {
        let s = INSTCOMBINE_SCRATCH_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self(Some(s))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut InstCombineScratch {
        self.0.as_mut().unwrap()
    }
}

impl Drop for InstCombineScratchGuard {
    fn drop(&mut self) {
        if let Some(mut s) = self.0.take() {
            s.reset_and_trim();
            INSTCOMBINE_SCRATCH_TLS.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
}

#[inline]
fn has_any_combinable_inst(func: &Function, has_module: bool) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            let matched = match inst.op {
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::UDiv
                | Opcode::URem
                | Opcode::SDiv
                | Opcode::SRem
                | Opcode::And
                | Opcode::Or
                | Opcode::Not
                | Opcode::Xor
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::ExtractResult
                | Opcode::PtrToInt
                | Opcode::IntToPtr
                | Opcode::Bitcast
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::ICmp
                | Opcode::FCmp
                | Opcode::Select => true,
                Opcode::PtrOffset => sub_fold::cancelled_ptr_offset(func, inst).is_some(),
                Opcode::Memcpy => !inst.flags.contains(InstFlags::VOLATILE),
                Opcode::Load => {
                    has_module && !inst.flags.contains(InstFlags::VOLATILE)
                }
                Opcode::Call => has_module,
                _ => false,
            };
            if matched {
                return true;
            }
        }
    }
    false
}

impl FunctionPass for InstCombinePass {
    fn name(&self) -> &'static str {
        "instcombine"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        // Avoid computing `CfgInfo` on multi-block functions that have zero combinable opcodes.
        if func.blocks.len() > 1
            && !analyses.has_cfg()
            && !has_any_combinable_inst(func, module.is_some())
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let ptr_int_ty = if cfg.target.target.pointer_bytes() == 4 {
            TypeId::I32
        } else {
            TypeId::I64
        };
        let opt_level = cfg.level;
        let is_little_endian = matches!(
            cfg.target.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        );

        let single_rpo = [BlockId::new(0)];
        let need_dom = func.blocks.len() > 1
            && matches!(
                cfg.level,
                wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
            )
            && (0..func.blocks.len()).any(|bi| {
                func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    let inst = &func.insts[iid.index()];
                    if matches!(inst.op, Opcode::Ctz | Opcode::Clz) {
                        return true;
                    }
                    if inst.op == Opcode::ICmp
                        && matches!(
                            ICmpPred::from_u16(inst.aux),
                            Some(ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge)
                        )
                    {
                        let ops = func.inst_raw_operands(inst);
                        if ops.len() >= 2 {
                            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                            let other = if const_int_of(func, b).is_some() {
                                Some(a)
                            } else if const_int_of(func, a).is_some() {
                                Some(b)
                            } else {
                                None
                            };
                            if let Some(lhs) = other
                                && defining_inst(func, lhs)
                                    .is_some_and(|d| d.op == Opcode::Add)
                            {
                                return true;
                            }
                        }
                    }
                    false
                })
            });
        let (rpo, cfg_dom): (
            &[BlockId],
            Option<(&crate::analysis::CfgInfo, &crate::analysis::DomTree)>,
        ) = if func.blocks.len() == 1 {
            (&single_rpo, None)
        } else if need_dom {
            let (c, d) = analyses.cfg_and_dom(func);
            (c.rpo(), Some((c, d)))
        } else {
            (analyses.cfg(func).rpo(), None)
        };
        let (mut any_changed, mut has_i8_icmp, mut has_fp_load, mut has_int_bc) = (false, false, false, false);
        let mut kb_computed = false;

        let mut scratch_guard = InstCombineScratchGuard::take();
        let scratch = scratch_guard.get_mut();
        scratch.users.reset();
        scratch.removed_vr.clear();
        scratch.cur_dirty.clear();
        scratch.next_dirty.clear();
        scratch.touched_buf.clear();
        scratch.sibling_vals_buf.clear();

        let InstCombineScratch {
            kb_storage,
            users,
            seen_stamp,
            use_stamp,
            removed_vr,
            cur_dirty,
            next_dirty,
            dirty_stamp,
            cur_dirty_stamp,
            touched_buf,
            sibling_vals_buf,
        } = scratch;

        // Defer `func.value_ranges.retain(...)` across all unlinks/mutations in this pass
        // and scrub once at the end in O(R) instead of O(D * R).
        let has_value_ranges = !func.value_ranges.is_empty();
        let mut any_removed_vr = false;

        for round in 0..4 {
            let mut round_changed = false;
            *cur_dirty_stamp = cur_dirty_stamp.wrapping_add(1);
            if *cur_dirty_stamp == 0 {
                dirty_stamp.fill(0);
                *cur_dirty_stamp = 1;
            }
            let round_dirty_stamp = *cur_dirty_stamp;
            next_dirty.clear();

            // Helper closure to process a single candidate instruction `iid`.
            let mut process_inst = |func: &mut Function,
                                    iid: InstId,
                                    kb_storage: &mut KnownBits,
                                    kb_computed: &mut bool,
                                    users: &mut LazyUsers,
                                    seen_stamp: &mut Vec<u32>,
                                    use_stamp: &mut u32,
                                    removed_vr: &mut Vec<bool>,
                                    any_removed_vr: &mut bool,
                                    next_dirty: &mut Vec<InstId>,
                                    dirty_stamp: &mut Vec<u32>|
             -> bool {
                if func.inst_links[iid.index()].block.is_invalid() {
                    return false;
                }
                let inst = func.insts[iid.index()];
                let action = {
                    let mut kb = LazyKnownBits {
                        kb: kb_storage,
                        computed: kb_computed,
                        rpo,
                        cfg_dom,
                        removed_vr,
                    };
                    try_combine_inst(
                        func,
                        module,
                        &mut kb,
                        users,
                        seen_stamp,
                        use_stamp,
                        ptr_int_ty,
                        is_little_endian,
                        opt_level,
                        iid,
                        &inst,
                    )
                };
                let Some(action) = action else {
                    return false;
                };

                // Record operands whose sibling users may newly become combinable when this
                // instruction is unlinked or rewritten (use-count / lane-0-only patterns).
                sibling_vals_buf.clear();
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(def) = defining_inst(func, v)
                        && matches!(
                            def.op,
                            Opcode::ICmp
                                | Opcode::Sub
                                | Opcode::Call
                                | Opcode::AddOverflow
                                | Opcode::SubOverflow
                                | Opcode::MulOverflow
                        )
                    {
                        sibling_vals_buf.push(v);
                    }
                });

                let push_dirty = |target_iid: InstId,
                                  next_dirty: &mut Vec<InstId>,
                                  dirty_stamp: &mut Vec<u32>| {
                    let idx = target_iid.index();
                    if idx >= dirty_stamp.len() {
                        dirty_stamp.resize(idx + 1, 0);
                    }
                    if dirty_stamp[idx] != round_dirty_stamp {
                        dirty_stamp[idx] = round_dirty_stamp;
                        next_dirty.push(target_iid);
                    }
                };

                let mark_removed_vr = |v: ValueId,
                                       removed_vr: &mut Vec<bool>,
                                       any_removed_vr: &mut bool| {
                    if has_value_ranges && v.is_valid() {
                        let idx = v.index();
                        if idx >= removed_vr.len() {
                            removed_vr.resize(idx + 1, false);
                        }
                        removed_vr[idx] = true;
                        *any_removed_vr = true;
                    }
                };

                let u = users.get_or_build(func);
                touched_buf.clear();

                match action {
                    Action::ReplaceWithValue(rep) => {
                        let old = inst.result;
                        replace_all_uses_with_users(func, u, old, rep, touched_buf);
                        mark_removed_vr(old, removed_vr, any_removed_vr);
                        func.unlink_inst(iid);
                        for &u_iid in touched_buf.iter() {
                            push_dirty(u_iid, next_dirty, dirty_stamp);
                        }
                        if *kb_computed && !touched_buf.is_empty() {
                            kb_storage.propagate_from(func, u, touched_buf, &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::ReplaceWithConst(ty, bits) => {
                        let old = inst.result;
                        let cval = insert_const_int_before(func, iid, ty, bits);
                        if *kb_computed {
                            kb_storage.set_const(cval, bits, ty);
                        }
                        replace_all_uses_with_users(func, u, old, cval, touched_buf);
                        mark_removed_vr(old, removed_vr, any_removed_vr);
                        func.unlink_inst(iid);
                        for &u_iid in touched_buf.iter() {
                            push_dirty(u_iid, next_dirty, dirty_stamp);
                        }
                        if *kb_computed && !touched_buf.is_empty() {
                            kb_storage.propagate_from(func, u, touched_buf, &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::RewriteBinary {
                        op,
                        flags,
                        lhs,
                        rhs_const,
                        ty,
                    } => {
                        let cval = insert_const_int_before(func, iid, ty, rhs_const);
                        if *kb_computed {
                            kb_storage.set_const(cval, rhs_const, ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[lhs.raw(), cval.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = op;
                        slot.flags = flags;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, lhs, iid);
                        record_user(u, cval, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &[iid], &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::RewriteBinaryVals {
                        op,
                        flags,
                        lhs,
                        rhs,
                    } => {
                        let (ops_start, ops_len) =
                            func.push_operands(&[lhs.raw(), rhs.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = op;
                        slot.flags = flags;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, lhs, iid);
                        record_user(u, rhs, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &[iid], &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::RewriteInvertedCondBinop { op, cond, other } => {
                        let cur_bb = func.inst_links[iid.index()].block;
                        let inv_val = match func.value_meta(cond).filter(|m| !m.flags.contains(ValueFlags::IS_PARAM)) {
                            Some(m) if (m.def as usize) < func.insts.len()
                                && func.inst_links[m.def as usize].block == cur_bb
                                && func.insts[m.def as usize].op == Opcode::ICmp
                                && func.inst_raw_operands(&func.insts[m.def as usize]).len() >= 2
                                && ICmpPred::from_u16(func.insts[m.def as usize].aux).is_some() =>
                            {
                                let pred = ICmpPred::from_u16(func.insts[m.def as usize].aux).unwrap();
                                let cops: Vec<u32> = func.inst_raw_operands(&func.insts[m.def as usize])[..2].to_vec();
                                let v = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
                                let (os, ol) = func.push_operands(&cops);
                                let new_iid = func.insert_inst_before(iid, Inst { op: Opcode::ICmp, flags: InstFlags::NONE, result: v, ops_start: os, ops_len: ol, aux: invert_icmp_pred(pred) as u16 });
                                func.values[v.index()].def = new_iid.raw();
                                record_user(u, ValueId::new(cops[0]), new_iid);
                                record_user(u, ValueId::new(cops[1]), new_iid);
                                push_dirty(new_iid, next_dirty, dirty_stamp);
                                v
                            }
                            _ => {
                                let v = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
                                let (os, ol) = func.push_operands(&[cond.raw()]);
                                let new_iid = func.insert_inst_before(iid, Inst { op: Opcode::Not, flags: InstFlags::NONE, result: v, ops_start: os, ops_len: ol, aux: 0 });
                                func.values[v.index()].def = new_iid.raw();
                                record_user(u, cond, new_iid);
                                push_dirty(new_iid, next_dirty, dirty_stamp);
                                v
                            }
                        };
                        let (ops_start, ops_len) = func.push_operands(&[inv_val.raw(), other.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = op;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, inv_val, iid);
                        record_user(u, other, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &[iid], &mut |ref_iid| push_dirty(ref_iid, next_dirty, dirty_stamp));
                        }
                    }
                    Action::RewriteUnary { op, src } => {
                        let (ops_start, ops_len) = func.push_operands(&[src.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = op;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, src, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &[iid], &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::RewriteICmp { pred, lhs, rhs } => {
                        let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), rhs.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::ICmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = pred as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, lhs, iid);
                        record_user(u, rhs, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                    Action::RewriteICmpConst {
                        pred,
                        lhs,
                        rhs_const,
                        op_ty,
                    } => {
                        let cval = insert_const_int_before(func, iid, op_ty, rhs_const);
                        if *kb_computed && op_ty.is_int() {
                            kb_storage.set_const(cval, rhs_const, op_ty);
                        }
                        let (ops_start, ops_len) = func.push_operands(&[lhs.raw(), cval.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::ICmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = pred as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, lhs, iid);
                        record_user(u, cval, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                    Action::RewriteRangeCheck {
                        x,
                        op_ty,
                        lo,
                        span,
                        pred,
                    } => {
                        let lo_c = insert_const_int_before(func, iid, op_ty, lo);
                        if *kb_computed {
                            kb_storage.set_const(lo_c, lo, op_ty);
                        }
                        let next_inst_id = func.insts.len() as u32;
                        let sub_val = func.alloc_value(next_inst_id, op_ty, ValueFlags::NONE);
                        let (sub_ops_start, sub_ops_len) =
                            func.push_operands(&[x.raw(), lo_c.raw()]);
                        let sub_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::Sub,
                                flags: InstFlags::NONE,
                                result: sub_val,
                                ops_start: sub_ops_start,
                                ops_len: sub_ops_len,
                                aux: 0,
                            },
                        );
                        func.values[sub_val.index()].def = sub_iid.raw();
                        record_user(u, x, sub_iid);
                        record_user(u, lo_c, sub_iid);
                        let span_c = insert_const_int_before(func, iid, op_ty, span);
                        if *kb_computed {
                            kb_storage.set_const(span_c, span, op_ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[sub_val.raw(), span_c.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::ICmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = pred as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, sub_val, iid);
                        record_user(u, span_c, iid);
                        push_dirty(sub_iid, next_dirty, dirty_stamp);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &[sub_iid, iid], &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::RewriteFloatIsFinite {
                        x,
                        int_ty,
                        threshold,
                        pred,
                    } => {
                        let next_bc_id = func.insts.len() as u32;
                        let bc_val = func.alloc_value(next_bc_id, int_ty, ValueFlags::NONE);
                        let (bc_start, bc_len) = func.push_operands(&[x.raw()]);
                        let bc_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::Bitcast,
                                flags: InstFlags::NONE,
                                result: bc_val,
                                ops_start: bc_start,
                                ops_len: bc_len,
                                aux: 0,
                            },
                        );
                        func.values[bc_val.index()].def = bc_iid.raw();
                        record_user(u, x, bc_iid);

                        let one_c = insert_const_int_before(func, iid, int_ty, 1);
                        if *kb_computed {
                            kb_storage.set_const(one_c, 1, int_ty);
                        }
                        let next_shl_id = func.insts.len() as u32;
                        let shl_val = func.alloc_value(next_shl_id, int_ty, ValueFlags::NONE);
                        let (shl_start, shl_len) =
                            func.push_operands(&[bc_val.raw(), one_c.raw()]);
                        let shl_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::Shl,
                                flags: InstFlags::NONE,
                                result: shl_val,
                                ops_start: shl_start,
                                ops_len: shl_len,
                                aux: 0,
                            },
                        );
                        func.values[shl_val.index()].def = shl_iid.raw();
                        record_user(u, bc_val, shl_iid);
                        record_user(u, one_c, shl_iid);

                        let thresh_c = insert_const_int_before(func, iid, int_ty, threshold);
                        if *kb_computed {
                            kb_storage.set_const(thresh_c, threshold, int_ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[shl_val.raw(), thresh_c.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::ICmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = pred as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, shl_val, iid);
                        record_user(u, thresh_c, iid);

                        push_dirty(bc_iid, next_dirty, dirty_stamp);
                        push_dirty(shl_iid, next_dirty, dirty_stamp);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(
                                func,
                                u,
                                &[bc_iid, shl_iid, iid],
                                &mut |ref_iid| {
                                    push_dirty(ref_iid, next_dirty, dirty_stamp);
                                },
                            );
                        }
                    }
                    Action::RewriteVecPackLo64 { vec } => {
                        let bc_val = if let Some(vdef) = defining_inst(func, vec)
                            && vdef.op == Opcode::Bitcast
                            && let Some(&orig_raw) = func.inst_raw_operands(&vdef).first()
                            && func.value_type(ValueId::new(orig_raw)) == Some(TypeId::V128_I64)
                        {
                            ValueId::new(orig_raw)
                        } else {
                            let next_bc_id = func.insts.len() as u32;
                            let bv =
                                func.alloc_value(next_bc_id, TypeId::V128_I64, ValueFlags::NONE);
                            let (bc_start, bc_len) = func.push_operands(&[vec.raw()]);
                            let bc_iid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::Bitcast,
                                    flags: InstFlags::NONE,
                                    result: bv,
                                    ops_start: bc_start,
                                    ops_len: bc_len,
                                    aux: 0,
                                },
                            );
                            func.values[bv.index()].def = bc_iid.raw();
                            record_user(u, vec, bc_iid);
                            push_dirty(bc_iid, next_dirty, dirty_stamp);
                            bv
                        };
                        let (ops_start, ops_len) = func.push_operands(&[bc_val.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::VecExtractLane;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, bc_val, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                    Action::RewriteSelect { cond, t_val, f_val } => {
                        let (ops_start, ops_len) =
                            func.push_operands(&[cond.raw(), t_val.raw(), f_val.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::Select;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, cond, iid);
                        record_user(u, t_val, iid);
                        record_user(u, f_val, iid);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                    Action::RewriteUDivMagicI32 {
                        lhs,
                        mult,
                        shift,
                        is_rem,
                        divisor,
                    } => {
                        let est_z = func.insts.len() as u32;
                        let z64 = func.alloc_value(est_z, TypeId::I64, ValueFlags::NONE);
                        let (zs, zl) = func.push_operands(&[lhs.raw()]);
                        let z_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::ZExt,
                                flags: InstFlags::NONE,
                                result: z64,
                                ops_start: zs,
                                ops_len: zl,
                                aux: 0,
                            },
                        );
                        func.values[z64.index()].def = z_iid.raw();
                        record_user(u, lhs, z_iid);

                        let mc = insert_const_int_before(func, iid, TypeId::I64, u128::from(mult));
                        if *kb_computed {
                            kb_storage.set_const(mc, u128::from(mult), TypeId::I64);
                        }
                        let est_p = func.insts.len() as u32;
                        let prod = func.alloc_value(est_p, TypeId::I64, ValueFlags::NONE);
                        let (ps, pl) = func.push_operands(&[z64.raw(), mc.raw()]);
                        let p_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::Mul,
                                flags: InstFlags::NUW,
                                result: prod,
                                ops_start: ps,
                                ops_len: pl,
                                aux: 0,
                            },
                        );
                        func.values[prod.index()].def = p_iid.raw();
                        record_user(u, z64, p_iid);
                        record_user(u, mc, p_iid);

                        let sh_bits = u128::from(32 + shift);
                        let shc = insert_const_int_before(func, iid, TypeId::I64, sh_bits);
                        if *kb_computed {
                            kb_storage.set_const(shc, sh_bits, TypeId::I64);
                        }
                        let est_q64 = func.insts.len() as u32;
                        let q64 = func.alloc_value(est_q64, TypeId::I64, ValueFlags::NONE);
                        let (qs, ql) = func.push_operands(&[prod.raw(), shc.raw()]);
                        let q64_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::LShr,
                                flags: InstFlags::NONE,
                                result: q64,
                                ops_start: qs,
                                ops_len: ql,
                                aux: 0,
                            },
                        );
                        func.values[q64.index()].def = q64_iid.raw();
                        record_user(u, prod, q64_iid);
                        record_user(u, shc, q64_iid);

                        if !is_rem {
                            let (ts, tl) = func.push_operands(&[q64.raw()]);
                            let slot = &mut func.insts[iid.index()];
                            slot.op = Opcode::Trunc;
                            slot.flags = InstFlags::NONE;
                            slot.aux = 0;
                            slot.ops_start = ts;
                            slot.ops_len = tl;
                            record_user(u, q64, iid);
                            push_dirty(iid, next_dirty, dirty_stamp);
                            if *kb_computed {
                                kb_storage.propagate_from(
                                    func,
                                    u,
                                    &[z_iid, p_iid, q64_iid, iid],
                                    &mut |ref_iid| {
                                        push_dirty(ref_iid, next_dirty, dirty_stamp);
                                    },
                                );
                            }
                        } else {
                            let est_q32 = func.insts.len() as u32;
                            let q32 = func.alloc_value(est_q32, TypeId::I32, ValueFlags::NONE);
                            let (ts, tl) = func.push_operands(&[q64.raw()]);
                            let q32_iid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::Trunc,
                                    flags: InstFlags::NONE,
                                    result: q32,
                                    ops_start: ts,
                                    ops_len: tl,
                                    aux: 0,
                                },
                            );
                            func.values[q32.index()].def = q32_iid.raw();
                            record_user(u, q64, q32_iid);

                            let dc = insert_const_int_before(
                                func,
                                iid,
                                TypeId::I32,
                                u128::from(divisor),
                            );
                            if *kb_computed {
                                kb_storage.set_const(dc, u128::from(divisor), TypeId::I32);
                            }
                            let est_m32 = func.insts.len() as u32;
                            let m32 = func.alloc_value(est_m32, TypeId::I32, ValueFlags::NONE);
                            let (ms, ml) = func.push_operands(&[q32.raw(), dc.raw()]);
                            let m32_iid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::Mul,
                                    flags: InstFlags::NONE,
                                    result: m32,
                                    ops_start: ms,
                                    ops_len: ml,
                                    aux: 0,
                                },
                            );
                            func.values[m32.index()].def = m32_iid.raw();
                            record_user(u, q32, m32_iid);
                            record_user(u, dc, m32_iid);

                            let (ss, sl) = func.push_operands(&[lhs.raw(), m32.raw()]);
                            let slot = &mut func.insts[iid.index()];
                            slot.op = Opcode::Sub;
                            slot.flags = InstFlags::NONE;
                            slot.aux = 0;
                            slot.ops_start = ss;
                            slot.ops_len = sl;
                            record_user(u, lhs, iid);
                            record_user(u, m32, iid);
                            push_dirty(iid, next_dirty, dirty_stamp);
                            if *kb_computed {
                                kb_storage.propagate_from(
                                    func,
                                    u,
                                    &[z_iid, p_iid, q64_iid, q32_iid, m32_iid, iid],
                                    &mut |ref_iid| {
                                        push_dirty(ref_iid, next_dirty, dirty_stamp);
                                    },
                                );
                            }
                        }
                    }
                    Action::RewriteFloatIsInf { x, fty, pos_inf } => {
                        let next_fabs_id = func.insts.len() as u32;
                        let fabs_val = func.alloc_value(next_fabs_id, fty, ValueFlags::NONE);
                        let (fabs_start, fabs_len) = func.push_operands(&[x.raw()]);
                        let fabs_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::FAbs,
                                flags: InstFlags::NONE,
                                result: fabs_val,
                                ops_start: fabs_start,
                                ops_len: fabs_len,
                                aux: 0,
                            },
                        );
                        func.values[fabs_val.index()].def = fabs_iid.raw();
                        record_user(u, x, fabs_iid);

                        let (ops_start, ops_len) =
                            func.push_operands(&[fabs_val.raw(), pos_inf.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::FCmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = FCmpPred::Oeq as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, fabs_val, iid);
                        record_user(u, pos_inf, iid);
                        push_dirty(fabs_iid, next_dirty, dirty_stamp);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                    Action::RewriteMemcpyToConstStore { dst, ty, val_bits } => {
                        let cval = insert_const_int_before(func, iid, ty, val_bits);
                        if *kb_computed {
                            kb_storage.set_const(cval, val_bits, ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[dst.raw(), cval.raw(), 1]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::Store;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, dst, iid);
                        record_user(u, cval, iid);
                    }
                    Action::RewriteMemcpyToConstStores2 {
                        dst,
                        off2,
                        ty1,
                        val1,
                        ty2,
                        val2,
                    } => {
                        let cval1 = insert_const_int_before(func, iid, ty1, val1);
                        if *kb_computed {
                            kb_storage.set_const(cval1, val1, ty1);
                        }
                        let (s1_start, s1_len) =
                            func.push_operands(&[dst.raw(), cval1.raw(), 1]);
                        let s1_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::Store,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: s1_start,
                                ops_len: s1_len,
                                aux: 0,
                            },
                        );
                        record_user(u, dst, s1_iid);
                        record_user(u, cval1, s1_iid);

                        let off_v = insert_const_int_before(func, iid, ptr_int_ty, u128::from(off2));
                        if *kb_computed {
                            kb_storage.set_const(off_v, u128::from(off2), ptr_int_ty);
                        }
                        let est_p = func.insts.len() as u32;
                        let dst2 = func.alloc_value(est_p, TypeId::PTR, ValueFlags::NONE);
                        let (p_start, p_len) = func.push_operands(&[dst.raw(), off_v.raw()]);
                        let p_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::PtrOffset,
                                flags: InstFlags::NONE,
                                result: dst2,
                                ops_start: p_start,
                                ops_len: p_len,
                                aux: 0,
                            },
                        );
                        func.values[dst2.index()].def = p_iid.raw();
                        record_user(u, dst, p_iid);
                        record_user(u, off_v, p_iid);

                        let cval2 = insert_const_int_before(func, iid, ty2, val2);
                        if *kb_computed {
                            kb_storage.set_const(cval2, val2, ty2);
                        }
                        let (s2_start, s2_len) =
                            func.push_operands(&[dst2.raw(), cval2.raw(), 1]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::Store;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = s2_start;
                        slot.ops_len = s2_len;
                        record_user(u, dst2, iid);
                        record_user(u, cval2, iid);
                    }
                    Action::RewriteMemcpyToConstStoresWords { dst, words } => {
                        let last_idx = words.len() - 1;
                        let mut created_stores = Vec::with_capacity(words.len() * 2);
                        for (wi, &word) in words.iter().enumerate() {
                            let off_bytes = (wi * 8) as u128;
                            let ptr = if wi == 0 {
                                dst
                            } else {
                                let off_v =
                                    insert_const_int_before(func, iid, ptr_int_ty, off_bytes);
                                if *kb_computed {
                                    kb_storage.set_const(off_v, off_bytes, ptr_int_ty);
                                }
                                let est_p = func.insts.len() as u32;
                                let p_val = func.alloc_value(est_p, TypeId::PTR, ValueFlags::NONE);
                                let (p_start, p_len) = func.push_operands(&[dst.raw(), off_v.raw()]);
                                let p_iid = func.insert_inst_before(
                                    iid,
                                    Inst {
                                        op: Opcode::PtrOffset,
                                        flags: InstFlags::NONE,
                                        result: p_val,
                                        ops_start: p_start,
                                        ops_len: p_len,
                                        aux: 0,
                                    },
                                );
                                func.values[p_val.index()].def = p_iid.raw();
                                record_user(u, dst, p_iid);
                                record_user(u, off_v, p_iid);
                                created_stores.push(p_iid);
                                p_val
                            };
                            let cval =
                                insert_const_int_before(func, iid, TypeId::I64, u128::from(word));
                            if *kb_computed {
                                kb_storage.set_const(cval, u128::from(word), TypeId::I64);
                            }
                            if wi < last_idx {
                                let (s_start, s_len) =
                                    func.push_operands(&[ptr.raw(), cval.raw(), 1]);
                                let s_iid = func.insert_inst_before(
                                    iid,
                                    Inst {
                                        op: Opcode::Store,
                                        flags: InstFlags::NONE,
                                        result: ValueId::INVALID,
                                        ops_start: s_start,
                                        ops_len: s_len,
                                        aux: 0,
                                    },
                                );
                                record_user(u, ptr, s_iid);
                                record_user(u, cval, s_iid);
                                created_stores.push(s_iid);
                            } else {
                                let (s_start, s_len) =
                                    func.push_operands(&[ptr.raw(), cval.raw(), 1]);
                                let slot = &mut func.insts[iid.index()];
                                slot.op = Opcode::Store;
                                slot.flags = InstFlags::NONE;
                                slot.aux = 0;
                                slot.ops_start = s_start;
                                slot.ops_len = s_len;
                                record_user(u, ptr, iid);
                                record_user(u, cval, iid);
                                created_stores.push(iid);
                            }
                        }
                        for &c_iid in &created_stores {
                            push_dirty(c_iid, next_dirty, dirty_stamp);
                        }
                    }
                    Action::RewriteShiftedMaskICmp {
                        pred,
                        x,
                        op_ty,
                        lsb,
                        width_mask,
                        shifted_cmp,
                    } => {
                        let (base_for_and, shr_iid_opt) = if lsb == 0 {
                            (x, None)
                        } else {
                            let lsb_c = insert_const_int_before(func, iid, op_ty, u128::from(lsb));
                            if *kb_computed {
                                kb_storage.set_const(lsb_c, u128::from(lsb), op_ty);
                            }
                            let next_shr_id = func.insts.len() as u32;
                            let shr_val = func.alloc_value(next_shr_id, op_ty, ValueFlags::NONE);
                            let (shr_start, shr_len) = func.push_operands(&[x.raw(), lsb_c.raw()]);
                            let shr_iid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::LShr,
                                    flags: InstFlags::NONE,
                                    result: shr_val,
                                    ops_start: shr_start,
                                    ops_len: shr_len,
                                    aux: 0,
                                },
                            );
                            func.values[shr_val.index()].def = shr_iid.raw();
                            record_user(u, x, shr_iid);
                            record_user(u, lsb_c, shr_iid);
                            (shr_val, Some(shr_iid))
                        };

                        let wmask_c = insert_const_int_before(func, iid, op_ty, width_mask);
                        if *kb_computed {
                            kb_storage.set_const(wmask_c, width_mask, op_ty);
                        }
                        let next_and_id = func.insts.len() as u32;
                        let and_val = func.alloc_value(next_and_id, op_ty, ValueFlags::NONE);
                        let (and_start, and_len) =
                            func.push_operands(&[base_for_and.raw(), wmask_c.raw()]);
                        let and_iid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::And,
                                flags: InstFlags::NONE,
                                result: and_val,
                                ops_start: and_start,
                                ops_len: and_len,
                                aux: 0,
                            },
                        );
                        func.values[and_val.index()].def = and_iid.raw();
                        record_user(u, base_for_and, and_iid);
                        record_user(u, wmask_c, and_iid);

                        let scmp_c = insert_const_int_before(func, iid, op_ty, shifted_cmp);
                        if *kb_computed {
                            kb_storage.set_const(scmp_c, shifted_cmp, op_ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[and_val.raw(), scmp_c.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::ICmp;
                        slot.flags = InstFlags::NONE;
                        slot.aux = pred as u16;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, and_val, iid);
                        record_user(u, scmp_c, iid);

                        if let Some(shr_iid) = shr_iid_opt {
                            push_dirty(shr_iid, next_dirty, dirty_stamp);
                        }
                        push_dirty(and_iid, next_dirty, dirty_stamp);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            let mut prop = Vec::with_capacity(3);
                            if let Some(shr_iid) = shr_iid_opt {
                                prop.push(shr_iid);
                            }
                            prop.push(and_iid);
                            prop.push(iid);
                            kb_storage.propagate_from(func, u, &prop, &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::LowerMemcmpEqZero {
                        p1,
                        p2,
                        len,
                        res_ty,
                    } => {
                        let old = inst.result;
                        let (final_val, created) = lower_memcmp_eq_zero_before(
                            func,
                            module,
                            iid,
                            p1,
                            p2,
                            len,
                            res_ty,
                            ptr_int_ty,
                            u,
                            if *kb_computed {
                                Some(&mut *kb_storage)
                            } else {
                                None
                            },
                        );
                        replace_all_uses_with_users(func, u, old, final_val, touched_buf);
                        mark_removed_vr(old, removed_vr, any_removed_vr);
                        func.unlink_inst(iid);
                        for &c_iid in &created {
                            push_dirty(c_iid, next_dirty, dirty_stamp);
                        }
                        for &u_iid in touched_buf.iter() {
                            push_dirty(u_iid, next_dirty, dirty_stamp);
                        }
                        if *kb_computed {
                            kb_storage.propagate_from(func, u, &created, &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                            if !touched_buf.is_empty() {
                                kb_storage.propagate_from(func, u, touched_buf, &mut |ref_iid| {
                                    push_dirty(ref_iid, next_dirty, dirty_stamp);
                                });
                            }
                        }
                    }
                    Action::FoldSwarNotMask {
                        matched_terms,
                        unmatched_terms,
                        x,
                        existing_not_x,
                        mask,
                        ty,
                    } => {
                        let mut created: Vec<InstId> = Vec::with_capacity(
                            matched_terms.len() + unmatched_terms.len() + 3,
                        );
                        let mut acc = matched_terms[0];
                        for &t in &matched_terms[1..] {
                            let est = func.insts.len() as u32;
                            let ov = func.alloc_value(est, ty, ValueFlags::NONE);
                            let (o_start, o_len) = func.push_operands(&[acc.raw(), t.raw()]);
                            let oiid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::Or,
                                    flags: InstFlags::NONE,
                                    result: ov,
                                    ops_start: o_start,
                                    ops_len: o_len,
                                    aux: 0,
                                },
                            );
                            func.values[ov.index()].def = oiid.raw();
                            record_user(u, acc, oiid);
                            record_user(u, t, oiid);
                            created.push(oiid);
                            acc = ov;
                        }
                        let not_x = match existing_not_x {
                            Some(nx) => nx,
                            None => {
                                let est = func.insts.len() as u32;
                                let nv = func.alloc_value(est, ty, ValueFlags::NONE);
                                let (n_start, n_len) = func.push_operands(&[x.raw()]);
                                let niid = func.insert_inst_before(
                                    iid,
                                    Inst {
                                        op: Opcode::Not,
                                        flags: InstFlags::NONE,
                                        result: nv,
                                        ops_start: n_start,
                                        ops_len: n_len,
                                        aux: 0,
                                    },
                                );
                                func.values[nv.index()].def = niid.raw();
                                record_user(u, x, niid);
                                created.push(niid);
                                nv
                            }
                        };
                        let est_m = func.insts.len() as u32;
                        let masked = func.alloc_value(est_m, ty, ValueFlags::NONE);
                        let (m_start, m_len) = func.push_operands(&[acc.raw(), not_x.raw()]);
                        let miid = func.insert_inst_before(
                            iid,
                            Inst {
                                op: Opcode::And,
                                flags: InstFlags::NONE,
                                result: masked,
                                ops_start: m_start,
                                ops_len: m_len,
                                aux: 0,
                            },
                        );
                        func.values[masked.index()].def = miid.raw();
                        record_user(u, acc, miid);
                        record_user(u, not_x, miid);
                        created.push(miid);

                        let mut combined = masked;
                        for &ut in &unmatched_terms {
                            let est = func.insts.len() as u32;
                            let ov = func.alloc_value(est, ty, ValueFlags::NONE);
                            let (o_start, o_len) = func.push_operands(&[combined.raw(), ut.raw()]);
                            let oiid = func.insert_inst_before(
                                iid,
                                Inst {
                                    op: Opcode::Or,
                                    flags: InstFlags::NONE,
                                    result: ov,
                                    ops_start: o_start,
                                    ops_len: o_len,
                                    aux: 0,
                                },
                            );
                            func.values[ov.index()].def = oiid.raw();
                            record_user(u, combined, oiid);
                            record_user(u, ut, oiid);
                            created.push(oiid);
                            combined = ov;
                        }

                        let mask_c = insert_const_int_before(func, iid, ty, mask);
                        if *kb_computed {
                            kb_storage.set_const(mask_c, mask, ty);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[combined.raw(), mask_c.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.op = Opcode::And;
                        slot.flags = InstFlags::NONE;
                        slot.aux = 0;
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, combined, iid);
                        record_user(u, mask_c, iid);

                        for &c_iid in &created {
                            push_dirty(c_iid, next_dirty, dirty_stamp);
                        }
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                        if *kb_computed {
                            created.push(iid);
                            kb_storage.propagate_from(func, u, &created, &mut |ref_iid| {
                                push_dirty(ref_iid, next_dirty, dirty_stamp);
                            });
                        }
                    }
                    Action::CanonicalizeMinMax {
                        cmp_id,
                        new_pred,
                        new_t,
                        new_f,
                    } => {
                        let cmp_val = func.insts[cmp_id.index()].result;
                        // Re-verify exact current live use count right before mutating `cmp_id` in-place.
                        if count_live_uses_with_users(func, u, seen_stamp, use_stamp, cmp_val) != 1
                        {
                            return false;
                        }
                        func.insts[cmp_id.index()].aux = new_pred as u16;
                        mark_removed_vr(cmp_val, removed_vr, any_removed_vr);
                        if *kb_computed {
                            kb_storage.clear_val(cmp_val);
                        }
                        let (ops_start, ops_len) =
                            func.push_operands(&[cmp_val.raw(), new_t.raw(), new_f.raw()]);
                        let slot = &mut func.insts[iid.index()];
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                        record_user(u, cmp_val, iid);
                        record_user(u, new_t, iid);
                        record_user(u, new_f, iid);
                        push_dirty(cmp_id, next_dirty, dirty_stamp);
                        push_dirty(iid, next_dirty, dirty_stamp);
                        if inst.result.is_valid() && inst.result.index() < u.len() {
                            for &u_iid in &u[inst.result.index()] {
                                if func.inst_links[u_iid.index()].block.is_valid() {
                                    push_dirty(u_iid, next_dirty, dirty_stamp);
                                }
                            }
                        }
                    }
                }

                // Enqueue sibling users of use-count-sensitive operands, and re-enqueue
                // defining `Call` instructions (e.g. `memcmp` whose users simplified to `== 0`).
                for &sv in sibling_vals_buf.iter() {
                    if sv.is_valid() && sv.index() < u.len() {
                        if let Some(meta) = func.value_meta(sv)
                            && !meta.flags.contains(ValueFlags::IS_PARAM)
                            && (meta.def as usize) < func.insts.len()
                            && func.inst_links[meta.def as usize].block.is_valid()
                            && func.insts[meta.def as usize].op == Opcode::Call
                        {
                            push_dirty(InstId::new(meta.def), next_dirty, dirty_stamp);
                        }
                        for &sib_iid in &u[sv.index()] {
                            if sib_iid != iid && func.inst_links[sib_iid.index()].block.is_valid() {
                                push_dirty(sib_iid, next_dirty, dirty_stamp);
                            }
                        }
                    }
                }

                true
            };

            if round == 0 {
                for &bb in rpo {
                    let mut cur = func.blocks[bb.index()].first_inst;
                    while cur.is_valid() {
                        let (iid, next) = (cur, func.inst_links[cur.index()].next);
                        cur = next;
                        { let inst = func.insts[iid.index()]; if inst.op == Opcode::ICmp && !has_i8_icmp && func.inst_raw_operands(&inst).first().and_then(|&w| func.value_type(ValueId::new(w))) == Some(TypeId::I8) { has_i8_icmp = true; } else if !has_fp_load && ((inst.op == Opcode::Load && matches!(func.value_type(inst.result), Some(TypeId::F32 | TypeId::F64))) || (inst.op == Opcode::Store && func.inst_raw_operands(&inst).get(1).and_then(|&w| func.value_type(ValueId::new(w))).is_some_and(|t| matches!(t, TypeId::F32 | TypeId::F64)))) { has_fp_load = true; } else if inst.op == Opcode::Bitcast && !has_int_bc && matches!(func.value_type(inst.result), Some(TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64)) { has_int_bc = true; } }
                        if process_inst(
                            func,
                            iid,
                            kb_storage,
                            &mut kb_computed,
                            users,
                            seen_stamp,
                            use_stamp,
                            removed_vr,
                            &mut any_removed_vr,
                            next_dirty,
                            dirty_stamp,
                        ) {
                            round_changed = true;
                            any_changed = true;
                        }
                    }
                }
            } else {
                for &iid in cur_dirty.iter() {
                    if process_inst(
                        func,
                        iid,
                        kb_storage,
                        &mut kb_computed,
                        users,
                        seen_stamp,
                        use_stamp,
                        removed_vr,
                        &mut any_removed_vr,
                        next_dirty,
                        dirty_stamp,
                    ) {
                        round_changed = true;
                        any_changed = true;
                    }
                }
            }

            if !round_changed || next_dirty.is_empty() {
                analyses.note_fixpoint_reached();
                break;
            }
            std::mem::swap(cur_dirty, next_dirty);
        }

        if any_removed_vr {
            func.value_ranges.retain(|&(v, _)| {
                v.is_invalid() || v.index() >= removed_vr.len() || !removed_vr[v.index()]
            });
        }

        if super::instcombine_pred::run(func) { any_changed = true; }
        if ((has_i8_icmp || any_changed) && pack_fold::widen_subword_range_checks(func)) | (((has_fp_load && has_int_bc) || any_changed) && pack_fold::fold_float_load_int_bitcasts(func)) | pack_fold::fold_small_slot_memcpy_loads(func) | pack_fold::fold_sub_lowbit_to_blsr(func) { any_changed = true; }
        if any_changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH).union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_combine_inst(
    func: &Function,
    module: Option<&Module>,
    kb: &mut LazyKnownBits<'_>,
    users: &mut LazyUsers,
    seen_stamp: &mut Vec<u32>,
    use_stamp: &mut u32,
    ptr_int_ty: TypeId,
    is_little_endian: bool,
    opt_level: wz_target::OptLevel,
    iid: InstId,
    inst: &Inst,
) -> Option<Action> {
    if inst.op == Opcode::Memcpy {
        if inst.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        let m = module?;
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 4 {
            return None;
        }
        let dst = ValueId::new(ops[0]);
        let src = ValueId::new(ops[1]);
        let (len, _) = const_int_of(func, ValueId::new(ops[2]))?;
        match len {
            1 => {
                let val_bits = read_immutable_rodata_le(func, m, src, 1)?;
                return Some(Action::RewriteMemcpyToConstStore {
                    dst,
                    ty: TypeId::I8,
                    val_bits,
                });
            }
            2 => {
                let val_bits = read_immutable_rodata_le(func, m, src, 2)?;
                return Some(Action::RewriteMemcpyToConstStore {
                    dst,
                    ty: TypeId::I16,
                    val_bits,
                });
            }
            4 => {
                let val_bits = read_immutable_rodata_le(func, m, src, 4)?;
                return Some(Action::RewriteMemcpyToConstStore {
                    dst,
                    ty: TypeId::I32,
                    val_bits,
                });
            }
            8 => {
                let val_bits = read_immutable_rodata_le(func, m, src, 8)?;
                return Some(Action::RewriteMemcpyToConstStore {
                    dst,
                    ty: TypeId::I64,
                    val_bits,
                });
            }
            3 => {
                let val1 = read_immutable_rodata_le_at(func, m, src, 0, 2)?;
                let val2 = read_immutable_rodata_le_at(func, m, src, 2, 1)?;
                return Some(Action::RewriteMemcpyToConstStores2 {
                    dst,
                    off2: 2,
                    ty1: TypeId::I16,
                    val1,
                    ty2: TypeId::I8,
                    val2,
                });
            }
            5..=7 => {
                let off2 = (len as usize) - 4;
                let val1 = read_immutable_rodata_le_at(func, m, src, 0, 4)?;
                let val2 = read_immutable_rodata_le_at(func, m, src, off2, 4)?;
                return Some(Action::RewriteMemcpyToConstStores2 {
                    dst,
                    off2: off2 as u32,
                    ty1: TypeId::I32,
                    val1,
                    ty2: TypeId::I32,
                    val2,
                });
            }
            9..=16 => {
                let off2 = (len as usize) - 8;
                let val1 = read_immutable_rodata_le_at(func, m, src, 0, 8)?;
                let val2 = read_immutable_rodata_le_at(func, m, src, off2, 8)?;
                return Some(Action::RewriteMemcpyToConstStores2 {
                    dst,
                    off2: off2 as u32,
                    ty1: TypeId::I64,
                    val1,
                    ty2: TypeId::I64,
                    val2,
                });
            }
            17..=128 if len % 8 == 0 && crate::analysis::ptr_base_slot(func, dst).is_some() => {
                let byte_len = len as usize;
                let slice = resolve_immutable_rodata_slice(func, m, src, 0, byte_len)?;
                let mut words = Vec::with_capacity(byte_len / 8);
                for chunk in slice.as_chunks::<8>().0 {
                    words.push(u64::from_le_bytes(*chunk));
                }
                return Some(Action::RewriteMemcpyToConstStoresWords { dst, words });
            }
            _ => return None,
        }
    }

    if inst.op == Opcode::Call {
        return try_lower_memcmp_call(func, module, users, inst);
    }

    if inst.result.is_invalid() {
        return None;
    }
    let res_ty = func.value_type(inst.result)?;
    let ops = func.inst_raw_operands(inst);
    if inst.flags != InstFlags::NONE
        && matches!(
            inst.op,
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl | Opcode::LShr | Opcode::AShr
        )
        && let &[a, b] = ops
        && let Some(bits) = res_ty.int_bits()
        && let Some((va, _)) = const_int_of(func, ValueId::new(a))
        && let Some((vb, _)) = const_int_of(func, ValueId::new(b))
        && let Some(value) = super::sccp::fold_int_constants(inst.op, inst.flags, va, vb, bits)
    {
        return Some(Action::ReplaceWithConst(res_ty, value));
    }

    match inst.op {
        Opcode::Add if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let ca = const_int_of(func, a).map(|(c, _)| c);
            let cb = const_int_of(func, b).map(|(c, _)| c);
            if let (Some(va), Some(vb)) = (ca, cb)
                && inst.flags == InstFlags::NONE
            {
                return Some(Action::ReplaceWithConst(
                    res_ty,
                    mask_bits(va.wrapping_add(vb), bits),
                ));
            }
            if cb == Some(0) {
                return Some(Action::ReplaceWithValue(a));
            }
            if ca == Some(0) {
                return Some(Action::ReplaceWithValue(b));
            }
            if let Some(x) = sub_fold::cancelled_sub(func, a, b) {
                return Some(Action::ReplaceWithValue(x));
            }
            // Safe `(x + c1) + c2 -> x + (c1 + c2)` constant-outermost reassociation:
            // excludes loop-carried `Phi` sums in the same block and preserves wide arena
            // base offsets (`|c1| > 4096`) separate from small struct field offsets (`|c2| <= 4096`).
            if let Some((inner_x, c1, c2)) =
                match_nested_const_binop(func, Opcode::Add, a, b, ca, cb)
            {
                let cur_bb = func.inst_links[iid.index()].block;
                let is_loop_carried_phi = defining_inst(func, inner_x).is_some_and(|d| {
                    d.op == Opcode::Phi
                        && func
                            .value_meta(inner_x)
                            .is_some_and(|m| func.inst_links[m.def as usize].block == cur_bb)
                });
                let c1_s = sign_extend_bits(c1, bits);
                let c2_s = sign_extend_bits(c2, bits);
                let separates_arena_and_field = c1_s.abs() > 4096 && c2_s.abs() <= 4096;
                if !is_loop_carried_phi && !separates_arena_and_field {
                    let combined = mask_bits(c1.wrapping_add(c2), bits);
                    if combined == 0 {
                        return Some(Action::ReplaceWithValue(inner_x));
                    }
                    return Some(Action::RewriteBinary {
                        op: Opcode::Add,
                        flags: InstFlags::NONE,
                        lhs: inner_x,
                        rhs_const: combined,
                        ty: res_ty,
                    });
                }
            }
            // Canonicalize `Add(a, b) -> Or(a, b)` when known-bits prove zero overlapping
            // possible-1 bits (e.g. `(x & 0xff) + ((y & 0xff) << 8)`), unlocking byte-reassembly
            // and bitmask folds.
            if ca.is_none() && cb.is_none() {
                let mask = mask_bits(u128::MAX, bits);
                let (az, _) = kb.get(func, a, mask);
                let (bz, _) = kb.get(func, b, mask);
                if ((!az) & (!bz) & mask) == 0 {
                    return Some(Action::RewriteBinaryVals {
                        op: Opcode::Or,
                        flags: InstFlags::NONE,
                        lhs: a,
                        rhs: b,
                    });
                }
            }
            None
        }
        Opcode::Sub if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let ca = const_int_of(func, a).map(|(c, _)| c);
            let cb = const_int_of(func, b).map(|(c, _)| c);
            if let (Some(va), Some(vb)) = (ca, cb)
                && inst.flags == InstFlags::NONE
            {
                return Some(Action::ReplaceWithConst(
                    res_ty,
                    mask_bits(va.wrapping_sub(vb), bits),
                ));
            }
            if cb == Some(0) {
                return Some(Action::ReplaceWithValue(a));
            }
            if a == b {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            // `all_ones - x` (i.e. `(-1) - x`) never overflows and equals bitwise `Not(x)`.
            let mask = mask_bits(u128::MAX, bits);
            if ca == Some(mask) {
                if let Some(vb) = cb {
                    return Some(Action::ReplaceWithConst(res_ty, (!vb) & mask));
                }
                return Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: b,
                });
            }
            // `x - (x & C) -> x & (!C)` (exact bitwise identity with zero borrow, e.g.
            // `x - (x & 7) -> x & !7`).
            if bits <= 64
                && let Some(b_inst) = defining_inst(func, b)
                && b_inst.op == Opcode::And
            {
                let b_ops = func.inst_raw_operands(&b_inst);
                if b_ops.len() == 2 {
                    let b0 = ValueId::new(b_ops[0]);
                    let b1 = ValueId::new(b_ops[1]);
                    let and_mask = if b0 == a {
                        const_int_of(func, b1).map(|(c, _)| c)
                    } else if b1 == a {
                        const_int_of(func, b0).map(|(c, _)| c)
                    } else {
                        None
                    };
                    if let Some(c) = and_mask {
                        return Some(Action::RewriteBinary {
                            op: Opcode::And,
                            flags: InstFlags::NONE,
                            lhs: a,
                            rhs_const: (!c) & mask,
                            ty: res_ty,
                        });
                    }
                }
            }
            // `(x + y) - x -> y` and `(x + y) - y -> x` (exact in two's complement).
            if let Some(meta) = func.value_meta(a)
                && !meta.flags.contains(ValueFlags::IS_PARAM)
                && let Some(a_inst) = func.insts.get(meta.def as usize)
                && a_inst.op == Opcode::Add
            {
                let a_ops = func.inst_raw_operands(a_inst);
                if a_ops.len() >= 2 {
                    let x = ValueId::new(a_ops[0]);
                    let y = ValueId::new(a_ops[1]);
                    if x == b {
                        return Some(Action::ReplaceWithValue(y));
                    }
                    if y == b {
                        return Some(Action::ReplaceWithValue(x));
                    }
                }
            }
            if let Some(act) = sub_fold::fold_sub_identities(func, res_ty, bits, a, b) {
                return Some(act);
            }
            // `ptrtoint(ptr_offset(base, off)) - ptrtoint(base) -> off` (slice `end - start`
            // emitted by `as_ptr_range()` / `Vec::extend_from_slice`), and constant-offset
            // difference `ptrtoint(ptr_offset(base, c1)) - ptrtoint(ptr_offset(base, c2)) -> c1 - c2`.
            if let (Some(a_inst), Some(b_inst)) = (defining_inst(func, a), defining_inst(func, b))
                && a_inst.op == Opcode::PtrToInt
                && b_inst.op == Opcode::PtrToInt
            {
                let a_ptr = ValueId::new(*func.inst_raw_operands(&a_inst).first()?);
                let b_ptr = ValueId::new(*func.inst_raw_operands(&b_inst).first()?);
                if let Some(po_a) = defining_inst(func, a_ptr)
                    && po_a.op == Opcode::PtrOffset
                {
                    let po_a_ops = func.inst_raw_operands(&po_a);
                    if po_a_ops.len() >= 2 {
                        let base_a = ValueId::new(po_a_ops[0]);
                        let off_a = ValueId::new(po_a_ops[1]);
                        if base_a == b_ptr && func.value_type(off_a) == Some(res_ty) {
                            return Some(Action::ReplaceWithValue(off_a));
                        }
                        if let Some(po_b) = defining_inst(func, b_ptr)
                            && po_b.op == Opcode::PtrOffset
                        {
                            let po_b_ops = func.inst_raw_operands(&po_b);
                            if po_b_ops.len() >= 2
                                && ValueId::new(po_b_ops[0]) == base_a
                                && let (Some((ca_off, _)), Some((cb_off, _))) = (
                                    const_int_of(func, off_a),
                                    const_int_of(func, ValueId::new(po_b_ops[1])),
                                )
                            {
                                return Some(Action::ReplaceWithConst(
                                    res_ty,
                                    mask_bits(ca_off.wrapping_sub(cb_off), bits),
                                ));
                            }
                        }
                    }
                }
            }
            None
        }
        Opcode::PtrOffset => sub_fold::cancelled_ptr_offset(func, inst).map(Action::ReplaceWithValue),
        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
            let m = module?;
            let byte_len: usize = match res_ty {
                TypeId::I1 | TypeId::I8 => 1,
                TypeId::I16 => 2,
                TypeId::I32 => 4,
                TypeId::I64 => 8,
                TypeId::PTR => m.target.pointer_bytes(),
                _ => return None,
            };
            let ptr = ValueId::new(ops[0]);
            if let Some(mut val) = read_immutable_rodata_le(func, m, ptr, byte_len) {
                if res_ty == TypeId::PTR {
                    return (val == 0).then_some(Action::ReplaceWithConst(TypeId::PTR, 0));
                }
                if res_ty == TypeId::I1 { val &= 1; }
                return Some(Action::ReplaceWithConst(res_ty, val));
            }
            if res_ty == TypeId::I8
                && let Some(idx_v) = match_immutable_rodata_identity_byte_load(func, m, ptr)
            {
                let idx_ty = func.value_type(idx_v)?;
                if idx_ty == TypeId::I8 { return Some(Action::ReplaceWithValue(idx_v)); }
                if idx_ty.int_bits().is_some_and(|b| b > 8) {
                    return Some(Action::RewriteUnary { op: Opcode::Trunc, src: idx_v });
                }
            }
            None
        }
        Opcode::Mul if res_ty.is_int() => {
            mul_fold::fold(func, inst, res_ty, users, seen_stamp, use_stamp)
        }
        Opcode::UDiv if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let cb = const_int_of(func, b).map(|(c, _)| c)?;
            if cb == 1 {
                return Some(Action::ReplaceWithValue(a));
            }
            if let Some((x, keep_mask)) = super::instcombine_nonnull::fold_exact_udiv_mul(func, inst.flags, a, cb, bits) {
                return Some(match keep_mask {
                    None => Action::ReplaceWithValue(x),
                    Some(m) => Action::RewriteBinary { op: Opcode::And, flags: InstFlags::NONE, lhs: x, rhs_const: m, ty: res_ty },
                });
            }
            if cb.is_power_of_two() {
                let k = cb.trailing_zeros();
                if k >= 1 && k < u32::from(bits) {
                    return Some(Action::RewriteBinary {
                        op: Opcode::LShr,
                        flags: InstFlags::NONE,
                        lhs: a,
                        rhs_const: u128::from(k),
                        ty: res_ty,
                    });
                }
            }
            // Strength-reduce non-power-of-two constant `I32` `UDiv` to magic multiply + shift
            // under speed profiles (`Default`/`Aggressive`), skipped under `-Os`/`-Oz` (`MinSize`).
            if res_ty == TypeId::I32
                && !crate::optimize_for_size(opt_level)
                && matches!(
                    opt_level,
                    wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
                )
                && cb >= 3
                && let Ok(d) = u32::try_from(cb)
                && let Some((mult, shift)) = compute_udiv_magic_u32(d)
            {
                return Some(Action::RewriteUDivMagicI32 {
                    lhs: a,
                    mult,
                    shift,
                    is_rem: false,
                    divisor: d,
                });
            }
            None
        }
        Opcode::URem if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let cb = const_int_of(func, b).map(|(c, _)| c)?;
            if cb == 1 {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            if cb.is_power_of_two() {
                let k = cb.trailing_zeros();
                if k >= 1 && k < u32::from(bits) {
                    return Some(Action::RewriteBinary {
                        op: Opcode::And,
                        flags: InstFlags::NONE,
                        lhs: a,
                        rhs_const: cb - 1,
                        ty: res_ty,
                    });
                }
            }
            if res_ty == TypeId::I32
                && !crate::optimize_for_size(opt_level)
                && matches!(
                    opt_level,
                    wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
                )
                && cb >= 3
                && let Ok(d) = u32::try_from(cb)
                && let Some((mult, shift)) = compute_udiv_magic_u32(d)
            {
                return Some(Action::RewriteUDivMagicI32 {
                    lhs: a,
                    mult,
                    shift,
                    is_rem: true,
                    divisor: d,
                });
            }
            None
        }
        Opcode::SDiv if res_ty.is_int() && ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(1) {
                return Some(Action::ReplaceWithValue(a));
            }
            None
        }
        Opcode::SRem if res_ty.is_int() && ops.len() >= 2 => {
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(1) {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            None
        }
        Opcode::And if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let ca = const_int_of(func, a).map(|(c, _)| c);
            let cb = const_int_of(func, b).map(|(c, _)| c);
            if let (Some(va), Some(vb)) = (ca, cb) {
                return Some(Action::ReplaceWithConst(res_ty, (va & vb) & mask));
            }
            if cb == Some(0) || ca == Some(0) {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            if cb == Some(mask) || a == b {
                return Some(Action::ReplaceWithValue(a));
            }
            if ca == Some(mask) {
                return Some(Action::ReplaceWithValue(b));
            }
            // Known-bits mask elimination.
            if let Some(m) = cb {
                let (az, _) = kb.get(func, a, mask);
                if (m & (!az & mask)) == 0 {
                    return Some(Action::ReplaceWithConst(res_ty, 0));
                }
                if ((!m & mask) & (!az & mask)) == 0 {
                    return Some(Action::ReplaceWithValue(a));
                }
            }
            if let Some(m) = ca {
                let (bz, _) = kb.get(func, b, mask);
                if (m & (!bz & mask)) == 0 {
                    return Some(Action::ReplaceWithConst(res_ty, 0));
                }
                if ((!m & mask) & (!bz & mask)) == 0 {
                    return Some(Action::ReplaceWithValue(b));
                }
            }
            // Nested constant mask collapse: `And(And(x, C1), C2) -> And(x, C1 & C2)`.
            if let Some((inner_x, c1, c2)) = match_nested_const_binop(func, Opcode::And, a, b, ca, cb) {
                return Some(Action::RewriteBinary {
                    op: Opcode::And,
                    flags: InstFlags::NONE,
                    lhs: inner_x,
                    rhs_const: (c1 & c2) & mask,
                    ty: res_ty,
                });
            }
            // Range-check fold on `i1` (unsigned & signed `And` pairs) + boolean consensus.
            if res_ty == TypeId::I1 {
                if let Some(act) = try_fold_icmp_range(func, false, a, b) {
                    return Some(act);
                }
                if let Some(act) = try_fold_i1_and_or(func, false, a, b) {
                    return Some(act);
                }
            }
            // `And(AShr(x, k), low_mask) -> LShr(x, k)` + SWAR `skip_to_escape` combine.
            if bits >= 2
                && let Some(act) = try_fold_and_wave23(func, res_ty, bits, a, b, ca, cb)
            {
                return Some(act);
            }
            None
        }
        Opcode::And if res_ty.is_int_vec() && ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some(res) = try_fold_vec_and_lshr(func, res_ty, a, b)
                .or_else(|| try_fold_vec_and_lshr(func, res_ty, b, a))
            {
                return Some(Action::ReplaceWithValue(res));
            }
            None
        }
        Opcode::Or if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let ca = const_int_of(func, a).map(|(c, _)| c);
            let cb = const_int_of(func, b).map(|(c, _)| c);
            if let (Some(va), Some(vb)) = (ca, cb) {
                return Some(Action::ReplaceWithConst(res_ty, (va | vb) & mask));
            }
            if cb == Some(0) || a == b {
                return Some(Action::ReplaceWithValue(a));
            }
            if ca == Some(0) {
                return Some(Action::ReplaceWithValue(b));
            }
            if cb == Some(mask) || ca == Some(mask) {
                return Some(Action::ReplaceWithConst(res_ty, mask));
            }
            if let Some(m) = cb {
                let (_, ao) = kb.get(func, a, mask);
                if (m & !ao) == 0 {
                    return Some(Action::ReplaceWithValue(a));
                }
            }
            if let Some(m) = ca {
                let (_, bo) = kb.get(func, b, mask);
                if (m & !bo) == 0 {
                    return Some(Action::ReplaceWithValue(b));
                }
            }
            // `Or(And(x, M), C) -> Or(x, C)` when `C` sets every bit that `M` clears.
            if let Some((masked, set)) = cb.map(|c| (a, c)).or_else(|| ca.map(|c| (b, c)))
                && let Some(def) = defining_inst(func, masked)
                && def.op == Opcode::And
            {
                let and_ops = func.inst_raw_operands(&def);
                let (x, y) = (ValueId::new(and_ops[0]), ValueId::new(and_ops[1]));
                let kept = const_int_of(func, y)
                    .map(|(m, _)| (x, m))
                    .or_else(|| const_int_of(func, x).map(|(m, _)| (y, m)));
                if let Some((source, keep)) = kept
                    && (keep | set) & mask == mask
                {
                    return Some(Action::RewriteBinary {
                        op: Opcode::Or,
                        flags: InstFlags::NONE,
                        lhs: source,
                        rhs_const: set & mask,
                        ty: res_ty,
                    });
                }
            }
            // Nested constant mask collapse: `Or(Or(x, C1), C2) -> Or(x, C1 | C2)`.
            if let Some((inner_x, c1, c2)) = match_nested_const_binop(func, Opcode::Or, a, b, ca, cb) {
                return Some(Action::RewriteBinary {
                    op: Opcode::Or,
                    flags: InstFlags::NONE,
                    lhs: inner_x,
                    rhs_const: (c1 | c2) & mask,
                    ty: res_ty,
                });
            }
            // Identity byte/lane reassembly fold: `Or`/`Add` tree over u16/u32/u64 covering
            // every byte lane of the same source `x` in place -> `x`.
            if matches!(bits, 16 | 32 | 64)
                && let Some(src) = try_fold_identity_byte_reassembly(func, res_ty, bits, a, b)
            {
                return Some(Action::ReplaceWithValue(src));
            }
            // Contiguous little-endian `Or`-pack of `VecExtractLane(v, 0..N)` covering the
            // low 64 bits of a `V128_*` vector -> `VecExtractLane(Bitcast(v, V128_I64), 0)`.
            if is_little_endian
                && res_ty == TypeId::I64
                && let Some(vec) = try_fold_vec_extract_pack_lo64(func, a, b)
            {
                return Some(Action::RewriteVecPackLo64 { vec });
            }
            // Range-check fold on `i1` (unsigned & signed `Or` pairs), `±inf` fold, + boolean consensus.
            if res_ty == TypeId::I1 {
                if let Some(act) = try_fold_float_is_inf(func, a, b) {
                    return Some(act);
                }
                if let Some(act) = try_fold_icmp_range(func, true, a, b) {
                    return Some(act);
                }
                if let Some(act) = try_fold_i1_and_or(func, true, a, b) {
                    return Some(act);
                }
            }
            if bits >= 2 && let Some(act) = try_fold_swar_or_pushed_mask(func, res_ty, bits, a, b).or_else(|| pack_fold::try_fold_or_repack(func, bits, a, b)) {
                return Some(act);
            }
            None
        }
        Opcode::Not if res_ty.is_int() && !ops.is_empty() => {
            let bits = res_ty.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);
            let src = ValueId::new(ops[0]);
            if let Some((c, _)) = const_int_of(func, src) {
                return Some(Action::ReplaceWithConst(res_ty, (!c) & mask));
            }
            if let Some(src_inst) = defining_inst(func, src)
                && src_inst.op == Opcode::Not
                && let Some(&inner_raw) = func.inst_raw_operands(&src_inst).first()
            {
                return Some(Action::ReplaceWithValue(ValueId::new(inner_raw)));
            }
            pack_fold::try_fold_not_neg_sub_one(func, res_ty, bits, src)
        }
        Opcode::Not if res_ty.is_vec() && !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if let Some(src_inst) = defining_inst(func, src)
                && src_inst.op == Opcode::Not
                && let Some(&inner_raw) = func.inst_raw_operands(&src_inst).first()
            {
                return Some(Action::ReplaceWithValue(ValueId::new(inner_raw)));
            }
            None
        }
        Opcode::Xor if res_ty.is_vec() && ops.len() >= 2 => {
            let (_, lane, _) = res_ty.vec_info()?;
            let lane_max = if lane.bytes() == 8 { u64::MAX } else { (1u64 << (lane.bytes() * 8)) - 1 };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some(ls) = const_vec_lanes(func, b, res_ty) {
                if ls.iter().all(|&x| x == lane_max) {
                    return Some(Action::RewriteUnary { op: Opcode::Not, src: a });
                }
                if ls.iter().all(|&x| x == 0) {
                    return Some(Action::ReplaceWithValue(a));
                }
            }
            if let Some(ls) = const_vec_lanes(func, a, res_ty) {
                if ls.iter().all(|&x| x == lane_max) {
                    return Some(Action::RewriteUnary { op: Opcode::Not, src: b });
                }
                if ls.iter().all(|&x| x == 0) {
                    return Some(Action::ReplaceWithValue(b));
                }
            }
            None
        }
        Opcode::Xor if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let ca = const_int_of(func, a).map(|(c, _)| c);
            let cb = const_int_of(func, b).map(|(c, _)| c);
            if let (Some(va), Some(vb)) = (ca, cb) {
                return Some(Action::ReplaceWithConst(res_ty, (va ^ vb) & mask));
            }
            if cb == Some(0) {
                return Some(Action::ReplaceWithValue(a));
            }
            if ca == Some(0) {
                return Some(Action::ReplaceWithValue(b));
            }
            if a == b {
                return Some(Action::ReplaceWithConst(res_ty, 0));
            }
            // Canonicalize `Xor(cond_i1, 1) -> Not(cond_i1)` so `CfgSimplify` flips `Branch`.
            if res_ty == TypeId::I1 {
                if cb == Some(1) {
                    return Some(Action::RewriteUnary {
                        op: Opcode::Not,
                        src: a,
                    });
                }
                if ca == Some(1) {
                    return Some(Action::RewriteUnary {
                        op: Opcode::Not,
                        src: b,
                    });
                }
            }
            // Nested constant xor collapse: `Xor(Xor(x, C1), C2) -> Xor(x, C1 ^ C2)`.
            if let Some((inner_x, c1, c2)) = match_nested_const_binop(func, Opcode::Xor, a, b, ca, cb) {
                return Some(Action::RewriteBinary {
                    op: Opcode::Xor,
                    flags: InstFlags::NONE,
                    lhs: inner_x,
                    rhs_const: (c1 ^ c2) & mask,
                    ty: res_ty,
                });
            }
            // `all_ones ^ x` / `x ^ all_ones` equals bitwise `Not(x)`.
            if ca == Some(mask) {
                return Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: b,
                });
            }
            if cb == Some(mask) {
                return Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: a,
                });
            }
            None
        }
        Opcode::Shl | Opcode::LShr | Opcode::AShr if res_ty.is_int() && ops.len() >= 2 => {
            let bits = res_ty.int_bits()?;
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some((cb, _)) = const_int_of(func, b) else {
                return pack_fold::zero_shift(func, bits, a, b);
            };
            if cb == 0 {
                return Some(Action::ReplaceWithValue(a));
            }
            if cb < u128::from(bits) && inst.flags == InstFlags::NONE
                && let Some((va, _)) = const_int_of(func, a)
            {
                let sh = cb as u32;
                let res = match inst.op {
                    Opcode::Shl => mask_bits(va << sh, bits),
                    Opcode::LShr => mask_bits(va >> sh, bits),
                    Opcode::AShr => mask_bits((sign_extend_bits(va, bits) >> sh) as u128, bits),
                    _ => return None,
                };
                return Some(Action::ReplaceWithConst(res_ty, res));
            }
            if cb < u128::from(bits)
                && let Some(act) =
                    pack_fold::try_fold_shift_pack(func, kb, inst.op, res_ty, bits, a, cb as u32)
            {
                return Some(act);
            }
            None
        }
        Opcode::ExtractResult if matches!(inst.aux, 0 | 1) && res_ty.is_int() && !ops.is_empty() => {
            let pair = ValueId::new(ops[0]);
            let pair_inst = defining_inst(func, pair)?;
            let pair_ops = func.inst_raw_operands(&pair_inst);
            if pair_ops.len() < 2 {
                return None;
            }
            let lhs = ValueId::new(pair_ops[0]);
            let rhs = ValueId::new(pair_ops[1]);
            // Identity/zero overflow-checked arithmetic folds:
            // - `MulOverflow(x, 1) -> (x, false)`, `MulOverflow(x, 0) -> (0, false)`
            // - `AddOverflow(x, 0) -> (x, false)`, `SubOverflow(x, 0) -> (x, false)`
            match pair_inst.op {
                Opcode::MulOverflow => {
                    let lc = const_int_of(func, lhs).map(|(c, _)| c);
                    let rc = const_int_of(func, rhs).map(|(c, _)| c);
                    if rc == Some(1) {
                        return Some(if inst.aux == 0 {
                            Action::ReplaceWithValue(lhs)
                        } else {
                            Action::ReplaceWithConst(TypeId::I1, 0)
                        });
                    }
                    if lc == Some(1) {
                        return Some(if inst.aux == 0 {
                            Action::ReplaceWithValue(rhs)
                        } else {
                            Action::ReplaceWithConst(TypeId::I1, 0)
                        });
                    }
                    if rc == Some(0) || lc == Some(0) {
                        return Some(Action::ReplaceWithConst(res_ty, 0));
                    }
                }
                Opcode::AddOverflow => {
                    let lc = const_int_of(func, lhs).map(|(c, _)| c);
                    let rc = const_int_of(func, rhs).map(|(c, _)| c);
                    if rc == Some(0) {
                        return Some(if inst.aux == 0 {
                            Action::ReplaceWithValue(lhs)
                        } else {
                            Action::ReplaceWithConst(TypeId::I1, 0)
                        });
                    }
                    if lc == Some(0) {
                        return Some(if inst.aux == 0 {
                            Action::ReplaceWithValue(rhs)
                        } else {
                            Action::ReplaceWithConst(TypeId::I1, 0)
                        });
                    }
                }
                Opcode::SubOverflow
                    if const_int_of(func, rhs).map(|(c, _)| c) == Some(0) =>
                {
                    return Some(if inst.aux == 0 {
                        Action::ReplaceWithValue(lhs)
                    } else {
                        Action::ReplaceWithConst(TypeId::I1, 0)
                    });
                }
                _ => {}
            }
            if inst.aux != 0 {
                return None;
            }
            // When the overflow flag (lane 1) is dead, lower `extract_result(add/sub/mul_overflow(a, b), 0)`
            // directly to plain wrapping `add`/`sub`/`mul(a, b)` so ADCE deletes the overflow op
            // and loop vectorizers see canonical integer arithmetic.
            let plain_op = match pair_inst.op {
                Opcode::AddOverflow => Opcode::Add,
                Opcode::SubOverflow => Opcode::Sub,
                Opcode::MulOverflow => Opcode::Mul,
                _ => return None,
            };
            if func.value_type(lhs) == Some(res_ty)
                && func.value_type(rhs) == Some(res_ty)
                && pair_only_extracts_lane0(func, users, pair)
            {
                return Some(Action::RewriteBinaryVals {
                    op: plain_op,
                    flags: InstFlags::NONE,
                    lhs,
                    rhs,
                });
            }
            None
        }
        Opcode::PtrToInt if res_ty.is_int() && !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if let Some(src_inst) = defining_inst(func, src) {
                match src_inst.op {
                    Opcode::ConstZero => {
                        return Some(Action::ReplaceWithConst(res_ty, 0));
                    }
                    Opcode::IntToPtr => {
                        let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                        let inner = ValueId::new(inner_raw);
                        if func.value_type(inner) == Some(res_ty)
                            && res_ty.int_bits() == Some(64)
                        {
                            return Some(Action::ReplaceWithValue(inner));
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        Opcode::IntToPtr if res_ty == TypeId::PTR && !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if let Some(src_inst) = defining_inst(func, src)
                && src_inst.op == Opcode::PtrToInt
                && func.value_type(src).and_then(|t| t.int_bits()) == Some(64)
            {
                let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                let inner = ValueId::new(inner_raw);
                if func.value_type(inner) == Some(TypeId::PTR) {
                    return Some(Action::ReplaceWithValue(inner));
                }
            }
            None
        }
        Opcode::Bitcast if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(res_ty) {
                return Some(Action::ReplaceWithValue(src));
            }
            if let Some(src_inst) = defining_inst(func, src)
                && src_inst.op == Opcode::Bitcast
            {
                let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                let inner = ValueId::new(inner_raw);
                if func.value_type(inner) == Some(res_ty) {
                    return Some(Action::ReplaceWithValue(inner));
                }
            }
            None
        }
        Opcode::VecInsertLane if is_little_endian && res_ty == TypeId::V128_I64 && ops.len() >= 2 => {
            if inst.aux == 0
                && let Some(dst_def) = defining_inst(func, ValueId::new(ops[0]))
                && (dst_def.op == Opcode::ConstZero
                    || (dst_def.op == Opcode::ConstVec
                        && matches!(
                            func.aux_consts.get(dst_def.ops_start as usize),
                            Some(ConstData::Vec { bytes, len: 16 })
                                if bytes[..16].iter().all(|&b| b == 0)
                        )))
                && let Some(ext_def) = defining_inst(func, ValueId::new(ops[1]))
                && ext_def.op == Opcode::VecExtractLane
                && ext_def.aux == 0
                && let Some(&ext_vec_raw) = func.inst_raw_operands(&ext_def).first()
            {
                let ext_vec = ValueId::new(ext_vec_raw);
                if func.value_type(ext_vec) == Some(TypeId::V128_I64)
                    && let Some(bc_def) = defining_inst(func, ext_vec)
                    && bc_def.op == Opcode::Bitcast
                    && let Some(&inner_raw) = func.inst_raw_operands(&bc_def).first()
                    && vec_upper64_provably_zero(func, ValueId::new(inner_raw), 8)
                {
                    return Some(Action::ReplaceWithValue(ext_vec));
                }
            }
            None
        }
        Opcode::Trunc if res_ty.is_int() && !ops.is_empty() => {
            let dst_w = res_ty.int_bits()?;
            let src = ValueId::new(ops[0]);
            if let Some((c, _)) = const_int_of(func, src) {
                return Some(Action::ReplaceWithConst(res_ty, mask_bits(c, dst_w)));
            }
            if let Some(src_inst) = defining_inst(func, src) {
                match src_inst.op {
                    Opcode::ZExt | Opcode::SExt => {
                        let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                        let inner = ValueId::new(inner_raw);
                        let inner_w = func.value_type(inner)?.int_bits()?;
                        if dst_w == inner_w {
                            return Some(Action::ReplaceWithValue(inner));
                        } else if dst_w < inner_w {
                            return Some(Action::RewriteUnary {
                                op: Opcode::Trunc,
                                src: inner,
                            });
                        } else {
                            return Some(Action::RewriteUnary {
                                op: src_inst.op,
                                src: inner,
                            });
                        }
                    }
                    Opcode::Trunc => {
                        let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                        return Some(Action::RewriteUnary {
                            op: Opcode::Trunc,
                            src: ValueId::new(inner_raw),
                        });
                    }
                    Opcode::Select if res_ty == TypeId::I1 => {
                        let sops = func.inst_raw_operands(&src_inst);
                        if sops.len() >= 3 {
                            let c = ValueId::new(sops[0]);
                            let tv = ValueId::new(sops[1]);
                            let fv = ValueId::new(sops[2]);
                            if let (Some(tb), Some(fb)) = (
                                extract_i1_or_const(func, tv),
                                extract_i1_or_const(func, fv),
                            ) {
                                return match (tb, fb) {
                                    (BoolArg::Const(true), BoolArg::Const(false)) => {
                                        Some(Action::ReplaceWithValue(c))
                                    }
                                    (BoolArg::Const(false), BoolArg::Const(true)) => {
                                        Some(Action::RewriteUnary {
                                            op: Opcode::Not,
                                            src: c,
                                        })
                                    }
                                    (BoolArg::Const(true), BoolArg::Const(true)) => {
                                        Some(Action::ReplaceWithConst(TypeId::I1, 1))
                                    }
                                    (BoolArg::Const(false), BoolArg::Const(false)) => {
                                        Some(Action::ReplaceWithConst(TypeId::I1, 0))
                                    }
                                    (BoolArg::Val(b), BoolArg::Const(false)) => {
                                        Some(Action::RewriteBinaryVals {
                                            op: Opcode::And,
                                            flags: InstFlags::NONE,
                                            lhs: c,
                                            rhs: b,
                                        })
                                    }
                                    (BoolArg::Const(true), BoolArg::Val(b)) => {
                                        Some(Action::RewriteBinaryVals {
                                            op: Opcode::Or,
                                            flags: InstFlags::NONE,
                                            lhs: c,
                                            rhs: b,
                                        })
                                    }
                                    (BoolArg::Const(false), BoolArg::Val(b)) => {
                                        Some(fold_inverted_bool_binop(func, Opcode::And, c, b))
                                    }
                                    (BoolArg::Val(b), BoolArg::Const(true)) => {
                                        Some(fold_inverted_bool_binop(func, Opcode::Or, c, b))
                                    }
                                    _ => None,
                                };
                            }
                        }
                    }
                    _ => {}
                }
            }
            pack_fold::try_fold_trunc_pack(func, kb, res_ty, dst_w, src)
        }
        Opcode::ZExt if res_ty.is_int() && !ops.is_empty() => {
            let dst_w = res_ty.int_bits()?;
            let src = ValueId::new(ops[0]);
            if let Some((c, src_w)) = const_int_of(func, src) {
                return Some(Action::ReplaceWithConst(
                    res_ty,
                    mask_bits(mask_bits(c, src_w), dst_w),
                ));
            }
            if let Some(src_inst) = defining_inst(func, src) {
                if src_inst.op == Opcode::ZExt {
                    let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                    return Some(Action::RewriteUnary {
                        op: Opcode::ZExt,
                        src: ValueId::new(inner_raw),
                    });
                }
                // General `ZExt(Trunc(x, w), t) -> And(x, (1 << w) - 1)` (or `x` when
                // upper bits of `x` are already known zero!).
                if src_inst.op == Opcode::Trunc
                    && let Some(&inner_raw) = func.inst_raw_operands(&src_inst).first()
                    && let Some(src_w) = func.value_type(src).and_then(TypeId::int_bits)
                    && src_w < dst_w
                {
                    let inner = ValueId::new(inner_raw);
                    if func.value_type(inner) == Some(res_ty) {
                        let dst_mask = mask_bits(u128::MAX, dst_w);
                        let keep_mask = mask_bits(u128::MAX, src_w);
                        let (iz, _) = kb.get(func, inner, dst_mask);
                        let upper_bits = dst_mask & !keep_mask;
                        if (iz & upper_bits) == upper_bits {
                            return Some(Action::ReplaceWithValue(inner));
                        }
                        return Some(Action::RewriteBinary {
                            op: Opcode::And,
                            flags: InstFlags::NONE,
                            lhs: inner,
                            rhs_const: keep_mask,
                            ty: res_ty,
                        });
                    }
                }
                if func.value_type(src) == Some(TypeId::I1) {
                    if src_inst.op == Opcode::Trunc
                        && let Some(&inner_raw) = func.inst_raw_operands(&src_inst).first()
                    {
                        let inner = ValueId::new(inner_raw);
                        if func.value_type(inner) == Some(res_ty) && is_sign_bit_lshr(func, inner) {
                            return Some(Action::ReplaceWithValue(inner));
                        }
                    } else if src_inst.op == Opcode::ICmp
                        && let Some(inner) = match_sign_bit_lshr_ne_zero(func, &src_inst)
                        && func.value_type(inner) == Some(res_ty)
                    {
                        return Some(Action::ReplaceWithValue(inner));
                    }
                }
            }
            None
        }
        Opcode::SExt if res_ty.is_int() && !ops.is_empty() => {
            let dst_w = res_ty.int_bits()?;
            let src = ValueId::new(ops[0]);
            if let Some((c, src_w)) = const_int_of(func, src) {
                let s = sign_extend_bits(c, src_w) as u128;
                return Some(Action::ReplaceWithConst(res_ty, mask_bits(s, dst_w)));
            }
            // If sign bit of `src` is known zero, `sext` is equivalent to cheaper `zext`.
            if let Some(src_w) = func.value_type(src).and_then(TypeId::int_bits) {
                let src_mask = mask_bits(u128::MAX, src_w);
                let (sz, _) = kb.get(func, src, src_mask);
                let sign_bit = 1u128 << (src_w - 1);
                if (sz & sign_bit) != 0 {
                    return Some(Action::RewriteUnary {
                        op: Opcode::ZExt,
                        src,
                    });
                }
            }
            if let Some(src_inst) = defining_inst(func, src)
                && src_inst.op == Opcode::SExt
            {
                let inner_raw = *func.inst_raw_operands(&src_inst).first()?;
                return Some(Action::RewriteUnary {
                    op: Opcode::SExt,
                    src: ValueId::new(inner_raw),
                });
            }
            None
        }
        Opcode::ICmp if res_ty == TypeId::I1 && ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            // Same operand fold: icmp pred x, x
            if a == b {
                let val = matches!(
                    pred,
                    ICmpPred::Eq | ICmpPred::Sle | ICmpPred::Sge | ICmpPred::Ule | ICmpPred::Uge
                );
                return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(val)));
            }
            let op_ty = func.value_type(a)?;
            if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
                && const_int_of(func, b).is_some_and(|(c, _)| c == 0)
                && let Some(factor) = mul_fold::zero_factor(func, a)
            {
                return Some(Action::RewriteICmpConst {
                    pred,
                    lhs: factor,
                    rhs_const: 0,
                    op_ty,
                });
            }
            // Pointer equality/inequality against a same-base `PtrOffset`:
            // `ICmp(Eq|Ne, PtrOffset(base, off), base)` <=> `ICmp(Eq|Ne, off, 0)`.
            // Breaks the `lea end, [base + len*scale]` latency chain before empty-slice branches.
            if op_ty == TypeId::PTR && matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                let match_po = |po_v: ValueId, other: ValueId| -> Option<ValueId> {
                    let po_inst = defining_inst(func, po_v)?;
                    if po_inst.op != Opcode::PtrOffset {
                        return None;
                    }
                    let po_ops = func.inst_raw_operands(&po_inst);
                    if po_ops.len() >= 2 && ValueId::new(po_ops[0]) == other {
                        Some(ValueId::new(po_ops[1]))
                    } else {
                        None
                    }
                };
                if let Some(off) = match_po(a, b).or_else(|| match_po(b, a))
                    && let Some(off_ty) = func.value_type(off)
                    && off_ty.is_int()
                {
                    let mut lhs = off;
                    let mut lhs_ty = off_ty;
                    if let Some(off_inst) = defining_inst(func, off)
                        && off_inst.flags.contains(InstFlags::NUW)
                    {
                        let o_ops = func.inst_raw_operands(&off_inst);
                        if o_ops.len() >= 2 {
                            let x = ValueId::new(o_ops[0]);
                            let y = ValueId::new(o_ops[1]);
                            let unwrap = match off_inst.op {
                                Opcode::Shl => const_int_of(func, y)
                                    .is_some_and(|(k, _)| k < u128::from(off_ty.int_bits().unwrap_or(0)))
                                    .then_some(x),
                                Opcode::Mul => const_int_of(func, y)
                                    .is_some_and(|(c, _)| c != 0)
                                    .then_some(x)
                                    .or_else(|| {
                                        const_int_of(func, x)
                                            .is_some_and(|(c, _)| c != 0)
                                            .then_some(y)
                                    }),
                                _ => None,
                            };
                            if let Some(inner) = unwrap
                                && let Some(ity) = func.value_type(inner)
                                && ity.is_int()
                            {
                                lhs = inner;
                                lhs_ty = ity;
                            }
                        }
                    }
                    return Some(Action::RewriteICmpConst {
                        pred,
                        lhs,
                        rhs_const: 0,
                        op_ty: lhs_ty,
                    });
                }
                if let Some(act) = try_fold_non_zero_select_cmp(
                    func,
                    module,
                    pred,
                    a,
                    b,
                    ptr_int_ty.int_bits().unwrap_or(64),
                ) {
                    return Some(act);
                }
                let ptr_bits = ptr_int_ty.int_bits().unwrap_or(64);
                let non_zero_other = if is_int_or_ptr_zero(func, b) {
                    Some(a)
                } else if is_int_or_ptr_zero(func, a) {
                    Some(b)
                } else {
                    None
                };
                if let Some(cand) = non_zero_other
                    && is_definitely_non_zero(func, module, cand, ptr_bits, 6)
                {
                    return Some(Action::ReplaceWithConst(
                        TypeId::I1,
                        u128::from(pred == ICmpPred::Ne),
                    ));
                }
                return None;
            }
            let bits = op_ty.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);

            // Constant fold if both operands are constants.
            if let (Some((va, _)), Some((vb, _))) =
                (const_int_of(func, a), const_int_of(func, b))
            {
                let res = eval_icmp(pred, va, vb, bits);
                return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
            }

            // Known-bits comparison simplifications.
            let (az, ao) = kb.get(func, a, mask);
            let (bz, bo) = kb.get(func, b, mask);
            let a_exact = (az | ao) == mask;
            let b_exact = (bz | bo) == mask;
            if a_exact && b_exact {
                let res = eval_icmp(pred, ao, bo, bits);
                return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
            }

            // Pointer-width null check through `PtrToInt`:
            // `ICmp(Eq|Ne, PtrToInt(p), 0)` -> `ICmp(Eq|Ne, p, null)`.
            // Drops dead `PtrToInt` ops from Rust `Option<&T>` / `Option<&mut T>` niche checks so
            // escape analysis keeps the underlying `StackSlot` `NoEscape` (unlocking SROA & NRVO).
            if op_ty == ptr_int_ty && matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                let ptr_zero = |cand: ValueId, other: ValueId| -> Option<ValueId> {
                    if const_int_of(func, other).is_none_or(|(c, _)| c != 0) {
                        return None;
                    }
                    let def = defining_inst(func, cand)?;
                    if def.op != Opcode::PtrToInt {
                        return None;
                    }
                    let p = ValueId::new(*func.inst_raw_operands(&def).first()?);
                    (func.value_type(p) == Some(TypeId::PTR)).then_some(p)
                };
                if let Some(p) = ptr_zero(a, b).or_else(|| ptr_zero(b, a)) {
                    return Some(Action::RewriteICmpConst {
                        pred,
                        lhs: p,
                        rhs_const: 0,
                        op_ty: TypeId::PTR,
                    });
                }
            }

            fn match_sub_operands(
                func: &Function,
                op_ty: TypeId,
                users: &mut LazyUsers,
                seen_stamp: &mut Vec<u32>,
                use_stamp: &mut u32,
                val: ValueId,
            ) -> Option<(ValueId, ValueId)> {
                let sdef = defining_inst(func, val)?;
                if sdef.op != Opcode::Sub {
                    return None;
                }
                let sops = func.inst_raw_operands(&sdef);
                if sops.len() != 2 {
                    return None;
                }
                let sl = ValueId::new(sops[0]);
                let sr = ValueId::new(sops[1]);
                if func.value_type(sl) != Some(op_ty) || func.value_type(sr) != Some(op_ty) {
                    return None;
                }
                // Preserve shared `Sub` results (e.g. countdown loop `subs x, x, #1; b.ne loop`).
                let u = users.get_or_build(func);
                if count_live_uses_with_users(func, u, seen_stamp, use_stamp, val) > 1 {
                    return None;
                }
                Some((sl, sr))
            }

            match pred {
                ICmpPred::Eq | ICmpPred::Ne => {
                    if (ao & bz) != 0 || (az & bo) != 0 {
                        let res = pred == ICmpPred::Ne;
                        return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
                    }
                    // Direct `(x & mask) == 0` when `(mask & !known_zero[x]) == 0`.
                    if let Some(res) = try_fold_masked_zero_cmp(func, kb, pred, a, b, mask) {
                        return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
                    }
                    // `(x ^ y) == 0` <=> `x == y` and `(x ^ y) != 0` <=> `x != y`
                    // (collapses inlined memcmp `xor + icmp ne 0` directly to `icmp ne`),
                    // and unconditionally `(x - y) == 0` <=> `x == y` / `(x - y) != 0` <=> `x != y`.
                    let zero_cmp_side =
                        if const_int_of(func, b).is_some_and(|(c, _)| (c & mask) == 0) {
                            Some(a)
                        } else if const_int_of(func, a).is_some_and(|(c, _)| (c & mask) == 0) {
                            Some(b)
                        } else {
                            None
                        };
                    if let Some(xv) = zero_cmp_side
                        && let Some(xdef) = defining_inst(func, xv)
                        && xdef.op == Opcode::Xor
                    {
                        let xops = func.inst_raw_operands(&xdef);
                        if xops.len() == 2 {
                            let xl = ValueId::new(xops[0]);
                            let xr = ValueId::new(xops[1]);
                            if func.value_type(xl) == Some(op_ty)
                                && func.value_type(xr) == Some(op_ty)
                            {
                                return Some(Action::RewriteICmp {
                                    pred,
                                    lhs: xl,
                                    rhs: xr,
                                });
                            }
                        }
                    }
                    if let Some(sv) = zero_cmp_side
                        && let Some((sl, sr)) =
                            match_sub_operands(func, op_ty, users, seen_stamp, use_stamp, sv)
                    {
                        return Some(Action::RewriteICmp {
                            pred,
                            lhs: sl,
                            rhs: sr,
                        });
                    }
                    // `Add_nuw(x, c != 0) == 0` is always false (`!= 0` always true).
                    let check_nuw_add_nz = |val: ValueId, zero_side: ValueId| -> bool {
                        if const_int_of(func, zero_side).map(|(c, _)| c) != Some(0) {
                            return false;
                        }
                        let Some(d) = defining_inst(func, val) else {
                            return false;
                        };
                        if d.op != Opcode::Add || !d.flags.contains(InstFlags::NUW) {
                            return false;
                        }
                        let dops = func.inst_raw_operands(&d);
                        dops.len() >= 2
                            && (const_int_of(func, ValueId::new(dops[0]))
                                .is_some_and(|(c, _)| (c & mask) != 0)
                                || const_int_of(func, ValueId::new(dops[1]))
                                    .is_some_and(|(c, _)| (c & mask) != 0))
                    };
                    if check_nuw_add_nz(a, b) || check_nuw_add_nz(b, a) {
                        return Some(Action::ReplaceWithConst(
                            TypeId::I1,
                            u128::from(pred == ICmpPred::Ne),
                        ));
                    }
                    // `ICmp(Eq|Ne, SExt(x, wide), C)` -> `ICmp(Eq|Ne, x, C_narrow)` when `C` is
                    // an exact sign-extension of `C_narrow` (otherwise always false/true).
                    let try_fold_sext_cmp = |val: ValueId, const_side: ValueId| -> Option<Action> {
                        let (cv, _) = const_int_of(func, const_side)?;
                        let def = defining_inst(func, val)?;
                        if def.op != Opcode::SExt {
                            return None;
                        }
                        let x = ValueId::new(*func.inst_raw_operands(&def).first()?);
                        let x_ty = func.value_type(x)?;
                        let x_bits = x_ty.int_bits()?;
                        if x_bits >= bits {
                            return None;
                        }
                        let c_narrow = mask_bits(cv, x_bits);
                        let c_sext = mask_bits(sign_extend_bits(c_narrow, x_bits) as u128, bits);
                        if c_sext == (cv & mask) {
                            Some(Action::RewriteICmpConst {
                                pred,
                                lhs: x,
                                rhs_const: c_narrow,
                                op_ty: x_ty,
                            })
                        } else {
                            Some(Action::ReplaceWithConst(
                                TypeId::I1,
                                u128::from(pred == ICmpPred::Ne),
                            ))
                        }
                    };
                    if let Some(act) = try_fold_sext_cmp(a, b).or_else(|| try_fold_sext_cmp(b, a)) {
                        return Some(act);
                    }
                    // Slice-iterator `Option` branch fold:
                    // `ICmp(Eq|Ne, Select(cond, C_t, C_f), C_k)` -> `cond` / `Not(cond)` / const,
                    // and `ICmp(Eq|Ne, ZExt(cond_i1, T), 0|1)` -> `cond` / `Not(cond)`.
                    if let Some(act) =
                        try_fold_eq_select_or_zext_bool(func, kb, pred, a, b)
                    {
                        return Some(act);
                    }
                    if let Some(act) = try_fold_non_zero_select_cmp(
                        func,
                        module,
                        pred,
                        a,
                        b,
                        ptr_int_ty.int_bits().unwrap_or(64),
                    ) {
                        return Some(act);
                    }
                    // `(x >>u (bits - 1)) != 0` -> `Trunc(x >>u (bits - 1), i1)`.
                    if pred == ICmpPred::Ne
                        && bits > 1
                        && let Some(inner) = match_sign_bit_lshr_ne_zero(func, inst)
                    {
                        return Some(Action::RewriteUnary {
                            op: Opcode::Trunc,
                            src: inner,
                        });
                    }
                    // Shifted contiguous bitfield compare canonicalization:
                    // `ICmp(Eq|Ne, And(x, mask_const), cmp_const)` with `lsb > 0 && width <= 12`
                    // (e.g. IEEE-754 exponent mask `0x7ff0_0000_0000_0000`) ->
                    // - const fold if `(cmp_const & !mask_const) != 0`
                    // - else `ICmp(pred, And(LShr(x, lsb), (1 << width) - 1), cmp_const >> lsb)`
                    //   matching ARM64 `ubfx + cmp #imm12`.
                    if let Some(act) = try_canonicalize_shifted_mask_icmp(
                        func, users, seen_stamp, use_stamp, pred, op_ty, bits, mask, a, b,
                    ) {
                        return Some(act);
                    }
                }
                ICmpPred::Ult => {
                    let max_a = (!az) & mask;
                    let min_a = ao;
                    let max_b = (!bz) & mask;
                    let min_b = bo;
                    if max_a < min_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 1));
                    }
                    if min_a >= max_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 0));
                    }
                }
                ICmpPred::Ule => {
                    let max_a = (!az) & mask;
                    let min_a = ao;
                    let max_b = (!bz) & mask;
                    let min_b = bo;
                    if max_a <= min_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 1));
                    }
                    if min_a > max_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 0));
                    }
                }
                ICmpPred::Ugt => {
                    let max_a = (!az) & mask;
                    let min_a = ao;
                    let max_b = (!bz) & mask;
                    let min_b = bo;
                    if min_a > max_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 1));
                    }
                    if max_a <= min_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 0));
                    }
                }
                ICmpPred::Uge => {
                    let max_a = (!az) & mask;
                    let min_a = ao;
                    let max_b = (!bz) & mask;
                    let min_b = bo;
                    if min_a >= max_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 1));
                    }
                    if max_a < min_b {
                        return Some(Action::ReplaceWithConst(TypeId::I1, 0));
                    }
                    // `0 >=u x` is equivalent to `x == 0`, enabling downstream GVN branch facts.
                    if const_int_of(func, a).is_some_and(|(v, _)| v == 0) {
                        return Some(Action::RewriteICmp {
                            pred: ICmpPred::Eq,
                            lhs: b,
                            rhs: a,
                        });
                    }
                }
                _ => {}
            }
            if matches!(
                pred,
                ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
            ) && let Some((cfg, dom)) = kb.cfg_dom
                && let Some(res) =
                    try_fold_icmp_by_dom_uupper(func, cfg, dom, iid, pred, a, b, op_ty, bits, mask)
            {
                return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
            }
            // Unconditional mod-2^N identity (`Vec::push` / `reserve(1)` capacity checks):
            // `(a - b) <u 1` <=> `(a - b) == 0` <=> `a == b`, and
            // `(a - b) >=u 1` <=> `(a - b) != 0` <=> `a != b` (plus commuted `1 >u` / `1 <=u`).
            let sub_one_match = match pred {
                ICmpPred::Ult if const_int_of(func, b).is_some_and(|(c, _)| (c & mask) == 1) => {
                    Some((a, ICmpPred::Eq))
                }
                ICmpPred::Ugt if const_int_of(func, a).is_some_and(|(c, _)| (c & mask) == 1) => {
                    Some((b, ICmpPred::Eq))
                }
                ICmpPred::Uge if const_int_of(func, b).is_some_and(|(c, _)| (c & mask) == 1) => {
                    Some((a, ICmpPred::Ne))
                }
                ICmpPred::Ule if const_int_of(func, a).is_some_and(|(c, _)| (c & mask) == 1) => {
                    Some((b, ICmpPred::Ne))
                }
                _ => None,
            };
            if let Some((sv, out_pred)) = sub_one_match {
                if let Some((sl, sr)) =
                    match_sub_operands(func, op_ty, users, seen_stamp, use_stamp, sv)
                {
                    return Some(Action::RewriteICmp { pred: out_pred, lhs: sl, rhs: sr });
                }
                return Some(Action::RewriteICmpConst { pred: out_pred, lhs: sv, rhs_const: 0, op_ty });
            }
            // Known-zero trailing-bits comparison: when `x` is provably a multiple of
            // power-of-two `k` (via `And(_, C)` with `(C & (k - 1)) == 0` or `Shl(_, s)` with
            // `2^s >= k`), `x >=u k` / `k <=u x` <=> `x != 0` and `x <u k` / `k >u x` <=> `x == 0`.
            let aligned_pow2_match = match pred {
                ICmpPred::Uge => const_int_of(func, b).map(|(c, _)| (a, c & mask, ICmpPred::Ne)),
                ICmpPred::Ule => const_int_of(func, a).map(|(c, _)| (b, c & mask, ICmpPred::Ne)),
                ICmpPred::Ult => const_int_of(func, b).map(|(c, _)| (a, c & mask, ICmpPred::Eq)),
                ICmpPred::Ugt => const_int_of(func, a).map(|(c, _)| (b, c & mask, ICmpPred::Eq)),
                _ => None,
            };
            if let Some((x, k, out_pred)) = aligned_pow2_match
                && k > 0
                && k.is_power_of_two()
                && let Some(xdef) = defining_inst(func, x)
            {
                let align_mask = k - 1;
                let xops = func.inst_raw_operands(&xdef);
                let is_aligned = if xops.len() == 2 {
                    match xdef.op {
                        Opcode::And => {
                            let c0 = const_int_of(func, ValueId::new(xops[0])).map(|(c, _)| c);
                            let c1 = const_int_of(func, ValueId::new(xops[1])).map(|(c, _)| c);
                            c1.or(c0)
                                .is_some_and(|c| (c & mask & align_mask) == 0)
                        }
                        Opcode::Shl => const_int_of(func, ValueId::new(xops[1])).is_some_and(
                            |(shift_const, _)| {
                                shift_const < u128::from(bits)
                                    && (1u128 << (shift_const as u32)) >= k
                            },
                        ),
                        _ => false,
                    }
                } else {
                    false
                };
                if is_aligned {
                    return Some(Action::RewriteICmpConst {
                        pred: out_pred,
                        lhs: x,
                        rhs_const: 0,
                        op_ty,
                    });
                }
            }
            // Canonicalize remaining unsigned zero-boundary comparisons into `== 0` / `!= 0`.
            match pred {
                ICmpPred::Ult if const_int_of(func, a).is_some_and(|(v, _)| v == 0) => {
                    return Some(Action::RewriteICmp {
                        pred: ICmpPred::Ne,
                        lhs: b,
                        rhs: a,
                    });
                }
                ICmpPred::Ule if const_int_of(func, b).is_some_and(|(v, _)| v == 0) => {
                    return Some(Action::RewriteICmp {
                        pred: ICmpPred::Eq,
                        lhs: a,
                        rhs: b,
                    });
                }
                ICmpPred::Ugt if const_int_of(func, b).is_some_and(|(v, _)| v == 0) => {
                    return Some(Action::RewriteICmp {
                        pred: ICmpPred::Ne,
                        lhs: a,
                        rhs: b,
                    });
                }
                _ => {}
            }
            // Redundant `& 0xff` elimination on `parse_decimal`-style byte range checks:
            // `ICmp(Ult|Ule|Ugt|Uge, And(Sub(x, c), 0xff), k) -> ICmp(..., Sub(x, c), k)`.
            if bits >= 16
                && matches!(
                    pred,
                    ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
                )
                && let Some(act) = try_fold_masked_byte_sub_icmp(func, kb, pred, a, b, mask)
            {
                return Some(act);
            }
            // Generalize `ICmp(Slt|Sle|Sgt|Sge, SExt(x, wide), C)` (and swapped `C <pred> SExt(x)`)
            // into a narrower comparison on `x` or a constant when `C` hits/exceeds `x`'s signed bounds.
            if matches!(
                pred,
                ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge
            ) && let Some(act) = try_fold_sext_signed_cmp(func, pred, a, b, bits)
            {
                return Some(act);
            }
            // Collapse 3-way `Ord::cmp` comparisons against `0` into a single `ICmp`.
            if matches!(
                pred,
                ICmpPred::Eq
                    | ICmpPred::Ne
                    | ICmpPred::Slt
                    | ICmpPred::Sle
                    | ICmpPred::Sgt
                    | ICmpPred::Sge
            ) && let Some(act) = try_fold_three_way_cmp_zero(func, pred, a, b)
            {
                return Some(act);
            }
            // Fold `ICmp(Eq|Ne|Ult|Ule|Ugt|Uge, [ZExt|Trunc](Select(cond, arm_t, niche_C)), C)`
            // where `cond` is an unsigned upper bound `x <u K` proving `arm_t <u K` (Rust's
            // `Option<Enum>` niche check and bounds checks on niche-selected values).
            if matches!(
                pred,
                ICmpPred::Eq
                    | ICmpPred::Ne
                    | ICmpPred::Ult
                    | ICmpPred::Ule
                    | ICmpPred::Ugt
                    | ICmpPred::Uge
            ) && let Some(act) = try_fold_niche_select_cmp(func, pred, a, b, bits)
            {
                return Some(act);
            }
            // Fold relational `ICmp(pred, Select(cond, tv, fv), C)` when both arms resolve
            // against `C` via constants or `KnownBits` (e.g. `select cond, -1, (zext b) <s 0 -> cond`).
            if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
                && let Some(act) = try_fold_select_cmp_const(func, kb, pred, a, b, bits)
            {
                return Some(act);
            }
            None
        }
        Opcode::FCmp if res_ty == TypeId::I1 && ops.len() >= 2 => {
            let pred = FCmpPred::from_u16(inst.aux)?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            // A converted integer is never NaN, so comparing it with itself is decided.
            if a == b
                && defining_inst(func, a)
                    .is_some_and(|def| matches!(def.op, Opcode::SIToFP | Opcode::UIToFP))
            {
                let equal = matches!(
                    pred,
                    FCmpPred::Oeq
                        | FCmpPred::Ole
                        | FCmpPred::Oge
                        | FCmpPred::Ord
                        | FCmpPred::Ueq
                        | FCmpPred::Ule
                        | FCmpPred::Uge
                );
                return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(equal)));
            }
            // Fold `f64::is_finite` / `f32::is_finite` (`fabs(x) < +inf`, `fabs(x) >=u +inf`,
            // and operand-swapped forms) into `(bitcast(x) << 1) <u (inf_bits << 1)`.
            let (fabs_side, inf_side, out_pred) = match pred {
                FCmpPred::Olt => (a, b, ICmpPred::Ult),
                FCmpPred::Ogt => (b, a, ICmpPred::Ult),
                FCmpPred::Uge => (a, b, ICmpPred::Uge),
                FCmpPred::Ule => (b, a, ICmpPred::Uge),
                _ => return None,
            };
            let (inf_bits, inf_ty) = const_float_bits(func, inf_side)?;
            let (int_ty, threshold) = match inf_ty {
                TypeId::F64 if inf_bits == u128::from(f64::INFINITY.to_bits()) => {
                    (TypeId::I64, 0x7ffu128 << 53)
                }
                TypeId::F32 if inf_bits == u128::from(f32::INFINITY.to_bits()) => {
                    (TypeId::I32, 0xffu128 << 24)
                }
                _ => return None,
            };
            let fabs_inst = defining_inst(func, fabs_side)?;
            if fabs_inst.op != Opcode::FAbs {
                return None;
            }
            let x = ValueId::new(*func.inst_raw_operands(&fabs_inst).first()?);
            if func.value_type(x) != Some(inf_ty) {
                return None;
            }
            Some(Action::RewriteFloatIsFinite {
                x,
                int_ty,
                threshold,
                pred: out_pred,
            })
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let t_val = ValueId::new(ops[1]);
            let f_val = ValueId::new(ops[2]);
            if t_val == f_val || (res_ty == TypeId::I1 && are_equiv_i1(func, t_val, f_val)) {
                return Some(Action::ReplaceWithValue(t_val));
            }
            if let Some((c, _)) = const_int_of(func, cond) {
                return Some(Action::ReplaceWithValue(if c != 0 { t_val } else { f_val }));
            }
            // Known-bits constant boolean condition.
            let (cz, co) = kb.get(func, cond, 1);
            if (co & 1) != 0 {
                return Some(Action::ReplaceWithValue(t_val));
            }
            if (cz & 1) != 0 {
                return Some(Action::ReplaceWithValue(f_val));
            }
            if res_ty == TypeId::I1 {
                let tc = const_int_of(func, t_val).map(|(c, _)| (c & 1) != 0);
                let fc = const_int_of(func, f_val).map(|(c, _)| (c & 1) != 0);
                match (tc, fc) {
                    (Some(true), Some(false)) => return Some(Action::ReplaceWithValue(cond)),
                    (Some(false), Some(true)) => {
                        return Some(Action::RewriteUnary {
                            op: Opcode::Not,
                            src: cond,
                        });
                    }
                    (_, Some(false)) => {
                        return Some(Action::RewriteBinaryVals {
                            op: Opcode::And,
                            flags: InstFlags::NONE,
                            lhs: cond,
                            rhs: t_val,
                        });
                    }
                    (Some(true), _) => {
                        return Some(Action::RewriteBinaryVals {
                            op: Opcode::Or,
                            flags: InstFlags::NONE,
                            lhs: cond,
                            rhs: f_val,
                        });
                    }
                    (Some(false), _) => {
                        return Some(fold_inverted_bool_binop(func, Opcode::And, cond, f_val));
                    }
                    (_, Some(true)) => {
                        return Some(fold_inverted_bool_binop(func, Opcode::Or, cond, t_val));
                    }
                    _ => {}
                }
            }
            // `Select(Not(c), t, f)` -> `Select(c, f, t)` and redundant nested selects on
            // the same condition (`Select(c, Select(c, t2, _), f)` -> `Select(c, t2, f)`).
            if let Some(cdef) = defining_inst(func, cond)
                && cdef.op == Opcode::Not
                && let Some(&inner_raw) = func.inst_raw_operands(&cdef).first()
            {
                let inner_c = ValueId::new(inner_raw);
                if func.value_type(inner_c) == Some(TypeId::I1) {
                    return Some(Action::RewriteSelect {
                        cond: inner_c,
                        t_val: f_val,
                        f_val: t_val,
                    });
                }
            }
            if let Some(tdef) = defining_inst(func, t_val)
                && tdef.op == Opcode::Select
            {
                let tops = func.inst_raw_operands(&tdef);
                if tops.len() >= 3
                    && let Some(same) = cond_relation(func, cond, ValueId::new(tops[0]))
                {
                    return Some(Action::RewriteSelect {
                        cond,
                        t_val: ValueId::new(if same { tops[1] } else { tops[2] }),
                        f_val,
                    });
                }
            }
            if let Some(fdef) = defining_inst(func, f_val)
                && fdef.op == Opcode::Select
            {
                let fops = func.inst_raw_operands(&fdef);
                if fops.len() >= 3
                    && let Some(same) = cond_relation(func, cond, ValueId::new(fops[0]))
                {
                    return Some(Action::RewriteSelect {
                        cond,
                        t_val,
                        f_val: ValueId::new(if same { fops[2] } else { fops[1] }),
                    });
                }
            }
            // `Select(cond, ZExt(Select(cond2, x, _)), f)` -> `Select(cond, existing_zext, f)`
            // when `cond` and `cond2` are equivalent or inverted `ICmp`s and `cond` already holds
            // `existing_zext = ZExt(x)` with the same result type (collapses Rust
            // `Kind::ALL.get(b as usize).map_or(0, |k| k.idx())`).
            let match_zext_nested_select = |arm: ValueId, take_true_arm: bool| -> Option<ValueId> {
                let arm_ty = func.value_type(arm)?;
                let zdef = defining_inst(func, arm)?;
                if zdef.op != Opcode::ZExt {
                    return None;
                }
                let inner = ValueId::new(*func.inst_raw_operands(&zdef).first()?);
                let sdef = defining_inst(func, inner)?;
                if sdef.op != Opcode::Select {
                    return None;
                }
                let sops = func.inst_raw_operands(&sdef);
                if sops.len() < 3 {
                    return None;
                }
                let same = cond_relation(func, cond, ValueId::new(sops[0]))?;
                let pick_true = take_true_arm == same;
                let x = ValueId::new(if pick_true { sops[1] } else { sops[2] });
                let cdef = defining_inst(func, cond)?;
                if cdef.op != Opcode::ICmp {
                    return None;
                }
                let cops = func.inst_raw_operands(&cdef);
                for &raw in cops.iter().take(2) {
                    let cand = ValueId::new(raw);
                    if func.value_type(cand) == Some(arm_ty)
                        && defining_inst(func, cand).is_some_and(|d| {
                            d.op == Opcode::ZExt
                                && func
                                    .inst_raw_operands(&d)
                                    .first()
                                    .is_some_and(|&r| ValueId::new(r) == x)
                        })
                    {
                        return Some(cand);
                    }
                }
                None
            };
            if let Some(new_t) = match_zext_nested_select(t_val, true) {
                return Some(Action::RewriteSelect {
                    cond,
                    t_val: new_t,
                    f_val,
                });
            }
            if let Some(new_f) = match_zext_nested_select(f_val, false) {
                return Some(Action::RewriteSelect {
                    cond,
                    t_val,
                    f_val: new_f,
                });
            }
            // Redundant zero-select folds (`Select(x == 0, 0, x) -> x`, including `PtrToInt(p)`).
            if let Some(act) = try_fold_zero_select(func, cond, t_val, f_val, ptr_int_ty) {
                return Some(act);
            }
            // Min/Max idiom canonicalization & Eq/Ne select folding.
            try_canonicalize_minmax_select(func, users, seen_stamp, use_stamp, cond, t_val, f_val)
        }
        _ => None,
    }
}

/// Matches `op(op(x, C1), C2)` (for commutative associative bitwise `And`/`Or`/`Xor`).
fn match_nested_const_binop(
    func: &Function,
    op: Opcode,
    a: ValueId,
    b: ValueId,
    ca: Option<u128>,
    cb: Option<u128>,
) -> Option<(ValueId, u128, u128)> {
    let (inner_v, outer_c) = match (ca, cb) {
        (None, Some(c)) => (a, c),
        (Some(c), None) => (b, c),
        _ => return None,
    };
    let inner = defining_inst(func, inner_v)?;
    if inner.op != op {
        return None;
    }
    let iops = func.inst_raw_operands(&inner);
    if iops.len() < 2 {
        return None;
    }
    let (ia, ib) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
    if let Some((ic, _)) = const_int_of(func, ib) {
        Some((ia, ic, outer_c))
    } else if let Some((ic, _)) = const_int_of(func, ia) {
        Some((ib, ic, outer_c))
    } else {
        None
    }
}

/// Converts an exact byte-aligned mask (`0x00`/`0xff` in every byte of `0..num_bytes`)
/// into its byte-lane bitmask, returning `None` if any byte is partially masked.
fn exact_byte_lane_mask(mask_c: u128, num_bytes: u8) -> Option<u32> {
    let mut lane_mask: u32 = 0;
    for i in 0..num_bytes {
        match (mask_c >> (u32::from(i) * 8)) & 0xff {
            0x00 => {}
            0xff => lane_mask |= 1u32 << i,
            _ => return None,
        }
    }
    Some(lane_mask)
}

/// Recursively matches `val` (resolving up to `depth <= 2` through disjoint `Or`/`Shl` trees,
/// plus exact byte-mask `And` and `ZExt(Trunc)`) as contributing non-overlapping in-place
/// byte lanes of `common_src`.
#[allow(clippy::too_many_arguments)]
fn match_inplace_byte_lanes_rec(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    val: ValueId,
    keep_mask: u32,
    dst_off: u8,
    depth: u8,
    nodes: &mut u32,
    common_src: &mut Option<ValueId>,
    covered: &mut u32,
) -> bool {
    let num_bytes = bits / 8;
    if *nodes >= 32 || func.value_type(val) != Some(res_ty) {
        return false;
    }
    *nodes += 1;
    if keep_mask == 0 {
        return true;
    }

    let record_placed = |src: ValueId,
                         placed: u32,
                         common_src: &mut Option<ValueId>,
                         covered: &mut u32|
     -> bool {
        if func.value_type(src) != Some(res_ty) {
            return false;
        }
        if placed == 0 {
            return true;
        }
        match *common_src {
            None => *common_src = Some(src),
            Some(prev) if prev != src => return false,
            _ => {}
        }
        if (*covered & placed) != 0 {
            return false;
        }
        *covered |= placed;
        true
    };

    if let Some(def) = defining_inst(func, val) {
        let ops = func.inst_raw_operands(&def);
        match def.op {
            Opcode::Or if ops.len() >= 2 && depth <= 2 => {
                return match_inplace_byte_lanes_rec(
                    func,
                    res_ty,
                    bits,
                    ValueId::new(ops[0]),
                    keep_mask,
                    dst_off,
                    depth + 1,
                    nodes,
                    common_src,
                    covered,
                ) && match_inplace_byte_lanes_rec(
                    func,
                    res_ty,
                    bits,
                    ValueId::new(ops[1]),
                    keep_mask,
                    dst_off,
                    depth + 1,
                    nodes,
                    common_src,
                    covered,
                );
            }
            Opcode::Shl if ops.len() >= 2 && depth <= 2 => {
                let Some((sh, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return false;
                };
                if sh % 8 != 0 || sh >= u128::from(bits) {
                    return false;
                }
                let sh_bytes = (sh / 8) as u8;
                let Some(next_dst_off) = dst_off.checked_add(sh_bytes) else {
                    return false;
                };
                let next_keep = keep_mask >> sh_bytes;
                if next_keep != 0 && next_dst_off >= num_bytes {
                    return false;
                }
                return match_inplace_byte_lanes_rec(
                    func,
                    res_ty,
                    bits,
                    ValueId::new(ops[0]),
                    next_keep,
                    next_dst_off,
                    depth + 1,
                    nodes,
                    common_src,
                    covered,
                );
            }
            Opcode::And if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let (inner, mask_c) = if let Some((c, _)) = const_int_of(func, b) {
                    (a, c)
                } else if let Some((c, _)) = const_int_of(func, a) {
                    (b, c)
                } else {
                    return false;
                };
                let Some(m_bytes) = exact_byte_lane_mask(mask_c, num_bytes) else {
                    return false;
                };
                return match_inplace_byte_lanes_rec(
                    func,
                    res_ty,
                    bits,
                    inner,
                    keep_mask & m_bytes,
                    dst_off,
                    depth,
                    nodes,
                    common_src,
                    covered,
                );
            }
            Opcode::ZExt if !ops.is_empty() => {
                let narrow_v = ValueId::new(ops[0]);
                let Some(narrow_bits) = func.value_type(narrow_v).and_then(TypeId::int_bits)
                else {
                    return false;
                };
                if !matches!(narrow_bits, 8 | 16 | 32) || narrow_bits >= bits {
                    return false;
                }
                let Some(ndef) = defining_inst(func, narrow_v) else {
                    return false;
                };
                if ndef.op != Opcode::Trunc {
                    return false;
                }
                let Some(&src_raw) = func.inst_raw_operands(&ndef).first() else {
                    return false;
                };
                let zmask = (1u32 << (narrow_bits / 8)) - 1;
                return match_inplace_byte_lanes_rec(
                    func,
                    res_ty,
                    bits,
                    ValueId::new(src_raw),
                    keep_mask & zmask,
                    dst_off,
                    depth,
                    nodes,
                    common_src,
                    covered,
                );
            }
            Opcode::LShr | Opcode::AShr if ops.len() >= 2 => {
                let Some((rsh, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return false;
                };
                if rsh % 8 != 0 || rsh >= u128::from(bits) {
                    return false;
                }
                let rsh_bytes = (rsh / 8) as u8;
                if rsh_bytes != dst_off {
                    return false;
                }
                let valid_src_bytes = (1u32 << (num_bytes - rsh_bytes)) - 1;
                if def.op == Opcode::AShr && (keep_mask & !valid_src_bytes) != 0 {
                    return false;
                }
                let placed = (keep_mask & valid_src_bytes) << dst_off;
                return record_placed(ValueId::new(ops[0]), placed, common_src, covered);
            }
            _ => {}
        }
    }

    if dst_off == 0 {
        let placed = keep_mask;
        record_placed(val, placed, common_src, covered)
    } else {
        false
    }
}

/// Folds an associative `Or` (or disjoint `Add`) tree over `u16`/`u32`/`u64` whose
/// leaves reassemble every byte lane of the same source value `x` in place back to `x`
/// (with strict non-overlapping coverage).
fn try_fold_identity_byte_reassembly(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
) -> Option<ValueId> {
    let num_bytes = bits / 8;
    let full_mask: u32 = (1u32 << num_bytes) - 1;
    let mut stack = vec![a, b];
    let mut leaves: Vec<ValueId> = Vec::with_capacity(8);
    while let Some(v) = stack.pop() {
        if leaves.len() + stack.len() > 16 {
            return None;
        }
        if let Some(def) = defining_inst(func, v)
            && def.op == Opcode::Or
        {
            let ops = func.inst_raw_operands(&def);
            if ops.len() >= 2 {
                stack.push(ValueId::new(ops[0]));
                stack.push(ValueId::new(ops[1]));
                continue;
            }
        }
        leaves.push(v);
    }
    if leaves.len() < 2 {
        return None;
    }
    let mut common_src: Option<ValueId> = None;
    let mut covered: u32 = 0;
    let mut nodes: u32 = 0;
    for leaf in leaves {
        if !match_inplace_byte_lanes_rec(
            func,
            res_ty,
            bits,
            leaf,
            full_mask,
            0,
            0,
            &mut nodes,
            &mut common_src,
            &mut covered,
        ) {
            return None;
        }
    }
    if covered == full_mask {
        common_src
    } else {
        None
    }
}

/// Returns `true` when `v` is a 128-bit vector whose upper 64 bits (little-endian bytes `8..16`)
/// are provably all zero.
fn vec_upper64_provably_zero(func: &Function, v: ValueId, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(ty) = func.value_type(v) else {
        return false;
    };
    if !ty.is_vec() || ty.byte_size(8) != Some(16) {
        return false;
    }
    let Some(def) = defining_inst(func, v) else {
        return false;
    };
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::ConstZero => true,
        Opcode::ConstVec => match func.aux_consts.get(def.ops_start as usize) {
            Some(ConstData::Vec { bytes, len }) => {
                *len == 16 && bytes[8..16].iter().all(|&b| b == 0)
            }
            _ => false,
        },
        Opcode::Bitcast => ops
            .first()
            .is_some_and(|&r| vec_upper64_provably_zero(func, ValueId::new(r), depth - 1)),
        Opcode::VecSplat => ops
            .first()
            .is_some_and(|&r| const_int_of(func, ValueId::new(r)).is_some_and(|(c, _)| c == 0)),
        Opcode::VecInsertLane if ops.len() >= 2 => {
            let Some((_, lane, _)) = ty.vec_info() else {
                return false;
            };
            let lane_bytes = lane.bytes();
            let start = u32::from(def.aux).saturating_mul(lane_bytes);
            let end = start.saturating_add(lane_bytes);
            let prev = ValueId::new(ops[0]);
            let scalar = ValueId::new(ops[1]);
            if end <= 8 {
                vec_upper64_provably_zero(func, prev, depth - 1)
            } else if start >= 8 {
                const_int_of(func, scalar).is_some_and(|(c, _)| c == 0)
                    && vec_upper64_provably_zero(func, prev, depth - 1)
            } else {
                false
            }
        }
        Opcode::And if ops.len() >= 2 => {
            vec_upper64_provably_zero(func, ValueId::new(ops[0]), depth - 1)
                || vec_upper64_provably_zero(func, ValueId::new(ops[1]), depth - 1)
        }
        Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            vec_upper64_provably_zero(func, ValueId::new(ops[0]), depth - 1)
                && vec_upper64_provably_zero(func, ValueId::new(ops[1]), depth - 1)
        }
        _ => false,
    }
}

/// Matches a contiguous little-endian `Or`-pack of `VecExtractLane(v, 0..N)` covering
/// the low 64 bits of a `V128_I8`/`V128_I16`/`V128_I32` vector.
fn try_fold_vec_extract_pack_lo64(func: &Function, a: ValueId, b: ValueId) -> Option<ValueId> {
    let mut stack: Vec<(ValueId, u32, u8)> = vec![(a, 0, 0), (b, 0, 0)];
    let mut common_vec: Option<(ValueId, TypeId, u8)> = None;
    let mut seen_lanes: u32 = 0;
    let mut leaves: u32 = 0;
    while let Some((mut v, sh_bits, depth)) = stack.pop() {
        if leaves + stack.len() as u32 > 16 || sh_bits >= 64 {
            return None;
        }
        if depth < 12
            && let Some(def) = defining_inst(func, v)
        {
            let ops = func.inst_raw_operands(&def);
            if def.op == Opcode::Or && ops.len() >= 2 {
                stack.push((ValueId::new(ops[0]), sh_bits, depth + 1));
                stack.push((ValueId::new(ops[1]), sh_bits, depth + 1));
                continue;
            }
            if def.op == Opcode::Shl && ops.len() >= 2 {
                let (s, _) = const_int_of(func, ValueId::new(ops[1]))?;
                if s >= 64 {
                    return None;
                }
                let next_sh = sh_bits.checked_add(s as u32)?;
                if next_sh >= 64 {
                    return None;
                }
                stack.push((ValueId::new(ops[0]), next_sh, depth + 1));
                continue;
            }
        }
        leaves += 1;
        let mut expected_mask_bytes: Option<u8> = None;
        if let Some(def) = defining_inst(func, v)
            && def.op == Opcode::And
        {
            let ops = func.inst_raw_operands(&def);
            if ops.len() < 2 {
                return None;
            }
            let (oa, ob) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (inner, m) = if let Some((c, _)) = const_int_of(func, ob) {
                (oa, c)
            } else if let Some((c, _)) = const_int_of(func, oa) {
                (ob, c)
            } else {
                return None;
            };
            let mb = match m {
                0xff => 1u8,
                0xffff => 2u8,
                0xffff_ffff => 4u8,
                _ => return None,
            };
            expected_mask_bytes = Some(mb);
            v = inner;
        }
        while let Some(def) = defining_inst(func, v)
            && def.op == Opcode::ZExt
        {
            let ops = func.inst_raw_operands(&def);
            if ops.is_empty() {
                return None;
            }
            v = ValueId::new(ops[0]);
        }
        let ext_def = defining_inst(func, v)?;
        if ext_def.op != Opcode::VecExtractLane {
            return None;
        }
        let eops = func.inst_raw_operands(&ext_def);
        if eops.is_empty() {
            return None;
        }
        let vec = ValueId::new(eops[0]);
        let vec_ty = func.value_type(vec)?;
        let lane_bytes: u8 = match vec_ty {
            TypeId::V128_I8 => 1,
            TypeId::V128_I16 => 2,
            TypeId::V128_I32 => 4,
            _ => return None,
        };
        if let Some(mb) = expected_mask_bytes
            && mb < lane_bytes
        {
            return None;
        }
        let lane_idx = u32::from(ext_def.aux);
        let num_lanes = 8u32 / u32::from(lane_bytes);
        if lane_idx >= num_lanes || sh_bits != lane_idx * u32::from(lane_bytes) * 8 {
            return None;
        }
        match common_vec {
            None => common_vec = Some((vec, vec_ty, lane_bytes)),
            Some((pv, pt, pb)) if pv != vec || pt != vec_ty || pb != lane_bytes => return None,
            _ => {}
        }
        let bit = 1u32 << lane_idx;
        if (seen_lanes & bit) != 0 {
            return None;
        }
        seen_lanes |= bit;
    }
    let (vec, _, lane_bytes) = common_vec?;
    let num_lanes = 8u32 / u32::from(lane_bytes);
    if leaves >= 2 && seen_lanes == (1u32 << num_lanes) - 1 {
        Some(vec)
    } else {
        None
    }
}

/// Folds `ICmp(Ult|Ule|Ugt|Uge, And(Sub(x, c), 0xff), k)` (and commuted `k <pred> ...`)
/// to `ICmp(..., Sub(x, c), k)` when `x` is provably in `0..=255`, `c, k in 0..=255`,
/// and `c + k < 256` (for `Ule|Ugt`) or `c + k <= 256` (for `Ult|Uge`).
fn try_fold_masked_byte_sub_icmp(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    mask: u128,
) -> Option<Action> {
    let (masked_side, k_val, norm_pred, lhs_is_masked) =
        if let Some((k, _)) = const_int_of(func, b) {
            (a, k & mask, pred, true)
        } else if let Some((k, _)) = const_int_of(func, a) {
            (b, k & mask, swap_icmp_pred(pred), false)
        } else {
            return None;
        };
    if k_val > 255 {
        return None;
    }
    let and_def = defining_inst(func, masked_side)?;
    if and_def.op != Opcode::And {
        return None;
    }
    let aops = func.inst_raw_operands(&and_def);
    if aops.len() < 2 {
        return None;
    }
    let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
    let sub_val = if const_int_of(func, ab).is_some_and(|(m, _)| (m & mask) == 0xff) {
        aa
    } else if const_int_of(func, aa).is_some_and(|(m, _)| (m & mask) == 0xff) {
        ab
    } else {
        return None;
    };
    let sub_def = defining_inst(func, sub_val)?;
    if sub_def.op != Opcode::Sub {
        return None;
    }
    let sops = func.inst_raw_operands(&sub_def);
    if sops.len() < 2 {
        return None;
    }
    let x = ValueId::new(sops[0]);
    let (c_raw, _) = const_int_of(func, ValueId::new(sops[1]))?;
    let c_val = c_raw & mask;
    if c_val > 255 {
        return None;
    }
    let upper_mask = mask & !0xffu128;
    let (xz, _) = kb.get(func, x, mask);
    if (xz & upper_mask) != upper_mask {
        return None;
    }
    let sum = c_val.checked_add(k_val)?;
    let safe = match norm_pred {
        ICmpPred::Ule | ICmpPred::Ugt => sum < 256,
        ICmpPred::Ult | ICmpPred::Uge => sum <= 256,
        _ => false,
    };
    if !safe {
        return None;
    }
    let (lhs, rhs) = if lhs_is_masked {
        (sub_val, b)
    } else {
        (a, sub_val)
    };
    Some(Action::RewriteICmp { pred, lhs, rhs })
}

/// Folds `Or(FCmp(Oeq, x, +inf), FCmp(Oeq, x, -inf))` (any operand order)
/// into `FCmp(Oeq, FAbs(x), +inf)`.
fn try_fold_float_is_inf(func: &Function, a: ValueId, b: ValueId) -> Option<Action> {
    let match_oeq_inf = |v: ValueId| -> Option<(ValueId, TypeId, bool, ValueId)> {
        let def = defining_inst(func, v)?;
        if def.op != Opcode::FCmp || FCmpPred::from_u16(def.aux) != Some(FCmpPred::Oeq) {
            return None;
        }
        let ops = func.inst_raw_operands(&def);
        if ops.len() < 2 {
            return None;
        }
        let (oa, ob) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let (x, c_val, bits, ty) = if let Some((cb, ct)) = const_float_bits(func, ob) {
            (oa, ob, cb, ct)
        } else if let Some((cb, ct)) = const_float_bits(func, oa) {
            (ob, oa, cb, ct)
        } else {
            return None;
        };
        if func.value_type(x) != Some(ty) {
            return None;
        }
        let is_pos = match ty {
            TypeId::F32 if bits == u128::from(f32::INFINITY.to_bits()) => true,
            TypeId::F32 if bits == u128::from(f32::NEG_INFINITY.to_bits()) => false,
            TypeId::F64 if bits == u128::from(f64::INFINITY.to_bits()) => true,
            TypeId::F64 if bits == u128::from(f64::NEG_INFINITY.to_bits()) => false,
            _ => return None,
        };
        Some((x, ty, is_pos, c_val))
    };
    let (x1, ty1, pos1, c1) = match_oeq_inf(a)?;
    let (x2, ty2, pos2, c2) = match_oeq_inf(b)?;
    if x1 != x2 || ty1 != ty2 || pos1 == pos2 {
        return None;
    }
    let pos_inf = if pos1 { c1 } else { c2 };
    Some(Action::RewriteFloatIsInf {
        x: x1,
        fty: ty1,
        pos_inf,
    })
}

fn const_vec_lanes(func: &Function, v: ValueId, vec_ty: TypeId) -> Option<Vec<u64>> {
    let (_, lane, lanes) = vec_ty.vec_info()?;
    let lane_bytes = lane.bytes();
    let lane_bits = lane_bytes * 8;
    let lane_max: u64 = if lane_bits == 64 {
        u64::MAX
    } else {
        (1u64 << lane_bits) - 1
    };
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def = func.insts.get(meta.def as usize)?;
    match def.op {
        Opcode::ConstZero => Some(vec![0u64; lanes as usize]),
        Opcode::VecSplat => {
            let scalar = ValueId::new(*func.inst_raw_operands(def).first()?);
            let (c, _) = const_int_of(func, scalar)?;
            Some(vec![(c as u64) & lane_max; lanes as usize])
        }
        Opcode::ConstVec => {
            let Some(ConstData::Vec { bytes, len }) = func.aux_consts.get(def.ops_start as usize)
            else {
                return None;
            };
            let lane_bytes_usize = lane_bytes as usize;
            let total = lane_bytes_usize.checked_mul(lanes as usize)?;
            if usize::from(*len) != total || bytes.len() < total {
                return None;
            }
            let mut out = Vec::with_capacity(lanes as usize);
            for chunk in bytes[..total].chunks_exact(lane_bytes_usize) {
                let mut val = 0u64;
                for (i, &b) in chunk.iter().enumerate() {
                    val |= u64::from(b) << (i * 8);
                }
                out.push(val);
            }
            Some(out)
        }
        _ => None,
    }
}

/// Folds `And(LShr(x, k_splat), mask_splat)` -> `LShr(x, k_splat)` when `k_splat` is a
/// constant uniform shift (`0 < k < lane_bits`) and every lane of `mask_splat` sets all
/// surviving low bits `0..(lane_bits - k)`.
fn try_fold_vec_and_lshr(
    func: &Function,
    vec_ty: TypeId,
    maybe_lshr: ValueId,
    maybe_mask: ValueId,
) -> Option<ValueId> {
    let (_, lane, _) = vec_ty.vec_info()?;
    let lane_bits = lane.bytes() * 8;
    let lane_max: u64 = if lane_bits == 64 {
        u64::MAX
    } else {
        (1u64 << lane_bits) - 1
    };
    let lshr_def = defining_inst(func, maybe_lshr)?;
    if lshr_def.op != Opcode::LShr {
        return None;
    }
    let lops = func.inst_raw_operands(&lshr_def);
    if lops.len() < 2 {
        return None;
    }
    let k_lanes = const_vec_lanes(func, ValueId::new(lops[1]), vec_ty)?;
    let &k = k_lanes.first()?;
    if k == 0 || k >= u64::from(lane_bits) || k_lanes.iter().any(|&ki| ki != k) {
        return None;
    }
    let mask_lanes = const_vec_lanes(func, maybe_mask, vec_ty)?;
    let surviving = lane_max >> k;
    if mask_lanes.iter().all(|&m| (m & surviving) == surviving) {
        Some(maybe_lshr)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_shifted_mask_icmp(
    func: &Function,
    users: &mut LazyUsers,
    seen_stamp: &mut Vec<u32>,
    use_stamp: &mut u32,
    pred: ICmpPred,
    op_ty: TypeId,
    bits: u8,
    type_mask: u128,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let (val, cmp_raw) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c & type_mask)
    } else if let Some((c, _)) = const_int_of(func, a) {
        (b, c & type_mask)
    } else {
        return None;
    };
    let and_def = defining_inst(func, val)?;
    if and_def.op != Opcode::And {
        return None;
    }
    let and_ops = func.inst_raw_operands(&and_def);
    if and_ops.len() < 2 {
        return None;
    }
    let x0 = ValueId::new(and_ops[0]);
    let x1 = ValueId::new(and_ops[1]);
    let (x, mask_raw) = if let Some((m, _)) = const_int_of(func, x1) {
        (x0, m & type_mask)
    } else if let Some((m, _)) = const_int_of(func, x0) {
        (x1, m & type_mask)
    } else {
        return None;
    };
    if mask_raw == 0 {
        return None;
    }
    // Bit-level `f64::is_finite` / `f32::is_finite` on `Bitcast(float -> int)`:
    // `(bitcast(f) & 0x7ff0_0000_0000_0000) ==/!= 0x7ff0_0000_0000_0000` (and `f32` `0x7f80_0000`)
    // folds straight to `(bitcast(f) << 1) >=u/<u (exp_all_ones << (mant_bits + 1))`.
    if let Some(f_val) = match_float_bitcast_src(func, x, op_ty) {
        let exp_is_finite_mask = match op_ty {
            TypeId::I64 => {
                mask_raw == 0x7ff0_0000_0000_0000
                    && cmp_raw == 0x7ff0_0000_0000_0000
                    && func.value_type(f_val) == Some(TypeId::F64)
            }
            TypeId::I32 => {
                mask_raw == 0x7f80_0000
                    && cmp_raw == 0x7f80_0000
                    && func.value_type(f_val) == Some(TypeId::F32)
            }
            _ => false,
        };
        if exp_is_finite_mask {
            let threshold = if op_ty == TypeId::I64 {
                0x7ffu128 << 53
            } else {
                0xffu128 << 24
            };
            return Some(Action::RewriteFloatIsFinite {
                x: f_val,
                int_ty: op_ty,
                threshold,
                pred: if pred == ICmpPred::Eq {
                    ICmpPred::Uge
                } else {
                    ICmpPred::Ult
                },
            });
        }
    }
    // Handle `((bitcast(f) >> 52) & 0x7ff) ==/!= 0x7ff` (and `f32` `>> 23 & 0xff ==/!= 0xff`)
    // before the `lsb == 0` guard.
    if let Some(act) = try_fold_shifted_exp_is_finite(func, pred, op_ty, a, b) {
        return Some(act);
    }
    let lsb = mask_raw.trailing_zeros();
    if lsb == 0 || lsb >= u32::from(bits) {
        return None;
    }
    if bits > 64 {
        return None;
    }
    let shifted_mask = mask_raw >> lsb;
    if !shifted_mask
        .checked_add(1)
        .is_some_and(u128::is_power_of_two)
    {
        return None;
    }
    let width = shifted_mask.trailing_ones();
    if width == 0 || width > 12 {
        return None;
    }
    if (cmp_raw & !mask_raw) != 0 {
        return Some(Action::ReplaceWithConst(
            TypeId::I1,
            u128::from(pred == ICmpPred::Ne),
        ));
    }
    // Rewrite when `And(x, mask_const)` has a single live use OR every live use is an
    // `ICmp(Eq|Ne, _, const)`. Skip stale entries in the append-only user list that no
    // longer reference `val`.
    let u = users.get_or_build(func);
    let single_use = count_live_uses_with_users(func, u, seen_stamp, use_stamp, val) <= 1;
    let all_eq_ne_const = single_use
        || (val.is_valid()
            && val.index() < u.len()
            && u[val.index()].iter().all(|&u_iid| {
                if func.inst_links[u_iid.index()].block.is_invalid() {
                    return true;
                }
                let ui = func.insts[u_iid.index()];
                let mut still_uses_val = false;
                crate::passes::util::for_each_inst_value_use(func, &ui, |used| {
                    if used == val {
                        still_uses_val = true;
                    }
                });
                if !still_uses_val {
                    return true;
                }
                if ui.op != Opcode::ICmp
                    || !matches!(ICmpPred::from_u16(ui.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                {
                    return false;
                }
                let uops = func.inst_raw_operands(&ui);
                if uops.len() < 2 {
                    return false;
                }
                let lhs = ValueId::new(uops[0]);
                let rhs = ValueId::new(uops[1]);
                (lhs == val && const_int_of(func, rhs).is_some())
                    || (rhs == val && const_int_of(func, lhs).is_some())
            }));
    if !all_eq_ne_const {
        return None;
    }
    Some(Action::RewriteShiftedMaskICmp {
        pred,
        x,
        op_ty,
        lsb,
        width_mask: shifted_mask,
        shifted_cmp: cmp_raw >> lsb,
    })
}

fn all_live_uses_are_eq_ne_zero(
    func: &Function,
    users: &mut LazyUsers,
    target: ValueId,
) -> bool {
    if target.is_invalid() {
        return false;
    }
    let u = users.get_or_build(func);
    let mut visited: Vec<ValueId> = Vec::with_capacity(8);
    all_live_uses_are_eq_ne_zero_rec(func, u, target, 4, true, &mut visited)
}

fn all_live_uses_are_eq_ne_zero_rec(
    func: &Function,
    users: &[Vec<InstId>],
    target: ValueId,
    depth: u8,
    require_use: bool,
    visited: &mut Vec<ValueId>,
) -> bool {
    if target.is_invalid() || target.index() >= users.len() {
        return false;
    }
    if visited.contains(&target) {
        return !require_use;
    }
    if visited.len() >= 16 {
        return false;
    }
    visited.push(target);

    let mut saw_use = false;
    for &u_iid in &users[target.index()] {
        if func.inst_links[u_iid.index()].block.is_invalid() {
            continue;
        }
        saw_use = true;
        let u_inst = func.insts[u_iid.index()];
        let u_ops = func.inst_raw_operands(&u_inst);
        match u_inst.op {
            Opcode::ICmp if u_ops.len() >= 2 => {
                let lhs = ValueId::new(u_ops[0]);
                let rhs = ValueId::new(u_ops[1]);
                let ok = match ICmpPred::from_u16(u_inst.aux) {
                    Some(ICmpPred::Eq | ICmpPred::Ne) => {
                        (lhs == target && const_int_of(func, rhs).is_some_and(|(c, _)| c == 0))
                            || (rhs == target
                                && const_int_of(func, lhs).is_some_and(|(c, _)| c == 0))
                    }
                    Some(ICmpPred::Ule | ICmpPred::Ugt) => {
                        lhs == target && const_int_of(func, rhs).is_some_and(|(c, _)| c == 0)
                    }
                    Some(ICmpPred::Uge | ICmpPred::Ult) => {
                        rhs == target && const_int_of(func, lhs).is_some_and(|(c, _)| c == 0)
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            Opcode::ZExt | Opcode::SExt | Opcode::Or | Opcode::Phi
                if depth > 0
                    && u_inst.result.is_valid()
                    && func.value_type(u_inst.result).is_some_and(TypeId::is_int) =>
            {
                if !all_live_uses_are_eq_ne_zero_rec(
                    func,
                    users,
                    u_inst.result,
                    depth - 1,
                    false,
                    visited,
                ) {
                    return false;
                }
            }
            Opcode::Select
                if depth > 0
                    && u_inst.result.is_valid()
                    && u_ops.len() >= 3
                    && ValueId::new(u_ops[0]) != target
                    && func.value_type(u_inst.result).is_some_and(TypeId::is_int) =>
            {
                if !all_live_uses_are_eq_ne_zero_rec(
                    func,
                    users,
                    u_inst.result,
                    depth - 1,
                    false,
                    visited,
                ) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    saw_use || !require_use
}

fn try_lower_memcmp_call(
    func: &Function,
    module: Option<&Module>,
    users: &mut LazyUsers,
    inst: &Inst,
) -> Option<Action> {
    if inst.result.is_invalid() {
        return None;
    }
    let m = module?;
    let res_ty = func.value_type(inst.result)?;
    if !res_ty.is_int() {
        return None;
    }
    let cd = func.aux_calls.get(inst.aux as usize)?;
    let CallTarget::Direct(callee_id) = cd.target else {
        return None;
    };
    let Some(&FuncEntry::Extern(ext_idx)) = m.func_index.get(callee_id.index()) else {
        return None;
    };
    let ext = m.extern_funcs.get(ext_idx as usize)?;
    let canon = ext.name.strip_prefix('_').unwrap_or(ext.name.as_str());
    if !matches!(canon, "memcmp" | "bcmp") {
        return None;
    }
    if ext.sig.variadic
        || ext.sig.params.len() != 3
        || ext.sig.params[0] != TypeId::PTR
        || ext.sig.params[1] != TypeId::PTR
        || ext.sig.params[2].int_bits().is_none()
        || ext.sig.returns.as_slice() != [res_ty]
    {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() != 3 {
        return None;
    }
    let p1 = ValueId::new(ops[0]);
    let p2 = ValueId::new(ops[1]);
    let len_v = ValueId::new(ops[2]);
    if func.value_type(p1) != Some(TypeId::PTR) || func.value_type(p2) != Some(TypeId::PTR) {
        return None;
    }
    let (n_raw, _) = const_int_of(func, len_v)?;
    let n = usize::try_from(n_raw).ok()?;
    if n > 48 {
        return None;
    }
    if n == 0 {
        return Some(Action::ReplaceWithConst(res_ty, 0));
    }
    if n > 32
        && resolve_immutable_rodata_slice(func, m, p1, 0, n).is_none()
        && resolve_immutable_rodata_slice(func, m, p2, 0, n).is_none()
    {
        return None;
    }
    if !all_live_uses_are_eq_ne_zero(func, users, inst.result) {
        return None;
    }
    Some(Action::LowerMemcmpEqZero {
        p1,
        p2,
        len: n,
        res_ty,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_memcmp_eq_zero_before(
    func: &mut Function,
    module: Option<&Module>,
    before: InstId,
    p1: ValueId,
    p2: ValueId,
    len: usize,
    res_ty: TypeId,
    ptr_int_ty: TypeId,
    users: &mut Vec<Vec<InstId>>,
    mut kb: Option<&mut KnownBits>,
) -> (ValueId, Vec<InstId>) {
    let mut chunks_buf = [(0usize, TypeId::I8, 0usize); 6];
    let count = match len {
        1 => {
            chunks_buf[0] = (0, TypeId::I8, 1);
            1
        }
        2 => {
            chunks_buf[0] = (0, TypeId::I16, 2);
            1
        }
        3 => {
            chunks_buf[0] = (0, TypeId::I16, 2);
            chunks_buf[1] = (2, TypeId::I8, 1);
            2
        }
        4 => {
            chunks_buf[0] = (0, TypeId::I32, 4);
            1
        }
        5..=7 => {
            chunks_buf[0] = (0, TypeId::I32, 4);
            chunks_buf[1] = (len - 4, TypeId::I32, 4);
            2
        }
        8 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            1
        }
        9..=16 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            chunks_buf[1] = (len - 8, TypeId::I64, 8);
            2
        }
        17..=24 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            chunks_buf[1] = (8, TypeId::I64, 8);
            chunks_buf[2] = (len - 8, TypeId::I64, 8);
            3
        }
        25..=32 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            chunks_buf[1] = (8, TypeId::I64, 8);
            chunks_buf[2] = (16, TypeId::I64, 8);
            chunks_buf[3] = (len - 8, TypeId::I64, 8);
            4
        }
        33..=40 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            chunks_buf[1] = (8, TypeId::I64, 8);
            chunks_buf[2] = (16, TypeId::I64, 8);
            chunks_buf[3] = (24, TypeId::I64, 8);
            chunks_buf[4] = (len - 8, TypeId::I64, 8);
            5
        }
        41..=48 => {
            chunks_buf[0] = (0, TypeId::I64, 8);
            chunks_buf[1] = (8, TypeId::I64, 8);
            chunks_buf[2] = (16, TypeId::I64, 8);
            chunks_buf[3] = (24, TypeId::I64, 8);
            chunks_buf[4] = (32, TypeId::I64, 8);
            chunks_buf[5] = (len - 8, TypeId::I64, 8);
            6
        }
        _ => unreachable!("memcmp len capped to 1..=48"),
    };
    let chunks = &chunks_buf[..count];
    let diff_ty = chunks[0].1;
    let mut created: Vec<InstId> = Vec::with_capacity(count * 6 + 4);

    let load_chunk = |func: &mut Function,
                      users: &mut Vec<Vec<InstId>>,
                      kb: &mut Option<&mut KnownBits>,
                      created: &mut Vec<InstId>,
                      base: ValueId,
                      off: usize,
                      ty: TypeId,
                      blen: usize|
     -> ValueId {
        if let Some(bits) = module.and_then(|m| read_immutable_rodata_le_at(func, m, base, off, blen))
        {
            let cv = insert_const_int_before(func, before, ty, bits);
            if let Some(k) = kb.as_deref_mut() {
                k.set_const(cv, bits, ty);
            }
            return cv;
        }
        let ptr = if off == 0 {
            base
        } else {
            let off_v = insert_const_int_before(func, before, ptr_int_ty, off as u128);
            if let Some(k) = kb.as_deref_mut() {
                k.set_const(off_v, off as u128, ptr_int_ty);
            }
            let est = func.insts.len() as u32;
            let pv = func.alloc_value(est, TypeId::PTR, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[base.raw(), off_v.raw()]);
            let piid = func.insert_inst_before(
                before,
                Inst {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    result: pv,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            func.values[pv.index()].def = piid.raw();
            record_user(users, base, piid);
            record_user(users, off_v, piid);
            created.push(piid);
            pv
        };
        let est = func.insts.len() as u32;
        let lv = func.alloc_value(est, ty, ValueFlags::NONE);
        let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), 1]);
        let liid = func.insert_inst_before(
            before,
            Inst {
                op: Opcode::Load,
                flags: InstFlags::NONE,
                result: lv,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        func.values[lv.index()].def = liid.raw();
        record_user(users, ptr, liid);
        created.push(liid);
        lv
    };

    let mut diff_acc: Option<ValueId> = None;
    for &(off, ty, blen) in chunks {
        let a = load_chunk(func, users, &mut kb, &mut created, p1, off, ty, blen);
        let b = load_chunk(func, users, &mut kb, &mut created, p2, off, ty, blen);
        let est = func.insts.len() as u32;
        let xv = func.alloc_value(est, ty, ValueFlags::NONE);
        let (x_start, x_len) = func.push_operands(&[a.raw(), b.raw()]);
        let xiid = func.insert_inst_before(
            before,
            Inst {
                op: Opcode::Xor,
                flags: InstFlags::NONE,
                result: xv,
                ops_start: x_start,
                ops_len: x_len,
                aux: 0,
            },
        );
        func.values[xv.index()].def = xiid.raw();
        record_user(users, a, xiid);
        record_user(users, b, xiid);
        created.push(xiid);

        let term_v = if ty != diff_ty {
            let est_z = func.insts.len() as u32;
            let zv = func.alloc_value(est_z, diff_ty, ValueFlags::NONE);
            let (z_start, z_len) = func.push_operands(&[xv.raw()]);
            let ziid = func.insert_inst_before(
                before,
                Inst {
                    op: Opcode::ZExt,
                    flags: InstFlags::NONE,
                    result: zv,
                    ops_start: z_start,
                    ops_len: z_len,
                    aux: 0,
                },
            );
            func.values[zv.index()].def = ziid.raw();
            record_user(users, xv, ziid);
            created.push(ziid);
            zv
        } else {
            xv
        };

        diff_acc = Some(match diff_acc {
            None => term_v,
            Some(prev) => {
                let est_o = func.insts.len() as u32;
                let ov = func.alloc_value(est_o, diff_ty, ValueFlags::NONE);
                let (o_start, o_len) = func.push_operands(&[prev.raw(), term_v.raw()]);
                let oiid = func.insert_inst_before(
                    before,
                    Inst {
                        op: Opcode::Or,
                        flags: InstFlags::NONE,
                        result: ov,
                        ops_start: o_start,
                        ops_len: o_len,
                        aux: 0,
                    },
                );
                func.values[ov.index()].def = oiid.raw();
                record_user(users, prev, oiid);
                record_user(users, term_v, oiid);
                created.push(oiid);
                ov
            }
        });
    }

    let diff = diff_acc.expect("non-empty memcmp chunk list");
    let zero_v = insert_const_int_before(func, before, diff_ty, 0);
    if let Some(k) = kb {
        k.set_const(zero_v, 0, diff_ty);
    }
    let est_n = func.insts.len() as u32;
    let neq_v = func.alloc_value(est_n, TypeId::I1, ValueFlags::NONE);
    let (n_start, n_len) = func.push_operands(&[diff.raw(), zero_v.raw()]);
    let niid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: neq_v,
            ops_start: n_start,
            ops_len: n_len,
            aux: ICmpPred::Ne as u16,
        },
    );
    func.values[neq_v.index()].def = niid.raw();
    record_user(users, diff, niid);
    record_user(users, zero_v, niid);
    created.push(niid);

    let final_v = if res_ty == TypeId::I1 {
        neq_v
    } else {
        let est_r = func.insts.len() as u32;
        let rv = func.alloc_value(est_r, res_ty, ValueFlags::NONE);
        let (r_start, r_len) = func.push_operands(&[neq_v.raw()]);
        let riid = func.insert_inst_before(
            before,
            Inst {
                op: Opcode::ZExt,
                flags: InstFlags::NONE,
                result: rv,
                ops_start: r_start,
                ops_len: r_len,
                aux: 0,
            },
        );
        func.values[rv.index()].def = riid.raw();
        record_user(users, neq_v, riid);
        created.push(riid);
        rv
    };
    (final_v, created)
}

fn is_sign_bit_lshr(func: &Function, v: ValueId) -> bool {
    let Some(bits) = func.value_type(v).and_then(TypeId::int_bits) else {
        return false;
    };
    if bits <= 1 {
        return false;
    }
    let Some(def) = defining_inst(func, v) else {
        return false;
    };
    if def.op != Opcode::LShr {
        return false;
    }
    let ops = func.inst_raw_operands(&def);
    ops.len() >= 2
        && const_int_of(func, ValueId::new(ops[1]))
            .is_some_and(|(sh, _)| sh == u128::from(bits - 1))
}

fn match_sign_bit_lshr_ne_zero(func: &Function, cmp_inst: &Inst) -> Option<ValueId> {
    if ICmpPred::from_u16(cmp_inst.aux) != Some(ICmpPred::Ne) {
        return None;
    }
    let ops = func.inst_raw_operands(cmp_inst);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    let other = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
        a
    } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
        b
    } else {
        return None;
    };
    is_sign_bit_lshr(func, other).then_some(other)
}

fn swap_icmp_pred(p: ICmpPred) -> ICmpPred {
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

#[inline]
fn fold_inverted_bool_binop(func: &Function, op: Opcode, cond: ValueId, other: ValueId) -> Action {
    if let Some(cdef) = defining_inst(func, cond)
        && cdef.op == Opcode::Not
        && let Some(&inner_raw) = func.inst_raw_operands(&cdef).first()
    {
        Action::RewriteBinaryVals { op, flags: InstFlags::NONE, lhs: ValueId::new(inner_raw), rhs: other }
    } else {
        Action::RewriteInvertedCondBinop { op, cond, other }
    }
}

fn invert_icmp_pred(p: ICmpPred) -> ICmpPred {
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

fn extract_const_icmp(func: &Function, v: ValueId) -> Option<(ValueId, ICmpPred, u128, TypeId, u8)> {
    let def = defining_inst(func, v)?;
    if def.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(def.aux)?;
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(ops[0]);
    let rhs = ValueId::new(ops[1]);
    let op_ty = func.value_type(lhs)?;
    let bits = op_ty.int_bits()?;
    if !(2..=128).contains(&bits) {
        return None;
    }
    if let Some((c, _)) = const_int_of(func, rhs) {
        if const_int_of(func, lhs).is_some() {
            return None;
        }
        Some((lhs, pred, mask_bits(c, bits), op_ty, bits))
    } else if let Some((c, _)) = const_int_of(func, lhs) {
        Some((rhs, swap_icmp_pred(pred), mask_bits(c, bits), op_ty, bits))
    } else {
        None
    }
}

/// Matches `Not(x)`, `Not(Xor(x, C))`, `Xor(Not(x), C)`, `Xor(x, all_ones)`, or
/// `Xor(Xor(x, C), all_ones)` where `(C & outer_mask) == 0`.
/// Returns `(x, is_nonzero_c, existing_not_x)`.
fn match_not_xor_under_mask(
    func: &Function,
    v: ValueId,
    outer_mask: u128,
    full_mask: u128,
) -> Option<(ValueId, bool, Option<ValueId>)> {
    let def = defining_inst(func, v)?;
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::Not if !ops.is_empty() => {
            let inner = ValueId::new(ops[0]);
            if let Some(xdef) = defining_inst(func, inner)
                && xdef.op == Opcode::Xor
            {
                let xops = func.inst_raw_operands(&xdef);
                if xops.len() >= 2 {
                    let (xa, xb) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
                    if let Some((c, _)) = const_int_of(func, xb)
                        && ((c & full_mask) & outer_mask) == 0
                    {
                        return Some((xa, (c & full_mask) != 0, None));
                    }
                    if let Some((c, _)) = const_int_of(func, xa)
                        && ((c & full_mask) & outer_mask) == 0
                    {
                        return Some((xb, (c & full_mask) != 0, None));
                    }
                }
            }
            Some((inner, false, Some(v)))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let (other, c) = if let Some((cv, _)) = const_int_of(func, b) {
                (a, cv & full_mask)
            } else if let Some((cv, _)) = const_int_of(func, a) {
                (b, cv & full_mask)
            } else {
                return None;
            };
            if c == full_mask {
                if let Some(xdef) = defining_inst(func, other)
                    && xdef.op == Opcode::Xor
                {
                    let xops = func.inst_raw_operands(&xdef);
                    if xops.len() >= 2 {
                        let (xa, xb) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
                        if let Some((xc, _)) = const_int_of(func, xb)
                            && ((xc & full_mask) & outer_mask) == 0
                        {
                            return Some((xa, (xc & full_mask) != 0, None));
                        }
                        if let Some((xc, _)) = const_int_of(func, xa)
                            && ((xc & full_mask) & outer_mask) == 0
                        {
                            return Some((xb, (xc & full_mask) != 0, None));
                        }
                    }
                }
                return Some((other, false, Some(v)));
            }
            if (c & outer_mask) == 0
                && let Some(ndef) = defining_inst(func, other)
                && ndef.op == Opcode::Not
                && let Some(&x_raw) = func.inst_raw_operands(&ndef).first()
            {
                return Some((ValueId::new(x_raw), c != 0, Some(other)));
            }
            None
        }
        _ => None,
    }
}

/// Strips redundant outer `And(inner, M_sub)` where `(M_sub & outer_mask) == outer_mask`.
fn strip_covering_and_mask(
    func: &Function,
    mut v: ValueId,
    outer_mask: u128,
    full_mask: u128,
) -> ValueId {
    for _ in 0..4 {
        let Some(def) = defining_inst(func, v) else {
            break;
        };
        if def.op != Opcode::And {
            break;
        }
        let ops = func.inst_raw_operands(&def);
        if ops.len() < 2 {
            break;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if let Some((c, _)) = const_int_of(func, b)
            && ((c & full_mask) & outer_mask) == outer_mask
        {
            v = a;
        } else if let Some((c, _)) = const_int_of(func, a)
            && ((c & full_mask) & outer_mask) == outer_mask
        {
            v = b;
        } else {
            break;
        }
    }
    v
}

/// Matches `term & !(x ^ C)` (or `!(x ^ C) & term`, optionally wrapped in a covering `& M_sub`).
fn extract_swar_not_mask_leaf(
    func: &Function,
    leaf: ValueId,
    outer_mask: u128,
    full_mask: u128,
) -> Option<(ValueId, ValueId, bool, Option<ValueId>)> {
    let inner = strip_covering_and_mask(func, leaf, outer_mask, full_mask);
    let def = defining_inst(func, inner)?;
    if def.op != Opcode::And {
        return None;
    }
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let b_s = strip_covering_and_mask(func, b, outer_mask, full_mask);
    if let Some((x, nz, nx)) = match_not_xor_under_mask(func, b_s, outer_mask, full_mask) {
        return Some((a, x, nz, nx));
    }
    let a_s = strip_covering_and_mask(func, a, outer_mask, full_mask);
    if let Some((x, nz, nx)) = match_not_xor_under_mask(func, a_s, outer_mask, full_mask) {
        return Some((b, x, nz, nx));
    }
    None
}

fn collect_or_leaves(func: &Function, v: ValueId, out: &mut Vec<ValueId>) -> bool {
    if out.len() >= 8 {
        return false;
    }
    if let Some(def) = defining_inst(func, v)
        && def.op == Opcode::Or
    {
        let ops = func.inst_raw_operands(&def);
        if ops.len() >= 2 {
            return collect_or_leaves(func, ValueId::new(ops[0]), out)
                && collect_or_leaves(func, ValueId::new(ops[1]), out);
        }
    }
    out.push(v);
    true
}

fn try_fold_swar_and_or(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
    ca: Option<u128>,
    cb: Option<u128>,
) -> Option<Action> {
    let full_mask = mask_bits(u128::MAX, bits);
    let (expr, outer_mask) = match (ca, cb) {
        (None, Some(c)) => (a, c & full_mask),
        (Some(c), None) => (b, c & full_mask),
        _ => return None,
    };
    if outer_mask == 0 || outer_mask == full_mask {
        return None;
    }
    let edef = defining_inst(func, expr)?;
    if edef.op != Opcode::Or {
        return None;
    }
    let mut leaves: Vec<ValueId> = Vec::with_capacity(4);
    if !collect_or_leaves(func, expr, &mut leaves) || leaves.len() < 2 {
        return None;
    }

    let parsed: Vec<_> = leaves
        .iter()
        .map(|&lf| extract_swar_not_mask_leaf(func, lf, outer_mask, full_mask))
        .collect();

    for cand in &parsed {
        let Some(&(_, cand_x, _, _)) = cand.as_ref() else {
            continue;
        };
        let mut matched_terms = Vec::new();
        let mut unmatched_terms = Vec::new();
        let mut existing_not_x = None;
        for (idx, p) in parsed.iter().enumerate() {
            if let Some(&(term, x, _, nx)) = p.as_ref()
                && x == cand_x
            {
                matched_terms.push(term);
                if existing_not_x.is_none() && nx.is_some() {
                    existing_not_x = nx;
                }
            } else {
                unmatched_terms.push(leaves[idx]);
            }
        }
        if matched_terms.len() >= 2 {
            return Some(Action::FoldSwarNotMask {
                matched_terms,
                unmatched_terms,
                x: cand_x,
                existing_not_x,
                mask: outer_mask,
                ty: res_ty,
            });
        }
    }
    None
}

fn try_fold_swar_or_pushed_mask(
    func: &Function,
    res_ty: TypeId,
    bits: u8,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let full_mask = mask_bits(u128::MAX, bits);
    let split_and_const = |v: ValueId| -> Option<(ValueId, u128)> {
        let def = defining_inst(func, v)?;
        if def.op != Opcode::And {
            return None;
        }
        let ops = func.inst_raw_operands(&def);
        if ops.len() < 2 {
            return None;
        }
        let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if let Some((c, _)) = const_int_of(func, r) {
            Some((l, c & full_mask))
        } else if let Some((c, _)) = const_int_of(func, l) {
            Some((r, c & full_mask))
        } else {
            None
        }
    };
    let (a_in, ma) = split_and_const(a)?;
    let (b_in, mb) = split_and_const(b)?;
    if ma != mb || ma == 0 || ma == full_mask {
        return None;
    }
    let (ta, xa, _, nxa) = extract_swar_not_mask_leaf(func, a_in, ma, full_mask)?;
    let (tb, xb, _, nxb) = extract_swar_not_mask_leaf(func, b_in, mb, full_mask)?;
    if xa != xb {
        return None;
    }
    Some(Action::FoldSwarNotMask {
        matched_terms: vec![ta, tb],
        unmatched_terms: Vec::new(),
        x: xa,
        existing_not_x: nxa.or(nxb),
        mask: ma,
        ty: res_ty,
    })
}

#[path = "instcombine_wave23.rs"]
mod instcombine_wave23;
use instcombine_wave23::*;

/// Folds `ICmp(Eq|Ne, Select(cond, C_t, C_f), C_k)` and `ICmp(Eq|Ne, ZExt(cond_i1, T), C_k)`
/// directly to `cond`, `Not(cond)`, or a boolean constant.
/// Reads raw IEEE-754 bit pattern and type from a scalar `ConstFloat`.
fn const_float_bits(func: &Function, v: ValueId) -> Option<(u128, TypeId)> {
    let def = defining_inst(func, v)?;
    if def.op != Opcode::ConstFloat {
        return None;
    }
    let ty = func.value_type(v)?;
    match func.aux_consts.get(def.ops_start as usize)? {
        &ConstData::Float(bits) => Some((bits, ty)),
        _ => None,
    }
}

#[inline]
fn swap_signed_eq_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        other => other,
    }
}

/// Folds `ICmp(Slt|Sle|Sgt|Sge, SExt(x, wide), C)` (and symmetric `C <pred> SExt(x, wide)`)
/// to a narrow `ICmp` on `x` when `C` fits inside signed `x_bits`, or directly to a boolean
/// constant when `C` is at or beyond `x`'s signed min/max boundary.
fn try_fold_sext_signed_cmp(
    func: &Function,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    bits: u8,
) -> Option<Action> {
    let check_side = |val: ValueId, const_side: ValueId, eff_pred: ICmpPred| -> Option<Action> {
        let (cv, _) = const_int_of(func, const_side)?;
        let def = defining_inst(func, val)?;
        if def.op != Opcode::SExt {
            return None;
        }
        let x = ValueId::new(*func.inst_raw_operands(&def).first()?);
        let x_ty = func.value_type(x)?;
        let x_bits = x_ty.int_bits()?;
        if x_bits == 0 || x_bits >= bits {
            return None;
        }
        let min_s: i128 = -(1i128 << (x_bits - 1));
        let max_s: i128 = (1i128 << (x_bits - 1)) - 1;
        let c_s = sign_extend_bits(cv, bits);
        if c_s < min_s {
            let res = matches!(eff_pred, ICmpPred::Sgt | ICmpPred::Sge);
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
        }
        if c_s > max_s {
            let res = matches!(eff_pred, ICmpPred::Slt | ICmpPred::Sle);
            return Some(Action::ReplaceWithConst(TypeId::I1, u128::from(res)));
        }
        if c_s == min_s {
            if eff_pred == ICmpPred::Slt {
                return Some(Action::ReplaceWithConst(TypeId::I1, 0));
            }
            if eff_pred == ICmpPred::Sge {
                return Some(Action::ReplaceWithConst(TypeId::I1, 1));
            }
        }
        if c_s == max_s {
            if eff_pred == ICmpPred::Sgt {
                return Some(Action::ReplaceWithConst(TypeId::I1, 0));
            }
            if eff_pred == ICmpPred::Sle {
                return Some(Action::ReplaceWithConst(TypeId::I1, 1));
            }
        }
        // Avoid emitting signed relational `ICmp` on `TypeId::I1` (`0 => 0`, `1 => -1`).
        if x_bits == 1 {
            return match (eff_pred, c_s) {
                (ICmpPred::Slt, 0) | (ICmpPred::Sle, -1) => Some(Action::ReplaceWithValue(x)),
                (ICmpPred::Sge, 0) | (ICmpPred::Sgt, -1) => Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: x,
                }),
                _ => None,
            };
        }
        let c_narrow = mask_bits(c_s as u128, x_bits);
        Some(Action::RewriteICmpConst {
            pred: eff_pred,
            lhs: x,
            rhs_const: c_narrow,
            op_ty: x_ty,
        })
    };
    check_side(a, b, pred).or_else(|| check_side(b, a, swap_signed_eq_pred(pred)))
}

/// Evaluates `ICmp(p, px, py)` across trichotomy states `[a < b, a == b, a > b]` when
/// `(px, py)` compares `(a, b)` (or `(b, a)`) with compatible signedness.
fn eval_pred_on_trichotomy(
    pred: ICmpPred,
    px: ValueId,
    py: ValueId,
    a: ValueId,
    b: ValueId,
    is_signed: bool,
) -> Option<[bool; 3]> {
    let eff = if px == a && py == b {
        pred
    } else if px == b && py == a {
        match pred {
            ICmpPred::Eq => ICmpPred::Eq,
            ICmpPred::Ne => ICmpPred::Ne,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
        }
    } else {
        return None;
    };
    match eff {
        ICmpPred::Eq => Some([false, true, false]),
        ICmpPred::Ne => Some([true, false, true]),
        ICmpPred::Ult if !is_signed => Some([true, false, false]),
        ICmpPred::Ule if !is_signed => Some([true, true, false]),
        ICmpPred::Ugt if !is_signed => Some([false, false, true]),
        ICmpPred::Uge if !is_signed => Some([false, true, true]),
        ICmpPred::Slt if is_signed => Some([true, false, false]),
        ICmpPred::Sle if is_signed => Some([true, true, false]),
        ICmpPred::Sgt if is_signed => Some([false, false, true]),
        ICmpPred::Sge if is_signed => Some([false, true, true]),
        _ => None,
    }
}

/// Evaluates an `Ord::cmp` leaf or nested `Select`/`ZExt`/`SExt` over `[a < b, a == b, a > b]`,
/// returning values strictly in `{-1, 0, 1}`.
fn eval_ord_expr(
    func: &Function,
    v: ValueId,
    w: u8,
    neg_one: u128,
    cand: (ValueId, ValueId, bool),
    depth: u8,
) -> Option<[i8; 3]> {
    let (a, b, is_signed) = cand;
    if depth == 0 {
        return None;
    }
    if let Some((c, _)) = const_int_of(func, v) {
        let m = mask_bits(c, w);
        return if m == 0 {
            Some([0, 0, 0])
        } else if m == 1 {
            Some([1, 1, 1])
        } else if m == neg_one {
            Some([-1, -1, -1])
        } else {
            None
        };
    }
    let def = defining_inst(func, v)?;
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::ZExt if !ops.is_empty() => {
            let src_def = defining_inst(func, ValueId::new(ops[0]))?;
            if src_def.op != Opcode::ICmp {
                return None;
            }
            let sops = func.inst_raw_operands(&src_def);
            if sops.len() < 2 {
                return None;
            }
            let sp = ICmpPred::from_u16(src_def.aux)?;
            let t = eval_pred_on_trichotomy(
                sp,
                ValueId::new(sops[0]),
                ValueId::new(sops[1]),
                a,
                b,
                is_signed,
            )?;
            Some([i8::from(t[0]), i8::from(t[1]), i8::from(t[2])])
        }
        Opcode::SExt if !ops.is_empty() => {
            let src_def = defining_inst(func, ValueId::new(ops[0]))?;
            if src_def.op != Opcode::ICmp {
                return None;
            }
            let sops = func.inst_raw_operands(&src_def);
            if sops.len() < 2 {
                return None;
            }
            let sp = ICmpPred::from_u16(src_def.aux)?;
            let t = eval_pred_on_trichotomy(
                sp,
                ValueId::new(sops[0]),
                ValueId::new(sops[1]),
                a,
                b,
                is_signed,
            )?;
            Some([
                if t[0] { -1 } else { 0 },
                if t[1] { -1 } else { 0 },
                if t[2] { -1 } else { 0 },
            ])
        }
        Opcode::Select if ops.len() >= 3 => {
            let cdef = defining_inst(func, ValueId::new(ops[0]))?;
            if cdef.op != Opcode::ICmp {
                return None;
            }
            let cops = func.inst_raw_operands(&cdef);
            if cops.len() < 2 {
                return None;
            }
            let cp = ICmpPred::from_u16(cdef.aux)?;
            let c_tri = eval_pred_on_trichotomy(
                cp,
                ValueId::new(cops[0]),
                ValueId::new(cops[1]),
                a,
                b,
                is_signed,
            )?;
            let tv = eval_ord_expr(func, ValueId::new(ops[1]), w, neg_one, cand, depth - 1)?;
            let fv = eval_ord_expr(func, ValueId::new(ops[2]), w, neg_one, cand, depth - 1)?;
            Some([
                if c_tri[0] { tv[0] } else { fv[0] },
                if c_tri[1] { tv[1] } else { fv[1] },
                if c_tri[2] { tv[2] } else { fv[2] },
            ])
        }
        _ => None,
    }
}

/// Collects candidate `(lhs, rhs, is_signed)` pairs from relational `ICmp` nodes inside an
/// `Ord::cmp` expression tree (depth-bounded).
fn collect_ord_candidate(
    func: &Function,
    v: ValueId,
    depth: u8,
) -> Option<(ValueId, ValueId, bool)> {
    if depth == 0 {
        return None;
    }
    let def = defining_inst(func, v)?;
    let ops = func.inst_raw_operands(&def);
    match def.op {
        Opcode::ICmp if ops.len() >= 2 => {
            let p = ICmpPred::from_u16(def.aux)?;
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let ty = func.value_type(lhs)?;
            if !ty.is_int() || func.value_type(rhs) != Some(ty) {
                return None;
            }
            match p {
                ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge => {
                    Some((lhs, rhs, false))
                }
                ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge => {
                    Some((lhs, rhs, true))
                }
                ICmpPred::Eq | ICmpPred::Ne => None,
            }
        }
        Opcode::Select if ops.len() >= 3 => collect_ord_candidate(func, ValueId::new(ops[0]), depth - 1)
            .or_else(|| collect_ord_candidate(func, ValueId::new(ops[1]), depth - 1))
            .or_else(|| collect_ord_candidate(func, ValueId::new(ops[2]), depth - 1)),
        Opcode::ZExt | Opcode::SExt if !ops.is_empty() => {
            collect_ord_candidate(func, ValueId::new(ops[0]), depth - 1)
        }
        _ => None,
    }
}

/// Folds 3-way `Ord::cmp(a, b)` comparisons against `0` (with optional outer `SExt`) into a
/// single `ICmp` on `(a, b)`.
fn try_fold_three_way_cmp_zero(
    func: &Function,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let (mut ord_v, eff_pred) = if const_int_of(func, b).is_some_and(|(c, _)| c == 0) {
        (a, pred)
    } else if const_int_of(func, a).is_some_and(|(c, _)| c == 0) {
        (b, swap_signed_eq_pred(pred))
    } else {
        return None;
    };

    // Peel optional `SExt` wrappers (never `ZExt`, which changes `-1` to positive!).
    for _ in 0..2 {
        let Some(def) = defining_inst(func, ord_v) else {
            break;
        };
        if def.op != Opcode::SExt {
            break;
        }
        let &inner_raw = func.inst_raw_operands(&def).first()?;
        ord_v = ValueId::new(inner_raw);
    }

    let w = func.value_type(ord_v)?.int_bits()?;
    if w < 2 {
        return None;
    }
    let def = defining_inst(func, ord_v)?;
    if def.op != Opcode::Select {
        return None;
    }
    let (cand_a, cand_b, is_signed) = collect_ord_candidate(func, ord_v, 3)?;
    let neg_one = mask_bits(!0u128, w);
    let tri = eval_ord_expr(func, ord_v, w, neg_one, (cand_a, cand_b, is_signed), 3)?;
    let (lhs, rhs) = if tri == [-1, 0, 1] {
        (cand_a, cand_b)
    } else if tri == [1, 0, -1] {
        (cand_b, cand_a)
    } else {
        return None;
    };
    let mapped_pred = match (eff_pred, is_signed) {
        (ICmpPred::Eq, _) => ICmpPred::Eq,
        (ICmpPred::Ne, _) => ICmpPred::Ne,
        (ICmpPred::Slt, true) => ICmpPred::Slt,
        (ICmpPred::Sle, true) => ICmpPred::Sle,
        (ICmpPred::Sgt, true) => ICmpPred::Sgt,
        (ICmpPred::Sge, true) => ICmpPred::Sge,
        (ICmpPred::Slt, false) => ICmpPred::Ult,
        (ICmpPred::Sle, false) => ICmpPred::Ule,
        (ICmpPred::Sgt, false) => ICmpPred::Ugt,
        (ICmpPred::Sge, false) => ICmpPred::Uge,
        _ => return None,
    };
    Some(Action::RewriteICmp {
        pred: mapped_pred,
        lhs,
        rhs,
    })
}

fn match_float_bitcast_src(func: &Function, mut v: ValueId, int_ty: TypeId) -> Option<ValueId> {
    let (expected_fty, abs_mask) = match int_ty {
        TypeId::I64 => (TypeId::F64, 0x7fff_ffff_ffff_ffffu128),
        TypeId::I32 => (TypeId::F32, 0x7fff_ffffu128),
        _ => return None,
    };
    // Peel a single sign-bit clear (`x & 0x7fff_ffff_ffff_ffff` / `0x7fff_ffff`) emitted
    // by `f64::abs()` / `f64::is_finite()` `mant == 0`-first lowerings.
    if let Some(def) = defining_inst(func, v)
        && def.op == Opcode::And
    {
        let ops = func.inst_raw_operands(&def);
        if ops.len() >= 2 {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).is_some_and(|(m, _)| (m & abs_mask) == abs_mask) {
                v = a;
            } else if const_int_of(func, a).is_some_and(|(m, _)| (m & abs_mask) == abs_mask) {
                v = b;
            }
        }
    }
    let def = defining_inst(func, v)?;
    if def.op != Opcode::Bitcast {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(&def).first()?);
    (func.value_type(src) == Some(expected_fty)).then_some(src)
}

/// Folds `((bitcast(f) >> 52) & 0x7ff) ==/!= 0x7ff` (and `f32` `>> 23 & 0xff ==/!= 0xff`)
/// into `(bitcast(f) << 1) >=u/<u (exp_all_ones << (mant_bits + 1))`.
fn try_fold_shifted_exp_is_finite(
    func: &Function,
    pred: ICmpPred,
    op_ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let (exp_mask, shift, threshold) = match op_ty {
        TypeId::I64 => (0x7ffu128, 52u128, 0x7ffu128 << 53),
        TypeId::I32 => (0xffu128, 23u128, 0xffu128 << 24),
        _ => return None,
    };
    let (val, cmp_c) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c)
    } else if let Some((c, _)) = const_int_of(func, a) {
        (b, c)
    } else {
        return None;
    };
    if cmp_c != exp_mask {
        return None;
    }
    let and_def = defining_inst(func, val)?;
    if and_def.op != Opcode::And {
        return None;
    }
    let and_ops = func.inst_raw_operands(&and_def);
    if and_ops.len() < 2 {
        return None;
    }
    let (shifted, m) = if let Some((cm, _)) = const_int_of(func, ValueId::new(and_ops[1])) {
        (ValueId::new(and_ops[0]), cm)
    } else if let Some((cm, _)) = const_int_of(func, ValueId::new(and_ops[0])) {
        (ValueId::new(and_ops[1]), cm)
    } else {
        return None;
    };
    if m != exp_mask {
        return None;
    }
    let shr_def = defining_inst(func, shifted)?;
    if shr_def.op != Opcode::LShr {
        return None;
    }
    let shr_ops = func.inst_raw_operands(&shr_def);
    if shr_ops.len() < 2 || const_int_of(func, ValueId::new(shr_ops[1])).map(|(c, _)| c) != Some(shift)
    {
        return None;
    }
    let f_val = match_float_bitcast_src(func, ValueId::new(shr_ops[0]), op_ty)?;
    Some(Action::RewriteFloatIsFinite {
        x: f_val,
        int_ty: op_ty,
        threshold,
        pred: if pred == ICmpPred::Eq {
            ICmpPred::Uge
        } else {
            ICmpPred::Ult
        },
    })
}

fn cond_relation(func: &Function, c1: ValueId, c2: ValueId) -> Option<bool> {
    if c1 == c2 {
        return Some(true);
    }
    let unwrap_not = |mut v: ValueId| -> (ValueId, bool) {
        let mut flipped = false;
        for _ in 0..2 {
            if let Some(d) = defining_inst(func, v)
                && d.op == Opcode::Not
                && let Some(&inner) = func.inst_raw_operands(&d).first()
            {
                v = ValueId::new(inner);
                flipped = !flipped;
            } else {
                break;
            }
        }
        (v, flipped)
    };
    let (u1, f1) = unwrap_not(c1);
    let (u2, f2) = unwrap_not(c2);
    if u1 == u2 {
        return Some(f1 == f2);
    }
    let d1 = defining_inst(func, u1)?;
    let d2 = defining_inst(func, u2)?;
    if d1.op != Opcode::ICmp || d2.op != Opcode::ICmp {
        return None;
    }
    let p1 = ICmpPred::from_u16(d1.aux)?;
    let p2 = ICmpPred::from_u16(d2.aux)?;
    let ops1 = func.inst_raw_operands(&d1);
    let ops2 = func.inst_raw_operands(&d2);
    if ops1.len() < 2 || ops2.len() < 2 {
        return None;
    }
    let (a1, b1) = (ValueId::new(ops1[0]), ValueId::new(ops1[1]));
    let (a2, b2) = (ValueId::new(ops2[0]), ValueId::new(ops2[1]));
    let eff_p2 = if a1 == a2 && b1 == b2 {
        p2
    } else if a1 == b2 && b1 == a2 {
        swap_icmp_pred(p2)
    } else {
        return None;
    };
    if p1 == eff_p2 {
        Some(f1 == f2)
    } else if p1 == invert_icmp_pred(eff_p2) {
        Some(f1 != f2)
    } else {
        None
    }
}

/// Folds `ICmp(Eq|Ne|Ult|Ule|Ugt|Uge, [ZExt|Trunc](Select(scond, arm, niche_C)), C)` where
/// `scond` proves an unsigned upper bound `arm <u K` and `niche_C` is a constant (Rust
/// `Option<Enum>` niche discriminants and bounds checks).
fn try_fold_niche_select_cmp(
    func: &Function,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    bits: u8,
) -> Option<Action> {
    let (val, c_raw, eff_pred) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c, pred)
    } else if let Some((c, _)) = const_int_of(func, a) {
        (b, c, swap_icmp_pred(pred))
    } else {
        return None;
    };
    let mask = mask_bits(u128::MAX, bits);
    let c_masked = c_raw & mask;

    // Peel optional `ZExt` or `Trunc` around `Select`.
    let (sel_v, wrap_op) = if let Some(d) = defining_inst(func, val)
        && matches!(d.op, Opcode::ZExt | Opcode::Trunc)
        && let Some(&inner) = func.inst_raw_operands(&d).first()
    {
        (ValueId::new(inner), Some(d.op))
    } else {
        (val, None)
    };
    let sel_bits = func.value_type(sel_v)?.int_bits()?;
    let sel_mask = mask_bits(u128::MAX, sel_bits);

    let sdef = defining_inst(func, sel_v)?;
    if sdef.op != Opcode::Select {
        return None;
    }
    let sops = func.inst_raw_operands(&sdef);
    if sops.len() < 3 {
        return None;
    }
    let scond = ValueId::new(sops[0]);
    let st = ValueId::new(sops[1]);
    let sf = ValueId::new(sops[2]);
    let cdef = defining_inst(func, scond)?;
    if cdef.op != Opcode::ICmp {
        return None;
    }
    let cpred = ICmpPred::from_u16(cdef.aux)?;
    let cops = func.inst_raw_operands(&cdef);
    if cops.len() < 2 {
        return None;
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (bounded_x, upper_excl, in_range_is_true) = match (
        cpred,
        const_int_of(func, cl),
        const_int_of(func, cr),
    ) {
        (ICmpPred::Ult, None, Some((k, _))) => (cl, k, true),
        (ICmpPred::Ule, None, Some((k, _))) => (cl, k.checked_add(1)?, true),
        (ICmpPred::Ugt, Some((k, _)), None) => (cr, k, true),
        (ICmpPred::Uge, Some((k, _)), None) => (cr, k.checked_add(1)?, true),
        (ICmpPred::Uge, None, Some((k, _))) => (cl, k, false),
        (ICmpPred::Ugt, None, Some((k, _))) => (cl, k.checked_add(1)?, false),
        (ICmpPred::Ule, Some((k, _)), None) => (cr, k, false),
        (ICmpPred::Ult, Some((k, _)), None) => (cr, k.checked_add(1)?, false),
        _ => return None,
    };
    if upper_excl == 0 {
        return None;
    }
    // Ensure `in_range_arm` cannot wrap when truncated to `sel_bits` or to `bits`.
    let max_no_wrap = |w: u8| -> Option<u128> {
        if w >= 128 {
            None
        } else {
            Some(1u128 << w)
        }
    };
    if let Some(lim) = max_no_wrap(sel_bits)
        && upper_excl > lim
    {
        return None;
    }
    if wrap_op == Some(Opcode::Trunc)
        && let Some(lim) = max_no_wrap(bits)
        && upper_excl > lim
    {
        return None;
    }

    let (in_range_arm, niche_arm) = if in_range_is_true { (st, sf) } else { (sf, st) };
    let (niche_raw, _) = const_int_of(func, niche_arm)?;
    let niche_val = match wrap_op {
        Some(Opcode::ZExt) => niche_raw & sel_mask,
        Some(Opcode::Trunc) => niche_raw & mask,
        _ => niche_raw & mask,
    };
    let arm_matches = in_range_arm == bounded_x
        || defining_inst(func, in_range_arm).is_some_and(|d| {
            matches!(d.op, Opcode::Trunc | Opcode::ZExt)
                && func
                    .inst_raw_operands(&d)
                    .first()
                    .is_some_and(|&r| ValueId::new(r) == bounded_x)
        })
        || defining_inst(func, bounded_x).is_some_and(|d| {
            d.op == Opcode::ZExt
                && func
                    .inst_raw_operands(&d)
                    .first()
                    .is_some_and(|&r| ValueId::new(r) == in_range_arm)
        });
    if !arm_matches {
        return None;
    }

    let niche_res = eval_icmp(eff_pred, niche_val, c_masked, bits);
    let in_range_res = match eff_pred {
        ICmpPred::Eq if c_masked >= upper_excl => Some(false),
        ICmpPred::Ne if c_masked >= upper_excl => Some(true),
        ICmpPred::Ult if c_masked >= upper_excl => Some(true),
        ICmpPred::Ult if c_masked == 0 => Some(false),
        ICmpPred::Ule if c_masked >= upper_excl - 1 => Some(true),
        ICmpPred::Ugt if c_masked >= upper_excl - 1 => Some(false),
        ICmpPred::Uge if c_masked >= upper_excl => Some(false),
        ICmpPred::Uge if c_masked == 0 => Some(true),
        _ => None,
    }?;

    match (in_range_res, niche_res) {
        (true, true) => Some(Action::ReplaceWithConst(TypeId::I1, 1)),
        (false, false) => Some(Action::ReplaceWithConst(TypeId::I1, 0)),
        (true, false) => {
            if in_range_is_true {
                Some(Action::ReplaceWithValue(scond))
            } else {
                Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: scond,
                })
            }
        }
        (false, true) => {
            if in_range_is_true {
                Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: scond,
                })
            } else {
                Some(Action::ReplaceWithValue(scond))
            }
        }
    }
}

fn eval_icmp_known_const(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    val: ValueId,
    ck: u128,
    bits: u8,
) -> Option<bool> {
    eval_icmp_known_const_depth(func, kb, pred, val, ck, bits, 0)
}

fn eval_icmp_known_const_depth(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    val: ValueId,
    ck: u128,
    bits: u8,
    depth: u8,
) -> Option<bool> {
    let mask = mask_bits(u128::MAX, bits);
    let ck_m = ck & mask;
    if let Some((cv, _)) = const_int_of(func, val) {
        return Some(eval_icmp(pred, cv & mask, ck_m, bits));
    }
    if depth < 4
        && let Some(def) = defining_inst(func, val)
    {
        if def.op == Opcode::Select {
            let ops = func.inst_raw_operands(&def);
            if ops.len() >= 3
                && let Some(tr) = eval_icmp_known_const_depth(
                    func,
                    kb,
                    pred,
                    ValueId::new(ops[1]),
                    ck_m,
                    bits,
                    depth + 1,
                )
                && let Some(fr) = eval_icmp_known_const_depth(
                    func,
                    kb,
                    pred,
                    ValueId::new(ops[2]),
                    ck_m,
                    bits,
                    depth + 1,
                )
                && tr == fr
            {
                return Some(tr);
            }
        } else if def.op == Opcode::ZExt
            && matches!(
                pred,
                ICmpPred::Eq
                    | ICmpPred::Ne
                    | ICmpPred::Ult
                    | ICmpPred::Ule
                    | ICmpPred::Ugt
                    | ICmpPred::Uge
            )
            && let Some(&inner_raw) = func.inst_raw_operands(&def).first()
        {
            let inner = ValueId::new(inner_raw);
            if let Some(in_bits) = func.value_type(inner).and_then(TypeId::int_bits)
                && in_bits < bits
            {
                let in_mask = mask_bits(u128::MAX, in_bits);
                if ck_m <= in_mask
                    && let Some(r) = eval_icmp_known_const_depth(
                        func,
                        kb,
                        pred,
                        inner,
                        ck_m,
                        in_bits,
                        depth + 1,
                    )
                {
                    return Some(r);
                }
            }
        }
    }
    let (vz, vo) = kb.get(func, val, mask);
    let umin = vo;
    let umax = (!vz) & mask;
    match pred {
        ICmpPred::Eq => {
            if (ck_m & vz) != 0 || ((!ck_m & mask) & vo) != 0 {
                Some(false)
            } else if umin == umax {
                Some(umin == ck_m)
            } else {
                None
            }
        }
        ICmpPred::Ne => {
            if (ck_m & vz) != 0 || ((!ck_m & mask) & vo) != 0 {
                Some(true)
            } else if umin == umax {
                Some(umin != ck_m)
            } else {
                None
            }
        }
        ICmpPred::Ult => {
            if umax < ck_m {
                Some(true)
            } else if umin >= ck_m {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ule => {
            if umax <= ck_m {
                Some(true)
            } else if umin > ck_m {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ugt => {
            if umin > ck_m {
                Some(true)
            } else if umax <= ck_m {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Uge => {
            if umin >= ck_m {
                Some(true)
            } else if umax < ck_m {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge => {
            let sign_bit = 1u128 << (bits - 1);
            let (smin, smax) = if (vz & sign_bit) != 0 {
                (umin as i128, umax as i128)
            } else if (vo & sign_bit) != 0 {
                (sign_extend_bits(umin, bits), sign_extend_bits(umax, bits))
            } else {
                (
                    sign_extend_bits(umin | sign_bit, bits),
                    sign_extend_bits(umax & !sign_bit, bits),
                )
            };
            let cs = sign_extend_bits(ck_m, bits);
            match pred {
                ICmpPred::Slt => {
                    if smax < cs {
                        Some(true)
                    } else if smin >= cs {
                        Some(false)
                    } else {
                        None
                    }
                }
                ICmpPred::Sle => {
                    if smax <= cs {
                        Some(true)
                    } else if smin > cs {
                        Some(false)
                    } else {
                        None
                    }
                }
                ICmpPred::Sgt => {
                    if smin > cs {
                        Some(true)
                    } else if smax <= cs {
                        Some(false)
                    } else {
                        None
                    }
                }
                ICmpPred::Sge => {
                    if smin >= cs {
                        Some(true)
                    } else if smax < cs {
                        Some(false)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
    }
}

fn try_fold_select_cmp_const(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    bits: u8,
) -> Option<Action> {
    let (val, ck, eff_pred) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c, pred)
    } else if let Some((c, _)) = const_int_of(func, a) {
        (b, c, swap_icmp_pred(pred))
    } else {
        return None;
    };
    let (sel_val, sel_bits) = if let Some(d) = defining_inst(func, val)
        && d.op == Opcode::ZExt
        && matches!(
            eff_pred,
            ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
        )
        && let Some(&inner_raw) = func.inst_raw_operands(&d).first()
    {
        let inner = ValueId::new(inner_raw);
        let in_bits = func.value_type(inner)?.int_bits()?;
        let in_mask = mask_bits(u128::MAX, in_bits);
        let ck_m = ck & mask_bits(u128::MAX, bits);
        if ck_m <= in_mask {
            (inner, in_bits)
        } else {
            (val, bits)
        }
    } else {
        (val, bits)
    };
    let def = defining_inst(func, sel_val)?;
    if def.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(&def);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let tv = ValueId::new(ops[1]);
    let fv = ValueId::new(ops[2]);
    let t_res = eval_icmp_known_const(func, kb, eff_pred, tv, ck, sel_bits)?;
    let f_res = eval_icmp_known_const(func, kb, eff_pred, fv, ck, sel_bits)?;
    match (t_res, f_res) {
        (true, true) => Some(Action::ReplaceWithConst(TypeId::I1, 1)),
        (false, false) => Some(Action::ReplaceWithConst(TypeId::I1, 0)),
        (true, false) => Some(Action::ReplaceWithValue(cond)),
        (false, true) => Some(Action::RewriteUnary {
            op: Opcode::Not,
            src: cond,
        }),
    }
}

fn try_fold_eq_select_or_zext_bool(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
) -> Option<Action> {
    let (val, ck) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c)
    } else if let Some((c, _)) = const_int_of(func, a) {
        (b, c)
    } else {
        return None;
    };
    let def = defining_inst(func, val)?;
    let ops = func.inst_raw_operands(&def);
    let is_eq = pred == ICmpPred::Eq;
    match def.op {
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            let bits = func.value_type(val)?.int_bits()?;
            let mask = mask_bits(u128::MAX, bits);
            let ck_m = ck & mask;
            let mut known_cmp = |v: ValueId| -> Option<bool> {
                if let Some((cv, _)) = const_int_of(func, v) {
                    let eq = (cv & mask) == ck_m;
                    return Some(if is_eq { eq } else { !eq });
                }
                let (vz, vo) = kb.get(func, v, mask);
                if (ck_m & vz) != 0 || ((!ck_m & mask) & vo) != 0 {
                    return Some(!is_eq);
                }
                None
            };
            let t_res = known_cmp(tv)?;
            let f_res = known_cmp(fv)?;
            match (t_res, f_res) {
                (true, true) => Some(Action::ReplaceWithConst(TypeId::I1, 1)),
                (false, false) => Some(Action::ReplaceWithConst(TypeId::I1, 0)),
                (true, false) => Some(Action::ReplaceWithValue(cond)),
                (false, true) => Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src: cond,
                }),
            }
        }
        Opcode::ZExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) != Some(TypeId::I1) {
                return None;
            }
            let t_res = if is_eq { 1 == ck } else { 1 != ck };
            let f_res = if is_eq { 0 == ck } else { 0 != ck };
            match (t_res, f_res) {
                (true, true) => Some(Action::ReplaceWithConst(TypeId::I1, 1)),
                (false, false) => Some(Action::ReplaceWithConst(TypeId::I1, 0)),
                (true, false) => Some(Action::ReplaceWithValue(src)),
                (false, true) => Some(Action::RewriteUnary {
                    op: Opcode::Not,
                    src,
                }),
            }
        }
        _ => None,
    }
}

/// Returns `true` if `v` is a constant zero integer or null pointer (`ConstZero` or `ConstInt(0)`).
fn is_int_or_ptr_zero(func: &Function, v: ValueId) -> bool {
    let Some(ty) = func.value_type(v) else {
        return false;
    };
    if ty != TypeId::PTR && !ty.is_int() {
        return false;
    }
    let Some(def) = defining_inst(func, v) else {
        return false;
    };
    match def.op {
        Opcode::ConstZero => true,
        Opcode::ConstInt => const_int_of(func, v).is_some_and(|(c, _)| c == 0),
        _ => false,
    }
}

/// Conservatively returns `true` only when `v` is provably non-zero (or non-null for `PTR`).
#[inline]
fn is_definitely_non_zero(
    func: &Function,
    module: Option<&Module>,
    v: ValueId,
    ptr_bits: u8,
    depth: u8,
) -> bool {
    super::instcombine_nonnull::is_definitely_non_zero(func, module, v, ptr_bits, depth)
}

fn strip_ptr_bitcast(func: &Function, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        let Some(def) = defining_inst(func, v) else {
            break;
        };
        if def.op != Opcode::Bitcast || func.value_type(v) != Some(TypeId::PTR) {
            break;
        }
        let Some(&src_raw) = func.inst_raw_operands(&def).first() else {
            break;
        };
        let src = ValueId::new(src_raw);
        if func.value_type(src) != Some(TypeId::PTR) {
            break;
        }
        v = src;
    }
    v
}

fn values_zero_select_equiv(
    func: &Function,
    sel_v: ValueId,
    cmp_x: ValueId,
    ptr_int_ty: TypeId,
) -> bool {
    if sel_v == cmp_x {
        return true;
    }
    let (Some(sel_ty), Some(cmp_ty)) = (func.value_type(sel_v), func.value_type(cmp_x)) else {
        return false;
    };
    if sel_ty == TypeId::PTR && cmp_ty == TypeId::PTR {
        return strip_ptr_bitcast(func, sel_v) == strip_ptr_bitcast(func, cmp_x);
    }
    if sel_ty == TypeId::PTR && cmp_ty == ptr_int_ty {
        if let Some(cdef) = defining_inst(func, cmp_x)
            && cdef.op == Opcode::PtrToInt
            && let Some(&p_raw) = func.inst_raw_operands(&cdef).first()
            && strip_ptr_bitcast(func, ValueId::new(p_raw)) == strip_ptr_bitcast(func, sel_v)
        {
            return true;
        }
        if let Some(sdef) = defining_inst(func, sel_v)
            && sdef.op == Opcode::IntToPtr
            && let Some(&i_raw) = func.inst_raw_operands(&sdef).first()
            && ValueId::new(i_raw) == cmp_x
        {
            return true;
        }
    }
    if sel_ty == ptr_int_ty && cmp_ty == TypeId::PTR {
        if let Some(sdef) = defining_inst(func, sel_v)
            && sdef.op == Opcode::PtrToInt
            && let Some(&p_raw) = func.inst_raw_operands(&sdef).first()
            && strip_ptr_bitcast(func, ValueId::new(p_raw)) == strip_ptr_bitcast(func, cmp_x)
        {
            return true;
        }
        if let Some(cdef) = defining_inst(func, cmp_x)
            && cdef.op == Opcode::IntToPtr
            && let Some(&i_raw) = func.inst_raw_operands(&cdef).first()
            && ValueId::new(i_raw) == sel_v
        {
            return true;
        }
    }
    false
}

/// Folds redundant zero-selects on integers and pointers:
/// - `Select(x == 0, 0, x) -> x`
/// - `Select(x == 0, x, 0) -> 0`
/// - `Select(x != 0, x, 0) -> x`
/// - `Select(x != 0, 0, x) -> 0`
///
/// Also handles negated conditions and pointer-width `PtrToInt(p) == 0` / `IntToPtr(i) == null`.
fn try_fold_zero_select(
    func: &Function,
    cond: ValueId,
    t_val: ValueId,
    f_val: ValueId,
    ptr_int_ty: TypeId,
) -> Option<Action> {
    let (cmp, negated) = {
        let cdef = defining_inst(func, cond)?;
        if cdef.op == Opcode::Not {
            let inner = ValueId::new(*func.inst_raw_operands(&cdef).first()?);
            (defining_inst(func, inner)?, true)
        } else {
            (cdef, false)
        }
    };
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp.aux)?;
    let pred = if negated {
        invert_icmp_pred(raw_pred)
    } else {
        raw_pred
    };
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let cmp_ops = func.inst_raw_operands(&cmp);
    if cmp_ops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cmp_ops[0]);
    let rhs = ValueId::new(cmp_ops[1]);
    let x = if is_int_or_ptr_zero(func, rhs) {
        lhs
    } else if is_int_or_ptr_zero(func, lhs) {
        rhs
    } else {
        return None;
    };
    let x_ty = func.value_type(x)?;
    let sel_ty = func.value_type(t_val)?;
    if (x_ty != TypeId::PTR && !x_ty.is_int())
        || (sel_ty != TypeId::PTR && !sel_ty.is_int())
        || func.value_type(f_val) != Some(sel_ty)
    {
        return None;
    }
    let t_is_zero = is_int_or_ptr_zero(func, t_val);
    let f_is_zero = is_int_or_ptr_zero(func, f_val);
    match pred {
        ICmpPred::Eq => {
            if (t_is_zero && values_zero_select_equiv(func, f_val, x, ptr_int_ty))
                || (f_is_zero && values_zero_select_equiv(func, t_val, x, ptr_int_ty))
            {
                Some(Action::ReplaceWithValue(f_val))
            } else {
                None
            }
        }
        ICmpPred::Ne => {
            if (f_is_zero && values_zero_select_equiv(func, t_val, x, ptr_int_ty))
                || (t_is_zero && values_zero_select_equiv(func, f_val, x, ptr_int_ty))
            {
                Some(Action::ReplaceWithValue(t_val))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Folds `ICmp(Eq|Ne, Select(cond, 0, non_zero), 0)` (and symmetric forms) directly
/// to `cond`, `Not(cond)`, or an inverted `ICmp`.
fn try_fold_non_zero_select_cmp(
    func: &Function,
    module: Option<&Module>,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    ptr_bits: u8,
) -> Option<Action> {
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let sel_val = if is_int_or_ptr_zero(func, b) {
        a
    } else if is_int_or_ptr_zero(func, a) {
        b
    } else {
        return None;
    };
    let sel = defining_inst(func, sel_val)?;
    if sel.op != Opcode::Select {
        return None;
    }
    let sops = func.inst_raw_operands(&sel);
    if sops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(sops[0]);
    if func.value_type(cond) != Some(TypeId::I1) {
        return None;
    }
    let t_val = ValueId::new(sops[1]);
    let f_val = ValueId::new(sops[2]);
    let is_eq = pred == ICmpPred::Eq;

    let invert = |cond: ValueId| -> Action {
        if let Some(cdef) = defining_inst(func, cond)
            && cdef.op == Opcode::ICmp
            && let Some(cpred) = ICmpPred::from_u16(cdef.aux)
        {
            let cops = func.inst_raw_operands(&cdef);
            if cops.len() >= 2 {
                return Action::RewriteICmp {
                    pred: invert_icmp_pred(cpred),
                    lhs: ValueId::new(cops[0]),
                    rhs: ValueId::new(cops[1]),
                };
            }
        }
        Action::RewriteUnary {
            op: Opcode::Not,
            src: cond,
        }
    };

    if is_int_or_ptr_zero(func, t_val) && is_definitely_non_zero(func, module, f_val, ptr_bits, 4) {
        Some(if is_eq {
            Action::ReplaceWithValue(cond)
        } else {
            invert(cond)
        })
    } else if is_int_or_ptr_zero(func, f_val)
        && is_definitely_non_zero(func, module, t_val, ptr_bits, 4)
    {
        Some(if is_eq {
            invert(cond)
        } else {
            Action::ReplaceWithValue(cond)
        })
    } else {
        None
    }
}

fn try_fold_masked_zero_cmp(
    func: &Function,
    kb: &mut LazyKnownBits<'_>,
    pred: ICmpPred,
    a: ValueId,
    b: ValueId,
    mask: u128,
) -> Option<bool> {
    let other = if const_int_of(func, b).map(|(c, _)| c) == Some(0) {
        a
    } else if const_int_of(func, a).map(|(c, _)| c) == Some(0) {
        b
    } else {
        return None;
    };
    let and_inst = defining_inst(func, other)?;
    if and_inst.op != Opcode::And {
        return None;
    }
    let and_ops = func.inst_raw_operands(&and_inst);
    if and_ops.len() < 2 {
        return None;
    }
    let x = ValueId::new(and_ops[0]);
    let y = ValueId::new(and_ops[1]);
    let (val, m) = if let Some((cm, _)) = const_int_of(func, y) {
        (x, cm)
    } else if let Some((cm, _)) = const_int_of(func, x) {
        (y, cm)
    } else {
        return None;
    };
    let (xz, _) = kb.get(func, val, mask);
    if (m & (!xz & mask)) == 0 {
        return Some(pred == ICmpPred::Eq);
    }
    None
}

/// Canonicalizes scalar integer `select(icmp pred a, b, ...)` min/max idioms into
/// canonical strict form `select(icmp slt|sgt|ult|ugt a, b, a, b)`, and folds
/// trivial `select(icmp eq a, b, a, b) -> b`.
fn try_canonicalize_minmax_select(
    func: &Function,
    users: &mut LazyUsers,
    seen_stamp: &mut Vec<u32>,
    use_stamp: &mut u32,
    cond: ValueId,
    t_val: ValueId,
    f_val: ValueId,
) -> Option<Action> {
    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_id = InstId::new(meta.def);
    if cmp_id.is_invalid()
        || cmp_id.index() >= func.insts.len()
        || func.inst_links[cmp_id.index()].block.is_invalid()
    {
        return None;
    }
    let cmp = func.insts[cmp_id.index()];
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cmp_ops = func.inst_raw_operands(&cmp);
    if cmp_ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(cmp_ops[0]);
    let b = ValueId::new(cmp_ops[1]);

    // `a == b ? a : b` is always `b`; `a != b ? b : a` is always `b`.
    if pred == ICmpPred::Eq && t_val == a && f_val == b {
        return Some(Action::ReplaceWithValue(b));
    }
    if pred == ICmpPred::Eq && t_val == b && f_val == a {
        return Some(Action::ReplaceWithValue(a));
    }
    if pred == ICmpPred::Ne && t_val == a && f_val == b {
        return Some(Action::ReplaceWithValue(a));
    }
    if pred == ICmpPred::Ne && t_val == b && f_val == a {
        return Some(Action::ReplaceWithValue(b));
    }

    // Only mutate the `icmp` in-place when `cond` currently has a single live use.
    let u = users.get_or_build(func);
    if count_live_uses_with_users(func, u, seen_stamp, use_stamp, cond) != 1 {
        return None;
    }

    if t_val == a && f_val == b {
        let new_pred = match pred {
            ICmpPred::Sle => ICmpPred::Slt,
            ICmpPred::Ule => ICmpPred::Ult,
            ICmpPred::Sge => ICmpPred::Sgt,
            ICmpPred::Uge => ICmpPred::Ugt,
            _ => return None,
        };
        return Some(Action::CanonicalizeMinMax {
            cmp_id,
            new_pred,
            new_t: a,
            new_f: b,
        });
    }

    if t_val == b && f_val == a {
        let new_pred = match pred {
            ICmpPred::Slt | ICmpPred::Sle => ICmpPred::Sgt,
            ICmpPred::Sgt | ICmpPred::Sge => ICmpPred::Slt,
            ICmpPred::Ult | ICmpPred::Ule => ICmpPred::Ugt,
            ICmpPred::Ugt | ICmpPred::Uge => ICmpPred::Ult,
            _ => return None,
        };
        return Some(Action::CanonicalizeMinMax {
            cmp_id,
            new_pred,
            new_t: a,
            new_f: b,
        });
    }

    None
}

fn defining_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if iid.is_invalid() || iid.index() >= func.insts.len() {
        return None;
    }
    if func.inst_links[iid.index()].block.is_invalid() {
        return None;
    }
    Some(func.insts[iid.index()])
}

#[derive(Copy, Clone)]
enum BoolArg {
    Const(bool),
    Val(ValueId),
}

fn extract_i1_or_const(func: &Function, v: ValueId) -> Option<BoolArg> {
    if let Some((c, _)) = const_int_of(func, v) {
        return Some(BoolArg::Const((c & 1) != 0));
    }
    let inst = defining_inst(func, v)?;
    if inst.op == Opcode::ZExt {
        let inner = ValueId::new(*func.inst_raw_operands(&inst).first()?);
        if func.value_type(inner) == Some(TypeId::I1) {
            return Some(BoolArg::Val(inner));
        }
    }
    None
}

fn pair_only_extracts_lane0(
    func: &Function,
    users: &mut LazyUsers,
    pair: ValueId,
) -> bool {
    if pair.is_invalid() {
        return false;
    }
    let u = users.get_or_build(func);
    if pair.index() >= u.len() {
        return true;
    }
    for &iid in &u[pair.index()] {
        if func.inst_links[iid.index()].block.is_invalid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::ExtractResult && inst.aux == 0 {
            continue;
        }
        let mut uses_pair = false;
        for_each_inst_value_use(func, &inst, |v| {
            if v == pair {
                uses_pair = true;
            }
        });
        if uses_pair {
            return false;
        }
    }
    true
}

fn eval_icmp(pred: ICmpPred, a: u128, b: u128, bits: u8) -> bool {
    let ua = mask_bits(a, bits);
    let ub = mask_bits(b, bits);
    match pred {
        ICmpPred::Eq => ua == ub,
        ICmpPred::Ne => ua != ub,
        ICmpPred::Ult => ua < ub,
        ICmpPred::Ule => ua <= ub,
        ICmpPred::Ugt => ua > ub,
        ICmpPred::Uge => ua >= ub,
        ICmpPred::Slt => sign_extend_bits(ua, bits) < sign_extend_bits(ub, bits),
        ICmpPred::Sle => sign_extend_bits(ua, bits) <= sign_extend_bits(ub, bits),
        ICmpPred::Sgt => sign_extend_bits(ua, bits) > sign_extend_bits(ub, bits),
        ICmpPred::Sge => sign_extend_bits(ua, bits) >= sign_extend_bits(ub, bits),
    }
}

fn operand_pool_range(func: &Function, inst: &Inst) -> (usize, usize) {
    if inst.ops_len == 0 {
        return (0, 0);
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let count = func.operand_pool.get(start).copied().unwrap_or(0) as usize;
        (start + 1, count)
    } else {
        (start, inst.ops_len as usize)
    }
}

fn record_user(users: &mut Vec<Vec<InstId>>, v: ValueId, iid: InstId) {
    if v.is_invalid() {
        return;
    }
    let idx = v.index();
    if idx >= users.len() {
        users.resize(idx + 1, Vec::new());
    }
    let list = &mut users[idx];
    if list.last().copied() != Some(iid) {
        list.push(iid);
    }
}

fn count_live_uses_with_users(
    func: &Function,
    users: &[Vec<InstId>],
    seen_stamp: &mut Vec<u32>,
    stamp: &mut u32,
    target: ValueId,
) -> u32 {
    if target.is_invalid() || target.index() >= users.len() {
        return 0;
    }
    let list = &users[target.index()];
    if list.is_empty() {
        return 0;
    }
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        seen_stamp.fill(0);
        *stamp = 1;
    }
    let cur_stamp = *stamp;
    if seen_stamp.len() < func.insts.len() {
        seen_stamp.resize(func.insts.len(), 0);
    }
    let mut count = 0u32;
    for &iid in list {
        let idx = iid.index();
        if func.inst_links[idx].block.is_invalid() || seen_stamp[idx] == cur_stamp {
            continue;
        }
        seen_stamp[idx] = cur_stamp;
        let inst = func.insts[idx];
        for_each_inst_value_use(func, &inst, |v| {
            if v == target {
                count = count.saturating_add(1);
            }
        });
        if count > 1 {
            return count;
        }
    }
    count
}

fn replace_all_uses_with_users(
    func: &mut Function,
    users: &mut Vec<Vec<InstId>>,
    old: ValueId,
    new_val: ValueId,
    touched_out: &mut Vec<InstId>,
) {
    if old == new_val || old.is_invalid() || old.index() >= users.len() {
        return;
    }
    let old_users = std::mem::take(&mut users[old.index()]);
    if old_users.is_empty() {
        return;
    }
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let new_idx = new_val.index();
    if new_val.is_valid() && new_idx >= users.len() {
        users.resize(new_idx + 1, Vec::new());
    }

    for iid in old_users {
        if func.inst_links[iid.index()].block.is_invalid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        let (start, len) = operand_pool_range(func, &inst);
        let mut touched = false;

        let mut rewrite = |pool: &mut [u32], idx: usize| {
            if pool[idx] == old_raw {
                pool[idx] = new_raw;
                touched = true;
            }
        };

        match inst.op {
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
            | Opcode::Fence
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad => {}
            Opcode::Phi => {
                let mut i = 1;
                while i < len {
                    rewrite(&mut func.operand_pool, start + i);
                    i += 2;
                }
            }
            Opcode::Branch
            | Opcode::Switch
            | Opcode::CatchRet
            | Opcode::CleanupRet
            | Opcode::Load
            | Opcode::AtomicLoad => {
                if len >= 1 {
                    rewrite(&mut func.operand_pool, start);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                for i in 0..len.min(2) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg | Opcode::AtomicWait
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for i in 0..len.min(3) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Invoke => {
                for i in 2..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                    touched = true;
                }
            }
            Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                    touched = true;
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get_mut(inst.aux as usize)
                    && *parent_pad == Some(old)
                {
                    *parent_pad = Some(new_val);
                    touched = true;
                }
            }
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                    for op in &mut asm.operands {
                        match op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } if *value == old => {
                                *value = new_val;
                                touched = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
        }
        if touched {
            touched_out.push(iid);
            if new_val.is_valid() {
                record_user(users, new_val, iid);
            }
        }
    }
}

#[allow(dead_code)]
fn replace_all_uses_safe(func: &mut Function, old: ValueId, new_val: ValueId) {
    if old == new_val {
        return;
    }
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let live_insts: Vec<InstId> = (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)).collect::<Vec<_>>())
        .collect();

    for iid in live_insts {
        let inst = func.insts[iid.index()];
        let (start, len) = operand_pool_range(func, &inst);

        let rewrite = |pool: &mut [u32], idx: usize| {
            if pool[idx] == old_raw {
                pool[idx] = new_raw;
            }
        };

        match inst.op {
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
            | Opcode::Fence
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad => {}
            Opcode::Phi => {
                let mut i = 1;
                while i < len {
                    rewrite(&mut func.operand_pool, start + i);
                    i += 2;
                }
            }
            Opcode::Branch
            | Opcode::Switch
            | Opcode::CatchRet
            | Opcode::CleanupRet
            | Opcode::Load
            | Opcode::AtomicLoad => {
                if len >= 1 {
                    rewrite(&mut func.operand_pool, start);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                for i in 0..len.min(2) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg | Opcode::AtomicWait
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for i in 0..len.min(3) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Invoke => {
                for i in 2..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                }
            }
            Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get_mut(inst.aux as usize)
                    && *parent_pad == Some(old)
                {
                    *parent_pad = Some(new_val);
                }
            }
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                    for op in &mut asm.operands {
                        match op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } if *value == old => {
                                *value = new_val;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpValue, Linkage,
        ModuleBuilder, TargetSpec, TypeId, ValueRange,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    #[test]
    fn instcombine_strength_reduces_pow2_folds_known_bits_and_casts() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ic_test",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let y = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            fb.set_value_range(y, ValueRange::new(0, 100));

            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c0 = fb.const_zero(TypeId::I64);
            let c7 = fb.const_int(TypeId::I64, 7);

            // Strength reductions: mul 8 -> shl 3, udiv 16 -> lshr 4, urem 4 -> and 3
            let m = fb.binop(Opcode::Mul, InstFlags::NSW, x, c8);
            let d = fb.udiv(m, c16);
            let r = fb.urem(x, c4);
            let sum0 = fb.add(d, c0);

            // Known-bits: (x * 8) & 7 == 0 -> always true!
            let masked = fb.binop(Opcode::And, InstFlags::NONE, m, c7);
            let is_zero = fb.icmp(ICmpPred::Eq, masked, c0);

            // Redundant cast + known non-negative sext -> zext
            let y_sext = fb.cast(Opcode::SExt, y, TypeId::I64);
            let y_trunc = fb.cast(Opcode::Trunc, y_sext, TypeId::I32);
            let y_ext2 = fb.cast(Opcode::ZExt, y_trunc, TypeId::I64);

            let sum1 = fb.add(sum0, r);
            let sum2 = fb.add(sum1, y_ext2);
            let out = fb.select(is_zero, sum2, c0);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &InstCombinePass,
            fid,
            &[InterpValue::i64(12345), InterpValue::i32(42)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f_after
            .block_insts(BlockId::new(0))
            .map(|iid| f_after.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Mul), "mul by 8 should become shl");
        assert!(!ops.contains(&Opcode::UDiv), "udiv by 16 should become lshr");
        assert!(!ops.contains(&Opcode::URem), "urem by 4 should become and");
        assert!(!ops.contains(&Opcode::Select), "known-true select should fold");
        assert!(!ops.contains(&Opcode::SExt), "non-negative sext should become zext");
    }

    #[test]
    fn instcombine_canonicalizes_minmax_select_idiom() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "minmax",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            // `a <= b ? b : a` is `smax(a, b)` -> canonical `a > b ? a : b`
            let c = fb.icmp(ICmpPred::Sle, a, b);
            let s = fb.select(c, b, a);
            fb.ret(&[s]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for (va, vb) in [(5, 3), (3, 5), (-7, -7), (i64::MIN, i64::MAX)] {
            let after = diff_check_pass(
                &module,
                &InstCombinePass,
                fid,
                &[InterpValue::i64(va), InterpValue::i64(vb)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f_after = after.defined_func(fid).unwrap();
            let cmp_pred = f_after
                .block_insts(BlockId::new(0))
                .find_map(|iid| {
                    let inst = f_after.insts[iid.index()];
                    (inst.op == Opcode::ICmp).then(|| ICmpPred::from_u16(inst.aux).unwrap())
                })
                .unwrap();
            assert_eq!(cmp_pred, ICmpPred::Sgt);
        }
    }

    #[test]
    fn instcombine_folds_ptr_offset_sub_and_rodata_loads() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro = mb.add_data("RO_BYTES", 4, DataSection::Rodata, vec![0x11, 0x22, 0x33, 0x44]);
        let fid = mb.declare_function(
            "ptr_sub_and_rodata",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let len = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let end = fb.ptr_offset(p, len);
            let end_i = fb.cast(Opcode::PtrToInt, end, TypeId::I64);
            let p_i = fb.cast(Opcode::PtrToInt, p, TypeId::I64);
            let diff = fb.sub(end_i, p_i);

            let ro_p = fb.addr_of_data(ro);
            let off1 = fb.const_int(TypeId::I64, 1);
            let ro_p1 = fb.ptr_offset(ro_p, off1);
            let b1 = fb.load(ro_p1, TypeId::I8, 1);
            let b1_64 = fb.cast(Opcode::ZExt, b1, TypeId::I64);
            let sum = fb.add(diff, b1_64);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).expect("pipeline must succeed");
        wz_ir::verify_module(&module).expect("module must verify");

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Sub), "ptrtoint(ptr_offset(p, len)) - ptrtoint(p) must fold to len");
        assert!(!ops.contains(&Opcode::Load), "immutable Rodata load at const offset must fold to ConstInt");
    }

    #[test]
    fn instcombine_canonicalizes_unsigned_zero_boundary_icmps() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "zero_bounds",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let zero = fb.const_int(TypeId::I64, 0);
            let mut acc = zero;
            for (pred, lhs, rhs) in [
                (ICmpPred::Uge, zero, x),
                (ICmpPred::Ult, zero, x),
                (ICmpPred::Ule, x, zero),
                (ICmpPred::Ugt, x, zero),
            ] {
                let cmp = fb.icmp(pred, lhs, rhs);
                let ext = fb.cast(Opcode::ZExt, cmp, TypeId::I64);
                acc = fb.add(acc, ext);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for v in [0i64, 1, 7, -1] {
            let after = diff_check_pass(
                &module,
                &InstCombinePass,
                fid,
                &[InterpValue::i64(v)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            for iid in f.block_insts(BlockId::new(0)) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::ICmp {
                    let pred = ICmpPred::from_u16(inst.aux).unwrap();
                    assert!(
                        matches!(pred, ICmpPred::Eq | ICmpPred::Ne),
                        "expected Eq/Ne after zero-boundary canonicalization, got {pred:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn instcombine_overflow_extract_minmax_and_multiround_convergence() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "overflow_minmax_multiround",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            // 1. Overflow Add where only lane 0 is extracted -> lowers to plain Add.
            let pair = fb.int_overflow(Opcode::AddOverflow, false, a, b);
            let lane0 = fb.extract_result(pair, 0);

            // 2. Non-canonical min/max Select with single-use ICmp -> canonicalizes to Slt.
            let cmp = fb.icmp(ICmpPred::Sle, lane0, b);
            let minv = fb.select(cmp, lane0, b);

            // 3. Multi-round convergence: `mul(minv, 4) -> shl(minv, 2)`, then
            //    `and(shl, 3) -> 0` (via incremental KnownBits), then `add(minv, 0) -> minv`.
            let c4 = fb.const_int(TypeId::I64, 4);
            let c3 = fb.const_int(TypeId::I64, 3);
            let scaled = fb.mul(minv, c4);
            let low_bits = fb.binop(Opcode::And, InstFlags::NONE, scaled, c3);
            let res = fb.add(minv, low_bits);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for (va, vb) in [(3i64, 10i64), (-5, 2), (100, -100), (0, 0)] {
            let after = diff_check_pass(
                &module,
                &InstCombinePass,
                fid,
                &[InterpValue::i64(va), InterpValue::i64(vb)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass");
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(
                !ops.contains(&Opcode::ExtractResult),
                "lane0-only ExtractResult must lower to plain Add"
            );
            assert!(
                !ops.contains(&Opcode::And),
                "multi-round mul->shl + KnownBits must fold (x*4)&3 to 0"
            );
            let cmp_inst = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()])
                .find(|inst| inst.op == Opcode::ICmp)
                .expect("canonicalized icmp must exist");
            assert_eq!(ICmpPred::from_u16(cmp_inst.aux), Some(ICmpPred::Slt));
        }
    }

    #[test]
    fn instcombine_folds_byte_reassembly_range_check_mul_ovf1_and_select_icmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "wave2b_folds",
            vec![TypeId::I32, TypeId::I8, TypeId::I1],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let ch = fb.param(1);
            let flag = fb.param(2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            // 1. Disjoint Add -> Or + 4-byte identity reassembly fold -> x!
            let c8 = fb.const_int(TypeId::I32, 8);
            let c16 = fb.const_int(TypeId::I32, 16);
            let c24 = fb.const_int(TypeId::I32, 24);
            let t0 = fb.cast(Opcode::Trunc, x, TypeId::I8);
            let b0 = fb.cast(Opcode::ZExt, t0, TypeId::I32);
            let s1 = fb.binop(Opcode::LShr, InstFlags::NONE, x, c8);
            let t1 = fb.cast(Opcode::Trunc, s1, TypeId::I8);
            let z1 = fb.cast(Opcode::ZExt, t1, TypeId::I32);
            let b1 = fb.binop(Opcode::Shl, InstFlags::NONE, z1, c8);
            let s2 = fb.binop(Opcode::LShr, InstFlags::NONE, x, c16);
            let t2 = fb.cast(Opcode::Trunc, s2, TypeId::I8);
            let z2 = fb.cast(Opcode::ZExt, t2, TypeId::I32);
            let b2 = fb.binop(Opcode::Shl, InstFlags::NONE, z2, c16);
            let s3 = fb.binop(Opcode::LShr, InstFlags::NONE, x, c24);
            let t3 = fb.cast(Opcode::Trunc, s3, TypeId::I8);
            let z3 = fb.cast(Opcode::ZExt, t3, TypeId::I32);
            let b3 = fb.binop(Opcode::Shl, InstFlags::NONE, z3, c24);
            let p01 = fb.add(b0, b1);
            let p23 = fb.add(b2, b3);
            let reassembled = fb.add(p01, p23);

            // 2. Range check `b'0' <= ch <= b'9'` -> single `(ch - 48) <=u 9`!
            let c48 = fb.const_int(TypeId::I8, 48);
            let c57 = fb.const_int(TypeId::I8, 57);
            let ge = fb.icmp(ICmpPred::Uge, ch, c48);
            let le = fb.icmp(ICmpPred::Ule, ch, c57);
            let is_digit = fb.binop(Opcode::And, InstFlags::NONE, ge, le);

            // 3. `MulOverflow(reassembled, 1)` -> `(reassembled, false)`!
            let c1 = fb.const_int(TypeId::I32, 1);
            let ovf_pair = fb.int_overflow(Opcode::MulOverflow, false, reassembled, c1);
            let prod = fb.extract_result(ovf_pair, 0);
            let did_ovf = fb.extract_result(ovf_pair, 1);

            // 4. `ICmp(Ne, Select(flag, 5, 0), 0)` -> `flag`!
            let c5 = fb.const_int(TypeId::I32, 5);
            let c0 = fb.const_int(TypeId::I32, 0);
            let sel = fb.select(flag, c5, c0);
            let sel_nz = fb.icmp(ICmpPred::Ne, sel, c0);

            let combined = fb.binop(Opcode::Or, InstFlags::NONE, is_digit, sel_nz);
            let combined2 = fb.binop(Opcode::Or, InstFlags::NONE, combined, did_ovf);
            let c32_bool = fb.cast(Opcode::ZExt, combined2, TypeId::I32);
            let res = fb.add(prod, c32_bool);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        for (vx, vch, vf) in [
            (0x1234_5678i32, b'5', false),
            (-1i32, b'0', true),
            (0xdead_beefu32 as i32, b'a', false),
            (42i32, b'9', true),
        ] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[
                    InterpValue::i32(vx),
                    InterpValue::int(u128::from(vch), 8),
                    InterpValue::bool_val(vf),
                ],
                InterpConfig::default(),
            )
            .expect("diff_check_pipeline must pass");
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::MulOverflow), "MulOverflow(x, 1) must be eliminated");
            assert!(!ops.contains(&Opcode::ExtractResult), "MulOverflow(x, 1) must fold both lanes");
            assert!(!ops.contains(&Opcode::Select), "ICmp(Ne, Select(flag, 5, 0), 0) must fold to flag");
            assert!(!ops.contains(&Opcode::Shl) && !ops.contains(&Opcode::LShr), "identity byte reassembly must fold to x");
            assert_eq!(
                ops.iter().filter(|&&o| o == Opcode::ICmp).count(),
                1,
                "range check must fold to single ICmp(Ule)"
            );
            assert_eq!(
                ops.iter().filter(|&&o| o == Opcode::Sub).count(),
                1,
                "range check must fold to single Sub + ICmp(Ule)"
            );
        }
    }

    #[test]
    fn instcombine_folds_ptr_offset_base_eq_and_nuw_add_nonzero() {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ptr_off_and_nuw",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let base = fb.param(0);
            let len = fb.param(1);
            let x = fb.param(2);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);

            // `PtrOffset(base, Shl_nuw(len, 3)) == base` -> `len == 0`
            let bytes = fb.binop(Opcode::Shl, InstFlags::NUW, len, c3);
            let end = fb.ptr_offset(base, bytes);
            let is_empty = fb.icmp(ICmpPred::Eq, end, base);

            // `Add_nuw(x, 1) != 0` -> `true`
            let xp1 = fb.binop(Opcode::Add, InstFlags::NUW, x, c1);
            let nz = fb.icmp(ICmpPred::Ne, xp1, c0);

            let both = fb.binop(Opcode::And, InstFlags::NONE, is_empty, nz);
            let res = fb.cast(Opcode::ZExt, both, TypeId::I64);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(
            !ops.contains(&Opcode::PtrOffset),
            "PtrOffset(base, Shl_nuw(len, 3)) == base must fold away PtrOffset"
        );
        assert!(
            !ops.contains(&Opcode::Shl),
            "Shl_nuw inside PtrOffset equality must unwrap to len == 0"
        );
        assert!(
            !ops.contains(&Opcode::Add),
            "Add_nuw(x, 1) != 0 must fold to constant true and eliminate Add"
        );
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::ICmp).count(),
            1,
            "only len == 0 ICmp should remain"
        );
    }

    #[test]
    fn instcombine_folds_sext_icmp_eq_neg_one() {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sext_neg1",
            vec![TypeId::I32],
            vec![TypeId::I1],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let ext = fb.cast(Opcode::SExt, x, TypeId::I64);
            let neg1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            let eq = fb.icmp(ICmpPred::Eq, ext, neg1);
            fb.ret(&[eq]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::SExt), "SExt(x_i32, i64) == -1i64 must fold to x_i32 == -1i32");
    }

    #[test]
    fn instcombine_folds_unsigned_and_signed_icmp_ranges() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "range_checks",
            vec![TypeId::I8, TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let u = fb.param(0);
            let s = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            // 1. Unsigned interior range: (u >= 0x30) & (u <= 0x39) -> (u - 0x30) <=u 9
            let c30 = fb.const_int(TypeId::I8, 0x30);
            let c39 = fb.const_int(TypeId::I8, 0x39);
            let ge30 = fb.icmp(ICmpPred::Uge, u, c30);
            let le39 = fb.icmp(ICmpPred::Ule, u, c39);
            let is_digit = fb.binop(Opcode::And, InstFlags::NONE, ge30, le39);

            // 2. Unsigned outside range: (u < 0x41) | (u > 0x5A) -> (u - 0x41) >u 25
            let c41 = fb.const_int(TypeId::I8, 0x41);
            let c5a = fb.const_int(TypeId::I8, 0x5A);
            let lt41 = fb.icmp(ICmpPred::Ult, u, c41);
            let gt5a = fb.icmp(ICmpPred::Ugt, u, c5a);
            let not_upper = fb.binop(Opcode::Or, InstFlags::NONE, lt41, gt5a);

            // 3. Signed interior range crossing zero: (s >= -10) & (s <= 10) -> (s - -10) <=u 20
            let cm10 = fb.const_int(TypeId::I8, (-10i8) as u8 as u128);
            let cp10 = fb.const_int(TypeId::I8, 10);
            let sge = fb.icmp(ICmpPred::Sge, s, cm10);
            let sle = fb.icmp(ICmpPred::Sle, s, cp10);
            let in_sym = fb.binop(Opcode::And, InstFlags::NONE, sge, sle);

            // 4. Signed empty & tautology boundary cases:
            //    (s > 127) & (s < 0) -> false; (s < 10) | (s > 5) -> true
            let c127 = fb.const_int(TypeId::I8, 127);
            let c0 = fb.const_int(TypeId::I8, 0);
            let c5 = fb.const_int(TypeId::I8, 5);
            let gt127 = fb.icmp(ICmpPred::Sgt, s, c127);
            let lt0 = fb.icmp(ICmpPred::Slt, s, c0);
            let empty = fb.binop(Opcode::And, InstFlags::NONE, gt127, lt0);
            let lt10 = fb.icmp(ICmpPred::Slt, s, cp10);
            let gt5 = fb.icmp(ICmpPred::Sgt, s, c5);
            let taut = fb.binop(Opcode::Or, InstFlags::NONE, lt10, gt5);

            // 5. Signed [0..=9] optimizes directly to unsigned `s <=u 9` (zero Sub!).
            let c9 = fb.const_int(TypeId::I8, 9);
            let sge0 = fb.icmp(ICmpPred::Sge, s, c0);
            let sle9 = fb.icmp(ICmpPred::Sle, s, c9);
            let s0_9 = fb.binop(Opcode::And, InstFlags::NONE, sge0, sle9);

            let mut acc = fb.const_zero(TypeId::I64);
            for (shift, bit) in [is_digit, not_upper, in_sym, empty, taut, s0_9]
                .into_iter()
                .enumerate()
            {
                let ext = fb.cast(Opcode::ZExt, bit, TypeId::I64);
                let sh = fb.const_int(TypeId::I64, shift as u128);
                let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, ext, sh);
                acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for (uv, sv) in [
            (0u8, -128i8),
            (0x2F, -11),
            (0x30, -10),
            (0x35, 0),
            (0x39, 5),
            (0x41, 9),
            (0x5A, 10),
            (0xFF, 127),
        ] {
            let after = diff_check_pass(
                &module,
                &InstCombinePass,
                fid,
                &[
                    InterpValue::int(u128::from(uv), 8),
                    InterpValue::int(u128::from(sv as u8), 8),
                ],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("range check folding must match interpreter exactly");
            let f = after.defined_func(fid).unwrap();
            let and_or_i1 = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| {
                    let inst = f.insts[iid.index()];
                    matches!(inst.op, Opcode::And | Opcode::Or)
                        && f.value_type(inst.result) == Some(TypeId::I1)
                })
                .count();
            assert_eq!(and_or_i1, 0, "all I1 range And/Or pairs should fold away");
        }
    }

    #[test]
    fn instcombine_folds_rodata_small_memcpy_and_zmij_idioms() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_true = mb.add_data("RO_TRUE", 1, DataSection::Rodata, b"true".to_vec());
        let ro_brace = mb.add_data("RO_BRACE", 1, DataSection::Rodata, b"{".to_vec());

        let fid = mb.declare_function(
            "rodata_memcpy_and_zmij",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);

            // Small .rodata memcpys (4B "true" + 1B "{") -> direct ConstInt stores.
            let dst = fb.addr_of_slot(slot);
            let src_true = fb.addr_of_data(ro_true);
            let src_brace = fb.addr_of_data(ro_brace);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.memcpy(dst, src_true, c4, 1, false);
            let dst4 = fb.ptr_offset(dst, c4);
            fb.memcpy(dst4, src_brace, c1, 1, false);
            let w32 = fb.load(dst, TypeId::I32, 1);
            let b4 = fb.load(dst4, TypeId::I8, 1);
            let w64 = fb.cast(Opcode::ZExt, w32, TypeId::I64);
            let b64 = fb.cast(Opcode::ZExt, b4, TypeId::I64);

            // zmij::write idioms: `(-1) - x -> Not(x)`, `zext((x >>u 63) != 0) -> x >>u 63`
            let all_ones = fb.const_int(TypeId::I64, u64::MAX as u128);
            let inv_x = fb.sub(all_ones, x);
            let c63 = fb.const_int(TypeId::I64, 63);
            let c0 = fb.const_zero(TypeId::I64);
            let sign = fb.binop(Opcode::LShr, InstFlags::NONE, x, c63);
            let sign_ne0 = fb.icmp(ICmpPred::Ne, sign, c0);
            let sign_zext = fb.cast(Opcode::ZExt, sign_ne0, TypeId::I64);

            let s1 = fb.add(w64, b64);
            let s2 = fb.add(inv_x, sign_zext);
            let out = fb.add(s1, s2);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        for xv in [0i64, 1, -1, i64::MIN, i64::MAX, 42] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(xv)],
                InterpConfig::default(),
            )
            .expect("rodata memcpy + zmij idioms must preserve exact semantics");
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::Memcpy), "small .rodata Memcpy must lower to Store");
            assert!(ops.contains(&Opcode::Store), "expected lowered Store for .rodata Memcpy");
            assert!(ops.contains(&Opcode::Not), "Sub(all_ones, x) must fold to Not(x)");
            assert!(
                !ops.contains(&Opcode::ICmp),
                "ICmp(Ne, LShr(x, 63), 0) must fold to Trunc and simplify under ZExt"
            );
        }
    }

    #[test]
    fn instcombine_inlines_memcmp_eq_zero_and_skips_ordering_cmp() {
        fn memcmp_host(
            mem: &mut wz_ir::ShadowMemory,
            args: &[InterpValue],
        ) -> Result<wz_ir::ExternAction, wz_ir::InterpError> {
            let InterpValue::Ptr(p1) = args[0] else {
                panic!("expected ptr arg0");
            };
            let InterpValue::Ptr(p2) = args[1] else {
                panic!("expected ptr arg1");
            };
            let InterpValue::Int { bits, .. } = args[2] else {
                panic!("expected int len");
            };
            let n = bits as usize;
            let b1 = mem.read_alloc_bytes(p1.alloc.unwrap()).unwrap();
            let b2 = mem.read_alloc_bytes(p2.alloc.unwrap()).unwrap();
            let o1 = p1.offset as usize;
            let o2 = p2.offset as usize;
            let cmp = b1[o1..o1 + n].cmp(&b2[o2..o2 + n]);
            let r = match cmp {
                std::cmp::Ordering::Less => -1i32,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
            Ok(wz_ir::ExternAction::Return(vec![InterpValue::i32(r)]))
        }

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let needle_bytes = b"0123456789abcdefghijklmnopqrstuv";

        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 25, 32] {
            let mut mb = ModuleBuilder::new(target);
            let ro = if n == 0 {
                mb.add_data("RO_LIT", 1, DataSection::Rodata, b"x".to_vec())
            } else {
                mb.add_data("RO_LIT", 1, DataSection::Rodata, needle_bytes[..n].to_vec())
            };
            let memcmp_fn = mb.declare_extern(
                "memcmp",
                wz_ir::Signature::new(
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![TypeId::I32],
                    CallingConv::C,
                ),
            );
            let fid = mb.declare_function(
                "eq_rodata",
                vec![TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let lit = fb.addr_of_data(ro);
                let len = fb.const_int(TypeId::I64, n as u128);
                let c = fb
                    .call(memcmp_fn, &[p, lit, len], TypeId::I32, None, None)
                    .unwrap();
                let z = fb.const_zero(TypeId::I32);
                let eq = fb.icmp(ICmpPred::Eq, c, z);
                fb.ret(&[eq]);
                fb.finish();
            }

            let before = mb.finish();
            let mut after = before.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Call),
                "memcmp len={n} compared to 0 must be inlined"
            );
            if n > 0 {
                // Ensure the `.rodata` operand was folded into a ConstInt rather than loaded.
                let loads = f
                    .block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count();
                let expected_loads = match n {
                    1 | 2 | 4 | 8 => 1,
                    3 | 5..=7 | 9..=16 => 2,
                    17..=24 => 3,
                    25..=32 => 4,
                    _ => unreachable!(),
                };
                assert_eq!(
                    loads, expected_loads,
                    "len={n} should load only the runtime pointer, folding .rodata side to ConstInt"
                );
            }

            let mut samples: Vec<Vec<u8>> = vec![needle_bytes[..n].to_vec()];
            if n > 0 {
                let mut diff_first = needle_bytes[..n].to_vec();
                diff_first[0] ^= 0x01;
                samples.push(diff_first);
                let mut diff_last = needle_bytes[..n].to_vec();
                diff_last[n - 1] ^= 0x80;
                samples.push(diff_last);
            }
            for buf in samples {
                let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
                ib.register_extern("memcmp", memcmp_host);
                let bp = ib.memory_mut().alloc_external(&buf, 1, false);
                let ob = ib.run(fid, &[InterpValue::Ptr(bp)]).unwrap();

                let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
                ia.register_extern("memcmp", memcmp_host);
                let ap = ia.memory_mut().alloc_external(&buf, 1, false);
                let oa = ia.run(fid, &[InterpValue::Ptr(ap)]).unwrap();
                assert_eq!(ob.status, oa.status, "memcmp mismatch for len={n}");
            }
        }

        // Negative test: ordering comparison (`< 0`) must NOT inline `memcmp`.
        {
            let mut mb = ModuleBuilder::new(target);
            let ro = mb.add_data("RO_AREA", 1, DataSection::Rodata, b"areaName".to_vec());
            let memcmp_fn = mb.declare_extern(
                "memcmp",
                wz_ir::Signature::new(
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![TypeId::I32],
                    CallingConv::C,
                ),
            );
            let fid = mb.declare_function(
                "lt_rodata",
                vec![TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let lit = fb.addr_of_data(ro);
                let len = fb.const_int(TypeId::I64, 8);
                let c = fb
                    .call(memcmp_fn, &[p, lit, len], TypeId::I32, None, None)
                    .unwrap();
                let z = fb.const_zero(TypeId::I32);
                let lt = fb.icmp(ICmpPred::Slt, c, z);
                fb.ret(&[lt]);
                fb.finish();
            }
            let mut m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Call),
                "memcmp used in ordering comparison (< 0) must NOT be rewritten"
            );
        }
    }

    #[test]
    fn instcombine_folds_redundant_zero_selects() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Integers: all 4 forms + swapped comparison operands.
        for (pred, zero_on_left, true_is_zero, expect_zero) in [
            (ICmpPred::Eq, false, true, false),
            (ICmpPred::Eq, true, true, false),
            (ICmpPred::Eq, false, false, true),
            (ICmpPred::Ne, false, false, false),
            (ICmpPred::Ne, true, false, false),
            (ICmpPred::Ne, false, true, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "zero_sel_int",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let z = fb.const_zero(TypeId::I64);
                let cmp = if zero_on_left {
                    fb.icmp(pred, z, x)
                } else {
                    fb.icmp(pred, x, z)
                };
                let res = if true_is_zero {
                    fb.select(cmp, z, x)
                } else {
                    fb.select(cmp, x, z)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            for xv in [0i64, 1, -1, 42, i64::MIN] {
                let after = diff_check_pass(
                    &module,
                    &InstCombinePass,
                    fid,
                    &[InterpValue::i64(xv)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("zero-select int fold must match interpreter");
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::Select),
                    "redundant zero Select (pred={pred:?}, zero_on_left={zero_on_left}, true_is_zero={true_is_zero}) must fold"
                );
                let ret_inst = f.insts[f.blocks[0].last_inst.index()];
                let ret_v = ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
                if expect_zero {
                    assert!(is_int_or_ptr_zero(f, ret_v));
                } else {
                    assert_eq!(ret_v, ValueId::new(0));
                }
            }
        }

        // Pointers: Select(p == null, null, p) -> p.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "zero_sel_ptr",
                vec![TypeId::PTR],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let is_null = fb.icmp(ICmpPred::Eq, p, null_p);
                let res = fb.select(is_null, null_p, p);
                fb.ret(&[res]);
                fb.finish();
            }
            let before = mb.finish();
            let mut after = before.clone();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Select),
                "Select(p == null, null, p) must fold to p"
            );
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let bp = ib.memory_mut().alloc_external(&[1u8; 8], 8, false);
            let ap = ia.memory_mut().alloc_external(&[1u8; 8], 8, false);
            assert_eq!(
                ib.run(fid, &[InterpValue::Ptr(wz_ir::Pointer::NULL)])
                    .unwrap()
                    .status,
                ia.run(fid, &[InterpValue::Ptr(wz_ir::Pointer::NULL)])
                    .unwrap()
                    .status
            );
            assert!(matches!(
                ib.run(fid, &[InterpValue::Ptr(bp)]).unwrap().status,
                wz_ir::InterpStatus::Returned(ref vals) if vals == &[InterpValue::Ptr(bp)]
            ));
            assert!(matches!(
                ia.run(fid, &[InterpValue::Ptr(ap)]).unwrap().status,
                wz_ir::InterpStatus::Returned(ref vals) if vals == &[InterpValue::Ptr(ap)]
            ));
        }

        // Negative test: Select(x == 0, 0, y) where y != x MUST keep the Select.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_zero_sel_diff_var",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let y = fb.param(1);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let z = fb.const_zero(TypeId::I64);
                let cmp = fb.icmp(ICmpPred::Eq, x, z);
                let res = fb.select(cmp, z, y);
                fb.ret(&[res]);
                fb.finish();
            }
            let after = diff_check_pass(
                &mb.finish(),
                &InstCombinePass,
                fid,
                &[InterpValue::i64(0), InterpValue::i64(77)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Select),
                "Select(x == 0, 0, y) must NOT fold when y != x"
            );
        }
    }

    #[test]
    fn instcombine_folds_non_zero_select_zero_compares() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Positive 1: ICmp(Eq|Ne, Select(cond, null, nonnull_param), null) and reversed forms.
        for (cmp_pred, nonnull_in_true, zero_on_left) in [
            (ICmpPred::Eq, false, false),
            (ICmpPred::Eq, false, true),
            (ICmpPred::Ne, false, false),
            (ICmpPred::Eq, true, false),
            (ICmpPred::Ne, true, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "nonnull_sel_cmp",
                vec![TypeId::I1, TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let p = fb.param(1);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let sel = if nonnull_in_true {
                    fb.select(cond, p, null_p)
                } else {
                    fb.select(cond, null_p, p)
                };
                let res = if zero_on_left {
                    fb.icmp(cmp_pred, null_p, sel)
                } else {
                    fb.icmp(cmp_pred, sel, null_p)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let mut before = mb.finish();
            before.defined_func_mut(fid).unwrap().values[1].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            let mut after = before.clone();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "non-null Select zero compare must eliminate ICmp"
            );

            for cond_b in [false, true] {
                let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
                let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
                let bp = ib.memory_mut().alloc_external(&[1u8; 8], 8, false);
                let ap = ia.memory_mut().alloc_external(&[1u8; 8], 8, false);
                let ob = ib
                    .run(fid, &[InterpValue::bool_val(cond_b), InterpValue::Ptr(bp)])
                    .unwrap();
                let oa = ia
                    .run(fid, &[InterpValue::bool_val(cond_b), InterpValue::Ptr(ap)])
                    .unwrap();
                assert_eq!(ob.status, oa.status);
            }
        }

        // Positive 2: inverting an ICmp cond directly without emitting Not.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "nonnull_sel_invert_icmp",
                vec![TypeId::I64, TypeId::I64, TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let p = fb.param(2);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let cond = fb.icmp(ICmpPred::Ult, a, b);
                let sel = fb.select(cond, null_p, p);
                let res = fb.icmp(ICmpPred::Ne, sel, null_p);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut before = mb.finish();
            before.defined_func_mut(fid).unwrap().values[2].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            let mut after = before.clone();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::Not),
                "inverting ICmp cond should flip predicate rather than emit Not"
            );
            let ret_inst = f.insts[f.blocks[0].last_inst.index()];
            let ret_v = ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
            let def = defining_inst(f, ret_v).unwrap();
            assert_eq!(def.op, Opcode::ICmp);
            assert_eq!(ICmpPred::from_u16(def.aux), Some(ICmpPred::Uge));
            for (av, bv) in [(1u64, 2u64), (2, 1), (5, 5)] {
                let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
                let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
                let bp = ib.memory_mut().alloc_external(&[1u8; 8], 8, false);
                let ap = ia.memory_mut().alloc_external(&[1u8; 8], 8, false);
                let ob = ib
                    .run(
                        fid,
                        &[
                            InterpValue::int(u128::from(av), 64),
                            InterpValue::int(u128::from(bv), 64),
                            InterpValue::Ptr(bp),
                        ],
                    )
                    .unwrap();
                let oa = ia
                    .run(
                        fid,
                        &[
                            InterpValue::int(u128::from(av), 64),
                            InterpValue::int(u128::from(bv), 64),
                            InterpValue::Ptr(ap),
                        ],
                    )
                    .unwrap();
                assert_eq!(ob.status, oa.status);
            }
        }

        // Positive 3: Phi of NON_NULL params + self edge, AddrOfSlot, AddrOfGlobal, ConstInt != 0.
        {
            let mut mb = ModuleBuilder::new(target);
            let ro = mb.add_data("G_NONNULL", 8, DataSection::Rodata, vec![1u8; 8]);
            let fid = mb.declare_function(
                "nonnull_sources",
                vec![TypeId::I1, TypeId::PTR, TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c = fb.param(0);
                let p1 = fb.param(1);
                let p2 = fb.param(2);
                let slot = fb.create_slot(8, 8);
                let b0 = fb.create_block();
                let b1 = fb.create_block();
                let b2 = fb.create_block();
                let b_loop = fb.create_block();
                let b_exit = fb.create_block();
                fb.switch_to_block(b0);
                fb.branch(c, b1, b2);
                fb.switch_to_block(b1);
                fb.jump(b_loop);
                fb.switch_to_block(b2);
                fb.jump(b_loop);
                fb.switch_to_block(b_loop);
                let (phi_id, phi_v) = fb.phi(TypeId::PTR, &[(b1, p1), (b2, p2)]);
                fb.add_phi_incoming(phi_id, b_loop, phi_v);
                fb.branch(c, b_exit, b_loop);
                fb.switch_to_block(b_exit);
                let null_p = fb.const_zero(TypeId::PTR);
                let s_addr = fb.addr_of_slot(slot);
                let g_addr = fb.addr_of_data(ro);
                let z64 = fb.const_zero(TypeId::I64);
                let c7 = fb.const_int(TypeId::I64, 7);
                let sel_phi = fb.select(c, null_p, phi_v);
                let sel_slot = fb.select(c, null_p, s_addr);
                let sel_glob = fb.select(c, null_p, g_addr);
                let sel_int = fb.select(c, z64, c7);
                let r1 = fb.icmp(ICmpPred::Eq, sel_phi, null_p);
                let r2 = fb.icmp(ICmpPred::Eq, sel_slot, null_p);
                let r3 = fb.icmp(ICmpPred::Eq, sel_glob, null_p);
                let r4 = fb.icmp(ICmpPred::Eq, sel_int, z64);
                let a1 = fb.binop(Opcode::And, InstFlags::NONE, r1, r2);
                let a2 = fb.binop(Opcode::And, InstFlags::NONE, r3, r4);
                let out = fb.binop(Opcode::And, InstFlags::NONE, a1, a2);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(fid).unwrap().values[1].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            m.defined_func_mut(fid).unwrap().values[2].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(4))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "all non-null Phi/AddrOfSlot/AddrOfGlobal/ConstInt zero compares must fold"
            );
        }

        // Negative 1: nullable pointer param WITHOUT NON_NULL MUST NOT fold.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_nullable_ptr_sel",
                vec![TypeId::I1, TypeId::PTR],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let p = fb.param(1);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let sel = fb.select(cond, null_p, p);
                let res = fb.icmp(ICmpPred::Eq, sel, null_p);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut after = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "nullable pointer without NON_NULL MUST NOT fold"
            );
            // cond=false with p=NULL returns true, proving folding to `cond` would be unsound.
            let mut it = wz_ir::Interpreter::new(&after, InterpConfig::default());
            assert!(matches!(
                it.run(
                    fid,
                    &[
                        InterpValue::bool_val(false),
                        InterpValue::Ptr(wz_ir::Pointer::NULL)
                    ]
                )
                .unwrap()
                .status,
                wz_ir::InterpStatus::Returned(ref vals) if vals == &[InterpValue::bool_val(true)]
            ));
        }

        // Negative 2: PtrOffset(nonnull, off) without NON_NULL on result MUST NOT fold.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_ptr_offset_no_nonnull",
                vec![TypeId::I1, TypeId::PTR, TypeId::I64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let p = fb.param(1);
                let off = fb.param(2);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let q = fb.ptr_offset(p, off);
                let sel = fb.select(cond, null_p, q);
                let res = fb.icmp(ICmpPred::Eq, sel, null_p);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(fid).unwrap().values[1].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            assert!(
                m.defined_func(fid)
                    .unwrap()
                    .block_insts(BlockId::new(0))
                    .any(|iid| m.defined_func(fid).unwrap().insts[iid.index()].op == Opcode::ICmp),
                "PtrOffset without NON_NULL flag on result MUST NOT be assumed non-null"
            );
        }

        // Negative 3: NON_NULL flag on non-PTR (I64) param MUST NOT be trusted.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_nonnull_on_i64",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let z = fb.const_zero(TypeId::I64);
                let sel = fb.select(cond, z, x);
                let res = fb.icmp(ICmpPred::Eq, sel, z);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.defined_func_mut(fid).unwrap().values[1].flags =
                ValueFlags::IS_PARAM.union(ValueFlags::NON_NULL);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "ValueFlags::NON_NULL on I64 MUST NOT be trusted"
            );
        }

        // Negative 4: weak external function / weak external data `AddrOfGlobal` may resolve to
        // NULL at runtime and MUST NOT be assumed non-null.
        {
            let mut mb = ModuleBuilder::new(target);
            let weak_fn = mb.declare_extern(
                "weak_ext_fn",
                wz_ir::Signature::new(vec![], vec![], CallingConv::C),
            );
            let weak_data = mb.add_data("weak_ext_data", 8, DataSection::Rodata, vec![]);
            let fid = mb.declare_function(
                "neg_weak_extern_globals",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let entry_bb = fb.create_block();
                fb.switch_to_block(entry_bb);
                let null_p = fb.const_zero(TypeId::PTR);
                let wf = fb.addr_of_func(weak_fn);
                let wd = fb.addr_of_data(weak_data);
                let sel_f = fb.select(cond, null_p, wf);
                let cmp_f = fb.icmp(ICmpPred::Eq, sel_f, null_p);
                let sel_d = fb.select(cond, null_p, wd);
                let cmp_d = fb.icmp(ICmpPred::Eq, sel_d, null_p);
                let both = fb.select(cmp_f, cmp_d, cmp_f);
                fb.ret(&[both]);
                fb.finish();
            }
            let mut m = mb.finish();
            m.extern_funcs[0].linkage = Linkage::WeakOdr;
            m.data_objects[weak_data.index()].linkage = Linkage::WeakOdr;
            let mut pipe = crate::pipeline::OptPipeline::empty(
                OptPipelineConfig::for_level(OptLevel::Default, target),
            );
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let icmp_count = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
                .count();
            assert_eq!(
                icmp_count, 2,
                "weak external AddrOfGlobal (func or empty data) MUST NOT fold as non-null"
            );
        }
    }

    #[test]
    fn instcombine_folds_sext_signed_cmp_and_boundaries() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cases: &[(ICmpPred, i64, bool, bool)] = &[
            // (pred, const_i64, swap_const_to_lhs, expect_folded_to_const)
            (ICmpPred::Slt, -128, false, true),  // always false
            (ICmpPred::Sle, -129, false, true),  // always false
            (ICmpPred::Slt, 128, false, true),   // always true
            (ICmpPred::Sle, 127, false, true),   // always true
            (ICmpPred::Sgt, 127, false, true),   // always false
            (ICmpPred::Sge, -128, false, true),  // always true
            (ICmpPred::Slt, 10, false, false),   // narrows to i8 cmp
            (ICmpPred::Sge, -5, true, false),    // -5 >=s sext(x) => x <=s -5
        ];
        for &(pred, c_val, swap, expect_const) in cases {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "sext_scmp",
                vec![TypeId::I8],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let x = fb.param(0);
                let sx = fb.cast(Opcode::SExt, x, TypeId::I64);
                let c = fb.const_int(TypeId::I64, c_val as u64 as u128);
                let res = if swap {
                    fb.icmp(pred, c, sx)
                } else {
                    fb.icmp(pred, sx, c)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
                OptLevel::Default,
                target,
            ));
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            for v in [-128i8, -6, -5, -4, 0, 9, 10, 11, 127] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::int(u128::from(v as u8), 8)],
                    InterpConfig::default(),
                )
                .expect("sext signed cmp fold must preserve semantics");
                wz_ir::verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                let has_sext = f
                    .block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::SExt);
                assert!(!has_sext, "SExt must be folded away for {pred:?} {c_val}");
                let has_icmp = f
                    .block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp);
                assert_eq!(
                    !has_icmp, expect_const,
                    "unexpected const/narrow fold result for {pred:?} {c_val} swap={swap}"
                );
            }
        }
    }

    #[test]
    fn instcombine_folds_three_way_ord_cmp_zero() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let test_vals: &[u32] = &[0, 1, 2, 0x7fff_ffff, 0x8000_0000, u32::MAX];

        for &(signed, ord_style) in &[
            (false, 0u8),
            (false, 1),
            (false, 2),
            (true, 0),
            (true, 1),
            (true, 2),
        ] {
            for &cmp_pred in &[
                ICmpPred::Eq,
                ICmpPred::Ne,
                ICmpPred::Slt,
                ICmpPred::Sle,
                ICmpPred::Sgt,
                ICmpPred::Sge,
            ] {
                for &swap_zero in &[false, true] {
                    let mut mb = ModuleBuilder::new(target);
                    let fid = mb.declare_function(
                        "ord_cmp_zero",
                        vec![TypeId::I32, TypeId::I32],
                        vec![TypeId::I1],
                        CallingConv::Rust,
                    );
                    {
                        let mut fb = mb.build_function(fid);
                        let bb0 = fb.create_block();
                        fb.switch_to_block(bb0);
                        let a = fb.param(0);
                        let b = fb.param(1);
                        let neg1 = fb.const_int(TypeId::I8, 0xff);
                        let zero8 = fb.const_int(TypeId::I8, 0);
                        let pos1 = fb.const_int(TypeId::I8, 1);
                        let lt_p = if signed { ICmpPred::Slt } else { ICmpPred::Ult };
                        let gt_p = if signed { ICmpPred::Sgt } else { ICmpPred::Ugt };
                        let ord = match ord_style {
                            // Rust's exact Ord::cmp lowering: Select(lt, -1, ZExt(ne))
                            0 => {
                                let clt = fb.icmp(lt_p, a, b);
                                let cne = fb.icmp(ICmpPred::Ne, a, b);
                                let zne = fb.cast(Opcode::ZExt, cne, TypeId::I8);
                                fb.select(clt, neg1, zne)
                            }
                            // Swapped operand ordering: Select(b < a, -1, ZExt(a != b)) -> cmp(b, a)
                            1 => {
                                let cgt = fb.icmp(lt_p, b, a);
                                let cne = fb.icmp(ICmpPred::Ne, a, b);
                                let zne = fb.cast(Opcode::ZExt, cne, TypeId::I8);
                                fb.select(cgt, neg1, zne)
                            }
                            // Nested Select: Select(eq, 0, Select(gt, 1, -1))
                            _ => {
                                let ceq = fb.icmp(ICmpPred::Eq, a, b);
                                let cgt = fb.icmp(gt_p, a, b);
                                let inner = fb.select(cgt, pos1, neg1);
                                fb.select(ceq, zero8, inner)
                            }
                        };
                        let ord64 = fb.cast(Opcode::SExt, ord, TypeId::I64);
                        let z64 = fb.const_int(TypeId::I64, 0);
                        let res = if swap_zero {
                            fb.icmp(cmp_pred, z64, ord64)
                        } else {
                            fb.icmp(cmp_pred, ord64, z64)
                        };
                        fb.ret(&[res]);
                        fb.finish();
                    }
                    let module = mb.finish();
                    let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
                    pipe.add_function_pass(InstCombinePass);
                    pipe.add_function_pass(crate::passes::DseAdcePass);
                    for &av in test_vals {
                        for &bv in test_vals {
                            let after = crate::fuzz::diff_check_pipeline(
                                &module,
                                &pipe,
                                fid,
                                &[
                                    InterpValue::int(u128::from(av), 32),
                                    InterpValue::int(u128::from(bv), 32),
                                ],
                                InterpConfig::default(),
                            )
                            .expect("three-way Ord::cmp fold must preserve semantics");
                            wz_ir::verify_module(&after).unwrap();
                            let f = after.defined_func(fid).unwrap();
                            let sel_cnt = f
                                .block_insts(BlockId::new(0))
                                .filter(|&iid| f.insts[iid.index()].op == Opcode::Select)
                                .count();
                            assert_eq!(sel_cnt, 0, "3-way Select chain must fold away completely");
                            let icmp_cnt = f
                                .block_insts(BlockId::new(0))
                                .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
                                .count();
                            assert_eq!(icmp_cnt, 1, "3-way cmp must collapse to a single ICmp");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn instcombine_folds_sub_cmp_zero_and_one_identities() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let test_vals: &[u64] = &[0, 1, 2, 5, 127, 128, 255, u64::MAX - 1, u64::MAX];

        for &(pred, swap_const, rhs_val, expected_pred) in &[
            (ICmpPred::Ult, false, 1u64, ICmpPred::Eq),
            (ICmpPred::Ugt, true, 1u64, ICmpPred::Eq),
            (ICmpPred::Uge, false, 1u64, ICmpPred::Ne),
            (ICmpPred::Ule, true, 1u64, ICmpPred::Ne),
            (ICmpPred::Eq, false, 0u64, ICmpPred::Eq),
            (ICmpPred::Eq, true, 0u64, ICmpPred::Eq),
            (ICmpPred::Ne, false, 0u64, ICmpPred::Ne),
            (ICmpPred::Ne, true, 0u64, ICmpPred::Ne),
        ] {
            for &sub_flags in &[InstFlags::NONE, InstFlags::NUW] {
                let mut mb = ModuleBuilder::new(target);
                let fid = mb.declare_function(
                    "sub_cmp",
                    vec![TypeId::I64, TypeId::I64],
                    vec![TypeId::I1],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(fid);
                    let a = fb.param(0);
                    let b = fb.param(1);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let diff = fb.binop(Opcode::Sub, sub_flags, a, b);
                    let c = fb.const_int(TypeId::I64, u128::from(rhs_val));
                    let res = if swap_const {
                        fb.icmp(pred, c, diff)
                    } else {
                        fb.icmp(pred, diff, c)
                    };
                    fb.ret(&[res]);
                    fb.finish();
                }
                let module = mb.finish();
                let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(crate::passes::DseAdcePass);
                for &av in test_vals {
                    for &bv in test_vals {
                        // Skip poison inputs when `sub_flags` includes `NUW`.
                        if sub_flags.contains(InstFlags::NUW) && av < bv {
                            continue;
                        }
                        let after = crate::fuzz::diff_check_pipeline(
                            &module,
                            &pipe,
                            fid,
                            &[InterpValue::i64(av as i64), InterpValue::i64(bv as i64)],
                            InterpConfig::default(),
                        )
                        .expect("Sub ICmp 0/1 fold must preserve semantics");
                        wz_ir::verify_module(&after).unwrap();
                        let f = after.defined_func(fid).unwrap();
                        assert!(
                            !f.block_insts(BlockId::new(0))
                                .any(|iid| f.insts[iid.index()].op == Opcode::Sub),
                            "Sub must be eliminated for {pred:?} swap={swap_const} rhs={rhs_val} flags={sub_flags:?}"
                        );
                        let cmp_inst = f
                            .block_insts(BlockId::new(0))
                            .map(|iid| f.insts[iid.index()])
                            .find(|inst| inst.op == Opcode::ICmp)
                            .expect("folded ICmp must remain");
                        assert_eq!(ICmpPred::from_u16(cmp_inst.aux), Some(expected_pred));
                    }
                }
            }
        }
    }

    #[test]
    fn a_converted_integer_compares_with_itself_without_a_nan_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for op in [Opcode::SIToFP, Opcode::UIToFP] {
            for (pred, expected) in [
                (FCmpPred::Oeq, true),
                (FCmpPred::Ole, true),
                (FCmpPred::Oge, true),
                (FCmpPred::Ord, true),
                (FCmpPred::Ueq, true),
                (FCmpPred::Ule, true),
                (FCmpPred::Uge, true),
                (FCmpPred::One, false),
                (FCmpPred::Olt, false),
                (FCmpPred::Ogt, false),
                (FCmpPred::Une, false),
                (FCmpPred::Ult, false),
                (FCmpPred::Ugt, false),
                (FCmpPred::Uno, false),
            ] {
                let mut mb = ModuleBuilder::new(target);
                let fid = mb.declare_function(
                    "never_nan",
                    vec![TypeId::I64],
                    vec![TypeId::I1],
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(fid);
                    let bb0 = fb.create_block();
                    fb.switch_to_block(bb0);
                    let x = fb.param(0);
                    let float = fb.cast(op, x, TypeId::F64);
                    let result = fb.fcmp(pred, float, float);
                    fb.ret(&[result]);
                    fb.finish();
                }
                let module = mb.finish();
                for x in [0, 1, u64::MAX, i64::MIN as u64] {
                    let after = crate::fuzz::diff_check_pass(
                        &module,
                        &InstCombinePass,
                        fid,
                        &[InterpValue::Int { bits: u128::from(x), width: 64 }],
                        OptPipelineConfig::for_level(OptLevel::Default, target),
                        InterpConfig::default(),
                    )
                    .expect("the fold must match IEEE-754");
                    let f = after.defined_func(fid).unwrap();
                    assert!(
                        !f.block_insts(BlockId::new(0))
                            .any(|iid| f.insts[iid.index()].op == Opcode::FCmp),
                        "{op:?} {pred:?} must fold to {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn instcombine_folds_is_finite_f64_and_f32() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let f64_vals: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1), // smallest subnormal
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0xfff8_0000_0000_0001), // negative NaN
            f64::from_bits(0x7ff0_0000_0000_0001), // signaling NaN
        ];
        for &(pred, swap) in &[
            (FCmpPred::Olt, false),
            (FCmpPred::Ogt, true),
            (FCmpPred::Uge, false),
            (FCmpPred::Ule, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "is_finite_f64",
                vec![TypeId::F64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let x = fb.param(0);
                let ax = fb.unop(Opcode::FAbs, InstFlags::NONE, x);
                let inf = fb.const_float_bits(TypeId::F64, u128::from(f64::INFINITY.to_bits()));
                let res = if swap {
                    fb.fcmp(pred, inf, ax)
                } else {
                    fb.fcmp(pred, ax, inf)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            for &fv in f64_vals {
                let after = crate::fuzz::diff_check_pass(
                    &module,
                    &InstCombinePass,
                    fid,
                    &[InterpValue::Float {
                        bits: u128::from(fv.to_bits()),
                        width: 64,
                    }],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("f64 is_finite fold must match IEEE-754 exactly");
                wz_ir::verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::FCmp),
                    "FCmp must fold to integer shift+cmp for f64 {pred:?}"
                );
                assert!(
                    f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::Shl),
                    "f64 is_finite must emit Shl by 1"
                );
            }
        }

        let f32_vals: &[f32] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc0_0001),
            f32::from_bits(0x7f80_0001),
        ];
        for &(pred, swap) in &[
            (FCmpPred::Olt, false),
            (FCmpPred::Uge, false),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "is_finite_f32",
                vec![TypeId::F32],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let x = fb.param(0);
                let ax = fb.unop(Opcode::FAbs, InstFlags::NONE, x);
                let inf = fb.const_float_bits(TypeId::F32, u128::from(f32::INFINITY.to_bits()));
                let res = if swap {
                    fb.fcmp(pred, inf, ax)
                } else {
                    fb.fcmp(pred, ax, inf)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            for &fv in f32_vals {
                let after = crate::fuzz::diff_check_pass(
                    &module,
                    &InstCombinePass,
                    fid,
                    &[InterpValue::Float {
                        bits: u128::from(fv.to_bits()),
                        width: 32,
                    }],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .expect("f32 is_finite fold must match IEEE-754 exactly");
                wz_ir::verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::FCmp),
                    "FCmp must fold to integer shift+cmp for f32 {pred:?}"
                );
            }
        }
    }

    #[test]
    fn instcombine_lowers_memcmp_through_sext_or_phi_and_folds_xor_zero_cmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut mb = ModuleBuilder::new(target);
        let ro_geo = mb.add_data("RO_GEO", 1, DataSection::Rodata, b"geometry".to_vec());
        let ro_type = mb.add_data("RO_TYPE", 1, DataSection::Rodata, b"type".to_vec());
        let ro_false = mb.add_data("RO_FALSE", 1, DataSection::Rodata, b"false".to_vec());
        let memcmp_fn = mb.declare_extern(
            "_memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "memcmp_ext_or_false",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p1 = fb.param(0);
            let p2 = fb.param(1);
            let out = fb.param(2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let l_geo = fb.addr_of_data(ro_geo);
            let l_type = fb.addr_of_data(ro_type);
            let l_false = fb.addr_of_data(ro_false);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c5 = fb.const_int(TypeId::I64, 5);
            let z64 = fb.const_zero(TypeId::I64);
            let m1 = fb
                .call(memcmp_fn, &[p1, l_geo, c8], TypeId::I32, None, None)
                .unwrap();
            let m2 = fb
                .call(memcmp_fn, &[p2, l_type, c4], TypeId::I32, None, None)
                .unwrap();
            let m1_ext = fb.cast(Opcode::SExt, m1, TypeId::I64);
            let m2_ext = fb.cast(Opcode::ZExt, m2, TypeId::I64);
            let both = fb.binop(Opcode::Or, InstFlags::NONE, m1_ext, m2_ext);
            let eq = fb.icmp(ICmpPred::Eq, both, z64);
            fb.memcpy(out, l_false, c5, 1, false);
            fb.ret(&[eq]);
            fb.finish();
        }
        let mut module = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Call), "memcmp through SExt/ZExt/Or == 0 must inline");
        assert!(!ops.contains(&Opcode::Xor), "xor(a, const) != 0 must fold directly to icmp ne a, const");
        assert!(!ops.contains(&Opcode::Memcpy), "5-byte .rodata 'false' memcpy must lower to 2 ConstInt stores");
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Store).count(),
            2,
            "5-byte .rodata memcpy must emit exactly 2 I32 stores"
        );
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Load).count(),
            2,
            "only the 2 runtime pointers should be loaded; .rodata constants must fold to ConstInt"
        );
    }

    #[test]
    fn instcombine_available_externally_rodata_and_memcmp_up_to_48_bytes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let key34 = *b"abcdefghijklmnopqrstuvwxyz01234567";
        let key48 = *b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHijkl";

        // 1. Positive: `AvailableExternally` 34-byte and 48-byte `.rodata` keys lower cleanly
        //    to 5 / 6 inline I64 loads + immediate compares, matching interpreter semantics.
        for (len, key_bytes, expected_loads) in [
            (34usize, key34.as_slice(), 5usize),
            (48usize, key48.as_slice(), 6usize),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let ro_key = mb.add_data("RO_KEY", 1, DataSection::Rodata, key_bytes.to_vec());
            let mut diff_bytes = key_bytes.to_vec();
            diff_bytes[len - 1] ^= 0x01;
            let ro_diff = mb.add_data("RO_DIFF", 1, DataSection::Rodata, diff_bytes);
            let memcmp_fn = mb.declare_extern(
                "memcmp",
                wz_ir::Signature::new(
                    vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                    vec![TypeId::I32],
                    CallingConv::C,
                ),
            );
            let fid = mb.declare_function(
                "cmp_ro_key",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let use_same = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p_key = fb.addr_of_data(ro_key);
                let p_diff = fb.addr_of_data(ro_diff);
                // Select keeps the runtime side non-constant so `.rodata` folding only
                // resolves `p_key` (not `p_rt`).
                let p_rt = fb.select(use_same, p_key, p_diff);
                let c_len = fb.const_int(TypeId::I64, len as u128);
                let z32 = fb.const_zero(TypeId::I32);
                let mc = fb
                    .call(memcmp_fn, &[p_rt, p_key, c_len], TypeId::I32, None, None)
                    .unwrap();
                let eq = fb.icmp(ICmpPred::Eq, mc, z32);
                fb.ret(&[eq]);
                fb.finish();
            }
            let mut module = mb.finish();
            module.data_objects[ro_key.index()].linkage = Linkage::AvailableExternally;
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            pipe.run_module(&mut module, None).unwrap();
            wz_ir::verify_module(&module).unwrap();

            let f = module.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::Call), "{len}-byte AvailableExternally .rodata memcmp must inline");
            assert_eq!(
                ops.iter().filter(|&&o| o == Opcode::Load).count(),
                expected_loads,
                "{len}-byte .rodata memcmp must emit {expected_loads} I64 loads"
            );

            for (same, expected) in [(true, true), (false, false)] {
                let mut it = wz_ir::Interpreter::new(&module, InterpConfig::default());
                let out = it.run(fid, &[InterpValue::bool_val(same)]).unwrap();
                assert_eq!(
                    out.status,
                    wz_ir::InterpStatus::Returned(vec![InterpValue::bool_val(expected)])
                );
            }
        }

        // 2. Negative: non-.rodata 34-byte memcmp, 49-byte .rodata memcmp, WeakAny .rodata
        //    34-byte memcmp, and LinkOnceAny / writable .rodata loads must NOT fold.
        let mut mb = ModuleBuilder::new(target);
        let ro34_weak = mb.add_data("RO34_WEAK", 1, DataSection::Rodata, key34.to_vec());
        let ro49 = mb.add_data("RO49", 1, DataSection::Rodata, vec![b'z'; 49]);
        let ro_linkonce_any = mb.add_data("RO_LOA", 1, DataSection::Rodata, vec![0x42; 8]);
        let ro_writable = mb.add_data("RO_WR", 1, DataSection::Rodata, vec![0x43; 8]);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "neg_ro_memcmp_and_loads",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p1 = fb.param(0);
            let p2 = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c34 = fb.const_int(TypeId::I64, 34);
            let c49 = fb.const_int(TypeId::I64, 49);
            let z32 = fb.const_zero(TypeId::I32);
            let z8 = fb.const_zero(TypeId::I8);
            let g_weak = fb.addr_of_data(ro34_weak);
            let g_49 = fb.addr_of_data(ro49);
            let g_loa = fb.addr_of_data(ro_linkonce_any);
            let g_wr = fb.addr_of_data(ro_writable);

            let m_rt = fb.call(memcmp_fn, &[p1, p2, c34], TypeId::I32, None, None).unwrap();
            let m_weak = fb.call(memcmp_fn, &[p1, g_weak, c34], TypeId::I32, None, None).unwrap();
            let m_49 = fb.call(memcmp_fn, &[p1, g_49, c49], TypeId::I32, None, None).unwrap();
            let l_loa = fb.load(g_loa, TypeId::I8, 1);
            let l_wr = fb.load(g_wr, TypeId::I8, 1);

            let o1 = fb.binop(Opcode::Or, InstFlags::NONE, m_rt, m_weak);
            let o2 = fb.binop(Opcode::Or, InstFlags::NONE, o1, m_49);
            let c1 = fb.icmp(ICmpPred::Eq, o2, z32);
            let lo = fb.binop(Opcode::Or, InstFlags::NONE, l_loa, l_wr);
            let c2 = fb.icmp(ICmpPred::Eq, lo, z8);
            let res = fb.binop(Opcode::And, InstFlags::NONE, c1, c2);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        module.data_objects[ro34_weak.index()].linkage = Linkage::WeakAny;
        module.data_objects[ro_linkonce_any.index()].linkage = Linkage::LinkOnceAny;
        module.data_objects[ro_writable.index()].writable = true;

        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Call).count(),
            3,
            "runtime-only 34B, WeakAny 34B, and 49B memcmp calls must NOT inline"
        );
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Load).count(),
            2,
            "LinkOnceAny and writable .rodata loads must NOT fold"
        );
    }

    #[test]
    fn instcombine_swar_skip_to_escape_combines_not_masks_and_matches_all_bytes() {
        // Exhaustive identity check for all 256 byte values.
        for b in 0u8..=255 {
            let x = u64::from(b) * 0x0101_0101_0101_0101;
            let c22 = 0x2222_2222_2222_2222u64;
            let c5c = 0x5c5c_5c5c_5c5c_5c5cu64;
            let c20 = 0x2020_2020_2020_2020u64;
            let c01 = 0x0101_0101_0101_0101u64;
            let c80 = 0x8080_8080_8080_8080u64;
            let a = x.wrapping_sub(c20);
            let bq = (x ^ c22).wrapping_sub(c01);
            let bs = (x ^ c5c).wrapping_sub(c01);
            let orig = ((a & !x) | (bq & !(x ^ c22)) | (bs & !(x ^ c5c))) & c80;
            let folded = ((a | bq | bs) & !x) & c80;
            assert_eq!(orig, folded, "SWAR mismatch for byte 0x{b:02x}");
        }

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "swar_escape",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c20 = fb.const_int(TypeId::I64, 0x2020_2020_2020_2020);
            let c01 = fb.const_int(TypeId::I64, 0x0101_0101_0101_0101);
            let c22 = fb.const_int(TypeId::I64, 0x2222_2222_2222_2222);
            let c5c = fb.const_int(TypeId::I64, 0x5c5c_5c5c_5c5c_5c5c);
            let c80 = fb.const_int(TypeId::I64, 0x8080_8080_8080_8080);

            let t0 = fb.sub(x, c20);
            let nx = fb.unop(Opcode::Not, InstFlags::NONE, x);
            let m0 = fb.binop(Opcode::And, InstFlags::NONE, t0, nx);

            let xq = fb.binop(Opcode::Xor, InstFlags::NONE, x, c22);
            let t1 = fb.sub(xq, c01);
            let nxq = fb.unop(Opcode::Not, InstFlags::NONE, xq);
            let m1 = fb.binop(Opcode::And, InstFlags::NONE, t1, nxq);

            let xs = fb.binop(Opcode::Xor, InstFlags::NONE, x, c5c);
            let t2 = fb.sub(xs, c01);
            let nxs = fb.unop(Opcode::Not, InstFlags::NONE, xs);
            let m2 = fb.binop(Opcode::And, InstFlags::NONE, t2, nxs);

            let o01 = fb.binop(Opcode::Or, InstFlags::NONE, m0, m1);
            let o012 = fb.binop(Opcode::Or, InstFlags::NONE, o01, m2);
            let res = fb.binop(Opcode::And, InstFlags::NONE, o012, c80);
            fb.ret(&[res]);
            fb.finish();
        }
        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let and_count = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::And)
            .count();
        assert_eq!(and_count, 2, "expected 1 shared `& !x` and 1 final `& 0x80..`");

        for &w in &[
            0x0000_0000_0000_0000u64,
            0x4142_4344_4546_4748,
            0x4142_2244_5c46_0a48,
            0x1f20_2122_5b5c_5d7f,
            0x8081_a2dc_fffe_0001,
        ] {
            let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            let ob = ib.run(fid, &[InterpValue::i64(w as i64)]).unwrap();
            let oa = ia.run(fid, &[InterpValue::i64(w as i64)]).unwrap();
            assert_eq!(ob.status, oa.status, "SWAR IR mismatch for 0x{w:016x}");
        }
    }

    #[test]
    fn instcombine_folds_f64_classify_is_finite_consensus_and_negated_forms() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid_pos = mb.declare_function(
            "classify_non_finite",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_pos);
            let exp = fb.param(0);
            let mant = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c7ff = fb.const_int(TypeId::I64, 0x7ff);
            let z = fb.const_zero(TypeId::I64);
            let e1 = fb.icmp(ICmpPred::Eq, exp, c7ff);
            let m_ne = fb.icmp(ICmpPred::Ne, mant, z);
            let is_nan = fb.binop(Opcode::And, InstFlags::NONE, e1, m_ne);
            let e2 = fb.icmp(ICmpPred::Eq, exp, c7ff);
            let m_eq = fb.icmp(ICmpPred::Eq, mant, z);
            let is_inf = fb.binop(Opcode::And, InstFlags::NONE, e2, m_eq);
            let res = fb.binop(Opcode::Or, InstFlags::NONE, is_nan, is_inf);
            fb.ret(&[res]);
            fb.finish();
        }

        let fid_neg = mb.declare_function(
            "classify_is_finite_neg",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_neg);
            let exp = fb.param(0);
            let mant = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c7ff = fb.const_int(TypeId::I64, 0x7ff);
            let z = fb.const_zero(TypeId::I64);
            let e1 = fb.icmp(ICmpPred::Eq, exp, c7ff);
            let m_ne = fb.icmp(ICmpPred::Ne, mant, z);
            let is_nan = fb.binop(Opcode::And, InstFlags::NONE, e1, m_ne);
            let not_nan = fb.unop(Opcode::Not, InstFlags::NONE, is_nan);
            let e2 = fb.icmp(ICmpPred::Eq, exp, c7ff);
            let m_eq = fb.icmp(ICmpPred::Eq, mant, z);
            let is_inf = fb.binop(Opcode::And, InstFlags::NONE, e2, m_eq);
            let not_inf = fb.unop(Opcode::Not, InstFlags::NONE, is_inf);
            let res = fb.binop(Opcode::And, InstFlags::NONE, not_nan, not_inf);
            fb.ret(&[res]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        for (fid, want_not) in [(fid_pos, false), (fid_neg, true)] {
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::And) && !ops.contains(&Opcode::Or));
            assert_eq!(ops.contains(&Opcode::Not), want_not);
            for (exp, mant) in [(0i64, 0i64), (0x7ff, 0), (0x7ff, 123), (0x3ff, 5)] {
                let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
                let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
                let ob = ib
                    .run(fid, &[InterpValue::i64(exp), InterpValue::i64(mant)])
                    .unwrap();
                let oa = ia
                    .run(fid, &[InterpValue::i64(exp), InterpValue::i64(mant)])
                    .unwrap();
                assert_eq!(ob.status, oa.status);
            }
        }
    }

    #[test]
    fn instcombine_collapses_shift_pack_and_rejects_carry_out() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let fid_u16_add = mb.declare_function(
            "pack_u16_add",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_u16_add);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let mask16 = fb.const_int(TypeId::I32, 0xffff);
            let c16 = fb.const_int(TypeId::I32, 16);
            let c1 = fb.const_int(TypeId::I32, 1);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, x, mask16);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, lo, c16);
            let added = fb.add(sh, c1);
            let res = fb.binop(Opcode::LShr, InstFlags::NONE, added, c16);
            fb.ret(&[res]);
            fb.finish();
        }

        let fid_u32_add = mb.declare_function(
            "pack_u32_add",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_u32_add);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c32 = fb.const_int(TypeId::I64, 32);
            let cm = fb.const_int(TypeId::I64, 0xffff_ffff);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, x, c32);
            let added = fb.add(sh, cm);
            let res = fb.binop(Opcode::LShr, InstFlags::NONE, added, c32);
            fb.ret(&[res]);
            fb.finish();
        }

        let fid_neg = mb.declare_function(
            "pack_u16_carry_must_not_fold",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_neg);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c16 = fb.const_int(TypeId::I32, 16);
            let c_carry = fb.const_int(TypeId::I32, 1 << 16);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, x, c16);
            let added = fb.add(sh, c_carry);
            let res = fb.binop(Opcode::LShr, InstFlags::NONE, added, c16);
            fb.ret(&[res]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        for fid in [fid_u16_add, fid_u32_add] {
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::Shl) && !ops.contains(&Opcode::LShr));
            assert!(!ops.contains(&Opcode::Add));
        }
        let f_neg = after.defined_func(fid_neg).unwrap();
        assert!(
            f_neg
                .block_insts(BlockId::new(0))
                .any(|iid| f_neg.insts[iid.index()].op == Opcode::LShr),
            "c == (1 << k) can carry into bit k and must NOT fold"
        );

        for x in [0u64, u32::MAX as u64, u64::MAX, 0x1234_5678_9abc_def0] {
            let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            assert_eq!(
                ib.run(fid_u32_add, &[InterpValue::i64(x as i64)]).unwrap().status,
                ia.run(fid_u32_add, &[InterpValue::i64(x as i64)]).unwrap().status
            );
            assert_eq!(
                ib.run(fid_u16_add, &[InterpValue::i32(x as i32)]).unwrap().status,
                ia.run(fid_u16_add, &[InterpValue::i32(x as i32)]).unwrap().status
            );
            assert_eq!(
                ib.run(fid_neg, &[InterpValue::i32(x as i32)]).unwrap().status,
                ia.run(fid_neg, &[InterpValue::i32(x as i32)]).unwrap().status
            );
        }
    }

    #[test]
    fn instcombine_lowers_3byte_memcmp_with_ule_zero_without_slots() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "memcmp3_ule_zero",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p1 = fb.param(0);
            let p2 = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let z = fb.const_zero(TypeId::I32);
            let r = fb
                .call(memcmp_fn, &[p1, p2, c3], TypeId::I32, None, None)
                .unwrap();
            let eq = fb.icmp(ICmpPred::Ule, r, z);
            fb.ret(&[eq]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Call), "3-byte memcmp must inline");
        assert!(!ops.contains(&Opcode::AddrOfSlot), "must emit zero stack slots");
        assert_eq!(
            ops.iter().filter(|&&o| o == Opcode::Load).count(),
            4,
            "3-byte memcmp must emit 2 loads per ptr (I16 + I8)"
        );
    }

    #[test]
    fn instcombine_folds_ptrtoint_zero_select() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ptrtoint_zero_select",
            vec![TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let pi = fb.cast(Opcode::PtrToInt, p, TypeId::I64);
            let z = fb.const_zero(TypeId::I64);
            let null_p = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, pi, z);
            let sel = fb.select(is_null, null_p, p);
            fb.ret(&[sel]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select),
            "Select(PtrToInt(p) == 0, null, p) must fold directly to p"
        );
    }

    #[test]
    fn instcombine_folds_nested_byte_reassembly_and_vec_extract_pack_lo64() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 1. Nested 64-bit byte/lane reassembly: `(x & 0xffffffff) | (((w11 & 0xffff) | ((x >> 48) << 16)) << 32)` -> `x`.
        let fid_nested = mb.declare_function(
            "nested_u64_reassembly",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_nested);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let m32 = fb.const_int(TypeId::I64, 0xffff_ffff);
            let m16 = fb.const_int(TypeId::I64, 0xffff);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c48 = fb.const_int(TypeId::I64, 48);
            let lo32 = fb.binop(Opcode::And, InstFlags::NONE, x, m32);
            let w11 = fb.binop(Opcode::LShr, InstFlags::NONE, x, c32);
            let lane2 = fb.binop(Opcode::And, InstFlags::NONE, w11, m16);
            let top = fb.binop(Opcode::LShr, InstFlags::NONE, x, c48);
            let lane3 = fb.binop(Opcode::Shl, InstFlags::NONE, top, c16);
            let hi_combined = fb.binop(Opcode::Or, InstFlags::NONE, lane2, lane3);
            let hi_shifted = fb.binop(Opcode::Shl, InstFlags::NONE, hi_combined, c32);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, lo32, hi_shifted);
            fb.ret(&[out]);
            fb.finish();
        }

        // 2. Overlapping byte lanes must NOT fold.
        let fid_overlap = mb.declare_function(
            "overlap_u32_no_fold",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_overlap);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let m24 = fb.const_int(TypeId::I32, 0x00ff_ffff);
            let m24_hi = fb.const_int(TypeId::I32, 0xffff_ff00);
            let a = fb.binop(Opcode::And, InstFlags::NONE, x, m24);
            let b = fb.binop(Opcode::And, InstFlags::NONE, x, m24_hi);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, a, b);
            fb.ret(&[out]);
            fb.finish();
        }

        // 3. Contiguous LE Or-pack of 8 x `VecExtractLane(v: V128_I8, 0..8)` -> `VecExtractLane(Bitcast(v, V128_I64), 0)`.
        let fid_vpack = mb.declare_function(
            "vec_pack_lo64_i8",
            vec![TypeId::V128_I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_vpack);
            let v = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let lane0 = fb.vec_extract_lane(v, 0);
            let l0 = fb.cast(Opcode::ZExt, lane0, TypeId::I64);
            let mut acc = l0;
            for lane in 1u8..8 {
                let raw = fb.vec_extract_lane(v, lane);
                let z = fb.cast(Opcode::ZExt, raw, TypeId::I64);
                let sh_c = fb.const_int(TypeId::I64, u128::from(lane) * 8);
                let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh_c);
                acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        let f_nested = after.defined_func(fid_nested).unwrap();
        assert_eq!(
            f_nested.block_insts(BlockId::new(0)).count(),
            1,
            "nested 64-bit byte reassembly must fold directly to ret x"
        );
        let f_overlap = after.defined_func(fid_overlap).unwrap();
        assert!(
            f_overlap
                .block_insts(BlockId::new(0))
                .any(|iid| f_overlap.insts[iid.index()].op == Opcode::Or),
            "overlapping lanes must NOT fold under strict non-overlap check"
        );
        let f_vpack = after.defined_func(fid_vpack).unwrap();
        let vops: Vec<Opcode> = f_vpack
            .block_insts(BlockId::new(0))
            .map(|iid| f_vpack.insts[iid.index()].op)
            .collect();
        assert_eq!(vops, vec![Opcode::Bitcast, Opcode::VecExtractLane, Opcode::Return]);

        for x in [0u64, 0x0123_4567_89ab_cdef, u64::MAX] {
            let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            assert_eq!(
                ib.run(fid_nested, &[InterpValue::i64(x as i64)]).unwrap().status,
                ia.run(fid_nested, &[InterpValue::i64(x as i64)]).unwrap().status
            );
        }
    }

    #[test]
    fn instcombine_folds_masked_byte_sub_icmp_with_soundness_guards() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let build_case = |mb: &mut ModuleBuilder, name: &str, pred: ICmpPred, c: u128, k: u128| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::I8],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let b = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.cast(Opcode::ZExt, b, TypeId::I32);
            let cc = fb.const_int(TypeId::I32, c);
            let km = fb.const_int(TypeId::I32, 0xff);
            let kk = fb.const_int(TypeId::I32, k);
            let diff = fb.sub(x, cc);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, diff, km);
            let cmp = fb.icmp(pred, masked, kk);
            fb.ret(&[cmp]);
            fb.finish();
            fid
        };

        let fid_digit = build_case(&mut mb, "is_digit_ule", ICmpPred::Ule, 48, 9);
        let fid_ult_edge = build_case(&mut mb, "ult_sum_256_ok", ICmpPred::Ult, 247, 9);
        let fid_ule_bad = build_case(&mut mb, "ule_sum_256_bad", ICmpPred::Ule, 247, 9);
        let fid_ult_bad = build_case(&mut mb, "ult_sum_257_bad", ICmpPred::Ult, 248, 9);

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        for fid in [fid_digit, fid_ult_edge] {
            let f = after.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::And),
                "safe masked byte sub icmp must drop & 0xff"
            );
        }
        for fid in [fid_ule_bad, fid_ult_bad] {
            let f = after.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::And),
                "unsafe wrapping boundary must preserve & 0xff"
            );
        }
        for fid in [fid_digit, fid_ult_edge, fid_ule_bad, fid_ult_bad] {
            for b in [0u8, 1, 47, 48, 57, 58, 246, 247, 248, 255] {
                let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
                let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
                assert_eq!(
                    ib.run(fid, &[InterpValue::int(u128::from(b), 8)]).unwrap().status,
                    ia.run(fid, &[InterpValue::int(u128::from(b), 8)]).unwrap().status
                );
            }
        }
    }

    #[test]
    fn instcombine_folds_or_eq_pos_neg_inf_to_fabs_oeq_inf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid_f64 = mb.declare_function(
            "is_inf_f64",
            vec![TypeId::F64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_f64);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let pinf = fb.const_float_bits(TypeId::F64, u128::from(f64::INFINITY.to_bits()));
            let ninf = fb.const_float_bits(TypeId::F64, u128::from(f64::NEG_INFINITY.to_bits()));
            let eq_p = fb.fcmp(FCmpPred::Oeq, x, pinf);
            let eq_n = fb.fcmp(FCmpPred::Oeq, ninf, x);
            let is_inf = fb.binop(Opcode::Or, InstFlags::NONE, eq_p, eq_n);
            fb.ret(&[is_inf]);
            fb.finish();
        }
        let fid_f32 = mb.declare_function(
            "is_inf_f32",
            vec![TypeId::F32],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_f32);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let ninf = fb.const_float_bits(TypeId::F32, u128::from(f32::NEG_INFINITY.to_bits()));
            let pinf = fb.const_float_bits(TypeId::F32, u128::from(f32::INFINITY.to_bits()));
            let eq_n = fb.fcmp(FCmpPred::Oeq, x, ninf);
            let eq_p = fb.fcmp(FCmpPred::Oeq, x, pinf);
            let is_inf = fb.binop(Opcode::Or, InstFlags::NONE, eq_n, eq_p);
            fb.ret(&[is_inf]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        for fid in [fid_f64, fid_f32] {
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(!ops.contains(&Opcode::Or));
            assert!(ops.contains(&Opcode::FAbs));
            assert_eq!(ops.iter().filter(|&&o| o == Opcode::FCmp).count(), 1);
        }
        for v in [0.0f64, -0.0, 1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            assert_eq!(
                ib.run(fid_f64, &[InterpValue::f64(v)]).unwrap().status,
                ia.run(fid_f64, &[InterpValue::f64(v)]).unwrap().status
            );
        }
        for v in [0.0f32, -0.0, 1.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut ib = wz_ir::Interpreter::new(&before, wz_ir::InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, wz_ir::InterpConfig::default());
            assert_eq!(
                ib.run(fid_f32, &[InterpValue::f32(v)]).unwrap().status,
                ia.run(fid_f32, &[InterpValue::f32(v)]).unwrap().status
            );
        }
    }

    #[test]
    fn instcombine_preserves_multi_use_sub_in_icmp_zero_and_one() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        for &(pred, swap_const, rhs_val) in &[
            (ICmpPred::Eq, false, 0u64),
            (ICmpPred::Ne, false, 0u64),
            (ICmpPred::Ult, false, 1u64),
            (ICmpPred::Uge, false, 1u64),
            (ICmpPred::Ugt, true, 1u64),
            (ICmpPred::Ule, true, 1u64),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "multi_use_sub_cmp",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64, TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let diff = fb.binop(Opcode::Sub, InstFlags::NONE, a, b);
                let c = fb.const_int(TypeId::I64, u128::from(rhs_val));
                let cmp = if swap_const {
                    fb.icmp(pred, c, diff)
                } else {
                    fb.icmp(pred, diff, c)
                };
                fb.ret(&[diff, cmp]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(7), InterpValue::i64(7)],
                InterpConfig::default(),
            )
            .expect("multi-use Sub ICmp must preserve semantics");
            wz_ir::verify_module(&after).unwrap();
            let f = after.defined_func(fid).unwrap();
            let cmp_inst = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()])
                .find(|inst| inst.op == Opcode::ICmp)
                .expect("ICmp must remain");
            let want_pred = match (pred, rhs_val) {
                (ICmpPred::Ult | ICmpPred::Ugt, 1) => ICmpPred::Eq,
                (ICmpPred::Uge | ICmpPred::Ule, 1) => ICmpPred::Ne,
                _ => pred,
            };
            assert_eq!(ICmpPred::from_u16(cmp_inst.aux), Some(want_pred), "multi-use Sub must canonicalize ICmp({pred:?}, rhs={rhs_val}) cleanly");
            let sub_res = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()])
                .find(|inst| inst.op == Opcode::Sub)
                .expect("Sub must remain")
                .result;
            let cops = f.inst_raw_operands(&cmp_inst);
            assert!(
                ValueId::new(cops[0]) == sub_res || ValueId::new(cops[1]) == sub_res,
                "ICmp must keep comparing the shared Sub result"
            );
        }
    }

    #[test]
    fn instcombine_folds_sub_and_mask_to_and_not_mask() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let samples: &[u64] = &[0, 1, 7, 8, 15, 16, 127, 128, u64::MAX - 7, u64::MAX];

        for &swap_and in &[false, true] {
            for &keep_and_alive in &[false, true] {
                let mut mb = ModuleBuilder::new(target);
                let ret_tys = if keep_and_alive {
                    vec![TypeId::I64, TypeId::I64]
                } else {
                    vec![TypeId::I64]
                };
                let fid = mb.declare_function(
                    "sub_and_mask",
                    vec![TypeId::I64],
                    ret_tys,
                    CallingConv::Rust,
                );
                {
                    let mut fb = mb.build_function(fid);
                    let x = fb.param(0);
                    let b0 = fb.create_block();
                    fb.switch_to_block(b0);
                    let m = fb.const_int(TypeId::I64, 7);
                    let masked = if swap_and {
                        fb.binop(Opcode::And, InstFlags::NONE, m, x)
                    } else {
                        fb.binop(Opcode::And, InstFlags::NONE, x, m)
                    };
                    let res = fb.binop(Opcode::Sub, InstFlags::NUW, x, masked);
                    if keep_and_alive {
                        fb.ret(&[res, masked]);
                    } else {
                        fb.ret(&[res]);
                    }
                    fb.finish();
                }
                let module = mb.finish();
                let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(crate::passes::DseAdcePass);
                for &xv in samples {
                    let after = crate::fuzz::diff_check_pipeline(
                        &module,
                        &pipe,
                        fid,
                        &[InterpValue::i64(xv as i64)],
                        InterpConfig::default(),
                    )
                    .expect("Sub(x, And(x, 7)) fold must preserve semantics");
                    wz_ir::verify_module(&after).unwrap();
                    let f = after.defined_func(fid).unwrap();
                    assert!(
                        !f.block_insts(BlockId::new(0))
                            .any(|iid| f.insts[iid.index()].op == Opcode::Sub),
                        "Sub(x, And(x, 7)) must fold to And(x, !7)"
                    );
                    let and_consts: Vec<u128> = f
                        .block_insts(BlockId::new(0))
                        .filter_map(|iid| {
                            let inst = f.insts[iid.index()];
                            if inst.op != Opcode::And {
                                return None;
                            }
                            let ops = f.inst_raw_operands(&inst);
                            const_int_of(f, ValueId::new(ops[1]))
                                .or_else(|| const_int_of(f, ValueId::new(ops[0])))
                                .map(|(c, _)| c)
                        })
                        .collect();
                    assert!(
                        and_consts.contains(&((!7u64) as u128)),
                        "expected And(x, !7) in {and_consts:?}"
                    );
                    if keep_and_alive {
                        assert_eq!(
                            and_consts.len(),
                            2,
                            "original And must be preserved when used elsewhere"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn instcombine_folds_aligned_pow2_unsigned_icmp_to_zero() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let samples: &[u64] = &[0, 1, 7, 8, 9, 15, 16, u64::MAX - 7, u64::MAX];

        for &(use_shl, pred, swap_const, expected_pred) in &[
            (false, ICmpPred::Uge, false, ICmpPred::Ne),
            (false, ICmpPred::Ule, true, ICmpPred::Ne),
            (false, ICmpPred::Ult, false, ICmpPred::Eq),
            (false, ICmpPred::Ugt, true, ICmpPred::Eq),
            (true, ICmpPred::Uge, false, ICmpPred::Ne),
            (true, ICmpPred::Ult, false, ICmpPred::Eq),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "aligned_cmp",
                vec![TypeId::I64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let aligned = if use_shl {
                    let sh = fb.const_int(TypeId::I64, 3);
                    fb.binop(Opcode::Shl, InstFlags::NONE, x, sh)
                } else {
                    let mask = fb.const_int(TypeId::I64, (!7u64) as u128);
                    fb.binop(Opcode::And, InstFlags::NONE, x, mask)
                };
                let k = fb.const_int(TypeId::I64, 8);
                let cmp = if swap_const {
                    fb.icmp(pred, k, aligned)
                } else {
                    fb.icmp(pred, aligned, k)
                };
                fb.ret(&[cmp]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            for &xv in samples {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::i64(xv as i64)],
                    InterpConfig::default(),
                )
                .expect("aligned pow2 ICmp fold must preserve semantics");
                wz_ir::verify_module(&after).unwrap();
                let f = after.defined_func(fid).unwrap();
                let cmp_inst = f
                    .block_insts(BlockId::new(0))
                    .map(|iid| f.insts[iid.index()])
                    .find(|inst| inst.op == Opcode::ICmp)
                    .expect("folded ICmp must remain");
                assert_eq!(ICmpPred::from_u16(cmp_inst.aux), Some(expected_pred));
                let cops = f.inst_raw_operands(&cmp_inst);
                assert_eq!(
                    const_int_of(f, ValueId::new(cops[1])).map(|(c, _)| c),
                    Some(0),
                    "aligned pow2 ICmp must compare against 0"
                );
            }
        }
    }

    #[test]
    fn instcombine_folds_icmp_select_with_known_distinct_arm() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Positive 1: ICmp(Eq, Select(cond, 0, x | 1), 0) -> cond (KnownBits proves arm != 0).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "icmp_sel_kb_eq",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let odd = fb.binop(Opcode::Or, InstFlags::NONE, x, one);
                let sel = fb.select(cond, zero, odd);
                let res = fb.icmp(ICmpPred::Eq, sel, zero);
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            for (c, x) in [(true, 0i64), (false, 4i64), (true, 99i64), (false, -2i64)] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::i64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Select | Opcode::ICmp)),
                    "ICmp(Eq, Select(cond, 0, x | 1), 0) must fold directly to cond"
                );
            }
        }

        // Positive 2: ICmp(Ne, Select(cond, 5, x & !1), 5) -> Not(cond) (KnownBits proves even != 5).
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "icmp_sel_kb_ne_nz",
                vec![TypeId::I1, TypeId::I64],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let x = fb.param(1);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let five = fb.const_int(TypeId::I64, 5);
                let even_mask = fb.const_int(TypeId::I64, (!1u64) as u128);
                let even = fb.binop(Opcode::And, InstFlags::NONE, x, even_mask);
                let sel = fb.select(cond, five, even);
                let res = fb.icmp(ICmpPred::Ne, sel, five);
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            for (c, x) in [(true, 0i64), (false, 5i64), (true, 8i64)] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::i64(x)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Select | Opcode::ICmp)),
                    "ICmp(Ne, Select(cond, 5, even), 5) must fold directly to Not(cond)"
                );
            }
        }

        // Positive 3: ICmp(Eq, Select(cond, null, PtrOffset(AddrOfSlot(16B), 8)), null) -> cond.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "icmp_sel_slot_off",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let slot = fb.create_slot(16, 8);
                let base = fb.addr_of_slot(slot);
                let off8 = fb.const_int(TypeId::I64, 8);
                let field = fb.ptr_offset(base, off8);
                let null_p = fb.const_zero(TypeId::PTR);
                let sel = fb.select(cond, null_p, field);
                let res = fb.icmp(ICmpPred::Eq, sel, null_p);
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            for c in [true, false] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Select | Opcode::ICmp)),
                    "ICmp(Eq, Select(cond, null, slot+8), null) must fold to cond"
                );
            }
        }

        // Negative: narrowing PtrToInt(AddrOfSlot) -> I8 MUST NOT be assumed non-zero.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "icmp_sel_trunc_ptr_to_i8",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let cond = fb.param(0);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let slot = fb.create_slot(16, 8);
                let base = fb.addr_of_slot(slot);
                let low8 = fb.cast(Opcode::PtrToInt, base, TypeId::I8);
                let z8 = fb.const_zero(TypeId::I8);
                let sel = fb.select(cond, z8, low8);
                let res = fb.icmp(ICmpPred::Eq, sel, z8);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut module, None).unwrap();
            wz_ir::verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            assert!(
                f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "narrowing PtrToInt(AddrOfSlot) -> I8 MUST NOT be assumed non-zero"
            );
        }
    }

    #[test]
    fn instcombine_folds_128b_rodata_memcpy_and_collapses_bounds_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut table = vec![0u8; 128];
        for i in 0..16u64 {
            let bytes = (i * 3).to_le_bytes();
            let off = (i as usize) * 8;
            table[off..off + 8].copy_from_slice(&bytes);
        }
        let ro = mb.add_data("MSG_SCHED_128", 8, wz_ir::DataSection::Rodata, table);
        let fid = mb.declare_function(
            "memcpy_128_rodata_bounds",
            vec![],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let slot = fb.create_slot(128, 8);
            let dst = fb.addr_of_slot(slot);
            let src = fb.addr_of_data(ro);
            let len = fb.const_int(TypeId::I64, 128);
            fb.memcpy(dst, src, len, 8, false);
            let off = fb.const_int(TypeId::I64, 40); // word 5 == 15
            let p5 = fb.ptr_offset(dst, off);
            let v5 = fb.load(p5, TypeId::I64, 8);
            let lim = fb.const_int(TypeId::I64, 16);
            let ok = fb.icmp(ICmpPred::Ult, v5, lim);
            fb.ret(&[ok]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::SccpPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let ops: Vec<Opcode> = f
            .block_insts(BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect();
        assert!(!ops.contains(&Opcode::Memcpy), "128B Rodata Memcpy must scalarize");
        assert!(!ops.contains(&Opcode::ICmp), "bounds check on 128B Rodata element must fold");
        let mut interp = wz_ir::Interpreter::new(&module, wz_ir::InterpConfig::default());
        let out = interp.run(fid, &[]).unwrap();
        assert_eq!(out.status, wz_ir::InterpStatus::Returned(vec![InterpValue::bool_val(true)]));
    }

    #[test]
    fn instcombine_folds_redundant_vec_and_after_vec_lshr() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for swap_order in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "vec_lshr_and_redundant",
                vec![TypeId::V128_I8],
                vec![TypeId::V128_I8],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let b0 = fb.create_block();
                fb.switch_to_block(b0);
                let x = fb.param(0);
                let k4 = fb.const_int(TypeId::I8, 4);
                let k_vec = fb.vec_splat(k4, TypeId::V128_I8);
                let shr = fb.binop(Opcode::LShr, InstFlags::NONE, x, k_vec);
                let m0f = fb.const_int(TypeId::I8, 0x0f);
                let m_vec = fb.vec_splat(m0f, TypeId::V128_I8);
                let res = if swap_order {
                    fb.binop(Opcode::And, InstFlags::NONE, m_vec, shr)
                } else {
                    fb.binop(Opcode::And, InstFlags::NONE, shr, m_vec)
                };
                fb.ret(&[res]);
                fb.finish();
            }
            let mut module = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(InstCombinePass);
            pipe.run_module(&mut module, None).unwrap();
            wz_ir::verify_module(&module).unwrap();

            let f = module.defined_func(fid).unwrap();
            let has_and = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::And);
            assert!(
                !has_and,
                "VecAnd(VecLShr(x, 4), 0x0f) must fold to VecLShr(x, 4) (swap_order={swap_order})"
            );
        }

        // Negative: mask 0x07 drops bit 3 surviving from `lshr 4` -> must NOT fold.
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "vec_lshr_and_needed",
            vec![TypeId::V128_I8],
            vec![TypeId::V128_I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.param(0);
            let k4 = fb.const_int(TypeId::I8, 4);
            let k_vec = fb.vec_splat(k4, TypeId::V128_I8);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, x, k_vec);
            let m07 = fb.const_int(TypeId::I8, 0x07);
            let m_vec = fb.vec_splat(m07, TypeId::V128_I8);
            let res = fb.binop(Opcode::And, InstFlags::NONE, shr, m_vec);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();
        let f = module.defined_func(fid).unwrap();
        assert!(
            f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::And),
            "mask 0x07 after I8 LShr 4 must be preserved"
        );
    }

    #[test]
    fn instcombine_canonicalizes_shifted_mask_icmp_for_ubfx_cmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "shifted_exp_cmp",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.param(0);
            let mask = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
            let cmp = fb.icmp(ICmpPred::Eq, masked, mask);
            fb.ret(&[cmp]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(InstCombinePass);
        for v in [0u128, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7fe0_0000_0000_0000] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::int(v, 64)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<Opcode> = f
                .block_insts(BlockId::new(0))
                .map(|iid| f.insts[iid.index()].op)
                .collect();
            assert!(ops.contains(&Opcode::LShr), "expected canonical LShr for shifted mask");
            assert!(ops.contains(&Opcode::And), "expected canonical low-width And mask");
        }

        // Unmatched outside-mask bits fold immediately to false/true.
        let mut mb2 = ModuleBuilder::new(target);
        let f2 = mb2.declare_function(
            "shifted_mask_impossible",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(f2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let x = fb.param(0);
            let mask = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let bad_c = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0001);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
            let cmp = fb.icmp(ICmpPred::Eq, masked, bad_c);
            fb.ret(&[cmp]);
            fb.finish();
        }
        let mut m2 = mb2.finish();
        pipe.run_module(&mut m2, None).unwrap();
        wz_ir::verify_module(&m2).unwrap();
        let f = m2.defined_func(f2).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
            "impossible outside-mask bits must fold ICmp to ConstInt"
        );
    }

    #[test]
    fn instcombine_folds_phi_and_1_ordering_selects_and_float_bitcast_is_finite() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);

        // 1. `And(Phi([0, 1, ZExt(b)]), 1)` eliminates redundant `And`.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "phi_and_1",
                vec![TypeId::I1, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c = fb.param(0);
                let b = fb.param(1);
                let bb0 = fb.create_block();
                let t = fb.create_block();
                let e = fb.create_block();
                let m = fb.create_block();
                fb.switch_to_block(bb0);
                fb.branch(c, t, e);
                fb.switch_to_block(t);
                let z = fb.cast(Opcode::ZExt, b, TypeId::I64);
                fb.jump(m);
                fb.switch_to_block(e);
                let one = fb.const_int(TypeId::I64, 1);
                fb.jump(m);
                fb.switch_to_block(m);
                let (_, pv) = fb.phi(TypeId::I64, &[(t, z), (e, one)]);
                let mask1 = fb.const_int(TypeId::I64, 1);
                let masked = fb.binop(Opcode::And, InstFlags::NONE, pv, mask1);
                fb.ret(&[masked]);
                fb.finish();
            }
            let module = mb.finish();
            for (c, b) in [(true, false), (true, true), (false, false)] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::bool_val(b)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !(0..f.blocks.len()).any(|bi| {
                        f.block_insts(BlockId::from_usize(bi))
                            .any(|iid| f.insts[iid.index()].op == Opcode::And)
                    }),
                    "And(Phi({{0, 1}}), 1) must fold away"
                );
            }
        }

        // 2. `Ordering` (`memcmp < 0`) `Select(cond, -1i8, ZExt(b))` checks:
        //    - `eq 0xfe` -> constant `false`
        //    - `slt (sext i8 -> i64 ...), 0` -> `cond`
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "ordering_eq_fe",
                vec![TypeId::I1, TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c = fb.param(0);
                let b = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let neg1 = fb.const_int(TypeId::I8, 0xff);
                let bz = fb.cast(Opcode::ZExt, b, TypeId::I8);
                let ord = fb.select(c, neg1, bz);
                let fe = fb.const_int(TypeId::I8, 0xfe);
                let cmp = fb.icmp(ICmpPred::Eq, ord, fe);
                fb.ret(&[cmp]);
                fb.finish();
            }
            let module = mb.finish();
            for (c, b) in [(false, false), (false, true), (true, false), (true, true)] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::bool_val(b)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                    "Select(c, 0xff, ZExt(b)) == 0xfe must fold to false"
                );
            }
        }

        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "ordering_sext_slt_zero",
                vec![TypeId::I1, TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let c = fb.param(0);
                let b = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let neg1 = fb.const_int(TypeId::I8, 0xff);
                let bz = fb.cast(Opcode::ZExt, b, TypeId::I8);
                let ord = fb.select(c, neg1, bz);
                let ord64 = fb.cast(Opcode::SExt, ord, TypeId::I64);
                let z0 = fb.const_zero(TypeId::I64);
                let cmp = fb.icmp(ICmpPred::Slt, ord64, z0);
                fb.ret(&[cmp]);
                fb.finish();
            }
            let module = mb.finish();
            for (c, b) in [(false, false), (false, true), (true, false), (true, true)] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::bool_val(c), InterpValue::bool_val(b)],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                assert!(
                    !f.block_insts(BlockId::new(0))
                        .any(|iid| matches!(f.insts[iid.index()].op, Opcode::SExt | Opcode::ICmp)),
                    "SExt(Select(c, -1i8, ZExt(b))) <s 0 must fold directly to c"
                );
            }
        }

        // 3. Bit-level `f64` and `f32` `is_finite` on `Bitcast` fold to `(bits << 1) <u threshold`.
        for (is_f64, shifted) in [(true, false), (true, true), (false, false), (false, true)] {
            let mut mb = ModuleBuilder::new(target);
            let fty = if is_f64 { TypeId::F64 } else { TypeId::F32 };
            let ity = if is_f64 { TypeId::I64 } else { TypeId::I32 };
            let fid = mb.declare_function(
                "bit_is_finite",
                vec![fty],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let bits = fb.cast(Opcode::Bitcast, x, ity);
                let cmp = if shifted {
                    let sh = fb.const_int(ity, if is_f64 { 52 } else { 23 });
                    let m = fb.const_int(ity, if is_f64 { 0x7ff } else { 0xff });
                    let shr = fb.binop(Opcode::LShr, InstFlags::NONE, bits, sh);
                    let exp = fb.binop(Opcode::And, InstFlags::NONE, shr, m);
                    fb.icmp(ICmpPred::Ne, exp, m)
                } else {
                    let m = fb.const_int(
                        ity,
                        if is_f64 {
                            0x7ff0_0000_0000_0000
                        } else {
                            0x7f80_0000
                        },
                    );
                    let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, m);
                    fb.icmp(ICmpPred::Ne, exp, m)
                };
                fb.ret(&[cmp]);
                fb.finish();
            }
            let module = mb.finish();
            let vals: Vec<InterpValue> = if is_f64 {
                vec![
                    InterpValue::f64(0.0),
                    InterpValue::f64(-1.5),
                    InterpValue::f64(f64::INFINITY),
                    InterpValue::f64(f64::NEG_INFINITY),
                    InterpValue::f64(f64::NAN),
                ]
            } else {
                vec![
                    InterpValue::f32(0.0),
                    InterpValue::f32(-1.5),
                    InterpValue::f32(f32::INFINITY),
                    InterpValue::f32(f32::NEG_INFINITY),
                    InterpValue::f32(f32::NAN),
                ]
            };
            for v in vals {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[v],
                    InterpConfig::default(),
                )
                .unwrap();
                let f = after.defined_func(fid).unwrap();
                let ops: Vec<Opcode> = f
                    .block_insts(BlockId::new(0))
                    .map(|iid| f.insts[iid.index()].op)
                    .collect();
                assert!(
                    ops.contains(&Opcode::Shl) && !ops.contains(&Opcode::And),
                    "float bitcast is_finite (is_f64={is_f64}, shifted={shifted}) must fold to Shl+ICmp, got {ops:?}"
                );
            }
        }
    }

    #[test]
    fn instcombine_folds_sign_cleared_is_finite_and_equiv_i1_select() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe =
            crate::OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);

        let mut mb = ModuleBuilder::new(target);
        let f_abs = mb.declare_function(
            "abs_mask_is_finite",
            vec![TypeId::F64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_abs);
            let f = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
            let abs_m = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
            let abs_bits = fb.binop(Opcode::And, InstFlags::NONE, bits, abs_m);
            let exp_m = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let exp = fb.binop(Opcode::And, InstFlags::NONE, abs_bits, exp_m);
            let cmp = fb.icmp(ICmpPred::Ne, exp, exp_m);
            fb.ret(&[cmp]);
            fb.finish();
        }
        let f_sel = mb.declare_function(
            "select_equiv_i1",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_sel);
            let cond = fb.param(0);
            let x = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let m1 = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let m2 = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
            let c1 = fb.icmp(ICmpPred::Ne, x, m1);
            let c2 = fb.icmp(ICmpPred::Ne, x, m2);
            let s = fb.select(cond, c1, c2);
            fb.ret(&[s]);
            fb.finish();
        }
        let module = mb.finish();

        for v in [0.0f64, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_abs,
                &[InterpValue::f64(v)],
                InterpConfig::default(),
            )
            .unwrap();
            let ops: Vec<Opcode> = after
                .defined_func(f_abs)
                .unwrap()
                .block_insts(BlockId::new(0))
                .map(|iid| after.defined_func(f_abs).unwrap().insts[iid.index()].op)
                .collect();
            assert!(
                ops.contains(&Opcode::Shl) && !ops.contains(&Opcode::And),
                "sign-cleared f64 is_finite must fold to Shl+ICmp, got {ops:?}"
            );
        }

        let after_sel = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            f_sel,
            &[InterpValue::bool_val(true), InterpValue::i64(42)],
            InterpConfig::default(),
        )
        .unwrap();
        let has_select = after_sel
            .defined_func(f_sel)
            .unwrap()
            .block_insts(BlockId::new(0))
            .any(|iid| after_sel.defined_func(f_sel).unwrap().insts[iid.index()].op == Opcode::Select);
        assert!(!has_select, "Select over equivalent i1 ICmps must fold away");
    }

    #[test]
    fn instcombine_folds_nonzero_ctz_and_clz_bounds_checks_but_keeps_unguarded() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe =
            crate::OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);

        let mut mb = ModuleBuilder::new(target);
        // 1. Guarded `ctz(x)` where `x != 0`: `zext(trunc(ctz(x), i8), i64) <u 64` -> true,
        //    and `trunc(ctz(x), i8) & 63` -> `trunc(ctz(x), i8)`.
        let f_guarded = mb.declare_function(
            "ctz_nonzero_bounds",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_guarded);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            let bb_zero = fb.create_block();
            let bb_nz = fb.create_block();
            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let is_z = fb.icmp(ICmpPred::Eq, x, c0);
            fb.branch(is_z, bb_zero, bb_nz);

            fb.switch_to_block(bb_zero);
            fb.ret(&[c0]);

            fb.switch_to_block(bb_nz);
            let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
            let sq = fb.cast(Opcode::Trunc, tz, TypeId::I8);
            let sq64 = fb.cast(Opcode::ZExt, sq, TypeId::I64);
            let c64 = fb.const_int(TypeId::I64, 64);
            let in_bounds = fb.icmp(ICmpPred::Ult, sq64, c64);
            let c63 = fb.const_int(TypeId::I8, 63);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, sq, c63);
            let masked64 = fb.cast(Opcode::ZExt, masked, TypeId::I64);
            let in_b64 = fb.cast(Opcode::ZExt, in_bounds, TypeId::I64);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, masked64, in_b64);
            fb.ret(&[out]);
            fb.finish();
        }
        // 2. Unguarded `ctz(x)` where `x` may be 0: `ctz(0) == 64`, so `<u 64` MUST NOT fold!
        let f_unguarded = mb.declare_function(
            "ctz_maybe_zero_bounds",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_unguarded);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
            let c64 = fb.const_int(TypeId::I64, 64);
            let in_bounds = fb.icmp(ICmpPred::Ult, tz, c64);
            fb.ret(&[in_bounds]);
            fb.finish();
        }
        // 3. Guarded `clz(x)` where `x != 0`: `clz(x) <u 64` -> true.
        let f_clz = mb.declare_function(
            "clz_nonzero_bounds",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_clz);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            let bb_zero = fb.create_block();
            let bb_nz = fb.create_block();
            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let nz = fb.icmp(ICmpPred::Ne, x, c0);
            fb.branch(nz, bb_nz, bb_zero);

            fb.switch_to_block(bb_zero);
            let f_val = fb.const_int(TypeId::I1, 0);
            fb.ret(&[f_val]);

            fb.switch_to_block(bb_nz);
            let lz = fb.unop(Opcode::Clz, InstFlags::NONE, x);
            let c64 = fb.const_int(TypeId::I64, 64);
            let ok = fb.icmp(ICmpPred::Ult, lz, c64);
            fb.ret(&[ok]);
            fb.finish();
        }
        let module = mb.finish();

        for v in [0u64, 1, 8, 1u64 << 63, u64::MAX] {
            let after_g = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_guarded,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
            let bb_nz = BlockId::new(2);
            let f = after_g.defined_func(f_guarded).unwrap();
            let has_icmp = f
                .block_insts(bb_nz)
                .any(|iid| f.insts[iid.index()].op == Opcode::ICmp);
            let has_and = f
                .block_insts(bb_nz)
                .any(|iid| f.insts[iid.index()].op == Opcode::And);
            assert!(!has_icmp, "ctz(non_zero) <u 64 must fold to const true");
            assert!(!has_and, "trunc(ctz(non_zero)) & 63 must fold away");

            let after_u = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_unguarded,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
            let fu = after_u.defined_func(f_unguarded).unwrap();
            assert!(
                fu.block_insts(BlockId::new(0))
                    .any(|iid| fu.insts[iid.index()].op == Opcode::ICmp),
                "unguarded ctz(x) <u 64 must NOT fold when x may be 0"
            );

            let after_c = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_clz,
                &[InterpValue::i64(v as i64)],
                InterpConfig::default(),
            )
            .unwrap();
            let fc = after_c.defined_func(f_clz).unwrap();
            assert!(
                !fc.block_insts(BlockId::new(2))
                    .any(|iid| fc.insts[iid.index()].op == Opcode::ICmp),
                "clz(non_zero) <u 64 must fold to const true"
            );
        }
    }

    #[test]
    fn instcombine_folds_niche_zext_select_and_nested_const_select_bounds() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe =
            crate::OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);

        let mut mb = ModuleBuilder::new(target);
        // 1. `ICmp(Ult, ZExt(Select(x <u 6, b, 255i8), i64), 6)` -> `x <u 6`
        //    and `Select(x >=u 6, 0, ZExt(Select(x <u 6, b, 255i8), i64))` -> `Select(x >=u 6, 0, x)`.
        let f_niche = mb.declare_function(
            "niche_zext_select_fold",
            vec![TypeId::I8],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_niche);
            let b = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let c6 = fb.const_int(TypeId::I64, 6);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c255 = fb.const_int(TypeId::I8, 255);
            let c255_64 = fb.const_int(TypeId::I64, 255);
            let in_range = fb.icmp(ICmpPred::Ult, x, c6);
            let opt = fb.select(in_range, b, c255);
            let opt64 = fb.cast(Opcode::ZExt, opt, TypeId::I64);
            let is_some = fb.icmp(ICmpPred::Ne, opt64, c255_64);
            let in_bounds = fb.icmp(ICmpPred::Ult, opt64, c6);
            let out_of_range = fb.icmp(ICmpPred::Uge, x, c6);
            let val = fb.select(out_of_range, c0, opt64);
            let flag = fb.binop(Opcode::And, InstFlags::NONE, is_some, in_bounds);
            let flag64 = fb.cast(Opcode::ZExt, flag, TypeId::I64);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, val, flag64);
            fb.ret(&[res]);
            fb.finish();
        }
        // 2. Nested constant `Select` chain `[1, 2, 3, 4] <u 6` -> const true.
        let f_chain = mb.declare_function(
            "const_select_chain_bounds",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_chain);
            let idx = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let v1 = fb.const_int(TypeId::I8, 1);
            let v2 = fb.const_int(TypeId::I8, 2);
            let v3 = fb.const_int(TypeId::I8, 3);
            let v4 = fb.const_int(TypeId::I8, 4);
            let eq0 = fb.icmp(ICmpPred::Eq, idx, c0);
            let eq1 = fb.icmp(ICmpPred::Eq, idx, c1);
            let eq2 = fb.icmp(ICmpPred::Eq, idx, c2);
            let s2 = fb.select(eq2, v3, v4);
            let s1 = fb.select(eq1, v2, s2);
            let s0 = fb.select(eq0, v1, s1);
            let s0_64 = fb.cast(Opcode::ZExt, s0, TypeId::I64);
            let c6 = fb.const_int(TypeId::I64, 6);
            let ok = fb.icmp(ICmpPred::Ult, s0_64, c6);
            fb.ret(&[ok]);
            fb.finish();
        }
        let module = mb.finish();

        for b in [0u8, 1, 5, 6, 7, 255] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_niche,
                &[InterpValue::int(u128::from(b), 8)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(f_niche).unwrap();
            let selects = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Select)
                .count();
            assert_eq!(
                selects, 1,
                "redundant niche Select must collapse to a single Select"
            );
        }

        for idx in [0i64, 1, 2, 3, 99] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_chain,
                &[InterpValue::i64(idx)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(f_chain).unwrap();
            assert!(
                !f.block_insts(BlockId::new(0))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "ZExt(Select(1,2,3,4)) <u 6 must fold to const true"
            );
        }
    }

    #[test]
    fn instcombine_folds_dominating_ult_guard_on_add_offset() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Positive case: `if x < 4 { return (x + 34) < 41; }` -> folds to `true`!
        let f_ok = mb.declare_function(
            "dom_ult_add_ok",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_ok);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            fb.switch_to_block(b0);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c34 = fb.const_int(TypeId::I64, 34);
            let c41 = fb.const_int(TypeId::I64, 41);
            let f_val = fb.const_int(TypeId::I1, 0);
            let lt4 = fb.icmp(ICmpPred::Ult, x, c4);
            fb.branch(lt4, b1, b2);
            fb.switch_to_block(b1);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, c34);
            let lt41 = fb.icmp(ICmpPred::Ult, sum, c41);
            fb.ret(&[lt41]);
            fb.switch_to_block(b2);
            fb.ret(&[f_val]);
            fb.finish();
        }

        // Negative case (wrap-around): `if x < 4 { return (x + (u64::MAX - 1)) < 10; }`
        // When `x == 0`, `sum = u64::MAX - 1 >= 10` (false); when `x == 2`, `sum = 0 < 10` (true).
        // Must NOT fold!
        let f_wrap = mb.declare_function(
            "dom_ult_add_wrap",
            vec![TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_wrap);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            fb.switch_to_block(b0);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c_big = fb.const_int(TypeId::I64, u128::from(u64::MAX - 1));
            let c10 = fb.const_int(TypeId::I64, 10);
            let f_val = fb.const_int(TypeId::I1, 0);
            let lt4 = fb.icmp(ICmpPred::Ult, x, c4);
            fb.branch(lt4, b1, b2);
            fb.switch_to_block(b1);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, c_big);
            let lt10 = fb.icmp(ICmpPred::Ult, sum, c10);
            fb.ret(&[lt10]);
            fb.switch_to_block(b2);
            fb.ret(&[f_val]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);

        for x in [0i64, 1, 2, 3, 4, 100] {
            let after_ok = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_ok,
                &[InterpValue::i64(x)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after_ok.defined_func(f_ok).unwrap();
            assert!(
                !f.block_insts(BlockId::new(1))
                    .any(|iid| f.insts[iid.index()].op == Opcode::ICmp),
                "dominating `x < 4` must fold `(x + 34) < 41` to const true"
            );

            let after_wrap = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                f_wrap,
                &[InterpValue::i64(x)],
                InterpConfig::default(),
            )
            .unwrap();
            let fw = after_wrap.defined_func(f_wrap).unwrap();
            assert!(
                fw.block_insts(BlockId::new(1))
                    .any(|iid| fw.insts[iid.index()].op == Opcode::ICmp),
                "wrapping `x + (u64::MAX - 1) < 10` must NOT fold"
            );
        }
    }

    #[test]
    fn instcombine_folds_vec_insert_zero_extract_bitcast_only_when_upper64_zero() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Positive 1: `v = VecInsertLane(ConstZero: V128_I8, b, 0)` has provably zero upper 64 bits.
        let fid_pos_insert = mb.declare_function(
            "pos_vec_insert_lo_byte",
            vec![TypeId::I8],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_pos_insert);
            let b = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let z8 = fb.const_zero(TypeId::V128_I8);
            let v = fb.vec_insert_lane(z8, 0, b);
            let bc = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(bc, 0);
            let z64 = fb.const_zero(TypeId::V128_I64);
            let out = fb.vec_insert_lane(z64, 0, lo);
            fb.ret(&[out]);
            fb.finish();
        }

        // Positive 2: `ConstVec` with bytes 8..16 all zero.
        let mut cvec_zero_hi = [0u8; 16];
        cvec_zero_hi[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let fid_pos_const = mb.declare_function(
            "pos_const_vec_zero_hi",
            vec![],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_pos_const);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.const_vec(TypeId::V128_I8, &cvec_zero_hi);
            let bc = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(bc, 0);
            let z64 = fb.const_zero(TypeId::V128_I64);
            let out = fb.vec_insert_lane(z64, 0, lo);
            fb.ret(&[out]);
            fb.finish();
        }

        // Negative 1: parameter vector has unknown upper 64 bits -> MUST NOT fold.
        let fid_neg_param = mb.declare_function(
            "neg_param_vec",
            vec![TypeId::V128_I8],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_neg_param);
            let v = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let bc = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(bc, 0);
            let z64 = fb.const_zero(TypeId::V128_I64);
            let out = fb.vec_insert_lane(z64, 0, lo);
            fb.ret(&[out]);
            fb.finish();
        }

        // Negative 2: `ConstVec` with nonzero byte in upper 64 bits -> MUST NOT fold.
        let mut cvec_nonzero_hi = cvec_zero_hi;
        cvec_nonzero_hi[11] = 0x7f;
        let fid_neg_const = mb.declare_function(
            "neg_const_vec_nonzero_hi",
            vec![],
            vec![TypeId::V128_I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid_neg_const);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.const_vec(TypeId::V128_I8, &cvec_nonzero_hi);
            let bc = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(bc, 0);
            let z64 = fb.const_zero(TypeId::V128_I64);
            let out = fb.vec_insert_lane(z64, 0, lo);
            fb.ret(&[out]);
            fb.finish();
        }

        let before = mb.finish();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        let count_op = |fid, op: Opcode| {
            let f = after.defined_func(fid).unwrap();
            f.block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == op)
                .count()
        };
        assert_eq!(
            count_op(fid_pos_insert, Opcode::VecExtractLane),
            0,
            "zero-upper-64 inserted vector must drop VecExtractLane"
        );
        assert_eq!(
            count_op(fid_pos_insert, Opcode::VecInsertLane),
            1,
            "outer VecInsertLane must fold away, keeping only the inner byte insert"
        );
        assert_eq!(
            count_op(fid_pos_const, Opcode::VecExtractLane),
            0,
            "zero-upper-64 ConstVec must drop VecExtractLane"
        );
        assert_eq!(
            count_op(fid_pos_const, Opcode::VecInsertLane),
            0,
            "zero-upper-64 ConstVec must drop outer VecInsertLane"
        );
        assert_eq!(
            count_op(fid_neg_param, Opcode::VecExtractLane),
            1,
            "unknown-upper-64 param vector must NOT fold"
        );
        assert_eq!(
            count_op(fid_neg_param, Opcode::VecInsertLane),
            1,
            "unknown-upper-64 param vector must keep outer VecInsertLane"
        );
        assert_eq!(
            count_op(fid_neg_const, Opcode::VecExtractLane),
            1,
            "nonzero-upper-64 ConstVec must NOT fold"
        );
        assert_eq!(
            count_op(fid_neg_const, Opcode::VecInsertLane),
            1,
            "nonzero-upper-64 ConstVec must keep outer VecInsertLane"
        );

        let mut param_bytes = [0u8; 64];
        param_bytes[..16].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        let param_vec = InterpValue::Vec {
            bytes: param_bytes,
            width: wz_ir::VecWidth::V128,
            lane: wz_ir::LaneType::I8,
        };
        for (fid, args) in [
            (fid_pos_insert, vec![InterpValue::Int { bits: 0x5a, width: 8 }]),
            (fid_pos_const, vec![]),
            (fid_neg_param, vec![param_vec]),
            (fid_neg_const, vec![]),
        ] {
            let mut ib = wz_ir::Interpreter::new(&before, InterpConfig::default());
            let mut ia = wz_ir::Interpreter::new(&after, InterpConfig::default());
            assert_eq!(
                ib.run(fid, &args).unwrap().status,
                ia.run(fid, &args).unwrap().status
            );
        }
    }
}
