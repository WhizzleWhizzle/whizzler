//! Unsigned integer range transfer functions for [`super::SccpPass`].

use wz_ir::{BlockId, Function, ICmpPred, Opcode, ValueFlags, ValueId};

use super::Lattice;
use crate::passes::util::{const_int_of, mask_bits};

/// Refines an integer lattice value `lat` for `val` inside block `bb` using dominating
/// single-predecessor conditional branches (`ICmp(Ult/Ule/Ugt/Uge, val, C)` and range checks
/// `ICmp(Ult/Ule, Sub(val, C1), C2)`). Preserves monotonicity on all executable paths.
pub(super) fn refine_val_at_block(
    func: &Function,
    bb: BlockId,
    val: ValueId,
    lat: Lattice,
    w: u8,
) -> Lattice {
    if w == 0 || matches!(lat, Lattice::Top | Lattice::Const(..)) {
        return lat;
    }
    let max_v = mask_bits(u128::MAX, w);
    let (mut lo, mut hi) = match lat {
        Lattice::Range(l, h, rw) if rw == w => (l, h),
        Lattice::Overdefined => (0, max_v),
        _ => return lat,
    };
    let mut cur = bb;
    let mut refined = false;
    for _ in 0..4 {
        let preds = func.block_preds(cur);
        if preds.len() != 1 {
            break;
        }
        let pred = preds[0];
        if pred == cur {
            break;
        }
        let last = func.blocks[pred.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            if term.op == Opcode::Branch {
                let tops = func.inst_raw_operands(&term);
                if tops.len() >= 3 {
                    let t_bb = BlockId::new(tops[1]);
                    let f_bb = BlockId::new(tops[2]);
                    if t_bb != f_bb
                        && (cur == t_bb || cur == f_bb)
                        && let Some((r_lo, r_hi)) = extract_branch_unsigned_bound(
                            func,
                            ValueId::new(tops[0]),
                            cur == t_bb,
                            val,
                            w,
                            max_v,
                        )
                    {
                        let nlo = lo.max(r_lo);
                        let nhi = hi.min(r_hi);
                        if nlo <= nhi && (nlo > lo || nhi < hi) {
                            lo = nlo;
                            hi = nhi;
                            refined = true;
                        }
                    }
                }
            }
        }
        cur = pred;
    }
    if refined {
        Lattice::from_range(lo, hi, w)
    } else {
        lat
    }
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
    }
}

fn swap_icmp_pred(pred: ICmpPred) -> ICmpPred {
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
}

fn extract_branch_unsigned_bound(
    func: &Function,
    mut cond: ValueId,
    mut want_true: bool,
    target: ValueId,
    w: u8,
    max_v: u128,
) -> Option<(u128, u128)> {
    for _ in 0..4 {
        let meta = func.value_meta(cond)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ci = func.insts.get(meta.def as usize)?;
        if ci.op == Opcode::Not {
            let cops = func.inst_raw_operands(ci);
            if cops.len() == 1 {
                cond = ValueId::new(cops[0]);
                want_true = !want_true;
                continue;
            }
        }
        if ci.op != Opcode::ICmp {
            return None;
        }
        let cops = func.inst_raw_operands(ci);
        if cops.len() < 2 {
            return None;
        }
        let mut pred = ICmpPred::from_u16(ci.aux)?;
        if !want_true {
            pred = invert_icmp_pred(pred);
        }
        let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (expr, c, pred) = if let Some((cv, cw)) = const_int_of(func, b) {
            if cw != w {
                return None;
            }
            (a, mask_bits(cv, w), pred)
        } else if let Some((cv, cw)) = const_int_of(func, a) {
            if cw != w {
                return None;
            }
            (b, mask_bits(cv, w), swap_icmp_pred(pred))
        } else {
            return None;
        };

        if expr == target {
            return match pred {
                ICmpPred::Eq => Some((c, c)),
                ICmpPred::Ult if c > 0 => Some((0, c - 1)),
                ICmpPred::Ule => Some((0, c)),
                ICmpPred::Ugt if c < max_v => Some((c + 1, max_v)),
                ICmpPred::Uge => Some((c, max_v)),
                _ => None,
            };
        }

        // Offset range check: `Sub(target, lo_c) <=u span` (or `<u span`) when `lo_c + span <= max_v`
        // (Rust `matches!(x, 26..=35)` -> `(x.wrapping_sub(26)) <= 9`).
        let span = match pred {
            ICmpPred::Ule => c,
            ICmpPred::Ult if c > 0 => c - 1,
            _ => return None,
        };
        let em = func.value_meta(expr)?;
        if em.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ei = func.insts.get(em.def as usize)?;
        let eops = func.inst_raw_operands(ei);
        if ei.op == Opcode::Sub
            && eops.len() >= 2
            && ValueId::new(eops[0]) == target
            && let Some((lo_c, lw)) = const_int_of(func, ValueId::new(eops[1]))
            && lw == w
        {
            let lo_c = mask_bits(lo_c, w);
            if let Some(hi_c) = lo_c.checked_add(span)
                && hi_c <= max_v
            {
                return Some((lo_c, hi_c));
            }
        } else if ei.op == Opcode::Add
            && eops.len() >= 2
            && ValueId::new(eops[0]) == target
            && let Some((neg_c, lw)) = const_int_of(func, ValueId::new(eops[1]))
            && lw == w
        {
            let lo_c = mask_bits(0u128.wrapping_sub(neg_c), w);
            if let Some(hi_c) = lo_c.checked_add(span)
                && hi_c <= max_v
            {
                return Some((lo_c, hi_c));
            }
        }
        return None;
    }
    None
}

/// Evaluates unsigned integer ranges for binary ops when at least one operand is
/// non-constant (neither operand is `Top`, and not both `Const`).
pub(super) fn eval_int_binop_range(
    op: Opcode,
    la: Lattice,
    lb: Lattice,
    w: u8,
    max_v: u128,
) -> Lattice {
    if let (Some((a_lo, a_hi, _)), Some((b_lo, b_hi, _))) = (la.bounds(), lb.bounds()) {
        match op {
            Opcode::Add => {
                if let Some(hi) = a_hi.checked_add(b_hi)
                    && hi <= max_v
                {
                    return Lattice::from_range(a_lo + b_lo, hi, w);
                }
            }
            Opcode::Sub => {
                if a_lo >= b_hi {
                    return Lattice::from_range(a_lo - b_hi, a_hi - b_lo, w);
                }
            }
            Opcode::Mul => {
                if let Some(hi) = a_hi.checked_mul(b_hi)
                    && hi <= max_v
                {
                    return Lattice::from_range(a_lo * b_lo, hi, w);
                }
            }
            Opcode::And => {
                return Lattice::from_range(0, a_hi.min(b_hi), w);
            }
            Opcode::LShr if b_hi < u128::from(w) => {
                return Lattice::from_range(a_lo >> (b_hi as u32), a_hi >> (b_lo as u32), w);
            }
            Opcode::UDiv if b_lo >= 1 => {
                return Lattice::from_range(a_lo / b_hi, a_hi / b_lo, w);
            }
            Opcode::URem if b_lo >= 1 => {
                return Lattice::from_range(0, a_hi.min(b_hi - 1), w);
            }
            _ => {}
        }
    }

    // One-sided upper bounds that hold even when the other operand is `Overdefined`.
    match op {
        Opcode::And => {
            if let Some((_, b_hi, _)) = lb.bounds() {
                return Lattice::from_range(0, b_hi, w);
            }
            if let Some((_, a_hi, _)) = la.bounds() {
                return Lattice::from_range(0, a_hi, w);
            }
        }
        Opcode::UDiv => {
            if let Some((b_lo, _, _)) = lb.bounds()
                && b_lo >= 1
            {
                return Lattice::from_range(0, max_v / b_lo, w);
            }
        }
        Opcode::URem => {
            if let Some((b_lo, b_hi, _)) = lb.bounds()
                && b_lo >= 1
            {
                return Lattice::from_range(0, b_hi - 1, w);
            }
        }
        Opcode::LShr => {
            if let Some((b_lo, b_hi, _)) = lb.bounds()
                && b_hi < u128::from(w)
            {
                return Lattice::from_range(0, max_v >> (b_lo as u32), w);
            }
        }
        _ => {}
    }

    Lattice::Overdefined
}

/// Recognizes InstCombine's fused div-rem expansion `sub(x, mul(udiv(x, c), c))`
/// for a non-zero constant `c` of width `w`. For every unsigned `w`-bit `x` and
/// `c >= 1`, `floor(x / c) * c <= x` without overflow, so the difference equals
/// `x % c` and lies in `[0, min(x_hi, c - 1)]`.
pub(super) fn eval_fused_urem_sub(
    func: &Function,
    x: ValueId,
    y: ValueId,
    la: Lattice,
    w: u8,
) -> Lattice {
    if w == 0 || func.value_type(x).and_then(|t| t.int_bits()) != Some(w) {
        return Lattice::Overdefined;
    }
    let Some(ym) = func.value_meta(y) else {
        return Lattice::Overdefined;
    };
    if ym.flags.contains(ValueFlags::IS_PARAM) || (ym.def as usize) >= func.insts.len() {
        return Lattice::Overdefined;
    }
    let y_inst = func.insts[ym.def as usize];
    if y_inst.op != Opcode::Mul || func.value_type(y).and_then(|t| t.int_bits()) != Some(w) {
        return Lattice::Overdefined;
    }
    let y_ops = func.inst_raw_operands(&y_inst);
    if y_ops.len() < 2 {
        return Lattice::Overdefined;
    }
    let a = ValueId::new(y_ops[0]);
    let b = ValueId::new(y_ops[1]);
    let (q, c) = if let Some((cv, _)) = const_int_of(func, b) {
        (a, cv)
    } else if let Some((cv, _)) = const_int_of(func, a) {
        (b, cv)
    } else {
        return Lattice::Overdefined;
    };
    let c = mask_bits(c, w);
    if c == 0 {
        return Lattice::Overdefined;
    }
    let Some(qm) = func.value_meta(q) else {
        return Lattice::Overdefined;
    };
    if qm.flags.contains(ValueFlags::IS_PARAM) || (qm.def as usize) >= func.insts.len() {
        return Lattice::Overdefined;
    }
    let q_inst = func.insts[qm.def as usize];
    if q_inst.op != Opcode::UDiv || func.value_type(q).and_then(|t| t.int_bits()) != Some(w) {
        return Lattice::Overdefined;
    }
    let q_ops = func.inst_raw_operands(&q_inst);
    if q_ops.len() < 2 || ValueId::new(q_ops[0]) != x {
        return Lattice::Overdefined;
    }
    let Some((c2, _)) = const_int_of(func, ValueId::new(q_ops[1])) else {
        return Lattice::Overdefined;
    };
    if mask_bits(c2, w) != c {
        return Lattice::Overdefined;
    }
    let hi = match la.bounds() {
        Some((_, a_hi, _)) => a_hi.min(c - 1),
        None => c - 1,
    };
    Lattice::from_range(0, hi, w)
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::SccpPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn folds_ascii_digit_utf8_checks_for_udiv_and_fused_urem() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "two_digits_ascii_check",
            vec![TypeId::I8],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let x = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c10 = b.const_int(TypeId::I8, 10);
            let c48 = b.const_int(TypeId::I8, 48);
            let c128 = b.const_int(TypeId::I32, 128);
            let q = b.binop(Opcode::UDiv, InstFlags::NONE, x, c10);
            let d0 = b.binop(Opcode::Add, InstFlags::NONE, q, c48);
            let d0_32 = b.cast(Opcode::ZExt, d0, TypeId::I32);
            let ok0 = b.icmp(ICmpPred::Ult, d0_32, c128);

            let q10 = b.binop(Opcode::Mul, InstFlags::NONE, q, c10);
            let rem = b.binop(Opcode::Sub, InstFlags::NONE, x, q10);
            let d1 = b.binop(Opcode::Add, InstFlags::NONE, rem, c48);
            let d1_32 = b.cast(Opcode::ZExt, d1, TypeId::I32);
            let ok1 = b.icmp(ICmpPred::Ult, d1_32, c128);

            let both = b.binop(Opcode::And, InstFlags::NONE, ok0, ok1);
            b.ret(&[both]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SccpPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let ret_inst = f.insts[f.blocks[0].last_inst.index()];
        assert_eq!(ret_inst.op, Opcode::Return);
        let rv = wz_ir::ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        assert_eq!(
            crate::passes::util::const_int_of(f, rv),
            Some((1, 1)),
            "both (x/10)+48 < 128 and (x-(x/10)*10)+48 < 128 must fold to true"
        );
    }

    #[test]
    fn folds_urem_and_lshr_one_sided_bounds() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "urem_and_lshr",
            vec![TypeId::I32],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let x = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c10 = b.const_int(TypeId::I32, 10);
            let c24 = b.const_int(TypeId::I32, 24);
            let c256 = b.const_int(TypeId::I32, 256);
            let r = b.binop(Opcode::URem, InstFlags::NONE, x, c10);
            let hi = b.binop(Opcode::LShr, InstFlags::NONE, x, c24);
            let ok0 = b.icmp(ICmpPred::Ult, r, c10);
            let ok1 = b.icmp(ICmpPred::Ult, hi, c256);
            let both = b.binop(Opcode::And, InstFlags::NONE, ok0, ok1);
            b.ret(&[both]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SccpPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let ret_inst = f.insts[f.blocks[0].last_inst.index()];
        let rv = wz_ir::ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        assert_eq!(crate::passes::util::const_int_of(f, rv), Some((1, 1)));
    }

    #[test]
    fn refines_punycode_digit_branch_ranges_to_fold_ascii_utf8_check() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "punycode_digit_is_ascii",
            vec![TypeId::I32],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let d = b.param(0);
            let bb0 = b.create_block();
            let bb_alpha = b.create_block();
            let bb_chk2 = b.create_block();
            let bb_digit = b.create_block();
            let bb_unreach = b.create_block();
            let bb_merge = b.create_block();

            b.switch_to_block(bb0);
            let c25 = b.const_int(TypeId::I32, 25);
            let c26 = b.const_int(TypeId::I32, 26);
            let c9 = b.const_int(TypeId::I32, 9);
            let c97 = b.const_int(TypeId::I8, 97);
            let c22 = b.const_int(TypeId::I8, 22);
            let c128 = b.const_int(TypeId::I32, 128);
            let is_alpha = b.icmp(ICmpPred::Ule, d, c25);
            b.branch(is_alpha, bb_alpha, bb_chk2);

            b.switch_to_block(bb_alpha);
            let d8_a = b.cast(Opcode::Trunc, d, TypeId::I8);
            let ch8_a = b.binop(Opcode::Add, InstFlags::NONE, d8_a, c97);
            let ch_a = b.cast(Opcode::ZExt, ch8_a, TypeId::I32);
            b.jump(bb_merge);

            b.switch_to_block(bb_chk2);
            let d_sub = b.binop(Opcode::Sub, InstFlags::NONE, d, c26);
            let is_digit = b.icmp(ICmpPred::Ule, d_sub, c9);
            b.branch(is_digit, bb_digit, bb_unreach);

            b.switch_to_block(bb_digit);
            let d8_d = b.cast(Opcode::Trunc, d, TypeId::I8);
            let ch8_d = b.binop(Opcode::Add, InstFlags::NONE, d8_d, c22);
            let ch_d = b.cast(Opcode::ZExt, ch8_d, TypeId::I32);
            b.jump(bb_merge);

            b.switch_to_block(bb_unreach);
            b.unreachable();

            b.switch_to_block(bb_merge);
            let (_, ch) = b.phi(TypeId::I32, &[(bb_alpha, ch_a), (bb_digit, ch_d)]);
            let is_ascii = b.icmp(ICmpPred::Ult, ch, c128);
            b.ret(&[is_ascii]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SccpPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let ret_bb = f
            .blocks
            .iter()
            .enumerate()
            .find_map(|(i, blk)| {
                (blk.last_inst.is_valid()
                    && f.insts[blk.last_inst.index()].op == Opcode::Return)
                    .then_some(wz_ir::BlockId::from_usize(i))
            })
            .unwrap();
        let ret_inst = f.insts[f.blocks[ret_bb.index()].last_inst.index()];
        let rv = wz_ir::ValueId::new(f.inst_raw_operands(&ret_inst)[0]);
        assert_eq!(
            crate::passes::util::const_int_of(f, rv),
            Some((1, 1)),
            "punycode digit char < 128 check must fold to constant true"
        );
    }
}
