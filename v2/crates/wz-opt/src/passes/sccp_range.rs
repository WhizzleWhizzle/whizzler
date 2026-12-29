//! Unsigned integer range transfer functions for [`super::SccpPass`].

use wz_ir::{Function, Opcode, ValueFlags, ValueId};

use super::Lattice;
use crate::passes::util::{const_int_of, mask_bits};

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
}
