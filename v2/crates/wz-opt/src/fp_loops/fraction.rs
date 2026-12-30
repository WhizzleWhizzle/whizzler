//! Strict binary64 division by a large integer one unit off a power of two.
//! An integer conversion bounds the numerator so that neither scaling nor
//! rounding can overflow or underflow. No fast-math assumptions are used.
use super::*;
use wz_ir::ConstData;
const F: TypeId = TypeId::F64;

// Let h = 2^-k, d = 2^k + s, s = ±1. We can represent both h and
// l = -s h² + h³ exactly. Multiplying (h+l) by d gives 1+s h³.
// The separate product x*h is exact. One FMA adds x*l with no intermediate
// rounding, so before the final rounding the relative error is exactly h³.
//
// Why this rounds to x/d: for a nonzero quotient in binade [2^e, 2^(e+1))
// the binary64 numerator is an integer multiple of 2^(e-53). Midpoints
// are odd multiples of 2^(e-53) in that binade. The odd divisor cannot
// give an exact midpoint (it would require >=54 significand bits in x).
// Therefore the quotient lies at least 2^(e-53)/d from any such midpoint.
// Since 2^(e+1-3k) < 2^(e-53)/d for k >= 28, the error cannot cross one.
// The nearest midpoint below the binade is farther still. Zero stays +0.
fn parts(d: f64) -> Option<(f64, f64)> {
    let n = d as u64;
    if !(2..=(1u64 << 52) + 1).contains(&n) || d != n as f64 {
        return None;
    }
    let (power, sign) = if (n + 1).is_power_of_two() {
        (n + 1, -1.)
    } else if (n - 1).is_power_of_two() {
        (n - 1, 1.)
    } else {
        return None;
    };
    if !(28..=52).contains(&power.trailing_zeros()) {
        return None;
    }
    let h = 1. / power as f64;
    Some((h, h * h * (h - sign)))
}

pub(super) fn factor(f: &mut Function, pos: InstId, x: f64) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, F, ValueFlags::CONST);
    let idx = f.aux_consts.len() as u32;
    f.aux_consts.push(ConstData::Float(x.to_bits() as u128));
    f.insert_inst_before(
        pos,
        Inst {
            op: Opcode::ConstFloat,
            flags: InstFlags::NONE,
            result,
            ops_start: idx,
            ops_len: 0,
            aux: 0,
        },
    );
    result
}
fn vec_factor(f: &mut Function, pos: InstId, x: f64) -> ValueId {
    let result = f.alloc_value(f.insts.len() as u32, TypeId::V128_F64, ValueFlags::CONST);
    let idx = f.aux_consts.len() as u32;
    let mut bytes = [0u8; 64];
    let lane = x.to_bits().to_le_bytes();
    bytes[0..8].copy_from_slice(&lane);
    bytes[8..16].copy_from_slice(&lane);
    f.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    f.insert_inst_before(
        pos,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result,
            ops_start: idx,
            ops_len: 0,
            aux: 0,
        },
    );
    result
}

fn is_int_to_f64(f: &Function, x: ValueId) -> bool {
    let Some(cast) = def(f, x) else {
        return false;
    };
    if !matches!(cast.op, Opcode::SIToFP | Opcode::UIToFP) {
        return false;
    }
    let &[source] = f.inst_raw_operands(&cast) else {
        return false;
    };
    matches!(
        f.value_type(ValueId::new(source)),
        Some(TypeId::I32 | TypeId::I64)
    )
}

fn is_int_to_f64_vec(f: &Function, v: ValueId, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(inst) = def(f, v) else {
        return false;
    };
    let ops = f.inst_raw_operands(&inst);
    match inst.op {
        Opcode::VecSplat => ops.first().is_some_and(|&s| is_int_to_f64(f, ValueId::new(s))),
        Opcode::VecInsertLane if ops.len() >= 2 => {
            is_int_to_f64(f, ValueId::new(ops[1]))
                && is_int_to_f64_vec(f, ValueId::new(ops[0]), depth - 1)
        }
        Opcode::VecShuffle if ops.len() >= 2 => {
            is_int_to_f64_vec(f, ValueId::new(ops[0]), depth - 1)
                && is_int_to_f64_vec(f, ValueId::new(ops[1]), depth - 1)
        }
        _ => false,
    }
}

fn operands(f: &Function, i: Inst) -> Option<(TypeId, ValueId, f64, f64)> {
    if i.op != Opcode::FDiv || i.flags != InstFlags::NONE {
        return None;
    }
    let ty = f.value_type(i.result)?;
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    let x = ValueId::new(a);
    let divisor = def(f, ValueId::new(b))?;
    match ty {
        F => {
            if divisor.op != Opcode::ConstFloat {
                return None;
            }
            let ConstData::Float(bits) = f.aux_consts.get(divisor.ops_start as usize)? else {
                return None;
            };
            let (h, l) = parts(f64::from_bits(*bits as u64))?;
            is_int_to_f64(f, x).then_some((F, x, h, l))
        }
        TypeId::V128_F64 => {
            let d = match divisor.op {
                Opcode::ConstVec => {
                    let ConstData::Vec { bytes, len } =
                        f.aux_consts.get(divisor.ops_start as usize)?
                    else {
                        return None;
                    };
                    if *len != 16 {
                        return None;
                    }
                    let lo = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                    let hi = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                    if lo != hi {
                        return None;
                    }
                    f64::from_bits(lo)
                }
                Opcode::VecSplat => {
                    let &s = f.inst_raw_operands(&divisor).first()?;
                    let c = def(f, ValueId::new(s))?;
                    if c.op != Opcode::ConstFloat {
                        return None;
                    }
                    let ConstData::Float(bits) = f.aux_consts.get(c.ops_start as usize)? else {
                        return None;
                    };
                    f64::from_bits(*bits as u64)
                }
                _ => return None,
            };
            let (h, l) = parts(d)?;
            is_int_to_f64_vec(f, x, 3).then_some((TypeId::V128_F64, x, h, l))
        }
        _ => None,
    }
}

pub(super) fn has_candidate(f: &Function) -> bool {
    f.insts.iter().enumerate().any(|(n, &i)| {
        i.op == Opcode::FDiv && f.inst_links[n].block.is_valid() && operands(f, i).is_some()
    })
}

pub(super) fn run(f: &mut Function) -> bool {
    let mut changed = false;
    let entry_pos = f.blocks.first().map(|b| b.last_inst).filter(|i| i.is_valid());
    let mut hoisted: FxHashMap<(TypeId, u64), ValueId> = FxHashMap::default();
    for n in 0..f.insts.len() {
        let i = f.insts[n];
        if i.op != Opcode::FDiv || !f.inst_links[n].block.is_valid() {
            continue;
        }
        let Some((ty, x, h, l)) = operands(f, i) else {
            continue;
        };
        let id = InstId::new(n as u32);
        let cur_bb = f.inst_links[n].block;
        let const_pos = if cur_bb != BlockId::new(0) {
            entry_pos.unwrap_or(id)
        } else {
            id
        };
        let make = |f: &mut Function, pos: InstId, val: f64| {
            if ty == TypeId::V128_F64 {
                vec_factor(f, pos, val)
            } else {
                factor(f, pos, val)
            }
        };
        let h = if const_pos != id {
            *hoisted
                .entry((ty, h.to_bits()))
                .or_insert_with(|| make(f, const_pos, h))
        } else {
            make(f, id, h)
        };
        let l = if const_pos != id {
            *hoisted
                .entry((ty, l.to_bits()))
                .or_insert_with(|| make(f, const_pos, l))
        } else {
            make(f, id, l)
        };
        let prod = before(f, id, Opcode::FMul, ty, &[x.raw(), h.raw()], 0);
        let (ops_start, ops_len) = f.push_operands(&[x.raw(), l.raw(), prod.raw()]);
        f.insts[n] = Inst {
            op: Opcode::Fma,
            ops_start,
            ops_len,
            aux: 0,
            ..i
        };
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn agrees_with_hardware_division_at_integer_boundaries() {
        let mut bits = 17u64;
        for k in 28..=52 {
            for sign in [-1., 1.] {
                let d = (1u64 << k) as f64 + sign;
                let (hi, lo) = parts(d).unwrap();
                let check = |n: u64| {
                    for x in [n as f64, n as i64 as f64] {
                        assert_eq!(
                            x.mul_add(lo, x * hi).to_bits(),
                            (x / d).to_bits(),
                            "{x}/{d}"
                        );
                    }
                };
                for j in 0..64 {
                    for delta in -4..=4 {
                        check((1u64 << j).wrapping_add_signed(delta));
                        check((d as u64).wrapping_shl(j).wrapping_add_signed(delta));
                    }
                }
                for _ in 0..2048 {
                    bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
                    check(bits);
                }
            }
        }
        for d in [
            0.,
            1.,
            -1.,
            3.,
            (1u64 << 27) as f64 - 1.,
            (1u64 << 31) as f64 + 0.5,
            (1u64 << 31) as f64 + 3.,
            (1u64 << 53) as f64 - 1.,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(parts(d).is_none());
        }
    }
    #[test]
    fn arbitrary_floats_are_ineligible() {
        use wz_ir::{CallingConv, ModuleBuilder, verify_module};
        let mut b =
            ModuleBuilder::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = b.declare_function("scale", vec![TypeId::I64, F], vec![F], CallingConv::Rust);
        let mut fun = b.build_function(fid);
        let bb = fun.create_block();
        fun.switch_to_block(bb);
        let a = fun.cast(Opcode::SIToFP, fun.param(0), F);
        let d = fun.const_f64(2147483647.);
        let p = fun.binop(Opcode::FDiv, InstFlags::NONE, a, d);
        let q = fun.binop(Opcode::FDiv, InstFlags::NONE, fun.param(1), d);
        let sum = fun.binop(Opcode::FAdd, InstFlags::NONE, p, q);
        fun.ret(&[sum]);
        fun.finish();
        let module = b.finish();
        let mut actual = module.clone();
        let f = actual.defined_func_mut(fid).unwrap();
        assert!(run(f));
        assert_eq!(def(f, p).unwrap().op, Opcode::Fma);
        assert_eq!(def(f, q).unwrap().op, Opcode::FDiv);
        assert!(!run(f));
        verify_module(&actual).unwrap();
        for n in [i64::MIN, -1, 0, 3, 4294967295, i64::MAX] {
            crate::fuzz::diff_check_module(
                &module,
                &actual,
                fid,
                &[
                    wz_ir::InterpValue::i64(n),
                    wz_ir::InterpValue::f64(f64::MIN_POSITIVE),
                ],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn vector_v128_f64_int_pair_rewrites_to_fma() {
        use wz_ir::{CallingConv, ModuleBuilder, verify_module};
        let mut b =
            ModuleBuilder::new(wz_target::TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
        let fid = b.declare_function(
            "vscale",
            vec![TypeId::I64, TypeId::I64],
            vec![F],
            CallingConv::Rust,
        );
        let mut fun = b.build_function(fid);
        let bb = fun.create_block();
        fun.switch_to_block(bb);
        let a = fun.cast(Opcode::SIToFP, fun.param(0), F);
        let c = fun.cast(Opcode::SIToFP, fun.param(1), F);
        let v0 = fun.vec_splat(a, TypeId::V128_F64);
        let v = fun.vec_insert_lane(v0, 1, c);
        let d = fun.const_f64(2147483647.);
        let vd = fun.vec_splat(d, TypeId::V128_F64);
        let q = fun.binop(Opcode::FDiv, InstFlags::NONE, v, vd);
        let q0 = fun.vec_extract_lane(q, 0);
        let q1 = fun.vec_extract_lane(q, 1);
        let sum = fun.binop(Opcode::FAdd, InstFlags::NONE, q0, q1);
        fun.ret(&[sum]);
        fun.finish();
        let module = b.finish();
        let mut actual = module.clone();
        let f = actual.defined_func_mut(fid).unwrap();
        assert!(has_candidate(f));
        assert!(run(f));
        assert_eq!(def(f, q).unwrap().op, Opcode::Fma);
        verify_module(&actual).unwrap();
        for (x, y) in [(0, 1), (-1, 2147483647), (i64::MAX, i64::MIN)] {
            crate::fuzz::diff_check_module(
                &module,
                &actual,
                fid,
                &[wz_ir::InterpValue::i64(x), wz_ir::InterpValue::i64(y)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
