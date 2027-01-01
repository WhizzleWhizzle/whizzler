//! Integer multiplication by constants, including chains exposed by loop unrolling.

use super::{
    Action, Function, Inst, InstFlags, LazyUsers, Opcode, TypeId, ValueId, const_int_of,
    count_live_uses_with_users, defining_inst, mask_bits,
};

fn bswap_const(c: u128, bits: u8) -> Option<u128> {
    match bits {
        16 => Some(u128::from((c as u16).swap_bytes())),
        32 => Some(u128::from((c as u32).swap_bytes())),
        64 => Some(u128::from((c as u64).swap_bytes())),
        _ => None,
    }
}

/// Folds byte-swap identities: `Bswap(const)`, `Bswap(Bswap(x)) -> x`, and
/// `Bswap(And|Or|Xor(Bswap(x), C)) -> And|Or|Xor(x, bswap(C))`.
pub(super) fn fold_bswap(f: &Function, inst: &Inst, ty: TypeId) -> Option<Action> {
    let bits = ty.int_bits()?;
    if !matches!(bits, 16 | 32 | 64) {
        return None;
    }
    let &raw = f.inst_raw_operands(inst).first()?;
    let src = ValueId::new(raw);
    if let Some((c, _)) = const_int_of(f, src) {
        return Some(Action::ReplaceWithConst(ty, bswap_const(c, bits)?));
    }
    let prev = defining_inst(f, src)?;
    match prev.op {
        Opcode::Bswap => {
            let &inner = f.inst_raw_operands(&prev).first()?;
            (f.value_type(ValueId::new(inner)) == Some(ty))
                .then_some(Action::ReplaceWithValue(ValueId::new(inner)))
        }
        op @ (Opcode::And | Opcode::Or | Opcode::Xor) => {
            let &[a, b] = f.inst_raw_operands(&prev) else {
                return None;
            };
            let (a, b) = (ValueId::new(a), ValueId::new(b));
            let (non_const, c) = if let Some((c, _)) = const_int_of(f, b) {
                (a, c)
            } else if let Some((c, _)) = const_int_of(f, a) {
                (b, c)
            } else {
                return None;
            };
            let inner_inst = defining_inst(f, non_const)?;
            if inner_inst.op != Opcode::Bswap {
                return None;
            }
            let &x_raw = f.inst_raw_operands(&inner_inst).first()?;
            let x = ValueId::new(x_raw);
            if f.value_type(x) != Some(ty) {
                return None;
            }
            Some(Action::RewriteBinary {
                op,
                flags: InstFlags::NONE,
                lhs: x,
                rhs_const: bswap_const(c, bits)?,
                ty,
            })
        }
        _ => None,
    }
}

fn operands(f: &Function, inst: &Inst) -> Option<(ValueId, u128)> {
    let &[a, b] = f.inst_raw_operands(inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    if let Some((c, _)) = const_int_of(f, b) {
        Some((a, c))
    } else {
        Some((b, const_int_of(f, a)?.0))
    }
}

pub(super) fn fold(
    f: &Function,
    inst: &Inst,
    ty: TypeId,
    users: &mut LazyUsers,
    seen: &mut Vec<u32>,
    stamp: &mut u32,
) -> Option<Action> {
    let bits = ty.int_bits()?;
    let (mut x, mut c) = operands(f, inst)?;
    if inst.flags == InstFlags::NONE {
        if let Some((v, _)) = const_int_of(f, x) {
            return Some(Action::ReplaceWithConst(
                ty,
                mask_bits(v.wrapping_mul(c), bits),
            ));
        }
        // Reassociate only modular products. With no-wrap flags, changing the
        // intermediate product can change which inputs produce poison.
        if c > 1
            && let Some(prev) = defining_inst(f, x)
            && prev.flags == InstFlags::NONE
            && count_live_uses_with_users(f, users.get_or_build(f), seen, stamp, x) == 1
        {
            let combined = match prev.op {
                Opcode::Mul => operands(f, &prev)
                    .map(|(base, factor)| (base, mask_bits(factor.wrapping_mul(c), bits))),
                Opcode::Shl => {
                    let ops = f.inst_raw_operands(&prev);
                    if ops.len() >= 2
                        && let Some((shift, _)) = const_int_of(f, ValueId::new(ops[1]))
                        && shift < u128::from(bits)
                    {
                        Some((ValueId::new(ops[0]), mask_bits(c.wrapping_shl(shift as u32), bits)))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((base, new_c)) = combined {
                c = new_c;
                x = base;
                if c > 1 && !c.is_power_of_two() {
                    return Some(Action::RewriteBinary {
                        op: Opcode::Mul,
                        flags: InstFlags::NONE,
                        lhs: x,
                        rhs_const: c,
                        ty,
                    });
                }
            }
        }
    }
    match c {
        0 => Some(Action::ReplaceWithConst(ty, 0)),
        // In signed i1, 1 means -1, and (-1) * (-1) overflows.
        1 if bits == 1 && inst.flags.contains(InstFlags::NSW) => None,
        1 => Some(Action::ReplaceWithValue(x)),
        _ if c.is_power_of_two() && c.trailing_zeros() < u32::from(bits) => {
            let shift = c.trailing_zeros();
            // Signed multiplication by INT_MIN is defined only for 0 and 1,
            // exactly the domain of shl.nuw by bits - 1, even with both flags.
            let flags = if inst.flags.contains(InstFlags::NSW) && shift + 1 == u32::from(bits) {
                InstFlags::NUW
            } else {
                inst.flags
            };
            Some(Action::RewriteBinary {
                op: Opcode::Shl,
                flags,
                lhs: x,
                rhs_const: u128::from(shift),
                ty,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OptLevel, OptPipelineConfig, diff_check_pass, passes::InstCombinePass};
    use wz_ir::{BlockId, CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec};

    #[test]
    fn power_of_two_products_preserve_no_wrap_domains() {
        let t = TypeId::I8;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let nuw = InstFlags::NUW;
        let nsw = InstFlags::NSW;
        let both = nuw.union(nsw);
        for (flags, factor, expected) in [
            (nuw, 2, nuw),
            (nsw, 2, nsw),
            (both, 2, both),
            (nsw, 128, nuw),
            (both, 128, nuw),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("product", vec![t], vec![t], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let x = f.param(0);
            let c = f.const_int(t, factor);
            let val = f.binop(Opcode::Mul, flags, x, c);
            f.ret(&[val]);
            f.finish();
            let m = diff_check_pass(
                &mb.finish(),
                &InstCombinePass,
                id,
                &[InterpValue::int(if factor == 128 { 1 } else { 128 }, 8)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let def = defining_inst(m.defined_func(id).unwrap(), val).unwrap();
            assert_eq!((def.op, def.flags), (Opcode::Shl, expected));
        }
    }

    #[test]
    fn overflowing_products_survive_repeated_instcombine() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let nuw = InstFlags::NUW;
        let nsw = InstFlags::NSW;
        for (t, a, b, flags, expected) in [
            (TypeId::I8, 128, 2, nuw, (Opcode::Shl, nuw)),
            (TypeId::I8, 128, 2, nsw, (Opcode::Shl, nsw)),
            (TypeId::I8, 2, 128, nsw, (Opcode::Shl, nuw)),
            (TypeId::I1, 1, 1, nsw, (Opcode::Mul, nsw)),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("product", vec![], vec![t], CallingConv::Rust);
            let mut f = mb.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let lhs = f.const_int(t, a);
            let rhs = f.const_int(t, b);
            let val = f.binop(Opcode::Mul, flags, lhs, rhs);
            f.ret(&[val]);
            f.finish();
            let mut m = mb.finish();
            for _ in 0..2 {
                m = diff_check_pass(
                    &m,
                    &InstCombinePass,
                    id,
                    &[],
                    OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                    InterpConfig::default(),
                )
                .unwrap();
                let f = m.defined_func(id).unwrap();
                let ret = &f.insts[f.block_insts(bb).last().unwrap().index()];
                let value = ValueId::new(f.inst_raw_operands(ret)[0]);
                let def = defining_inst(f, value).unwrap();
                assert_eq!((def.op, def.flags), expected);
            }
        }
    }

    #[test]
    fn combine_wrapping_products_only_when_the_inner_value_is_disposable() {
        let t = TypeId::I8;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let wrap = InstFlags::NONE;
        for (first, second, shared, a, b, input, op) in [
            (wrap, wrap, false, 101, 103, 255, Some(Opcode::Mul)),
            (wrap, wrap, false, 3, 86, 129, Some(Opcode::Shl)),
            (wrap, wrap, false, 3, 171, 123, None),
            (InstFlags::NSW, wrap, false, 3, 5, 4, Some(Opcode::Mul)),
            (wrap, InstFlags::NUW, false, 3, 5, 4, Some(Opcode::Mul)),
            (wrap, wrap, true, 3, 5, 255, Some(Opcode::Mul)),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let results = if shared { vec![t, t] } else { vec![t] };
            let id = mb.declare_function("products", vec![t], results, CallingConv::Rust);
            let x;
            {
                let mut f = mb.build_function(id);
                let bb = f.create_block();
                f.switch_to_block(bb);
                x = f.param(0);
                let c = f.const_int(t, a);
                let d = f.const_int(t, b);
                let prev = f.binop(Opcode::Mul, first, c, x);
                let val = f.binop(Opcode::Mul, second, prev, d);
                if shared {
                    f.ret(&[val, prev]);
                } else {
                    f.ret(&[val]);
                }
                f.finish();
            }
            let m = diff_check_pass(
                &mb.finish(),
                &InstCombinePass,
                id,
                &[InterpValue::int(input, 8)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = m.defined_func(id).unwrap();
            let ret = &f.insts[f.block_insts(BlockId::new(0)).last().unwrap().index()];
            let value = ValueId::new(f.inst_raw_operands(ret)[0]);
            let Some(op) = op else {
                assert_eq!(value, x);
                continue;
            };
            let def = defining_inst(f, value).unwrap();
            assert_eq!(def.op, op);
            let lhs = ValueId::new(f.inst_raw_operands(&def)[0]);
            assert_eq!(lhs == x, first == wrap && second == wrap && !shared);
        }
    }

    #[test]
    fn folds_wrapping_mul_of_shl_and_nonneg_srem_lt_zero() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // 1. `(x << 24) * 0xcf_1bbc_dcbb` -> `x * (0xcf_1bbc_dcbb << 24)` (single Mul).
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("hash_mul_shl", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let x;
        {
            let mut f = mb.build_function(fid);
            let bb = f.create_block();
            f.switch_to_block(bb);
            x = f.param(0);
            let c24 = f.const_int(TypeId::I64, 24);
            let prime = f.const_int(TypeId::I64, 0xcf_1bbc_dcbb);
            let sh = f.binop(Opcode::Shl, InstFlags::NONE, x, c24);
            let prod = f.binop(Opcode::Mul, InstFlags::NONE, sh, prime);
            f.ret(&[prod]);
            f.finish();
        }
        let m = diff_check_pass(
            &mb.finish(),
            &InstCombinePass,
            fid,
            &[InterpValue::int(0x1234_5678_9abc_def0, 64)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let func = m.defined_func(fid).unwrap();
        let ret = &func.insts[func.block_insts(BlockId::new(0)).last().unwrap().index()];
        let ret_val = ValueId::new(func.inst_raw_operands(ret)[0]);
        let def = defining_inst(func, ret_val).unwrap();
        assert_eq!(def.op, Opcode::Mul, "wrapping Mul(Shl(x, 24), prime) must fold into a single Mul");
        let (lhs, factor) = operands(func, &def).unwrap();
        assert_eq!(lhs, x);
        assert_eq!(factor, (0xcf_1bbc_dcbbu128 << 24) & u128::from(u64::MAX));

        // 2. `SRem(ZExt(u16 -> i32), 400) <s 0` -> `false` (rem_euclid fixup elimination).
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function("rem_nonneg", vec![TypeId::I16], vec![TypeId::I1], CallingConv::Rust);
        {
            let mut f = mb2.build_function(fid2);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let y16 = f.param(0);
            let y32 = f.cast(Opcode::ZExt, y16, TypeId::I32);
            let c400 = f.const_int(TypeId::I32, 400);
            let c0 = f.const_int(TypeId::I32, 0);
            let rem = f.binop(Opcode::SRem, InstFlags::NONE, y32, c400);
            let neg = f.icmp(wz_ir::ICmpPred::Slt, rem, c0);
            f.ret(&[neg]);
            f.finish();
        }
        let m2 = diff_check_pass(
            &mb2.finish(),
            &InstCombinePass,
            fid2,
            &[InterpValue::int(2026, 16)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f2 = m2.defined_func(fid2).unwrap();
        let ret2 = &f2.insts[f2.block_insts(BlockId::new(0)).last().unwrap().index()];
        assert_eq!(const_int_of(f2, ValueId::new(f2.inst_raw_operands(ret2)[0])), Some((0, 1)));

        // 3. `Bswap(And(Bswap(x), 0xffff0000)) -> And(x, 0x0000ffff)` and `LShr(Bswap(x), 24) -> And(x, 0xff)`.
        let mut mb3 = ModuleBuilder::new(target);
        let fid3 = mb3.declare_function(
            "ipv4_octets",
            vec![TypeId::I32],
            vec![TypeId::I32, TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut f = mb3.build_function(fid3);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let ip = f.param(0);
            let sw = f.unop(Opcode::Bswap, InstFlags::NONE, ip);
            let c24 = f.const_int(TypeId::I32, 24);
            let o0 = f.binop(Opcode::LShr, InstFlags::NONE, sw, c24);
            let hi = f.const_int(TypeId::I32, 0xffff_0000);
            let masked = f.binop(Opcode::And, InstFlags::NONE, sw, hi);
            let back = f.unop(Opcode::Bswap, InstFlags::NONE, masked);
            f.ret(&[o0, back]);
            f.finish();
        }
        let m3 = diff_check_pass(
            &mb3.finish(),
            &InstCombinePass,
            fid3,
            &[InterpValue::int(0x0403_020a, 32)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f3 = m3.defined_func(fid3).unwrap();
        let ret3 = &f3.insts[f3.block_insts(BlockId::new(0)).last().unwrap().index()];
        let rops3 = f3.inst_raw_operands(ret3);
        let d0 = defining_inst(f3, ValueId::new(rops3[0])).unwrap();
        let d1 = defining_inst(f3, ValueId::new(rops3[1])).unwrap();
        assert_eq!(d0.op, Opcode::And, "LShr(Bswap(ip), 24) must fold to And(ip, 0xff)");
        assert_eq!(d1.op, Opcode::And, "Bswap(And(Bswap(ip), 0xffff0000)) must fold to And(ip, 0x0000ffff)");
    }
}
