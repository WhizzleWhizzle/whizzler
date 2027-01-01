//! Integer multiplication by constants, including chains exposed by loop unrolling.

use super::{
    Action, Function, Inst, InstFlags, LazyUsers, Opcode, TypeId, ValueId, const_int_of,
    count_live_uses_with_users, defining_inst, mask_bits,
};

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
            && prev.op == Opcode::Mul
            && prev.flags == InstFlags::NONE
            && let Some((base, factor)) = operands(f, &prev)
            && count_live_uses_with_users(f, users.get_or_build(f), seen, stamp, x) == 1
        {
            c = mask_bits(factor.wrapping_mul(c), bits);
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
}
