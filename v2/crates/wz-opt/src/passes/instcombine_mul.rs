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
        1 => Some(Action::ReplaceWithValue(x)),
        _ if c.is_power_of_two() && c.trailing_zeros() < u32::from(bits) => {
            Some(Action::RewriteBinary {
                op: Opcode::Shl,
                flags: InstFlags::NONE,
                lhs: x,
                rhs_const: u128::from(c.trailing_zeros()),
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
