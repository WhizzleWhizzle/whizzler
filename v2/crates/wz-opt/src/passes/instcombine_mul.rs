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
                flags: shift_flags(inst.flags, c.trailing_zeros(), bits),
                lhs: x,
                rhs_const: u128::from(c.trailing_zeros()),
                ty,
            })
        }
        _ => None,
    }
}

/// The no-wrap promises of `x * 2^amount` that `x << amount` keeps. The factor that is the sign bit
/// itself is negative, so a signed product promises something else about it.
fn shift_flags(product: InstFlags, amount: u32, bits: u8) -> InstFlags {
    if amount + 1 < u32::from(bits) || !product.contains(InstFlags::NSW) {
        product
    } else if product.contains(InstFlags::NUW) {
        InstFlags::NUW
    } else {
        InstFlags::NONE
    }
}

/// The `x` that is zero exactly when `product` is: `product` scales it by a constant without wrapping.
pub(super) fn zero_factor(f: &Function, product: ValueId) -> Option<ValueId> {
    let inst = defining_inst(f, product)?;
    let bits = f.value_type(product)?.int_bits()?;
    if !inst.flags.contains(InstFlags::NUW) && !inst.flags.contains(InstFlags::NSW) {
        return None;
    }
    let (x, c) = operands(f, &inst)?;
    match inst.op {
        Opcode::Mul => (c != 0).then_some(x),
        Opcode::Shl => (c < u128::from(bits)
            && const_int_of(f, ValueId::new(f.inst_raw_operands(&inst)[1])).is_some())
        .then_some(x),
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

    fn combined(body: &str, x: u128) -> String {
        let source = format!(
            "target = \"aarch64-apple-darwin\"\nfunc @f(%x: i8) -> i8 {{\nbb0:\n{body}\n}}"
        );
        let orig = wz_ir::parse_module(&source).unwrap();
        let id = wz_ir::FuncId::new(0);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, orig.target);
        let opt = diff_check_pass(&orig, &InstCombinePass, id, &[InterpValue::int(x, 8)], cfg, InterpConfig::default())
            .unwrap();
        wz_ir::print::print_function(&opt, opt.defined_func(id).unwrap())
    }

    #[test]
    fn a_shift_keeps_what_the_product_promised() {
        for (flags, factor, kept) in [
            (".wrap", 8, ".wrap"),
            (".nuw", 8, ".nuw"),
            (".nsw", 8, ".nsw"),
            (".nsw.nuw", 8, ".nsw.nuw"),
            (".nuw", 128, ".nuw"),
            (".nsw", 128, ".wrap"),
            (".nsw.nuw", 128, ".nuw"),
        ] {
            let text = combined(
                &format!("  %c: i8 = const.i8 {factor}\n  %r: i8 = mul{flags} %x, %c\n  ret %r"),
                0,
            );
            assert!(text.contains(&format!(" = shl{kept} ")), "{flags} {factor}\n{text}");
        }
    }

    #[test]
    fn a_product_is_compared_with_zero_through_its_factor_only_without_wrapping() {
        for (product, direct) in [
            ("shl.nuw %x, %c", true),
            ("shl.nsw %x, %c", true),
            ("mul.nuw %x, %c", true),
            ("mul.nsw %c, %x", true),
            ("shl.wrap %x, %c", false),
            ("mul.wrap %x, %c", false),
            ("shl.nuw %c, %x", false),
            ("add.nuw %x, %c", false),
        ] {
            let text = combined(
                &format!(
                    "  %c: i8 = const.i8 6\n  %z: i8 = const.i8 0\n  %p: i8 = {product}\n  %e: i1 = icmp.eq %p, %z\n  %r: i8 = zext %e\n  ret %r"
                ),
                0,
            );
            assert_eq!(text.contains("icmp.eq %v0, "), direct, "{product}\n{text}");
        }
    }

    #[test]
    fn constants_fold_under_promises_they_keep() {
        for (op, a, b, folded) in [
            ("shl.nuw", 1, 3, Some(8)),
            ("mul.nuw", 5, 48, Some(240)),
            ("add.nsw.nuw", 100, 27, Some(127)),
            ("add.nsw", 100, 28, None),
            ("sub.nuw", 3, 4, None),
            ("lshr.exact", 8, 3, Some(1)),
            ("lshr.exact", 9, 3, None),
        ] {
            let source = format!(
                "target = \"aarch64-apple-darwin\"\nfunc @f() -> i8 {{\nbb0:\n  %a: i8 = const.i8 {a}\n  %b: i8 = const.i8 {b}\n  %r: i8 = {op} %a, %b\n  ret %r\n}}"
            );
            let module = wz_ir::parse_module(&source).unwrap();
            let id = wz_ir::FuncId::new(0);
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
            let mut f = module.defined_func(id).unwrap().clone();
            crate::FunctionPass::run(&InstCombinePass, &mut f, None, &cfg, &mut crate::pipeline::FunctionAnalysisCache::new())
                .unwrap();
            let ret = &f.insts[f.block_insts(BlockId::new(0)).last().unwrap().index()];
            let value = const_int_of(&f, ValueId::new(f.inst_raw_operands(ret)[0])).map(|(c, _)| c);
            assert_eq!(value, folded, "{op} {a}, {b}");
        }
    }

    #[test]
    fn constants_that_break_a_promise_have_no_value() {
        use crate::passes::sccp::fold_int_constants;
        let (nsw, nuw) = (InstFlags::NSW, InstFlags::NUW);
        assert_eq!(fold_int_constants(Opcode::Shl, nuw, 128, 1, 8), None);
        assert_eq!(fold_int_constants(Opcode::Shl, nsw, 64, 1, 8), None);
        assert_eq!(fold_int_constants(Opcode::Mul, nuw, 16, 16, 8), None);
        assert_eq!(fold_int_constants(Opcode::Mul, nuw, 5, 48, 8), Some(240));
    }
}
