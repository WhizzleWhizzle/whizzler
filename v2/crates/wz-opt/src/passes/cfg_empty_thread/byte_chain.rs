use super::{
    BlockId, Function, ICmpPred, InstId, Opcode, TypeId, ValueFlags, ValueId, const_int_of,
};

/// Append the set's leaves and return true if the subtree tests non-membership.
/// An OR must combine two membership tests, an AND two non-membership tests.
pub(super) fn collect(
    func: &Function,
    bb: BlockId,
    v: ValueId,
    depth: u8,
    cases: &mut Vec<(ValueId, u8)>,
) -> Option<bool> {
    if depth > 6 || cases.len() > 8 {
        return None;
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::I1 {
        return None;
    }
    let id = InstId::new(meta.def);
    let inst = func.insts.get(id.index())?;
    if func.inst_links[id.index()].block != bb {
        return None;
    }
    match (inst.op, func.inst_raw_operands(inst)) {
        (Opcode::Not, &[a]) => Some(!collect(func, bb, ValueId::new(a), depth + 1, cases)?),
        (Opcode::Or | Opcode::And, &[a, b]) => {
            let negative = inst.op == Opcode::And;
            for child in [a, b] {
                if collect(func, bb, ValueId::new(child), depth + 1, cases)? != negative {
                    return None;
                }
            }
            Some(negative)
        }
        (Opcode::ICmp, &[a, b]) => {
            let negative = match ICmpPred::from_u16(inst.aux)? {
                ICmpPred::Eq => false,
                ICmpPred::Ne => true,
                _ => return None,
            };
            let (a, b) = (ValueId::new(a), ValueId::new(b));
            let (x, k) = if let Some((c, 8)) = const_int_of(func, b) {
                (a, c)
            } else {
                let (c, 8) = const_int_of(func, a)? else {
                    return None;
                };
                (b, c)
            };
            if func.value_type(x) != Some(TypeId::I8) {
                return None;
            }
            cases.push((x, k as u8));
            Some(negative)
        }
        _ => None,
    }
}

#[test]
fn mixed_byte_guard_preserves_both_phi_edges() {
    use super::{FxHashSet, InstFlags, try_lower_loop_byte_or_chain_two_step};
    use wz_ir::{
        CallingConv, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        verify_module,
    };
    use wz_target::TargetSpec;

    for (pred, other_input, outer_not, should_lower) in [
        (ICmpPred::Ne, false, false, true),
        (ICmpPred::Ne, false, true, true),
        (ICmpPred::Eq, false, false, false),
        (ICmpPred::Ne, true, false, false),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function(
            "guard",
            vec![TypeId::I8; 2],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        let mut f = mb.build_function(id);
        let entry = f.create_block();
        let header = f.create_block();
        let body = f.create_block();
        let exit = f.create_block();
        f.switch_to_block(entry);
        let x = f.param(0);
        let y = if other_input { f.param(1) } else { x };
        let no = f.const_int(TypeId::I1, 0);
        let yes = f.const_int(TypeId::I1, 1);
        f.jump(header);

        f.switch_to_block(header);
        let (_, hit) = f.phi(TypeId::I1, &[(entry, no), (body, yes)]);
        f.branch(hit, exit, body);

        f.switch_to_block(body);
        let space = f.const_int(TypeId::I8, 32);
        let mut any = f.icmp(ICmpPred::Eq, x, space);
        for k in [9, 13] {
            let c = f.const_int(TypeId::I8, k);
            let eq = f.icmp(ICmpPred::Eq, x, c);
            any = f.binop(Opcode::Or, InstFlags::NONE, any, eq);
        }
        let ten = f.const_int(TypeId::I8, 10);
        let tail = f.icmp(pred, ten, y);
        let none = f.unop(Opcode::Not, InstFlags::NONE, any);
        let miss = f.binop(Opcode::And, InstFlags::NONE, none, tail);
        if outer_not {
            let member = f.unop(Opcode::Not, InstFlags::NONE, miss);
            f.branch(member, header, exit);
        } else {
            f.branch(miss, exit, header);
        }

        f.switch_to_block(exit);
        let (_, result) = f.phi(TypeId::I1, &[(header, yes), (body, no)]);
        f.ret(&[result]);
        f.finish();
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let func = m.defined_func_mut(id).unwrap();
        let changed = try_lower_loop_byte_or_chain_two_step(func, &mut FxHashSet::default());
        assert_eq!(changed, should_lower);
        if !changed {
            continue;
        }
        func.recompute_cfg();
        verify_module(&m).unwrap();
        let mut vm = Interpreter::new(&m, InterpConfig::default());
        for byte in 0..=255u8 {
            let args = [
                InterpValue::int(u128::from(byte), 8),
                InterpValue::int(0, 8),
            ];
            let InterpStatus::Returned(out) = vm.run(id, &args).unwrap().status else {
                panic!("unexpected exit for {byte}");
            };
            let expected = matches!(byte, 9 | 10 | 13 | 32);
            assert_eq!(out[0].as_u64(), Some(u64::from(expected)), "byte {byte}");
        }
    }
}
