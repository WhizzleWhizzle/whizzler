use super::{Function, InstFlags, Opcode, ValueFlags, ValueId, const_int_of};

/// InstCombine can turn two leaves into (x & !bit) == k. This pair is
/// exactly {k, k | bit} only if k leaves the ignored bit clear.
pub(super) fn expand(func: &Function, x: ValueId, k: u8) -> Option<(ValueId, u8)> {
    let meta = func.value_meta(x)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::And || inst.flags != InstFlags::NONE || inst.result != x {
        return None;
    }
    let &[a, b] = func.inst_raw_operands(inst) else {
        return None;
    };
    let (a, b) = (ValueId::new(a), ValueId::new(b));
    let (base, mask) = match (const_int_of(func, a), const_int_of(func, b)) {
        (Some((mask, 8)), None) => (b, mask),
        (None, Some((mask, 8))) => (a, mask),
        _ => return None,
    };
    let bit = !(mask as u8);
    (bit.is_power_of_two() && k & bit == 0).then_some((base, k | bit))
}

#[test]
fn mixed_byte_comparisons_require_an_exact_pair_in_range() {
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, TypeId};
    use wz_target::TargetSpec;

    for (mask, k, same_input, expected) in [
        (0xfb, 2, true, Some((10, 0x44c))),
        (0xfb, 6, true, None),  // cannot set a cleared bit
        (0xfa, 2, true, None),  // four values
        (0xbf, 2, true, None),  // second value exceeds 63
        (0xfb, 2, false, None), // distinct inputs
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function(
            "mixed",
            vec![TypeId::I8; 2],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        let mut f = mb.build_function(id);
        let bb = f.create_block();
        f.switch_to_block(bb);
        let x = f.param(0);
        let y = if same_input { x } else { f.param(1) };
        let m = f.const_int(TypeId::I8, mask);
        let masked = f.binop(Opcode::And, InstFlags::NONE, m, y);
        let c = f.const_int(TypeId::I8, k);
        let pair = f.icmp(ICmpPred::Eq, masked, c);
        let mut root = pair;
        for v in [3, 10] {
            let c = f.const_int(TypeId::I8, v);
            let cmp = f.icmp(ICmpPred::Eq, x, c);
            root = f.binop(Opcode::Or, InstFlags::NONE, root, cmp);
        }
        f.ret(&[root]);
        f.finish();
        let module = mb.finish();
        let func = module.defined_func(id).unwrap();
        let actual = super::match_sparse_byte_or_chain(func, bb, root);
        assert_eq!(actual, expected.map(|(max, bits)| (x, max, bits, false)));
    }
}
