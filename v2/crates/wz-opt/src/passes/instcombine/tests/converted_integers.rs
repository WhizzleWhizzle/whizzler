use super::*;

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
