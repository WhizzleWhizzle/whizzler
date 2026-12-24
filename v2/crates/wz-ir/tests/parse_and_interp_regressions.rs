//! Dedicated regression tests for Wave 2A Defects #4, #5, #6, #8, #9, #10
//! and parser / interpreter / fuzzer hardening in `wz-ir`.

use wz_ir::*;

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

// ===========================================================================
// Defect #4 — Parser pair-type nesting DoS & unicode escape hardening
// ===========================================================================

#[test]
fn defect_4_parser_rejects_deeply_nested_lparen_without_stack_overflow() {
    let mut input = String::from("target = \"aarch64-apple-darwin\"\nextern func @f(");
    for _ in 0..20_000 {
        input.push('(');
    }
    let err = parse_module(&input).expect_err("deeply nested '(' in type must return ParseError");
    assert!(
        err.message.contains("nested pair"),
        "expected nested pair error, got: {err}"
    );
}

#[test]
fn defect_4_parser_pair_type_depth_one_ok_depth_two_rejected() {
    let valid = r#"
target = "aarch64-apple-darwin"
extern func @ok((i32, i1)) -> (i64, i1) [cc=c]
"#;
    let m = parse_module(valid).expect("1-level pair types must parse");
    assert_eq!(
        m.extern_funcs[0].sig.params[0],
        TypeId::pair(TypeId::I32, TypeId::I1).unwrap()
    );
    assert_eq!(
        m.extern_funcs[0].sig.returns[0],
        TypeId::pair(TypeId::I64, TypeId::I1).unwrap()
    );

    let nested = r#"
target = "aarch64-apple-darwin"
extern func @bad(((i32, i1), i32)) [cc=c]
"#;
    assert!(parse_module(nested).is_err());
}

#[test]
fn defect_4_parser_unicode_escape_requires_closing_brace_and_valid_hex() {
    // Valid \u{...} escape in global_asm string
    let ok_src = "target = \"aarch64-apple-darwin\"\nglobal_asm \"\\u{41}\\u{0042}\"\n";
    let m = parse_module(ok_src).expect("valid \\u{...} escapes must parse");
    assert_eq!(m.global_asm, vec!["AB".to_owned()]);

    // Missing closing '}' before EOF
    let eof_src = "target = \"aarch64-apple-darwin\"\nglobal_asm \"\\u{41";
    assert!(parse_module(eof_src).is_err());

    // Missing closing '}' before quote
    let no_brace_src = "target = \"aarch64-apple-darwin\"\nglobal_asm \"\\u{41\"\n";
    assert!(parse_module(no_brace_src).is_err());

    // Empty hex digits or leading sign
    let empty_src = "target = \"aarch64-apple-darwin\"\nglobal_asm \"\\u{}\"\n";
    assert!(parse_module(empty_src).is_err());
    let plus_src = "target = \"aarch64-apple-darwin\"\nglobal_asm \"\\u{+41}\"\n";
    assert!(parse_module(plus_src).is_err());
}

// ===========================================================================
// Defect #5 — Safe negative relocation addend parsing (no panic / no wrap)
// ===========================================================================

#[test]
fn defect_5_negative_reloc_addend_overflow_and_i64_min() {
    let make_src = |sign_and_val: &str| {
        format!(
            r#"
target = "aarch64-apple-darwin"
data @sym align 8 data = [0, 0, 0, 0, 0, 0, 0, 0]
data @ptr align 8 data = [0, 0, 0, 0, 0, 0, 0, 0] relocs [0 -> data:@sym {sign_and_val}]
"#
        )
    };

    // 2^127: previously panicked in debug mode on -(v as i128)
    let err_2_127 = parse_module(&make_src("- 170141183460469231731687303715884105728"))
        .expect_err("addend -2^127 must fail cleanly");
    assert!(
        err_2_127.message.contains("overflows i64"),
        "unexpected error: {err_2_127}"
    );

    // u128::MAX: previously wrapped silently to +1
    let err_u128_max = parse_module(&make_src("- 340282366920938463463374607431768211455"))
        .expect_err("addend -u128::MAX must fail cleanly");
    assert!(
        err_u128_max.message.contains("overflows i64"),
        "unexpected error: {err_u128_max}"
    );

    // -(2^63 + 1): just past i64::MIN -> must fail
    assert!(parse_module(&make_src("- 9223372036854775809")).is_err());

    // +(2^63): just past i64::MAX -> must fail
    assert!(parse_module(&make_src("+ 9223372036854775808")).is_err());

    // Exact i64::MIN (-9223372036854775808) MUST succeed and round-trip losslessly!
    let m_min =
        parse_module(&make_src("- 9223372036854775808")).expect("addend i64::MIN must succeed");
    assert_eq!(m_min.data_objects[1].relocs[0].addend, i64::MIN);
    let printed = print_module(&m_min);
    let reparsed = parse_module(&printed).expect("i64::MIN reloc must round-trip");
    assert_eq!(reparsed, m_min);

    // Exact i64::MAX (+9223372036854775807) MUST succeed
    let m_max =
        parse_module(&make_src("+ 9223372036854775807")).expect("addend i64::MAX must succeed");
    assert_eq!(m_max.data_objects[1].relocs[0].addend, i64::MAX);
}

// ===========================================================================
// Defect #6 — Canonical compaction in reduce_module & irreducible CFG fuzzer
// ===========================================================================

#[test]
fn defect_6_reduce_module_compacts_for_lossless_textual_and_binary_roundtrip() {
    // 1. Hand-built multi-block function with dead instructions and a dead branch
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function(
        "shrink_roundtrip",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_then = fb.create_block();
        let bb_else = fb.create_block();
        let bb_join = fb.create_block();

        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let d1 = fb.const_int(TypeId::I64, 100);
        let d2 = fb.const_int(TypeId::I64, 200);
        let _dead = fb.add(d1, d2);
        let c0 = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Sge, p, c0);
        fb.branch(cond, bb_then, bb_else);

        fb.switch_to_block(bb_then);
        let c1 = fb.const_int(TypeId::I64, 1);
        let t_val = fb.add(p, c1);
        let _dead_t = fb.mul(t_val, d2);
        fb.jump(bb_join);

        fb.switch_to_block(bb_else);
        let c2 = fb.const_int(TypeId::I64, 2);
        let e_val = fb.sub(p, c2);
        fb.jump(bb_join);

        fb.switch_to_block(bb_join);
        let (_, merged) = fb.phi(TypeId::I64, &[(bb_then, t_val), (bb_else, e_val)]);
        fb.ret(&[merged]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();

    // Predicate only cares about p = 41 -> 42 (takes bb_then), so reducer should trim
    // dead instructions AND fold the branch & remove bb_else while compacting arenas!
    let reduced = reduce_module(&orig, |cand| {
        Interpreter::new(cand, InterpConfig::default())
            .run(fid, &[InterpValue::i64(41)])
            .is_ok_and(|o| o.status == InterpStatus::Returned(vec![InterpValue::i64(42)]))
    });

    verify_module(&reduced).expect("reduced module must verify");
    let text = print_module(&reduced);
    let parsed = parse_module(&text).expect("reduced textual IR must parse");
    assert_eq!(
        parsed, reduced,
        "reduced module must satisfy parse_module(&print_module(&reduced)) == Ok(reduced)"
    );
    let decoded = decode_module(&encode_module(&reduced)).expect("reduced binary IR must decode");
    assert_eq!(decoded, reduced);

    // Check arenas are densely compacted (no unlinked zombie instructions or stale values)
    let f = &reduced.functions[0];
    let linked_insts: usize = (0..f.blocks.len())
        .map(|i| f.block_insts(BlockId::from_usize(i)).count())
        .sum();
    assert_eq!(f.insts.len(), linked_insts);
    assert!(
        f.blocks.len() < orig.functions[0].blocks.len(),
        "branch folding + block compaction should drop dead else block"
    );

    // 2. Also reduce a randomly generated module (with loops & SIMD) and verify lossless round-trip
    let generator = RandomIrGenerator::new(FuzzGenConfig {
        ops_per_block: 4,
        max_loop_iters: 3,
        ..FuzzGenConfig::default()
    });
    let (fuzz_mod, fuzz_entry) = generator.generate(7);
    let reduced_fuzz = reduce_module(&fuzz_mod, |cand| {
        Interpreter::new(cand, InterpConfig::default())
            .run(fuzz_entry, &[InterpValue::i64(5), InterpValue::i64(9)])
            .is_ok_and(|o| matches!(o.status, InterpStatus::Returned(_)))
    });
    verify_module(&reduced_fuzz).expect("reduced fuzz module must verify");
    let fuzz_text = print_module(&reduced_fuzz);
    assert_eq!(
        parse_module(&fuzz_text),
        Ok(reduced_fuzz),
        "reduced fuzz module must round-trip losslessly through print/parse"
    );
}

#[test]
fn defect_6_random_generator_produces_both_reducible_and_irreducible_2_entry_loops() {
    let generator = RandomIrGenerator::new(FuzzGenConfig::default());
    let mut saw_irreducible = false;
    let mut saw_reducible_only = false;

    for seed in 0..32u64 {
        let (module, entry) = generator.generate(seed);
        verify_module(&module).unwrap_or_else(|e| panic!("seed {seed} failed verify: {e:?}"));

        // Textual & binary round-trip
        assert_eq!(parse_module(&print_module(&module)), Ok(module.clone()));
        assert_eq!(decode_module(&encode_module(&module)), Ok(module.clone()));

        // Detect irreducible 2-entry loop: an edge u -> v where v is reachable from u,
        // u is reachable from v (same cycle), yet v does NOT dominate u AND u does NOT dominate v!
        let func = module.defined_func(entry).unwrap();
        let preds: Vec<Vec<BlockId>> = (0..func.blocks.len())
            .map(|i| func.block_preds(BlockId::from_usize(i)).to_vec())
            .collect();
        let succs: Vec<Vec<BlockId>> = (0..func.blocks.len())
            .map(|i| func.block_succs(BlockId::from_usize(i)).to_vec())
            .collect();
        let dom = DomTree::compute(func.blocks.len(), &preds, &succs);
        let mut has_irreducible_cycle = false;
        for u_idx in 0..func.blocks.len() {
            let u = BlockId::from_usize(u_idx);
            for &v in func.block_succs(u) {
                if v != u
                    && func.block_succs(v).contains(&u)
                    && !dom.dominates(v, u)
                    && !dom.dominates(u, v)
                {
                    has_irreducible_cycle = true;
                }
            }
        }
        if has_irreducible_cycle {
            saw_irreducible = true;
        } else {
            saw_reducible_only = true;
        }

        // Interpreter executes cleanly to normal return
        let out = Interpreter::new(&module, InterpConfig::default())
            .run(entry, &[InterpValue::i64(seed as i64), InterpValue::i64(3)])
            .unwrap_or_else(|e| panic!("seed {seed} interp failed: {e:?}"));
        assert!(matches!(out.status, InterpStatus::Returned(_)));
    }

    assert!(
        saw_irreducible,
        "expected RandomIrGenerator to produce irreducible 2-entry loop CFG variants"
    );
    assert!(
        saw_reducible_only,
        "expected RandomIrGenerator to also produce reducible-only loop CFGs"
    );
}

// ===========================================================================
// Defect #8 — IEEE-754 f32_to_f16_bits subnormal rounding at unbiased == -25
// ===========================================================================

#[test]
fn defect_8_f32_to_f16_subnormal_boundary_rounding_ties_to_even() {
    use wz_ir::interp::f32_to_f16_bits;

    // Positive subnormal boundary around unbiased == -25 (halfway = 1.0 * 2^-25 = 0x3300_0000)
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x32FF_FFFF)), 0x0000); // < 2^-25 -> +0.0
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3300_0000)), 0x0000); // exact 2^-25 tie -> even 0x0000
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3300_0001)), 0x0001); // > 2^-25 -> smallest subnormal 0x0001
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3340_0000)), 0x0001); // 1.5 * 2^-25 -> 0x0001
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x337F_FFFF)), 0x0001); // just below 2^-24 -> 0x0001
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3380_0000)), 0x0001); // exact 2^-24 -> 0x0001

    // Negative counterparts preserve sign bit
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xB2FF_FFFF)), 0x8000);
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xB300_0000)), 0x8000); // exact -2^-25 tie -> -0.0
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xB300_0001)), 0x8001); // < -2^-25 -> -2^-24
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xB340_0000)), 0x8001); // -1.5 * 2^-25 -> -2^-24
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xB380_0000)), 0x8001); // exact -2^-24 -> -2^-24

    // Higher subnormal ties-to-even & subnormal->normal rollover
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x33C0_0000)), 0x0002); // 1.5 * 2^-24 tie (1 vs 2) -> even 2
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x3420_0000)), 0x0002); // 2.5 * 2^-24 tie (2 vs 3) -> even 2
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x387F_FFFF)), 0x0400); // largest subnormal rounds to 2^-14 normal

    // Normal, overflow, Inf, NaN
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF); // max finite f16
    assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // overflow -> +Inf
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    let nan_h = f32_to_f16_bits(f32::NAN);
    assert_eq!(nan_h & 0x7C00, 0x7C00);
    assert_ne!(nan_h & 0x03FF, 0);

    // Also verify end-to-end via IR FPTrunc f32 -> f16 in the interpreter
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function(
        "f32_to_f16",
        vec![TypeId::F32],
        vec![TypeId::F16],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let h = fb.cast(Opcode::FPTrunc, fb.param(0), TypeId::F16);
        fb.ret(&[h]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let r = interp
        .run(fid, &[InterpValue::f32(f32::from_bits(0x3340_0000))])
        .unwrap();
    assert_eq!(
        r.status,
        InterpStatus::Returned(vec![InterpValue::Float {
            bits: 0x0001,
            width: 16
        }])
    );
}

// ===========================================================================
// Defect #9 — EXACT, NSW, NUW poison semantics & UndefUse polish
// ===========================================================================

#[test]
fn defect_9_exact_nsw_nuw_poison_on_div_and_shifts() {
    let mut mb = ModuleBuilder::new(arm64_target());

    let mk_binop_fn =
        |mb: &mut ModuleBuilder, name: &str, ty: TypeId, op: Opcode, flags: InstFlags| -> FuncId {
            let fid = mb.declare_function(name, vec![ty, ty], vec![ty], CallingConv::Rust);
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let r = fb.binop(op, flags, fb.param(0), fb.param(1));
            fb.ret(&[r]);
            fb.finish();
            fid
        };

    let f_sdiv = mk_binop_fn(
        &mut mb,
        "sdiv_exact",
        TypeId::I32,
        Opcode::SDiv,
        InstFlags::EXACT,
    );
    let f_udiv = mk_binop_fn(
        &mut mb,
        "udiv_exact",
        TypeId::I32,
        Opcode::UDiv,
        InstFlags::EXACT,
    );
    let f_lshr = mk_binop_fn(
        &mut mb,
        "lshr_exact",
        TypeId::I32,
        Opcode::LShr,
        InstFlags::EXACT,
    );
    let f_ashr = mk_binop_fn(
        &mut mb,
        "ashr_exact",
        TypeId::I32,
        Opcode::AShr,
        InstFlags::EXACT,
    );
    let f_shl_nuw = mk_binop_fn(&mut mb, "shl_nuw", TypeId::I8, Opcode::Shl, InstFlags::NUW);
    let f_shl_nsw = mk_binop_fn(&mut mb, "shl_nsw", TypeId::I8, Opcode::Shl, InstFlags::NSW);

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    // Violating cases MUST produce InterpValue::Poison
    assert_eq!(
        interp
            .run(f_sdiv, &[InterpValue::i32(5), InterpValue::i32(2)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I32)])
    );
    assert_eq!(
        interp
            .run(f_udiv, &[InterpValue::i32(5), InterpValue::i32(2)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I32)])
    );
    assert_eq!(
        interp
            .run(f_lshr, &[InterpValue::i32(5), InterpValue::i32(1)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I32)])
    );
    assert_eq!(
        interp
            .run(f_ashr, &[InterpValue::i32(-3), InterpValue::i32(1)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I32)])
    );
    assert_eq!(
        interp
            .run(
                f_shl_nuw,
                &[InterpValue::int(0x80, 8), InterpValue::int(1, 8)]
            )
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I8)])
    );
    assert_eq!(
        interp
            .run(
                f_shl_nsw,
                &[InterpValue::int(0x40, 8), InterpValue::int(1, 8)]
            )
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::Poison(TypeId::I8)])
    );

    // Non-violating cases MUST produce exact results
    assert_eq!(
        interp
            .run(f_sdiv, &[InterpValue::i32(-6), InterpValue::i32(2)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(-3)])
    );
    assert_eq!(
        interp
            .run(f_udiv, &[InterpValue::i32(6), InterpValue::i32(2)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(3)])
    );
    assert_eq!(
        interp
            .run(f_lshr, &[InterpValue::i32(4), InterpValue::i32(1)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(2)])
    );
    assert_eq!(
        interp
            .run(f_ashr, &[InterpValue::i32(-4), InterpValue::i32(1)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(-2)])
    );
    assert_eq!(
        interp
            .run(
                f_shl_nuw,
                &[InterpValue::int(0x7F, 8), InterpValue::int(1, 8)]
            )
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::int(0xFE, 8)])
    );
    // -64 (0xC0) << 1 == -128 (0x80): shifted-out bit 1 matches new sign bit 1 -> valid nsw!
    assert_eq!(
        interp
            .run(
                f_shl_nsw,
                &[InterpValue::int(0xC0, 8), InterpValue::int(1, 8)]
            )
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::int(0x80, 8)])
    );
    assert_eq!(
        interp
            .run(
                f_shl_nsw,
                &[InterpValue::int(0x3F, 8), InterpValue::int(1, 8)]
            )
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::int(0x7E, 8)])
    );
}

#[test]
fn defect_9_polish_undef_operands_return_undef_use_not_invalid_runtime_state() {
    let mut mb = ModuleBuilder::new(arm64_target());

    // Int binop on Undef
    let f_int = mb.declare_function("undef_add", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_int);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let u = fb.const_undef(TypeId::I64);
        let c1 = fb.const_int(TypeId::I64, 1);
        let r = fb.add(u, c1);
        fb.ret(&[r]);
        fb.finish();
    }

    // Float binop & cast on Undef
    let f_flt = mb.declare_function("undef_fadd", vec![], vec![TypeId::F32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_flt);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let u = fb.const_undef(TypeId::F32);
        let c = fb.const_f32(1.0);
        let r = fb.binop(Opcode::FAdd, InstFlags::NONE, u, c);
        fb.ret(&[r]);
        fb.finish();
    }

    let f_fptrunc = mb.declare_function(
        "undef_fptrunc",
        vec![],
        vec![TypeId::F32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_fptrunc);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let u = fb.const_undef(TypeId::F64);
        let r = fb.cast(Opcode::FPTrunc, u, TypeId::F32);
        fb.ret(&[r]);
        fb.finish();
    }

    // Vector op on Undef
    let f_vec = mb.declare_function("undef_vec", vec![], vec![TypeId::I32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_vec);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let u = fb.const_undef(TypeId::V128_I32);
        let r = fb.vec_extract_lane(u, 0);
        fb.ret(&[r]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    assert_eq!(interp.run(f_int, &[]), Err(InterpError::UndefUse));
    assert_eq!(interp.run(f_flt, &[]), Err(InterpError::UndefUse));
    assert_eq!(interp.run(f_fptrunc, &[]), Err(InterpError::UndefUse));
    assert_eq!(interp.run(f_vec, &[]), Err(InterpError::UndefUse));
}

// ===========================================================================
// Defect #10a — Nested SEH unwind stack preserves outer (exn_ptr, selector)
// ===========================================================================

#[test]
fn defect_10a_nested_seh_cleanup_inner_catch_preserves_outer_selector() {
    let win = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(win);
    let trace_global = mb.add_data("seh_trace", 8, DataSection::Data, vec![0u8; 8]);
    let outer_exn_obj = mb.add_data("outer_exn", 8, DataSection::Rodata, vec![0xAA; 8]);
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::Win64),
    );

    // Inner function executes:
    //   outer invoke throw(outer_exn, 77) -> unwind bb_outer_cleanup
    //   bb_outer_cleanup: CleanupPad -> inner invoke throw(null, 99) -> unwind bb_inner_cswitch
    //   bb_inner_cswitch: CatchSwitch(parent=outer_cpad, handlers=[bb_inner_catch])
    //   bb_inner_catch: CatchPad -> trace += 10 -> CatchRet to bb_outer_cont
    //   bb_outer_cont: trace += 100 -> CleanupRet(outer_cpad, None)
    // Outer exception (selector == 77) MUST resume unwinding intact!
    let inner = mb.declare_function("nested_seh_inner", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(inner);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_outer_cleanup = fb.create_block();
        let bb_inner_ok = fb.create_block();
        let bb_inner_cswitch = fb.create_block();
        let bb_inner_catch = fb.create_block();
        let bb_outer_cont = fb.create_block();

        fb.switch_to_block(bb0);
        let exn_p = fb.addr_of_data(outer_exn_obj);
        let sel77 = fb.const_int(TypeId::I32, 77);
        fb.invoke(
            throw,
            &[exn_p, sel77],
            TypeId::VOID,
            bb_ok,
            bb_outer_cleanup,
            None,
            None,
        );

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_outer_cleanup);
        let (_, outer_cpad) = fb.cleanup_pad(None, &[]);
        let null_p = fb.const_zero(TypeId::PTR);
        let sel99 = fb.const_int(TypeId::I32, 99);
        fb.invoke(
            throw,
            &[null_p, sel99],
            TypeId::VOID,
            bb_inner_ok,
            bb_inner_cswitch,
            None,
            Some(outer_cpad),
        );

        fb.switch_to_block(bb_inner_ok);
        fb.cleanup_ret(outer_cpad, None);

        fb.switch_to_block(bb_inner_cswitch);
        let (_, sw_tok) = fb.catch_switch(Some(outer_cpad), vec![bb_inner_catch], None);

        fb.switch_to_block(bb_inner_catch);
        let (_, inner_catch_tok) = fb.catch_pad(sw_tok, &[]);
        let tp1 = fb.addr_of_data(trace_global);
        let c10 = fb.const_int(TypeId::I64, 10);
        fb.store(tp1, c10, 8);
        fb.catch_ret(inner_catch_tok, bb_outer_cont);

        fb.switch_to_block(bb_outer_cont);
        let tp2 = fb.addr_of_data(trace_global);
        let prev = fb.load(tp2, TypeId::I64, 8);
        let c100 = fb.const_int(TypeId::I64, 100);
        let sum = fb.add(prev, c100);
        fb.store(tp2, sum, 8);
        fb.cleanup_ret(outer_cpad, None);

        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("nested SEH module must verify");

    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(inner, &[]).unwrap();
    match out.status {
        InterpStatus::Unwound { exn_ptr, selector } => {
            assert_eq!(
                selector, 77,
                "outer selector 77 must survive inner CatchPad/CatchRet"
            );
            assert!(exn_ptr.alloc.is_some(), "outer exn_ptr must be preserved");
        }
        other => panic!("expected Unwound with selector 77, got {other:?}"),
    }
}

// ===========================================================================
// Defect #10b — Detached LifetimeStart must NOT mark slot dead
// ===========================================================================

#[test]
fn defect_10b_detached_lifetime_start_does_not_cause_false_uaf() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function("detached_ls", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let slot = fb.create_slot(8, 8);
        fb.lifetime_start(slot);
        let ptr = fb.addr_of_slot(slot);
        let val = fb.const_int(TypeId::I64, 12345);
        fb.store(ptr, val, 8);
        let loaded = fb.load(ptr, TypeId::I64, 8);
        fb.ret(&[loaded]);
        fb.finish();
    }
    let mut m = mb.finish();

    // Unlink LifetimeStart so it remains ONLY as a detached entry in func.insts
    let ls_id = m.functions[0]
        .block_insts(BlockId::new(0))
        .find(|&id| m.functions[0].insts[id.index()].op == Opcode::LifetimeStart)
        .expect("LifetimeStart inst present");
    m.functions[0].unlink_inst(ls_id);
    assert_eq!(
        m.functions[0].insts[ls_id.index()].op,
        Opcode::LifetimeStart
    );
    verify_module(&m).expect("function with unlinked LifetimeStart still verifies");

    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp
        .run(fid, &[])
        .expect("detached LifetimeStart must NOT cause false UseAfterFree");
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(12345)])
    );
}

// ===========================================================================
// Defect #10c — VecMaskedLoad / VecMaskedStore full base-pointer alignment
// ===========================================================================

#[test]
fn defect_10c_vec_masked_load_and_store_enforce_full_base_alignment() {
    let mut mb = ModuleBuilder::new(arm64_target());

    // VecMaskedLoad at base+4 with align 16:
    //   param(0) = true  -> lane 1 active -> MUST trap MisalignedAccess { align: 16 }
    //   param(0) = false -> all-zero mask -> MUST succeed with zero fault and return passthru!
    let f_mload = mb.declare_function(
        "masked_load_align",
        vec![TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_mload);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let active_flag = fb.param(0);
        let slot = fb.create_slot(32, 16);
        let base = fb.addr_of_slot(slot);
        let zbyte = fb.const_int(TypeId::I8, 0);
        let len32 = fb.const_int(TypeId::I64, 32);
        fb.memset(base, zbyte, len32, 16, false);

        let off4 = fb.const_int(TypeId::I64, 4);
        let ptr4 = fb.ptr_offset(base, off4);

        let mut active_mask_bytes = [0u8; 16];
        active_mask_bytes[4..8].copy_from_slice(&(-1i32).to_le_bytes()); // lane 1 active
        let active_mask = fb.const_vec(TypeId::V128_I32, &active_mask_bytes);
        let zero_mask = fb.const_zero(TypeId::V128_I32);
        let mask = fb.select(active_flag, active_mask, zero_mask);

        let c9 = fb.const_int(TypeId::I32, 9);
        let passthru = fb.vec_splat(c9, TypeId::V128_I32);
        let loaded = fb.vec_masked_load(ptr4, mask, passthru, 16);
        let sum = fb.vec_reduce(Opcode::VecReduceAdd, loaded);
        fb.ret(&[sum]);
        fb.finish();
    }

    // VecMaskedStore at base+4 with align 16:
    //   param(0) = true  -> lane 0 active -> MUST trap MisalignedAccess { align: 16 }
    //   param(0) = false -> all-zero mask -> MUST succeed with zero fault!
    let f_mstore = mb.declare_function(
        "masked_store_align",
        vec![TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_mstore);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let active_flag = fb.param(0);
        let slot = fb.create_slot(32, 16);
        let base = fb.addr_of_slot(slot);
        let c5 = fb.const_int(TypeId::I32, 5);
        let init_v = fb.vec_splat(c5, TypeId::V128_I32);
        fb.store(base, init_v, 16);

        let off4 = fb.const_int(TypeId::I64, 4);
        let ptr4 = fb.ptr_offset(base, off4);

        let mut active_mask_bytes = [0u8; 16];
        active_mask_bytes[0..4].copy_from_slice(&(-1i32).to_le_bytes()); // lane 0 active
        let active_mask = fb.const_vec(TypeId::V128_I32, &active_mask_bytes);
        let zero_mask = fb.const_zero(TypeId::V128_I32);
        let mask = fb.select(active_flag, active_mask, zero_mask);

        let c99 = fb.const_int(TypeId::I32, 99);
        let val = fb.vec_splat(c99, TypeId::V128_I32);
        fb.vec_masked_store(ptr4, mask, val, 16);
        let unchanged = fb.load(base, TypeId::I32, 4);
        fb.ret(&[unchanged]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    // Active lane at +4 with align 16 MUST trap MisalignedAccess { align: 16 }
    assert!(matches!(
        interp.run(f_mload, &[InterpValue::bool_val(true)]),
        Err(InterpError::MisalignedAccess { align: 16, .. })
    ));
    assert!(matches!(
        interp.run(f_mstore, &[InterpValue::bool_val(true)]),
        Err(InterpError::MisalignedAccess { align: 16, .. })
    ));

    // All-zero mask at +4 with align 16 MUST suppress fault completely!
    assert_eq!(
        interp
            .run(f_mload, &[InterpValue::bool_val(false)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(36)]) // 4 lanes * 9
    );
    assert_eq!(
        interp
            .run(f_mstore, &[InterpValue::bool_val(false)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(5)])
    );
}

#[test]
fn msvc_catch_pad_populates_catch_object_slot_with_caught_exn_ptr() {
    let win = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(win);
    let throw = mb.declare_extern(
        "throw_exn",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::Win64),
    );
    let exn_obj = mb.add_data("exn_payload", 8, DataSection::Rodata, 42u64.to_le_bytes().to_vec());
    let f = mb.declare_function("test_catch_obj", vec![], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_cp = fb.create_block();
        let bb_cont = fb.create_block();

        fb.switch_to_block(bb0);
        let exn_slot = fb.create_slot(8, 8);
        let exn_slot_ptr = fb.addr_of_slot(exn_slot);
        let exn_p = fb.addr_of_data(exn_obj);
        let sel = fb.const_int(TypeId::I32, 1);
        let null_td = fb.const_zero(TypeId::PTR);
        let adj = fb.const_int(TypeId::I32, 8);
        fb.invoke(throw, &[exn_p, sel], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.ret(&[zero]);

        fb.switch_to_block(bb_cs);
        let (_, sw_tok) = fb.catch_switch(None, vec![bb_cp], None);

        fb.switch_to_block(bb_cp);
        let (_, cp_tok) = fb.catch_pad(sw_tok, &[null_td, adj, exn_slot_ptr]);
        let caught_ptr = fb.load(exn_slot_ptr, TypeId::PTR, 8);
        let payload = fb.load(caught_ptr, TypeId::I64, 8);
        fb.store(exn_slot_ptr, payload, 8);
        fb.catch_ret(cp_tok, bb_cont);

        fb.switch_to_block(bb_cont);
        let out = fb.load(exn_slot_ptr, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("SEH catch-object module must verify");
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    interp.register_extern("throw_exn", |_mem, args| {
        let InterpValue::Ptr(exn_ptr) = args[0] else {
            panic!("expected Ptr");
        };
        let selector = args[1].as_u64().unwrap() as i32;
        Ok(ExternAction::Unwind { exn_ptr, selector })
    });
    let out = interp.run(f, &[]).expect("catchpad must initialize exn_slot");
    assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(42)]));
}
