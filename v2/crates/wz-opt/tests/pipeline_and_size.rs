//! End-to-end `OptPipeline::for_level` integration, `-Os`/`-Oz` size discipline,
//! and differential interpreter fuzz tests across all `OptLevel`s.

use wz_ir::{
    BlockId, CallingConv, ExternAction, FuzzGenConfig, ICmpPred, InstFlags, InterpConfig,
    InterpError, InterpStatus, InterpValue, Interpreter, Linkage, ModuleBuilder, Opcode, Pointer,
    RandomIrGenerator, ShadowMemory, Signature, TypeId, ValueFlags, verify_module,
};
use wz_opt::passes::{
    GvnPass, InlinePass, InstCombinePass, LicmPass, SwitchLutPass, TailRecPass,
};
use wz_opt::pipeline::FunctionAnalysisCache;
use wz_opt::{
    AnalysisCache, ModulePass, OptLevel, OptPipeline, OptPipelineConfig, diff_check_module,
    diff_check_pass, diff_check_pipeline,
};
use wz_target::TargetSpec;

fn win64_target() -> TargetSpec {
    TargetSpec::parse("x86_64-pc-windows-msvc").unwrap()
}

fn total_live_insts(m: &wz_ir::Module) -> usize {
    m.functions
        .iter()
        .map(|f| {
            (0..f.blocks.len())
                .map(|bi| f.block_insts(BlockId::from_usize(bi)).count())
                .sum::<usize>()
        })
        .sum()
}

#[test]
fn full_pipeline_all_opt_levels_match_interpreter_on_256_fuzzed_modules() {
    let target = win64_target();
    let levels = [
        OptLevel::None,
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Aggressive,
        OptLevel::Size,
        OptLevel::MinSize,
    ];
    let interp_cfg = InterpConfig {
        step_fuel: 50_000,
        ..InterpConfig::default()
    };

    let ir_gen = RandomIrGenerator::new(FuzzGenConfig {
        target,
        ops_per_block: 10,
        ..FuzzGenConfig::default()
    });
    for seed in 0..256u64 {
        let (module, entry) = ir_gen.generate(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1),
        );
        if verify_module(&module).is_err() {
            continue;
        }
        let Some(entry_fn) = module.defined_func(entry) else {
            continue;
        };
        let args: Vec<InterpValue> = entry_fn
            .sig
            .params
            .iter()
            .enumerate()
            .filter_map(|(i, &ty)| match ty.int_bits() {
                Some(b) => Some(InterpValue::int(((seed as u128) + (i as u128) * 7) & 0xff, b)),
                None => InterpValue::zero_of(ty),
            })
            .collect();
        if args.len() != entry_fn.sig.params.len() {
            continue;
        }

        for level in levels {
            let mut pipe = OptPipeline::for_level(level, target);
            pipe.config_mut().verify_each = true;
            if let Err(err) = diff_check_pipeline(&module, &pipe, entry, &args, interp_cfg) {
                panic!(
                    "differential mismatch at seed={seed}, level={level:?}:\n{err}\n--- BEFORE ---\n{}",
                    wz_ir::print_module(&module)
                );
            }
        }
    }
}

#[test]
fn size_profile_reduces_ir_size_vs_o2_via_icf_and_switch_lut() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);

    // Build two identical address-significant functions with a dense 8-case constant switch.
    let mut build_switch_fn = |name: &str| {
        let fid = mb.declare_function(name, vec![TypeId::I32], vec![TypeId::I32], CallingConv::Win64);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let def_bb = fb.create_block();
        let merge = fb.create_block();
        let mut case_bbs = Vec::new();
        let mut cases = Vec::new();
        for k in 0..8u128 {
            let bb = fb.create_block();
            case_bbs.push(bb);
            cases.push((k, bb));
        }
        fb.switch_to_block(entry);
        let key = fb.param(0);
        fb.switch(key, def_bb, cases);

        let mut incs = Vec::new();
        for (i, &bb) in case_bbs.iter().enumerate() {
            fb.switch_to_block(bb);
            let v = fb.const_int(TypeId::I32, (i as u128) * 11 + 3);
            fb.jump(merge);
            incs.push((bb, v));
        }
        fb.switch_to_block(def_bb);
        let dv = fb.const_int(TypeId::I32, 999);
        fb.jump(merge);
        incs.push((def_bb, dv));

        fb.switch_to_block(merge);
        let (_, phi_val) = fb.phi(TypeId::I32, &incs);
        fb.ret(&[phi_val]);
        fb.finish();
        fid
    };

    let f1 = build_switch_fn("dup_switch_a");
    let f2 = build_switch_fn("dup_switch_b");

    // Also add an accumulator-recursive factorial-like sum function to test full pipeline synergy.
    let fsum = mb.declare_function("rec_sum", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fsum);
        let entry = fb.create_block();
        let base = fb.create_block();
        let step = fb.create_block();
        fb.switch_to_block(entry);
        let n = fb.param(0);
        let z = fb.const_int(TypeId::I64, 0);
        let is_zero = fb.icmp(ICmpPred::Eq, n, z);
        fb.branch(is_zero, base, step);
        fb.switch_to_block(base);
        fb.ret(&[z]);
        fb.switch_to_block(step);
        let one = fb.const_int(TypeId::I64, 1);
        let nm1 = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
        let sub = fb.call(fsum, &[nm1], TypeId::I64, None, None).unwrap();
        let total = fb.binop(Opcode::Add, InstFlags::NONE, n, sub);
        fb.ret(&[total]);
        fb.finish();
    }

    let mut m = mb.finish();
    // Mark both switch functions address-significant so -O2 keeps both while -Os folds f2 to a 1-inst TailCall thunk!
    m.functions[0].meta.address_significant = true;
    m.functions[1].meta.address_significant = true;
    verify_module(&m).expect("valid");

    let mut m_o2 = m.clone();
    let mut pipe_o2 = OptPipeline::for_level(OptLevel::Default, target);
    pipe_o2.config_mut().verify_each = true;
    pipe_o2.run_module(&mut m_o2, None).expect("-O2 run");

    let mut m_os = m.clone();
    let mut pipe_os = OptPipeline::for_level(OptLevel::Size, target);
    pipe_os.config_mut().verify_each = true;
    pipe_os.run_module(&mut m_os, None).expect("-Os run");

    assert!(
        total_live_insts(&m_os) < total_live_insts(&m_o2),
        "expected -Os ({}) to have fewer live IR insts than -O2 ({}) via bisimulation ICF",
        total_live_insts(&m_os),
        total_live_insts(&m_o2)
    );
    assert!(
        !m_os.data_objects.is_empty(),
        "expected SwitchLutPass to emit deduplicated .rodata LUT"
    );

    // Semantic equivalence on all 3 entry points under both -O2 and -Os.
    for k in [0u128, 3, 7, 99] {
        for fid in [f1, f2] {
            wz_opt::diff_check_module(&m, &m_o2, fid, &[InterpValue::i32(k as i32)], InterpConfig::default())
                .expect("-O2 switch parity");
            wz_opt::diff_check_module(&m, &m_os, fid, &[InterpValue::i32(k as i32)], InterpConfig::default())
                .expect("-Os switch parity");
        }
    }
    wz_opt::diff_check_module(&m, &m_os, fsum, &[InterpValue::i64(20)], InterpConfig::default())
        .expect("-Os rec_sum parity");
}

#[test]
fn instcombine_minmax_canonicalization_respects_live_uses_after_or_zero_fold() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "minmax_shared_cond",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let a = fb.param(0);
        let b = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);

        let zero = fb.const_zero(TypeId::I1);
        let c = fb.icmp(ICmpPred::Sle, a, b);
        let c_copy = fb.binop(Opcode::Or, InstFlags::NONE, c, zero);
        let mx = fb.select(c_copy, b, a);
        let ext = fb.cast(Opcode::ZExt, c_copy, TypeId::I64);
        let res = fb.add(mx, ext);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("valid pre-opt IR");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    for (va, vb, expected) in [(3i64, 5i64, 6i64), (5, 3, 5), (4, 4, 5)] {
        let args = [InterpValue::i64(va), InterpValue::i64(vb)];
        let after = diff_check_pass(
            &module,
            &InstCombinePass,
            fid,
            &args,
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("InstCombinePass must preserve shared icmp semantics");

        let pre_out = Interpreter::new(&module, InterpConfig::default())
            .run(fid, &args)
            .expect("pre-opt interp");
        let post_out = Interpreter::new(&after, InterpConfig::default())
            .run(fid, &args)
            .expect("post-opt interp");
        assert_eq!(
            pre_out.status,
            InterpStatus::Returned(vec![InterpValue::i64(expected)])
        );
        assert_eq!(
            post_out.status,
            InterpStatus::Returned(vec![InterpValue::i64(expected)])
        );
    }
}

#[test]
fn switch_lut_eq_chain_arbitrary_default_direct_dedicated_and_non_merge_phi() {
    let target = win64_target();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

    // Subcase A: c0 branches directly to merge, c3 falls through to merge with non-const param `x`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eq_chain_direct_c0_to_merge",
            vec![TypeId::I32, TypeId::I16],
            vec![TypeId::I16],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let x = fb.param(1);
            let c0 = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(c0);
            let k0 = fb.const_int(TypeId::I32, 0);
            let v0 = fb.const_int(TypeId::I16, 10);
            let eq0 = fb.icmp(ICmpPred::Eq, k, k0);
            fb.branch(eq0, merge, c1);

            fb.switch_to_block(c1);
            let k1 = fb.const_int(TypeId::I32, 1);
            let eq1 = fb.icmp(ICmpPred::Eq, k, k1);
            fb.branch(eq1, b1, c2);

            fb.switch_to_block(b1);
            let v1 = fb.const_int(TypeId::I16, 20);
            fb.jump(merge);

            fb.switch_to_block(c2);
            let k2 = fb.const_int(TypeId::I32, 2);
            let eq2 = fb.icmp(ICmpPred::Eq, k, k2);
            fb.branch(eq2, b2, c3);

            fb.switch_to_block(b2);
            let v2 = fb.const_int(TypeId::I16, 30);
            fb.jump(merge);

            fb.switch_to_block(c3);
            let k3 = fb.const_int(TypeId::I32, 3);
            let eq3 = fb.icmp(ICmpPred::Eq, k, k3);
            fb.branch(eq3, b3, merge);

            fb.switch_to_block(b3);
            let v3 = fb.const_int(TypeId::I16, 40);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(
                TypeId::I16,
                &[(c0, v0), (b1, v1), (b2, v2), (b3, v3), (c3, x)],
            );
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("valid subcase A pre-opt");

        let mut after = module.clone();
        let mut analyses = AnalysisCache::new();
        SwitchLutPass
            .run(&mut after, &cfg, &mut analyses, None)
            .expect("SwitchLutPass subcase A");
        verify_module(&after).expect("valid subcase A post-opt");
        assert!(
            !after.data_objects.is_empty(),
            "expected subcase A dense 4-case chain to lower to .rodata LUT"
        );

        for (kv, expected) in [(0, 10u128), (1, 20), (2, 30), (3, 40), (99, 77)] {
            let args = [InterpValue::i32(kv), InterpValue::int(77, 16)];
            diff_check_module(&module, &after, fid, &args, InterpConfig::default())
                .expect("subcase A parity");
            let out = Interpreter::new(&after, InterpConfig::default())
                .run(fid, &args)
                .expect("subcase A post-opt interp");
            assert_eq!(
                out.status,
                InterpStatus::Returned(vec![InterpValue::int(expected, 16)])
            );
        }
    }

    // Subcase B: dedicated block `b0` for case 0, c3 falls through directly to merge with param `x`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eq_chain_dedicated_b0_fallthrough_merge",
            vec![TypeId::I32, TypeId::I16],
            vec![TypeId::I16],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let x = fb.param(1);
            let c0 = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(c0);
            let k0 = fb.const_int(TypeId::I32, 0);
            let eq0 = fb.icmp(ICmpPred::Eq, k, k0);
            fb.branch(eq0, b0, c1);

            fb.switch_to_block(b0);
            let v0 = fb.const_int(TypeId::I16, 10);
            fb.jump(merge);

            fb.switch_to_block(c1);
            let k1 = fb.const_int(TypeId::I32, 1);
            let eq1 = fb.icmp(ICmpPred::Eq, k, k1);
            fb.branch(eq1, b1, c2);

            fb.switch_to_block(b1);
            let v1 = fb.const_int(TypeId::I16, 20);
            fb.jump(merge);

            fb.switch_to_block(c2);
            let k2 = fb.const_int(TypeId::I32, 2);
            let eq2 = fb.icmp(ICmpPred::Eq, k, k2);
            fb.branch(eq2, b2, c3);

            fb.switch_to_block(b2);
            let v2 = fb.const_int(TypeId::I16, 30);
            fb.jump(merge);

            fb.switch_to_block(c3);
            let k3 = fb.const_int(TypeId::I32, 3);
            let eq3 = fb.icmp(ICmpPred::Eq, k, k3);
            fb.branch(eq3, b3, merge);

            fb.switch_to_block(b3);
            let v3 = fb.const_int(TypeId::I16, 40);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(
                TypeId::I16,
                &[(b0, v0), (b1, v1), (b2, v2), (b3, v3), (c3, x)],
            );
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("valid subcase B pre-opt");

        let mut after = module.clone();
        let mut analyses = AnalysisCache::new();
        SwitchLutPass
            .run(&mut after, &cfg, &mut analyses, None)
            .expect("SwitchLutPass subcase B");
        verify_module(&after).expect("valid subcase B post-opt");
        assert!(
            !after.data_objects.is_empty(),
            "expected subcase B dense 4-case chain to lower to .rodata LUT"
        );

        for (kv, expected) in [(0, 10u128), (1, 20), (2, 30), (3, 40), (99, 77)] {
            let args = [InterpValue::i32(kv), InterpValue::int(77, 16)];
            diff_check_module(&module, &after, fid, &args, InterpConfig::default())
                .expect("subcase B parity");
            let out = Interpreter::new(&after, InterpConfig::default())
                .run(fid, &args)
                .expect("subcase B post-opt interp");
            assert_eq!(
                out.status,
                InterpStatus::Returned(vec![InterpValue::int(expected, 16)])
            );
        }
    }

    // Subcase C: non-merge Phi-bearing `default_bb` referencing `c3` and another pred `entry`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eq_chain_non_merge_phi_default",
            vec![TypeId::I1, TypeId::I32, TypeId::I16, TypeId::I16],
            vec![TypeId::I16],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            let fast_def = fb.param(0);
            let k = fb.param(1);
            let x = fb.param(2);
            let y = fb.param(3);

            let entry = fb.create_block();
            let c0 = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let merge = fb.create_block();
            let default_bb = fb.create_block();

            fb.switch_to_block(entry);
            fb.branch(fast_def, default_bb, c0);

            fb.switch_to_block(c0);
            let k0 = fb.const_int(TypeId::I32, 0);
            let eq0 = fb.icmp(ICmpPred::Eq, k, k0);
            fb.branch(eq0, b0, c1);

            fb.switch_to_block(b0);
            let v0 = fb.const_int(TypeId::I16, 10);
            fb.jump(merge);

            fb.switch_to_block(c1);
            let k1 = fb.const_int(TypeId::I32, 1);
            let eq1 = fb.icmp(ICmpPred::Eq, k, k1);
            fb.branch(eq1, b1, c2);

            fb.switch_to_block(b1);
            let v1 = fb.const_int(TypeId::I16, 20);
            fb.jump(merge);

            fb.switch_to_block(c2);
            let k2 = fb.const_int(TypeId::I32, 2);
            let eq2 = fb.icmp(ICmpPred::Eq, k, k2);
            fb.branch(eq2, b2, c3);

            fb.switch_to_block(b2);
            let v2 = fb.const_int(TypeId::I16, 30);
            fb.jump(merge);

            fb.switch_to_block(c3);
            let k3 = fb.const_int(TypeId::I32, 3);
            let eq3 = fb.icmp(ICmpPred::Eq, k, k3);
            fb.branch(eq3, b3, default_bb);

            fb.switch_to_block(b3);
            let v3 = fb.const_int(TypeId::I16, 40);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I16, &[(b0, v0), (b1, v1), (b2, v2), (b3, v3)]);
            fb.ret(&[res]);

            fb.switch_to_block(default_bb);
            let (_, def_phi) = fb.phi(TypeId::I16, &[(entry, y), (c3, x)]);
            let one = fb.const_int(TypeId::I16, 1);
            let inc = fb.add(def_phi, one);
            fb.ret(&[inc]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("valid subcase C pre-opt");

        let mut after = module.clone();
        let mut analyses = AnalysisCache::new();
        SwitchLutPass
            .run(&mut after, &cfg, &mut analyses, None)
            .expect("SwitchLutPass subcase C");
        verify_module(&after).expect("valid subcase C post-opt");
        assert!(
            !after.data_objects.is_empty(),
            "expected subcase C dense 4-case chain to lower to .rodata LUT"
        );

        let cases = [
            (true, 0, 77u128, 50u128, 51u128),
            (false, 0, 77, 50, 10),
            (false, 2, 77, 50, 30),
            (false, 99, 77, 50, 78),
        ];
        for (fd, kv, xv, yv, expected) in cases {
            let args = [
                InterpValue::bool_val(fd),
                InterpValue::i32(kv),
                InterpValue::int(xv, 16),
                InterpValue::int(yv, 16),
            ];
            diff_check_module(&module, &after, fid, &args, InterpConfig::default())
                .expect("subcase C parity");
            let out = Interpreter::new(&after, InterpConfig::default())
                .run(fid, &args)
                .expect("subcase C post-opt interp");
            assert_eq!(
                out.status,
                InterpStatus::Returned(vec![InterpValue::int(expected, 16)])
            );
        }
    }
}

#[test]
fn licm_diamond_throw_blocks_hoisting_fptosi_nan() {
    fn throw_unwind(
        _mem: &mut ShadowMemory,
        _args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        Ok(ExternAction::Unwind {
            exn_ptr: Pointer::NULL,
            selector: 1,
        })
    }

    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let throw_fn = mb.declare_extern(
        "extern_throw",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function(
        "licm_diamond_fptosi",
        vec![TypeId::I1, TypeId::F64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    let (pre, hdr, left, right, join, exit_bb);
    {
        let mut fb = mb.build_function(fid);
        let cond = fb.param(0);
        let f = fb.param(1);
        let n = fb.param(2);

        pre = fb.create_block();
        hdr = fb.create_block();
        left = fb.create_block();
        right = fb.create_block();
        join = fb.create_block();
        exit_bb = fb.create_block();

        fb.switch_to_block(pre);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(pre, zero)]);
        let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(pre, zero)]);
        fb.branch(cond, left, right);

        fb.switch_to_block(left);
        fb.call(throw_fn, &[], TypeId::VOID, None, None);
        fb.jump(join);

        fb.switch_to_block(right);
        fb.jump(join);

        fb.switch_to_block(join);
        let conv = fb.cast(Opcode::FPToSI, f, TypeId::I64);
        let next_acc = fb.add(acc_phi, conv);
        let next_i = fb.add(i_phi, one);
        let more = fb.icmp(ICmpPred::Ult, next_i, n);
        fb.add_phi_incoming(i_phi_id, join, next_i);
        fb.add_phi_incoming(acc_phi_id, join, next_acc);
        fb.branch(more, hdr, exit_bb);

        fb.switch_to_block(exit_bb);
        fb.ret(&[next_acc]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("valid LICM diamond pre-opt");

    let mut after = module.clone();
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    cfg.verify_each = true;
    let mut fcache = FunctionAnalysisCache::new();
    OptPipeline::run_single_function_pass(&LicmPass, &mut after, fid, &cfg, &mut fcache)
        .expect("LicmPass run");

    let f_after = after.defined_func(fid).unwrap();
    let pre_fptosi = f_after
        .block_insts(pre)
        .filter(|&iid| f_after.insts[iid.index()].op == Opcode::FPToSI)
        .count();
    let join_fptosi = f_after
        .block_insts(join)
        .filter(|&iid| f_after.insts[iid.index()].op == Opcode::FPToSI)
        .count();
    assert_eq!(pre_fptosi, 0, "FPToSI must NOT be hoisted past diamond throw");
    assert_eq!(join_fptosi, 1, "FPToSI must remain inside join block");

    let nan_args = [
        InterpValue::bool_val(true),
        InterpValue::f64(f64::NAN),
        InterpValue::i64(1),
    ];
    let mut pre_interp = Interpreter::new(&module, InterpConfig::default());
    pre_interp.register_extern("extern_throw", throw_unwind);
    let pre_out = pre_interp
        .run(fid, &nan_args)
        .expect("pre-opt must unwind cleanly");

    let mut post_interp = Interpreter::new(&after, InterpConfig::default());
    post_interp.register_extern("extern_throw", throw_unwind);
    let post_out = post_interp
        .run(fid, &nan_args)
        .expect("post-opt must unwind cleanly instead of trapping on NaN");

    assert_eq!(
        pre_out.status,
        InterpStatus::Unwound {
            exn_ptr: Pointer::NULL,
            selector: 1
        }
    );
    assert_eq!(post_out.status, pre_out.status);

    let ok_args = [
        InterpValue::bool_val(false),
        InterpValue::f64(3.0),
        InterpValue::i64(4),
    ];
    let mut post_ok = Interpreter::new(&after, InterpConfig::default());
    post_ok.register_extern("extern_throw", throw_unwind);
    let ok_out = post_ok.run(fid, &ok_args).expect("normal execution");
    assert_eq!(
        ok_out.status,
        InterpStatus::Returned(vec![InterpValue::i64(12)])
    );
}

#[test]
fn gvn_select_of_noalias_param_does_not_forward_stale_store() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "gvn_noalias_select",
        vec![TypeId::I1, TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let cond = fb.param(0);
        let p0 = fb.param(1);
        let p2 = fb.param(2);
        fb.add_value_flags(p0, ValueFlags::NO_ALIAS);

        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p1 = fb.select(cond, p0, p2);
        let c10 = fb.const_int(TypeId::I64, 10);
        let c20 = fb.const_int(TypeId::I64, 20);
        fb.store(p0, c10, 8);
        fb.store(p1, c20, 8);
        let loaded = fb.load(p0, TypeId::I64, 8);
        fb.ret(&[loaded]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("valid GVN pre-opt");

    let mut after = module.clone();
    let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    cfg.verify_each = true;
    let mut fcache = FunctionAnalysisCache::new();
    OptPipeline::run_single_function_pass(&GvnPass, &mut after, fid, &cfg, &mut fcache)
        .expect("GvnPass run");

    for (cond, expected) in [(true, 20i64), (false, 10i64)] {
        let mut pre_interp = Interpreter::new(&module, InterpConfig::default());
        let pre_p0 = pre_interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
        let pre_p2 = pre_interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
        let pre_out = pre_interp
            .run(
                fid,
                &[
                    InterpValue::bool_val(cond),
                    InterpValue::Ptr(pre_p0),
                    InterpValue::Ptr(pre_p2),
                ],
            )
            .expect("pre-opt interp");

        let mut post_interp = Interpreter::new(&after, InterpConfig::default());
        let post_p0 = post_interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
        let post_p2 = post_interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
        let post_out = post_interp
            .run(
                fid,
                &[
                    InterpValue::bool_val(cond),
                    InterpValue::Ptr(post_p0),
                    InterpValue::Ptr(post_p2),
                ],
            )
            .expect("post-opt interp");

        assert_eq!(
            pre_out.status,
            InterpStatus::Returned(vec![InterpValue::i64(expected)])
        );
        assert_eq!(
            post_out.status,
            InterpStatus::Returned(vec![InterpValue::i64(expected)])
        );
    }
}

#[test]
fn tail_rec_skips_loop_conversion_for_killed_born_live_slot() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "tail_rec_born_live_slot",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(fid);
        let n = fb.param(0);
        let slot = fb.create_slot(8, 8);
        let entry = fb.create_block();
        let base = fb.create_block();
        let step = fb.create_block();

        fb.switch_to_block(entry);
        let ptr = fb.addr_of_slot(slot);
        let c42 = fb.const_int(TypeId::I64, 42);
        fb.store(ptr, c42, 8);
        let val = fb.load(ptr, TypeId::I64, 8);
        fb.lifetime_end(slot);
        let zero = fb.const_zero(TypeId::I64);
        let is_zero = fb.icmp(ICmpPred::Eq, n, zero);
        fb.branch(is_zero, base, step);

        fb.switch_to_block(base);
        fb.ret(&[val]);

        fb.switch_to_block(step);
        let one = fb.const_int(TypeId::I64, 1);
        let nm1 = fb.sub(n, one);
        let rec = fb.call(fid, &[nm1], TypeId::I64, None, None).unwrap();
        fb.ret(&[rec]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("valid TailRec pre-opt");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    for n_val in [0i64, 1, 3] {
        let args = [InterpValue::i64(n_val)];
        let after = diff_check_pass(
            &module,
            &TailRecPass,
            fid,
            &args,
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("TailRecPass must not cause DeadSlotAccess/UseAfterFree on born-live slot");

        let out = Interpreter::new(&after, InterpConfig::default())
            .run(fid, &args)
            .expect("post-opt interp");
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::i64(42)])
        );
    }
}

#[test]
fn inline_rejects_interposable_weak_any_and_linkonce_any_callees() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let weak_id = mb.declare_function(
        "callee_weak_any",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(weak_id);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let one = fb.const_int(TypeId::I64, 1);
        let r = fb.add(x, one);
        fb.ret(&[r]);
        fb.finish();
    }

    let linkonce_id = mb.declare_function(
        "callee_linkonce_any",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(linkonce_id);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let two = fb.const_int(TypeId::I64, 2);
        let r = fb.add(x, two);
        fb.ret(&[r]);
        fb.finish();
    }

    let caller_id = mb.declare_function(
        "caller_interposable",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(caller_id);
        let x = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let a = fb.call(weak_id, &[x], TypeId::I64, None, None).unwrap();
        let b = fb.call(linkonce_id, &[a], TypeId::I64, None, None).unwrap();
        fb.ret(&[b]);
        fb.finish();
    }

    let mut module = mb.finish();
    module.defined_func_mut(weak_id).unwrap().meta.linkage = Linkage::WeakAny;
    module.defined_func_mut(weak_id).unwrap().meta.always_inline = true;
    module.defined_func_mut(linkonce_id).unwrap().meta.linkage = Linkage::LinkOnceAny;
    module
        .defined_func_mut(linkonce_id)
        .unwrap()
        .meta
        .always_inline = true;
    verify_module(&module).expect("valid inline pre-opt");

    let mut after = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut analyses = AnalysisCache::new();
    InlinePass
        .run(&mut after, &cfg, &mut analyses, None)
        .expect("InlinePass run");
    verify_module(&after).expect("valid inline post-opt");

    let caller_after = after.defined_func(caller_id).unwrap();
    let call_count: usize = (0..caller_after.blocks.len())
        .map(|bi| {
            caller_after
                .block_insts(BlockId::from_usize(bi))
                .filter(|&iid| caller_after.insts[iid.index()].op == Opcode::Call)
                .count()
        })
        .sum();
    assert_eq!(
        call_count, 2,
        "InlinePass must NOT inline WeakAny or LinkOnceAny callees"
    );

    let args = [InterpValue::i64(10)];
    diff_check_module(&module, &after, caller_id, &args, InterpConfig::default())
        .expect("inline interposable parity");
    let out = Interpreter::new(&after, InterpConfig::default())
        .run(caller_id, &args)
        .expect("inline post-opt interp");
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(13)])
    );
}

#[test]
fn multiversion_x86_creates_v3_clone_and_falls_back_in_interp() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let data: Vec<u8> = (0..300u32).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    let data_id = mb.add_data("mv_bytes", 1, wz_ir::DataSection::Rodata, data.clone());

    let sum_fn = mb.declare_function(
        "byte_sum_mv",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(sum_fn);
        fb.func_mut().meta.no_inline = true;
        let entry = fb.create_block();
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let len = fb.param(1);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let has_any = fb.icmp(ICmpPred::Ugt, len, zero);
        fb.branch(has_any, ph, exit);

        fb.switch_to_block(ph);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let p = fb.ptr_offset(ptr, i_phi);
        let b = fb.load(p, TypeId::I8, 1);
        let bw = fb.cast(Opcode::ZExt, b, TypeId::I64);
        let a_next = fb.binop(Opcode::Add, InstFlags::NONE, a_phi, bw);
        let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
        let cont = fb.icmp(ICmpPred::Ult, i_next, len);
        fb.add_phi_incoming(i_id, hdr, i_next);
        fb.add_phi_incoming(a_id, hdr, a_next);
        fb.branch(cont, hdr, exit);

        fb.switch_to_block(exit);
        let (_, ret_v) = fb.phi(TypeId::I64, &[(entry, zero), (hdr, a_next)]);
        fb.ret(&[ret_v]);
        fb.finish();
    }

    let driver = mb.declare_function(
        "driver_mv",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(driver);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let len = fb.param(0);
        let ptr = fb.addr_of_data(data_id);
        let r = fb.call(sum_fn, &[ptr, len], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    // Regression: `BisimulationIcfPass` must never merge `__wz_x86_64_v3_probe`
    // (whose IR body is a dummy `return 1`) with user `() -> i32 { 1 }` functions.
    let ext_one = mb.declare_function("user_ext_one", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(ext_one);
        fb.func_mut().meta.address_significant = false;
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let one = fb.const_int(TypeId::I32, 1);
        fb.ret(&[one]);
        fb.finish();
    }
    let priv_one = mb.declare_function("user_priv_one", vec![], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(priv_one);
        fb.func_mut().meta.linkage = Linkage::Private;
        fb.func_mut().meta.address_significant = false;
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let one = fb.const_int(TypeId::I32, 1);
        fb.ret(&[one]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("valid multiversion pre-opt");

    let mut after = module.clone();
    let mut pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
    pipe.config_mut().verify_each = true;
    pipe.run_module(&mut after, None)
        .expect("O3 pipeline with multiversion");
    verify_module(&after).expect("valid multiversion post-opt");

    assert!(
        after.functions.iter().any(|f| f.name == "byte_sum_mv.__wz_v3"),
        "expected internal x86-64-v3 clone"
    );
    assert!(
        after.functions.iter().any(|f| f.name == "byte_sum_mv.__wz_v2"),
        "expected internal tier-2 sse41_ssse3 clone"
    );
    let v2 = after
        .functions
        .iter()
        .find(|f| f.name == "byte_sum_mv.__wz_v2")
        .unwrap();
    assert!(
        matches!(
            v2.meta.target_features,
            wz_target::CpuFeatures::X86_64(f) if f.supports_sse41_ssse3() && !f.supports_avx2()
        ),
        "v2 clone must carry sse41_ssse3 target features without AVX2"
    );
    assert!(
        after
            .data_objects
            .iter()
            .any(|d| d.name == "__wz_x86_64_v3_state"),
        "expected module-local dispatch cache global"
    );
    let probe_fn = after
        .functions
        .iter()
        .find(|f| f.name == "__wz_x86_64_v3_probe")
        .expect("expected CPUID probe helper preserved across ICF");
    assert!(
        after.aliases.iter().all(|a| a.target != probe_fn.id),
        "ICF must never alias user functions onto __wz_x86_64_v3_probe"
    );
    assert!(
        after.functions.iter().any(|f| f.name == "user_ext_one"),
        "user_ext_one must survive ICF distinct from __wz_x86_64_v3_probe"
    );
    let v3 = after
        .functions
        .iter()
        .find(|f| f.name == "byte_sum_mv.__wz_v3")
        .unwrap();
    assert!(
        matches!(
            v3.meta.target_features,
            wz_target::CpuFeatures::X86_64(f) if f.supports_avx2()
        ),
        "v3 clone must carry AVX2 target features"
    );
    let has_sad = (0..v3.blocks.len()).any(|bi| {
        v3.block_insts(BlockId::from_usize(bi))
            .any(|iid| v3.insts[iid.index()].op == Opcode::VecSadZero)
    });
    assert!(has_sad, "v3 clone should vectorize byte sum with VecSadZero");

    for len in [0usize, 1, 15, 16, 63, 64, 127, 128, 300] {
        let exp: i64 = data[..len].iter().map(|&b| i64::from(b)).sum();
        let out = Interpreter::new(&after, InterpConfig::default())
            .run(driver, &[InterpValue::i64(len as i64)])
            .expect("multiversion interp");
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::i64(exp)]),
            "mismatch at len={len}"
        );
    }
}
