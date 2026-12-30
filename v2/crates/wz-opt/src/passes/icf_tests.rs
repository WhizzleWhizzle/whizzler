use wz_ir::{
    CallingConv, FunctionMeta, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
    Linkage, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId, verify_module,
};
use wz_target::OptLevel;

use super::*;
use crate::pipeline::{OptPipeline, OptPipelineConfig};

fn test_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

fn build_add_const_fn(
    mb: &mut ModuleBuilder,
    name: &str,
    addend: u128,
    address_significant: bool,
    linkage: Linkage,
) -> FuncId {
    let mut meta = FunctionMeta::new(test_target().features);
    meta.address_significant = address_significant;
    meta.linkage = linkage;
    let fid = mb.declare_function_with_meta(
        name,
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        meta,
    );
    let mut fb = mb.build_function(fid);
    let x = fb.param(0);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let c = fb.const_int(TypeId::I64, addend);
    let sum = fb.add(x, c);
    fb.ret(&[sum]);
    fb.finish();
    fid
}

#[test]
fn unnamed_addr_duplicates_removed_with_zero_byte_alias() {
    let mut mb = ModuleBuilder::new(test_target());
    let f1 = build_add_const_fn(&mut mb, "vec_usize_len", 7, false, Linkage::External);
    let f2 = build_add_const_fn(&mut mb, "vec_u8ptr_len", 7, false, Linkage::External);
    let main_id = mb.declare_function("main", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(main_id);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let r1 = fb.call(f1, &[x], TypeId::I64, None, None);
        let r2 = fb.call(f2, &[r1.unwrap()], TypeId::I64, None, None);
        fb.ret(&[r2.unwrap()]);
        fb.finish();
    }
    // Also attach a DataReloc referencing `f2` to verify reloc remapping.
    let vtable = mb.add_data("vtable", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
    mb.add_data_reloc(vtable, 0, GlobalRef::Func(f2), 0);

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // `vec_u8ptr_len` removed and aliased to `vec_usize_len` with zero body bytes!
    assert_eq!(module.functions.len(), 2);
    let alias = module.find_alias_by_name("vec_u8ptr_len").unwrap();
    let canon = module.find_func_by_name("vec_usize_len").unwrap();
    assert_eq!(alias.target, canon);
    assert_eq!(alias.linkage, Linkage::External);
    assert_eq!(module.data_objects[0].relocs[0].target, GlobalRef::Func(canon));

    // Execute `main(10)` -> `(10 + 7) + 7 == 24`.
    let new_main = module.find_func_by_name("main").unwrap();
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let out = interp.run(new_main, &[InterpValue::int(10, 64)]).unwrap();
    assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::int(24, 64)]));
}

#[test]
fn address_significant_folds_to_tailcall_thunk_under_os_and_untouched_under_o2() {
    let mut mb = ModuleBuilder::new(test_target());
    let f1 = build_add_const_fn(&mut mb, "fn_a", 42, true, Linkage::External);
    let f2 = build_add_const_fn(&mut mb, "fn_b", 42, true, Linkage::External);
    // Caller compares `&fn_a != &fn_b` and also calls both.
    let check = mb.declare_function("check", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(check);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pa = fb.addr_of_func(f1);
        let pb = fb.addr_of_func(f2);
        let neq = fb.icmp(ICmpPred::Ne, pa, pb);
        let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
        let r2 = fb.call(f2, &[x], TypeId::I64, None, None);
        let out = fb.add(r2.unwrap(), neq64);
        fb.ret(&[out]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    // Under -O2: address_significant duplicates MUST remain untouched.
    {
        let mut m_o2 = module.clone();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut m_o2, None).unwrap();
        let fn_b = m_o2.defined_func(f2).unwrap();
        assert_eq!(fn_b.block_insts(BlockId::new(0)).count(), 3);
    }

    // Under -Os: fn_b becomes a 1-instruction `TailCall(fn_a)` thunk, preserving `&fn_a != &fn_b`!
    {
        let mut m_os = module.clone();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut m_os, None).unwrap();
        verify_module(&m_os).unwrap();

        let fn_b = m_os.defined_func(f2).unwrap();
        let insts: Vec<_> = fn_b.block_insts(BlockId::new(0)).collect();
        assert_eq!(insts.len(), 1);
        assert_eq!(fn_b.insts[insts[0].index()].op, Opcode::TailCall);

        let mut interp = Interpreter::new(&m_os, InterpConfig::default());
        let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
        // 10 + 42 + 1 (since &fn_a != &fn_b) == 53!
        assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::int(53, 64)]));
    }
}

#[test]
fn mutually_recursive_identical_sccs_fold_soundly() {
    let mut mb = ModuleBuilder::new(test_target());
    let mut meta = FunctionMeta::new(test_target().features);
    meta.address_significant = false;
    meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

    let even_a = mb.declare_function_with_meta("even_a", sig.clone(), meta.clone());
    let odd_a = mb.declare_function_with_meta("odd_a", sig.clone(), meta.clone());
    let even_b = mb.declare_function_with_meta("even_b", sig.clone(), meta.clone());
    let odd_b = mb.declare_function_with_meta("odd_b", sig.clone(), meta);

    let build_parity = |mb: &mut ModuleBuilder, self_id: FuncId, other_id: FuncId, base_ret: u128| {
        let mut fb = mb.build_function(self_id);
        let n = fb.param(0);
        let entry = fb.create_block();
        let base = fb.create_block();
        let rec = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_zero = fb.icmp(ICmpPred::Eq, n, zero);
        fb.branch(is_zero, base, rec);

        fb.switch_to_block(base);
        let r = fb.const_int(TypeId::I64, base_ret);
        fb.ret(&[r]);

        fb.switch_to_block(rec);
        let one = fb.const_int(TypeId::I64, 1);
        let nm1 = fb.sub(n, one);
        fb.tail_call(other_id, &[nm1], None);
        fb.finish();
    };

    build_parity(&mut mb, even_a, odd_a, 1);
    build_parity(&mut mb, odd_a, even_a, 0);
    build_parity(&mut mb, even_b, odd_b, 1);
    build_parity(&mut mb, odd_b, even_b, 0);

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // Both `even_b` -> `even_a` and `odd_b` -> `odd_a` must fold!
    assert_eq!(module.functions.len(), 2);
    assert_eq!(module.aliases.len(), 2);
    let new_even = module.find_func_by_name("even_a").unwrap();
    let new_odd = module.find_func_by_name("odd_a").unwrap();
    assert_eq!(module.find_alias_by_name("even_b").unwrap().target, new_even);
    assert_eq!(module.find_alias_by_name("odd_b").unwrap().target, new_odd);

    let mut interp = Interpreter::new(&module, InterpConfig::default());
    assert_eq!(
        interp.run(new_even, &[InterpValue::int(6, 64)]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::int(1, 64)])
    );
    assert_eq!(
        interp.run(new_even, &[InterpValue::int(7, 64)]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::int(0, 64)])
    );
}

#[test]
fn non_bisimilar_callee_chains_never_fold() {
    let mut mb = ModuleBuilder::new(test_target());
    let leaf1 = build_add_const_fn(&mut mb, "leaf1", 1, false, Linkage::Internal);
    let leaf2 = build_add_const_fn(&mut mb, "leaf2", 2, false, Linkage::Internal);

    let build_wrapper = |mb: &mut ModuleBuilder, name: &str, callee: FuncId| {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = false;
        meta.linkage = Linkage::External;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.tail_call(callee, &[x], None);
        fb.finish();
        fid
    };

    let _w1 = build_wrapper(&mut mb, "wrap1", leaf1);
    let _w2 = build_wrapper(&mut mb, "wrap2", leaf2);
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // Phase 2 refinement must split `wrap1` and `wrap2` because `leaf1 != leaf2`.
    assert_eq!(module.functions.len(), 4);
    assert_eq!(module.aliases.len(), 0);
}

#[test]
fn weak_any_naked_and_distinct_cpu_features_never_fold() {
    let mut mb = ModuleBuilder::new(test_target());
    // WeakAny pair: interposable, must NOT fold.
    let _w1 = build_add_const_fn(&mut mb, "weak1", 5, false, Linkage::WeakAny);
    let _w2 = build_add_const_fn(&mut mb, "weak2", 5, false, Linkage::WeakAny);

    // Distinct CpuFeatures pair (v1 baseline vs v3 AVX2): must NOT fold.
    let mut meta_v3 = FunctionMeta::new(CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3()));
    meta_v3.address_significant = false;
    meta_v3.linkage = Linkage::External;
    let _f_base = build_add_const_fn(&mut mb, "feat_base", 9, false, Linkage::External);
    let f_v3 = mb.declare_function_with_meta(
        "feat_v3",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        meta_v3,
    );
    {
        let mut fb = mb.build_function(f_v3);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c = fb.const_int(TypeId::I64, 9);
        let sum = fb.add(x, c);
        fb.ret(&[sum]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::MinSize, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    assert_eq!(module.functions.len(), 4);
    assert_eq!(module.aliases.len(), 0);
}

#[test]
fn address_taking_wrappers_of_distinct_addr_sig_targets_do_not_fold() {
    let mut mb = ModuleBuilder::new(test_target());
    let h1 = build_add_const_fn(&mut mb, "h1", 11, true, Linkage::External);
    let h2 = build_add_const_fn(&mut mb, "h2", 11, true, Linkage::External);

    let build_get_ptr = |mb: &mut ModuleBuilder, name: &str, target: FuncId| {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = false;
        meta.linkage = Linkage::External;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_func(target);
        fb.ret(&[p]);
        fb.finish();
        fid
    };
    let _g1 = build_get_ptr(&mut mb, "get_h1", h1);
    let _g2 = build_get_ptr(&mut mb, "get_h2", h2);

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // `h2` folds to a 1-inst TailCall thunk, while `get_h1` and `get_h2` MUST NOT fold
    // because `&h1` and `&h2` have distinct observable function addresses!
    assert_eq!(module.functions.len(), 4);
    assert_eq!(module.aliases.len(), 0);
    let h2_fn = module.defined_func(h2).unwrap();
    assert_eq!(h2_fn.block_insts(BlockId::new(0)).count(), 1);
}

#[test]
fn parallel_icf_phase1_is_bit_identical_to_single_thread_and_thunks_preserve_effects() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    // 48 functions: 16 duplicate pairs (!address_significant) + 8 address_significant pairs.
    for g in 0..16u128 {
        let _a = build_add_const_fn(&mut mb, &format!("u_a_{g}"), g + 1, false, Linkage::Internal);
        let _b = build_add_const_fn(&mut mb, &format!("u_b_{g}"), g + 1, false, Linkage::Internal);
    }
    for g in 0..8u128 {
        let _a = build_add_const_fn(&mut mb, &format!("s_a_{g}"), g + 100, true, Linkage::External);
        let _b = build_add_const_fn(&mut mb, &format!("s_b_{g}"), g + 100, true, Linkage::External);
    }
    let base = mb.finish();
    assert_eq!(base.functions.len(), 48);

    for level in [OptLevel::Size, OptLevel::Aggressive] {
        let mut m1 = base.clone();
        let mut p1 = OptPipeline::empty(
            OptPipelineConfig::for_level(level, target).with_threads(1),
        );
        p1.add_module_pass(BisimulationIcfPass);
        p1.run_module(&mut m1, None).unwrap();
        verify_module(&m1).unwrap();

        let mut m4 = base.clone();
        let mut p4 = OptPipeline::empty(
            OptPipelineConfig::for_level(level, target).with_threads(4),
        );
        p4.add_module_pass(BisimulationIcfPass);
        p4.run_module(&mut m4, None).unwrap();
        verify_module(&m4).unwrap();

        assert_eq!(m1, m4, "ICF with threads=4 must be bit-identical to threads=1 ({level:?})");
        assert_eq!(m4.functions.len(), 32, "16 unnamed duplicates must fold away");
    }

    // Thunks-only folding (remove_map empty) must return PreservedAnalyses::EFFECTS.
    let mut mb_thunks = ModuleBuilder::new(target);
    let _t1 = build_add_const_fn(&mut mb_thunks, "t1", 77, true, Linkage::External);
    let _t2 = build_add_const_fn(&mut mb_thunks, "t2", 77, true, Linkage::External);
    let mut m_thunks = mb_thunks.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);
    let mut cache = AnalysisCache::new();
    let preserved = BisimulationIcfPass
        .run(&mut m_thunks, &cfg, &mut cache, None)
        .unwrap();
    assert_eq!(
        preserved,
        PreservedAnalyses::EFFECTS,
        "thunks-only ICF must preserve EFFECTS"
    );
}

#[test]
fn internal_addr_sig_non_addr_taken_merges_at_o2_and_o3() {
    for level in [OptLevel::Default, OptLevel::Aggressive] {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(&mut mb, "priv_a", 13, true, Linkage::Internal);
        let f2 = build_add_const_fn(&mut mb, "priv_b", 13, true, Linkage::Internal);
        let main_id = mb.declare_function(
            "main",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(main_id);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r1 = fb.call(f1, &[x], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(f2, &[r1], TypeId::I64, None, None).unwrap();
            fb.ret(&[r2]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(level, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            2,
            "unobserved Internal addr_sig duplicates must merge at {level:?}"
        );
        assert!(module.aliases.is_empty());

        let new_main = module.find_func_by_name("main").unwrap();
        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(new_main, &[InterpValue::int(4, 64)]).unwrap();
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::int(30, 64)])
        );
    }
}

#[test]
fn internal_addr_sig_addr_taken_same_rust_base_merges_at_o3() {
    let mut mb = ModuleBuilder::new(test_target());
    let f1 = build_add_const_fn(
        &mut mb,
        "_RNvCs123_4test3foo__wzm0_f1",
        21,
        true,
        Linkage::Internal,
    );
    let f2 = build_add_const_fn(
        &mut mb,
        "_RNvCs123_4test3foo__wzm2_f5",
        21,
        true,
        Linkage::Internal,
    );
    let f3 = build_add_const_fn(
        &mut mb,
        "_RNvCs123_4test3foo__wzs1_f9",
        21,
        true,
        Linkage::Internal,
    );
    // Distinct Rust base name (must NOT merge with `foo` when address-taken at -O3).
    let f_other = build_add_const_fn(
        &mut mb,
        "_RNvCs123_4test3bar__wzm3_f2",
        21,
        true,
        Linkage::Internal,
    );
    let check = mb.declare_function(
        "check",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(check);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p1 = fb.addr_of_func(f1);
        let p2 = fb.addr_of_func(f2);
        let p3 = fb.addr_of_func(f3);
        let po = fb.addr_of_func(f_other);
        let same_12 = fb.icmp(ICmpPred::Eq, p1, p2);
        let same_13 = fb.icmp(ICmpPred::Eq, p1, p3);
        let diff_other = fb.icmp(ICmpPred::Ne, p1, po);
        let b1 = fb.cast(Opcode::ZExt, same_12, TypeId::I64);
        let b2 = fb.cast(Opcode::ZExt, same_13, TypeId::I64);
        let b3 = fb.cast(Opcode::ZExt, diff_other, TypeId::I64);
        let r = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
        let s1 = fb.add(r, b1);
        let s2 = fb.add(s1, b2);
        let s3 = fb.add(s2, b3);
        fb.ret(&[s3]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // `f1`, `f2`, `f3` merge into 1; `f_other` and `check` remain (3 total).
    assert_eq!(module.functions.len(), 3);
    let new_check = module.find_func_by_name("check").unwrap();
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let out = interp.run(new_check, &[InterpValue::int(10, 64)]).unwrap();
    // (10 + 21) + 1 (same_12) + 1 (same_13) + 1 (diff_other) == 34.
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::int(34, 64)])
    );
}

#[test]
fn internal_addr_sig_addr_taken_distinct_names_do_not_merge_at_o3() {
    let mut mb = ModuleBuilder::new(test_target());
    let f1 = build_add_const_fn(&mut mb, "fn_a", 42, true, Linkage::Internal);
    let f2 = build_add_const_fn(&mut mb, "fn_b", 42, true, Linkage::Internal);
    let check = mb.declare_function(
        "check",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(check);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pa = fb.addr_of_func(f1);
        let pb = fb.addr_of_func(f2);
        let neq = fb.icmp(ICmpPred::Ne, pa, pb);
        let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
        let r2 = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
        let out = fb.add(r2, neq64);
        fb.ret(&[out]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    assert_eq!(
        module.functions.len(),
        3,
        "distinct address-taken Internal addr_sig functions MUST NOT merge at -O3"
    );
    assert!(module.aliases.is_empty());
    assert_eq!(
        module.defined_func(f2).unwrap().block_insts(BlockId::new(0)).count(),
        3
    );
    let mut interp = Interpreter::new(&module, InterpConfig::default());
    let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
    // 10 + 42 + 1 (&fn_a != &fn_b) == 53.
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::int(53, 64)])
    );
}

#[test]
fn internal_addr_sig_data_reloc_alias_and_global_asm_prevent_direct_merge_at_o3() {
    let mut mb = ModuleBuilder::new(test_target());
    let f_reloc = build_add_const_fn(&mut mb, "tbl_a", 7, true, Linkage::Internal);
    let _f_asm = build_add_const_fn(&mut mb, "asm_b", 7, true, Linkage::Internal);
    let f_alias = build_add_const_fn(&mut mb, "ali_c", 7, true, Linkage::Internal);
    let tbl = mb.add_data("fn_tbl", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
    mb.add_data_reloc(tbl, 0, GlobalRef::Func(f_reloc), 0);

    let mut module = mb.finish();
    module.global_asm.push(".quad asm_b".to_owned());
    module.add_alias("ext_ali_c", f_alias, Linkage::External, Visibility::Default);
    verify_module(&module).unwrap();

    let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    cfg.verify_each = true;
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    assert_eq!(
        module.functions.len(),
        3,
        "Internal addr_sig functions referenced by DataReloc, global_asm, or FuncAlias must NOT merge at -O3"
    );
}

#[test]
fn canonical_rodata_folds_private_identical_panic_locations() {
    let mut mb = ModuleBuilder::new(test_target());
    let file1 = mb.add_data(
        "__wz_str_file_1",
        1,
        wz_ir::DataSection::Rodata,
        b"src/lib.rs".to_vec(),
    );
    let file2 = mb.add_data(
        "__wz_str_file_2",
        1,
        wz_ir::DataSection::Rodata,
        b"src/lib.rs".to_vec(),
    );
    let loc1 = mb.add_data(
        "__wz_rodata_loc_1",
        8,
        wz_ir::DataSection::Rodata,
        vec![0u8; 16],
    );
    let loc2 = mb.add_data(
        "__wz_rodata_loc_2",
        8,
        wz_ir::DataSection::Rodata,
        vec![0u8; 16],
    );
    mb.add_data_reloc(loc1, 0, GlobalRef::Data(file1), 0);
    mb.add_data_reloc(loc2, 0, GlobalRef::Data(file2), 0);

    let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.linkage = Linkage::Internal;
        meta.address_significant = false;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(did);
        fb.ret(&[p]);
        fb.finish();
        fid
    };
    let _f1 = build_ret_data(&mut mb, "panic_loc_a", loc1);
    let _f2 = build_ret_data(&mut mb, "panic_loc_b", loc2);

    let mut module = mb.finish();
    for did in [file1, file2, loc1, loc2] {
        module.data_objects[did.index()].linkage = Linkage::Internal;
    }
    verify_module(&module).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    assert_eq!(
        module.functions.len(),
        1,
        "functions referencing distinct byte-identical Internal .rodata structs must fold"
    );
}

#[test]
fn external_rodata_distinct_statics_do_not_fold() {
    let mut mb = ModuleBuilder::new(test_target());
    let ext1 = mb.add_data("EXT_A", 8, wz_ir::DataSection::Rodata, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let ext2 = mb.add_data("EXT_B", 8, wz_ir::DataSection::Rodata, vec![1, 2, 3, 4, 5, 6, 7, 8]);

    let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.linkage = Linkage::Internal;
        meta.address_significant = false;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(did);
        fb.ret(&[p]);
        fb.finish();
        fid
    };
    let _f1 = build_ret_data(&mut mb, "addr_ext_a", ext1);
    let _f2 = build_ret_data(&mut mb, "addr_ext_b", ext2);

    let mut module = mb.finish();
    module.data_objects[ext1.index()].linkage = Linkage::External;
    module.data_objects[ext2.index()].linkage = Linkage::External;
    verify_module(&module).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    assert_eq!(
        module.functions.len(),
        2,
        "functions returning addresses of distinct External .rodata statics must NOT fold"
    );

    // Distinct module-private user `static S1`/`static S2` (`Linkage::Internal`, non-anonymous
    // name) MUST also preserve distinct pointer identity and NOT fold.
    let mut mb2 = ModuleBuilder::new(test_target());
    let s1 = mb2.add_data(
        "S1",
        8,
        wz_ir::DataSection::Rodata,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    );
    let s2 = mb2.add_data(
        "S2",
        8,
        wz_ir::DataSection::Rodata,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    );
    let _p1 = build_ret_data(&mut mb2, "addr_s1", s1);
    let _p2 = build_ret_data(&mut mb2, "addr_s2", s2);
    let mut module2 = mb2.finish();
    module2.data_objects[s1.index()].linkage = Linkage::Internal;
    module2.data_objects[s2.index()].linkage = Linkage::Internal;
    verify_module(&module2).unwrap();
    let mut pipe2 = OptPipeline::empty(OptPipelineConfig::for_level(
        OptLevel::Aggressive,
        test_target(),
    ));
    pipe2.add_module_pass(BisimulationIcfPass);
    pipe2.run_module(&mut module2, None).unwrap();
    verify_module(&module2).unwrap();
    assert_eq!(
        module2.functions.len(),
        2,
        "functions returning distinct Internal user statics S1/S2 must NOT fold"
    );
}

#[test]
fn large_addr_sig_duplicates_fold_to_tailcall_thunk_at_o2_and_o3() {
    let build_large = |mb: &mut ModuleBuilder, name: &str, always_inline: bool| {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = true;
        meta.linkage = Linkage::External;
        meta.always_inline = always_inline;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c1 = fb.const_int(TypeId::I64, 3);
        let mut acc = x;
        for _ in 0..26 {
            acc = fb.add(acc, c1);
        }
        fb.ret(&[acc]);
        fb.finish();
        fid
    };

    for level in [OptLevel::Default, OptLevel::Aggressive] {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_large(&mut mb, "large_a", false);
        let f2 = build_large(&mut mb, "large_b", false);
        let check = mb.declare_function(
            "check",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(check);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pa = fb.addr_of_func(f1);
            let pb = fb.addr_of_func(f2);
            let neq = fb.icmp(ICmpPred::Ne, pa, pb);
            let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
            let r2 = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
            let out = fb.add(r2, neq64);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(level, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let fn_b = module.defined_func(f2).unwrap();
        let insts: Vec<_> = fn_b.block_insts(BlockId::new(0)).collect();
        assert_eq!(insts.len(), 1, "large addr_sig dup must become TailCall thunk at {level:?}");
        assert_eq!(fn_b.insts[insts[0].index()].op, Opcode::TailCall);

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::int(10 + 26 * 3 + 1, 64)])
        );
    }
}

#[test]
fn sro_and_shrod_unnamed_rodata_prefixes_fold() {
    for (p1, p2) in [
        ("__wz_sro_a", "__wz_sro_b"),
        ("__wz_shrod_a", "__wz_shrod_b"),
    ] {
        let mut mb = ModuleBuilder::new(test_target());
        let d1 = mb.add_data(p1, 8, wz_ir::DataSection::Rodata, b"constant".to_vec());
        let d2 = mb.add_data(p2, 8, wz_ir::DataSection::Rodata, b"constant".to_vec());
        let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.linkage = Linkage::Internal;
            meta.address_significant = false;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(did);
            fb.ret(&[p]);
            fb.finish();
            fid
        };
        let _f1 = build_ret_data(&mut mb, "fn_ro_a", d1);
        let _f2 = build_ret_data(&mut mb, "fn_ro_b", d2);
        let mut module = mb.finish();
        for did in [d1, d2] {
            module.data_objects[did.index()].linkage = Linkage::Internal;
        }
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            1,
            "functions referencing identical Internal {p1}/{p2} rodata must fold"
        );
    }
}

#[test]
fn wz_vtable_reloc_does_not_pin_local_addr_sig_as_addr_taken() {
    let mut mb = ModuleBuilder::new(test_target());
    let f1 = build_add_const_fn(&mut mb, "vt_a", 19, true, Linkage::Internal);
    let f2 = build_add_const_fn(&mut mb, "vt_b", 19, true, Linkage::Internal);
    let f3 = build_add_const_fn(&mut mb, "vt_c", 19, true, Linkage::Internal);
    let f4 = build_add_const_fn(&mut mb, "vt_d", 19, true, Linkage::Internal);
    let vt = mb.add_data("__wz_vtable_demo", 8, wz_ir::DataSection::Rodata, vec![0u8; 16]);
    mb.add_data_reloc(vt, 0, GlobalRef::Func(f1), 0);
    mb.add_data_reloc(vt, 8, GlobalRef::Func(f2), 0);
    let other1 = mb.add_data("user_table_1", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
    mb.add_data_reloc(other1, 0, GlobalRef::Func(f3), 0);
    let other2 = mb.add_data("user_table_2", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
    mb.add_data_reloc(other2, 0, GlobalRef::Func(f4), 0);

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    // `vt_a` and `vt_b` (only referenced by `__wz_vtable_*`) merge away directly;
    // `vt_c` and `vt_d` (referenced by non-vtable user tables, < 5 insts) stay distinct.
    assert_eq!(module.functions.len(), 2);
    assert!(module.find_func_by_name("vt_a").is_none());
    assert!(module.find_func_by_name("vt_b").is_none());
    assert!(module.find_func_by_name("vt_c").is_some());
    assert!(module.find_func_by_name("vt_d").is_some());
}

#[test]
fn bisimulation_icf_folds_unnamed_addr_and_large_addr_sig_at_o1_and_skips_o0() {
    let build_module = || {
        let mut mb = ModuleBuilder::new(test_target());
        let u1 = build_add_const_fn(&mut mb, "o1_unnamed_a", 11, false, Linkage::External);
        let u2 = build_add_const_fn(&mut mb, "o1_unnamed_b", 11, false, Linkage::External);
        let s1 = build_add_const_fn(&mut mb, "o1_small_sig_a", 13, true, Linkage::External);
        let s2 = build_add_const_fn(&mut mb, "o1_small_sig_b", 13, true, Linkage::External);

        let build_large = |mb: &mut ModuleBuilder, name: &str| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.address_significant = true;
            meta.linkage = Linkage::External;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, 2);
            let mut acc = x;
            for _ in 0..8 {
                acc = fb.add(acc, c);
            }
            fb.ret(&[acc]);
            fb.finish();
            fid
        };
        let l1 = build_large(&mut mb, "o1_large_sig_a");
        let l2 = build_large(&mut mb, "o1_large_sig_b");

        let main_id = mb.declare_function(
            "main",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(main_id);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r1 = fb.call(u1, &[x], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(u2, &[r1], TypeId::I64, None, None).unwrap();
            let ps1 = fb.addr_of_func(s1);
            let ps2 = fb.addr_of_func(s2);
            let s_cmp = fb.icmp(ICmpPred::Ne, ps1, ps2);
            let s_neq = fb.cast(Opcode::ZExt, s_cmp, TypeId::I64);
            let pl1 = fb.addr_of_func(l1);
            let pl2 = fb.addr_of_func(l2);
            let l_cmp = fb.icmp(ICmpPred::Ne, pl1, pl2);
            let l_neq = fb.cast(Opcode::ZExt, l_cmp, TypeId::I64);
            let r3 = fb.call(l2, &[r2], TypeId::I64, None, None).unwrap();
            let out = fb.add(r3, s_neq);
            let out = fb.add(out, l_neq);
            fb.ret(&[out]);
            fb.finish();
        }
        (mb.finish(), l2)
    };

    // -O0 must remain a no-op.
    {
        let (mut m_o0, _) = build_module();
        let orig_count = m_o0.functions.len();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::None, test_target()));
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut m_o0, None).unwrap();
        assert_eq!(m_o0.functions.len(), orig_count);
        assert!(m_o0.aliases.is_empty());
    }

    // -O1 (OptLevel::Less) folds non-address-significant duplicates into aliases,
    // keeps small address-significant duplicates distinct, and thunks large ones.
    {
        let (mut m_o1, _) = build_module();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Less, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut m_o1, None).unwrap();
        verify_module(&m_o1).unwrap();

        let alias = m_o1.find_alias_by_name("o1_unnamed_b").unwrap();
        let canon = m_o1.find_func_by_name("o1_unnamed_a").unwrap();
        assert_eq!(alias.target, canon);

        let small_b = m_o1.find_func_by_name("o1_small_sig_b").unwrap();
        assert_eq!(
            m_o1.defined_func(small_b)
                .unwrap()
                .block_insts(BlockId::new(0))
                .count(),
            3
        );

        let large_b = m_o1.find_func_by_name("o1_large_sig_b").unwrap();
        let lb_fn = m_o1.defined_func(large_b).unwrap();
        let lb_insts: Vec<_> = lb_fn.block_insts(BlockId::new(0)).collect();
        assert_eq!(lb_insts.len(), 1);
        assert_eq!(lb_fn.insts[lb_insts[0].index()].op, Opcode::TailCall);

        let main_id = m_o1.find_func_by_name("main").unwrap();
        let mut interp = Interpreter::new(&m_o1, InterpConfig::default());
        let out = interp.run(main_id, &[InterpValue::int(5, 64)]).unwrap();
        // 5 + 11 + 11 + 16 + 1 + 1 == 45
        assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::int(45, 64)]));
    }
}

#[test]
fn icf_scrubs_unlinked_addr_of_global_after_func_id_compaction() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let h1 = build_add_const_fn(&mut mb, "icf_dead_a", 13, false, Linkage::Internal);
    let h2 = build_add_const_fn(&mut mb, "icf_dead_b", 13, false, Linkage::Internal);
    let caller = mb.declare_function("caller", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let r1 = fb.call(h1, &[x], TypeId::I64, None, None).unwrap();
        let r2 = fb.call(h2, &[r1], TypeId::I64, None, None).unwrap();
        let _dead_fn_ptr = fb.addr_of_func(h2);
        fb.ret(&[r2]);
        fb.finish();
    }

    let mut module = mb.finish();
    let f = module.defined_func_mut(caller).unwrap();
    let insts: Vec<_> = f.block_insts(BlockId::new(0)).collect();
    let dead_iid = insts[insts.len() - 2];
    f.unlink_inst(dead_iid);

    let before_funcs = module.func_index.len();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();
    assert!(module.func_index.len() < before_funcs, "ICF must compact func_index");

    let decoded = wz_ir::decode_module(&wz_ir::encode_module(&module))
        .expect("WZIR decode must succeed after ICF compacts FuncId arena");
    verify_module(&decoded).unwrap();
    let cf = decoded.defined_func(decoded.find_func_by_name("caller").unwrap()).unwrap();
    assert!(cf.inst_links[dead_iid.index()].block.is_invalid());
    assert_eq!(cf.insts[dead_iid.index()].op, Opcode::ConstUndef);
}

/// Both loads are the same code, but only the first was told that its result is not null, that its
/// argument may be read ahead of time, and that a store stays away from it.
#[test]
fn a_shared_body_keeps_only_what_every_copy_was_promised() {
    let mut mb = ModuleBuilder::new(test_target());
    for name in ["first", "second"] {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = false;
        meta.linkage = Linkage::External;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![TypeId::PTR], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let (from, to) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let value = fb.load(from, TypeId::PTR, 8);
        fb.store(to, value, 8);
        fb.ret(&[value]);
        fb.finish();
    }
    let mut module = mb.finish();
    let first = &mut module.functions[0];
    let entry = wz_ir::BlockId::new(0);
    let access = first.block_insts(entry).next().unwrap();
    let value = first.insts[access.index()].result;
    first.values[value.index()].flags = ValueFlags::NON_NULL;
    first.set_param_deref(0, 8, 8);
    first.set_inst_alias_scope(access, 1, 0);

    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Default, test_target()));
    pipe.add_module_pass(BisimulationIcfPass);
    pipe.run_module(&mut module, None).unwrap();

    assert_eq!(module.functions.len(), 1, "the copies were not merged");
    let shared = &module.functions[0];
    assert!(!shared.values[value.index()].flags.contains(ValueFlags::NON_NULL));
    assert!(shared.param_deref.is_empty());
    assert!(!shared.has_alias_scopes());
}
