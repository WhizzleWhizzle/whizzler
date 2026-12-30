use wz_ir::{
    AtomicOrder, DataSection, ModuleBuilder, Signature, TypeId, ValueFlags, verify_module,
};
use wz_target::{CallingConv, TargetSpec};

use super::*;

fn test_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

#[test]
fn escape_alias_and_effects_interprocedural() {
    let mut mb = ModuleBuilder::new(test_target());
    let g1 = mb.add_data("g1", 8, DataSection::Data, vec![0; 16]);
    let g2 = mb.add_data("g2", 8, DataSection::Data, vec![0; 16]);

    // Pure leaf: `fn pure_add(x: i64, y: i64) -> i64`
    let pure_fn = mb.declare_function(
        "pure_add",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(pure_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let y = fb.param(1);
        let s = fb.add(x, y);
        fb.ret(&[s]);
        fb.finish();
    }

    // Readonly nocapture helper: `fn read_ptr(p: ptr) -> i64`
    let read_fn = mb.declare_function(
        "read_ptr",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(read_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // Capturing helper: `fn capture_ptr(p: ptr) -> ptr`
    let cap_fn = mb.declare_function(
        "capture_ptr",
        vec![TypeId::PTR],
        vec![TypeId::PTR],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cap_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        fb.ret(&[p]);
        fb.finish();
    }

    // External unknown function.
    let ext_fn = mb.declare_extern(
        "unknown_ext",
        Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], CallingConv::SysV64),
    );

    // Main caller exercising escape kinds, alias cases, and effect classification.
    let caller = mb.declare_function(
        "caller",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (
        p_noalias,
        p_plain,
        s0_ptr,
        s0_off4,
        s1_ptr,
        s2_ptr,
        g1_ptr,
        g2_ptr,
        ext_ptr,
        stride_a,
        stride_b,
    );
    let (s0, s1, s2);
    {
        let mut fb = mb.build_function(caller);
        p_noalias = fb.param(0);
        p_plain = fb.param(1);
        let idx = fb.param(2);
        fb.add_value_flags(p_noalias, ValueFlags::NO_ALIAS);

        s0 = fb.create_slot(16, 8);
        s1 = fb.create_slot(16, 8);
        s2 = fb.create_slot(16, 8);

        let bb = fb.create_block();
        fb.switch_to_block(bb);

        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let zero = fb.const_int(TypeId::I64, 0);

        s0_ptr = fb.addr_of_slot(s0);
        s0_off4 = fb.ptr_offset(s0_ptr, c4);
        s1_ptr = fb.addr_of_slot(s1);
        s2_ptr = fb.addr_of_slot(s2);
        g1_ptr = fb.addr_of_data(g1);
        g2_ptr = fb.addr_of_data(g2);

        // s0: only local store/load => NoEscape
        fb.store(s0_ptr, zero, 8);
        let v0 = fb.load(s0_ptr, TypeId::I64, 8);

        // s1: passed only to nocapture `read_ptr` => ArgEscape
        let v1 = fb.call(read_fn, &[s1_ptr], TypeId::I64, None, None).unwrap();

        // s2: passed to capturing `capture_ptr` => GlobalEscape
        let _cap = fb.call(cap_fn, &[s2_ptr], TypeId::PTR, None, None).unwrap();

        // Opaque pointer returned by external call
        ext_ptr = fb
            .call(ext_fn, &[p_plain], TypeId::PTR, None, None)
            .unwrap();

        // Modular stride pointers: `p_plain + 8*idx + 0` vs `p_plain + 8*idx + 4`
        let scaled = fb.mul(idx, c8);
        stride_a = fb.ptr_offset(p_plain, scaled);
        stride_b = fb.ptr_offset(stride_a, c4);

        // Atomic load for effect check
        let _at = fb.atomic_load(g1_ptr, TypeId::I64, 8, AtomicOrder::Acquire);

        let sum = fb
            .call(pure_fn, &[v0, v1], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[sum]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();

    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);

    assert_eq!(
        effects[&pure_fn],
        FnEffectSummary {
            readnone: true,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![true, true],
            param_write_end: vec![Some(0), Some(0)],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );
    assert_eq!(
        effects[&read_fn],
        FnEffectSummary {
            readnone: false,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![true],
            param_write_end: vec![Some(0)],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );
    assert_eq!(
        effects[&cap_fn],
        FnEffectSummary {
            readnone: true,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![false],
            param_write_end: vec![None],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );

    let caller_fn = module.defined_func(caller).unwrap();
    let escapes = compute_escape_map(caller_fn, Some(&effects));
    assert_eq!(escapes[s0.index()], EscapeKind::NoEscape);
    assert_eq!(escapes[s1.index()], EscapeKind::ArgEscape);
    assert_eq!(escapes[s2.index()], EscapeKind::GlobalEscape);

    // Alias checks.
    assert_eq!(
        alias(caller_fn, &escapes, s0_ptr, 8, s0_ptr, 8),
        AliasResult::MustAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, s0_ptr, 4, s0_off4, 4),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, s0_ptr, 8, s0_off4, 4),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, s0_ptr, 8, s1_ptr, 8),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, s0_ptr, 8, ext_ptr, 8),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, s2_ptr, 8, ext_ptr, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, p_noalias, 8, p_plain, 8),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, g1_ptr, 8, g2_ptr, 8),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(caller_fn, &escapes, stride_a, 4, stride_b, 4),
        AliasResult::NoAlias
    );

    // Instruction effect checks.
    let mut saw_pure_call = false;
    let mut saw_readonly_call = false;
    let mut saw_atomic = false;
    let mut saw_diverges = false;
    for inst_id in caller_fn.block_insts(BlockId::new(0)) {
        let inst = caller_fn.insts[inst_id.index()];
        let eff = classify_inst_effect(caller_fn, &inst, Some(&effects));
        if inst.op == Opcode::AtomicLoad {
            assert_eq!(eff, EffectKind::AtomicSync);
            saw_atomic = true;
        }
        if inst.op == Opcode::Call {
            match eff {
                EffectKind::Pure => saw_pure_call = true,
                EffectKind::ReadOnly => saw_readonly_call = true,
                EffectKind::Diverges => saw_diverges = true,
                _ => {}
            }
        }
    }
    assert!(saw_pure_call && saw_readonly_call && saw_atomic && saw_diverges);
}

#[test]
fn allocator_symbol_effects_and_heap_alloc_noalias() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let alloc_fn = mb.declare_extern(
        "_RNvCsc4aNUjb6LIV_7___rustc12___rust_alloc",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::Rust),
    );
    let dealloc_fn = mb.declare_extern(
        "_RNvCsc4aNUjb6LIV_7___rustc14___rust_dealloc",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        ),
    );
    let shim_fn = mb.declare_extern(
        "_RNvCsc4aNUjb6LIV_7___rustc35___rust_no_alloc_shim_is_unstable_v2",
        Signature::new(vec![], vec![], CallingConv::Rust),
    );

    let caller = mb.declare_function(
        "alloc_caller",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p1, p2, s_ptr, p_in);
    {
        let mut fb = mb.build_function(caller);
        p_in = fb.param(0);
        let slot = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        s_ptr = fb.addr_of_slot(slot);
        let c8 = fb.const_int(TypeId::I64, 8);
        fb.call(shim_fn, &[], TypeId::VOID, None, None);
        p1 = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
        p2 = fb.call(alloc_fn, &[c8, c8], TypeId::PTR, None, None).unwrap();
        fb.call(dealloc_fn, &[p1, c8, c8], TypeId::VOID, None, None);
        fb.call(dealloc_fn, &[p2, c8, c8], TypeId::VOID, None, None);
        fb.ret(&[c8]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);

    assert_eq!(effects[&shim_fn].alloc_kind, Some(AllocatorKind::NoAllocShimMarker));
    assert!(effects[&shim_fn].readnone && effects[&shim_fn].nounwind && effects[&shim_fn].willreturn);
    assert_eq!(effects[&alloc_fn].alloc_kind, Some(AllocatorKind::Alloc));
    assert!(effects[&alloc_fn].nounwind && !effects[&alloc_fn].willreturn && !effects[&alloc_fn].readonly);
    assert_eq!(effects[&dealloc_fn].alloc_kind, Some(AllocatorKind::Dealloc));
    assert!(effects[&dealloc_fn].nounwind);
    assert_eq!(effects[&dealloc_fn].nocapture_params, vec![true, false, false]);

    let func = module.defined_func(caller).unwrap();
    let escapes = compute_escape_map(func, Some(&effects));
    assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, p2, 8), AliasResult::NoAlias);
    assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, s_ptr, 8), AliasResult::NoAlias);
    assert_eq!(alias_with_module(func, Some(&module), &escapes, p1, 8, p_in, 8), AliasResult::NoAlias);
}

#[test]
fn classify_rdl_default_allocator_symbols() {
    assert_eq!(classify_allocator_symbol("__rdl_alloc"), Some(AllocatorKind::Alloc));
    assert_eq!(classify_allocator_symbol("___rdl_alloc"), Some(AllocatorKind::Alloc));
    assert_eq!(
        classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc11___rdl_alloc"),
        Some(AllocatorKind::Alloc)
    );
    assert_eq!(
        classify_allocator_symbol("__RNvCsc4aNUjb6LIV_7___rustc11___rdl_alloc"),
        Some(AllocatorKind::Alloc)
    );

    assert_eq!(
        classify_allocator_symbol("__rdl_alloc_zeroed"),
        Some(AllocatorKind::AllocZeroed)
    );
    assert_eq!(
        classify_allocator_symbol("___rdl_alloc_zeroed"),
        Some(AllocatorKind::AllocZeroed)
    );
    assert_eq!(
        classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc18___rdl_alloc_zeroed"),
        Some(AllocatorKind::AllocZeroed)
    );

    assert_eq!(classify_allocator_symbol("__rdl_realloc"), Some(AllocatorKind::Realloc));
    assert_eq!(classify_allocator_symbol("___rdl_realloc"), Some(AllocatorKind::Realloc));
    assert_eq!(
        classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc13___rdl_realloc"),
        Some(AllocatorKind::Realloc)
    );

    assert_eq!(classify_allocator_symbol("__rdl_dealloc"), Some(AllocatorKind::Dealloc));
    assert_eq!(classify_allocator_symbol("___rdl_dealloc"), Some(AllocatorKind::Dealloc));
    assert_eq!(
        classify_allocator_symbol("_RNvCsc4aNUjb6LIV_7___rustc13___rdl_dealloc"),
        Some(AllocatorKind::Dealloc)
    );

    // OOM handlers and high-level `Global as Allocator` methods have different ABIs/contracts
    // and must NOT be classified as raw `AllocatorKind` hooks.
    assert_eq!(classify_allocator_symbol("__rdl_oom"), None);
    assert_eq!(classify_allocator_symbol("___rdl_oom"), None);
    assert_eq!(
        classify_allocator_symbol(
            "_RNvXs1_NtCs0Y9qVIp3Wl0_5alloc5allocNtB5_6GlobalNtNtCsjccnkZYuDsx_4core5alloc9Allocator4grow"
        ),
        None
    );
}

#[test]
fn decompose_offset_diamond_dag_respects_node_budget_soundly() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "diamond_dag",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p1, p2);
    {
        let mut fb = mb.build_function(fid);
        let base = fb.param(0);
        let mut cur = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        // Depth-20 diamond DAG: without a visited-node budget, decomposing `cur`
        // would visit 2^20 > 1M nodes!
        for _ in 0..20 {
            cur = fb.binop(Opcode::Add, InstFlags::NSW, cur, cur);
        }
        p1 = fb.ptr_offset(base, cur);
        let c8 = fb.const_int(TypeId::I64, 8);
        let off2 = fb.binop(Opcode::Add, InstFlags::NSW, cur, c8);
        p2 = fb.ptr_offset(base, off2);
        let v = fb.load(p1, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let func = module.defined_func(fid).unwrap();
    let d1 = decompose_ptr(func, Some(&module), p1);
    assert!(!d1.exact_terms, "diamond DAG must bail out cleanly on node budget");
    let escapes = compute_escape_map(func, None);
    // Conservative sound fallback when budget is exhausted.
    assert_eq!(
        alias_with_module(func, Some(&module), &escapes, p1, 8, p2, 8),
        AliasResult::MayAlias
    );
}

#[test]
fn param_flow_bitmask_and_non_recursive_single_pass_effects() {
    let mut mb = ModuleBuilder::new(test_target());
    // Leaf with 0 PTR params (tests ParamFlow::Empty fast path + non-recursive singleton SCC).
    let pure_leaf = mb.declare_function(
        "pure_leaf",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(pure_leaf);
        let a = fb.param(0);
        let b = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sum = fb.add(a, b);
        fb.ret(&[sum]);
        fb.finish();
    }

    // Non-recursive function with 2 PTR params: p0 is written at [0, 8) (nocapture),
    // p1 is returned (captured).
    let writer = mb.declare_function(
        "writer",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I1],
        vec![TypeId::PTR],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(writer);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let cond = fb.param(2);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        fb.switch_to_block(bb0);
        let c0 = fb.const_int(TypeId::I64, 0);
        let p0_off = fb.ptr_offset(p0, c0);
        let v42 = fb.const_int(TypeId::I64, 42);
        fb.store(p0_off, v42, 8);
        fb.branch(cond, bb1, bb2);

        fb.switch_to_block(bb1);
        let c1 = fb.const_int(TypeId::I64, 1);
        let _ = fb.call(pure_leaf, &[v42, c1], TypeId::I64, None, None);
        fb.ret(&[p1]);

        fb.switch_to_block(bb2);
        fb.ret(&[p1]);
        fb.finish();
    }

    // Function with 70 parameters (> 64) to exercise ParamFlow::Large fallback.
    let mut big_params = vec![TypeId::I64; 68];
    big_params.push(TypeId::PTR); // index 68 (nocapture, written [0, 8))
    big_params.push(TypeId::PTR); // index 69 (captured via return)
    let big_fn = mb.declare_function("big_params_fn", big_params, vec![TypeId::PTR], CallingConv::Rust);
    {
        let mut fb = mb.build_function(big_fn);
        let p68 = fb.param(68);
        let p69 = fb.param(69);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let v = fb.const_int(TypeId::I64, 7);
        fb.store(p68, v, 8);
        fb.ret(&[p69]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);

    let leaf_s = &effects[&pure_leaf];
    assert!(leaf_s.readnone && leaf_s.readonly && leaf_s.nounwind && leaf_s.willreturn);

    let writer_s = &effects[&writer];
    assert!(!writer_s.readnone && !writer_s.readonly && writer_s.nounwind && writer_s.willreturn);
    assert_eq!(writer_s.nocapture_params, vec![true, false, true]);
    assert_eq!(writer_s.param_write_end, vec![Some(8), None, Some(0)]);

    let big_s = &effects[&big_fn];
    assert!(big_s.nocapture_params[68]);
    assert!(!big_s.nocapture_params[69]);
    assert_eq!(big_s.param_write_end[68], Some(8));
    assert_eq!(big_s.param_write_end[69], None);
}

#[test]
fn noalias_param_vs_load_respects_capture_and_store_soundness() {
    let mut mb = ModuleBuilder::new(test_target());
    let nocap_helper = mb.declare_function(
        "nocap_reader",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(nocap_helper);
        let p = fb.param(0);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // Case 1: unescaped NO_ALIAS param vs Load -> NoAlias (even when passed to nocap_helper
    // with effects, and without any calls even without effects).
    let f_clean = mb.declare_function(
        "clean_noalias_load",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (clean_p, clean_loaded, clean_sel);
    {
        let mut fb = mb.build_function(f_clean);
        clean_p = fb.param(0);
        let other = fb.param(1);
        fb.add_value_flags(clean_p, ValueFlags::NO_ALIAS);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        clean_loaded = fb.load(clean_p, TypeId::PTR, 8);
        let c1 = fb.const_int(TypeId::I1, 1);
        clean_sel = fb.select(c1, clean_p, other);
        let v = fb.load(clean_loaded, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // Case 2: NO_ALIAS param stored into local slot -> Load may alias param!
    let f_stored = mb.declare_function(
        "stored_noalias_load",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (stored_p, stored_loaded);
    {
        let mut fb = mb.build_function(f_stored);
        stored_p = fb.param(0);
        fb.add_value_flags(stored_p, ValueFlags::NO_ALIAS);
        let slot = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sp = fb.addr_of_slot(slot);
        fb.store(sp, stored_p, 8);
        stored_loaded = fb.load(sp, TypeId::PTR, 8);
        let v = fb.load(stored_loaded, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // Case 3: NO_ALIAS param passed to nocapture helper -> safe with effects, conservative without.
    let f_call = mb.declare_function(
        "nocap_call_noalias_load",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (call_p, call_loaded);
    {
        let mut fb = mb.build_function(f_call);
        call_p = fb.param(0);
        fb.add_value_flags(call_p, ValueFlags::NO_ALIAS);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let _ = fb.call(nocap_helper, &[call_p], TypeId::I64, None, None);
        call_loaded = fb.load(call_p, TypeId::PTR, 8);
        let v = fb.load(call_loaded, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);

    let fc = module.defined_func(f_clean).unwrap();
    let esc_c = compute_escape_map(fc, Some(&effects));
    assert_eq!(alias(fc, &esc_c, clean_p, 8, clean_loaded, 8), AliasResult::NoAlias);
    assert_eq!(alias(fc, &esc_c, clean_loaded, 8, clean_p, 8), AliasResult::NoAlias);
    assert_eq!(alias(fc, &esc_c, clean_p, 8, clean_sel, 8), AliasResult::MayAlias);

    let fs = module.defined_func(f_stored).unwrap();
    let esc_s = compute_escape_map(fs, Some(&effects));
    assert_eq!(alias(fs, &esc_s, stored_p, 8, stored_loaded, 8), AliasResult::MayAlias);

    let fk = module.defined_func(f_call).unwrap();
    let esc_k = compute_escape_map(fk, Some(&effects));
    assert_eq!(alias(fk, &esc_k, call_p, 8, call_loaded, 8), AliasResult::MayAlias);
    let ps_k = compute_noalias_param_safe(fk, Some(&effects));
    assert_eq!(
        alias_with_module_and_param_safe(fk, Some(&module), &esc_k, &ps_k, call_p, 8, call_loaded, 8),
        AliasResult::NoAlias
    );
}

#[test]
fn decompose_offset_64bit_wrapping_is_exact_mod_2_64() {
    let mut mb = ModuleBuilder::new(test_target());
    let fid = mb.declare_function(
        "wrap64_offset_alias",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p_x, p_wrap_zero, p_x_plus_1, p_scaled_0, p_scaled_1);
    {
        let mut fb = mb.build_function(fid);
        let base = fb.param(0);
        let x = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);

        let half = fb.const_int(TypeId::I64, 1u128 << 63);
        let t1 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, x, half);
        let t2 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, t1, half);
        p_x = fb.ptr_offset(base, x);
        p_wrap_zero = fb.ptr_offset(base, t2);

        let one = fb.const_int(TypeId::I64, 1);
        let three = fb.const_int(TypeId::I64, 3);
        let x_plus_1 = fb.binop(wz_ir::Opcode::Add, InstFlags::NONE, x, one);
        p_x_plus_1 = fb.ptr_offset(base, x_plus_1);
        let off0 = fb.binop(wz_ir::Opcode::Shl, InstFlags::NONE, x, three);
        let off1 = fb.binop(wz_ir::Opcode::Shl, InstFlags::NONE, x_plus_1, three);
        p_scaled_0 = fb.ptr_offset(base, off0);
        p_scaled_1 = fb.ptr_offset(base, off1);

        let v = fb.load(p_x, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let func = module.defined_func(fid).unwrap();
    let escapes = compute_escape_map(func, None);

    // `(x + (1<<63)) + (1<<63)` wraps cleanly to `x` mod 2^64 => MustAlias (never NoAlias!).
    assert_eq!(alias(func, &escapes, p_x, 8, p_wrap_zero, 8), AliasResult::MustAlias);
    // `base + x` vs `base + (x + 1)` with size 1 => NoAlias; with size 2 => MayAlias.
    assert_eq!(alias(func, &escapes, p_x, 1, p_x_plus_1, 1), AliasResult::NoAlias);
    assert_eq!(alias(func, &escapes, p_x, 2, p_x_plus_1, 1), AliasResult::MayAlias);
    // `base + (x << 3)` vs `base + ((x + 1) << 3)` (Rust slice indexing without NSW) => NoAlias.
    assert_eq!(alias(func, &escapes, p_scaled_0, 8, p_scaled_1, 8), AliasResult::NoAlias);
}

#[test]
fn readonly_c_libcall_effect_summaries() {
    let mut mb = ModuleBuilder::new(test_target());
    let memcmp_fn = mb.declare_extern(
        "_memcmp",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::C,
        ),
    );
    let strlen_fn = mb.declare_extern(
        "strlen",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
    );
    let memchr_fn = mb.declare_extern(
        "memchr",
        Signature::new(
            vec![TypeId::PTR, TypeId::I32, TypeId::I64],
            vec![TypeId::PTR],
            CallingConv::C,
        ),
    );
    let unknown_fn = mb.declare_extern(
        "custom_ext",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
    );

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);

    assert_eq!(
        effects[&memcmp_fn],
        FnEffectSummary {
            readnone: false,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![true, true, true],
            param_write_end: vec![Some(0), Some(0), Some(0)],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );
    assert_eq!(
        effects[&strlen_fn],
        FnEffectSummary {
            readnone: false,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![true],
            param_write_end: vec![Some(0)],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );
    // `memchr` returns a pointer derived from arg 0, so arg 0 must remain captured while
    // the call is still summarized as `readonly + nounwind + willreturn`.
    assert_eq!(
        effects[&memchr_fn],
        FnEffectSummary {
            readnone: false,
            readonly: true,
            nounwind: true,
            willreturn: true,
            cannot_panic: true,
            nocapture_params: vec![false, true, true],
            param_write_end: vec![None, Some(0), Some(0)],
            alloc_kind: None,
            vec_slot_safe_params: 0,
            prefix_summary: None,
        }
    );
    assert!(!effects[&unknown_fn].readonly);
    assert!(!effects[&unknown_fn].nounwind);
    assert!(!effects[&unknown_fn].willreturn);
}

#[test]
fn extern_nounwind_propagates_transitively_and_ignores_interposable_externs() {
    let mut mb = ModuleBuilder::new(test_target());
    let void_sig = Signature::new(vec![], vec![], CallingConv::C);
    let ext_nw = mb.declare_extern("cross_part_nw", void_sig.clone());
    let ext_weak = mb.declare_extern("cross_part_weak", void_sig.clone());
    let ext_linkonce = mb.declare_extern("cross_part_linkonce_any", void_sig.clone());
    let ext_common = mb.declare_extern("cross_part_common", void_sig.clone());
    let ext_absent = mb.declare_extern("cross_part_absent", void_sig);

    let caller_nw = mb.declare_function("caller_nw", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller_nw);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.call(ext_nw, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    let caller_top = mb.declare_function("caller_top", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller_top);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.call(caller_nw, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    let caller_weak = mb.declare_function("caller_weak", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(caller_weak);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.call(ext_weak, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }

    let mut module = mb.finish();
    for ext in &mut module.extern_funcs {
        if ext.id == ext_weak {
            ext.linkage = wz_ir::Linkage::WeakAny;
        } else if ext.id == ext_linkonce {
            ext.linkage = wz_ir::Linkage::LinkOnceAny;
        } else if ext.id == ext_common {
            ext.linkage = wz_ir::Linkage::Common;
        }
    }
    verify_module(&module).unwrap();

    let cg = CallGraph::compute(&module);
    let mut ext_set: FxHashSet<String> = FxHashSet::default();
    for name in [
        "cross_part_nw",
        "cross_part_weak",
        "cross_part_linkonce_any",
        "cross_part_common",
    ] {
        ext_set.insert(name.to_owned());
    }
    let effects = compute_module_effects_with_extern_nounwind(&module, &cg, Some(&ext_set));
    assert!(effects[&ext_nw].nounwind);
    assert!(effects[&caller_nw].nounwind);
    assert!(effects[&caller_top].nounwind);
    assert!(!effects[&ext_weak].nounwind);
    assert!(!effects[&ext_linkonce].nounwind);
    assert!(!effects[&ext_common].nounwind);
    assert!(!effects[&ext_absent].nounwind);
    assert!(!effects[&caller_weak].nounwind);

    let effects_none = compute_module_effects(&module, &cg);
    assert!(!effects_none[&ext_nw].nounwind);
    assert!(!effects_none[&caller_nw].nounwind);
}

#[test]
fn guarded_range_alias_disambiguates_movelist_and_rejects_overlap_wrap_and_signed_i32() {
    use wz_ir::{ICmpPred, ModuleBuilder};
    use wz_target::{CallingConv, TargetSpec};

    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function(
        "test_guarded_alias",
        vec![TypeId::PTR, TypeId::I64, TypeId::I32, TypeId::I8, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (
        bb_ult_256,
        bb_ule_body,
        bb_wrap_body,
        bb_sneg_body,
        bb_signed_pos,
        bb_low_disjoint,
        p_len,
        p_arr_ult,
        p_arr_ule,
        p_arr_wrap,
        p_arr_i32_neg,
        p_arr_i32_pos,
        p_arr_mask,
        p_arr_zext_u8,
        p_arr_ctz,
        p_arr_low,
        p_base0,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let bb_case_ult = fb.create_block();
        bb_ult_256 = fb.create_block();
        let bb_case_ule = fb.create_block();
        bb_ule_body = fb.create_block();
        let bb_case_wrap = fb.create_block();
        bb_wrap_body = fb.create_block();
        let bb_case_sneg = fb.create_block();
        bb_sneg_body = fb.create_block();
        let bb_case_spos = fb.create_block();
        let bb_spos_mid = fb.create_block();
        bb_signed_pos = fb.create_block();
        let bb_case_low = fb.create_block();
        let bb_low_mid = fb.create_block();
        bb_low_disjoint = fb.create_block();
        let bb_exit = fb.create_block();

        fb.switch_to_block(entry);
        let base = fb.param(0);
        let idx64 = fb.param(1);
        let idx32 = fb.param(2);
        let idx8 = fb.param(3);
        let sel = fb.param(4);

        let c512 = fb.const_int(TypeId::I64, 512);
        let c256 = fb.const_int(TypeId::I64, 256);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c256_32 = fb.const_int(TypeId::I32, 256);
        let c0_32 = fb.const_int(TypeId::I32, 0);
        p_len = fb.ptr_offset(base, c512);
        p_base0 = fb.ptr_offset(base, c0);

        // Intrinsic bounds: `and(idx64, 63)` -> `[0, 63]` -> `[0, 128)` disjoint from `512`.
        let c63 = fb.const_int(TypeId::I64, 63);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, idx64, c63);
        let masked_off = fb.binop(Opcode::Shl, InstFlags::NONE, masked, c1);
        p_arr_mask = fb.ptr_offset(base, masked_off);

        // Intrinsic bounds: `zext(i8 -> i64)` -> `[0, 255]` -> `idx*2` in `[0, 512)` disjoint from `512`.
        let z8 = fb.cast(Opcode::ZExt, idx8, TypeId::I64);
        let z8_off = fb.binop(Opcode::Shl, InstFlags::NONE, z8, c1);
        p_arr_zext_u8 = fb.ptr_offset(base, z8_off);

        // Intrinsic bounds: `ctz(i64)` -> `[0, 64]` -> `ctz*2` in `[0, 130)` disjoint from `512`.
        let ctz_v = fb.unop(Opcode::Ctz, InstFlags::NONE, idx64);
        let ctz_off = fb.binop(Opcode::Shl, InstFlags::NONE, ctz_v, c1);
        p_arr_ctz = fb.ptr_offset(base, ctz_off);

        fb.switch(
            sel,
            bb_exit,
            vec![
                (0, bb_case_ult),
                (1, bb_case_ule),
                (2, bb_case_wrap),
                (3, bb_case_sneg),
                (4, bb_case_spos),
                (5, bb_case_low),
            ],
        );

        // Case 0: `idx64 < 256` -> `idx64 * 2 + 2 <= 512` -> NoAlias with `base + 512`.
        fb.switch_to_block(bb_case_ult);
        let cond_ult = fb.icmp(ICmpPred::Ult, idx64, c256);
        fb.branch(cond_ult, bb_ult_256, bb_exit);
        fb.switch_to_block(bb_ult_256);
        let off_ult = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
        p_arr_ult = fb.ptr_offset(base, off_ult);
        fb.jump(bb_exit);

        // Case 1 (Negative): `idx64 <= 256` -> `256 * 2 = 512` overlaps `base + 512`.
        fb.switch_to_block(bb_case_ule);
        let cond_ule = fb.icmp(ICmpPred::Ule, idx64, c256);
        fb.branch(cond_ule, bb_ule_body, bb_exit);
        fb.switch_to_block(bb_ule_body);
        let off_ule = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
        p_arr_ule = fb.ptr_offset(base, off_ule);
        fb.jump(bb_exit);

        // Case 2 (Negative): 64-bit wraparound (`idx64 < (1 << 63) + 1`, stride 2 -> wraps past 2^64).
        fb.switch_to_block(bb_case_wrap);
        let wrap_lim = fb.const_int(TypeId::I64, (1u128 << 63) + 1);
        let cond_wrap = fb.icmp(ICmpPred::Ult, idx64, wrap_lim);
        fb.branch(cond_wrap, bb_wrap_body, bb_exit);
        fb.switch_to_block(bb_wrap_body);
        let off_wrap = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
        p_arr_wrap = fb.ptr_offset(base, off_wrap);
        fb.jump(bb_exit);

        // Case 3 (Negative): signed `i32` with `slt idx32, 256` only (can be negative `-1`!).
        fb.switch_to_block(bb_case_sneg);
        let cond_slt = fb.icmp(ICmpPred::Slt, idx32, c256_32);
        fb.branch(cond_slt, bb_sneg_body, bb_exit);
        fb.switch_to_block(bb_sneg_body);
        p_arr_i32_neg = fb.ptr_offset(base, idx32);
        fb.jump(bb_exit);

        // Case 4 (Positive): signed `i32` with `sge idx32, 0` AND `slt idx32, 256` -> `[0, 255]`.
        fb.switch_to_block(bb_case_spos);
        let cond_sge0 = fb.icmp(ICmpPred::Sge, idx32, c0_32);
        fb.branch(cond_sge0, bb_spos_mid, bb_exit);
        fb.switch_to_block(bb_spos_mid);
        let cond_slt2 = fb.icmp(ICmpPred::Slt, idx32, c256_32);
        fb.branch(cond_slt2, bb_signed_pos, bb_exit);
        fb.switch_to_block(bb_signed_pos);
        p_arr_i32_pos = fb.ptr_offset(base, idx32);
        fb.jump(bb_exit);

        // Case 5 (Positive): lower-bound disjointness (`260 <= idx64 < 512`, `idx64*2 >= 520 >= 512`).
        fb.switch_to_block(bb_case_low);
        let c260 = fb.const_int(TypeId::I64, 260);
        let cond_uge260 = fb.icmp(ICmpPred::Uge, idx64, c260);
        fb.branch(cond_uge260, bb_low_mid, bb_exit);
        fb.switch_to_block(bb_low_mid);
        let cond_ult512 = fb.icmp(ICmpPred::Ult, idx64, c512);
        fb.branch(cond_ult512, bb_low_disjoint, bb_exit);
        fb.switch_to_block(bb_low_disjoint);
        let off_low = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, c1);
        p_arr_low = fb.ptr_offset(base, off_low);
        fb.jump(bb_exit);

        fb.switch_to_block(bb_exit);
        fb.ret(&[c0]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let func = &module.functions[0];
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let escapes = compute_escape_map(func, None);

    // 1. `idx64 < 256` -> `base + idx64*2` (size 2) vs `base + 512` (size 8) => NoAlias.
    let b_ult = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_ult_256);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_ult), p_len, 8, p_arr_ult, 2),
        AliasResult::NoAlias
    );
    // Without bounds, it remains MayAlias (wrapping PtrOffset).
    assert_eq!(
        alias(func, &escapes, p_len, 8, p_arr_ult, 2),
        AliasResult::MayAlias
    );

    // 2. Intrinsic bounds (entry block, empty dominating guard map): And/ZExt/Ctz => NoAlias.
    let empty = KnownUnsignedBounds::default();
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_mask, 2),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_zext_u8, 2),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&empty), p_len, 8, p_arr_ctz, 2),
        AliasResult::NoAlias
    );

    // 3. Negative: `idx64 <= 256` overlaps `base + 512` => MayAlias.
    let b_ule = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_ule_body);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_ule), p_len, 8, p_arr_ule, 2),
        AliasResult::MayAlias
    );

    // 4. Negative: 64-bit wraparound overflow (`idx64 < 2^63 + 1`, stride 2) => MayAlias.
    let b_wrap = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_wrap_body);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_wrap), p_len, 8, p_arr_wrap, 2),
        AliasResult::MayAlias
    );

    // 5. Negative: signed `i32` with only `slt 256` (could be negative!) => MayAlias.
    let b_sneg = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_sneg_body);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_sneg), p_len, 8, p_arr_i32_neg, 2),
        AliasResult::MayAlias
    );

    // 6. Positive: signed `i32` with `sge 0` AND `slt 256` => `[0, 255]` => NoAlias with `512`.
    let b_spos = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_signed_pos);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_spos), p_len, 8, p_arr_i32_pos, 2),
        AliasResult::NoAlias
    );

    // 7. Positive: lower-bound disjointness (`260 <= idx64 < 512`, `idx64*2 >= 520` vs `[0, 512)`).
    let b_low = collect_dominating_unsigned_bounds(func, &cfg, &dom, bb_low_disjoint);
    assert_eq!(
        alias_with_bounds(func, Some(&module), &escapes, Some(&b_low), p_base0, 512, p_arr_low, 2),
        AliasResult::NoAlias
    );
}

#[test]
fn non_local_phi_slice_iv_noalias_with_argescape_slot_and_noalias_param() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let nocap_callee = mb.declare_function(
        "nocap_touch",
        vec![TypeId::PTR],
        vec![],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(nocap_callee);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let _v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[]);
        fb.finish();
    }

    let fid = mb.declare_function(
        "slice_loop_push",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::C,
    );
    let (slot_ptr, global_slot_ptr, good_phi, bad_slot_phi, bad_param_phi, out_param);
    {
        let mut fb = mb.build_function(fid);
        out_param = fb.param(0);
        let slice_holder = fb.param(1);
        fb.add_value_flags(out_param, ValueFlags::NO_ALIAS);

        let bb_entry = fb.create_block();
        let bb_loop = fb.create_block();
        let bb_exit = fb.create_block();
        fb.switch_to_block(bb_entry);

        let vec_slot = fb.create_slot(24, 8);
        let esc_slot = fb.create_slot(24, 8);
        slot_ptr = fb.addr_of_slot(vec_slot);
        global_slot_ptr = fb.addr_of_slot(esc_slot);
        // Make `vec_slot` ArgEscape via nocapture call, and `esc_slot` GlobalEscape via store.
        fb.call(nocap_callee, &[slot_ptr], TypeId::VOID, None, None);
        fb.store(slice_holder, global_slot_ptr, 8);

        let c0 = fb.const_int(TypeId::I64, 0);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c72 = fb.const_int(TypeId::I64, 72);
        let slice_ptr_addr = fb.ptr_offset(slice_holder, c8);
        let init_ptr = fb.load(slice_ptr_addr, TypeId::PTR, 8);
        fb.jump(bb_loop);

        fb.switch_to_block(bb_loop);
        let (phi_good_i, phi_good) = fb.phi(TypeId::PTR, &[(bb_entry, init_ptr)]);
        let (phi_bad_slot_i, phi_bad_slot) = fb.phi(TypeId::PTR, &[(bb_entry, slot_ptr)]);
        let (phi_bad_param_i, phi_bad_param) = fb.phi(TypeId::PTR, &[(bb_entry, out_param)]);
        good_phi = phi_good;
        bad_slot_phi = phi_bad_slot;
        bad_param_phi = phi_bad_param;

        let next_good = fb.ptr_offset(phi_good, c72);
        let next_bad_slot = fb.ptr_offset(phi_bad_slot, c8);
        let next_bad_param = fb.ptr_offset(phi_bad_param, c8);
        fb.add_phi_incoming(phi_good_i, bb_loop, next_good);
        fb.add_phi_incoming(phi_bad_slot_i, bb_loop, next_bad_slot);
        fb.add_phi_incoming(phi_bad_param_i, bb_loop, next_bad_param);

        let cond = fb.icmp(ICmpPred::Ne, next_good, init_ptr);
        fb.branch(cond, bb_loop, bb_exit);

        fb.switch_to_block(bb_exit);
        fb.ret(&[c0]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);
    let func = &module.functions[1];
    let escapes = compute_escape_map(func, Some(&effects));
    assert_eq!(escapes[0], EscapeKind::ArgEscape);
    assert_eq!(escapes[1], EscapeKind::GlobalEscape);

    // 1. Slice-loop `Phi(Load(slice+8), PtrOffset(phi, 72))` vs ArgEscape `vec_slot` => NoAlias!
    assert_eq!(
        alias(func, &escapes, slot_ptr, 8, good_phi, 8),
        AliasResult::NoAlias
    );
    // 2. Same `Phi` vs GlobalEscape `esc_slot` => MayAlias!
    assert_eq!(
        alias(func, &escapes, global_slot_ptr, 8, good_phi, 8),
        AliasResult::MayAlias
    );
    // 3. `Phi` carrying `vec_slot` itself => MayAlias!
    assert_eq!(
        alias(func, &escapes, slot_ptr, 8, bad_slot_phi, 8),
        AliasResult::MayAlias
    );
    // 4. Slice-loop `Phi` vs non-captured `NO_ALIAS` param `out_param` => NoAlias!
    assert_eq!(
        alias(func, &escapes, out_param, 8, good_phi, 8),
        AliasResult::NoAlias
    );
    // 5. `Phi` carrying `out_param` itself => MayAlias!
    assert_eq!(
        alias(func, &escapes, out_param, 8, bad_param_phi, 8),
        AliasResult::MayAlias
    );
}
