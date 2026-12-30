use wz_ir::{
    CallTarget, CallingConv, EhClause, FunctionMeta, ICmpPred, InterpConfig, InterpValue,
    Interpreter, Linkage, Module, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId,
    verify_module,
};
use wz_target::OptLevel;

use super::HotFastPathSplitPass;
use crate::passes::InlinePass;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipeline, OptPipelineConfig};

fn test_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn live_inst_count(module: &Module, fid: wz_ir::FuncId) -> usize {
    let f = module.defined_func(fid).unwrap();
    (0..f.blocks.len())
        .map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)).count())
        .sum()
}

fn assert_same_outcome(after: &wz_ir::InterpOutcome, before: &wz_ir::InterpOutcome) {
    assert_eq!(after.status, before.status, "interpreter return status diverged");
    assert_eq!(
        after.memory_digest, before.memory_digest,
        "interpreter memory digest diverged"
    );
}

/// Emits `n` pure wrapping additions to build a realistic non-trivial block body.
fn emit_arith_chain(
    fb: &mut wz_ir::FunctionBuilder<'_>,
    mut acc: wz_ir::ValueId,
    step: wz_ir::ValueId,
    n: usize,
) -> wz_ir::ValueId {
    for _ in 0..n {
        acc = fb.add(acc, step);
    }
    acc
}

#[test]
fn single_entry_single_exit_cold_void_arm_outlines_cleanly() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    // External cold growth helper (takes ptr, i64).
    let grow_fn = mb.declare_extern(
        "alloc::raw_vec::RawVec::grow_one",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
    );

    // Function with a fast path (`len < cap`) and a cold growth slow path (`len == cap`),
    // updating a caller-passed memory slot via `ptr` parameter.
    let fid = mb.declare_function(
        "push_fast_slow",
        vec![TypeId::PTR, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let dst = fb.param(0);
        let len = fb.param(1);
        let cap = fb.param(2);

        let bb0 = fb.create_block();
        let check_bb = fb.create_block();
        let slow_bb = fb.create_block();
        let slow_cont = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c3 = fb.const_int(TypeId::I64, 3);
        let c7 = fb.const_int(TypeId::I64, 7);
        fb.jump(check_bb);

        fb.switch_to_block(check_bb);
        // Hot preamble (>20 insts so caller exceeds 60 live insts overall).
        let pre_v = emit_arith_chain(&mut fb, len, c1, 20);
        let need_grow = fb.icmp(ICmpPred::Eq, len, cap);
        fb.set_branch_weight(check_bb, 1, 2000);
        fb.branch(need_grow, slow_bb, merge_bb);

        // Cold growth region (2 blocks, >35 insts, calls `grow_one`).
        fb.switch_to_block(slow_bb);
        fb.set_block_cold(slow_bb, true);
        let g0 = emit_arith_chain(&mut fb, len, c3, 20);
        fb.call(grow_fn, &[dst, g0], TypeId::VOID, None, None);
        fb.jump(slow_cont);

        fb.switch_to_block(slow_cont);
        fb.set_block_cold(slow_cont, true);
        let g1 = emit_arith_chain(&mut fb, g0, c7, 20);
        fb.store(dst, g1, 8);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let loaded = fb.load(dst, TypeId::I64, 8);
        let res = fb.add(pre_v, loaded);
        fb.ret(&[res]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let insts_before = live_inst_count(&module, fid);
    assert!(insts_before >= 65);

    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    let preserved = HotFastPathSplitPass
        .run(&mut module, &cfg_o3, &mut cache, None)
        .unwrap();
    assert_eq!(preserved, crate::pipeline::PreservedAnalyses::NONE);
    verify_module(&module).unwrap();

    let insts_after = live_inst_count(&module, fid);
    assert!(
        insts_after + 30 < insts_before,
        "expected caller to shrink substantially: before={insts_before}, after={insts_after}"
    );
    assert_eq!(module.functions.len(), 2);
    let outlined = module
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .expect("expected outlined cold helper");
    assert!(outlined.meta.cold);
    assert!(outlined.meta.no_inline);
    assert_eq!(outlined.meta.linkage, Linkage::Internal);
    assert!(!outlined.meta.address_significant);
    assert!(outlined.sig.returns.is_empty());
}

#[test]
fn single_entry_single_exit_live_out_phi_preserves_semantics() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    let fid = mb.declare_function(
        "compute_with_cold_fallback",
        vec![TypeId::I64, TypeId::I1, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let is_cold = fb.param(1);
        let sub_flag = fb.param(2);

        let bb0 = fb.create_block();
        let fast_bb = fb.create_block();
        let cold_entry = fb.create_block();
        let cold_a = fb.create_block();
        let cold_b = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c5 = fb.const_int(TypeId::I64, 5);
        let base = emit_arith_chain(&mut fb, x, c1, 16);
        fb.set_branch_weight(bb0, 1, 2000);
        fb.branch(is_cold, cold_entry, fast_bb);

        fb.switch_to_block(fast_bb);
        let fast_val = emit_arith_chain(&mut fb, base, c1, 8);
        fb.jump(merge_bb);

        // Multi-exit-block cold region supplying DIFFERENT values to `merge_bb`'s Phi!
        fb.switch_to_block(cold_entry);
        fb.set_block_cold(cold_entry, true);
        let mid = emit_arith_chain(&mut fb, base, c2, 16);
        fb.branch(sub_flag, cold_a, cold_b);

        fb.switch_to_block(cold_a);
        fb.set_block_cold(cold_a, true);
        let val_a = emit_arith_chain(&mut fb, mid, c5, 16);
        fb.jump(merge_bb);

        fb.switch_to_block(cold_b);
        fb.set_block_cold(cold_b, true);
        let val_b = emit_arith_chain(&mut fb, mid, c1, 16);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let (_, merged) = fb.phi(
            TypeId::I64,
            &[(fast_bb, fast_val), (cold_a, val_a), (cold_b, val_b)],
        );
        // Also verify a pass-through Phi carrying an outside value (`base`).
        let (_, pass) = fb.phi(
            TypeId::I64,
            &[(fast_bb, x), (cold_a, base), (cold_b, base)],
        );
        let out = fb.add(merged, pass);
        fb.ret(&[out]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let inputs = [
        [
            InterpValue::i64(10),
            InterpValue::bool_val(false),
            InterpValue::bool_val(false),
        ],
        [
            InterpValue::i64(10),
            InterpValue::bool_val(true),
            InterpValue::bool_val(true),
        ],
        [
            InterpValue::i64(10),
            InterpValue::bool_val(true),
            InterpValue::bool_val(false),
        ],
    ];
    let before: Vec<_> = inputs
        .iter()
        .map(|args| {
            Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap()
        })
        .collect();

    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    HotFastPathSplitPass
        .run(&mut module, &cfg_o3, &mut cache, None)
        .unwrap();
    verify_module(&module).unwrap();

    assert_eq!(module.functions.len(), 2);
    let outlined = module
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .expect("expected outlined helper");
    assert_eq!(outlined.sig.returns, vec![TypeId::I64]);

    for (args, expected) in inputs.iter().zip(before.iter()) {
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(fid, args)
            .unwrap();
        assert_same_outcome(&after, expected);
    }
}

#[test]
fn single_entry_tail_return_cold_pair_arm_outlines_and_preserves_semantics() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    let fid = mb.declare_function(
        "eval_with_optional_head",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I32, TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let opt_ptr_int = fb.param(0);
        let x = fb.param(1);

        let bb0 = fb.create_block();
        let cold_head = fb.create_block();
        let cold_tail = fb.create_block();
        let fast_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let zero = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c3 = fb.const_int(TypeId::I64, 3);
        let has_head = fb.icmp(ICmpPred::Ne, opt_ptr_int, zero);
        fb.set_branch_weight(bb0, 1, 2000);
        fb.branch(has_head, cold_head, fast_bb);

        // Cold tail-return arm returning a 2-value pair `(i32, i32)`.
        fb.switch_to_block(cold_head);
        fb.set_block_cold(cold_head, true);
        let a = emit_arith_chain(&mut fb, x, c3, 25);
        fb.jump(cold_tail);

        fb.switch_to_block(cold_tail);
        fb.set_block_cold(cold_tail, true);
        let b = emit_arith_chain(&mut fb, opt_ptr_int, c1, 25);
        let r0 = fb.cast(Opcode::Trunc, a, TypeId::I32);
        let r1 = fb.cast(Opcode::Trunc, b, TypeId::I32);
        fb.ret(&[r0, r1]);

        // Hot fast path.
        fb.switch_to_block(fast_bb);
        let f0 = emit_arith_chain(&mut fb, x, c1, 12);
        let fr0 = fb.cast(Opcode::Trunc, f0, TypeId::I32);
        let fr1 = fb.cast(Opcode::Trunc, x, TypeId::I32);
        fb.ret(&[fr0, fr1]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let cases = [
        [InterpValue::i64(0), InterpValue::i64(42)],
        [InterpValue::i64(99), InterpValue::i64(42)],
    ];
    let before: Vec<_> = cases
        .iter()
        .map(|args| {
            Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap()
        })
        .collect();

    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    HotFastPathSplitPass
        .run(&mut module, &cfg_o3, &mut cache, None)
        .unwrap();
    verify_module(&module).unwrap();

    assert_eq!(module.functions.len(), 2);
    let outlined = module
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .unwrap();
    assert_eq!(outlined.sig.returns, vec![TypeId::I32, TypeId::I32]);

    for (args, expected) in cases.iter().zip(before.iter()) {
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(fid, args)
            .unwrap();
        assert_same_outcome(&after, expected);
    }
}

#[test]
fn local_only_slot_clones_cleanly_while_shared_noescape_slot_is_rejected() {
    let target = test_target();

    // Case A: Region uses a local-only StackSlot (AddrOfSlot in bb0, LifetimeStart/Store/Load/LifetimeEnd in R).
    let mut mb_local = ModuleBuilder::new(target);
    let fid_local = mb_local.declare_function(
        "local_only_slot_fn",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_local.build_function(fid_local);
        let x = fb.param(0);
        let is_cold = fb.param(1);
        let local_slot = fb.create_slot(8, 8);

        let bb0 = fb.create_block();
        let cold_bb = fb.create_block();
        let cold_bb2 = fb.create_block();
        let fast_bb = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let slot_ptr = fb.addr_of_slot(local_slot);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c4 = fb.const_int(TypeId::I64, 4);
        let pre = emit_arith_chain(&mut fb, x, c1, 15);
        fb.set_branch_weight(bb0, 1, 2000);
        fb.branch(is_cold, cold_bb, fast_bb);

        fb.switch_to_block(cold_bb);
        fb.set_block_cold(cold_bb, true);
        fb.lifetime_start(local_slot);
        let c_v = emit_arith_chain(&mut fb, pre, c4, 25);
        fb.store(slot_ptr, c_v, 8);
        fb.jump(cold_bb2);

        fb.switch_to_block(cold_bb2);
        fb.set_block_cold(cold_bb2, true);
        let loaded = fb.load(slot_ptr, TypeId::I64, 8);
        let c_v2 = emit_arith_chain(&mut fb, loaded, c1, 20);
        fb.lifetime_end(local_slot);
        fb.jump(merge_bb);

        fb.switch_to_block(fast_bb);
        let f_v = emit_arith_chain(&mut fb, pre, c1, 10);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let (_, res) = fb.phi(TypeId::I64, &[(cold_bb2, c_v2), (fast_bb, f_v)]);
        fb.ret(&[res]);
        fb.finish();
    }
    let mut mod_local = mb_local.finish();
    verify_module(&mod_local).unwrap();

    let before_cold = Interpreter::new(&mod_local, InterpConfig::default())
        .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(true)])
        .unwrap();
    let before_hot = Interpreter::new(&mod_local, InterpConfig::default())
        .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(false)])
        .unwrap();

    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    HotFastPathSplitPass
        .run(&mut mod_local, &cfg_o3, &mut cache, None)
        .unwrap();
    verify_module(&mod_local).unwrap();

    assert_eq!(mod_local.functions.len(), 2);
    let outlined = mod_local
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .unwrap();
    assert_eq!(
        outlined.slots.len(),
        1,
        "local-only StackSlot must be cloned inside outlined helper"
    );
    let after_cold = Interpreter::new(&mod_local, InterpConfig::default())
        .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(true)])
        .unwrap();
    assert_same_outcome(&after_cold, &before_cold);
    let after_hot = Interpreter::new(&mod_local, InterpConfig::default())
        .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(false)])
        .unwrap();
    assert_same_outcome(&after_hot, &before_hot);

    // Case B: Region touches a shared NON-ESCAPED local StackSlot (used both inside and outside R).
    // Must be REJECTED to protect SroaMem2RegPass / HeapOptPass!
    let mut mb_shared = ModuleBuilder::new(target);
    let fid_shared = mb_shared.declare_function(
        "shared_noescape_slot_fn",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_shared.build_function(fid_shared);
        let x = fb.param(0);
        let is_cold = fb.param(1);
        let shared_slot = fb.create_slot(8, 8);

        let bb0 = fb.create_block();
        let cold_bb = fb.create_block();
        let cold_bb2 = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let slot_ptr = fb.addr_of_slot(shared_slot);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c4 = fb.const_int(TypeId::I64, 4);
        let pre = emit_arith_chain(&mut fb, x, c1, 15);
        fb.store(slot_ptr, pre, 8);
        fb.set_branch_weight(bb0, 1, 2000);
        fb.branch(is_cold, cold_bb, merge_bb);

        fb.switch_to_block(cold_bb);
        fb.set_block_cold(cold_bb, true);
        let loaded = fb.load(slot_ptr, TypeId::I64, 8);
        let c_v = emit_arith_chain(&mut fb, loaded, c4, 30);
        fb.jump(cold_bb2);

        fb.switch_to_block(cold_bb2);
        fb.set_block_cold(cold_bb2, true);
        let c_v2 = emit_arith_chain(&mut fb, c_v, c1, 20);
        fb.store(slot_ptr, c_v2, 8);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let final_v = fb.load(slot_ptr, TypeId::I64, 8);
        fb.ret(&[final_v]);
        fb.finish();
    }
    let mut mod_shared = mb_shared.finish();
    verify_module(&mod_shared).unwrap();

    let mut cache_shared = AnalysisCache::new();
    let pres = HotFastPathSplitPass
        .run(&mut mod_shared, &cfg_o3, &mut cache_shared, None)
        .unwrap();
    assert_eq!(
        pres,
        crate::pipeline::PreservedAnalyses::ALL,
        "shared NoEscape StackSlot region must be rejected"
    );
    assert_eq!(mod_shared.functions.len(), 1);
    verify_module(&mod_shared).unwrap();
}

#[test]
fn end_to_end_split_enables_inlining_of_streaming_fast_path() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    // Synthetic streaming-update function (>200 live insts before split, <50 after split)
    // with a fast path and a heavy cold refresh path.
    let update_fid = mb.declare_function(
        "streaming_update",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(update_fid);
        let acc = fb.param(0);
        let needs_refresh = fb.param(1);

        let bb0 = fb.create_block();
        let fast_bb = fb.create_block();
        let refresh_1 = fb.create_block();
        let refresh_2 = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c3 = fb.const_int(TypeId::I64, 3);
        let c5 = fb.const_int(TypeId::I64, 5);
        fb.branch(needs_refresh, refresh_1, fast_bb);

        // Fast path: lightweight (~10 insts).
        fb.switch_to_block(fast_bb);
        let fval = emit_arith_chain(&mut fb, acc, c1, 8);
        fb.jump(merge_bb);

        // Heavy fallback refresh arm: >190 live insts (no branch_weight needed; triggers criterion (c)).
        fb.switch_to_block(refresh_1);
        let r1 = emit_arith_chain(&mut fb, acc, c3, 100);
        fb.jump(refresh_2);

        fb.switch_to_block(refresh_2);
        let r2 = emit_arith_chain(&mut fb, r1, c5, 95);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let (_, out) = fb.phi(TypeId::I64, &[(fast_bb, fval), (refresh_2, r2)]);
        fb.ret(&[out]);
        fb.finish();
    }

    // Driver function calling `streaming_update` at Tier::Default (>150 threshold blocks 200+ inst callee
    // at 3 call sites before splitting, but inlines cleanly once shrunk to <50 insts!).
    let driver_fid = mb.declare_function(
        "driver",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver_fid);
        let x = fb.param(0);
        let flag = fb.param(1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let v1 = fb
            .call(update_fid, &[x, flag], TypeId::I64, None, None)
            .unwrap();
        let v2 = fb
            .call(update_fid, &[v1, flag], TypeId::I64, None, None)
            .unwrap();
        let v3 = fb
            .call(update_fid, &[v2, flag], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[v3]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let update_insts_before = live_inst_count(&module, update_fid);
    assert!(
        update_insts_before > 200,
        "expected >200 insts before split, got {update_insts_before}"
    );

    let before_hot = Interpreter::new(&module, InterpConfig::default())
        .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(false)])
        .unwrap();
    let before_cold = Interpreter::new(&module, InterpConfig::default())
        .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(true)])
        .unwrap();

    // Run HotFastPathSplitPass alone first to verify shrinking below <50 insts.
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    HotFastPathSplitPass
        .run(&mut module, &cfg_o3, &mut cache, None)
        .unwrap();
    verify_module(&module).unwrap();

    let update_insts_after = live_inst_count(&module, update_fid);
    assert!(
        update_insts_after < 50,
        "expected <50 insts after split, got {update_insts_after}"
    );

    // Now run InlinePass and confirm `streaming_update` inlines into `driver`!
    let mut pipe = OptPipeline::empty(cfg_o3);
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();

    let driver = module.defined_func(driver_fid).unwrap();
    let calls_to_update = (0..driver.blocks.len())
        .flat_map(|bi| driver.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter(|&iid| {
            let inst = driver.insts[iid.index()];
            inst.op == Opcode::Call
                && driver
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_some_and(|cd| cd.target == CallTarget::Direct(update_fid))
        })
        .count();
    assert_eq!(
        calls_to_update, 0,
        "expected InlinePass to inline shrunk streaming_update fast path into driver"
    );

    // Semantics must remain bit-identical on both hot and cold paths.
    let after_hot = Interpreter::new(&module, InterpConfig::default())
        .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(false)])
        .unwrap();
    assert_same_outcome(&after_hot, &before_hot);
    let after_cold = Interpreter::new(&module, InterpConfig::default())
        .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(true)])
        .unwrap();
    assert_same_outcome(&after_cold, &before_cold);
}

#[test]
fn skips_non_o3_levels_eh_functions_and_hot_loop_guards() {
    let target = test_target();

    // Build a splittable module and verify OptLevel::None / Less / Default / Size / MinSize skip it.
    let build_splittable = || {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "splittable",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let cond = fb.param(1);
            let bb0 = fb.create_block();
            let cold1 = fb.create_block();
            let cold2 = fb.create_block();
            let merge = fb.create_block();
            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let pre = emit_arith_chain(&mut fb, x, c1, 20);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(cond, cold1, merge);
            fb.switch_to_block(cold1);
            fb.set_block_cold(cold1, true);
            let v1 = emit_arith_chain(&mut fb, pre, c1, 25);
            fb.jump(cold2);
            fb.switch_to_block(cold2);
            fb.set_block_cold(cold2, true);
            let v2 = emit_arith_chain(&mut fb, v1, c1, 25);
            fb.jump(merge);
            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(bb0, pre), (cold2, v2)]);
            fb.ret(&[res]);
            fb.finish();
        }
        mb.finish()
    };

    for level in [
        OptLevel::None,
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Size,
        OptLevel::MinSize,
    ] {
        let mut m = build_splittable();
        let cfg = OptPipelineConfig::for_level(level, target);
        let mut cache = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut m, &cfg, &mut cache, None)
            .unwrap();
        assert_eq!(
            pres,
            crate::pipeline::PreservedAnalyses::ALL,
            "must skip under {level:?}"
        );
        assert_eq!(m.functions.len(), 1);
    }

    // Itanium EH function splits its non-EH cold branch while keeping Invoke/LandingPad/Resume intact.
    let mut mb_eh = ModuleBuilder::new(target);
    let pers = mb_eh.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let may_throw = mb_eh.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![], CallingConv::Rust),
    );
    let mut eh_meta = FunctionMeta::new(target.features);
    eh_meta.personality = Some(pers);
    let eh_fid = mb_eh.declare_function_with_meta(
        "eh_fn",
        Signature::new(
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        ),
        eh_meta,
    );
    {
        let mut fb = mb_eh.build_function(eh_fid);
        let x = fb.param(0);
        let cond = fb.param(1);
        let bb0 = fb.create_block();
        let cold = fb.create_block();
        let norm = fb.create_block();
        let unwind = fb.create_block();
        let merge = fb.create_block();

        fb.switch_to_block(bb0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let pre = emit_arith_chain(&mut fb, x, c1, 20);
        fb.set_branch_weight(bb0, 1, 2000);
        fb.branch(cond, cold, norm);

        fb.switch_to_block(cold);
        fb.set_block_cold(cold, true);
        let cv = emit_arith_chain(&mut fb, pre, c1, 45);
        fb.jump(merge);

        fb.switch_to_block(norm);
        fb.invoke(may_throw, &[], TypeId::VOID, merge, unwind, None, None);

        fb.switch_to_block(unwind);
        let exn_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, exn) = fb.landingpad(exn_ty, pers, true, vec![EhClause::CatchAll]);
        fb.resume(exn);

        fb.switch_to_block(merge);
        let (_, res) = fb.phi(TypeId::I64, &[(cold, cv), (norm, pre)]);
        fb.ret(&[res]);
        fb.finish();
    }
    let mut mod_eh = mb_eh.finish();
    verify_module(&mod_eh).unwrap();
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache_eh = AnalysisCache::new();
    let pres = HotFastPathSplitPass
        .run(&mut mod_eh, &cfg_o3, &mut cache_eh, None)
        .unwrap();
    assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
    assert_eq!(mod_eh.functions.len(), 2);
    verify_module(&mod_eh).unwrap();
    super::verify_cold_fragment_invariants(&mod_eh).unwrap();
    let split_helper = mod_eh.functions.iter().find(|f| f.name.contains(".__wz_cold_")).unwrap();
    assert!(split_helper.meta.personality.is_none());

    // Main loop after a trivial early-return guard (`if n == 0 { return 0; } for ...`) must NOT be outlined.
    let mut mb_loop = ModuleBuilder::new(target);
    let loop_fid = mb_loop.declare_function(
        "sum_with_empty_guard",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_loop.build_function(loop_fid);
        let n = fb.param(0);
        let bb0 = fb.create_block();
        let empty_ret = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(bb0);
        let z = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let is_zero = fb.icmp(ICmpPred::Eq, n, z);
        fb.branch(is_zero, empty_ret, hdr);

        fb.switch_to_block(empty_ret);
        fb.ret(&[z]);

        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let more = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(more, body, exit);

        fb.switch_to_block(body);
        let next_acc = emit_arith_chain(&mut fb, acc, one, 65);
        let next_i = fb.add(i, one);
        fb.add_phi_incoming(ip, body, next_i);
        fb.add_phi_incoming(ap, body, next_acc);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut mod_loop = mb_loop.finish();
    verify_module(&mod_loop).unwrap();
    let mut cache_loop = AnalysisCache::new();
    let pres = HotFastPathSplitPass
        .run(&mut mod_loop, &cfg_o3, &mut cache_loop, None)
        .unwrap();
    assert_eq!(
        pres,
        crate::pipeline::PreservedAnalyses::ALL,
        "main hot loop after trivial early-return guard must NOT be outlined"
    );
    assert_eq!(mod_loop.functions.len(), 1);
}

#[test]
fn static_cold_arm_in_outer_loop_only_splits_without_an_inner_loop() {
    let target = test_target();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for nested in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "cold_arm",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let dst = fb.param(0);
        let n = fb.param(1);
        let entry = fb.create_block();
        let outer = fb.create_block();
        let arm = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(outer);

        fb.switch_to_block(outer);
        let (ip, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let first = fb.icmp(ICmpPred::Eq, i, zero);
        fb.set_branch_weight(outer, 1, 2000);
        fb.branch(first, arm, latch);

        fb.switch_to_block(arm);
        let value = emit_arith_chain(&mut fb, n, one, 64);
        if nested {
            let inner = fb.create_block();
            let body = fb.create_block();
            fb.jump(inner);
            fb.switch_to_block(inner);
            let (jp, j) = fb.phi(TypeId::I64, &[(arm, zero)]);
            let more = fb.icmp(ICmpPred::Ult, j, n);
            fb.branch(more, body, latch);
            fb.switch_to_block(body);
            fb.store(dst, value, 8);
            let next = fb.add(j, one);
            fb.add_phi_incoming(jp, body, next);
            fb.jump(inner);
        } else {
            fb.store(dst, value, 8);
            fb.jump(latch);
        }

        fb.switch_to_block(latch);
        let next = fb.add(i, one);
        fb.add_phi_incoming(ip, latch, next);
        let more = fb.icmp(ICmpPred::Ult, next, n);
        fb.branch(more, outer, exit);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        HotFastPathSplitPass
            .run(&mut module, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&module).unwrap();
        assert_eq!(module.functions.len(), if nested { 1 } else { 2 });
    }
}

#[test]
fn protects_unannotated_one_sided_if_inside_hot_loop_while_outlining_multi_pred_fallback() {
    let target = test_target();
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    // Case A: Unannotated 1-sided `if` inside a hot loop (no cold signal, no inner loop)
    // must NOT be outlined (protects hot BFS/search loops).
    let mut mb_hot_if = ModuleBuilder::new(target);
    let helper_call = mb_hot_if.declare_extern(
        "regular_push",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
    );
    let fid_hot = mb_hot_if.declare_function(
        "hot_loop_with_if",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_hot_if.build_function(fid_hot);
        let n = fb.param(0);
        let bb0 = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let if_then = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(bb0);
        let z = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let more = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(more, body, exit);

        fb.switch_to_block(body);
        let cond = fb.icmp(ICmpPred::Ne, i, z);
        fb.branch(cond, if_then, latch);

        fb.switch_to_block(if_then);
        let v1 = emit_arith_chain(&mut fb, acc, one, 40);
        let v2 = fb
            .call(helper_call, &[v1], TypeId::I64, None, None)
            .unwrap();
        let v3 = emit_arith_chain(&mut fb, v2, one, 25);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let (_, next_acc) = fb.phi(TypeId::I64, &[(body, acc), (if_then, v3)]);
        let next_i = fb.add(i, one);
        fb.add_phi_incoming(ip, latch, next_i);
        fb.add_phi_incoming(ap, latch, next_acc);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut mod_hot = mb_hot_if.finish();
    verify_module(&mod_hot).unwrap();
    let mut cache_hot = AnalysisCache::new();
    let pres = HotFastPathSplitPass
        .run(&mut mod_hot, &cfg_o3, &mut cache_hot, None)
        .unwrap();
    assert_eq!(
        pres,
        crate::pipeline::PreservedAnalyses::ALL,
        "unannotated 1-sided if inside hot loop must NOT be outlined"
    );
    assert_eq!(mod_hot.functions.len(), 1);

    // Case B: Chained `match` fallback arm (`>= 2` outside preds, inner loop, >40 insts)
    // inside an outer loop (modeled on `match (a, b) { (1, 1) => fast1, (1, 2) => fast2, _ => fallback }`)
    // MUST outline ONLY the fallback arm while keeping both fast arms inline!
    let mut mb_fb = ModuleBuilder::new(target);
    let fid_fb = mb_fb.declare_function(
        "outer_loop_with_match_fallback",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_fb.build_function(fid_fb);
        let iters = fb.param(0);
        let tag_a = fb.param(1);
        let tag_b = fb.param(2);

        let bb0 = fb.create_block();
        let hdr = fb.create_block();
        let check_a = fb.create_block();
        let check_b1 = fb.create_block();
        let check_b2 = fb.create_block();
        let fast1 = fb.create_block();
        let fast2 = fb.create_block();
        let fb_entry = fb.create_block();
        let fb_loop = fb.create_block();
        let fb_body = fb.create_block();
        let fb_done = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(bb0);
        let z = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let two = fb.const_int(TypeId::I64, 2);
        let four = fb.const_int(TypeId::I64, 4);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let more = fb.icmp(ICmpPred::Ult, i, iters);
        fb.branch(more, check_a, exit);

        fb.switch_to_block(check_a);
        let a_is_one = fb.icmp(ICmpPred::Eq, tag_a, one);
        fb.branch(a_is_one, check_b1, fb_entry);

        fb.switch_to_block(check_b1);
        let b_is_one = fb.icmp(ICmpPred::Eq, tag_b, one);
        fb.branch(b_is_one, fast1, check_b2);

        fb.switch_to_block(check_b2);
        let b_is_two = fb.icmp(ICmpPred::Eq, tag_b, two);
        fb.branch(b_is_two, fast2, fb_entry);

        fb.switch_to_block(fast1);
        let f1 = emit_arith_chain(&mut fb, acc, one, 6);
        fb.jump(latch);

        fb.switch_to_block(fast2);
        let f2 = emit_arith_chain(&mut fb, acc, two, 6);
        fb.jump(latch);

        // Multi-pred fallback arm (`outside_preds = [check_a, check_b2]`) with an inner loop.
        fb.switch_to_block(fb_entry);
        let init_fb = emit_arith_chain(&mut fb, acc, one, 15);
        fb.jump(fb_loop);

        fb.switch_to_block(fb_loop);
        let (kp, k) = fb.phi(TypeId::I64, &[(fb_entry, z)]);
        let (sp, sum) = fb.phi(TypeId::I64, &[(fb_entry, init_fb)]);
        let k_more = fb.icmp(ICmpPred::Ult, k, four);
        fb.branch(k_more, fb_body, fb_done);

        fb.switch_to_block(fb_body);
        let next_sum = emit_arith_chain(&mut fb, sum, two, 25);
        let next_k = fb.add(k, one);
        fb.add_phi_incoming(kp, fb_body, next_k);
        fb.add_phi_incoming(sp, fb_body, next_sum);
        fb.jump(fb_loop);

        fb.switch_to_block(fb_done);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let (_, next_acc) =
            fb.phi(TypeId::I64, &[(fast1, f1), (fast2, f2), (fb_done, sum)]);
        let next_i = fb.add(i, one);
        fb.add_phi_incoming(ip, latch, next_i);
        fb.add_phi_incoming(ap, latch, next_acc);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let mut mod_fb = mb_fb.finish();
    verify_module(&mod_fb).unwrap();

    let cases = [
        [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(1)],
        [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(2)],
        [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(9)],
        [InterpValue::i64(3), InterpValue::i64(0), InterpValue::i64(1)],
    ];
    let before: Vec<_> = cases
        .iter()
        .map(|args| {
            Interpreter::new(&mod_fb, InterpConfig::default())
                .run(fid_fb, args)
                .unwrap()
        })
        .collect();

    let mut cache_fb = AnalysisCache::new();
    let pres_fb = HotFastPathSplitPass
        .run(&mut mod_fb, &cfg_o3, &mut cache_fb, None)
        .unwrap();
    assert_eq!(pres_fb, crate::pipeline::PreservedAnalyses::NONE);
    verify_module(&mod_fb).unwrap();
    assert_eq!(mod_fb.functions.len(), 2);

    for (idx, (args, expected)) in cases.iter().zip(before.iter()).enumerate() {
        let after = Interpreter::new(&mod_fb, InterpConfig::default())
            .run(fid_fb, args)
            .unwrap();
        assert_same_outcome(&after, expected);
        if idx < 2 {
            // Both fast paths `(1, 1)` and `(1, 2)` must remain completely inline (zero extra steps).
            assert_eq!(after.steps_executed, expected.steps_executed);
        }
    }
    // Heuristic fallback helper must NOT be stamped `meta.cold = true` (preserves Tier::Hot
    // optimization for its own inner loop) while staying `meta.no_inline = true`.
    let outlined_fb = mod_fb
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .unwrap();
    assert!(!outlined_fb.meta.cold);
    assert!(outlined_fb.meta.no_inline);
}

#[test]
fn levenshtein_loop_bypass_with_alloc_and_bounds_check_is_never_split() {
    // Regression test for the 6.7x `levenshtein` regression:
    // `for i in 0..n { for j in 0..n { if i == j { continue; } vec![0; m]; <DP loop with bounds check> } }`
    // Tests BOTH direct bypass (`sib == j_latch`) AND separate continue trampoline (`cont_bb -> j_latch`).
    let target = test_target();
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    for use_separate_continue_block in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let alloc_zeroed = mb.declare_extern(
            "__rust_alloc_zeroed",
            Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let panic_bounds = mb.declare_extern(
            "core::panicking::panic_bounds_check",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function(
            "levenshtein_driver",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let m = fb.param(1);

            let bb0 = fb.create_block();
            let i_hdr = fb.create_block();
            let i_body = fb.create_block();
            let j_hdr = fb.create_block();
            let j_body = fb.create_block();
            let cont_bb = use_separate_continue_block.then(|| fb.create_block());
            let lev_entry = fb.create_block();
            let dp_hdr = fb.create_block();
            let dp_body = fb.create_block();
            let dp_ok = fb.create_block();
            let dp_panic = fb.create_block();
            let lev_done = fb.create_block();
            let j_latch = fb.create_block();
            let i_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let eight = fb.const_int(TypeId::I64, 8);
            let pre = emit_arith_chain(&mut fb, n, one, 25);
            fb.jump(i_hdr);

            fb.switch_to_block(i_hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (tp, total) = fb.phi(TypeId::I64, &[(bb0, pre)]);
            let i_more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(i_more, i_body, exit);

            fb.switch_to_block(i_body);
            fb.jump(j_hdr);

            fb.switch_to_block(j_hdr);
            let (jp, j) = fb.phi(TypeId::I64, &[(i_body, z)]);
            let (jtp, j_total) = fb.phi(TypeId::I64, &[(i_body, total)]);
            let j_more = fb.icmp(ICmpPred::Ult, j, n);
            fb.branch(j_more, j_body, i_latch);

            fb.switch_to_block(j_body);
            let same = fb.icmp(ICmpPred::Eq, i, j);
            if let Some(cbb) = cont_bb {
                fb.branch(same, cbb, lev_entry);
                fb.switch_to_block(cbb);
                fb.jump(j_latch);
            } else {
                fb.branch(same, j_latch, lev_entry);
            }

            // Inlined `levenshtein_distance`: allocates `vec![0; m]`, runs inner DP loop
            // with slice bounds check (`panic_bounds_check`), and deallocates (>120 insts).
            fb.switch_to_block(lev_entry);
            let buf = fb
                .call(alloc_zeroed, &[m, eight], TypeId::PTR, None, None)
                .unwrap();
            let dp_init = emit_arith_chain(&mut fb, j_total, one, 20);
            fb.jump(dp_hdr);

            fb.switch_to_block(dp_hdr);
            let (kp, k) = fb.phi(TypeId::I64, &[(lev_entry, z)]);
            let (dp_ap, dp_acc) = fb.phi(TypeId::I64, &[(lev_entry, dp_init)]);
            let k_more = fb.icmp(ICmpPred::Ult, k, m);
            fb.branch(k_more, dp_body, lev_done);

            fb.switch_to_block(dp_body);
            let in_bounds = fb.icmp(ICmpPred::Ult, k, m);
            fb.branch(in_bounds, dp_ok, dp_panic);

            fb.switch_to_block(dp_panic);
            fb.set_block_cold(dp_panic, true);
            fb.call(panic_bounds, &[k, m], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(dp_ok);
            let next_dp = emit_arith_chain(&mut fb, dp_acc, one, 75);
            let next_k = fb.add(k, one);
            fb.add_phi_incoming(kp, dp_ok, next_k);
            fb.add_phi_incoming(dp_ap, dp_ok, next_dp);
            fb.jump(dp_hdr);

            fb.switch_to_block(lev_done);
            fb.call(dealloc, &[buf, m, eight], TypeId::VOID, None, None);
            fb.jump(j_latch);

            fb.switch_to_block(j_latch);
            let latch_bypass_pred = cont_bb.unwrap_or(j_body);
            let (_, j_next_total) =
                fb.phi(TypeId::I64, &[(latch_bypass_pred, j_total), (lev_done, dp_acc)]);
            let next_j = fb.add(j, one);
            fb.add_phi_incoming(jp, j_latch, next_j);
            fb.add_phi_incoming(jtp, j_latch, j_next_total);
            fb.jump(j_hdr);

            fb.switch_to_block(i_latch);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, i_latch, next_i);
            fb.add_phi_incoming(tp, i_latch, j_total);
            fb.jump(i_hdr);

            fb.switch_to_block(exit);
            fb.ret(&[total]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        assert!(
            live_inst_count(&module, fid) > 130,
            "caller must exceed LARGE_CALLER_MIN_INSTS"
        );

        let mut cache = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(
            pres,
            crate::pipeline::PreservedAnalyses::ALL,
            "levenshtein hot DP loop after `if i == j {{ continue; }}` must NEVER be split (separate_continue={use_separate_continue_block})"
        );
        assert_eq!(module.functions.len(), 1);
        verify_module(&module).unwrap();
    }
}

#[test]
fn loop_carried_stack_slot_without_lifetime_start_is_never_cloned() {
    // Soundness regression test: when `R` is inside a loop (`pred_max_loop_depth > 0`),
    // a `StackSlot` whose touches are all inside `R` MUST NOT be cloned into `helper`'s
    // local stack frame unless `slot` has a `LifetimeStart` inside `R` dominating every
    // touch of `slot` in `R` (and preceding all other touches in that block).
    let target = test_target();
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Mode {
        /// 8B scalar slot, NO LifetimeStart -> carries state across loop iterations; must NOT clone or split.
        ScalarCarriedNoLs,
        /// 128B (>64B) buffer slot, NO LifetimeStart -> carries state across loop iterations;
        /// may outline ONLY by passing caller's slot pointer via `live_in` (0 cloned slots!).
        LargeBufCarriedNoLs,
        /// 8B scalar slot with `Load` BEFORE `LifetimeStart` in `R_entry` -> must NOT clone!
        LoadBeforeLsInEntry,
        /// 8B scalar slot with `LifetimeStart` dominating all uses in `R` -> cleanly clones!
        DominatingLsInEntry,
    }

    for mode in [
        Mode::ScalarCarriedNoLs,
        Mode::LargeBufCarriedNoLs,
        Mode::LoadBeforeLsInEntry,
        Mode::DominatingLsInEntry,
    ] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_slot_case",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let slot_size = if mode == Mode::LargeBufCarriedNoLs {
                128
            } else {
                8
            };
            let slot = fb.create_slot(slot_size, 8);

            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let cold_entry = fb.create_block();
            let cold_init = fb.create_block();
            let cold_load = fb.create_block();
            let cold_tail = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let slot_ptr = fb.addr_of_slot(slot);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let three = fb.const_int(TypeId::I64, 3);
            let pre = emit_arith_chain(&mut fb, n, one, 16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, pre)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let take_cold = fb.icmp(ICmpPred::Ugt, i, z);
            fb.set_branch_weight(body, 1, 2000);
            fb.branch(take_cold, cold_entry, latch);

            // Cold region inside loop (`pred_max_loop_depth == 1`).
            fb.switch_to_block(cold_entry);
            fb.set_block_cold(cold_entry, true);
            let is_first = fb.icmp(ICmpPred::Eq, i, one);
            match mode {
                Mode::ScalarCarriedNoLs | Mode::LargeBufCarriedNoLs => {
                    // On i == 1, initialize slot without reading uninit memory;
                    // on i > 1, load the value carried across iterations in `slot`!
                    fb.branch(is_first, cold_init, cold_load);
                }
                Mode::LoadBeforeLsInEntry => {
                    // Non-dominating `LifetimeStart` in `cold_init` only (`cold_load` reads
                    // previous iteration before any `LifetimeStart`).
                    fb.branch(is_first, cold_init, cold_load);
                }
                Mode::DominatingLsInEntry => {
                    fb.lifetime_start(slot);
                    fb.store(slot_ptr, acc, 8);
                    fb.branch(is_first, cold_init, cold_load);
                }
            }

            fb.switch_to_block(cold_init);
            fb.set_block_cold(cold_init, true);
            let v_init = match mode {
                Mode::LoadBeforeLsInEntry => {
                    fb.lifetime_start(slot);
                    acc
                }
                Mode::DominatingLsInEntry => fb.load(slot_ptr, TypeId::I64, 8),
                _ => acc,
            };
            fb.jump(cold_tail);

            fb.switch_to_block(cold_load);
            fb.set_block_cold(cold_load, true);
            let v_load = fb.load(slot_ptr, TypeId::I64, 8);
            fb.jump(cold_tail);

            fb.switch_to_block(cold_tail);
            fb.set_block_cold(cold_tail, true);
            let (_, val_in) = fb.phi(TypeId::I64, &[(cold_init, v_init), (cold_load, v_load)]);
            let updated = emit_arith_chain(&mut fb, val_in, three, 45);
            fb.store(slot_ptr, updated, 8);
            if mode == Mode::DominatingLsInEntry {
                fb.lifetime_end(slot);
            }
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, next_acc) = fb.phi(TypeId::I64, &[(body, acc), (cold_tail, updated)]);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, latch, next_i);
            fb.add_phi_incoming(ap, latch, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let before_interp = Interpreter::new(&module, InterpConfig::default())
            .run(fid, &[InterpValue::i64(5)])
            .unwrap();

        let mut cache = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        match mode {
            Mode::ScalarCarriedNoLs | Mode::LoadBeforeLsInEntry => {
                assert_eq!(
                    pres,
                    crate::pipeline::PreservedAnalyses::ALL,
                    "loop-carried 8B slot without dominating LifetimeStart must NOT be cloned or split"
                );
                assert_eq!(module.functions.len(), 1);
            }
            Mode::LargeBufCarriedNoLs => {
                assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
                assert_eq!(module.functions.len(), 2);
                let helper = module
                    .functions
                    .iter()
                    .find(|f| f.name.contains(".__wz_cold_"))
                    .unwrap();
                assert_eq!(
                    helper.slots.len(),
                    0,
                    "loop-carried >64B slot without LifetimeStart must be passed by pointer, NEVER cloned"
                );
            }
            Mode::DominatingLsInEntry => {
                assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
                assert_eq!(module.functions.len(), 2);
                let helper = module
                    .functions
                    .iter()
                    .find(|f| f.name.contains(".__wz_cold_"))
                    .unwrap();
                assert_eq!(
                    helper.slots.len(),
                    1,
                    "in-loop slot with dominating LifetimeStart must clone cleanly into helper"
                );
            }
        }

        let after = Interpreter::new(&module, InterpConfig::default())
            .run(fid, &[InterpValue::i64(5)])
            .unwrap();
        assert_same_outcome(&after, &before_interp);
    }
}

#[test]
fn network_update_pattern_splits_fallback_with_dyn_indexed_slots_and_preserves_fast_arms() {
    // Modeled on Stardust's `Network::update`:
    // - Two small (12B) `NoEscape` scratch arrays `added`/`removed` written via dynamic
    //   `PtrOffset` (`idx * 3`) in an outer diff loop;
    // - Outer perspective loop (`for p in 0..2`) containing `match (n_add, n_sub)`:
    //   * `(1, 1)` -> fast loop 1 (with cold bounds-check panic block)
    //   * `(1, 2)` -> fast loop 2 (with cold bounds-check panic block)
    //   * `_`      -> heavy multi-row fallback arm (`outside_preds = 2`, inner loop reading
    //                 `added`/`removed`, plus an `R`-local scratch slot with dominating
    //                 `LifetimeStart`/`LifetimeEnd`).
    // Confirms:
    // 1. ONLY the `(adds, subs)` fallback arm outlines (neither fast arm nor diff loop splits).
    // 2. The outlined helper keeps `meta.cold == false` + `meta.no_inline == true` so its
    //    own inner loop stays `Tier::Hot`, while its caller trampoline is marked `cold = true`.
    // 3. `wz_ir::interp` produces bit-identical results across all fast & fallback inputs,
    //    with zero extra steps on the `(1, 1)` and `(1, 2)` fast paths.
    let target = test_target();
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    let mut mb = ModuleBuilder::new(target);
    let panic_bounds = mb.declare_extern(
        "core::panicking::panic_bounds_check",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
    );

    let fid = mb.declare_function(
        "network_update_like",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let h = fb.param(0);
        let n_add = fb.param(1);
        let n_sub = fb.param(2);
        let seed = fb.param(3);

        // `added: [u8; 12]` and `removed: [u8; 12]` (`NoEscape`, dynamically indexed!).
        let added_slot = fb.create_slot(12, 1);
        let removed_slot = fb.create_slot(12, 1);
        // `R`-local scratch slot inside the fallback arm (with dominating LifetimeStart).
        let fb_scratch_slot = fb.create_slot(8, 8);

        let bb0 = fb.create_block();
        let diff_hdr = fb.create_block();
        let diff_body = fb.create_block();
        let diff_skip = fb.create_block();
        let diff_work = fb.create_block();
        let diff_done = fb.create_block();
        let persp_hdr = fb.create_block();
        let check_add = fb.create_block();
        let check_sub1 = fb.create_block();
        let check_sub2 = fb.create_block();
        let fast1_entry = fb.create_block();
        let fast1_hdr = fb.create_block();
        let fast1_body = fb.create_block();
        let fast1_ok = fb.create_block();
        let fast1_panic = fb.create_block();
        let fast1_done = fb.create_block();
        let fast2_entry = fb.create_block();
        let fast2_hdr = fb.create_block();
        let fast2_body = fb.create_block();
        let fast2_ok = fb.create_block();
        let fast2_panic = fb.create_block();
        let fast2_done = fb.create_block();
        let fb_entry = fb.create_block();
        let fb_hdr = fb.create_block();
        let fb_body = fb.create_block();
        let fb_done = fb.create_block();
        let persp_latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(bb0);
        let added_ptr = fb.addr_of_slot(added_slot);
        let removed_ptr = fb.addr_of_slot(removed_slot);
        let fb_scratch_ptr = fb.addr_of_slot(fb_scratch_slot);
        let z = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let two = fb.const_int(TypeId::I64, 2);
        let three = fb.const_int(TypeId::I64, 3);
        let four = fb.const_int(TypeId::I64, 4);
        let z8 = fb.const_int(TypeId::I8, 0);
        // Zero-initialize `added` and `removed`.
        let c12 = fb.const_int(TypeId::I64, 12);
        fb.memset(added_ptr, z8, c12, 1, false);
        fb.memset(removed_ptr, z8, c12, 1, false);
        fb.jump(diff_hdr);

        // Top diff loop: dynamically indexes `added[idx * 3]` and `removed[idx * 3]`,
        // guarded by a trivial `continue` bypass (`diff_skip`) just like `Network::update` `bb66`.
        fb.switch_to_block(diff_hdr);
        let (dp_i, di) = fb.phi(TypeId::I64, &[(bb0, z)]);
        let d_more = fb.icmp(ICmpPred::Ult, di, four);
        fb.branch(d_more, diff_body, diff_done);

        fb.switch_to_block(diff_body);
        let is_unused = fb.icmp(ICmpPred::Uge, di, four);
        fb.branch(is_unused, diff_skip, diff_work);

        fb.switch_to_block(diff_skip);
        let next_di_skip = fb.add(di, one);
        fb.add_phi_incoming(dp_i, diff_skip, next_di_skip);
        fb.jump(diff_hdr);

        fb.switch_to_block(diff_work);
        let byte_off = fb.mul(di, three);
        let add_elem = fb.ptr_offset(added_ptr, byte_off);
        let rem_elem = fb.ptr_offset(removed_ptr, byte_off);
        let v_add = fb.add(seed, di);
        let v_add8 = fb.cast(Opcode::Trunc, v_add, TypeId::I8);
        fb.store(add_elem, v_add8, 1);
        let v_rem = fb.add(v_add, one);
        let v_rem8 = fb.cast(Opcode::Trunc, v_rem, TypeId::I8);
        fb.store(rem_elem, v_rem8, 1);
        let next_di = fb.add(di, one);
        fb.add_phi_incoming(dp_i, diff_work, next_di);
        fb.jump(diff_hdr);

        fb.switch_to_block(diff_done);
        fb.jump(persp_hdr);

        // Outer perspective loop (`for p in 0..2`, depth 1).
        fb.switch_to_block(persp_hdr);
        let (pp, p) = fb.phi(TypeId::I64, &[(diff_done, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(diff_done, z)]);
        let p_more = fb.icmp(ICmpPred::Ult, p, two);
        fb.branch(p_more, check_add, exit);

        fb.switch_to_block(check_add);
        let add_is_1 = fb.icmp(ICmpPred::Eq, n_add, one);
        fb.branch(add_is_1, check_sub1, fb_entry);

        fb.switch_to_block(check_sub1);
        let sub_is_1 = fb.icmp(ICmpPred::Eq, n_sub, one);
        fb.branch(sub_is_1, fast1_entry, check_sub2);

        fb.switch_to_block(check_sub2);
        let sub_is_2 = fb.icmp(ICmpPred::Eq, n_sub, two);
        fb.branch(sub_is_2, fast2_entry, fb_entry);

        // Fast arm 1: `(1, 1)` loop reading `added[0]` and `removed[0]`, with cold bounds check.
        fb.switch_to_block(fast1_entry);
        let a0_b = fb.load(added_ptr, TypeId::I8, 1);
        let a0 = fb.cast(Opcode::ZExt, a0_b, TypeId::I64);
        let r0_b = fb.load(removed_ptr, TypeId::I8, 1);
        let r0 = fb.cast(Opcode::ZExt, r0_b, TypeId::I64);
        let f1_delta = fb.sub(a0, r0);
        fb.jump(fast1_hdr);

        fb.switch_to_block(fast1_hdr);
        let (f1_ip, f1_i) = fb.phi(TypeId::I64, &[(fast1_entry, z)]);
        let (f1_ap, f1_acc) = fb.phi(TypeId::I64, &[(fast1_entry, acc)]);
        let f1_more = fb.icmp(ICmpPred::Ult, f1_i, h);
        fb.branch(f1_more, fast1_body, fast1_done);

        fb.switch_to_block(fast1_body);
        let f1_inb = fb.icmp(ICmpPred::Ult, f1_i, h);
        fb.branch(f1_inb, fast1_ok, fast1_panic);

        fb.switch_to_block(fast1_panic);
        fb.set_block_cold(fast1_panic, true);
        fb.call(panic_bounds, &[f1_i, h], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(fast1_ok);
        let f1_next = fb.add(f1_acc, f1_delta);
        let f1_ni = fb.add(f1_i, one);
        fb.add_phi_incoming(f1_ip, fast1_ok, f1_ni);
        fb.add_phi_incoming(f1_ap, fast1_ok, f1_next);
        fb.jump(fast1_hdr);

        fb.switch_to_block(fast1_done);
        fb.jump(persp_latch);

        // Fast arm 2: `(1, 2)` loop reading `added[0]`, `removed[0]`, `removed[3]`, with cold bounds check.
        fb.switch_to_block(fast2_entry);
        let f2_a0_b = fb.load(added_ptr, TypeId::I8, 1);
        let f2_a0 = fb.cast(Opcode::ZExt, f2_a0_b, TypeId::I64);
        let f2_r0_b = fb.load(removed_ptr, TypeId::I8, 1);
        let f2_r0 = fb.cast(Opcode::ZExt, f2_r0_b, TypeId::I64);
        let rem1_ptr = fb.ptr_offset(removed_ptr, three);
        let f2_r1_b = fb.load(rem1_ptr, TypeId::I8, 1);
        let f2_r1 = fb.cast(Opcode::ZExt, f2_r1_b, TypeId::I64);
        let f2_d0 = fb.sub(f2_a0, f2_r0);
        let f2_delta = fb.sub(f2_d0, f2_r1);
        fb.jump(fast2_hdr);

        fb.switch_to_block(fast2_hdr);
        let (f2_ip, f2_i) = fb.phi(TypeId::I64, &[(fast2_entry, z)]);
        let (f2_ap, f2_acc) = fb.phi(TypeId::I64, &[(fast2_entry, acc)]);
        let f2_more = fb.icmp(ICmpPred::Ult, f2_i, h);
        fb.branch(f2_more, fast2_body, fast2_done);

        fb.switch_to_block(fast2_body);
        let f2_inb = fb.icmp(ICmpPred::Ult, f2_i, h);
        fb.branch(f2_inb, fast2_ok, fast2_panic);

        fb.switch_to_block(fast2_panic);
        fb.set_block_cold(fast2_panic, true);
        fb.call(panic_bounds, &[f2_i, h], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(fast2_ok);
        let f2_next = fb.add(f2_acc, f2_delta);
        let f2_ni = fb.add(f2_i, one);
        fb.add_phi_incoming(f2_ip, fast2_ok, f2_ni);
        fb.add_phi_incoming(f2_ap, fast2_ok, f2_next);
        fb.jump(fast2_hdr);

        fb.switch_to_block(fast2_done);
        fb.jump(persp_latch);

        // Multi-row fallback arm (`outside_preds = [check_add, check_sub2]`):
        // reads dynamically-indexed `added` and `removed`, uses an `R`-local scratch slot
        // with dominating `LifetimeStart`/`LifetimeEnd`, and loops over `0..n_add`.
        fb.switch_to_block(fb_entry);
        fb.lifetime_start(fb_scratch_slot);
        let fb_seed = emit_arith_chain(&mut fb, acc, one, 16);
        fb.store(fb_scratch_ptr, fb_seed, 8);
        fb.jump(fb_hdr);

        fb.switch_to_block(fb_hdr);
        let (fb_ip, fb_i) = fb.phi(TypeId::I64, &[(fb_entry, z)]);
        let fb_more = fb.icmp(ICmpPred::Ult, fb_i, n_add);
        fb.branch(fb_more, fb_body, fb_done);

        fb.switch_to_block(fb_body);
        let cur_s = fb.load(fb_scratch_ptr, TypeId::I64, 8);
        let fb_off = fb.mul(fb_i, three);
        let fb_ap = fb.ptr_offset(added_ptr, fb_off);
        let fb_rp = fb.ptr_offset(removed_ptr, fb_off);
        let fb_ab = fb.load(fb_ap, TypeId::I8, 1);
        let fb_rb = fb.load(fb_rp, TypeId::I8, 1);
        let fb_a = fb.cast(Opcode::ZExt, fb_ab, TypeId::I64);
        let fb_r = fb.cast(Opcode::ZExt, fb_rb, TypeId::I64);
        let fb_step = fb.add(fb_a, fb_r);
        let fb_tmp = fb.add(cur_s, fb_step);
        let fb_heavy = emit_arith_chain(&mut fb, fb_tmp, n_sub, 30);
        let fb_next = fb.add(fb_heavy, h);
        fb.store(fb_scratch_ptr, fb_next, 8);
        let fb_ni = fb.add(fb_i, one);
        fb.add_phi_incoming(fb_ip, fb_body, fb_ni);
        fb.jump(fb_hdr);

        fb.switch_to_block(fb_done);
        let fb_res = fb.load(fb_scratch_ptr, TypeId::I64, 8);
        fb.lifetime_end(fb_scratch_slot);
        fb.jump(persp_latch);

        fb.switch_to_block(persp_latch);
        let (_, next_acc) = fb.phi(
            TypeId::I64,
            &[(fast1_done, f1_acc), (fast2_done, f2_acc), (fb_done, fb_res)],
        );
        let next_p = fb.add(p, one);
        fb.add_phi_incoming(pp, persp_latch, next_p);
        fb.add_phi_incoming(ap, persp_latch, next_acc);
        fb.jump(persp_hdr);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let cases = [
        // Fast path 1: `(1, 1)`
        [
            InterpValue::i64(4),
            InterpValue::i64(1),
            InterpValue::i64(1),
            InterpValue::i64(10),
        ],
        // Fast path 2: `(1, 2)`
        [
            InterpValue::i64(4),
            InterpValue::i64(1),
            InterpValue::i64(2),
            InterpValue::i64(10),
        ],
        // Fallback via pred 1 (`n_add == 2 != 1`)
        [
            InterpValue::i64(4),
            InterpValue::i64(2),
            InterpValue::i64(1),
            InterpValue::i64(10),
        ],
        // Fallback via pred 2 (`n_add == 1, n_sub == 3`)
        [
            InterpValue::i64(4),
            InterpValue::i64(1),
            InterpValue::i64(3),
            InterpValue::i64(10),
        ],
    ];
    let before: Vec<_> = cases
        .iter()
        .map(|args| {
            Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap()
        })
        .collect();

    let insts_before = live_inst_count(&module, fid);
    let mut cache = AnalysisCache::new();
    let pres = HotFastPathSplitPass
        .run(&mut module, &cfg_o3, &mut cache, None)
        .unwrap();
    assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
    verify_module(&module).unwrap();

    // Exactly 1 helper (the multi-row fallback arm ONLY — neither fast loop nor diff loop!).
    assert_eq!(
        module.functions.len(),
        2,
        "expected exactly 1 outlined fallback helper"
    );
    let insts_after = live_inst_count(&module, fid);
    assert!(
        insts_after + 40 < insts_before,
        "expected hot caller to shrink substantially: before={insts_before}, after={insts_after}"
    );

    let helper = module
        .functions
        .iter()
        .find(|f| f.name.contains(".__wz_cold_"))
        .expect("expected outlined fallback helper");
    assert!(!helper.meta.cold, "heuristic fallback helper must not be meta.cold");
    assert!(helper.meta.no_inline, "outlined helper must be meta.no_inline");
    assert_eq!(
        helper.slots.len(),
        1,
        "R-local scratch slot with dominating LifetimeStart must clone while added/removed pass by ptr"
    );

    // Confirm `ColdTierMap` classifies the helper's own inner loop as `Tier::Hot` (not poisoned!).
    let h_cfg = crate::analysis::CfgInfo::compute(helper);
    let h_dom = crate::analysis::DomTree::compute(helper, &h_cfg);
    let h_pdom = crate::analysis::PostDomTree::compute(helper, &h_cfg);
    let h_loops = crate::analysis::LoopForest::compute(helper, &h_cfg, &h_dom);
    let h_tiers = crate::analysis::ColdTierMap::compute(helper, Some(&module), &h_cfg, &h_pdom, &h_loops);
    assert!(
        h_tiers.tiers.contains(&crate::analysis::Tier::Hot),
        "outlined heuristic fallback helper's own inner loop must remain Tier::Hot"
    );

    // Verify bit-identical interpreter results across all fast & fallback cases,
    // and confirm ZERO extra steps on the `(1, 1)` and `(1, 2)` fast paths!
    for (idx, (args, expected)) in cases.iter().zip(before.iter()).enumerate() {
        let after = Interpreter::new(&module, InterpConfig::default())
            .run(fid, args)
            .unwrap();
        assert_same_outcome(&after, expected);
        if idx < 2 {
            assert_eq!(
                after.steps_executed, expected.steps_executed,
                "fast path case {idx} must stay 100% inline with zero extra steps"
            );
        }
    }
}

#[test]
fn freeing_a_real_allocation_after_a_loop_is_never_split() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let free = mb.declare_extern(
        "mi_free_small",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
    );
    let fid = mb.declare_function(
        "drop_slow",
        vec![TypeId::I64, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (address, out, count) = (fb.param(0), fb.param(1), fb.param(2));
        let entry = fb.create_block();
        let header = fb.create_block();
        let body = fb.create_block();
        let after = fb.create_block();
        let release = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let dangling = fb.const_int(TypeId::I64, u128::from(u64::MAX));
        fb.jump(header);

        fb.switch_to_block(header);
        let (index_phi, index) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let more = fb.icmp(ICmpPred::Ult, index, count);
        fb.branch(more, body, after);

        fb.switch_to_block(body);
        let work = emit_arith_chain(&mut fb, index, one, 25);
        fb.store(out, work, 8);
        let next = fb.add(index, one);
        fb.add_phi_incoming(index_phi, body, next);
        fb.jump(header);

        fb.switch_to_block(after);
        let real = fb.icmp(ICmpPred::Ne, address, dangling);
        fb.branch(real, release, done);

        fb.switch_to_block(release);
        let left = emit_arith_chain(&mut fb, address, one, 8);
        fb.store(out, left, 8);
        fb.call(free, &[address], TypeId::VOID, None, None);
        fb.jump(done);

        fb.switch_to_block(done);
        fb.ret(&[]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    HotFastPathSplitPass
        .run(&mut module, &config, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(&module).unwrap();
    assert_eq!(module.functions.len(), 1, "the usual release was split off");
}

/// Walks a list to its end and then either answers or takes a fallback of `fallback` additions
/// around a call. With `calls_early` the function also calls something before the loop. Returns
/// how many functions exist after the split.
fn functions_after_splitting_post_loop_fallback(fallback: usize, calls_early: bool) -> usize {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let release = mb.declare_extern(
        "release",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
    );
    let fid = mb.declare_function(
        "walk",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let list = fb.param(0);
        let count = fb.param(1);
        let entry = fb.create_block();
        let header = fb.create_block();
        let after = fb.create_block();
        let slow = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let padded = emit_arith_chain(&mut fb, count, one, 50);
        if calls_early {
            fb.call(release, &[list, padded], TypeId::VOID, None, None);
        }
        fb.jump(header);

        fb.switch_to_block(header);
        let (index_phi, index) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let next = fb.add(index, one);
        fb.add_phi_incoming(index_phi, header, next);
        let more = fb.icmp(ICmpPred::Ult, next, count);
        fb.branch(more, header, after);

        fb.switch_to_block(after);
        let state = fb.load(list, TypeId::I64, 8);
        let held = fb.icmp(ICmpPred::Eq, state, zero);
        fb.branch(held, done, slow);

        fb.switch_to_block(slow);
        let sum = emit_arith_chain(&mut fb, state, next, fallback);
        fb.call(release, &[list, sum], TypeId::VOID, None, None);
        fb.ret(&[sum]);

        fb.switch_to_block(done);
        let answer = emit_arith_chain(&mut fb, padded, next, 4);
        fb.ret(&[answer]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    HotFastPathSplitPass
        .run(&mut module, &cfg, &mut AnalysisCache::new(), None)
        .unwrap();
    verify_module(&module).unwrap();
    module.functions.len()
}

#[test]
fn small_post_loop_fallback_moves_out_when_it_holds_the_only_call() {
    assert_eq!(functions_after_splitting_post_loop_fallback(10, false), 2);
}

#[test]
fn small_post_loop_fallback_stays_when_the_function_calls_anyway() {
    assert_eq!(functions_after_splitting_post_loop_fallback(10, true), 1);
}

#[test]
fn large_post_loop_fallback_moves_out_when_the_function_calls_anyway() {
    assert_eq!(functions_after_splitting_post_loop_fallback(20, true), 2);
}
