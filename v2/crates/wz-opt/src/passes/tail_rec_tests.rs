use wz_ir::{
    ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId,
    verify_module,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};

#[test]
fn tail_rec_converts_factorial_accumulator_recursion_to_loop_dropping_nsw() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fact = mb.declare_function(
        "fact",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fact);
        let n = fb.param(0);
        let b0 = fb.create_block();
        let base = fb.create_block();
        let rec = fb.create_block();

        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        let cond = fb.icmp(ICmpPred::Sle, n, one);
        fb.branch(cond, base, rec);

        fb.switch_to_block(base);
        fb.ret(&[one]);

        fb.switch_to_block(rec);
        let nm1 = fb.binop(Opcode::Sub, InstFlags::NSW, n, one);
        let sub_res = fb.call(fact, &[nm1], TypeId::I64, None, None).unwrap();
        let prod = fb.binop(Opcode::Mul, InstFlags::NSW, n, sub_res);
        fb.ret(&[prod]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    for n in [0i64, 1, 5, 10] {
        let after = diff_check_pass(
            &module,
            &TailRecPass,
            fact,
            &[InterpValue::i64(n)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let f_after = after.defined_func(fact).unwrap();
        let calls: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                matches!(
                    f_after.insts[iid.index()].op,
                    Opcode::Call | Opcode::TailCall
                )
            })
            .count();
        assert_eq!(calls, 0, "recursive call should become a loop");
        // Verify NSW flag was dropped on reassociated Mul ops!
        for bi in 0..f_after.blocks.len() {
            for iid in f_after.block_insts(BlockId::from_usize(bi)) {
                let inst = f_after.insts[iid.index()];
                if inst.op == Opcode::Mul {
                    assert_eq!(inst.flags, InstFlags::NONE);
                }
            }
        }
    }
}

#[test]
fn tail_rec_converts_merge_phi_accumulator_recursion_to_loop() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let tree_sum = mb.declare_function(
        "tree_sum",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        // Models `item_check`: 3 arms (`n <= 0 => 0`, `n == 1 => 1`, else
        // `1 + tree_sum(n - 2) + tree_sum(n - 1)`) joining at a single `Phi + Return` block.
        let mut fb = mb.build_function(tree_sum);
        let n = fb.param(0);
        let entry = fb.create_block();
        let zero_bb = fb.create_block();
        let check_one = fb.create_block();
        let one_bb = fb.create_block();
        let rec_bb = fb.create_block();
        let merge_bb = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let is_le0 = fb.icmp(ICmpPred::Sle, n, c0);
        fb.branch(is_le0, zero_bb, check_one);

        fb.switch_to_block(zero_bb);
        fb.jump(merge_bb);

        fb.switch_to_block(check_one);
        let c1 = fb.const_int(TypeId::I64, 1);
        let is_one = fb.icmp(ICmpPred::Eq, n, c1);
        fb.branch(is_one, one_bb, rec_bb);

        fb.switch_to_block(one_bb);
        fb.jump(merge_bb);

        fb.switch_to_block(rec_bb);
        let c2 = fb.const_int(TypeId::I64, 2);
        let nm2 = fb.binop(Opcode::Sub, InstFlags::NONE, n, c2);
        let left = fb.call(tree_sum, &[nm2], TypeId::I64, None, None).unwrap();
        let left_p1 = fb.binop(Opcode::Add, InstFlags::NONE, left, c1);
        let nm1 = fb.binop(Opcode::Sub, InstFlags::NONE, n, c1);
        let right = fb.call(tree_sum, &[nm1], TypeId::I64, None, None).unwrap();
        let total = fb.binop(Opcode::Add, InstFlags::NONE, left_p1, right);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let (_, rv) = fb.phi(TypeId::I64, &[(zero_bb, c0), (one_bb, c1), (rec_bb, total)]);
        fb.ret(&[rv]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for n in [0i64, 1, 2, 4, 7] {
        let after = diff_check_pass(
            &module,
            &TailRecPass,
            tree_sum,
            &[InterpValue::i64(n)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        let f_after = after.defined_func(tree_sum).unwrap();
        let calls: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                matches!(
                    f_after.insts[iid.index()].op,
                    Opcode::Call | Opcode::TailCall
                )
            })
            .count();
        assert_eq!(calls, 1, "right recursive call through merge Phi must become a loop");
    }
}

#[test]
fn tail_rec_marks_non_escaping_tail_call_and_rejects_escaping_slot() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let callee = mb.declare_function(
        "callee",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee);
        let p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // Eligible tail call: forwards incoming pointer parameter, no local slot escapes.
    let good = mb.declare_function(
        "good_tail",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(good);
        let p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let r = fb.call(callee, &[p], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    // Ineligible tail call: passes local stack-slot address to callee!
    let bad = mb.declare_function(
        "bad_tail",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(bad);
        let x = fb.param(0);
        let slot = fb.create_slot(8, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p = fb.addr_of_slot(slot);
        fb.store(p, x, 8);
        let r = fb.call(callee, &[p], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let before = mb.finish();
    verify_module(&before).unwrap();

    let mut after = before.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    for fid in [good, bad] {
        let mut fcache = FunctionAnalysisCache::new();
        let snapshot = after.clone();
        let func = after.defined_func_mut(fid).unwrap();
        TailRecPass
            .run(func, Some(&snapshot), &cfg, &mut fcache)
            .unwrap();
    }
    verify_module(&after).unwrap();

    diff_check_module(
        &before,
        &after,
        bad,
        &[InterpValue::i64(99)],
        InterpConfig::default(),
    )
    .unwrap();

    let good_fn = after.defined_func(good).unwrap();
    let good_last = good_fn.insts[good_fn.blocks[0].last_inst.index()].op;
    assert_eq!(good_last, Opcode::TailCall);

    let bad_fn = after.defined_func(bad).unwrap();
    let bad_last = bad_fn.insts[bad_fn.blocks[0].last_inst.index()].op;
    assert_eq!(bad_last, Opcode::Return, "escaping stack slot must block TailCall");
}

#[test]
fn marks_tail_call_when_slot_only_escapes_in_unreachable_cold_panic_block() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let panic_fn = mb.declare_extern(
        "cold_panic",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
    );
    let fast_callee = mb.declare_function(
        "fast_callee",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fast_callee);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let r = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
        fb.ret(&[r]);
        fb.finish();
    }

    // Entry hoists AddrOfSlot(panic_slot), branches:
    // - cold block escapes &panic_slot to `cold_panic` and traps
    // - hot block tail-calls `fast_callee(x)`
    let caller = mb.declare_function(
        "caller_with_cold_panic_slot",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let panic_slot = fb.create_slot(8, 8);
        let b_entry = fb.create_block();
        let b_cold = fb.create_block();
        let b_hot = fb.create_block();

        fb.switch_to_block(b_entry);
        let p = fb.addr_of_slot(panic_slot);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_neg = fb.icmp(ICmpPred::Slt, x, zero);
        fb.branch(is_neg, b_cold, b_hot);

        fb.switch_to_block(b_cold);
        fb.store(p, x, 8);
        fb.call(panic_fn, &[p], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(b_hot);
        let res = fb.call(fast_callee, &[x], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let before = mb.finish();
    verify_module(&before).unwrap();

    let mut after = before.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    {
        let mut fcache = FunctionAnalysisCache::new();
        let snapshot = after.clone();
        let func = after.defined_func_mut(caller).unwrap();
        TailRecPass
            .run(func, Some(&snapshot), &cfg, &mut fcache)
            .unwrap();
    }
    verify_module(&after).unwrap();

    diff_check_module(
        &before,
        &after,
        caller,
        &[InterpValue::i64(41)],
        InterpConfig::default(),
    )
    .unwrap();

    let caller_fn = after.defined_func(caller).unwrap();
    let hot_last = caller_fn.insts[caller_fn.blocks[2].last_inst.index()].op;
    assert_eq!(
        hot_last,
        Opcode::TailCall,
        "hot tail call must be marked when slot only escapes in cold panic block"
    );
}

#[test]
fn marks_tail_call_past_trailing_lifetime_ends() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let callee = mb.declare_function(
        "callee",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c2 = fb.const_int(TypeId::I64, 2);
        let r = fb.add(x, c2);
        fb.ret(&[r]);
        fb.finish();
    }
    let caller = mb.declare_function(
        "caller_with_lifetime_end",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let s0 = fb.create_slot(8, 8);
        let s1 = fb.create_slot(8, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        fb.lifetime_start(s0);
        fb.lifetime_start(s1);
        let r = fb.call(callee, &[x], TypeId::I64, None, None).unwrap();
        fb.lifetime_end(s0);
        fb.lifetime_end(s1);
        fb.ret(&[r]);
        fb.finish();
    }
    let before = mb.finish();
    verify_module(&before).unwrap();

    let mut after = before.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let snap = after.clone();
    let mut fcache = FunctionAnalysisCache::new();
    TailRecPass
        .run(after.defined_func_mut(caller).unwrap(), Some(&snap), &cfg, &mut fcache)
        .unwrap();
    verify_module(&after).unwrap();

    diff_check_module(
        &before,
        &after,
        caller,
        &[InterpValue::i64(40)],
        InterpConfig::default(),
    )
    .unwrap();

    let f = after.defined_func(caller).unwrap();
    assert_eq!(f.insts[f.blocks[0].last_inst.index()].op, Opcode::TailCall);
    assert!(
        !f.block_insts(BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::LifetimeEnd),
        "trailing LifetimeEnd instructions must be removed when converting to TailCall"
    );
}

#[test]
fn marks_non_eh_tail_call_in_function_with_unrelated_invoke_and_rejects_reaching_escape() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let pers = mb.declare_extern(
        "__gxx_personality_v0",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let may_throw = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![], CallingConv::Rust),
    );
    let cleanup_fn = mb.declare_extern(
        "cleanup_fn",
        Signature::new(vec![], vec![], CallingConv::Rust),
    );
    let callee = mb.declare_function(
        "callee_void_sret",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee);
        let out = fb.param(0);
        let x = fb.param(1);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        fb.store(out, x, 8);
        fb.ret(&[]);
        fb.finish();
    }

    let make_caller = |mb: &mut ModuleBuilder, name: &str, escape_before_tail: bool| {
        let mut meta = wz_ir::FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
            meta,
        );
        let tail_bb;
        let lpad_bb;
        {
            let mut fb = mb.build_function(fid);
            let out = fb.param(0);
            let x = fb.param(1);
            let local = if escape_before_tail {
                Some(fb.create_slot(8, 8))
            } else {
                None
            };
            let entry = fb.create_block();
            let slow_bb = fb.create_block();
            lpad_bb = fb.create_block();
            tail_bb = fb.create_block();

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let is_slow = fb.icmp(ICmpPred::Slt, x, z);
            fb.branch(is_slow, slow_bb, tail_bb);

            fb.switch_to_block(slow_bb);
            fb.invoke(may_throw, &[], TypeId::VOID, tail_bb, lpad_bb, None, None);

            fb.switch_to_block(lpad_bb);
            let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, lp) = fb.landingpad(lpad_ty, pers, true, vec![]);
            let _ = fb.call(cleanup_fn, &[], TypeId::VOID, None, None);
            fb.resume(lp);

            fb.switch_to_block(tail_bb);
            let dst = if let Some(slot) = local {
                let p = fb.addr_of_slot(slot);
                fb.store(p, x, 8);
                p
            } else {
                out
            };
            let _ = fb.call(callee, &[dst, x], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        (fid, tail_bb, lpad_bb)
    };

    let (ok_fid, ok_tail, _ok_lpad) = make_caller(&mut mb, "eh_other_path_ok", false);
    let (bad_fid, bad_tail, _bad_lpad) = make_caller(&mut mb, "eh_other_path_esc_bad", true);

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for fid in [ok_fid, bad_fid] {
        let snap = module.clone();
        let mut fcache = FunctionAnalysisCache::new();
        TailRecPass
            .run(module.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut fcache)
            .unwrap();
    }
    verify_module(&module).unwrap();

    let ok_fn = module.defined_func(ok_fid).unwrap();
    assert_eq!(
        ok_fn.insts[ok_fn.blocks[ok_tail.index()].last_inst.index()].op,
        Opcode::TailCall,
        "non-EH Call; Return in function with unrelated Invoke must become TailCall"
    );
    let bad_fn = module.defined_func(bad_fid).unwrap();
    assert_eq!(
        bad_fn.insts[bad_fn.blocks[bad_tail.index()].last_inst.index()].op,
        Opcode::Return,
        "escaping local slot reaching tail call must block TailCall even without EH"
    );
}

#[test]
fn marks_sibling_tail_call_through_phi_merge_return_block() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let callee_a = mb.declare_function(
        "callee_a",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee_a);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c10 = fb.const_int(TypeId::I64, 10);
        let r = fb.add(x, c10);
        fb.ret(&[r]);
        fb.finish();
    }
    let callee_b = mb.declare_function(
        "callee_b",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee_b);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c20 = fb.const_int(TypeId::I64, 20);
        let r = fb.add(x, c20);
        fb.ret(&[r]);
        fb.finish();
    }
    let caller = mb.declare_function(
        "dispatch_merge",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (arm_a, arm_b, merge_bb);
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let entry = fb.create_block();
        arm_a = fb.create_block();
        arm_b = fb.create_block();
        merge_bb = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(cond, arm_a, arm_b);

        fb.switch_to_block(arm_a);
        let ra = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
        fb.jump(merge_bb);

        fb.switch_to_block(arm_b);
        let rb = fb.call(callee_b, &[x], TypeId::I64, None, None).unwrap();
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        let (_, rv) = fb.phi(TypeId::I64, &[(arm_a, ra), (arm_b, rb)]);
        fb.ret(&[rv]);
        fb.finish();
    }

    // Mixed case: one arm calls, the other computes a value directly; Phi retains 1 edge.
    let mixed = mb.declare_function(
        "dispatch_mixed",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (mixed_call, mixed_val, mixed_merge);
    {
        let mut fb = mb.build_function(mixed);
        let x = fb.param(0);
        let entry = fb.create_block();
        mixed_call = fb.create_block();
        mixed_val = fb.create_block();
        mixed_merge = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(cond, mixed_call, mixed_val);

        fb.switch_to_block(mixed_call);
        let rc = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
        fb.jump(mixed_merge);

        fb.switch_to_block(mixed_val);
        let c3 = fb.const_int(TypeId::I64, 3);
        let rv_local = fb.add(x, c3);
        fb.jump(mixed_merge);

        fb.switch_to_block(mixed_merge);
        let (_, rv) = fb.phi(TypeId::I64, &[(mixed_call, rc), (mixed_val, rv_local)]);
        fb.ret(&[rv]);
        fb.finish();
    }

    // Negative case: call result also feeds a second Phi in merge_bb (must NOT convert).
    let neg = mb.declare_function(
        "dispatch_multi_phi_use",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (neg_call, neg_merge);
    {
        let mut fb = mb.build_function(neg);
        let x = fb.param(0);
        let entry = fb.create_block();
        neg_call = fb.create_block();
        let neg_other = fb.create_block();
        neg_merge = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(cond, neg_call, neg_other);

        fb.switch_to_block(neg_call);
        let rc = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
        fb.jump(neg_merge);

        fb.switch_to_block(neg_other);
        fb.jump(neg_merge);

        fb.switch_to_block(neg_merge);
        let (_, rv1) = fb.phi(TypeId::I64, &[(neg_call, rc), (neg_other, x)]);
        let (_, _rv2) = fb.phi(TypeId::I64, &[(neg_call, rc), (neg_other, zero)]);
        fb.ret(&[rv1]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
    pipe.add_function_pass(TailRecPass);

    for fid in [caller, mixed, neg] {
        for input in [0i64, 7i64] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(input)],
                InterpConfig::default(),
            )
            .expect("tail call through Phi merge must preserve semantics");
            verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            if fid == caller {
                assert_eq!(f.insts[f.blocks[arm_a.index()].last_inst.index()].op, Opcode::TailCall);
                assert_eq!(f.insts[f.blocks[arm_b.index()].last_inst.index()].op, Opcode::TailCall);
                let phi = f.insts[f.blocks[merge_bb.index()].first_inst.index()];
                assert_eq!(phi.op, Opcode::Phi);
                assert_eq!(f.inst_raw_operands(&phi).len(), 0);
            } else if fid == mixed {
                assert_eq!(
                    f.insts[f.blocks[mixed_call.index()].last_inst.index()].op,
                    Opcode::TailCall
                );
                let phi = f.insts[f.blocks[mixed_merge.index()].first_inst.index()];
                assert_eq!(phi.op, Opcode::Phi);
                assert_eq!(f.inst_raw_operands(&phi).len(), 2);
            } else {
                assert_eq!(
                    f.insts[f.blocks[neg_call.index()].last_inst.index()].op,
                    Opcode::Jump
                );
                let phi = f.insts[f.blocks[neg_merge.index()].first_inst.index()];
                assert_eq!(phi.op, Opcode::Phi);
                assert_eq!(f.inst_raw_operands(&phi).len(), 4);
            }
        }
    }
}

#[test]
fn tail_rec_fast_skips_when_no_self_or_tail_call_candidate() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_function(
        "helper",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(helper);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        fb.ret(&[x]);
        fb.finish();
    }
    let caller = mb.declare_function(
        "non_tail_caller",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let r = fb.call(helper, &[x], TypeId::I64, None, None).unwrap();
        let one = fb.const_int(TypeId::I64, 1);
        let sum = fb.add(r, one);
        fb.ret(&[sum]);
        fb.finish();
    }
    let mut module = mb.finish();
    let snap = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut fcache = FunctionAnalysisCache::new();
    let preserved = TailRecPass
        .run(module.defined_func_mut(caller).unwrap(), Some(&snap), &cfg, &mut fcache)
        .unwrap();
    assert_eq!(preserved, PreservedAnalyses::ALL);
}

#[test]
fn mark_tail_calls_fast_skips_mismatched_return_sig() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_function(
        "ret_i32",
        vec![TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(helper);
        let _x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let z = fb.const_int(TypeId::I32, 0);
        fb.ret(&[z]);
        fb.finish();
    }
    let caller = mb.declare_function(
        "ret_i64_caller",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(caller);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let r = fb.call(helper, &[x], TypeId::I32, None, None).unwrap();
        let w = fb.cast(Opcode::ZExt, r, TypeId::I64);
        fb.ret(&[w]);
        fb.finish();
    }
    let mut module = mb.finish();
    let snap = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut fcache = FunctionAnalysisCache::new();
    let preserved = TailRecPass
        .run(
            module.defined_func_mut(caller).unwrap(),
            Some(&snap),
            &cfg,
            &mut fcache,
        )
        .unwrap();
    assert_eq!(preserved, PreservedAnalyses::ALL);
}

#[test]
fn self_tail_call_through_shared_void_return_only_skips_empty_edges() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for effect in [false, true] {
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("walk", vec![TypeId::I64], vec![], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, body, edge, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let depth = b.param(0);
        let one = b.const_int(TypeId::I64, 1);
        let base = b.icmp(ICmpPred::Sle, depth, one);
        b.branch(base, exit, body);
        b.switch_to_block(body);
        let next = b.sub(depth, one);
        b.call(id, &[next], TypeId::VOID, None, None);
        b.call(id, &[next], TypeId::VOID, None, None);
        b.jump(edge);
        b.switch_to_block(edge);
        if effect {
            let slot = b.create_slot(8, 8);
            let ptr = b.addr_of_slot(slot);
            b.store(ptr, depth, 8);
        }
        b.jump(exit);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        for n in [0, 1, 2, 5] {
            let after = diff_check_pass(
                &m,
                &TailRecPass,
                id,
                &[InterpValue::i64(n)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(id).unwrap();
            let calls = (0..f.blocks.len())
                .flat_map(|i| f.block_insts(BlockId::from_usize(i)))
                .filter(|i| matches!(f.insts[i.index()].op, Opcode::Call | Opcode::TailCall))
                .count();
            assert_eq!(calls, if effect { 2 } else { 1 });
        }
    }
}

#[test]
fn tail_rec_converts_const_fp_scale_recursion_with_exact_ieee_parity() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let trace = mb.declare_function(
        "trace_scale",
        vec![TypeId::F64, TypeId::I64],
        vec![TypeId::F64],
        CallingConv::Rust,
    );
    {
        // Models `ray_tracing`/`path_tracing` `0.8 * trace(x + 0.1, depth - 1)` through a merge Phi.
        let mut fb = mb.build_function(trace);
        let x = fb.param(0);
        let depth = fb.param(1);
        let [entry, base, rec, merge] = std::array::from_fn(|_| fb.create_block());

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let step = fb.const_f64(0.1);
        let factor = fb.const_f64(-0.8);
        let done = fb.icmp(ICmpPred::Sle, depth, zero);
        fb.branch(done, base, rec);

        fb.switch_to_block(base);
        fb.jump(merge);

        fb.switch_to_block(rec);
        let nx = fb.binop(Opcode::FAdd, InstFlags::NONE, x, step);
        let nd = fb.binop(Opcode::Sub, InstFlags::NONE, depth, one);
        let sub = fb.call(trace, &[nx, nd], TypeId::F64, None, None).unwrap();
        let scaled = fb.binop(Opcode::FMul, InstFlags::NONE, factor, sub);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let (_, phi) = fb.phi(TypeId::F64, &[(base, x), (rec, scaled)]);
        fb.ret(&[phi]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for (x, depth) in [
        (1.25f64, 0i64),
        (1.25, 1),
        (1.25, 5),
        (-0.0, 0),
        (-0.0, 3),
        (0.0, 4),
        (f64::NAN, 2),
        (f64::INFINITY, 2),
    ] {
        let after = diff_check_pass(
            &module,
            &TailRecPass,
            trace,
            &[InterpValue::f64(x), InterpValue::i64(depth)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let f_after = after.defined_func(trace).unwrap();
        let calls = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| matches!(f_after.insts[iid.index()].op, Opcode::Call | Opcode::TailCall))
            .count();
        assert_eq!(calls, 0, "const FP scale recursion should become a loop");
    }
}

#[test]
fn tail_rec_converts_2hop_phi_return_chain() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f_id = mb.declare_function(
        "two_hop_tail",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_id);
        let n = fb.param(0);
        let best = fb.param(1);
        let [entry, base, check, rec, skip, mid, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let done = fb.icmp(ICmpPred::Sle, n, c0);
        fb.branch(done, base, check);

        fb.switch_to_block(base);
        let base_val = fb.add(best, c1);
        fb.jump(exit);

        fb.switch_to_block(check);
        let take = fb.icmp(ICmpPred::Sgt, best, c0);
        fb.branch(take, rec, skip);

        fb.switch_to_block(skip);
        fb.jump(mid);

        fb.switch_to_block(rec);
        let n1 = fb.sub(n, c1);
        let b1 = fb.add(best, c1);
        let call_r = fb.call(f_id, &[n1, b1], TypeId::I64, None, None).unwrap();
        fb.jump(mid);

        fb.switch_to_block(mid);
        let (_, m_phi) = fb.phi(TypeId::I64, &[(skip, best), (rec, call_r)]);
        fb.jump(exit);

        fb.switch_to_block(exit);
        let (_, r_phi) = fb.phi(TypeId::I64, &[(base, base_val), (mid, m_phi)]);
        fb.ret(&[r_phi]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for (n, b) in [(0, 5), (4, 1), (3, 0), (5, -2)] {
        let after = diff_check_pass(
            &module,
            &TailRecPass,
            f_id,
            &[InterpValue::i64(n), InterpValue::i64(b)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let f_after = after.defined_func(f_id).unwrap();
        let calls = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| matches!(f_after.insts[iid.index()].op, Opcode::Call | Opcode::TailCall))
            .count();
        assert_eq!(calls, 0, "2-hop phi tail call should convert to a loop");
    }
}

#[test]
fn tail_rec_marks_indirect_tail_call_preserving_interp_parity() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let callee_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    let helper = mb.declare_function("helper_inc", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(helper);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c7 = fb.const_int(TypeId::I64, 7);
        let r = fb.add(x, c7);
        fb.ret(&[r]);
        fb.finish();
    }
    let caller = mb.declare_function(
        "dispatch_tail",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(caller);
        let (fn_ptr, x) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let res = fb.indirect_call(fn_ptr, callee_sig.clone(), &[x], None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }
    // Also verify Rust caller -> Win64 indirect callee (default platform ABI compatibility)
    // converts to `TailCall` on x86_64-pc-windows-msvc.
    let trampoline_rust = mb.declare_function(
        "trampoline_rust_to_win64",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(trampoline_rust);
        let (fn_ptr, x) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let res = fb.indirect_call(fn_ptr, callee_sig.clone(), &[x], None, None).unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let driver = mb.declare_function("driver", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(driver);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_func(helper);
        let r = fb.call(caller, &[p, x], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &module,
        &TailRecPass,
        driver,
        &[InterpValue::i64(35)],
        cfg,
        InterpConfig::default(),
    )
    .unwrap();
    for fid in [caller, trampoline_rust] {
        let f_after = after.defined_func(fid).unwrap();
        let has_tail = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .any(|iid| f_after.insts[iid.index()].op == Opcode::TailCall);
        assert!(has_tail, "indirect tail call must be promoted to Opcode::TailCall in {}", f_after.name);
    }
}
