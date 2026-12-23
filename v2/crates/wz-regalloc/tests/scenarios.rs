//! Targeted allocation scenarios: fixed-register cycles, tied operands, early clobbers,
//! calls, high-pressure stress (> 200 simultaneously live vregs), irreducible CFGs,
//! rematerialization, aliasing, fast-path behaviour, and input validation.

mod common;

use common::{check, max_live};
use wz_regalloc::testing::{TFunc, TestFunc, caller_saved_set, test_env, test_env_aliased, test_env_no_scratch};
use wz_regalloc::{
    AllocOutput, Constraint::*, Edit, MachineEnv, Operand::*, PReg, RegClass::*, RegallocError, RegallocOptions,
    RematKind, VReg,
};

const P: fn(u8) -> PReg = PReg;

fn full(f: &TestFunc, env: &MachineEnv) -> AllocOutput {
    let mut out = AllocOutput::default();
    let opts = RegallocOptions {
        fast_path: false,
        fast_o0: false,
        verify: true,
        validate_input: true,
    };
    wz_regalloc::allocate_into(f, env, &opts, &mut out).unwrap_or_else(|e| panic!("{e}"));
    for s in 0..4 {
        common::simulate(f, env, &out, s, 1000).unwrap();
    }
    out
}

fn count(out: &AllocOutput, pred: impl Fn(&Edit) -> bool) -> usize {
    out.edits.iter().filter(|e| pred(&e.edit)).count()
}

fn all_envs() -> [MachineEnv; 3] {
    [test_env(), test_env_no_scratch(), test_env_aliased()]
}

/// a, b defined; used as (a@p0, b@p1) then (a@p1, b@p0): forces a register swap.
fn swap_func(n: usize) -> TestFunc {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..n).map(|_| t.vreg(Gpr64)).collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    let first: Vec<_> = vs.iter().enumerate().map(|(k, &v)| Use(v, Fixed(P(k as u8)))).collect();
    let rot: Vec<_> = vs.iter().enumerate().map(|(k, &v)| Use(v, Fixed(P(((k + 1) % n) as u8)))).collect();
    t.inst(b0, first);
    t.inst(b0, rot);
    t.inst(b0, vs.iter().map(|&v| Use(v, AnyReg)).collect());
    t.finish()
}

#[test]
fn fixed_register_swap_and_rotations() {
    for env in all_envs() {
        for n in [2, 3, 5] {
            let f = swap_func(n);
            check(&f, &env);
            let out = full(&f, &env);
            assert!(count(&out, |e| matches!(e, Edit::Move { .. })) >= n, "n={n}: rotation needs moves");
        }
    }
}

#[test]
fn fixed_cycle_with_every_register_live_uses_emergency_slot() {
    // All 8 GPRs hold live values when a 2-cycle of fixed uses must be resolved and no
    // scratch register exists: cycle breaking must go through memory.
    let env = test_env_no_scratch();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..8).map(|_| t.vreg(Gpr64)).collect();
    for (k, &v) in vs.iter().enumerate() {
        t.inst(b0, vec![Def(v, Fixed(P(k as u8)))]);
    }
    let mut ops: Vec<_> = vs.iter().enumerate().map(|(k, &v)| Use(v, Fixed(P(k as u8)))).collect();
    ops[0] = Use(vs[0], Fixed(P(1)));
    ops[1] = Use(vs[1], Fixed(P(0)));
    t.inst(b0, ops);
    t.inst(b0, vs.iter().map(|&v| Use(v, AnyReg)).collect());
    let f = t.finish();
    let out = full(&f, &env);
    check(&f, &env);
    assert!(!out.spill_slots.slots.is_empty());
}

#[test]
fn tied_operands() {
    for env in all_envs() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let x0 = t.vreg(Gpr64);
        let y = t.vreg(Gpr64);
        let x1 = t.vreg(Gpr64);
        let x2 = t.vreg(Gpr64);
        let x3 = t.vreg(Gpr64);
        t.inst(b0, vec![Def(x0, AnyReg)]);
        t.inst(b0, vec![Def(y, AnyReg)]);
        // Chain where the input dies: must reuse the register with zero moves.
        t.inst(b0, vec![Use(x0, AnyReg), Use(y, AnyReg), Def(x1, Tied(0))]);
        t.inst(b0, vec![Use(x1, AnyReg), Use(y, AnyReg), Def(x2, Tied(0))]);
        // Input `y` stays live: a copy is needed.
        t.inst(b0, vec![Use(y, AnyReg), Use(x2, AnyReg), Def(x3, Tied(0))]);
        t.inst(b0, vec![Use(x3, Fixed(P(0))), Use(y, AnyReg)]);
        let f = t.finish();
        let out = check(&f, &env);
        let a = |i: u32| out.inst_allocs(wz_regalloc::Inst(i)).to_vec();
        assert_eq!(a(2)[0], a(2)[2]);
        assert_eq!(a(3)[0], a(3)[2]);
        assert_eq!(a(2)[2], a(3)[0], "dying tied input reused without a move");
        assert_eq!(a(4)[0], a(4)[2]);
        assert_ne!(a(4)[2], a(5)[1], "live tied input must be copied");
        let full_out = full(&f, &env);
        assert!(count(&full_out, |e| matches!(e, Edit::Move { .. })) >= 1);
    }
}

#[test]
fn early_clobber_never_shares_with_uses() {
    for env in all_envs() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let a = t.vreg(Gpr64);
        let b = t.vreg(Gpr64);
        let c = t.vreg(Gpr64);
        let d = t.vreg(Gpr64);
        t.inst(b0, vec![Def(a, AnyReg)]);
        t.inst(b0, vec![Def(b, AnyReg)]);
        t.inst(b0, vec![Use(a, AnyReg), Use(b, AnyReg), EarlyClobber(c, AnyReg)]);
        t.inst(b0, vec![Use(c, AnyReg), EarlyClobber(d, Fixed(P(0)))]);
        t.inst(b0, vec![Use(d, Fixed(P(0)))]);
        let f = t.finish();
        for out in [check(&f, &env), full(&f, &env)] {
            let al = out.inst_allocs(wz_regalloc::Inst(2));
            assert!(al[2] != al[0] && al[2] != al[1]);
            let al = out.inst_allocs(wz_regalloc::Inst(3));
            assert_eq!(al[1], P(0));
            assert_ne!(al[0], P(0));
        }
    }
}

/// `n` values live across `calls` calls.
fn calls_func(env: &MachineEnv, n: usize, calls: usize, remat: bool) -> TestFunc {
    let clob = caller_saved_set(env);
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..n)
        .map(|k| {
            if remat {
                t.remat_vreg(Gpr64, RematKind::ConstInt(k as u64))
            } else {
                t.vreg(Gpr64)
            }
        })
        .collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    let mut prev = vs[0];
    for _ in 0..calls {
        let r = t.vreg(Gpr64);
        t.call(b0, vec![Use(prev, Fixed(P(0))), Def(r, Fixed(P(0))), CallClobberSet(clob)]);
        prev = r;
    }
    for c in vs.chunks(3) {
        t.inst(b0, c.iter().map(|&v| Use(v, AnyReg)).collect());
    }
    t.inst(b0, vec![Use(prev, Fixed(P(0)))]);
    t.finish()
}

#[test]
fn values_live_across_calls() {
    let env = test_env();
    // Two values fit in the two callee-saved registers: no spills.
    let f = calls_func(&env, 3, 2, false);
    let out = check(&f, &env);
    assert!(!out.stats.fast_path);
    assert!(out.clobbered_callee_saved.contains(P(6)) || out.clobbered_callee_saved.contains(P(7)));
    // Many values: must spill, and the verifier proves nothing survives in a clobbered reg.
    let f = calls_func(&env, 12, 4, false);
    let out = check(&f, &env);
    assert!(out.stats.spills > 0);
    assert!(count(&out, |e| matches!(e, Edit::Spill { .. })) > 0);
    assert!(out.spill_slots.frame_size >= 8 && out.spill_slots.frame_size.is_multiple_of(16));
}

#[test]
fn rematerializable_values_use_remat_not_slots() {
    let env = test_env();
    let f = calls_func(&env, 12, 3, true);
    let out = check(&f, &env);
    assert!(count(&out, |e| matches!(e, Edit::Remat { .. })) > 0);
    assert!(out.spill_slots.slots.is_empty(), "constants should never need a slot");
}

/// More than 200 simultaneously live vregs across a loop with calls, phis, early
/// clobbers, fixed-register cycles and tied operands.
fn stress_func(env: &MachineEnv, n: usize) -> TestFunc {
    let clob = caller_saved_set(env);
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    let vs: Vec<VReg> = (0..n)
        .map(|k| {
            let class = if k % 5 == 0 { Vec128 } else { Gpr64 };
            if k % 7 == 0 {
                t.remat_vreg(class, RematKind::ConstInt(k as u64))
            } else {
                t.vreg(class)
            }
        })
        .collect();
    let gprs: Vec<VReg> = vs.iter().copied().filter(|v| t.class_of(*v) == Gpr64).collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    let ctr0 = t.vreg(Gpr64);
    t.inst(b0, vec![Def(ctr0, Fixed(P(1)))]);
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    let acc = t.vreg(Gpr64);
    let ctr = t.vreg(Gpr64);
    let acc2 = t.vreg(Gpr64);
    let ctr2 = t.vreg(Gpr64);
    let swp_a = t.vreg(Gpr64);
    let swp_b = t.vreg(Gpr64);
    t.phi(b1, acc, &[gprs[0], acc2]);
    t.phi(b1, ctr, &[ctr0, ctr2]);
    // Phi swap on the back edge.
    t.phi(b1, swp_a, &[gprs[1], swp_b]);
    t.phi(b1, swp_b, &[gprs[2], swp_a]);
    let r = t.vreg(Gpr64);
    let ec = t.vreg(Gpr64);
    t.call(b1, vec![Use(acc, Fixed(P(0))), Use(swp_a, Fixed(P(1))), Def(r, Fixed(P(0))), CallClobberSet(clob)]);
    t.inst(b1, vec![Use(r, AnyReg), Use(gprs[3], AnyReg), EarlyClobber(ec, AnyReg)]);
    t.inst(b1, vec![Use(gprs[4], Fixed(P(0))), Use(gprs[5], Fixed(P(1)))]);
    t.inst(b1, vec![Use(gprs[4], Fixed(P(1))), Use(gprs[5], Fixed(P(0)))]);
    t.inst(b1, vec![Use(ctr, AnyReg), Use(ec, AnyReg)]);
    t.inst(b2, vec![Use(acc, AnyReg), Use(gprs[6], AnyReg), Def(acc2, Tied(0))]);
    t.inst(b2, vec![Use(ctr, AnyReg), Def(ctr2, AnyReg)]);
    t.inst(b2, vec![Use(swp_b, AnyReg)]);
    t.inst(b2, vec![]);
    for c in vs.chunks(3) {
        t.inst(b3, c.iter().map(|&v| Use(v, AnyReg)).collect());
    }
    t.inst(b3, vec![Use(acc, Fixed(P(0))), Use(swp_b, AnyReg)]);
    t.finish()
}

#[test]
fn stress_more_than_200_live_vregs() {
    for env in all_envs() {
        let f = stress_func(&env, 260);
        assert!(max_live(&f) > 200, "max live = {}", max_live(&f));
        let out = check(&f, &env);
        assert!(out.stats.spills > 0);
        // Packing keeps the frame bounded by one slot per spilled value.
        assert!(out.spill_slots.frame_size <= 260 * 16 + 64, "frame {}", out.spill_slots.frame_size);
        let again = wz_regalloc::allocate(&f, &env).unwrap();
        assert_eq!(out, again, "nondeterministic");
    }
}

#[test]
fn irreducible_cfg() {
    for env in all_envs() {
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let s1 = t.block(0);
        let s2 = t.block(0);
        let b1 = t.block(1);
        let t12 = t.block(1);
        let b2 = t.block(1);
        let ex = t.block(0);
        let vs: Vec<VReg> = (0..12).map(|_| t.vreg(Gpr64)).collect();
        for &v in &vs {
            t.inst(b0, vec![Def(v, AnyReg)]);
        }
        t.inst(b0, vec![Use(vs[0], AnyReg)]);
        t.inst(s1, vec![]);
        t.inst(s2, vec![]);
        let p = t.vreg(Gpr64);
        let q = t.vreg(Gpr64);
        t.edge(b0, s1);
        t.edge(b0, s2);
        t.edge(s1, b1);
        t.edge(s2, b2);
        t.edge(b1, t12);
        t.edge(b1, ex);
        t.edge(t12, b2);
        t.edge(b2, b1);
        // b1 preds: s1, b2 ; b2 preds: s2, t12
        let q2 = t.vreg(Gpr64);
        t.phi(b1, p, &[vs[1], q2]);
        t.phi(b2, q, &[vs[2], p]);
        t.inst(b1, vec![Use(p, AnyReg), Use(vs[3], AnyReg)]);
        t.inst(t12, vec![]);
        t.inst(b2, vec![Use(q, AnyReg), Use(vs[4], AnyReg), Def(q2, AnyReg)]);
        t.inst(b2, vec![]);
        t.inst(ex, vs.iter().take(6).map(|&v| Use(v, AnyReg)).collect());
        t.inst(ex, vs.iter().skip(6).map(|&v| Use(v, AnyReg)).collect());
        let f = t.finish();
        check(&f, &env);
        full(&f, &env);
    }
}

#[test]
fn low_pressure_loop_needs_no_memory_traffic() {
    let env = test_env();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    let i0 = t.vreg(Gpr64);
    let n = t.vreg(Gpr64);
    let i = t.vreg(Gpr64);
    let i2 = t.vreg(Gpr64);
    t.inst(b0, vec![Def(i0, AnyReg)]);
    t.inst(b0, vec![Def(n, Fixed(P(0)))]);
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    t.phi(b1, i, &[i0, i2]);
    t.inst(b1, vec![Use(i, AnyReg), Use(n, AnyReg)]);
    t.inst(b2, vec![Use(i, AnyReg), Def(i2, Tied(0))]);
    t.inst(b2, vec![]);
    t.inst(b3, vec![Use(i, Fixed(P(0)))]);
    let f = t.finish();
    let out = check(&f, &env);
    assert_eq!(count(&out, |e| matches!(e, Edit::Spill { .. } | Edit::Reload { .. })), 0);
    assert_eq!(out.spill_slots.frame_size, 0);
    // The loop-carried phi, its input and the tied def coalesce: no back-edge moves.
    assert_eq!(count(&out, |e| matches!(e, Edit::Move { .. })), 1, "{:?}", out.edits);
}

#[test]
fn aliased_vector_banks() {
    let env = test_env_aliased();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let xs: Vec<VReg> = (0..3).map(|_| t.vreg(Vec128)).collect();
    let ys: Vec<VReg> = (0..3).map(|_| t.vreg(Vec256)).collect();
    for (&x, &y) in xs.iter().zip(&ys) {
        t.inst(b0, vec![Def(x, AnyReg)]);
        t.inst(b0, vec![Def(y, AnyReg)]);
    }
    // At most 4 register uses per instruction (4 allocatable banks), but all 6 values
    // are live until the last two instructions.
    t.inst(b0, vec![Use(xs[0], AnyReg), Use(xs[1], AnyReg), Use(ys[0], AnyReg), Use(ys[1], AnyReg)]);
    t.inst(b0, vec![Use(xs[2], AnyReg), Use(ys[2], AnyReg), Use(xs[0], AnyReg), Use(ys[0], AnyReg)]);
    t.inst(b0, vec![Use(xs[1], AnyReg), Use(ys[1], AnyReg), Use(xs[2], AnyReg), Use(ys[2], AnyReg)]);
    let f = t.finish();
    let out = check(&f, &env);
    // 6 live values in a 5-register physical bank (4 allocatable): must spill, and no
    // two simultaneously live values may share a bank.
    assert!(out.stats.spills > 0);
    full(&f, &env);
}

#[test]
fn fast_path_used_for_small_leaves_and_falls_back_under_pressure() {
    let env = test_env();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let a = t.vreg(Gpr64);
    let b = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    t.inst(b0, vec![Def(a, Fixed(P(0))), Def(b, Fixed(P(1)))]);
    t.inst(b0, vec![Use(a, AnyReg), Use(b, AnyReg), Def(c, AnyReg)]);
    t.inst(b0, vec![Use(c, Fixed(P(0)))]);
    let f = t.finish();
    let out = check(&f, &env);
    assert!(out.stats.fast_path);
    assert!(out.edits.is_empty(), "return value hint lands c directly in p0: {:?}", out.edits);

    // 10 simultaneously live GPRs > 8 registers: fast path must hand off.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..10).map(|_| t.vreg(Gpr64)).collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    for c in vs.chunks(2) {
        t.inst(b0, c.iter().map(|&v| Use(v, AnyReg)).collect());
    }
    let f = t.finish();
    let mut out = AllocOutput::default();
    assert!(!wz_regalloc::try_fast_path(&f, &env, &mut out));
    let out = check(&f, &env);
    assert!(!out.stats.fast_path && out.stats.spills > 0);
}

#[test]
fn fast_path_and_full_allocator_agree_on_random_leaves() {
    let env = test_env();
    let mut fast = 0;
    for seed in 0..300u64 {
        let f = common::gen_func(
            seed,
            &env,
            &common::GenCfg {
                max_blocks: 1,
                max_body: 12,
                call_pct: 0,
                ..Default::default()
            },
        );
        let mut out = AllocOutput::default();
        if wz_regalloc::try_fast_path(&f, &env, &mut out) {
            fast += 1;
            wz_regalloc::verify(&f, &env, &out).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            common::simulate(&f, &env, &out, 0, 100).unwrap();
        }
        full(&f, &env);
    }
    assert!(fast > 100, "fast path accepted only {fast}/300 leaves");
}

#[test]
fn invalid_inputs_are_rejected() {
    let env = test_env();
    let expect_input_err = |f: TestFunc, what: &str| match wz_regalloc::allocate(&f, &env) {
        Err(RegallocError::InvalidInput { .. }) => {}
        other => panic!("{what}: expected InvalidInput, got {other:?}"),
    };
    // Use without definition.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.inst(b1, vec![Use(v, AnyReg)]);
    expect_input_err(t.finish(), "undefined use");
    // Critical edge.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let b2 = t.block(0);
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![Def(v, AnyReg)]);
    t.inst(b0, vec![Use(v, AnyReg)]);
    t.inst(b1, vec![]);
    t.inst(b2, vec![]);
    t.edge(b0, b1);
    t.edge(b0, b2);
    t.edge(b1, b2);
    expect_input_err(t.finish(), "critical edge");
    // Fixed on a non-allocatable register.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![Def(v, Fixed(P(8)))]);
    t.inst(b0, vec![Use(v, AnyReg)]);
    expect_input_err(t.finish(), "fixed scratch");
    // Two different values in one fixed register.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let a = t.vreg(Gpr64);
    let b = t.vreg(Gpr64);
    t.inst(b0, vec![Def(a, AnyReg), Def(b, AnyReg)]);
    t.inst(b0, vec![Use(a, Fixed(P(0))), Use(b, Fixed(P(0)))]);
    t.inst(b0, vec![]);
    expect_input_err(t.finish(), "fixed conflict");
    // Double definition.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let a = t.vreg(Gpr64);
    t.inst(b0, vec![Def(a, AnyReg)]);
    t.inst(b0, vec![Def(a, AnyReg)]);
    t.inst(b0, vec![Use(a, AnyReg)]);
    expect_input_err(t.finish(), "double def");
}

#[test]
fn out_of_registers_is_reported() {
    let env = test_env();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..9).map(|_| t.vreg(Gpr64)).collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    t.inst(b0, vs.iter().map(|&v| Use(v, AnyReg)).collect());
    match wz_regalloc::allocate(&t.finish(), &env) {
        Err(RegallocError::OutOfRegisters { class: wz_regalloc::RegClass::Gpr64, .. }) => {}
        other => panic!("expected OutOfRegisters, got {other:?}"),
    }
}

#[test]
fn fast_o0_high_pressure_verifies_and_simulates() {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b_latch = t.block(1);
    let b2 = t.block(0);
    let vs: Vec<VReg> = (0..40).map(|_| t.vreg(Gpr64)).collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    t.inst(b0, vec![]);
    let phi = t.vreg(Gpr64);
    let next = t.vreg(Gpr64);
    t.inst(b1, vec![Use(phi, AnyReg), Use(vs[0], AnyReg), Use(vs[19], AnyReg), Def(next, AnyReg)]);
    let ret = t.vreg(Gpr64);
    t.call(b1, vec![Use(vs[3], Fixed(P(0))), Def(ret, Fixed(P(0)))]);
    t.inst(b1, vec![]);
    t.inst(b_latch, vec![]);
    for &v in &vs {
        t.inst(b2, vec![Use(v, AnyReg)]);
    }
    t.inst(b2, vec![Use(next, AnyReg)]);
    t.edge(b0, b1);
    t.edge(b1, b_latch);
    t.edge(b_latch, b1);
    t.edge(b1, b2);
    t.phi(b1, phi, &[vs[0], next]);
    let f = t.finish();
    let opts = RegallocOptions {
        fast_path: false,
        verify: true,
        validate_input: true,
        fast_o0: true,
    };
    for env in all_envs() {
        let mut out = AllocOutput::default();
        wz_regalloc::allocate_into(&f, &env, &opts, &mut out).unwrap_or_else(|e| panic!("{e}"));
        for s in 0..4 {
            common::simulate(&f, &env, &out, s, 1000).unwrap();
        }
    }
}
