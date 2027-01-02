use super::*;
use crate::analysis::analyze;
use crate::testing::{TFunc, test_env};
use crate::types::Constraint::{AnyReg, Fixed};
use crate::types::Operand::{Def, Use};
use crate::types::RegClass::Gpr64;

fn bundles_of(f: &crate::testing::TestFunc) -> Vec<Vec<u32>> {
    let env = test_env();
    let info = EnvInfo::new(&env);
    let a = analyze(f, &info).unwrap();
    let al = Allocator::new(&a, &info).unwrap();
    let mut out: Vec<Vec<u32>> = al
        .bundles
        .iter()
        .map(|b| {
            let mut v: Vec<u32> = b.ranges.iter().map(|r| r.vreg).collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    out.sort();
    out
}

#[test]
fn phi_and_copy_coalescing() {
    // b0: x0 = ; jump b1 ; b1: x = phi(x0, x1) ; use x ; br b2/b3
    // b2: x1 = copy(x) ; jump b1 ; b3: y = copy(x) ; use x, y (overlap: not coalesced)
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    let x0 = t.vreg(Gpr64);
    let x = t.vreg(Gpr64);
    let x1 = t.vreg(Gpr64);
    let y = t.vreg(Gpr64);
    t.inst(b0, vec![Def(x0, AnyReg)]);
    t.inst(b0, vec![]);
    t.inst(b1, vec![Use(x, AnyReg)]);
    t.mov(b2, x1, x);
    t.inst(b2, vec![]);
    t.mov(b3, y, x);
    t.inst(b3, vec![Use(x, AnyReg), Use(y, AnyReg)]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    t.phi(b1, x, &[x0, x1]);
    let bs = bundles_of(&t.finish());
    assert!(bs.contains(&vec![x0.0, x.0, x1.0]), "phi input, phi and back-edge copy coalesce: {bs:?}");
    assert!(bs.contains(&vec![y.0]), "overlapping copy must not coalesce: {bs:?}");
}

#[test]
fn conflicting_fixed_hints_block_copy_coalescing() {
    let mut t = TFunc::new();
    let b = t.block(0);
    let a = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    t.inst(b, vec![Def(a, Fixed(PReg(1)))]);
    t.mov(b, c, a);
    t.inst(b, vec![Use(c, Fixed(PReg(2)))]);
    let bs = bundles_of(&t.finish());
    assert_eq!(bs, vec![vec![a.0], vec![c.0]]);
    // Without conflicting hints they merge.
    let mut t = TFunc::new();
    let b = t.block(0);
    let a = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    t.inst(b, vec![Def(a, AnyReg)]);
    t.mov(b, c, a);
    t.inst(b, vec![Use(c, Fixed(PReg(2)))]);
    assert_eq!(bundles_of(&t.finish()), vec![vec![a.0, c.0]]);
}

#[test]
fn spill_weights_follow_loop_depth_and_remat() {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(2);
    let cold = t.vreg(Gpr64);
    let hot = t.vreg(Gpr64);
    let k = t.remat_vreg(Gpr64, crate::types::RematKind::ConstInt(1));
    t.inst(b0, vec![Def(cold, AnyReg), Def(hot, AnyReg), Def(k, AnyReg)]);
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.inst(b1, vec![Use(hot, AnyReg), Use(k, AnyReg)]);
    t.inst(b1, vec![Use(cold, AnyReg), Use(hot, AnyReg), Use(k, AnyReg)]);
    let f = t.finish();
    let env = test_env();
    let info = EnvInfo::new(&env);
    let a = analyze(&f, &info).unwrap();
    let al = Allocator::new(&a, &info).unwrap();
    let w = |v: VReg| al.bundles.iter().find(|b| b.ranges[0].vreg == v.0).unwrap().weight;
    assert!(w(hot) > w(cold), "hot loop uses weigh more");
    assert!(w(k) < w(hot), "remat factor 0.25 makes constants cheaper to spill");
}

#[test]
fn remat_kind_weights_and_depth_weighted_fixed_hints() {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(2);
    let k_int = t.remat_vreg(Gpr64, RematKind::ConstInt(7));
    let k_slot = t.remat_vreg(Gpr64, RematKind::StackSlotAddr(0));
    let k_glob = t.remat_vreg(Gpr64, RematKind::GlobalAddr(1));
    let non_remat = t.vreg(Gpr64);
    let hinted = t.vreg(Gpr64);
    t.inst(
        b0,
        vec![
            Def(k_int, AnyReg),
            Def(k_slot, AnyReg),
            Def(k_glob, AnyReg),
            Def(non_remat, AnyReg),
            Def(hinted, Fixed(PReg(1))),
        ],
    );
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.inst(
        b1,
        vec![
            Use(k_int, AnyReg),
            Use(k_slot, AnyReg),
            Use(k_glob, AnyReg),
            Use(non_remat, AnyReg),
            Use(hinted, Fixed(PReg(2))),
        ],
    );
    let f = t.finish();
    let env = test_env();
    let info = EnvInfo::new(&env);
    let a = analyze(&f, &info).unwrap();
    assert_eq!(a.vregs[hinted.index()].hint, Some(PReg(2)));
    let al = Allocator::new(&a, &info).unwrap();
    let w = |v: VReg| al.bundles.iter().find(|b| b.ranges[0].vreg == v.0).unwrap().weight;
    assert!(w(k_int) < w(k_slot), "const int cheaper than stack slot addr");
    assert!(w(k_slot) < w(k_glob), "stack slot addr cheaper than global addr");
    assert!(w(k_glob) < w(non_remat), "global addr cheaper than non-remat");
}

#[test]
fn hot_loop_phi_coalesces_despite_cold_exit_hint_and_verifies() {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    let x0 = t.vreg(Gpr64);
    let x = t.vreg(Gpr64);
    let x1 = t.vreg(Gpr64);
    t.inst(b0, vec![Def(x0, AnyReg)]);
    t.inst(b0, vec![]);
    t.inst(b1, vec![Use(x, AnyReg)]);
    // Hot backedge input has a loop-depth-1 fixed hint, while `x` only has a cold depth-0 exit hint.
    t.inst(b2, vec![Def(x1, Fixed(PReg(2)))]);
    t.inst(b2, vec![]);
    t.inst(b3, vec![Use(x, Fixed(PReg(0)))]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    t.phi(b1, x, &[x0, x1]);
    let f = t.finish();
    let bs = bundles_of(&f);
    assert!(
        bs.contains(&vec![x0.0, x.0, x1.0]),
        "hot loop backedge should override colder exit hint: {bs:?}"
    );
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
}

#[test]
fn const_remat_under_loop_pressure_does_not_shatter_backedge() {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    // Occupy all allocatable regs with hot loop-carried values while a const remat
    // is also live across the loop.
    let k = t.remat_vreg(Gpr64, RematKind::ConstInt(42));
    let mut init_vs = Vec::new();
    let mut phi_vs = Vec::new();
    for _ in 0..8 {
        init_vs.push(t.vreg(Gpr64));
        phi_vs.push(t.vreg(Gpr64));
    }
    t.inst(b0, vec![Def(k, AnyReg)]);
    for &v in &init_vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    t.inst(b0, vec![]);
    // Use the 8 loop-carried phis and `k` across separate instructions so no single
    // instruction demands more simultaneous registers than `test_env()` has.
    t.inst(
        b1,
        vec![
            Use(k, AnyReg),
            Use(phi_vs[0], AnyReg),
            Use(phi_vs[1], AnyReg),
            Use(phi_vs[2], AnyReg),
        ],
    );
    t.inst(
        b1,
        vec![
            Use(phi_vs[3], AnyReg),
            Use(phi_vs[4], AnyReg),
            Use(phi_vs[5], AnyReg),
            Use(phi_vs[6], AnyReg),
        ],
    );
    t.inst(b1, vec![Use(k, AnyReg), Use(phi_vs[7], AnyReg)]);
    t.inst(b2, vec![]);
    t.inst(b3, vec![Use(phi_vs[0], AnyReg)]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    for (&iv, &pv) in init_vs.iter().zip(&phi_vs) {
        t.phi(b1, pv, &[iv, pv]);
    }
    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
}

#[test]
fn outer_loop_vreg_passes_through_deeper_loop_without_inner_backedge_reloads() {
    let mut t = TFunc::new();
    let [b0, b1, b2, b2_skip, b3, b3_back, b4, b4_back, b5, b6] =
        [0, 1, 2, 2, 2, 2, 1, 1, 0, 0].map(|depth| t.block(depth));

    let outer = t.vreg(Gpr64);
    // Saturate all 4 callee-saved regs in test_env() inside the depth-2 loop.
    let inner_pairs: [(VReg, VReg); 4] = std::array::from_fn(|_| (t.vreg(Gpr64), t.vreg(Gpr64)));
    t.inst(b0, vec![Def(outer, AnyReg)]);
    for &(iv, _) in &inner_pairs {
        t.inst(b0, vec![Def(iv, AnyReg)]);
    }
    t.inst(b0, vec![]);
    // Outer loop uses `outer`, then enters depth-2 inner loop.
    t.inst(b1, vec![Use(outer, AnyReg)]);
    t.inst(b1, vec![]);
    // Depth-2 inner loop uses all 4 hot inner_phis, never touches `outer`.
    t.inst(
        b2,
        inner_pairs.iter().map(|&(_, pv)| Use(pv, AnyReg)).collect(),
    );
    for bb in [b2, b2_skip, b3, b3_back] {
        t.inst(bb, vec![]);
    }
    // Outer latch uses `outer`.
    t.inst(b4, vec![Use(outer, AnyReg)]);
    for bb in [b4, b4_back] {
        t.inst(bb, vec![]);
    }
    // Sunk cold block calls (clobbers caller-saved regs) and jumps back to b3.
    t.call(b5, vec![]);
    t.inst(b5, vec![]);
    t.inst(b6, vec![Use(outer, AnyReg)]);

    for (src, dst) in [
        (b0, b1),
        (b1, b2),
        (b2, b2_skip),
        (b2_skip, b3),
        (b2, b5),
        (b5, b3),
        (b3, b3_back),
        (b3_back, b2),
        (b3, b4),
        (b4, b4_back),
        (b4_back, b1),
        (b4, b6),
    ] {
        t.edge(src, dst);
    }
    for &(iv, pv) in &inner_pairs {
        t.phi(b2, pv, &[iv, pv]);
    }

    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
    // No reload should be emitted inside the depth-2 inner loop (`b2` or `b3`).
    use crate::func::MachineFunc;
    let b2_range = f.block_insts(b2);
    let b3_range = f.block_insts(b3);
    let inner_reloads = out
        .edits
        .iter()
        .filter(|e| {
            let inst = e.point.0 / 2;
            matches!(e.edit, crate::Edit::Reload { .. })
                && ((inst >= b2_range.start.0 && inst < b2_range.end.0)
                    || (inst >= b3_range.start.0 && inst < b3_range.end.0))
        })
        .count();
    assert_eq!(
        inner_reloads, 0,
        "outer-loop vreg must not reload inside deeper loop: {:?}",
        out.edits
    );
}

#[test]
fn lazy_cold_spill_keeps_hot_loop_free_of_spills_and_verifies() {
    let mut t = TFunc::new();
    let b_entry = t.block(0);
    let b_hdr = t.block(1);
    let b_back = t.block(1);
    let b_cold = t.block(0);
    let b_exit = t.block(0);

    // Pressure all GPRs across a loop whose outer exit has a call clobbering caller-saved regs.
    let vals: [VReg; 6] = std::array::from_fn(|_| t.vreg(Gpr64));
    for &v in &vals {
        t.inst(b_entry, vec![Def(v, AnyReg)]);
    }
    t.inst(b_entry, vec![]);
    t.inst(b_hdr, vals.iter().map(|&v| Use(v, AnyReg)).collect());
    t.inst(b_hdr, vec![]);
    t.inst(b_back, vec![]);
    // Cold block calls and uses all values afterward.
    t.call(b_cold, vec![]);
    t.inst(b_cold, vals.iter().map(|&v| Use(v, AnyReg)).collect());
    t.inst(b_cold, vec![]);
    t.inst(b_exit, vec![Use(vals[0], AnyReg)]);

    t.edge(b_entry, b_hdr);
    t.edge(b_hdr, b_back);
    t.edge(b_back, b_hdr);
    t.edge(b_hdr, b_cold);
    t.edge(b_cold, b_exit);

    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();

    use crate::func::MachineFunc;
    let hdr_range = f.block_insts(b_hdr);
    let loop_spills_or_reloads = out
        .edits
        .iter()
        .filter(|e| {
            let inst = e.point.0 / 2;
            matches!(e.edit, crate::Edit::Spill { .. } | crate::Edit::Reload { .. })
                && inst >= hdr_range.start.0
                && inst < hdr_range.end.0
        })
        .count();
    assert_eq!(
        loop_spills_or_reloads, 0,
        "hot loop must have zero spills/reloads when only cold exit clobbers caller-saved regs: {:?}",
        out.edits
    );
}

#[test]
fn sunk_cold_calls_leave_straight_line_values_in_caller_saved_registers() {
    use crate::{Edit, MachineFunc};

    let env = test_env();
    let callers = crate::testing::caller_saved_set(&env);
    let mut t = TFunc::new();
    let entry = t.block(0);
    let fast = t.block(0);
    let slow = t.block_cold(0);
    let vals: [VReg; 6] = std::array::from_fn(|_| t.vreg(Gpr64));
    t.inst(entry, vals.iter().map(|&v| Def(v, AnyReg)).collect());
    t.inst(entry, vec![]);
    t.inst(fast, vals.iter().map(|&v| Use(v, AnyReg)).collect());
    for _ in 0..35 {
        t.call(slow, vec![crate::Operand::CallClobberSet(callers)]);
    }
    t.inst(slow, vals.iter().map(|&v| Use(v, AnyReg)).collect());
    t.edge(entry, fast);
    t.edge(entry, slow);

    let f = t.finish();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    // Free CSRs may hold the first values cleanly; the remaining values under CSR
    // pressure split at the sunk cold calls and stay in caller-saved regs on the fast path.
    let regs = out.inst_allocs(f.block_insts(fast).start);
    assert_eq!(regs, out.inst_allocs(Inst(0)));
    let caller_count = regs.iter().filter(|&&p| callers.contains(p)).count();
    assert!(caller_count >= 4, "expected split values in caller-saved regs: {regs:?}");
    assert!(out.stats.splits >= 4);
    let start = f.block_insts(slow).start.0 * 2;
    assert!(out.edits.iter().any(|e| matches!(e.edit, Edit::Spill { .. })));
    assert!(out.edits.iter().any(|e| matches!(e.edit, Edit::Reload { .. })));
    for e in &out.edits {
        if matches!(e.edit, Edit::Spill { .. } | Edit::Reload { .. }) {
            assert!(e.point.0 >= start, "unexpected hot edit: {e:?}");
        }
    }
}

#[test]
fn cold_only_value_spills_across_busy_straight_line_block() {
    use crate::{Edit, Loc, MachineFunc};

    let mut t = TFunc::new();
    let init = t.block_cold(0);
    let busy = t.block(0);
    let exit = t.block(0);
    let slow = t.block_cold(0);
    let cold = t.vreg(Gpr64);
    let hot: [VReg; 8] = std::array::from_fn(|_| t.vreg(Gpr64));
    t.inst(init, vec![Def(cold, AnyReg)]);
    t.inst(init, vec![]);
    t.inst(busy, hot.iter().map(|&v| Def(v, AnyReg)).collect());
    t.inst(busy, vec![]);
    t.inst(busy, hot.iter().map(|&v| Use(v, AnyReg)).collect());
    t.inst(busy, vec![]);
    t.inst(exit, vec![]);
    // Enough cold occurrences to outweigh a hot value without the discount.
    for _ in 0..16 {
        t.inst(slow, vec![Use(cold, AnyReg)]);
    }
    t.edge(init, busy);
    t.edge(busy, exit);
    t.edge(busy, slow);

    let env = test_env();
    let f = t.finish();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    assert!(matches!(out.entry_locs(busy), [(v, Loc::Stack(_))] if *v == cold));
    assert_eq!(out.stats.splits, 0, "cold-only range should spill directly");
    let r = f.block_insts(busy);
    assert_eq!(out.inst_allocs(r.start), out.inst_allocs(Inst(r.start.0 + 2)));
    for e in &out.edits {
        if matches!(e.edit, Edit::Spill { .. } | Edit::Reload { .. }) {
            assert!(!(r.start.0..r.end.0).contains(&(e.point.0 / 2)), "{e:?}");
        }
    }
}

#[test]
fn straight_line_copy_prefers_warm_fixed_hint_over_cold_hint() {
    let mut t = TFunc::new();
    let cold = t.block_cold(1);
    let warm = t.block(0);
    let x = t.vreg(Gpr64);
    let y = t.vreg(Gpr64);
    t.inst(cold, vec![Def(x, Fixed(PReg(2)))]);
    t.inst(cold, vec![]);
    t.edge(cold, warm);
    t.mov(warm, y, x);
    t.inst(warm, vec![Use(y, Fixed(PReg(1)))]);
    let env = test_env();
    let f = t.finish();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    assert_eq!(out.inst_allocs(Inst(2)), &[PReg(1), PReg(1)]);
}

#[test]
fn global_addr_loop_weight_keeps_table_ptr_in_register_across_loop() {
    let mut t = TFunc::new();
    let b_entry = t.block(0);
    let b_loop = t.block(1);
    let b_back = t.block(1);
    let b_exit = t.block(0);

    // `g_loop` is a rematerializable GlobalAddr used inside `b_loop` (depth 1).
    // `c_loop` is a rematerializable ConstInt also used inside `b_loop` (depth 1).
    // Plus 5 ordinary vregs live across the loop to create tight register pressure
    // (test_env has 6 GPRs: r0..r5). `g_loop` (scale 896) must outrank `c_loop` (scale 16)
    // and stay in a register across `b_loop` without inner-loop rematerialization.
    let g_loop = t.remat_vreg(Gpr64, RematKind::GlobalAddr(42));
    let c_loop = t.remat_vreg(Gpr64, RematKind::ConstInt(0x1234));
    let live: [VReg; 5] = std::array::from_fn(|_| t.vreg(Gpr64));

    t.inst(b_entry, vec![Def(g_loop, AnyReg)]);
    t.inst(b_entry, vec![Def(c_loop, AnyReg)]);
    for &v in &live {
        t.inst(b_entry, vec![Def(v, AnyReg)]);
    }
    t.inst(b_entry, vec![]);

    // Loop body uses `g_loop`, `c_loop`, and all 5 ordinary vregs (total 7 > 6 GPRs).
    t.inst(b_loop, vec![Use(g_loop, AnyReg)]);
    t.inst(b_loop, vec![Use(c_loop, AnyReg)]);
    for &v in &live {
        t.inst(b_loop, vec![Use(v, AnyReg)]);
    }
    t.inst(b_loop, vec![]);
    t.inst(b_back, vec![]);

    t.inst(b_exit, vec![Use(live[0], AnyReg)]);

    t.edge(b_entry, b_loop);
    t.edge(b_loop, b_back);
    t.edge(b_back, b_loop);
    t.edge(b_loop, b_exit);

    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();

    use crate::func::MachineFunc;
    let loop_range = f.block_insts(b_loop);
    let loop_global_remats = out
        .edits
        .iter()
        .filter(|e| {
            let inst = e.point.0 / 2;
            matches!(e.edit, crate::Edit::Remat { kind: RematKind::GlobalAddr(42), .. })
                && inst >= loop_range.start.0
                && inst < loop_range.end.0
        })
        .count();
    assert_eq!(
        loop_global_remats, 0,
        "loop-used GlobalAddr must not be evicted/rematerialized inside loop: {:?}",
        out.edits
    );
}

#[test]
fn const_zero_one_coalescing_allows_non_loop_call_free_and_blocks_loop_or_call() {
    // 1. Positive: non-loop, call-free `ConstInt(0)` coalesces into copy target.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![Def(c0, AnyReg)]);
    t.mov(b0, v, c0);
    t.inst(b0, vec![Use(v, Fixed(PReg(0)))]);
    let f = t.finish();
    let bs = bundles_of(&f);
    assert!(bs.contains(&vec![c0.0, v.0]), "non-loop call-free ConstInt(0) should coalesce: {bs:?}");
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();

    // 2. Positive: non-loop, call-free `ConstInt(1)` coalesces into merge phi.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let b2 = t.block(0);
    let b3 = t.block(0);
    let c1 = t.remat_vreg(Gpr64, RematKind::ConstInt(1));
    let y = t.vreg(Gpr64);
    let p = t.vreg(Gpr64);
    t.inst(b0, vec![]);
    t.inst(b1, vec![Def(c1, AnyReg)]);
    t.inst(b1, vec![]);
    t.inst(b2, vec![Def(y, AnyReg)]);
    t.inst(b2, vec![]);
    t.inst(b3, vec![Use(p, Fixed(PReg(0)))]);
    t.inst(b3, vec![]);
    t.edge(b0, b1);
    t.edge(b0, b2);
    t.edge(b1, b3);
    t.edge(b2, b3);
    t.phi(b3, p, &[c1, y]);
    let f = t.finish();
    let bs = bundles_of(&f);
    assert!(
        bs.iter().any(|b| b.contains(&c1.0) && b.contains(&p.0)),
        "non-loop call-free ConstInt(1) phi should coalesce: {bs:?}"
    );
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();

    // 3. Negative: `ConstInt(0)` must NOT coalesce into a loop-carried phi.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(1);
    let b2 = t.block(1);
    let b3 = t.block(0);
    let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
    let p = t.vreg(Gpr64);
    let p_next = t.vreg(Gpr64);
    t.inst(b0, vec![Def(c0, AnyReg)]);
    t.inst(b0, vec![]);
    t.inst(b1, vec![Use(p, AnyReg)]);
    t.inst(b1, vec![]);
    t.inst(b2, vec![Def(p_next, AnyReg)]);
    t.inst(b2, vec![]);
    t.inst(b3, vec![Use(p, AnyReg)]);
    t.inst(b3, vec![]);
    t.edge(b0, b1);
    t.edge(b1, b2);
    t.edge(b1, b3);
    t.edge(b2, b1);
    t.phi(b1, p, &[c0, p_next]);
    let bs = bundles_of(&t.finish());
    assert!(bs.contains(&vec![c0.0]), "ConstInt(0) must not coalesce into loop phi: {bs:?}");

    // 4. Negative: `ConstInt(0)` crossing a call must NOT coalesce.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let c0 = t.remat_vreg(Gpr64, RematKind::ConstInt(0));
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![Def(c0, AnyReg)]);
    t.call(b0, vec![]);
    t.mov(b0, v, c0);
    t.inst(b0, vec![Use(v, AnyReg)]);
    let bs = bundles_of(&t.finish());
    assert_eq!(bs, vec![vec![c0.0], vec![v.0]], "ConstInt(0) crossing call must not coalesce: {bs:?}");

    // 5. Negative: non-0/1 constant must NOT coalesce into non-remat copy target.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let c42 = t.remat_vreg(Gpr64, RematKind::ConstInt(42));
    let v = t.vreg(Gpr64);
    t.inst(b0, vec![Def(c42, AnyReg)]);
    t.mov(b0, v, c42);
    t.inst(b0, vec![Use(v, AnyReg)]);
    let bs = bundles_of(&t.finish());
    assert_eq!(bs, vec![vec![c42.0], vec![v.0]], "ConstInt(42) must not coalesce: {bs:?}");
}

#[test]
fn non_loop_trivial_const_crossing_call_avoids_csr_and_unassign_clears_dirty_csr() {
    // 1. Non-loop `ConstInt(5)` live across a call must rematerialize without dirtying a CSR.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let c5 = t.remat_vreg(Gpr64, RematKind::ConstInt(5));
    t.inst(b0, vec![Def(c5, AnyReg)]);
    t.call(b0, vec![]);
    t.inst(b0, vec![Use(c5, Fixed(PReg(0)))]);
    t.call(b0, vec![]);
    t.inst(b0, vec![Use(c5, Fixed(PReg(0)))]);
    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
    assert!(
        out.clobbered_callee_saved.is_empty(),
        "non-loop trivial const crossing call must not allocate a CSR: {:?}",
        out.clobbered_callee_saved
    );

    // 2. Unassigning the sole bundle on a high CSR clears `dirty_callee` so later
    //    call-crossing bundles pack compactly from `callee[0]`.
    let info = EnvInfo::new(&env);
    let mut t2 = TFunc::new();
    let b = t2.block(0);
    let v = t2.vreg(Gpr64);
    t2.inst(b, vec![Def(v, AnyReg)]);
    t2.call(b, vec![]);
    t2.inst(b, vec![Use(v, AnyReg)]);
    let f2 = t2.finish();
    let a2 = analyze(&f2, &info).unwrap();
    let mut al = Allocator::new(&a2, &info).unwrap();
    let high_csr = *info.callee[RegClass::Gpr64.index()].last().unwrap();
    let low_csr = info.callee[RegClass::Gpr64.index()][0];
    assert_ne!(high_csr, low_csr);
    al.assign(0, high_csr);
    assert!(al.dirty_callee.contains(high_csr));
    al.unassign(0);
    assert!(
        !al.dirty_callee.contains(high_csr),
        "evicting sole bundle on high CSR must clear dirty_callee"
    );
    let mut cands = Vec::new();
    al.candidates_into(0, &mut cands);
    assert_eq!(cands[0], low_csr, "call-crossing bundle must prefer lowest CSR: {cands:?}");
}

#[test]
fn dispatch_loop_header_state_outranks_arm_temps_and_verifies() {
    let mut env = crate::MachineEnv::empty();
    env.classes[Gpr64.index()] = crate::env::ClassRegs {
        preferred_caller_saved: vec![PReg(0), PReg(1), PReg(2)],
        non_preferred_callee_saved: vec![PReg(3)],
        scratch: vec![PReg(8)],
    };
    env.reserved = PRegSet::empty().with(PReg(31));

    let mut t = TFunc::new();
    let entry = t.block(0);
    let hdr = t.block(1);
    let arms: Vec<_> = (0..5).map(|_| t.block(1)).collect();
    let exit = t.block(0);
    let latch = t.block(1);

    let state_init = t.vreg(Gpr64);
    let state = t.vreg(Gpr64);
    let state_next = t.vreg(Gpr64);
    let tag = t.vreg(Gpr64);

    t.inst(entry, vec![Def(state_init, AnyReg)]);
    t.inst(entry, vec![]);
    t.inst(hdr, vec![Use(state, AnyReg), Def(tag, AnyReg)]);
    t.inst(hdr, vec![Use(tag, AnyReg)]);

    t.edge(entry, hdr);
    t.edge(hdr, exit);
    for &arm in &arms {
        t.edge(hdr, arm);
        t.edge(arm, latch);
        let t0 = t.vreg(Gpr64);
        let t1 = t.vreg(Gpr64);
        let t2 = t.vreg(Gpr64);
        let t3 = t.vreg(Gpr64);
        t.inst(arm, vec![Def(t0, AnyReg), Def(t1, AnyReg)]);
        t.inst(arm, vec![Def(t2, AnyReg), Def(t3, AnyReg)]);
        t.inst(arm, vec![Use(t0, AnyReg), Use(t1, AnyReg), Use(t2, AnyReg), Use(t3, AnyReg)]);
        t.inst(arm, vec![]);
    }
    t.inst(latch, vec![Use(state, AnyReg), Def(state_next, AnyReg)]);
    t.inst(latch, vec![]);
    t.edge(latch, hdr);
    t.phi(hdr, state, &[state_init, state_next]);
    t.inst(exit, vec![Use(state, AnyReg)]);

    let f = t.finish();
    let info = EnvInfo::new(&env);
    let an = analyze(&f, &info).unwrap();
    assert!(an.is_dispatch_header[hdr.index()]);
    for &arm in &arms {
        assert_eq!(an.dispatch_arm_div[arm.index()], 6);
    }
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
    let hdr_state_locs: Vec<_> = out
        .entry_locs(hdr)
        .iter()
        .filter(|&&(v, _)| v == state)
        .map(|&(_, l)| l)
        .collect();
    assert!(
        hdr_state_locs.iter().any(|l| matches!(l, crate::types::Loc::Reg(_)))
            && !hdr_state_locs.iter().any(|l| matches!(l, crate::types::Loc::Stack(_))),
        "dispatch header state should stay purely in a register: {hdr_state_locs:?}"
    );
}

#[test]
fn csr_reclamation_splits_inner_call_free_temp_to_preserve_outer_call_crossing_csr() {
    // Environment with 4 caller-saved GPRs (0..4) and 2 CSRs (4..6).
    // Depth-1 outer loop carries 2 call-crossing values (o0, o1) across an outer depth-1 call.
    // Depth-2 call-free inner loop uses 2 inner temps (t0, t1) that also cross a cold depth-0
    // call after exiting the loop (`v_cd = 0 < id_call_d = 1`). Without CSR reclamation,
    // depth-2 t0/t1 hog both CSRs and force o0/o1 to spill across the outer call; with
    // reclamation, o0/o1 reclaim the CSRs and t0/t1's call-free depth-2 ranges move cleanly
    // into caller-saved regs.
    let env = test_env();
    let clob = crate::Operand::CallClobberSet(crate::testing::caller_saved_set(&env));
    let mut t = TFunc::new();
    let entry = t.block(0);
    let outer_hdr = t.block(1);
    let inner = t.block(2);
    let inner_latch = t.block(2);
    let outer_latch = t.block(1);
    let outer_back = t.block(1);
    let cold_exit = t.block(0);

    let o0 = t.vreg(Gpr64);
    let o1 = t.vreg(Gpr64);
    let t0 = t.vreg(Gpr64);
    let t1 = t.vreg(Gpr64);

    t.inst(entry, vec![Def(o0, AnyReg), Def(o1, AnyReg)]);
    t.inst(entry, vec![]);
    t.inst(outer_hdr, vec![Use(o0, AnyReg), Use(o1, AnyReg)]);
    t.call(outer_hdr, vec![Use(o0, Fixed(PReg(0))), clob]);
    t.inst(outer_hdr, vec![Def(t0, AnyReg), Def(t1, AnyReg)]);
    t.inst(outer_hdr, vec![]);
    t.inst(inner, vec![Use(t0, AnyReg), Use(t1, AnyReg)]);
    t.inst(inner, vec![Use(t0, AnyReg), Use(t1, AnyReg)]);
    t.inst(inner, vec![]);
    t.inst(inner_latch, vec![]);
    t.inst(outer_latch, vec![Use(o0, AnyReg), Use(o1, AnyReg)]);
    t.inst(outer_latch, vec![]);
    t.inst(outer_back, vec![]);
    t.call(cold_exit, vec![Use(o1, Fixed(PReg(0))), clob]);
    t.inst(cold_exit, vec![Use(t0, AnyReg), Use(t1, AnyReg), Use(o0, AnyReg), Use(o1, AnyReg)]);
    t.inst(cold_exit, vec![]);

    t.edge(entry, outer_hdr);
    t.edge(outer_hdr, inner);
    t.edge(inner, inner_latch);
    t.edge(inner_latch, inner);
    t.edge(inner, outer_latch);
    t.edge(outer_latch, outer_back);
    t.edge(outer_back, outer_hdr);
    t.edge(outer_latch, cold_exit);

    let f = t.finish();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
    let info = EnvInfo::new(&env);
    let allocs = out.inst_allocs(Inst(2));
    assert!(
        info.callee_saved.contains(allocs[0]) && info.callee_saved.contains(allocs[1]),
        "outer depth-1 call-crossing values must retain CSRs, got {allocs:?} (spills={})",
        out.stats.spills
    );
}

#[test]
fn call_clobber_of_wider_alias_preserves_narrower_callee_saved_reg() {
    // Models Win64 AVX2: `PReg(27)` (`ymm6`) aliases `PReg(19)` (`xmm6`); a call clobbers
    // `ymm6` upper bits (`CallClobberSet([..., PReg(27)])`) while preserving `xmm6` (`PReg(19)`).
    let env = crate::testing::test_env_aliased();
    let xmm_cs = PReg(19);

    // Clobber all caller-saved Vec128 (16..=18) AND all Vec256 including `p27` (24..=27).
    let mut clob_set = crate::types::PRegSet::empty();
    for p in [16u8, 17, 18, 24, 25, 26, 27] {
        clob_set.insert(PReg(p));
    }
    let mut t = TFunc::new();
    let b = t.block(0);
    let v128 = t.vreg(RegClass::Vec128);
    let v256 = t.vreg(RegClass::Vec256);
    t.inst(b, vec![Def(v128, AnyReg), Def(v256, AnyReg)]);
    t.call(b, vec![crate::Operand::CallClobberSet(clob_set)]);
    t.inst(b, vec![Use(v128, AnyReg), Use(v256, AnyReg)]);
    let f = t.finish();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify::verify(&f, &env, &out).unwrap();
    // `v128` must survive across the call in `xmm_cs` without spilling, while `v256` must spill.
    assert_eq!(out.inst_allocs(Inst(0))[0], xmm_cs);
    assert_eq!(out.inst_allocs(Inst(2))[0], xmm_cs);
    assert!(
        out.edits.iter().any(|e| matches!(
            e.edit,
            crate::output::Edit::Spill { src, .. } if src == out.inst_allocs(Inst(0))[1]
        )),
        "clobbered Vec256 must still spill across call: {:?}",
        out.edits
    );
}

/// `early` arrives in `p0` and leaves in `p0`; a busier value is live together with it.
fn function_passing_a_register_through(uses: usize) -> (crate::testing::TestFunc, VReg) {
    let mut t = TFunc::new();
    let b = t.block(0);
    let early = t.vreg(Gpr64);
    let busy = t.vreg(Gpr64);
    t.inst(b, vec![Def(early, Fixed(PReg(0)))]);
    t.inst(b, vec![Def(busy, AnyReg)]);
    for _ in 0..uses {
        t.inst(b, vec![Use(busy, AnyReg)]);
    }
    t.inst(b, vec![Use(early, Fixed(PReg(0)))]);
    (t.finish(), busy)
}

#[test]
fn a_busy_value_leaves_the_register_another_one_arrives_in() {
    let (f, busy) = function_passing_a_register_through(9);
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    assert!(out.edits.is_empty(), "nothing moves: {:?}", out.edits);
    let first_use = crate::types::Inst(2);
    assert_eq!(f.inst_data(first_use).ops, vec![Use(busy, AnyReg)]);
    assert_ne!(out.inst_allocs(first_use), &[PReg(0)]);
}

#[test]
fn a_wanted_register_is_still_taken_when_it_is_the_only_free_one() {
    let (f, busy) = function_passing_a_register_through(9);
    let mut env = test_env();
    env.classes[Gpr64.index()].preferred_caller_saved.truncate(1);
    env.classes[Gpr64.index()].non_preferred_callee_saved.clear();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    assert_eq!(f.inst_data(crate::types::Inst(2)).ops, vec![Use(busy, AnyReg)]);
    assert_eq!(out.inst_allocs(crate::types::Inst(2)), &[PReg(0)]);
}

#[test]
fn split_fragment_drops_stale_caller_hint_and_stays_in_group_reg() {
    // `x` enters in caller-saved `PReg(0)` and is live across a call in the loop cold arm,
    // while hot loop blocks use `x` without touching `PReg(0)`'s reservation. When split
    // around the call, the call-free fragment must drop the stale `PReg(0)` hint and reuse
    // `group_reg` (the callee-saved reg) instead of bouncing to `PReg(0)` and back.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let hdr = t.block(1);
    let b_fast = t.block(1);
    let b_call = t.block(1);
    let b_back = t.block(1);
    let b_latch = t.block(1);
    let exit = t.block(0);
    t.edge(b0, hdr);
    t.edge(hdr, b_fast);
    t.edge(hdr, b_call);
    t.edge(b_fast, b_back);
    t.edge(b_call, b_back);
    t.edge(b_back, b_latch);
    t.edge(b_latch, hdr);
    t.edge(b_back, exit);

    let x = t.vreg(Gpr64);
    t.inst(b0, vec![Def(x, Fixed(PReg(0)))]);
    t.inst(b0, vec![]);
    t.inst(hdr, vec![Use(x, AnyReg)]);
    t.inst(hdr, vec![]);
    t.inst(b_fast, vec![Use(x, AnyReg)]);
    t.inst(b_fast, vec![]);
    t.call(b_call, vec![crate::types::Operand::CallClobberSet(PRegSet::from_iter([PReg(0), PReg(1)]))]);
    t.inst(b_call, vec![Use(x, AnyReg)]);
    t.inst(b_call, vec![]);
    t.inst(b_back, vec![Use(x, AnyReg)]);
    t.inst(b_back, vec![]);
    t.inst(b_latch, vec![]);
    t.inst(exit, vec![Use(x, AnyReg)]);
    t.inst(exit, vec![]);

    let f = t.finish();
    let env = test_env();
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    // All uses of `x` across entry and loop should stay in the same CSR without
    // bouncing back to `PReg(0)` inside the loop.
    let hdr_reg = out.inst_allocs(crate::types::Inst(2))[0];
    let fast_reg = out.inst_allocs(crate::types::Inst(4))[0];
    let back_reg = out.inst_allocs(crate::types::Inst(9))[0];
    assert_eq!(hdr_reg, fast_reg);
    assert_eq!(hdr_reg, back_reg);
}

#[test]
fn depth0_dense_entry_prefix_peels_before_spanned_loop() {
    // `x` is defined and used 4 times in `b0` (depth 0), spans a high-pressure loop `lp`
    // (depth 1) with zero uses inside `lp`, and has one use in `exit` (depth 0).
    // Rather than globally spilling `x` and reloading 4 times in `b0`, regalloc should peel
    // the call-free `b0` prefix into a register and only spill across `lp`.
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let lp = t.block(1);
    let latch = t.block(1);
    let exit = t.block(0);
    t.edge(b0, lp);
    t.edge(lp, latch);
    t.edge(latch, lp);
    t.edge(lp, exit);

    let x = t.vreg(Gpr64);
    let l0 = t.vreg(Gpr64);
    let l1 = t.vreg(Gpr64);
    let l2 = t.vreg(Gpr64);
    let l3 = t.vreg(Gpr64);
    t.inst(b0, vec![Def(x, Fixed(PReg(0)))]);
    t.inst(b0, vec![Use(x, AnyReg)]);
    t.inst(b0, vec![Use(x, AnyReg)]);
    t.inst(b0, vec![Use(x, AnyReg)]);
    t.inst(b0, vec![Use(x, AnyReg)]);
    t.inst(b0, vec![Def(l0, AnyReg), Def(l1, AnyReg), Def(l2, AnyReg), Def(l3, AnyReg)]);
    t.inst(b0, vec![]);
    // Keep all 4 regs busy inside the loop so `x` cannot hold a register across `lp`.
    t.inst(lp, vec![Use(l0, AnyReg), Use(l1, AnyReg), Use(l2, AnyReg), Use(l3, AnyReg)]);
    t.inst(lp, vec![Use(l0, AnyReg), Use(l1, AnyReg), Use(l2, AnyReg), Use(l3, AnyReg)]);
    t.inst(lp, vec![]);
    t.inst(latch, vec![]);
    t.inst(exit, vec![Use(x, AnyReg)]);
    t.inst(exit, vec![]);

    let f = t.finish();
    let env = test_env(); // 4 total GPRs (2 caller, 2 callee)
    let out = crate::allocate(&f, &env).unwrap();
    crate::verify(&f, &env, &out).unwrap();
    let reloads_in_b0 = out
        .edits
        .iter()
        .filter(|e| {
            matches!(e.edit, crate::output::Edit::Reload { .. }) && e.point.0 / 2 <= 5
        })
        .count();
    assert_eq!(reloads_in_b0, 0, "entry-block uses of `x` must not reload from spill slot: {:?}", out.edits);
}
