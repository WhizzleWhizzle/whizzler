//! The verifier must reject corrupted allocations with the right structured error.

use wz_regalloc::testing::{TFunc, TestFunc, caller_saved_set, test_env};
use wz_regalloc::{
    AllocOutput, Constraint::*, Edit, Inst, Loc, MachineEnv, Operand::*, PReg, RegClass::*, RematKind, VReg,
    VerifyErrorKind,
};

fn alloc(f: &TestFunc, env: &MachineEnv) -> AllocOutput {
    let out = wz_regalloc::allocate(f, env).unwrap();
    wz_regalloc::verify(f, env, &out).unwrap();
    out
}

fn expect(f: &TestFunc, env: &MachineEnv, out: &AllocOutput, kind: VerifyErrorKind) {
    match wz_regalloc::verify(f, env, out) {
        Err(e) => {
            assert_eq!(e.kind, kind, "wrong error: {e}");
            assert!(!e.message.is_empty());
            if !matches!(kind, VerifyErrorKind::MalformedOutput | VerifyErrorKind::BadSpillSlot) {
                assert!(e.block.is_some() && !e.trace.is_empty(), "error lacks location/trace: {e}");
            }
        }
        Ok(()) => panic!("verifier accepted corrupted output (expected {kind:?})"),
    }
}

fn set_alloc(out: &mut AllocOutput, inst: u32, op: usize, r: PReg) {
    let s = out.inst_op_start[inst as usize] as usize;
    out.allocs[s + op] = r;
}

/// `n` values live across `calls` calls, then used.
fn calls_func(env: &MachineEnv, n: usize, calls: usize, remat: bool) -> TestFunc {
    let clob = caller_saved_set(env);
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let vs: Vec<VReg> = (0..n)
        .map(|k| if remat { t.remat_vreg(Gpr64, RematKind::ConstInt(k as u64)) } else { t.vreg(Gpr64) })
        .collect();
    for &v in &vs {
        t.inst(b0, vec![Def(v, AnyReg)]);
    }
    for _ in 0..calls {
        t.call(b0, vec![CallClobberSet(clob)]);
    }
    for c in vs.chunks(3) {
        t.inst(b0, c.iter().map(|&v| Use(v, AnyReg)).collect());
    }
    t.finish()
}

fn simple() -> TestFunc {
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let a = t.vreg(Gpr64);
    let b = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    let d = t.vreg(Gpr64);
    t.inst(b0, vec![Def(a, AnyReg)]);
    t.inst(b0, vec![Def(b, AnyReg)]);
    t.inst(b0, vec![Use(a, AnyReg), Use(b, AnyReg), Def(c, Tied(0))]);
    t.inst(b0, vec![Use(c, AnyReg), Use(b, AnyReg), EarlyClobber(d, AnyReg)]);
    t.inst(b0, vec![Use(d, Fixed(PReg(0))), Use(b, AnyReg)]);
    t.finish()
}

#[test]
fn detects_operand_constraint_violations() {
    let env = test_env();
    let f = simple();
    let good = alloc(&f, &env);
    let a = |i: u32| good.inst_allocs(Inst(i)).to_vec();

    let mut out = good.clone();
    set_alloc(&mut out, 4, 0, PReg(1));
    expect(&f, &env, &out, VerifyErrorKind::FixedConstraint);

    let mut out = good.clone();
    let other = (0..6).map(PReg).find(|&r| r != a(2)[0] && r != a(2)[1]).unwrap();
    set_alloc(&mut out, 2, 2, other);
    expect(&f, &env, &out, VerifyErrorKind::TiedConstraint);

    let mut out = good.clone();
    set_alloc(&mut out, 3, 2, a(3)[1]);
    expect(&f, &env, &out, VerifyErrorKind::EarlyClobber);

    let mut out = good.clone();
    set_alloc(&mut out, 3, 0, a(3)[1]);
    expect(&f, &env, &out, VerifyErrorKind::UseMismatch);

    let mut out = good.clone();
    set_alloc(&mut out, 0, 0, PReg(8));
    expect(&f, &env, &out, VerifyErrorKind::BadRegister);

    let mut out = good;
    out.allocs.pop();
    expect(&f, &env, &out, VerifyErrorKind::MalformedOutput);
}

#[test]
fn detects_value_live_across_call_in_clobbered_register() {
    let env = test_env();
    let f = calls_func(&env, 1, 1, false);
    let mut out = alloc(&f, &env);
    assert!(out.edits.is_empty(), "single value should live in a callee-saved register");
    set_alloc(&mut out, 0, 0, PReg(2));
    set_alloc(&mut out, 2, 0, PReg(2));
    expect(&f, &env, &out, VerifyErrorKind::CallClobbered);
}

#[test]
fn detects_missing_reload_and_overlapping_slots() {
    let env = test_env();
    let f = calls_func(&env, 9, 2, false);
    let good = alloc(&f, &env);
    assert!(good.spill_slots.slots.len() >= 2);

    let mut out = good.clone();
    let k = out.edits.iter().position(|e| matches!(e.edit, Edit::Reload { .. })).unwrap();
    out.edits.remove(k);
    // The register still holds whatever the call left there.
    let e = wz_regalloc::verify(&f, &env, &out).unwrap_err();
    assert!(matches!(e.kind, VerifyErrorKind::UseMismatch | VerifyErrorKind::CallClobbered), "{e}");

    let mut out = good.clone();
    out.spill_slots.slots[1].offset = out.spill_slots.slots[0].offset;
    expect(&f, &env, &out, VerifyErrorKind::SpillSlotOverlap);

    let mut out = good.clone();
    out.spill_slots.slots[0].offset += 4;
    expect(&f, &env, &out, VerifyErrorKind::BadSpillSlot);

    let mut out = good;
    out.clobbered_callee_saved = wz_regalloc::PRegSet::empty();
    expect(&f, &env, &out, VerifyErrorKind::CalleeSavedNotReported);
}

#[test]
fn detects_bad_remat() {
    let env = test_env();
    let f = calls_func(&env, 9, 2, true);
    let mut out = alloc(&f, &env);
    let e = out.edits.iter_mut().find(|e| matches!(e.edit, Edit::Remat { .. })).unwrap();
    if let Edit::Remat { kind, .. } = &mut e.edit {
        *kind = RematKind::ConstInt(999_999);
    }
    expect(&f, &env, &out, VerifyErrorKind::RematMismatch);
}

#[test]
fn detects_block_boundary_inconsistency() {
    let env = test_env();
    let mut t = TFunc::new();
    let b0 = t.block(0);
    let b1 = t.block(0);
    let v = t.vreg(Gpr64);
    let w = t.vreg(Gpr64);
    t.inst(b0, vec![Def(v, AnyReg)]);
    t.inst(b0, vec![Def(w, AnyReg)]);
    t.inst(b0, vec![]);
    t.edge(b0, b1);
    t.inst(b1, vec![Use(v, AnyReg), Use(w, AnyReg)]);
    let f = t.finish();
    let good = alloc(&f, &env);

    let mut out = good.clone();
    let s = out.block_entry_start[1] as usize;
    let Loc::Reg(r) = out.block_entry_locs[s].1 else { panic!() };
    let other = (0..6).map(PReg).find(|&x| x != r).unwrap();
    out.block_entry_locs[s].1 = Loc::Reg(other);
    // Keep the instruction consistent with the (wrong) declaration so only the edge fails.
    set_alloc(&mut out, 3, 0, other);
    let ret = wz_regalloc::verify(&f, &env, &out).unwrap_err();
    assert!(
        matches!(ret.kind, VerifyErrorKind::BlockBoundary | VerifyErrorKind::UseMismatch),
        "{ret}"
    );

    let mut out = good;
    let s = out.block_entry_start[1] as usize;
    out.block_entry_locs.remove(s);
    for x in out.block_entry_start.iter_mut().skip(2) {
        *x -= 1;
    }
    expect(&f, &env, &out, VerifyErrorKind::EntryDeclMismatch);
}
