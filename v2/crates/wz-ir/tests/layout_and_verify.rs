//! Layout size invariants, wz-target re-export identity, 8,192+ stack-slot stress test,
//! and exhaustive positive & negative SSA/CFG/dominance/atomic/EH verifier tests.

use core::any::TypeId as RustTypeId;
use core::mem::size_of;

use wz_ir::*;

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn win64_target() -> TargetSpec {
    TargetSpec::parse("x86_64-pc-windows-msvc").unwrap()
}

#[test]
fn compile_time_size_invariants_and_target_reexports() {
    const {
        assert!(size_of::<Inst>() == 16);
        assert!(size_of::<ValueMeta>() == 8);
        assert!(size_of::<BlockId>() == 4);
        assert!(size_of::<InstId>() == 4);
        assert!(size_of::<ValueId>() == 4);
        assert!(size_of::<SlotId>() == 4);
        assert!(size_of::<FuncId>() == 4);
        assert!(size_of::<DataId>() == 4);
        assert!(size_of::<RegionId>() == 4);
        assert!(size_of::<TypeId>() == 2);
    }

    assert_eq!(size_of::<Inst>(), 16);
    assert_eq!(size_of::<ValueMeta>(), 8);

    // Zero duplicate enums: wz-ir re-exports exact wz-target types
    assert_eq!(
        RustTypeId::of::<wz_ir::OptLevel>(),
        RustTypeId::of::<wz_target::OptLevel>()
    );
    assert_eq!(
        RustTypeId::of::<wz_ir::CallingConv>(),
        RustTypeId::of::<wz_target::CallingConv>()
    );
    assert_eq!(
        RustTypeId::of::<wz_ir::CpuFeatures>(),
        RustTypeId::of::<wz_target::CpuFeatures>()
    );
    assert_eq!(
        RustTypeId::of::<wz_ir::Arm64Features>(),
        RustTypeId::of::<wz_target::Arm64Features>()
    );
    assert_eq!(
        RustTypeId::of::<wz_ir::X86_64Features>(),
        RustTypeId::of::<wz_target::X86_64Features>()
    );
}

#[test]
fn stress_ten_thousand_stack_slots_verify_codec_text_and_interp() {
    const SLOT_COUNT: usize = 10_000;
    const {
        assert!(SLOT_COUNT >= 8_192);
    }

    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function("many_slots", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);

        let mut slots = Vec::with_capacity(SLOT_COUNT);
        for _ in 0..SLOT_COUNT {
            slots.push(fb.create_slot(8, 8));
        }
        assert_eq!(slots[0], SlotId::new(0));
        assert_eq!(slots[8192], SlotId::new(8192));
        assert_eq!(slots[SLOT_COUNT - 1], SlotId::new((SLOT_COUNT - 1) as u32));

        let p0 = fb.addr_of_slot(slots[0]);
        let p_mid = fb.addr_of_slot(slots[8192]);
        let p_last = fb.addr_of_slot(slots[SLOT_COUNT - 1]);

        let c1 = fb.const_int(TypeId::I64, 100);
        let c2 = fb.const_int(TypeId::I64, 200);
        let c3 = fb.const_int(TypeId::I64, 300);
        fb.store(p0, c1, 8);
        fb.store(p_mid, c2, 8);
        fb.store(p_last, c3, 8);

        let v1 = fb.load(p0, TypeId::I64, 8);
        let v2 = fb.load(p_mid, TypeId::I64, 8);
        let v3 = fb.load(p_last, TypeId::I64, 8);
        let s1 = fb.add(v1, v2);
        let s2 = fb.add(s1, v3);
        fb.ret(&[s2]);
        fb.finish();
    }
    let m = mb.finish();

    verify_module(&m).expect("10,000 stack slots must verify cleanly");

    let encoded = encode_module(&m);
    let decoded = decode_module(&encoded).expect("10,000 stack slots must decode cleanly");
    assert_eq!(decoded, m);

    let text = print_module(&m);
    let parsed = parse_module(&text).expect("10,000 stack slots must parse cleanly");
    assert_eq!(parsed, m);

    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(fid, &[]).expect("interpret 10,000 slots");
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(600)])
    );
}

#[test]
fn verifier_catches_entry_block_phi_and_incoming_edge() {
    // 1. Entry block with Phi
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function("entry_phi", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let (_, pv) = fb.phi(TypeId::I64, &[]);
        fb.ret(&[pv]);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::EntryBlockRule)
    );

    // 2. Entry block targeted by backedge `jmp bb0`
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let f2 = mb2.declare_function("entry_edge", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.jump(bb1);
        fb.switch_to_block(bb1);
        fb.jump(bb0);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::EntryBlockRule)
    );
}

#[test]
fn verifier_catches_phi_ordering_and_predecessor_mismatch() {
    // 1. Phi after non-Phi
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function(
        "late_phi",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        fb.jump(bb1);
        fb.switch_to_block(bb1);
        let _c = fb.const_int(TypeId::I64, 1);
        let (_, pv) = fb.phi(TypeId::I64, &[(bb0, p)]);
        fb.ret(&[pv]);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::PhiRule));

    // 2. Phi missing a CFG predecessor & type mismatch
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let f2 = mb2.declare_function(
        "bad_phi_preds",
        vec![TypeId::I1, TypeId::I64, TypeId::I32],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        let bb3 = fb.create_block();
        fb.switch_to_block(bb0);
        let c = fb.param(0);
        let v64 = fb.param(1);
        let v32 = fb.param(2);
        fb.branch(c, bb1, bb2);
        fb.switch_to_block(bb1);
        fb.jump(bb3);
        fb.switch_to_block(bb2);
        fb.jump(bb3);
        fb.switch_to_block(bb3);
        // Only bb1 (missing bb2) and wrong type v32
        let (_, pv) = fb.phi(TypeId::I64, &[(bb1, v32)]);
        let _ = v64;
        fb.ret(&[pv]);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .filter(|e| e.kind == VerifyErrorKind::PhiRule)
            .count()
            >= 2
    );
}

#[test]
fn verifier_catches_terminator_and_switch_errors() {
    // Missing terminator & early terminator
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function("bad_term", vec![TypeId::I8], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.jump(bb1);
        let _dead = fb.const_int(TypeId::I64, 5); // after terminator!
        fb.switch_to_block(bb1);
        let _no_term = fb.const_int(TypeId::I64, 7); // no terminator!
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .filter(|e| e.kind == VerifyErrorKind::TerminatorRule)
            .count()
            >= 2
    );

    // Duplicate switch key & key out of I8 range
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let f2 = mb2.declare_function("bad_sw", vec![TypeId::I8], vec![], CallingConv::Rust);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        fb.switch(p, bb1, vec![(1, bb1), (1, bb1), (300, bb1)]);
        fb.switch_to_block(bb1);
        fb.ret(&[]);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::TerminatorRule)
    );
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::TypeMismatch)
    );
}

#[test]
fn verifier_catches_dominance_violations() {
    // 1. Sibling branch use (then_bb defines v, else_bb uses v -> non-dominating!)
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function(
        "bad_dom",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_then = fb.create_block();
        let bb_else = fb.create_block();
        fb.switch_to_block(bb0);
        let c = fb.param(0);
        fb.branch(c, bb_then, bb_else);
        fb.switch_to_block(bb_then);
        let only_in_then = fb.const_int(TypeId::I64, 42);
        fb.ret(&[only_in_then]);
        fb.switch_to_block(bb_else);
        fb.ret(&[only_in_then]); // DOMINANCE VIOLATION!
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation)
    );

    // 2. Use of Invoke return value in unwind_bb (invalid!)
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let pers = mb2.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb2.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f2 = mb2.declare_function(
        "bad_invoke_dom",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_uw = fb.create_block();
        fb.switch_to_block(bb0);
        let (_, inv_val) = fb.invoke(callee, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let inv_val = inv_val.unwrap();
        fb.switch_to_block(bb_ok);
        fb.ret(&[inv_val]);
        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, _lp) = fb.landingpad(pair_ty, pers, true, vec![EhClause::CatchAll]);
        fb.ret(&[inv_val]); // ILLEGAL: invoke result not defined along unwind edge!
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation)
    );
}

#[test]
fn verifier_catches_atomic_ordering_and_alignment_and_simd_bounds() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function(
        "bad_atomics",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let v = fb.param(1);
        // Illegal load ordering Release
        let _ = fb.atomic_load(p, TypeId::I64, 8, AtomicOrder::Release);
        // Illegal store ordering Acquire & non-power-of-two align 3
        fb.atomic_store(p, v, 3, AtomicOrder::Acquire);
        // Illegal cmpxchg failure > success (SeqCst > Acquire)
        let _ = fb.atomic_cmpxchg(p, v, v, 8, AtomicOrder::Acquire, AtomicOrder::SeqCst, false);
        // Illegal cmpxchg failure == Release
        let _ = fb.atomic_cmpxchg(p, v, v, 8, AtomicOrder::SeqCst, AtomicOrder::Release, false);
        // Illegal fence Relaxed
        fb.fence(AtomicOrder::Relaxed, false);
        // Illegal shuffle mask index >= 2 * lanes (V128_I32 has 4 lanes, max idx is 7)
        let vz = fb.const_zero(TypeId::V128_I32);
        let _ = fb.vec_shuffle(vz, vz, &[0, 1, 2, 8]);
        // Illegal alignment 0 on load
        let _ = fb.load(p, TypeId::I64, 0);
        fb.ret(&[]);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .filter(|e| e.kind == VerifyErrorKind::InvalidAtomicOrder)
            .count()
            >= 5
    );
    assert!(
        errs.iter()
            .filter(|e| e.kind == VerifyErrorKind::InvalidAlignment)
            .count()
            >= 2
    );
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
}

#[test]
fn verifier_catches_itanium_and_seh_funclet_violations() {
    // 1. Itanium LandingPad targeted by regular Jump (illegal!)
    let mut mb = ModuleBuilder::new(arm64_target());
    let pers = mb.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let f = mb.declare_function("bad_lp", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.jump(bb1);
        fb.switch_to_block(bb1);
        let (_, lp) = fb.landingpad(
            TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
            pers,
            true,
            vec![],
        );
        fb.resume(lp);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::EhRule));

    // 2. Win64 SEH: `ret` inside CleanupPad funclet (illegal, must use `cleanupret`)
    let mut mb2 = ModuleBuilder::new(win64_target());
    let may_throw = mb2.declare_extern(
        "thrower",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let f2 = mb2.declare_function("bad_seh_ret", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_clean = fb.create_block();
        fb.switch_to_block(bb0);
        fb.invoke(may_throw, &[], TypeId::VOID, bb_ok, bb_clean, None, None);
        fb.switch_to_block(bb_ok);
        fb.ret(&[]);
        fb.switch_to_block(bb_clean);
        let (_, _cpad) = fb.cleanup_pad(None, &[]);
        fb.ret(&[]); // ILLEGAL inside funclet!
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(errs2.iter().any(|e| e.kind == VerifyErrorKind::EhRule));
}

#[test]
fn verifier_catches_cyclic_regions_and_out_of_bounds_slots() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function("bad_reg", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let _p = fb.addr_of_slot(SlotId::new(99)); // out of bounds slot!
        let r0 = fb.create_region(RegionId::new(1), RegionKind::Cold);
        let _r1 = fb.create_region(r0, RegionKind::Cold); // cycle r0 -> r1 -> r0!
        fb.ret(&[]);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::RegionRule));
}
