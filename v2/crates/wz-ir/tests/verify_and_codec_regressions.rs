//! Regression tests for Wave 2A Defects #1, #2, #3, #7 and verifier polish:
//! - Defect #1: `Invoke` normal-edge dominance (all 3 invalid repros + valid loop/phi controls)
//! - Defect #2: Unwind edges (`Invoke`, `CleanupRet`, `CatchSwitch`) MUST target valid EH pads
//! - Defect #3: `InlineAsm` `InOut` / `InLateOut` `out_ty` (and `Out`/`LateOut` `TOKEN`) validation
//! - Verifier polish: `TailCall` with `funclet: Some(...)`, `LandingPad` with `TOKEN` result,
//!   `ConstInt`/`ConstFloat`/`ConstVec` `ops_len == 0`, trailing zeros on `ConstData::Vec` & `ShuffleMask`
//! - Defect #7: `FunctionIndex` overlap/duplicate rejection & Spec §6.2 decoded ID range checks

use wz_ir::*;

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn win64_target() -> TargetSpec {
    TargetSpec::parse("x86_64-pc-windows-msvc").unwrap()
}

/// Recomputes and writes the 32-byte BLAKE3 integrity trailer at the end of a WZIR buffer.
fn resign_wzir(buf: &mut [u8]) {
    assert!(buf.len() >= 32);
    let payload_len = buf.len() - 32;
    let hash = blake3::hash(&buf[..payload_len]);
    buf[payload_len..].copy_from_slice(hash.as_bytes());
}

/// Finds `(offset, len)` of the section with tag `wanted_kind` in a WZIR v1 buffer.
fn find_wzir_section(buf: &[u8], wanted_kind: u32) -> (usize, usize) {
    let section_count = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    let dir_start = 24usize;
    for i in 0..section_count {
        let e = dir_start + i * 20;
        let kind = u32::from_le_bytes(buf[e..e + 4].try_into().unwrap());
        let off = u64::from_le_bytes(buf[e + 4..e + 12].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(buf[e + 12..e + 20].try_into().unwrap()) as usize;
        if kind == wanted_kind {
            return (off, len);
        }
    }
    panic!("section kind {wanted_kind} not found");
}

// ===========================================================================
// Defect #1: Invoke normal-edge dominance
// ===========================================================================

#[test]
fn defect1_invoke_repro_a_unwind_jumps_to_normal_bb_rejects_direct_use() {
    // Repro (a): bb0 -> ok/uw; bb_uw -> bb_ok; bb_ok: ret %r
    let mut mb = ModuleBuilder::new(arm64_target());
    let pers = mb.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f = mb.declare_function("repro_a", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_uw = fb.create_block();

        fb.switch_to_block(bb0);
        let (_, r) = fb.invoke(callee, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let _ = fb.landingpad(pair_ty, pers, true, vec![EhClause::CatchAll]);
        fb.jump(bb_ok);

        fb.switch_to_block(bb_ok);
        fb.ret(&[r]);
        fb.finish();
    }

    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation),
        "expected DominanceViolation for repro (a), got: {errs:?}"
    );
}

#[test]
fn defect1_invoke_repro_b_same_normal_and_unwind_dest_rejected() {
    // Repro (b): bb0 -> both/both; bb_both: ret %r
    let mut mb = ModuleBuilder::new(arm64_target());
    let callee = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f = mb.declare_function("repro_b", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_both = fb.create_block();

        fb.switch_to_block(bb0);
        let (_, r) = fb.invoke(callee, &[], TypeId::I64, bb_both, bb_both, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_both);
        fb.ret(&[r]);
        fb.finish();
    }

    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation),
        "expected DominanceViolation for repro (b), got: {errs:?}"
    );

    // Also reject a direct Phi in bb_both when normal_bb == unwind_bb
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let callee2 = mb2.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f2 = mb2.declare_function("repro_b_phi", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb_both = fb.create_block();

        fb.switch_to_block(bb0);
        let (_, r) = fb.invoke(callee2, &[], TypeId::I64, bb_both, bb_both, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_both);
        let (_, pv) = fb.phi(TypeId::I64, &[(bb0, r)]);
        fb.ret(&[pv]);
        fb.finish();
    }

    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation),
        "expected DominanceViolation for Phi in bb_both when normal_bb == unwind_bb, got: {errs2:?}"
    );
}

#[test]
fn defect1_invoke_repro_c_bypass_into_normal_then_downstream_phi_rejected() {
    // Repro (c): bb0 -> ok/uw; bb_uw -> bb_ok; bb_ok -> bb_join; bb_join: phi [bb_ok: %r]
    let mut mb = ModuleBuilder::new(arm64_target());
    let pers = mb.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f = mb.declare_function("repro_c", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_uw = fb.create_block();
        let bb_join = fb.create_block();

        fb.switch_to_block(bb0);
        let (_, r) = fb.invoke(callee, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let _ = fb.landingpad(pair_ty, pers, true, vec![EhClause::CatchAll]);
        fb.jump(bb_ok);

        fb.switch_to_block(bb_ok);
        fb.jump(bb_join);

        fb.switch_to_block(bb_join);
        let (_, pv) = fb.phi(TypeId::I64, &[(bb_ok, r)]);
        fb.ret(&[pv]);
        fb.finish();
    }

    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation),
        "expected DominanceViolation for repro (c), got: {errs:?}"
    );

    // Also reject Phi in bb_ok using %r on the bb_uw bypass edge or on a loop backedge when bb_uw bypasses
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let pers2 = mb2.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee2 = mb2.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f2 = mb2.declare_function(
        "repro_c_uw_phi",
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
        let (_, r) = fb.invoke(callee2, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let _ = fb.landingpad(pair_ty, pers2, true, vec![EhClause::CatchAll]);
        fb.jump(bb_ok);

        fb.switch_to_block(bb_ok);
        let (_, pv) = fb.phi(TypeId::I64, &[(bb0, r), (bb_uw, r)]);
        fb.ret(&[pv]);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::DominanceViolation),
        "expected DominanceViolation for Phi using invoke result on bb_uw edge, got: {errs2:?}"
    );
}

#[test]
fn defect1_invoke_valid_loop_backedge_and_direct_phi_pass() {
    // Valid case 1: normal-edge loop backedge (bb0 -> ok/uw; bb_ok -> bb_loop -> bb_ok)
    let mut mb = ModuleBuilder::new(arm64_target());
    let pers = mb.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f = mb.declare_function(
        "valid_loop_backedge",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_loop = fb.create_block();
        let bb_exit = fb.create_block();
        let bb_uw = fb.create_block();

        fb.switch_to_block(bb0);
        let cond = fb.param(0);
        let (_, r) = fb.invoke(callee, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_ok);
        let (phi_inst, acc) = fb.phi(TypeId::I64, &[(bb0, r)]);
        let sum = fb.add(acc, r);
        fb.branch(cond, bb_loop, bb_exit);

        fb.switch_to_block(bb_loop);
        let next = fb.add(sum, r);
        fb.jump(bb_ok);
        fb.add_phi_incoming(phi_inst, bb_loop, next);

        fb.switch_to_block(bb_exit);
        let out = fb.add(sum, r);
        fb.ret(&[out]);

        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, lp) = fb.landingpad(pair_ty, pers, true, vec![EhClause::CatchAll]);
        fb.resume(lp);
        fb.finish();
    }
    verify_module(&mb.finish()).expect("valid invoke normal-edge loop backedge must pass");

    // Valid case 2: direct Phi in bb_ok when bb_ok != bb_uw and bb_uw also jumps to bb_ok
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let pers2 = mb2.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee2 = mb2.declare_extern(
        "may_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
    );
    let f2 = mb2.declare_function(
        "valid_direct_phi",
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
        let (_, r) = fb.invoke(callee2, &[], TypeId::I64, bb_ok, bb_uw, None, None);
        let r = r.unwrap();

        fb.switch_to_block(bb_uw);
        let pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let _ = fb.landingpad(pair_ty, pers2, true, vec![EhClause::CatchAll]);
        let fallback = fb.const_int(TypeId::I64, 0);
        fb.jump(bb_ok);

        fb.switch_to_block(bb_ok);
        let (_, merged) = fb.phi(TypeId::I64, &[(bb0, r), (bb_uw, fallback)]);
        fb.ret(&[merged]);
        fb.finish();
    }
    verify_module(&mb2.finish()).expect("valid direct Phi [bb0: %r], [bb_uw: %fallback] must pass");
}

// ===========================================================================
// Defect #2: Unwind edges MUST target EH pads
// ===========================================================================

#[test]
fn defect2_invoke_and_seh_unwind_to_non_eh_pad_rejected() {
    // 1. Invoke unwinding to an ordinary block (no LandingPad / CatchSwitch / CleanupPad)
    let mut mb = ModuleBuilder::new(arm64_target());
    let callee = mb.declare_extern("may_throw", Signature::new(vec![], vec![], CallingConv::C));
    let f = mb.declare_function("invoke_bad_uw", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_bad_uw = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(callee, &[], TypeId::VOID, bb_ok, bb_bad_uw, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_bad_uw);
        fb.ret(&[]);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter().any(|e| e.kind == VerifyErrorKind::EhRule),
        "expected EhRule for Invoke unwinding to ordinary block, got: {errs:?}"
    );

    // 2. CleanupRet unwinding to an ordinary block (not CatchSwitch / CleanupPad)
    let mut mb2 = ModuleBuilder::new(win64_target());
    let thrower = mb2.declare_extern(
        "thrower",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let f2 = mb2.declare_function("cleanupret_bad_uw", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_clean = fb.create_block();
        let bb_bad_outer = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(thrower, &[], TypeId::VOID, bb_ok, bb_clean, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_clean);
        let (_, cpad) = fb.cleanup_pad(None, &[]);
        fb.cleanup_ret(cpad, Some(bb_bad_outer));

        fb.switch_to_block(bb_bad_outer);
        fb.ret(&[]);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2.iter().any(|e| e.kind == VerifyErrorKind::EhRule),
        "expected EhRule for CleanupRet unwinding to ordinary block, got: {errs2:?}"
    );

    // 3. CatchSwitch unwinding to an ordinary block (not CatchSwitch / CleanupPad)
    let mut mb3 = ModuleBuilder::new(win64_target());
    let thrower3 = mb3.declare_extern(
        "thrower",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let f3 = mb3.declare_function("catchswitch_bad_uw", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb3.build_function(f3);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_bad_uw = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(thrower3, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_cs);
        let (_, cs_tok) = fb.catch_switch(None, vec![bb_catch], Some(bb_bad_uw));

        fb.switch_to_block(bb_catch);
        let (_, cpad) = fb.catch_pad(cs_tok, &[]);
        fb.catch_ret(cpad, bb_ok);

        fb.switch_to_block(bb_bad_uw);
        fb.ret(&[]);
        fb.finish();
    }
    let errs3 = verify_module(&mb3.finish()).unwrap_err();
    assert!(
        errs3.iter().any(|e| e.kind == VerifyErrorKind::EhRule),
        "expected EhRule for CatchSwitch unwinding to ordinary block, got: {errs3:?}"
    );

    // 4. Positive control: nested CleanupPad unwinding via CleanupRet to outer CleanupPad passes
    let mut mb4 = ModuleBuilder::new(win64_target());
    let thrower4 = mb4.declare_extern(
        "thrower",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let f4 = mb4.declare_function("cleanupret_valid_outer", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb4.build_function(f4);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_outer = fb.create_block();
        let bb_outer_ok = fb.create_block();
        let bb_inner = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(thrower4, &[], TypeId::VOID, bb_ok, bb_outer, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_outer);
        let (_, outer_pad) = fb.cleanup_pad(None, &[]);
        fb.invoke(
            thrower4,
            &[],
            TypeId::VOID,
            bb_outer_ok,
            bb_inner,
            None,
            Some(outer_pad),
        );

        fb.switch_to_block(bb_outer_ok);
        fb.cleanup_ret(outer_pad, None);

        fb.switch_to_block(bb_inner);
        let (_, inner_pad) = fb.cleanup_pad(Some(outer_pad), &[]);
        fb.cleanup_ret(inner_pad, None);
        fb.finish();
    }
    verify_module(&mb4.finish()).expect("valid nested SEH cleanup funclets must pass");
}

// ===========================================================================
// Defect #3: InlineAsm InOut / InLateOut out_ty validation
// ===========================================================================

#[test]
fn defect3_inline_asm_inout_and_inlateout_invalid_out_ty_rejected() {
    for bad_ty in [TypeId::INVALID, TypeId::VOID, TypeId::TOKEN] {
        // InOut with bad out_ty
        let mut mb = ModuleBuilder::new(arm64_target());
        let f = mb.declare_function("bad_inout", vec![TypeId::I64], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: p,
                        out_ty: bad_ty,
                    }],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
        }
        let errs = verify_module(&mb.finish()).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::InvalidType),
            "expected InvalidType for InOut out_ty={bad_ty}, got: {errs:?}"
        );

        // InLateOut with bad out_ty
        let mut mb2 = ModuleBuilder::new(arm64_target());
        let f2 = mb2.declare_function(
            "bad_inlateout",
            vec![TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(f2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.param(0);
            fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands: vec![AsmOperandKind::InLateOut {
                        constraint: "reg".to_owned(),
                        in_value: p,
                        out_ty: bad_ty,
                    }],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
        }
        let errs2 = verify_module(&mb2.finish()).unwrap_err();
        assert!(
            errs2.iter().any(|e| e.kind == VerifyErrorKind::InvalidType),
            "expected InvalidType for InLateOut out_ty={bad_ty}, got: {errs2:?}"
        );
    }

    // Out / LateOut with TypeId::TOKEN must also be rejected
    let mut mb_tok = ModuleBuilder::new(arm64_target());
    let f_tok = mb_tok.declare_function("bad_out_token", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_tok.build_function(f_tok);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.inline_asm(
            AsmData {
                template: "nop".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty: TypeId::TOKEN,
                    },
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty: TypeId::TOKEN,
                    },
                ],
                clobbers: vec![],
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let errs_tok = verify_module(&mb_tok.finish()).unwrap_err();
    assert!(
        errs_tok
            .iter()
            .filter(|e| e.kind == VerifyErrorKind::InvalidType)
            .count()
            >= 2,
        "expected >=2 InvalidType errors for Out/LateOut TOKEN, got: {errs_tok:?}"
    );

    // Valid InOut / InLateOut passes cleanly
    let mut mb_ok = ModuleBuilder::new(arm64_target());
    let f_ok = mb_ok.declare_function(
        "good_inout",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_ok.build_function(f_ok);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "add {0}, {0}, #1".to_owned(),
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: p,
                        out_ty: TypeId::I64,
                    }],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }
    verify_module(&mb_ok.finish()).expect("valid InlineAsm InOut must pass");
}

// ===========================================================================
// Verifier polish
// ===========================================================================

#[test]
fn polish_tail_call_with_funclet_and_landingpad_token_rejected() {
    // 1. TailCall carrying funclet: Some(...) at root scope
    let mut mb = ModuleBuilder::new(win64_target());
    let callee = mb.declare_extern("callee", Signature::new(vec![], vec![], CallingConv::Win64));
    let f = mb.declare_function("tail_with_funclet", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let dummy_val = fb.const_int(TypeId::I64, 0);
        let tc = fb.tail_call(callee, &[], None);
        let aux_idx = fb.func().insts[tc.index()].aux as usize;
        fb.func_mut().aux_calls[aux_idx].funclet = Some(dummy_val);
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    assert!(
        errs.iter().any(|e| e.kind == VerifyErrorKind::EhRule),
        "expected EhRule for TailCall with funclet: Some(...), got: {errs:?}"
    );

    // 2. LandingPad producing TypeId::TOKEN
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let pers = mb2.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let thrower = mb2.declare_extern("thrower", Signature::new(vec![], vec![], CallingConv::C));
    let f2 = mb2.declare_function("lp_token", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_uw = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(thrower, &[], TypeId::VOID, bb_ok, bb_uw, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_uw);
        let (_, lp) = fb.landingpad(TypeId::TOKEN, pers, true, vec![EhClause::CatchAll]);
        fb.resume(lp);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2
            .iter()
            .any(|e| e.kind == VerifyErrorKind::TypeMismatch),
        "expected TypeMismatch for LandingPad producing TypeId::TOKEN, got: {errs2:?}"
    );

    // 3. TailCall inside an active SEH funclet (carrying the enclosing funclet token)
    let mut mb3 = ModuleBuilder::new(win64_target());
    let thrower3 = mb3.declare_extern(
        "thrower",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let f3 = mb3.declare_function("tail_in_funclet", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb3.build_function(f3);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_clean = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(thrower3, &[], TypeId::VOID, bb_ok, bb_clean, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_clean);
        let (_, cpad) = fb.cleanup_pad(None, &[]);
        let tc = fb.tail_call(thrower3, &[], None);
        let aux_idx = fb.func().insts[tc.index()].aux as usize;
        fb.func_mut().aux_calls[aux_idx].funclet = Some(cpad);
        fb.finish();
    }
    let errs3 = verify_module(&mb3.finish()).unwrap_err();
    assert!(
        errs3.iter().any(|e| e.kind == VerifyErrorKind::EhRule),
        "expected EhRule for TailCall inside active SEH funclet, got: {errs3:?}"
    );
}

#[test]
fn polish_const_ops_len_and_trailing_zero_bytes_enforced() {
    // 1. ConstInt / ConstFloat / ConstVec with non-zero ops_len
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function("bad_const_ops_len", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let _ci = fb.const_int(TypeId::I64, 1);
        let _cf = fb.const_f64(1.0);
        let _cv = fb.const_vec(TypeId::V128_I32, &[0u8; 16]);
        fb.ret(&[]);
        // Mutate ops_len on all 3 constant instructions
        fb.func_mut().insts[0].ops_len = 1;
        fb.func_mut().insts[1].ops_len = 1;
        fb.func_mut().insts[2].ops_len = 1;
        fb.finish();
    }
    let errs = verify_module(&mb.finish()).unwrap_err();
    let struct_errs = errs
        .iter()
        .filter(|e| e.kind == VerifyErrorKind::Structure && e.message.contains("ops_len"))
        .count();
    assert_eq!(struct_errs, 3, "expected 3 ops_len errors, got: {errs:?}");

    // 2. ConstData::Vec with non-zero unused trailing bytes
    let mut mb2 = ModuleBuilder::new(arm64_target());
    let f2 = mb2.declare_function(
        "dirty_const_vec",
        vec![],
        vec![TypeId::V128_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb2.build_function(f2);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let v = fb.const_vec(TypeId::V128_I32, &[0u8; 16]);
        if let ConstData::Vec { bytes, .. } = &mut fb.func_mut().aux_consts[0] {
            bytes[16] = 0xFF;
        }
        fb.ret(&[v]);
        fb.finish();
    }
    let errs2 = verify_module(&mb2.finish()).unwrap_err();
    assert!(
        errs2.iter().any(|e| e.kind == VerifyErrorKind::Structure),
        "expected Structure error for dirty ConstData::Vec trailing bytes, got: {errs2:?}"
    );

    // 3. ShuffleMask with non-zero unused trailing bytes
    let mut mb3 = ModuleBuilder::new(arm64_target());
    let f3 = mb3.declare_function(
        "dirty_shuffle",
        vec![],
        vec![TypeId::V128_I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb3.build_function(f3);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let vz = fb.const_zero(TypeId::V128_I32);
        let sh = fb.vec_shuffle(vz, vz, &[0, 1, 2, 3]);
        fb.func_mut().aux_shuffles[0].lanes[4] = 1;
        fb.ret(&[sh]);
        fb.finish();
    }
    let errs3 = verify_module(&mb3.finish()).unwrap_err();
    assert!(
        errs3.iter().any(|e| e.kind == VerifyErrorKind::Structure),
        "expected Structure error for dirty ShuffleMask trailing bytes, got: {errs3:?}"
    );
}

// ===========================================================================
// Defect #7: FunctionIndex overlap rejection & Spec §6.2 decoded ID range checks
// ===========================================================================

#[test]
fn defect7_codec_rejects_overlapping_and_duplicate_function_index_ranges() {
    // Build a valid 2-function module and encode it
    let mut mb = ModuleBuilder::new(arm64_target());
    let f0 = mb.declare_function("fn_a", vec![], vec![TypeId::I64], CallingConv::Rust);
    let f1 = mb.declare_function("fn_b", vec![], vec![TypeId::I64], CallingConv::Rust);
    for (fid, val) in [(f0, 11u128), (f1, 22u128)] {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let c = fb.const_int(TypeId::I64, val);
        fb.ret(&[c]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();

    let base_bytes = encode_module(&module);
    assert_eq!(decode_module(&base_bytes).unwrap(), module);

    let (fi_off, _fi_len) = find_wzir_section(&base_bytes, 5); // SEC_FUNC_INDEX = 5
    // Layout of SEC_FUNC_INDEX for 2 functions: [count=2 (1 byte), off0(8), len0(8), off1(8), len1(8)]
    assert_eq!(base_bytes[fi_off], 2);
    let off0 = u64::from_le_bytes(base_bytes[fi_off + 1..fi_off + 9].try_into().unwrap());
    let len0 = u64::from_le_bytes(base_bytes[fi_off + 9..fi_off + 17].try_into().unwrap());
    let len1 = u64::from_le_bytes(base_bytes[fi_off + 25..fi_off + 33].try_into().unwrap());

    // Case (a): Duplicate FunctionIndex entry (entry 1 points to identical [off0..off0+len0))
    let mut dup_bytes = base_bytes.clone();
    dup_bytes[fi_off + 17..fi_off + 25].copy_from_slice(&off0.to_le_bytes());
    dup_bytes[fi_off + 25..fi_off + 33].copy_from_slice(&len0.to_le_bytes());
    resign_wzir(&mut dup_bytes);
    let err_dup = decode_module(&dup_bytes).unwrap_err();
    assert!(
        matches!(err_dup, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for duplicate FunctionIndex range, got: {err_dup:?}"
    );

    // Case (b): Partially overlapping FunctionIndex entry (entry 1 starts inside entry 0)
    let mut overlap_bytes = base_bytes.clone();
    let bad_off1 = off0 + 1;
    let bad_len1 = len1.min(len0);
    overlap_bytes[fi_off + 17..fi_off + 25].copy_from_slice(&bad_off1.to_le_bytes());
    overlap_bytes[fi_off + 25..fi_off + 33].copy_from_slice(&bad_len1.to_le_bytes());
    resign_wzir(&mut overlap_bytes);
    let err_overlap = decode_module(&overlap_bytes).unwrap_err();
    assert!(
        matches!(err_overlap, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for overlapping FunctionIndex range, got: {err_overlap:?}"
    );

    // Case (c): Zero-length FunctionIndex entry
    let mut zero_bytes = base_bytes;
    zero_bytes[fi_off + 25..fi_off + 33].copy_from_slice(&0u64.to_le_bytes());
    resign_wzir(&mut zero_bytes);
    let err_zero = decode_module(&zero_bytes).unwrap_err();
    assert!(
        matches!(err_zero, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for zero-length FunctionIndex entry, got: {err_zero:?}"
    );
}

#[test]
fn defect7_codec_rejects_out_of_bounds_ids_on_decode() {
    // 1. OOB BlockId(999_999) in Jump terminator
    let mut mb_blk = ModuleBuilder::new(arm64_target());
    let f = mb_blk.declare_function("oob_block", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_blk.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.jump(BlockId::new(999_999));
        fb.finish();
    }
    let bytes_blk = encode_module(&mb_blk.finish());
    let err_blk = decode_module(&bytes_blk).unwrap_err();
    assert!(
        matches!(err_blk, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB BlockId(999_999), got: {err_blk:?}"
    );

    // 2. OOB ValueId(999_999) in Return operand
    let mut mb_val = ModuleBuilder::new(arm64_target());
    let f = mb_val.declare_function("oob_val", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb_val.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.ret(&[ValueId::new(999_999)]);
        fb.finish();
    }
    let bytes_val = encode_module(&mb_val.finish());
    let err_val = decode_module(&bytes_val).unwrap_err();
    assert!(
        matches!(err_val, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB ValueId(999_999), got: {err_val:?}"
    );

    // 3. OOB SlotId(999_999) in AddrOfSlot
    let mut mb_slot = ModuleBuilder::new(arm64_target());
    let f = mb_slot.declare_function("oob_slot", vec![], vec![TypeId::PTR], CallingConv::Rust);
    {
        let mut fb = mb_slot.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_slot(SlotId::new(999_999));
        fb.ret(&[p]);
        fb.finish();
    }
    let bytes_slot = encode_module(&mb_slot.finish());
    let err_slot = decode_module(&bytes_slot).unwrap_err();
    assert!(
        matches!(err_slot, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB SlotId(999_999), got: {err_slot:?}"
    );

    // 4. OOB FuncId(999_999) in direct Call
    let mut mb_func = ModuleBuilder::new(arm64_target());
    let f = mb_func.declare_function("oob_func", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_func.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.call(FuncId::new(999_999), &[], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }
    let bytes_func = encode_module(&mb_func.finish());
    let err_func = decode_module(&bytes_func).unwrap_err();
    assert!(
        matches!(err_func, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB FuncId(999_999), got: {err_func:?}"
    );

    // 5. OOB DataId(999_999) in AddrOfGlobal
    let mut mb_data = ModuleBuilder::new(arm64_target());
    let f = mb_data.declare_function("oob_data", vec![], vec![TypeId::PTR], CallingConv::Rust);
    {
        let mut fb = mb_data.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_data(DataId::new(999_999));
        fb.ret(&[p]);
        fb.finish();
    }
    let bytes_data = encode_module(&mb_data.finish());
    let err_data = decode_module(&bytes_data).unwrap_err();
    assert!(
        matches!(err_data, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB DataId(999_999), got: {err_data:?}"
    );

    // 6. OOB RegionId(999_999) on Block::region
    let mut mb_reg = ModuleBuilder::new(arm64_target());
    let f = mb_reg.declare_function("oob_region", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_reg.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.set_block_region(bb0, RegionId::new(999_999));
        fb.ret(&[]);
        fb.finish();
    }
    let bytes_reg = encode_module(&mb_reg.finish());
    let err_reg = decode_module(&bytes_reg).unwrap_err();
    assert!(
        matches!(err_reg, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB RegionId(999_999), got: {err_reg:?}"
    );

    // 7. OOB InstId(999_999) in Block::first_inst
    let mut mb_inst = ModuleBuilder::new(arm64_target());
    let f = mb_inst.declare_function("oob_inst", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_inst.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.ret(&[]);
        fb.func_mut().blocks[0].first_inst = InstId::new(999_999);
        fb.finish();
    }
    let bytes_inst = encode_module(&mb_inst.finish());
    let err_inst = decode_module(&bytes_inst).unwrap_err();
    assert!(
        matches!(err_inst, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB InstId(999_999), got: {err_inst:?}"
    );

    // 8. OOB aux_calls index on Call instruction
    let mut mb_aux = ModuleBuilder::new(arm64_target());
    let ext = mb_aux.declare_extern("ext", Signature::new(vec![], vec![], CallingConv::C));
    let f = mb_aux.declare_function("oob_aux", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_aux.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.call(ext, &[], TypeId::VOID, None, None);
        fb.func_mut().insts[0].aux = 999;
        fb.ret(&[]);
        fb.finish();
    }
    let bytes_aux = encode_module(&mb_aux.finish());
    let err_aux = decode_module(&bytes_aux).unwrap_err();
    assert!(
        matches!(err_aux, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB aux_calls index, got: {err_aux:?}"
    );

    // 9. OOB BlockId(999_999) inside SwitchData::cases
    let mut mb_sw = ModuleBuilder::new(arm64_target());
    let f = mb_sw.declare_function(
        "oob_switch_case",
        vec![TypeId::I32],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_sw.build_function(f);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        fb.switch(p, bb1, vec![(1, BlockId::new(999_999))]);
        fb.switch_to_block(bb1);
        fb.ret(&[]);
        fb.finish();
    }
    let bytes_sw = encode_module(&mb_sw.finish());
    let err_sw = decode_module(&bytes_sw).unwrap_err();
    assert!(
        matches!(err_sw, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB BlockId inside SwitchData, got: {err_sw:?}"
    );

    // 10. OOB ValueId(999_999) inside InlineAsm operand
    let mut mb_asm = ModuleBuilder::new(arm64_target());
    let f = mb_asm.declare_function("oob_asm_val", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_asm.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.inline_asm(
            AsmData {
                template: "nop".to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: ValueId::new(999_999),
                }],
                clobbers: vec![],
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let bytes_asm = encode_module(&mb_asm.finish());
    let err_asm = decode_module(&bytes_asm).unwrap_err();
    assert!(
        matches!(err_asm, CodecError::InvalidRecord(_)),
        "expected InvalidRecord for OOB ValueId inside InlineAsm, got: {err_asm:?}"
    );
}

// ===========================================================================
// Multi-output InlineAsm via TypeId::TOKEN + ExtractResult
// ===========================================================================

#[test]
fn multi_output_inline_asm_token_verify_print_parse_and_codec_roundtrip() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let f = mb.declare_function(
        "asm_four_outputs_token",
        vec![TypeId::I64, TypeId::V128_I32],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p0 = fb.param(0);
        let pv = fb.param(1);

        // 4-output InlineAsm returning TypeId::TOKEN (Out, LateOut, InOut, InLateOut)
        let tok4 = fb
            .inline_asm(
                AsmData {
                    template: "/* {0} {1} {2} {3} */".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::InOut {
                            constraint: "reg".to_owned(),
                            in_value: p0,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::InLateOut {
                            constraint: "vreg".to_owned(),
                            in_value: pv,
                            out_ty: TypeId::V128_I32,
                        },
                    ],
                    clobbers: vec!["cc".to_owned()],
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .expect("4-output inline asm must return token");

        let o0 = fb.extract_result(tok4, 0);
        let o1 = fb.extract_result(tok4, 1);
        let o2 = fb.extract_result(tok4, 2);
        let _o3 = fb.extract_result(tok4, 3);
        let o1_64 = fb.cast(Opcode::ZExt, o1, TypeId::I64);
        let sum01 = fb.add(o0, o1_64);
        let sum012 = fb.add(sum01, o2);

        // 2-output InlineAsm explicitly using TypeId::TOKEN as well
        let tok2 = fb
            .inline_asm(
                AsmData {
                    template: "/* {0} {1} */".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::TOKEN,
            )
            .expect("2-output token inline asm");
        let a = fb.extract_result(tok2, 0);
        let b = fb.extract_result(tok2, 1);
        let ab = fb.add(a, b);
        let total = fb.add(sum012, ab);
        fb.ret(&[total]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("valid TOKEN multi-output InlineAsm must verify");

    // Print -> Parse -> Verify round-trip
    let text = print_module(&module);
    assert!(
        text.contains(": token = inline_asm") && text.contains("extract_result "),
        "printed IR should contain token inline_asm and extract_result:\n{text}"
    );
    let reparsed = parse_module(&text).expect("reparse printed multi-output InlineAsm");
    verify_module(&reparsed).expect("reparsed module must verify");

    // WZIR binary encode -> decode -> verify round-trip
    let encoded = encode_module(&module);
    let decoded = decode_module(&encoded).expect("decode WZIR multi-output InlineAsm");
    verify_module(&decoded).expect("decoded module must verify");
}

#[test]
fn multi_output_inline_asm_token_negative_verifier_checks() {
    // 1. TOKEN result on InlineAsm with 0 or 1 output must be rejected.
    for out_count in [0usize, 1usize] {
        let mut mb = ModuleBuilder::new(arm64_target());
        let f = mb.declare_function("bad_tok_asm", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let operands = if out_count == 1 {
                vec![AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                }]
            } else {
                vec![]
            };
            let _ = fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands,
                    clobbers: vec![],
                    options: AsmOptions::default(),
                },
                TypeId::TOKEN,
            );
            fb.ret(&[]);
            fb.finish();
        }
        let errs = verify_module(&mb.finish()).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::InvalidType),
            "expected InvalidType for TOKEN InlineAsm with {out_count} outputs, got: {errs:?}"
        );
    }

    // 2. ExtractResult on a CleanupPad TOKEN (not InlineAsm) must be rejected as TypeMismatch.
    {
        let mut mb = ModuleBuilder::new(win64_target());
        let pers = mb.declare_extern(
            "__CxxFrameHandler3",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
        );
        let callee = mb.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Win64),
        );
        let mut meta = FunctionMeta::new(win64_target().features);
        meta.personality = Some(pers);
        let f = mb.declare_function_with_meta(
            "bad_extract_cleanuppad",
            Signature::new(vec![], vec![], CallingConv::Win64),
            meta,
        );
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_pad = fb.create_block();
            fb.switch_to_block(bb0);
            fb.invoke(callee, &[], TypeId::VOID, bb_ok, bb_pad, None, None);
            fb.switch_to_block(bb_ok);
            fb.ret(&[]);
            fb.switch_to_block(bb_pad);
            let (_, pad_tok) = fb.cleanup_pad(None, &[]);
            // Manually emit ExtractResult(pad_tok, 0) producing i64.
            let func = fb.func_mut();
            let inst_id = InstId::from_usize(func.insts.len());
            let bad_res = func.alloc_value(inst_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[pad_tok.raw()]);
            func.append_inst(
                bb_pad,
                Inst {
                    op: Opcode::ExtractResult,
                    flags: InstFlags::NONE,
                    result: bad_res,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            fb.cleanup_ret(pad_tok, None);
            fb.finish();
        }
        let errs = verify_module(&mb.finish()).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::TypeMismatch),
            "expected TypeMismatch for ExtractResult on CleanupPad token, got: {errs:?}"
        );
    }

    // 3. ExtractResult on InlineAsm TOKEN with OOB index must be rejected as OutOfBounds.
    {
        let mut mb = ModuleBuilder::new(arm64_target());
        let f = mb.declare_function("bad_extract_oob", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "nop".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                        options: AsmOptions::default(),
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let func = fb.func_mut();
            let inst_id = InstId::from_usize(func.insts.len());
            let bad_res = func.alloc_value(inst_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[tok.raw()]);
            func.append_inst(
                bb0,
                Inst {
                    op: Opcode::ExtractResult,
                    flags: InstFlags::NONE,
                    result: bad_res,
                    ops_start,
                    ops_len,
                    aux: 3, // out of range (valid: 0..3)
                },
            );
            fb.ret(&[]);
            fb.finish();
        }
        let errs = verify_module(&mb.finish()).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds),
            "expected OutOfBounds for ExtractResult index 3 on 3-output InlineAsm, got: {errs:?}"
        );
    }

    // 4. ExtractResult on InlineAsm TOKEN with mismatched result type must be rejected as TypeMismatch.
    {
        let mut mb = ModuleBuilder::new(arm64_target());
        let f = mb.declare_function("bad_extract_ty", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "nop".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "reg".to_owned(),
                                ty: TypeId::I64,
                            },
                        ],
                        clobbers: vec![],
                        options: AsmOptions::default(),
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let func = fb.func_mut();
            let inst_id = InstId::from_usize(func.insts.len());
            // Output 1 has type i32, request i64 -> TypeMismatch.
            let bad_res = func.alloc_value(inst_id.raw(), TypeId::I64, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&[tok.raw()]);
            func.append_inst(
                bb0,
                Inst {
                    op: Opcode::ExtractResult,
                    flags: InstFlags::NONE,
                    result: bad_res,
                    ops_start,
                    ops_len,
                    aux: 1,
                },
            );
            fb.ret(&[]);
            fb.finish();
        }
        let errs = verify_module(&mb.finish()).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::TypeMismatch),
            "expected TypeMismatch for ExtractResult wrong type on InlineAsm token, got: {errs:?}"
        );
    }
}
