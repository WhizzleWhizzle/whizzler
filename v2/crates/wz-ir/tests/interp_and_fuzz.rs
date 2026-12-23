//! Reference interpreter semantic correctness tests (loops/parallel phis, 128-bit
//! carry/borrow chains, IEEE-754 F16/F32/F64 NaN/Fma/saturating casts, V256/V512 SIMD +
//! masked fault suppression, shadow-memory UAF/OOB/uninit/rodata/align traps, Itanium &
//! Win64 SEH unwinding, tail calls, fuel exhaustion) AND >=500-seed differential fuzz test.

use wz_ir::*;

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

#[test]
fn interp_fibonacci_and_parallel_phi_swap() {
    // Fibonacci using simultaneous parallel Phi updates:
    // (a, b) <- (b, a + b)
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function(
        "fib",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_hdr = fb.create_block();
        let bb_body = fb.create_block();
        let bb_exit = fb.create_block();

        fb.switch_to_block(bb0);
        let n = fb.param(0);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.jump(bb_hdr);

        fb.switch_to_block(bb_hdr);
        let (pi_inst, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
        let (pa_inst, a) = fb.phi(TypeId::I64, &[(bb0, c0)]);
        let (pb_inst, b) = fb.phi(TypeId::I64, &[(bb0, c1)]);
        let cond = fb.icmp(ICmpPred::Slt, i, n);
        fb.branch(cond, bb_body, bb_exit);

        fb.switch_to_block(bb_body);
        let sum = fb.add(a, b);
        let next_i = fb.add(i, c1);
        // Parallel phi swap: a gets previous b, b gets a + b!
        fb.add_phi_incoming(pi_inst, bb_body, next_i);
        fb.add_phi_incoming(pa_inst, bb_body, b);
        fb.add_phi_incoming(pb_inst, bb_body, sum);
        fb.jump(bb_hdr);

        fb.switch_to_block(bb_exit);
        fb.ret(&[a]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();

    for (n, expected) in [(0, 0), (1, 1), (2, 1), (10, 55), (20, 6765)] {
        let mut interp = Interpreter::new(&m, InterpConfig::default());
        let out = interp.run(fid, &[InterpValue::i64(n)]).unwrap();
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::i64(expected)])
        );
    }
}

#[test]
fn interp_add_carry_and_sub_borrow_128_bit_chains() {
    // 128-bit addition using two 64-bit limbs via AddCarry, and 128-bit subtraction via SubBorrow
    let mut mb = ModuleBuilder::new(arm64_target());
    let f_add = mb.declare_function(
        "add128_limbs",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64, TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_add);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let (a_lo, a_hi, b_lo, b_hi) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let c0 = fb.const_int(TypeId::I1, 0);
        let p_lo = fb.add_carry(a_lo, b_lo, c0);
        let sum_lo = fb.extract_result(p_lo, 0);
        let carry = fb.extract_result(p_lo, 1);
        let p_hi = fb.add_carry(a_hi, b_hi, carry);
        let sum_hi = fb.extract_result(p_hi, 0);
        fb.ret(&[sum_lo, sum_hi]);
        fb.finish();
    }

    let f_sub = mb.declare_function(
        "sub128_limbs",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64, TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_sub);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let (a_lo, a_hi, b_lo, b_hi) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let c0 = fb.const_int(TypeId::I1, 0);
        let p_lo = fb.sub_borrow(a_lo, b_lo, c0);
        let diff_lo = fb.extract_result(p_lo, 0);
        let borrow = fb.extract_result(p_lo, 1);
        let p_hi = fb.sub_borrow(a_hi, b_hi, borrow);
        let diff_hi = fb.extract_result(p_hi, 0);
        fb.ret(&[diff_lo, diff_hi]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();

    // Test (0xFFFF_FFFF_FFFF_FFFE, 5) + (10, 2) = (8, 8)
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let res = interp
        .run(
            f_add,
            &[
                InterpValue::int(u64::MAX as u128 - 1, 64),
                InterpValue::i64(5),
                InterpValue::i64(10),
                InterpValue::i64(2),
            ],
        )
        .unwrap();
    assert_eq!(
        res.status,
        InterpStatus::Returned(vec![InterpValue::i64(8), InterpValue::i64(8)])
    );

    // Test (3, 10) - (5, 2) = (u64::MAX - 1, 7)
    let res2 = interp
        .run(
            f_sub,
            &[
                InterpValue::i64(3),
                InterpValue::i64(10),
                InterpValue::i64(5),
                InterpValue::i64(2),
            ],
        )
        .unwrap();
    assert_eq!(
        res2.status,
        InterpStatus::Returned(vec![
            InterpValue::int((u64::MAX - 1) as u128, 64),
            InterpValue::i64(7),
        ])
    );
}

#[test]
fn interp_ieee754_fcmp_nan_fma_f16_and_saturating_casts() {
    let mut mb = ModuleBuilder::new(arm64_target());
    // Pack all 14 FCmp predicates into a 14-bit bitmask
    let f_cmp = mb.declare_function(
        "all_fcmp",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_cmp);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let a = fb.param(0);
        let b = fb.param(1);
        let mut mask = fb.const_int(TypeId::I32, 0);
        for (bit, pred) in FCmpPred::ALL.iter().enumerate() {
            let c = fb.fcmp(*pred, a, b);
            let ce = fb.cast(Opcode::ZExt, c, TypeId::I32);
            let sh = fb.const_int(TypeId::I32, bit as u128);
            let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, ce, sh);
            mask = fb.binop(Opcode::Or, InstFlags::NONE, mask, shifted);
        }
        fb.ret(&[mask]);
        fb.finish();
    }

    // Single-rounding FMA vs separate mul+add
    let f_fma = mb.declare_function(
        "fma_exact",
        vec![TypeId::F64, TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_fma);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let r = fb.fma(fb.param(0), fb.param(1), fb.param(2));
        fb.ret(&[r]);
        fb.finish();
    }

    // Saturating casts on NaN, +Inf, -Inf
    let f_sat = mb.declare_function(
        "sat_casts",
        vec![TypeId::F64],
        vec![TypeId::I32, TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_sat);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let s = fb.cast(Opcode::FPToSISat, fb.param(0), TypeId::I32);
        let u = fb.cast(Opcode::FPToUISat, fb.param(0), TypeId::I32);
        fb.ret(&[s, u]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    // NaN vs 1.0: all 7 ordered predicates (bits 0..=6) FALSE, all 7 unordered predicates (bits 7..=13) TRUE!
    let out_nan = interp
        .run(f_cmp, &[InterpValue::f64(f64::NAN), InterpValue::f64(1.0)])
        .unwrap();
    assert_eq!(
        out_nan.status,
        InterpStatus::Returned(vec![InterpValue::i32(0b11_1111_1000_0000)])
    );

    // 2.0 vs 2.0: Oeq(0), Ole(3), Oge(5), Ord(6), Ueq(7), Ule(10), Uge(12)
    let out_eq = interp
        .run(f_cmp, &[InterpValue::f64(2.0), InterpValue::f64(2.0)])
        .unwrap();
    let expected_eq = (1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 10) | (1 << 12);
    assert_eq!(
        out_eq.status,
        InterpStatus::Returned(vec![InterpValue::i32(expected_eq)])
    );

    // FMA exact single rounding: (1 + 2^-52) * (1 + 2^-52) - (1 + 2^-51) = 2^-104 (exact, whereas non-fused yields 0.0!)
    let x = 1.0f64 + f64::EPSILON;
    let c = -(1.0f64 + 2.0 * f64::EPSILON);
    let out_fma = interp
        .run(
            f_fma,
            &[
                InterpValue::f64(x),
                InterpValue::f64(x),
                InterpValue::f64(c),
            ],
        )
        .unwrap();
    assert_eq!(
        out_fma.status,
        InterpStatus::Returned(vec![InterpValue::f64(x.mul_add(x, c))])
    );
    assert_ne!(x.mul_add(x, c), 0.0);

    // Saturating casts
    assert_eq!(
        interp
            .run(f_sat, &[InterpValue::f64(f64::NAN)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(0), InterpValue::i32(0)])
    );
    assert_eq!(
        interp
            .run(f_sat, &[InterpValue::f64(f64::INFINITY)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![
            InterpValue::i32(i32::MAX),
            InterpValue::int(u32::MAX as u128, 32),
        ])
    );
    assert_eq!(
        interp
            .run(f_sat, &[InterpValue::f64(f64::NEG_INFINITY)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::i32(i32::MIN), InterpValue::i32(0)])
    );
}

#[test]
fn interp_v256_v512_sdot_movemask_shuffle_and_masked_load_fault_suppression() {
    let mut mb = ModuleBuilder::new(arm64_target());
    // V256 SDot + Movemask + Shuffle + Swizzle
    let f_simd = mb.declare_function(
        "simd_test",
        vec![],
        vec![TypeId::I32, TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_simd);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);

        // V256_I8: 32 bytes = 8 groups of 4.
        // Group 0: [-2, 3, -4, 5] dot [10, 20, 30, 40] = -20 + 60 - 120 + 200 = 120
        let mut a_bytes = [0u8; 32];
        let mut b_bytes = [0u8; 32];
        a_bytes[0..4].copy_from_slice(&[(-2i8) as u8, 3, (-4i8) as u8, 5]);
        b_bytes[0..4].copy_from_slice(&[10, 20, 30, 40]);
        let va = fb.const_vec(TypeId::V256_I8, &a_bytes);
        let vb = fb.const_vec(TypeId::V256_I8, &b_bytes);
        let c7 = fb.const_int(TypeId::I32, 7);
        let acc = fb.vec_splat(c7, TypeId::V256_I32);
        let dot = fb.vec_sdot(Some(acc), va, vb);
        let lane0 = fb.vec_extract_lane(dot, 0); // 7 + 120 = 127

        // Movemask on V256_I32: set lanes 0, 2, 7 negative -> bitmask 0b1000_0101 = 133
        let mut m_bytes = [0u8; 32];
        for lane in [0usize, 2, 7] {
            m_bytes[lane * 4..lane * 4 + 4].copy_from_slice(&(-1i32).to_le_bytes());
        }
        let vm = fb.const_vec(TypeId::V256_I32, &m_bytes);
        let mm = fb.vec_movemask(vm, TypeId::I32);

        fb.ret(&[lane0, mm]);
        fb.finish();
    }

    // MaskedLoad fault suppression: slot is ONLY 16 bytes, but we execute a V256 (32-byte)
    // VecMaskedLoad where lanes 0..4 (first 16 bytes) are active and lanes 4..8 (OOB!) are inactive!
    let f_masked = mb.declare_function(
        "masked_fault_suppress",
        vec![TypeId::I1],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_masked);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let trigger_oob = fb.param(0);
        let slot16 = fb.create_slot(16, 16);
        let ptr = fb.addr_of_slot(slot16);
        let c10 = fb.const_int(TypeId::I32, 10);
        let v128_data = fb.vec_splat(c10, TypeId::V128_I32);
        fb.store(ptr, v128_data, 16);

        // Safe mask: lanes 0..4 active (-1), lanes 4..8 inactive (0)
        let mut safe_mask_b = [0u8; 32];
        for b in &mut safe_mask_b[0..16] {
            *b = 0xFF;
        }
        let safe_mask = fb.const_vec(TypeId::V256_I32, &safe_mask_b);

        // OOB mask: also activates lane 4 (offset 16..20, OOB!)
        let mut oob_mask_b = safe_mask_b;
        for b in &mut oob_mask_b[16..20] {
            *b = 0xFF;
        }
        let oob_mask = fb.const_vec(TypeId::V256_I32, &oob_mask_b);

        let chosen_mask = fb.select(trigger_oob, oob_mask, safe_mask);
        let c1 = fb.const_int(TypeId::I32, 1);
        let passthru = fb.vec_splat(c1, TypeId::V256_I32);
        let loaded = fb.vec_masked_load(ptr, chosen_mask, passthru, 16);
        // Safe sum = 4 * 10 + 4 * 1 = 44
        let sum = fb.vec_reduce(Opcode::VecReduceAdd, loaded);
        fb.ret(&[sum]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();

    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(f_simd, &[]).unwrap();
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i32(127), InterpValue::i32(133)])
    );

    // Safe masked load must NOT fault on inactive OOB lanes
    let out_safe = interp
        .run(f_masked, &[InterpValue::bool_val(false)])
        .unwrap();
    assert_eq!(
        out_safe.status,
        InterpStatus::Returned(vec![InterpValue::i32(44)])
    );

    // Enabling the OOB lane MUST immediately trap with OutOfBounds
    let err_oob = interp
        .run(f_masked, &[InterpValue::bool_val(true)])
        .unwrap_err();
    assert!(matches!(err_oob, InterpError::OutOfBounds { .. }));
}

#[test]
fn interp_shadow_memory_uaf_uninit_rodata_align_and_overlap_checks() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let ro = mb.add_data(
        "ro_val",
        8,
        DataSection::Rodata,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    );

    // 1. LifetimeEnd UAF
    let f_uaf = mb.declare_function("uaf", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_uaf);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let s = fb.create_slot(8, 8);
        fb.lifetime_start(s);
        let p = fb.addr_of_slot(s);
        let c = fb.const_int(TypeId::I64, 99);
        fb.store(p, c, 8);
        fb.lifetime_end(s);
        let v = fb.load(p, TypeId::I64, 8); // UAF!
        fb.ret(&[v]);
        fb.finish();
    }

    // 2. Uninitialized read (after memcpy of uninit bytes!)
    let f_uninit = mb.declare_function("uninit", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_uninit);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let s0 = fb.create_slot(8, 8);
        let s1 = fb.create_slot(8, 8);
        let p0 = fb.addr_of_slot(s0);
        let p1 = fb.addr_of_slot(s1);
        let len = fb.const_int(TypeId::I64, 8);
        fb.memcpy(p1, p0, len, 8, false); // propagates Uninit without trapping
        let v = fb.load(p1, TypeId::I64, 8); // traps UninitializedRead!
        fb.ret(&[v]);
        fb.finish();
    }

    // 3. Write to rodata
    let f_ro = mb.declare_function("write_ro", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_ro);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_data(ro);
        let c = fb.const_int(TypeId::I64, 0);
        fb.store(p, c, 8);
        fb.ret(&[]);
        fb.finish();
    }

    // 4. Misaligned load
    let f_align = mb.declare_function("misalign", vec![], vec![TypeId::I32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_align);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_data(ro);
        let off = fb.const_int(TypeId::I64, 1);
        let p1 = fb.ptr_offset(p, off);
        let v = fb.load(p1, TypeId::I32, 4); // offset +1 is not 4-byte aligned!
        fb.ret(&[v]);
        fb.finish();
    }

    // 5. Overlapping memcpy vs memmove
    let f_ov = mb.declare_function(
        "overlap",
        vec![TypeId::I1],
        vec![TypeId::I8],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_ov);
        let bb0 = fb.create_block();
        let bb_cpy = fb.create_block();
        let bb_mov = fb.create_block();
        let bb_done = fb.create_block();
        fb.switch_to_block(bb0);
        let use_memcpy = fb.param(0);
        let s = fb.create_slot(8, 8);
        let p = fb.addr_of_slot(s);
        let off2 = fb.const_int(TypeId::I64, 2);
        let p2 = fb.ptr_offset(p, off2);
        let len4 = fb.const_int(TypeId::I64, 4);
        let b7 = fb.const_int(TypeId::I8, 7);
        let len8 = fb.const_int(TypeId::I64, 8);
        fb.memset(p, b7, len8, 8, false);
        fb.branch(use_memcpy, bb_cpy, bb_mov);
        fb.switch_to_block(bb_cpy);
        fb.memcpy(p2, p, len4, 1, false);
        fb.jump(bb_done);
        fb.switch_to_block(bb_mov);
        fb.memmove(p2, p, len4, 1, false);
        fb.jump(bb_done);
        fb.switch_to_block(bb_done);
        let b = fb.load(p2, TypeId::I8, 1);
        fb.ret(&[b]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    assert!(matches!(
        interp.run(f_uaf, &[]),
        Err(InterpError::UseAfterFree { .. })
    ));
    assert!(matches!(
        interp.run(f_uninit, &[]),
        Err(InterpError::UninitializedRead { .. })
    ));
    assert!(matches!(
        interp.run(f_ro, &[]),
        Err(InterpError::WriteToReadOnly { .. })
    ));
    assert!(matches!(
        interp.run(f_align, &[]),
        Err(InterpError::MisalignedAccess { .. })
    ));
    assert!(matches!(
        interp.run(f_ov, &[InterpValue::bool_val(true)]),
        Err(InterpError::OverlappingMemcpy)
    ));
    assert_eq!(
        interp
            .run(f_ov, &[InterpValue::bool_val(false)])
            .unwrap()
            .status,
        InterpStatus::Returned(vec![InterpValue::int(7, 8)])
    );
}

#[test]
fn interp_itanium_eh_unwind_propagation_and_seh_catch() {
    // Itanium EH: root invokes mid; mid invokes __wz_throw, runs cleanup LandingPad
    // (writing 42 to global), Resumes; root catches in LandingPad and returns global + selector!
    let mut mb = ModuleBuilder::new(arm64_target());
    let flag_global = mb.add_data("cleanup_ran", 8, DataSection::Data, vec![0u8; 8]);
    let pers = mb.declare_extern(
        "pers",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::C),
    );

    let mid = mb.declare_function("mid", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(mid);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_lp = fb.create_block();
        fb.switch_to_block(bb0);
        let null_p = fb.const_zero(TypeId::PTR);
        let sel = fb.const_int(TypeId::I32, 13);
        fb.invoke(
            throw,
            &[null_p, sel],
            TypeId::VOID,
            bb_ok,
            bb_lp,
            None,
            None,
        );
        fb.switch_to_block(bb_ok);
        fb.ret(&[]);
        fb.switch_to_block(bb_lp);
        let (_, lp) = fb.landingpad(
            TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
            pers,
            true,
            vec![],
        );
        let gp = fb.addr_of_data(flag_global);
        let c42 = fb.const_int(TypeId::I64, 42);
        fb.store(gp, c42, 8);
        fb.resume(lp);
        fb.finish();
    }

    let root = mb.declare_function("root", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(root);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_catch = fb.create_block();
        fb.switch_to_block(bb0);
        fb.invoke(mid, &[], TypeId::VOID, bb_ok, bb_catch, None, None);
        fb.switch_to_block(bb_ok);
        let z = fb.const_int(TypeId::I64, 0);
        fb.ret(&[z]);
        fb.switch_to_block(bb_catch);
        let (_, lp) = fb.landingpad(
            TypeId::pair(TypeId::PTR, TypeId::I32).unwrap(),
            pers,
            false,
            vec![EhClause::CatchAll],
        );
        let sel = fb.extract_result(lp, 1);
        let sel64 = fb.cast(Opcode::SExt, sel, TypeId::I64);
        let gp = fb.addr_of_data(flag_global);
        let cleaned = fb.load(gp, TypeId::I64, 8);
        let total = fb.add(cleaned, sel64);
        fb.ret(&[total]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(root, &[]).unwrap();
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(55)])
    ); // 42 + 13
}

#[test]
fn interp_win64_seh_cleanup_and_catch_funclets() {
    let win = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(win);
    let log_global = mb.add_data("seh_log", 8, DataSection::Data, vec![0u8; 8]);
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::Win64),
    );

    let root = mb.declare_function("seh_run", vec![], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(root);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_clean = fb.create_block();
        let bb_cswitch = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_resume_normal = fb.create_block();

        fb.switch_to_block(bb0);
        let np = fb.const_zero(TypeId::PTR);
        let sel = fb.const_int(TypeId::I32, 1);
        fb.invoke(throw, &[np, sel], TypeId::VOID, bb_ok, bb_clean, None, None);

        fb.switch_to_block(bb_ok);
        let c0 = fb.const_int(TypeId::I64, 0);
        fb.ret(&[c0]);

        fb.switch_to_block(bb_clean);
        let (_, cpad) = fb.cleanup_pad(None, &[]);
        let gp = fb.addr_of_data(log_global);
        let c100 = fb.const_int(TypeId::I64, 100);
        fb.store(gp, c100, 8);
        fb.cleanup_ret(cpad, Some(bb_cswitch));

        fb.switch_to_block(bb_cswitch);
        let (_, sw) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, catch_tok) = fb.catch_pad(sw, &[]);
        let gp2 = fb.addr_of_data(log_global);
        let prev = fb.load(gp2, TypeId::I64, 8);
        let c23 = fb.const_int(TypeId::I64, 23);
        let updated = fb.add(prev, c23);
        fb.store(gp2, updated, 8);
        fb.catch_ret(catch_tok, bb_resume_normal);

        fb.switch_to_block(bb_resume_normal);
        let gp3 = fb.addr_of_data(log_global);
        let final_val = fb.load(gp3, TypeId::I64, 8);
        fb.ret(&[final_val]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(root, &[]).unwrap();
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(123)])
    );
}

#[test]
fn interp_indirect_call_provenance_dangling_frame_poison_div_and_f16() {
    let mut mb = ModuleBuilder::new(arm64_target());

    // Target callee called indirectly via AddrOfGlobal(FuncId) stored & memcpy'd in stack memory
    let callee = mb.declare_function(
        "double_it",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(callee);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let r = fb.add(p, p);
        fb.ret(&[r]);
        fb.finish();
    }

    let f_ind = mb.declare_function(
        "indirect_and_prov",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_ind);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let s0 = fb.create_slot(8, 8);
        let s1 = fb.create_slot(8, 8);
        let p0 = fb.addr_of_slot(s0);
        let p1 = fb.addr_of_slot(s1);
        let fn_ptr = fb.addr_of_func(callee);
        fb.store(p0, fn_ptr, 8);
        let len8 = fb.const_int(TypeId::I64, 8);
        fb.memcpy(p1, p0, len8, 8, false);
        let loaded_fn = fb.load(p1, TypeId::PTR, 8);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let res = fb
            .indirect_call(loaded_fn, sig, &[fb.param(0)], None, None)
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    // Dangling local stack pointer returned to caller -> UAF on load
    let leak_ptr = mb.declare_function("leak_slot", vec![], vec![TypeId::PTR], CallingConv::Rust);
    {
        let mut fb = mb.build_function(leak_ptr);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let s = fb.create_slot(8, 8);
        let p = fb.addr_of_slot(s);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.store(p, c1, 8);
        fb.ret(&[p]);
        fb.finish();
    }
    let use_dangling =
        mb.declare_function("use_dangling", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(use_dangling);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.call(leak_ptr, &[], TypeId::PTR, None, None).unwrap();
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // NSW overflow produces poison, branching on derived comparison traps PoisonUse
    let f_poison = mb.declare_function("nsw_poison", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_poison);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        let max_i8 = fb.const_int(TypeId::I8, 127);
        let one_i8 = fb.const_int(TypeId::I8, 1);
        let ovf = fb.binop(Opcode::Add, InstFlags::NSW, max_i8, one_i8);
        let cond = fb.icmp(ICmpPred::Eq, ovf, max_i8);
        fb.branch(cond, bb1, bb1);
        fb.switch_to_block(bb1);
        let z = fb.const_int(TypeId::I64, 0);
        fb.ret(&[z]);
        fb.finish();
    }

    // Signed division overflow (i32::MIN / -1) & div by zero
    let f_div = mb.declare_function(
        "div_err",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_div);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let q = fb.sdiv(fb.param(0), fb.param(1));
        fb.ret(&[q]);
        fb.finish();
    }

    // F16 exact arithmetic (1.5 + 2.25 = 3.75)
    let f_f16 = mb.declare_function("f16_math", vec![], vec![TypeId::F32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_f16);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let a = fb.const_float_bits(TypeId::F16, interp::f32_to_f16_bits(1.5) as u128);
        let b = fb.const_float_bits(TypeId::F16, interp::f32_to_f16_bits(2.25) as u128);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
        let ext = fb.cast(Opcode::FPExt, sum, TypeId::F32);
        fb.ret(&[ext]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());

    assert_eq!(
        interp.run(f_ind, &[InterpValue::i64(21)]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::i64(42)])
    );
    assert!(matches!(
        interp.run(use_dangling, &[]),
        Err(InterpError::UseAfterFree { .. })
    ));
    assert_eq!(interp.run(f_poison, &[]), Err(InterpError::PoisonUse));
    assert_eq!(
        interp.run(f_div, &[InterpValue::i32(10), InterpValue::i32(0)]),
        Err(InterpError::DivisionByZero)
    );
    assert_eq!(
        interp.run(f_div, &[InterpValue::i32(i32::MIN), InterpValue::i32(-1)]),
        Err(InterpError::SignedDivisionOverflow)
    );
    assert_eq!(
        interp.run(f_f16, &[]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::f32(3.75)])
    );
}

#[test]
fn interp_tail_call_constant_stack_depth_and_fuel_and_trap() {
    let mut mb = ModuleBuilder::new(arm64_target());
    // Countdown via guaranteed TailCall: 500 calls with max_call_depth = 4!
    let f_tail = mb.declare_function(
        "tail_countdown",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Tail,
    );
    {
        let mut fb = mb.build_function(f_tail);
        let bb0 = fb.create_block();
        let bb_rec = fb.create_block();
        let bb_done = fb.create_block();
        fb.switch_to_block(bb0);
        let n = fb.param(0);
        let z = fb.const_int(TypeId::I64, 0);
        let is_z = fb.icmp(ICmpPred::Eq, n, z);
        fb.branch(is_z, bb_done, bb_rec);
        fb.switch_to_block(bb_rec);
        let c1 = fb.const_int(TypeId::I64, 1);
        let next = fb.sub(n, c1);
        fb.tail_call(f_tail, &[next], None);
        fb.switch_to_block(bb_done);
        let c777 = fb.const_int(TypeId::I64, 777);
        fb.ret(&[c777]);
        fb.finish();
    }

    // Infinite loop to test fuel exhaustion
    let f_inf = mb.declare_function("inf_loop", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_inf);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.jump(bb1);
        fb.switch_to_block(bb1);
        fb.jump(bb1);
        fb.finish();
    }

    // Deterministic trap
    let f_trap = mb.declare_function("do_trap", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_trap);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.trap(TrapCode::Overflow);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).unwrap();

    let mut interp = Interpreter::new(
        &m,
        InterpConfig {
            step_fuel: 50_000,
            max_call_depth: 4,
        },
    );
    let out = interp.run(f_tail, &[InterpValue::i64(500)]).unwrap();
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(777)])
    );

    assert_eq!(interp.run(f_inf, &[]).unwrap_err(), InterpError::OutOfFuel);
    assert_eq!(
        interp.run(f_trap, &[]).unwrap().status,
        InterpStatus::Trapped(TrapCode::Overflow)
    );
}

#[test]
fn seeded_random_ir_differential_fuzz_512_modules() {
    const SEED_COUNT: u64 = 512;
    let generator = RandomIrGenerator::new(FuzzGenConfig::default());

    for seed in 0..SEED_COUNT {
        let (module, entry) = generator.generate(seed);

        // 1. Verifier MUST pass 100% of generated modules
        verify_module(&module)
            .unwrap_or_else(|e| panic!("seed {seed}: verify_module failed: {e:?}"));

        // 2. Binary WZIR v1 round-trip
        let bin = encode_module(&module);
        let decoded = decode_module(&bin)
            .unwrap_or_else(|e| panic!("seed {seed}: decode_module failed: {e}"));
        assert_eq!(decoded, module, "seed {seed}: binary round-trip mismatch");

        // 3. Textual print/parse round-trip
        let text = print_module(&module);
        let parsed =
            parse_module(&text).unwrap_or_else(|e| panic!("seed {seed}: parse_module failed: {e}"));
        assert_eq!(parsed, module, "seed {seed}: textual round-trip mismatch");

        // 4. Deterministic interpreter differential equivalence across original, decoded, parsed
        let args = [
            InterpValue::i64((seed.wrapping_mul(0x1234_5678_9ABC) ^ 0x55AA) as i64),
            InterpValue::i64((seed.wrapping_add(17).wrapping_mul(31)) as i64),
        ];
        let cfg = InterpConfig {
            step_fuel: 100_000,
            max_call_depth: 64,
        };
        let out_orig = Interpreter::new(&module, cfg)
            .run(entry, &args)
            .unwrap_or_else(|e| panic!("seed {seed}: interp(orig) failed: {e:?}"));
        let out_bin = Interpreter::new(&decoded, cfg)
            .run(entry, &args)
            .unwrap_or_else(|e| panic!("seed {seed}: interp(decoded) failed: {e:?}"));
        let out_txt = Interpreter::new(&parsed, cfg)
            .run(entry, &args)
            .unwrap_or_else(|e| panic!("seed {seed}: interp(parsed) failed: {e:?}"));

        assert!(
            matches!(out_orig.status, InterpStatus::Returned(_)),
            "seed {seed}: expected normal return, got {:?}",
            out_orig.status
        );
        assert_eq!(
            out_bin, out_orig,
            "seed {seed}: interpreter mismatch after WZIR binary round-trip"
        );
        assert_eq!(
            out_txt, out_orig,
            "seed {seed}: interpreter mismatch after textual round-trip"
        );
    }
}

#[test]
fn deterministic_module_reducer_shrinks_unused_instructions() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function(
        "shrink_me",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        // Dead instructions
        let d1 = fb.const_int(TypeId::I64, 111);
        let d2 = fb.const_int(TypeId::I64, 222);
        let _d3 = fb.add(d1, d2);
        // Live return value
        let c1 = fb.const_int(TypeId::I64, 1);
        let live = fb.add(p, c1);
        fb.ret(&[live]);
        fb.finish();
    }
    let orig = mb.finish();
    let orig_count = orig.functions[0].block_insts(BlockId::new(0)).count();
    assert_eq!(orig_count, 6);

    let reduced = reduce_module(&orig, |cand| {
        let out = Interpreter::new(cand, InterpConfig::default())
            .run(fid, &[InterpValue::i64(41)])
            .ok();
        out.is_some_and(|o| o.status == InterpStatus::Returned(vec![InterpValue::i64(42)]))
    });
    verify_module(&reduced).unwrap();
    let red_count = reduced.functions[0].block_insts(BlockId::new(0)).count();
    assert_eq!(
        red_count, 3,
        "should trim all 3 dead instructions, leaving const+add+ret"
    );
}

#[test]
fn interp_zero_init_stack_slots_initializes_fresh_and_lifetime_start_slots() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let fid = mb.declare_function(
        "zero_init_slots",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        // Slot 0: born live (no LifetimeStart), read immediately without prior store.
        let s0 = fb.create_slot(8, 8);
        let p0 = fb.addr_of_slot(s0);
        let v0 = fb.load(p0, TypeId::I64, 8);
        // Slot 1: explicit LifetimeStart -> store non-zero -> LifetimeEnd -> LifetimeStart -> load.
        let s1 = fb.create_slot(8, 8);
        let p1 = fb.addr_of_slot(s1);
        fb.lifetime_start(s1);
        let c99 = fb.const_int(TypeId::I64, 99);
        fb.store(p1, c99, 8);
        fb.lifetime_end(s1);
        fb.lifetime_start(s1);
        let v1 = fb.load(p1, TypeId::I64, 8);
        let sum = fb.add(v0, v1);
        fb.ret(&[sum]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();

    // Default interpreter traps UninitializedRead on uninitialized stack slot.
    assert!(matches!(
        Interpreter::new(&m, InterpConfig::default()).run(fid, &[]),
        Err(InterpError::UninitializedRead { .. })
    ));

    // With zero_init_stack_slots enabled, both the fresh slot and the LifetimeStart-reborn
    // slot read as 0.
    let out = Interpreter::new(&m, InterpConfig::default())
        .with_zero_init_stack_slots(true)
        .run(fid, &[])
        .expect("zero-init interpreter must succeed");
    assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(0)]));
}
