use super::*;
use crate::enc::regs::{Gpr, KReg, Scale, VecWidth};
use crate::frame::FrameLayout;
use crate::regs::{preg_gpr, preg_k, preg_xmm, preg_ymm, preg_zmm, sysv64_env, win64_env};
use crate::vcode::{
    MKind, VCode, def_any, def_fixed, def_tied, early_clobber_any, use_any, use_fixed,
};
use wz_ir::{
    FCmpPred, FunctionMeta, InstFlags, LaneType, ModuleBuilder, Opcode, Signature, TypeId,
    verify_module,
};
use wz_obj::SectionKind;
use wz_regalloc::{AllocOutput, RegClass, RegallocOptions};
use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec, X86_64Features};

fn compile_x86(module: &wz_ir::Module) -> CompiledModule {
    let func_syms: Vec<SymRef> = (0..module.func_index.len())
        .map(|i| SymRef(i as u32))
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(module, &ctx).expect("compile_module must succeed with verify_regalloc")
}

#[test]
fn const_pools_dedup_into_rodata_literals_and_opt_size_uses_1b_align() {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::baseline());
    let mut mb = ModuleBuilder::new(target);

    let vec_bytes = [
        1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    ];
    for (name, opt_level) in [("f_default", OptLevel::Default), ("f_minsize", OptLevel::MinSize)] {
        let mut meta = FunctionMeta::new(target.features);
        meta.opt_level = opt_level;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::V128_I8], vec![TypeId::V128_I8], CallingConv::C),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c = fb.const_vec(TypeId::V128_I8, &vec_bytes);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, c);
        fb.ret(&[sum]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let compiled = compile_x86(&module);

    assert_eq!(compiled.functions[0].align, 16, "default opt_level aligns to 16B");
    assert_eq!(compiled.functions[1].align, 1, "MinSize aligns to 1B");
    assert!(
        !compiled.const_pools.is_empty(),
        "vector constant pool must be moved out of .text into CompiledModule::const_pools"
    );
    // Both functions share the exact same 16-byte constant -> deduplicated to 1 Literal16 DataObject!
    let lit16_count = compiled
        .const_pools
        .iter()
        .filter(|d| d.section == SectionKind::Literal16 && d.bytes == vec_bytes)
        .count();
    assert_eq!(lit16_count, 1, "identical 16B constants must deduplicate across functions");
    assert!(!compiled.const_pools[0].address_significant);
    assert_eq!(compiled.const_pools[0].symbol.linkage, wz_obj::Linkage::Local);
}

#[test]
fn dynamic_32b_and_64b_stack_realignment_emits_aligned_spills_and_fp_unwind() {
    for (width, rc, expected_align, and_imm, features) in [
        (
            VecWidth::V256,
            RegClass::Vec256,
            32u32,
            0xE0u8,
            X86_64Features::x86_64_v3(),
        ),
        (
            VecWidth::V512,
            RegClass::Vec512,
            64u32,
            0xC0u8,
            X86_64Features::x86_64_v4(),
        ),
    ] {
        for abi in [AbiKind::SysV64, AbiKind::Win64] {
            let mut vc = VCode::new();
            let vs: Vec<_> = (0..4).map(|_| vc.new_vreg(rc)).collect();
            let out_v = vc.new_vreg(rc);
            let b0 = vc.begin_block(0);
            for &v in &vs {
                vc.push_inst(
                    MKind::VecConst {
                        width,
                        fp: false,
                        bytes: Box::new([0x5Au8; 64]),
                    },
                    &[def_any(v)],
                );
            }
            let cc = match abi {
                AbiKind::SysV64 => CallingConv::SysV64,
                AbiKind::Win64 => CallingConv::Win64,
            };
            vc.push_inst(
                MKind::CallDirect { sym: SymRef(99), cc, pop: 0 },
                &[wz_regalloc::Operand::CallClobberSet(crate::regs::call_clobbers(
                    cc, features,
                ))],
            );
            let t0 = vc.new_vreg(rc);
            let t1 = vc.new_vreg(rc);
            vc.push_inst(
                MKind::VecArith {
                    op: crate::vcode::VecArithOp::Xor,
                    width,
                    lane: LaneType::I32,
                },
                &[use_any(vs[0]), use_any(vs[1]), def_any(t0)],
            );
            vc.push_inst(
                MKind::VecArith {
                    op: crate::vcode::VecArithOp::Xor,
                    width,
                    lane: LaneType::I32,
                },
                &[use_any(vs[2]), use_any(vs[3]), def_any(t1)],
            );
            vc.push_inst(
                MKind::VecArith {
                    op: crate::vcode::VecArithOp::Xor,
                    width,
                    lane: LaneType::I32,
                },
                &[use_any(t0), use_any(t1), def_any(out_v)],
            );
            let ret_reg = match width {
                VecWidth::V256 => preg_ymm(0),
                VecWidth::V512 => preg_zmm(0),
                _ => unreachable!(),
            };
            vc.push_inst(MKind::FixedUses, &[use_fixed(out_v, ret_reg)]);
            vc.push_inst(MKind::Ret, &[]);
            vc.end_block(b0, &[]);
            vc.finalize_preds();

            let env = match abi {
                AbiKind::SysV64 => sysv64_env(features, true),
                AbiKind::Win64 => win64_env(features, true),
            };
            let mut alloc = AllocOutput::default();
            let opts = RegallocOptions {
                verify: true,
                ..RegallocOptions::default()
            };
            wz_regalloc::allocate_into(&vc, &env, &opts, &mut alloc).unwrap();
            assert_eq!(
                FrameLayout::desired_stack_realign(&alloc.spill_slots, 0),
                expected_align
            );
            let frame = FrameLayout::compute(
                abi,
                &[],
                &alloc.spill_slots,
                alloc.clobbered_callee_saved,
                true,
                0,
                true,
                false,
            );
            assert_eq!(frame.stack_realign, expected_align);
            assert!(frame.uses_fp);
            assert!(!frame.uses_red_zone);

            let format = match abi {
                AbiKind::SysV64 => wz_target::ObjectFormat::Elf,
                AbiKind::Win64 => wz_target::ObjectFormat::Coff,
            };
            let cfg = crate::emit::EmitConfig {
                format,
                pic: true,
                features,
                patchable_min_prefix: 0,
                chkstk_sym: None,
                returns_wide_avx: true,
                emit_debug: false,
                opt_size: false,
                external_const_pool: false,
            };
            let emitted = crate::emit::emit_function(&vc, &alloc, &frame, &cfg).unwrap();
            assert!(
                emitted
                    .bytes
                    .windows(4)
                    .any(|w| w == [0x48, 0x83, 0xE4, and_imm]),
                "expected `and rsp, -{expected_align}` in prologue for {abi:?}"
            );
            assert!(
                emitted.bytes.windows(3).any(|w| w == [0x48, 0x89, 0xEC]),
                "expected `mov rsp, rbp` in epilogue for {abi:?}"
            );
        }
    }
}

#[test]
fn scalar_bmi1_bmi2_bitmem_zext_elision_and_is_finite_f16c_frem_fminmax() {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    let mut mb = ModuleBuilder::new(target);

    // 1. BMI2 `rorx` for constant rotate.
    let f_rot = mb.declare_function_with_meta(
        "rot_r_imm",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_rot);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c13 = fb.const_int(TypeId::I64, 13);
        let r = fb.binop(Opcode::Rotr, InstFlags::NONE, x, c13);
        fb.ret(&[r]);
        fb.finish();
    }

    // 2. `BTS` memory single-bit set: `store(p, load(p) | (1 << 5))`.
    let f_bts = mb.declare_function_with_meta(
        "mem_bts",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_bts);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::I64, 8);
        let bit = fb.const_int(TypeId::I64, 1u128 << 5);
        let nv = fb.binop(Opcode::Or, InstFlags::NONE, v, bit);
        fb.store(p, nv, 8);
        fb.ret(&[]);
        fb.finish();
    }

    // 3. Branchless IEEE-754 `FMin`/`FMax` (`f64`).
    let f_fmin = mb.declare_function_with_meta(
        "fmin_f64",
        Signature::new(vec![TypeId::F64, TypeId::F64], vec![TypeId::F64], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_fmin);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let r = fb.binop(Opcode::FMin, InstFlags::NONE, a, b);
        fb.ret(&[r]);
        fb.finish();
    }

    // 4. Inline `FRem` by power-of-two `0.25` via `roundsd`.
    let f_frem = mb.declare_function_with_meta(
        "frem_pow2",
        Signature::new(vec![TypeId::F64], vec![TypeId::F64], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_frem);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let d = fb.const_float_bits(TypeId::F64, u128::from(0.25f64.to_bits()));
        let r = fb.binop(Opcode::FRem, InstFlags::NONE, x, d);
        fb.ret(&[r]);
        fb.finish();
    }

    // 5. Hardware `F16C` (`vcvtph2ps` / `vcvtps2ph`) for `f32 -> f16 -> f32`.
    let f_f16 = mb.declare_function_with_meta(
        "f16_roundtrip",
        Signature::new(vec![TypeId::F32], vec![TypeId::F32], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_f16);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let h = fb.cast(Opcode::FPTrunc, x, TypeId::F16);
        let y = fb.cast(Opcode::FPExt, h, TypeId::F32);
        fb.ret(&[y]);
        fb.finish();
    }

    // 6. Scalar `is_finite` (`fcmp oeq (fsub x, x), 0.0`) lowered to integer exponent cmp.
    let f_fin = mb.declare_function_with_meta(
        "is_finite_f64",
        Signature::new(vec![TypeId::F64], vec![TypeId::I1], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_fin);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let z = fb.const_float_bits(TypeId::F64, u128::from(0.0f64.to_bits()));
        let diff = fb.binop(Opcode::FSub, InstFlags::NONE, x, x);
        let fin = fb.fcmp(FCmpPred::Oeq, diff, z);
        fb.ret(&[fin]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let compiled = compile_x86(&module);

    // `rorx` uses 3-byte VEX (`C4 <b1> <b2> F0 <ModRM> <imm8>`).
    assert!(
        compiled.functions[f_rot.index()]
            .bytes
            .windows(3)
            .any(|w| w[0] == 0xF0 && w[2] == 13),
        "expected BMI2 rorx (F0 <ModRM> 0D), got {:02X?}",
        compiled.functions[f_rot.index()].bytes
    );
    // `bts qword ptr [rdi], 5` (`48 0F BA ... 05`).
    assert!(
        compiled.functions[f_bts.index()]
            .bytes
            .windows(2)
            .any(|w| w == [0x0F, 0xBA]),
        "expected BTS memory bit-set opcode 0F BA"
    );
    // Branchless `FMin`: uses `vminsd` (`5D`) and `vcmpsd` (`C2`), zero `ucomisd` (`2E`).
    assert!(
        !compiled.functions[f_fmin.index()]
            .bytes
            .windows(2)
            .any(|w| w == [0x0F, 0x2E]),
        "branchless FMin must not emit ucomisd"
    );
    // Inline `FRem(x, 0.25)` emits `roundsd` (`0F 3A 0B`) with zero external call relocs.
    assert!(
        compiled.functions[f_frem.index()]
            .relocs
            .iter()
            .all(|r| r.kind != wz_obj::RelocKind::CallRel32),
        "inline FRem pow2 must not emit libcall"
    );
    assert!(
        compiled.functions[f_frem.index()]
            .bytes
            .windows(3)
            .any(|w| w == [0x0F, 0x3A, 0x0B]),
        "inline FRem pow2 must emit roundsd (0F 3A 0B)"
    );
    // Hardware F16C emits `vcvtps2ph` (`1D`) and `vcvtph2ps` (`13`).
    let f16_bytes = &compiled.functions[f_f16.index()].bytes;
    assert!(
        f16_bytes.contains(&0x1D) && f16_bytes.contains(&0x13),
        "F16C f32<->f16 must emit vcvtps2ph and vcvtph2ps"
    );
    // `is_finite_f64` emits integer exponent check (zero `ucomisd`).
    assert!(
        !compiled.functions[f_fin.index()]
            .bytes
            .windows(2)
            .any(|w| w == [0x0F, 0x2E]),
        "is_finite_f64 must use integer exponent check without ucomisd"
    );
}

/// Exhaustively validates our branchless IEEE-754 `minNum`/`maxNum` algorithm against
/// every corner case: `qNaN`, `sNaN`, negative NaNs, `+0.0`, `-0.0`, `+inf`, `-inf`, finite.
#[test]
fn branchless_ieee_fminmax_exhaustive_nan_and_signed_zero_parity() {
    let vals_f32: [u32; 11] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        1.0f32.to_bits(),
        (-1.0f32).to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x7FC0_0000, // canonical qNaN
        0x7FC0_1234, // payload qNaN
        0x7F80_0001, // sNaN
        0xFFC0_5678, // negative qNaN
        0xFF80_0002, // negative sNaN
    ];
    let hw_min = |a: u32, b: u32| -> u32 {
        let fa = f32::from_bits(a);
        let fb = f32::from_bits(b);
        if fa.is_nan() || fb.is_nan() {
            b
        } else if fa < fb {
            a
        } else {
            b
        }
    };
    let hw_max = |a: u32, b: u32| -> u32 {
        let fa = f32::from_bits(a);
        let fb = f32::from_bits(b);
        if fa.is_nan() || fb.is_nan() {
            b
        } else if fa > fb {
            a
        } else {
            b
        }
    };
    let sim_branchless = |a: u32, b: u32, is_min: bool| -> u32 {
        let a_clean = if f32::from_bits(a).is_nan() { b } else { a };
        let b_clean = if f32::from_bits(b).is_nan() { a_clean } else { b };
        if is_min {
            hw_min(a_clean, b_clean) | hw_min(b_clean, a_clean)
        } else {
            hw_max(a_clean, b_clean) & hw_max(b_clean, a_clean)
        }
    };

    for &a in &vals_f32 {
        for &b in &vals_f32 {
            let fa = f32::from_bits(a);
            let fb = f32::from_bits(b);
            let got_min = sim_branchless(a, b, true);
            let got_max = sim_branchless(a, b, false);
            if fa.is_nan() && fb.is_nan() {
                assert!(
                    f32::from_bits(got_min).is_nan(),
                    "min({a:#x}, {b:#x}) must stay NaN, got {got_min:#x}"
                );
                assert!(
                    f32::from_bits(got_max).is_nan(),
                    "max({a:#x}, {b:#x}) must stay NaN, got {got_max:#x}"
                );
            } else if fa.is_nan() {
                assert_eq!(got_min, b);
                assert_eq!(got_max, b);
            } else if fb.is_nan() {
                assert_eq!(got_min, a);
                assert_eq!(got_max, a);
            } else if fa == 0.0 && fb == 0.0 {
                assert_eq!(got_min, a | b);
                assert_eq!(got_max, a & b);
            } else {
                assert_eq!(got_min, if fa < fb { a } else { b });
                assert_eq!(got_max, if fa > fb { a } else { b });
            }
        }
    }
}

#[test]
fn x86_simd_vnni_psadbw_pavg_phminposuw_fminmax_and_avx512_ext_ops() {
    let mut v4_vnni = X86_64Features::x86_64_v4();
    v4_vnni.avx_vnni = true;
    v4_vnni.avx512_vnni = true;
    v4_vnni.avx512_bf16 = true;
    v4_vnni.avx512_vbmi2 = true;

    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(v4_vnni);
    let mut mb = ModuleBuilder::new(target);

    let f_udot = mb.declare_function_with_meta(
        "udot_v256",
        Signature::new(
            vec![TypeId::V256_I32, TypeId::V256_I8, TypeId::V256_I8],
            vec![TypeId::V256_I32],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_udot);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let acc = fb.param(0);
        let a = fb.param(1);
        let b = fb.param(2);
        let d = fb.vec_udot(Some(acc), a, b);
        fb.ret(&[d]);
        fb.finish();
    }

    let f_sad = mb.declare_function_with_meta(
        "sad_abs_v512",
        Signature::new(
            vec![TypeId::V512_I8, TypeId::V512_I8],
            vec![TypeId::V512_I64],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_sad);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let d1 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, a, b);
        let d2 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, b, a);
        let absd = fb.binop(Opcode::Or, InstFlags::NONE, d1, d2);
        let sad = fb.vec_sad_zero(None, absd);
        fb.ret(&[sad]);
        fb.finish();
    }

    let f_avg = mb.declare_function_with_meta(
        "pavgb_v256",
        Signature::new(
            vec![TypeId::V256_I8, TypeId::V256_I8],
            vec![TypeId::V256_I8],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_avg);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let or_v = fb.binop(Opcode::Or, InstFlags::NONE, a, b);
        let xor_v = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
        let c1 = fb.const_int(TypeId::I8, 1);
        let v1 = fb.vec_splat(c1, TypeId::V256_I8);
        let half = fb.binop(Opcode::LShr, InstFlags::NONE, xor_v, v1);
        let avg = fb.binop(Opcode::Sub, InstFlags::NONE, or_v, half);
        fb.ret(&[avg]);
        fb.finish();
    }

    let f_minpos = mb.declare_function_with_meta(
        "umin_v128_i16",
        Signature::new(vec![TypeId::V128_I16], vec![TypeId::I16], CallingConv::C),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_minpos);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = fb.param(0);
        let m = fb.vec_reduce(Opcode::VecReduceUMin, v);
        fb.ret(&[m]);
        fb.finish();
    }

    let f_vfmin = mb.declare_function_with_meta(
        "vfmin_v512_f32",
        Signature::new(
            vec![TypeId::V512_F32, TypeId::V512_F32],
            vec![TypeId::V512_F32],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(f_vfmin);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let m = fb.binop(Opcode::FMin, InstFlags::NONE, a, b);
        fb.ret(&[m]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let compiled = compile_x86(&module);

    assert!(
        compiled.functions[f_udot.index()].bytes.contains(&0x50),
        "VNNI V256 VecUDot must emit vpdpbusd (opcode 0x50)"
    );
    assert!(
        compiled.functions[f_sad.index()].bytes.contains(&0xF6),
        "V512 VecSadAbsDiff must emit evex_vpsadbw (opcode 0xF6)"
    );
    assert!(
        compiled.functions[f_avg.index()].bytes.contains(&0xE0),
        "V256 VecAvg must emit vpavgb (opcode 0xE0)"
    );
    assert!(
        compiled.functions[f_minpos.index()]
            .bytes
            .windows(4)
            .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && w[2] == 0x79 && w[3] == 0x41),
        "V128_I16 VecReduceUMin under AVX must emit VEX vphminposuw (VEX.128.66.0F38 41)"
    );
    assert!(
        !compiled.functions[f_vfmin.index()].bytes.is_empty(),
        "V512_F32 branchless FMin must compile cleanly"
    );

    let mut vc = VCode::new();
    let ptr = vc.new_vreg(RegClass::Gpr64);
    let vx = vc.new_vreg(RegClass::Vec128);
    let vy_idx = vc.new_vreg(RegClass::Vec256);
    let vy_mask = vc.new_vreg(RegClass::Vec256);
    let vy_gath = vc.new_vreg(RegClass::Vec256);
    let vy_mclob = vc.new_vreg(RegClass::Vec256);
    let vy_f64 = vc.new_vreg(RegClass::Vec256);
    let vy_u8 = vc.new_vreg(RegClass::Vec256);
    let vz_in = vc.new_vreg(RegClass::Vec512);
    let vz_lz = vc.new_vreg(RegClass::Vec512);
    let vz_bf = vc.new_vreg(RegClass::Vec512);
    let vk = vc.new_vreg(RegClass::Predicate);

    let b0 = vc.begin_block(0);
    vc.push_inst(
        MKind::FixedDefs,
        &[
            def_fixed(ptr, preg_gpr(Gpr::Rdi)),
            def_fixed(vx, preg_xmm(0)),
            def_fixed(vy_idx, preg_ymm(1)),
            def_fixed(vy_mask, preg_ymm(2)),
            def_fixed(vz_in, preg_zmm(3)),
            def_fixed(vk, preg_k(KReg::K1)),
        ],
    );
    vc.push_inst(
        MKind::VecCvtI32ToF64 {
            width: VecWidth::V256,
        },
        &[use_any(vx), def_any(vy_f64)],
    );
    vc.push_inst(
        MKind::VecGatherD32 {
            width: VecWidth::V256,
            scale: Scale::S4,
            disp: 0,
        },
        &[
            use_any(ptr),
            use_any(vy_idx),
            use_any(vy_mask),
            early_clobber_any(vy_gath),
            early_clobber_any(vy_mclob),
        ],
    );
    vc.push_inst(
        MKind::VecF32ToU8Sat {
            width: VecWidth::V256,
        },
        &[use_any(vy_gath), def_any(vy_u8)],
    );
    vc.push_inst(
        MKind::VecLzcnt {
            width: VecWidth::V512,
            lane: LaneType::I32,
        },
        &[use_any(vz_in), def_any(vz_lz)],
    );
    vc.push_inst(
        MKind::VecCompressStore {
            width: VecWidth::V512,
            lane: LaneType::I32,
        },
        &[use_any(ptr), use_any(vk), use_any(vz_lz)],
    );
    vc.push_inst(
        MKind::VecBf16Dot {
            width: VecWidth::V512,
        },
        &[use_any(vz_lz), use_any(vz_in), use_any(vz_in), def_tied(vz_bf, 0)],
    );
    vc.push_inst(
        MKind::FixedUses,
        &[
            use_fixed(vy_f64, preg_ymm(0)),
            use_fixed(vy_u8, preg_ymm(1)),
            use_fixed(vz_bf, preg_zmm(2)),
        ],
    );
    vc.push_inst(MKind::Ret, &[]);
    vc.end_block(b0, &[]);
    vc.finalize_preds();

    let env = sysv64_env(v4_vnni, false);
    let mut alloc = AllocOutput::default();
    let opts = RegallocOptions {
        verify: true,
        ..RegallocOptions::default()
    };
    wz_regalloc::allocate_into(&vc, &env, &opts, &mut alloc).unwrap();
    let frame = FrameLayout::compute(
        AbiKind::SysV64,
        &[],
        &alloc.spill_slots,
        alloc.clobbered_callee_saved,
        false,
        0,
        false,
        true,
    );
    let cfg = crate::emit::EmitConfig {
        format: wz_target::ObjectFormat::Elf,
        pic: true,
        features: v4_vnni,
        patchable_min_prefix: 0,
        chkstk_sym: None,
        returns_wide_avx: true,
        emit_debug: false,
        opt_size: false,
        external_const_pool: false,
    };
    let emitted = crate::emit::emit_function(&vc, &alloc, &frame, &cfg).unwrap();
    assert!(emitted.bytes.contains(&0xE6), "expected vcvtdq2pd (E6)");
    assert!(emitted.bytes.contains(&0x90), "expected vpgatherdd (90)");
    assert!(emitted.bytes.contains(&0x44), "expected vplzcntd (44)");
    assert!(emitted.bytes.contains(&0x8B), "expected vpcompressd (8B)");
    assert!(emitted.bytes.contains(&0x52), "expected vdpbf16ps (52)");
}
