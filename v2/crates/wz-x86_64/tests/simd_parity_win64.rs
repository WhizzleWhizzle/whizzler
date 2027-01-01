//! Milestone 4C (`wz-x86_64` SIMD Opcode Parity) cross-tier compilation, legalization,
//! interpreter-parity, and native Win64 live-execution tests.
//!
//! Covers across `baseline()` (SSE2), `sse41_ssse3()`, AVX1-only, `x86_64_v3()` (AVX2+FMA),
//! `x86_64_v4()` (AVX-512), and `x86_64_v4 + avx512vbmi`:
//! - Dynamic `VecSwizzle` (`V128`/`V256`/`V512`, `I8`/`I16`/`I32`/`I64`/`F32`/`F64`, OOB -> `0`)
//! - Vector `Bswap`, `BitRev`, `Clz`, `Ctz`, `Popcnt`, `Rotl`, `Rotr`
//! - Vector FP rounding (`FFloor`, `FCeil`, `FTrunc`, `FRound`, `FCopySign`, `FAbs`, `FNeg`, `FSqrt`)
//! - Vector casts (`ZExt`, `SExt`, `Bitcast`)
//! - Non-FMA and FMA vector `Fma`
//! - Non-AVX `V256` and non-AVX-512 `V512` legalization (including `I16` `VecMovemask`,
//!   `V512` `MSB_SELECT` `VecSelect`, `V512` `I8` shifts, and SSE2 `I64` `ICmp`)
//! - `V512` general 2-source and structured shuffles across all lane widths.

use wz_ir::{
    CallingConv, FunctionBuilder, FuncId, FunctionMeta, ICmpPred, InstFlags, InterpConfig,
    InterpStatus, InterpValue, Interpreter, LaneType, Linkage, Module, ModuleBuilder, Opcode,
    Signature, TypeId, ValueId, VecWidth as IrVecWidth, verify_module,
};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::vec_legalize::{legalize_wide_vectors, needs_legalization};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

fn avx1_only_features() -> X86_64Features {
    X86_64Features {
        avx: true,
        xsave_xgetbv: true,
        ..X86_64Features::x86_64_v2()
    }
}

fn avx512_vbmi_features() -> X86_64Features {
    X86_64Features {
        avx512vbmi: true,
        avx512vpopcntdq: true,
        ..X86_64Features::x86_64_v4()
    }
}

fn all_compile_tiers() -> [(&'static str, X86_64Features); 6] {
    [
        ("baseline_sse2", X86_64Features::baseline()),
        ("sse41_ssse3", X86_64Features::sse41_ssse3()),
        ("avx1_only", avx1_only_features()),
        ("x86_64_v3", X86_64Features::x86_64_v3()),
        ("x86_64_v4", X86_64Features::x86_64_v4()),
        ("x86_64_v4_vbmi", avx512_vbmi_features()),
    ]
}

fn target_with(features: X86_64Features) -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    t.features = CpuFeatures::X86_64(features);
    t
}

fn declare_internal(
    mb: &mut ModuleBuilder,
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
) -> FuncId {
    let sig = Signature::new(params, returns, CallingConv::C);
    let mut meta = FunctionMeta::new(mb.module().target.features);
    meta.linkage = Linkage::Internal;
    mb.declare_function_with_meta(name, sig, meta)
}

fn compile_checked(module: &Module, tag: &str) -> CompiledModule {
    if let Err(errs) = verify_module(module) {
        panic!(
            "wz-ir verification failed ({tag}): {errs:#?}\n{}",
            wz_ir::print_module(module)
        );
    }
    let mut next_sym = 1u32;
    let mut func_syms = Vec::with_capacity(module.func_index.len());
    for _ in 0..module.func_index.len() {
        func_syms.push(SymRef(next_sym));
        next_sym += 1;
    }
    let mut data_syms = Vec::with_capacity(module.data_objects.len());
    let mut extern_data = Vec::with_capacity(module.data_objects.len());
    for _ in 0..module.data_objects.len() {
        data_syms.push(SymRef(next_sym));
        extern_data.push(false);
        next_sym += 1;
    }
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: next_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    compile_module(module, &ctx).unwrap_or_else(|e| {
        panic!(
            "compile_module failed ({tag}): {e}\n{}",
            wz_ir::print_module(module)
        )
    })
}

fn interp_call_i64(module: &Module, func: FuncId, args: &[InterpValue]) -> u64 {
    let mut interp = Interpreter::new(
        module,
        InterpConfig {
            step_fuel: 2_000_000,
            ..InterpConfig::default()
        },
    );
    match interp.run(func, args) {
        Ok(out) => match out.status {
            InterpStatus::Returned(vals) => match vals.first() {
                Some(InterpValue::Int { bits, .. }) => *bits as u64,
                other => panic!("expected Int return, got {other:?}"),
            },
            other => panic!("interpreter did not return normally: {other:?}"),
        },
        Err(e) => panic!("interpreter errored: {e:?}"),
    }
}

/// Mixes every bit of `vec` into `acc` (i64) via `Bitcast -> V*_I64` and a splitmix round.
fn mix_vec_hash(fb: &mut FunctionBuilder<'_>, mut acc: ValueId, vec: ValueId, ty: TypeId) -> ValueId {
    let (ir_w, lane, _) = ty.vec_info().expect("mix_vec_hash requires vector type");
    let q_ty = TypeId::vec(ir_w, LaneType::I64);
    let q_vec = if lane == LaneType::I64 {
        vec
    } else {
        fb.cast(Opcode::Bitcast, vec, q_ty)
    };
    let q_lanes = (ir_w.bytes() / 8) as u8;
    let mul_c = fb.const_int(TypeId::I64, 0x9E37_79B9_7F4A_7C15u64 as u128);
    let add_c = fb.const_int(TypeId::I64, 0xBF58_476D_1CE4_E5B9u64 as u128);
    for i in 0..q_lanes {
        let lane_v = fb.vec_extract_lane(q_vec, i);
        let x = fb.binop(Opcode::Xor, InstFlags::NONE, acc, lane_v);
        let m = fb.binop(Opcode::Mul, InstFlags::NONE, x, mul_c);
        acc = fb.binop(Opcode::Add, InstFlags::NONE, m, add_c);
    }
    acc
}

fn mix_i64_hash(fb: &mut FunctionBuilder<'_>, acc: ValueId, val: ValueId) -> ValueId {
    let mul_c = fb.const_int(TypeId::I64, 0x9E37_79B9_7F4A_7C15u64 as u128);
    let add_c = fb.const_int(TypeId::I64, 0x94D0_49BB_1331_11EBu64 as u128);
    let x = fb.binop(Opcode::Xor, InstFlags::NONE, acc, val);
    let m = fb.binop(Opcode::Mul, InstFlags::NONE, x, mul_c);
    fb.binop(Opcode::Add, InstFlags::NONE, m, add_c)
}

/// Emits a non-constant-foldable load by storing `bytes` into a stack slot and reloading.
fn load_vec_via_slot(fb: &mut FunctionBuilder<'_>, ty: TypeId, bytes: &[u8]) -> ValueId {
    let (ir_w, _, _) = ty.vec_info().expect("vector type");
    let slot = fb.create_slot(ir_w.bytes(), 16);
    let ptr = fb.addr_of_slot(slot);
    let c = fb.const_vec(ty, bytes);
    fb.store(ptr, c, 16);
    fb.load(ptr, ty, 16)
}

fn emit_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn emit_f64_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn emit_u16_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn emit_u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn emit_u64_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Builds a module exercising `VecSwizzle` across requested widths and all 6 non-f16 lane types,
/// including boundary (`N - 1`) and out-of-bounds (`N`, `127`, `128`, `255`, high-bit) indices.
fn build_swizzle_module(
    features: X86_64Features,
    widths: &[IrVecWidth],
    expected_main: Option<u64>,
) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target_with(features));
    let check_id = declare_internal(&mut mb, "check_swizzle", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(check_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut acc = fb.const_int(TypeId::I64, 0x1234_5678_9ABC_DEF0u64 as u128);

        for &w in widths {
            let nbytes = w.bytes() as usize;
            // I8: include in-bounds, N-1, N, 127, 128, 255 -> OOB must produce 0.
            let t_i8: Vec<u8> = (0..nbytes).map(|i| ((i * 7 + 0x11) & 0xFF) as u8).collect();
            let i_i8: Vec<u8> = (0..nbytes)
                .map(|i| match i % 8 {
                    0 => 0,
                    1 => (nbytes - 1) as u8,
                    2 => nbytes as u8,
                    3 => 127,
                    4 => 128,
                    5 => 255,
                    6 => ((i * 3) % nbytes) as u8,
                    _ => ((nbytes - 1 - i) % nbytes) as u8,
                })
                .collect();
            let ty8 = TypeId::vec(w, LaneType::I8);
            let tv8 = load_vec_via_slot(&mut fb, ty8, &t_i8);
            let iv8 = load_vec_via_slot(&mut fb, ty8, &i_i8);
            let sw8 = fb.vec_swizzle(tv8, iv8);
            acc = mix_vec_hash(&mut fb, acc, sw8, ty8);

            // I16
            let l16 = nbytes / 2;
            let t_i16: Vec<u16> = (0..l16).map(|i| (i as u16).wrapping_mul(0x1235).wrapping_add(0x00A1)).collect();
            let i_i16: Vec<u16> = (0..l16)
                .map(|i| match i % 6 {
                    0 => (l16 - 1) as u16,
                    1 => l16 as u16,
                    2 => 0x0080,
                    3 => 0x8001,
                    4 => 0xFFFF,
                    _ => (i % l16) as u16,
                })
                .collect();
            let ty16 = TypeId::vec(w, LaneType::I16);
            let tv16 = load_vec_via_slot(&mut fb, ty16, &emit_u16_bytes(&t_i16));
            let iv16 = load_vec_via_slot(&mut fb, ty16, &emit_u16_bytes(&i_i16));
            let sw16 = fb.vec_swizzle(tv16, iv16);
            acc = mix_vec_hash(&mut fb, acc, sw16, ty16);

            // I32 and F32
            let l32 = nbytes / 4;
            let t_i32: Vec<u32> = (0..l32).map(|i| 0xA000_0001u32.wrapping_add((i as u32) * 0x0102_0304)).collect();
            let i_i32: Vec<u32> = (0..l32)
                .map(|i| match i % 5 {
                    0 => (l32 - 1) as u32,
                    1 => l32 as u32,
                    2 => 0x8000_0000,
                    3 => u32::MAX,
                    _ => (i % l32) as u32,
                })
                .collect();
            let ty32 = TypeId::vec(w, LaneType::I32);
            let tyf32 = TypeId::vec(w, LaneType::F32);
            let tv32 = load_vec_via_slot(&mut fb, ty32, &emit_u32_bytes(&t_i32));
            let iv32 = load_vec_via_slot(&mut fb, ty32, &emit_u32_bytes(&i_i32));
            let sw32 = fb.vec_swizzle(tv32, iv32);
            acc = mix_vec_hash(&mut fb, acc, sw32, ty32);

            let t_f32: Vec<f32> = (0..l32).map(|i| (i as f32 + 1.5) * if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let tvf32 = load_vec_via_slot(&mut fb, tyf32, &emit_f32_bytes(&t_f32));
            let swf32 = fb.vec_swizzle(tvf32, iv32);
            acc = mix_vec_hash(&mut fb, acc, swf32, tyf32);

            // I64 and F64
            let l64 = nbytes / 8;
            let t_i64: Vec<u64> = (0..l64)
                .map(|i| 0xF1E2_D3C4_B5A6_9788u64.wrapping_add((i as u64) * 0x0101_0101_0101_0101))
                .collect();
            let i_i64: Vec<u64> = (0..l64)
                .map(|i| match i % 4 {
                    0 => (l64 - 1) as u64,
                    1 => l64 as u64,
                    2 => 0x8000_0000_0000_0000,
                    _ => 0,
                })
                .collect();
            let ty64 = TypeId::vec(w, LaneType::I64);
            let tyf64 = TypeId::vec(w, LaneType::F64);
            let tv64 = load_vec_via_slot(&mut fb, ty64, &emit_u64_bytes(&t_i64));
            let iv64 = load_vec_via_slot(&mut fb, ty64, &emit_u64_bytes(&i_i64));
            let sw64 = fb.vec_swizzle(tv64, iv64);
            acc = mix_vec_hash(&mut fb, acc, sw64, ty64);

            let t_f64: Vec<f64> = (0..l64).map(|i| (i as f64 + 2.25) * if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
            let tvf64 = load_vec_via_slot(&mut fb, tyf64, &emit_f64_bytes(&t_f64));
            let swf64 = fb.vec_swizzle(tvf64, iv64);
            acc = mix_vec_hash(&mut fb, acc, swf64, tyf64);
        }

        fb.ret(&[acc]);
        fb.finish();
    }

    if let Some(exp) = expected_main {
        add_main_checker(&mut mb, check_id, exp);
    }
    (mb.finish(), check_id)
}

/// Builds a module exercising vector `Bswap`, `BitRev`, `Clz`, `Ctz`, `Popcnt`, `Rotl`, `Rotr`,
/// `I16` `VecMovemask`, and `I64` `ICmp` (all 10 predicates).
fn build_bitwise_unary_module(
    features: X86_64Features,
    widths: &[IrVecWidth],
    expected_main: Option<u64>,
) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target_with(features));
    let check_id = declare_internal(&mut mb, "check_bitwise", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(check_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut acc = fb.const_int(TypeId::I64, 0xCAFE_BABE_DEAD_BEEFu64 as u128);

        for &w in widths {
            let nbytes = w.bytes() as usize;
            let raw_a: Vec<u8> = [
                0x00, 0x01, 0x02, 0x0F, 0x10, 0x55, 0x7F, 0x80, 0x81, 0xAA, 0xC3, 0xF0, 0xFE,
                0xFF, 0x3C, 0x69,
            ]
            .iter()
            .copied()
            .cycle()
            .take(nbytes)
            .collect();
            let raw_b: Vec<u8> = [
                0x00, 0x01, 0x03, 0x07, 0x08, 0x0F, 0x1F, 0x20, 0x3F, 0x40, 0x7F, 0x80, 0xFF,
                0x05, 0x0D, 0x13,
            ]
            .iter()
            .copied()
            .cycle()
            .take(nbytes)
            .collect();

            for lane in [LaneType::I8, LaneType::I16, LaneType::I32, LaneType::I64] {
                let ty = TypeId::vec(w, lane);
                let va = load_vec_via_slot(&mut fb, ty, &raw_a);
                let vb = load_vec_via_slot(&mut fb, ty, &raw_b);
                if lane != LaneType::I8 {
                    let bs = fb.unop(Opcode::Bswap, InstFlags::NONE, va);
                    acc = mix_vec_hash(&mut fb, acc, bs, ty);
                }
                let br = fb.unop(Opcode::BitRev, InstFlags::NONE, va);
                let clz = fb.unop(Opcode::Clz, InstFlags::NONE, va);
                let ctz = fb.unop(Opcode::Ctz, InstFlags::NONE, va);
                let pop = fb.unop(Opcode::Popcnt, InstFlags::NONE, va);
                let rl = fb.binop(Opcode::Rotl, InstFlags::NONE, va, vb);
                let rr = fb.binop(Opcode::Rotr, InstFlags::NONE, va, vb);
                let mask_val = (lane.bits() - 1) as u64;
                let mask_bytes: Vec<u8> = match lane {
                    LaneType::I8 => vec![mask_val as u8; nbytes],
                    LaneType::I16 => emit_u16_bytes(&vec![mask_val as u16; nbytes / 2]),
                    LaneType::I32 => emit_u32_bytes(&vec![mask_val as u32; nbytes / 4]),
                    LaneType::I64 => emit_u64_bytes(&vec![mask_val; nbytes / 8]),
                    _ => unreachable!(),
                };
                let sh_mask = fb.const_vec(ty, &mask_bytes);
                let sh_amt = fb.binop(Opcode::And, InstFlags::NONE, vb, sh_mask);
                let shl = fb.binop(Opcode::Shl, InstFlags::NONE, va, sh_amt);
                let lshr = fb.binop(Opcode::LShr, InstFlags::NONE, va, sh_amt);
                let ashr = fb.binop(Opcode::AShr, InstFlags::NONE, va, sh_amt);
                for r in [br, clz, ctz, pop, rl, rr, shl, lshr, ashr] {
                    acc = mix_vec_hash(&mut fb, acc, r, ty);
                }
            }

            // I16 VecMovemask parity across widths.
            let ty16 = TypeId::vec(w, LaneType::I16);
            let v16 = load_vec_via_slot(&mut fb, ty16, &raw_a);
            let mm16 = fb.vec_movemask(v16, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm16);

            // I64 ICmp all 10 predicates (tests SSE2 baseline `emit_sse2_i64_eq`/`gt`!).
            let l64 = nbytes / 8;
            let vals_a: Vec<u64> = [
                0u64,
                u64::MAX,
                i64::MIN as u64,
                i64::MAX as u64,
                0x0000_0001_0000_0002,
                0x0000_0001_FFFF_FFFF,
                0xFFFF_FFFF_0000_0001,
                0x8000_0000_0000_0001,
            ]
            .iter()
            .copied()
            .cycle()
            .take(l64)
            .collect();
            let vals_b: Vec<u64> = [
                0u64,
                u64::MAX - 1,
                i64::MAX as u64,
                i64::MIN as u64,
                0x0000_0001_0000_0001,
                0x0000_0001_0000_0002,
                0xFFFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
            ]
            .iter()
            .copied()
            .cycle()
            .take(l64)
            .collect();
            let ty64 = TypeId::vec(w, LaneType::I64);
            let qa = load_vec_via_slot(&mut fb, ty64, &emit_u64_bytes(&vals_a));
            let qb = load_vec_via_slot(&mut fb, ty64, &emit_u64_bytes(&vals_b));
            for pred in [
                ICmpPred::Eq,
                ICmpPred::Ne,
                ICmpPred::Slt,
                ICmpPred::Sle,
                ICmpPred::Sgt,
                ICmpPred::Sge,
                ICmpPred::Ult,
                ICmpPred::Ule,
                ICmpPred::Ugt,
                ICmpPred::Uge,
            ] {
                let c = fb.icmp(pred, qa, qb);
                acc = mix_vec_hash(&mut fb, acc, c, ty64);
            }
        }

        fb.ret(&[acc]);
        fb.finish();
    }

    if let Some(exp) = expected_main {
        add_main_checker(&mut mb, check_id, exp);
    }
    (mb.finish(), check_id)
}

/// Builds a module exercising vector `FFloor`, `FCeil`, `FTrunc`, `FRound`, `FCopySign`,
/// `FAbs`, `FNeg`, `FSqrt`, and `Fma` across IEEE-754 corner values (`±0.0`, `±0.49999997`,
/// `±0.5`, `±1.5`, `±2.5`, `2^23±0.5/1.0`, `2^52±0.5/1.0`, `±Inf`, `qNaN`, catastrophic FMA).
fn build_fp_round_and_fma_module(
    features: X86_64Features,
    widths: &[IrVecWidth],
    expected_main: Option<u64>,
) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target_with(features));
    let check_id = declare_internal(&mut mb, "check_fp_round_fma", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(check_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut acc = fb.const_int(TypeId::I64, 0x0123_4567_89AB_CDEFu64 as u128);

        let f32_cases: &[f32] = &[
            0.0,
            -0.0,
            0.25,
            -0.25,
            f32::from_bits(0x3EFF_FFFF),
            -f32::from_bits(0x3EFF_FFFF),
            0.5,
            -0.5,
            0.75,
            -0.75,
            1.5,
            -1.5,
            2.5,
            -2.5,
            8388607.5,
            -8388607.5,
            8388608.0,
            -8388608.0,
            8388609.0,
            -8388609.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0e-38,
        ];
        let f64_cases: &[f64] = &[
            0.0,
            -0.0,
            0.25,
            -0.25,
            f64::from_bits(0x3FDF_FFFF_FFFF_FFFF),
            -f64::from_bits(0x3FDF_FFFF_FFFF_FFFF),
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            4503599627370495.5,
            -4503599627370495.5,
            4503599627370496.0,
            4503599627370497.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -0.999999999999,
        ];

        for &w in widths {
            let l32 = (w.bytes() / 4) as usize;
            let ty32 = TypeId::vec(w, LaneType::F32);
            for chunk in f32_cases.chunks(l32) {
                let mut padded = chunk.to_vec();
                while padded.len() < l32 {
                    padded.push(0.5);
                }
                let vx = load_vec_via_slot(&mut fb, ty32, &emit_f32_bytes(&padded));
                let vsign = load_vec_via_slot(
                    &mut fb,
                    ty32,
                    &emit_f32_bytes(&vec![-1.0f32; l32]),
                );
                for op in [
                    Opcode::FFloor,
                    Opcode::FCeil,
                    Opcode::FTrunc,
                    Opcode::FRound,
                    Opcode::FAbs,
                    Opcode::FNeg,
                ] {
                    let r = fb.unop(op, InstFlags::NONE, vx);
                    acc = mix_vec_hash(&mut fb, acc, r, ty32);
                }
                let cs = fb.binop(Opcode::FCopySign, InstFlags::NONE, vx, vsign);
                acc = mix_vec_hash(&mut fb, acc, cs, ty32);
            }
            // Positive sqrt + catastrophic-cancellation FMA `(1 + 2^-12)*(1 - 2^-12) - 1 = -2^-24`.
            let pos32: Vec<f32> = (0..l32).map(|i| (i as f32) * 2.25 + 1.0).collect();
            let vp32 = load_vec_via_slot(&mut fb, ty32, &emit_f32_bytes(&pos32));
            let sq32 = fb.unop(Opcode::FSqrt, InstFlags::NONE, vp32);
            acc = mix_vec_hash(&mut fb, acc, sq32, ty32);

            let fma_a32: Vec<f32> = (0..l32).map(|i| 1.0 + (i as f32 + 1.0) * 2.0f32.powi(-12)).collect();
            let fma_b32: Vec<f32> = (0..l32).map(|i| 1.0 - (i as f32 + 1.0) * 2.0f32.powi(-12)).collect();
            let fma_c32 = vec![-1.0f32; l32];
            let va32 = load_vec_via_slot(&mut fb, ty32, &emit_f32_bytes(&fma_a32));
            let vb32 = load_vec_via_slot(&mut fb, ty32, &emit_f32_bytes(&fma_b32));
            let vc32 = load_vec_via_slot(&mut fb, ty32, &emit_f32_bytes(&fma_c32));
            let fma32 = fb.fma(va32, vb32, vc32);
            acc = mix_vec_hash(&mut fb, acc, fma32, ty32);

            let l64 = (w.bytes() / 8) as usize;
            let ty64 = TypeId::vec(w, LaneType::F64);
            for chunk in f64_cases.chunks(l64) {
                let mut padded = chunk.to_vec();
                while padded.len() < l64 {
                    padded.push(-0.5);
                }
                let vx = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&padded));
                let vsign = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&vec![-1.0f64; l64]));
                for op in [
                    Opcode::FFloor,
                    Opcode::FCeil,
                    Opcode::FTrunc,
                    Opcode::FRound,
                    Opcode::FAbs,
                    Opcode::FNeg,
                ] {
                    let r = fb.unop(op, InstFlags::NONE, vx);
                    acc = mix_vec_hash(&mut fb, acc, r, ty64);
                }
                let cs = fb.binop(Opcode::FCopySign, InstFlags::NONE, vx, vsign);
                acc = mix_vec_hash(&mut fb, acc, cs, ty64);
            }
            let pos64: Vec<f64> = (0..l64).map(|i| (i as f64) * 3.5 + 4.0).collect();
            let vp64 = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&pos64));
            let sq64 = fb.unop(Opcode::FSqrt, InstFlags::NONE, vp64);
            acc = mix_vec_hash(&mut fb, acc, sq64, ty64);

            let fma_a64: Vec<f64> = (0..l64).map(|i| 1.0 + (i as f64 + 1.0) * 2.0f64.powi(-26)).collect();
            let fma_b64: Vec<f64> = (0..l64).map(|i| 1.0 - (i as f64 + 1.0) * 2.0f64.powi(-26)).collect();
            let fma_c64 = vec![-1.0f64; l64];
            let va64 = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&fma_a64));
            let vb64 = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&fma_b64));
            let vc64 = load_vec_via_slot(&mut fb, ty64, &emit_f64_bytes(&fma_c64));
            let fma64 = fb.fma(va64, vb64, vc64);
            acc = mix_vec_hash(&mut fb, acc, fma64, ty64);
        }

        fb.ret(&[acc]);
        fb.finish();
    }

    if let Some(exp) = expected_main {
        add_main_checker(&mut mb, check_id, exp);
    }
    (mb.finish(), check_id)
}

/// Builds a module exercising ALL 8 valid vector widening `ZExt`/`SExt` pairs plus `Bitcast`.
fn build_vec_casts_module(features: X86_64Features, expected_main: Option<u64>) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target_with(features));
    let check_id = declare_internal(&mut mb, "check_casts", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(check_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut acc = fb.const_int(TypeId::I64, 0x5555_AAAA_3333_CCCCu64 as u128);

        let raw16: [u8; 16] = [
            0x00, 0x01, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF, 0x12, 0x34, 0x89, 0xAB, 0xCD, 0xEF,
            0x55, 0xAA,
        ];
        let raw32: Vec<u8> = raw16.iter().copied().chain(raw16.iter().map(|b| b ^ 0x5A)).collect();

        let pairs: &[(TypeId, TypeId, &[u8])] = &[
            (TypeId::V128_I8, TypeId::V256_I16, &raw16),
            (TypeId::V128_I16, TypeId::V256_I32, &raw16),
            (TypeId::V128_I32, TypeId::V256_I64, &raw16),
            (TypeId::V128_I8, TypeId::V512_I32, &raw16),
            (TypeId::V128_I16, TypeId::V512_I64, &raw16),
            (TypeId::V256_I8, TypeId::V512_I16, &raw32),
            (TypeId::V256_I16, TypeId::V512_I32, &raw32),
            (TypeId::V256_I32, TypeId::V512_I64, &raw32),
        ];

        for &(src_ty, dst_ty, data) in pairs {
            let v = load_vec_via_slot(&mut fb, src_ty, data);
            let z = fb.cast(Opcode::ZExt, v, dst_ty);
            let s = fb.cast(Opcode::SExt, v, dst_ty);
            acc = mix_vec_hash(&mut fb, acc, z, dst_ty);
            acc = mix_vec_hash(&mut fb, acc, s, dst_ty);
        }

        // Vector Bitcast roundtrips across widths.
        let v128 = load_vec_via_slot(&mut fb, TypeId::V128_I32, &raw16);
        let f128 = fb.cast(Opcode::Bitcast, v128, TypeId::V128_F32);
        let b128 = fb.cast(Opcode::Bitcast, f128, TypeId::V128_I8);
        acc = mix_vec_hash(&mut fb, acc, b128, TypeId::V128_I8);

        let v256 = load_vec_via_slot(&mut fb, TypeId::V256_I64, &raw32);
        let f256 = fb.cast(Opcode::Bitcast, v256, TypeId::V256_F64);
        let b256 = fb.cast(Opcode::Bitcast, f256, TypeId::V256_I16);
        acc = mix_vec_hash(&mut fb, acc, b256, TypeId::V256_I16);

        fb.ret(&[acc]);
        fb.finish();
    }

    if let Some(exp) = expected_main {
        add_main_checker(&mut mb, check_id, exp);
    }
    (mb.finish(), check_id)
}

fn add_main_checker(mb: &mut ModuleBuilder, check_id: FuncId, expected: u64) {
    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    let mut fb = mb.build_function(main_id);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let got = fb.call(check_id, &[], TypeId::I64, None, None).unwrap();
    let exp = fb.const_int(TypeId::I64, expected as u128);
    let ok = fb.icmp(ICmpPred::Eq, got, exp);
    let c0 = fb.const_int(TypeId::I32, 0);
    let c1 = fb.const_int(TypeId::I32, 1);
    let code = fb.select(ok, c0, c1);
    fb.ret(&[code]);
    fb.finish();
}

// =============================================================================
// Cross-Tier Compilation, Legalization & Interpreter-Parity Tests (All OSes)
// =============================================================================

#[test]
fn compile_vec_swizzle_all_widths_lanes_and_tiers() {
    for (name, features) in all_compile_tiers() {
        let (module, _) = build_swizzle_module(
            features,
            &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
            None,
        );
        let compiled = compile_checked(&module, &format!("swizzle_{name}"));
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn compile_vec_bitwise_unary_and_rotate_all_tiers() {
    for (name, features) in all_compile_tiers() {
        let (module, _) = build_bitwise_unary_module(
            features,
            &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
            None,
        );
        let compiled = compile_checked(&module, &format!("bitwise_{name}"));
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn compile_vec_fp_rounding_and_fma_all_tiers() {
    for (name, features) in all_compile_tiers() {
        let (module, _) = build_fp_round_and_fma_module(
            features,
            &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
            None,
        );
        let compiled = compile_checked(&module, &format!("fp_round_fma_{name}"));
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn compile_vec_casts_zext_sext_bitcast_all_tiers() {
    for (name, features) in all_compile_tiers() {
        let (module, _) = build_vec_casts_module(features, None);
        let compiled = compile_checked(&module, &format!("casts_{name}"));
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn compile_v512_shuffles_and_msb_select_all_lanes_and_patterns() {
    for (name, features) in all_compile_tiers() {
        let mut mb = ModuleBuilder::new(target_with(features));
        let fid = declare_internal(&mut mb, "v512_shuffles", vec![], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mut acc = fb.const_int(TypeId::I64, 0x7777_8888_9999_AAAAu64 as u128);

            let bytes_a: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3).wrapping_add(1)).collect();
            let bytes_b: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(5).wrapping_add(0x80)).collect();

            // I8 general 2-source 4-quarter cross-lane shuffle + zero/undef + in-lane pshufb + TwoSrcPshufbOr + broadcast + palignr + punpck.
            let a8 = load_vec_via_slot(&mut fb, TypeId::V512_I8, &bytes_a);
            let b8 = load_vec_via_slot(&mut fb, TypeId::V512_I8, &bytes_b);
            let m8_cross: Vec<u8> = (0..64u8)
                .map(|i| match i % 5 {
                    0 => (63 - i) % 64,
                    1 => 64 + (i.wrapping_mul(13).wrapping_add(7) % 64),
                    2 => i.wrapping_mul(17).wrapping_add(3) % 64,
                    3 => 64 + ((63 - i) % 64),
                    _ => 64 + (i.wrapping_mul(11).wrapping_add(5) % 64),
                })
                .collect();
            let m8_inlane_2src: Vec<u8> = (0..64u8)
                .map(|i| {
                    let q = (i / 16) * 16;
                    let off = (15 - (i % 16)) % 16;
                    if i % 2 == 0 { q + off } else { 64 + q + off }
                })
                .collect();
            let m8_bcast = vec![19u8; 64];
            let m8_palignr: Vec<u8> = (0..64u8)
                .map(|i| {
                    let q = (i / 16) * 16;
                    let off = (i % 16) + 5;
                    if off < 16 { q + off } else { 64 + q + (off - 16) }
                })
                .collect();
            for mask in [&m8_cross, &m8_inlane_2src, &m8_bcast, &m8_palignr] {
                let s = fb.vec_shuffle(a8, b8, mask);
                acc = mix_vec_hash(&mut fb, acc, s, TypeId::V512_I8);
            }

            // I16 general 2-source cross-lane + pshuflw/pshufhw + pblendw + broadcast + punpck.
            let a16 = load_vec_via_slot(&mut fb, TypeId::V512_I16, &bytes_a);
            let b16 = load_vec_via_slot(&mut fb, TypeId::V512_I16, &bytes_b);
            let m16_cross: Vec<u8> = (0..32u8).map(|i| if i % 2 == 0 { 31 - i } else { 32 + ((i * 7) % 32) }).collect();
            let m16_blend: Vec<u8> = (0..32u8).map(|i| if (i % 8) < 4 { i } else { 32 + i }).collect();
            let m16_low_swap: Vec<u8> = (0..32u8)
                .map(|i| {
                    let base = (i / 8) * 8;
                    let off = i % 8;
                    if off < 4 { base + (3 - off) } else { base + off }
                })
                .collect();
            let m16_hi_swap: Vec<u8> = (0..32u8)
                .map(|i| {
                    let base = (i / 8) * 8;
                    let off = i % 8;
                    if off >= 4 { base + 4 + (7 - off) } else { base + off }
                })
                .collect();
            for mask in [&m16_cross, &m16_blend, &m16_low_swap, &m16_hi_swap] {
                let s = fb.vec_shuffle(a16, b16, mask);
                acc = mix_vec_hash(&mut fb, acc, s, TypeId::V512_I16);
            }

            // I32 / F32: pshufd, movsldup, movshdup, shufps, punpck, broadcast, 2-source cross-lane + zero.
            let a32 = load_vec_via_slot(&mut fb, TypeId::V512_I32, &bytes_a);
            let b32 = load_vec_via_slot(&mut fb, TypeId::V512_I32, &bytes_b);
            let m32_pshufd: Vec<u8> = (0..16u8).map(|i| (i / 4) * 4 + (3 - (i % 4))).collect();
            let m32_sldup: Vec<u8> = (0..16u8).map(|i| (i / 4) * 4 + ((i % 4) & !1)).collect();
            let m32_shdup: Vec<u8> = (0..16u8).map(|i| (i / 4) * 4 + ((i % 4) | 1)).collect();
            let m32_shufps: Vec<u8> = (0..16u8)
                .map(|i| {
                    let base = (i / 4) * 4;
                    match i % 4 {
                        0 => base + 1,
                        1 => base + 3,
                        2 => 16 + base,
                        _ => 16 + base + 2,
                    }
                })
                .collect();
            let m32_cross: Vec<u8> = (0..16u8)
                .map(|i| match i % 4 {
                    0 => 15 - i,
                    1 => 16 + ((i * 5) % 16),
                    2 => 16 + ((15 - i) % 16),
                    _ => (i * 3) % 16,
                })
                .collect();
            for mask in [&m32_pshufd, &m32_sldup, &m32_shdup, &m32_shufps, &m32_cross] {
                let s = fb.vec_shuffle(a32, b32, mask);
                acc = mix_vec_hash(&mut fb, acc, s, TypeId::V512_I32);
            }

            let af32 = fb.cast(Opcode::Bitcast, a32, TypeId::V512_F32);
            let bf32 = fb.cast(Opcode::Bitcast, b32, TypeId::V512_F32);
            let sf32 = fb.vec_shuffle(af32, bf32, &m32_cross);
            acc = mix_vec_hash(&mut fb, acc, sf32, TypeId::V512_F32);

            // I64 / F64: movddup, shufpd, punpcklqdq/hqdq, broadcast, general 2-source cross-lane.
            let a64 = load_vec_via_slot(&mut fb, TypeId::V512_I64, &bytes_a);
            let b64 = load_vec_via_slot(&mut fb, TypeId::V512_I64, &bytes_b);
            let m64_ddup: [u8; 8] = [0, 0, 2, 2, 4, 4, 6, 6];
            let m64_shufpd: [u8; 8] = [1, 8, 3, 10, 5, 12, 7, 14];
            let m64_cross: [u8; 8] = [7, 8, 5, 15, 14, 2, 11, 0];
            for mask in [&m64_ddup[..], &m64_shufpd[..], &m64_cross[..]] {
                let s = fb.vec_shuffle(a64, b64, mask);
                acc = mix_vec_hash(&mut fb, acc, s, TypeId::V512_I64);
            }
            let af64 = fb.cast(Opcode::Bitcast, a64, TypeId::V512_F64);
            let bf64 = fb.cast(Opcode::Bitcast, b64, TypeId::V512_F64);
            let sf64 = fb.vec_shuffle(af64, bf64, &m64_cross);
            acc = mix_vec_hash(&mut fb, acc, sf64, TypeId::V512_F64);

            // V512 MSB_SELECT VecSelect across all integer and FP lanes.
            let sel8 = fb.vec_select(b8, a8, b8, true);
            let sel16 = fb.vec_select(b16, a16, b16, true);
            let sel32 = fb.vec_select(b32, a32, b32, true);
            let sel64 = fb.vec_select(b64, a64, b64, true);
            acc = mix_vec_hash(&mut fb, acc, sel8, TypeId::V512_I8);
            acc = mix_vec_hash(&mut fb, acc, sel16, TypeId::V512_I16);
            acc = mix_vec_hash(&mut fb, acc, sel32, TypeId::V512_I32);
            acc = mix_vec_hash(&mut fb, acc, sel64, TypeId::V512_I64);

            fb.ret(&[acc]);
            fb.finish();
        }
        let module = mb.finish();
        let compiled = compile_checked(&module, &format!("v512_shuffles_{name}"));
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn legalize_preserves_verifier_idempotency_and_interpreter_parity_across_tiers() {
    type ModBuilder = fn(X86_64Features) -> (Module, FuncId);
    let builders: [(&str, ModBuilder); 4] = [
        ("swizzle", |f| build_swizzle_module(f, &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512], None)),
        ("bitwise", |f| build_bitwise_unary_module(f, &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512], None)),
        ("fp_round_fma", |f| build_fp_round_and_fma_module(f, &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512], None)),
        ("casts", |f| build_vec_casts_module(f, None)),
    ];

    for (suite, build) in builders {
        for (tier_name, features) in all_compile_tiers() {
            let (mut module, check_id) = build(features);
            verify_module(&module).expect("original IR must verify");
            let expected = interp_call_i64(&module, check_id, &[]);

            for func in &mut module.functions {
                if needs_legalization(func, features) {
                    legalize_wide_vectors(func, features).unwrap_or_else(|e| {
                        panic!("legalize_wide_vectors failed ({suite}/{tier_name}): {e}")
                    });
                }
                assert!(
                    !needs_legalization(func, features),
                    "needs_legalization not idempotent ({suite}/{tier_name})"
                );
            }
            verify_module(&module).unwrap_or_else(|errs| {
                panic!(
                    "legalized IR failed verify_module ({suite}/{tier_name}): {errs:#?}\n{}",
                    wz_ir::print_module(&module)
                )
            });
            let actual = interp_call_i64(&module, check_id, &[]);
            assert_eq!(
                actual, expected,
                "legalized IR interpreter mismatch ({suite}/{tier_name})"
            );
        }
    }
}

// =============================================================================
// Native Win64 Live Execution Parity Tests (bit-exact vs wz_ir::Interpreter)
// =============================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win64_exec {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use wz_obj::{
        DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
        ObjectOptions, SectionKind, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
    };

    static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn map_linkage(l: Linkage) -> ObjLinkage {
        match l {
            Linkage::Internal | Linkage::Private | Linkage::AvailableExternally => {
                ObjLinkage::Local
            }
            Linkage::External => ObjLinkage::Global,
            Linkage::WeakAny
            | Linkage::WeakOdr
            | Linkage::LinkOnceAny
            | Linkage::LinkOnceOdr => ObjLinkage::Weak,
            Linkage::Common => ObjLinkage::Common,
        }
    }

    fn exec_tiers() -> Vec<(&'static str, X86_64Features)> {
        let mut tiers = vec![("baseline_sse2", X86_64Features::baseline())];
        if std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            tiers.push(("sse41_ssse3", X86_64Features::sse41_ssse3()));
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            tiers.push(("x86_64_v3", X86_64Features::x86_64_v3()));
        }
        tiers
    }

    fn compile_link_and_run(tag: &str, module: &Module) -> i32 {
        let compiled = compile_checked(module, tag);
        let mut next_sym = 1u32;
        let mut func_syms = Vec::with_capacity(module.func_index.len());
        for _ in 0..module.func_index.len() {
            func_syms.push(SymRef(next_sym));
            next_sym += 1;
        }
        let mut data_syms = Vec::with_capacity(module.data_objects.len());
        for _ in 0..module.data_objects.len() {
            data_syms.push(SymRef(next_sym));
            next_sym += 1;
        }

        let mut obj_funcs = Vec::with_capacity(compiled.functions.len());
        for cf in &compiled.functions {
            let ir_f = module.defined_func(cf.func).expect("defined func");
            obj_funcs.push(DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(func_syms[cf.func.index()].0),
                    name: ir_f.name.clone(),
                    linkage: map_linkage(ir_f.meta.linkage),
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: cf.bytes.clone(),
                align: cf.align,
                relocs: cf.relocs.clone(),
                unwind: Some(cf.unwind.clone()),
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
        }

        let mut obj_data: Vec<DataObject> = compiled.const_pools.clone();
        for (idx, d) in module.data_objects.iter().enumerate() {
            obj_data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(data_syms[idx].0),
                    name: d.name.clone(),
                    linkage: map_linkage(d.linkage),
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: d.bytes.clone(),
                zero_fill_len: 0,
                align: d.align.max(1),
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
        }

        let mut extern_symbols = Vec::new();
        for ext in &module.extern_funcs {
            extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(func_syms[ext.id.index()].0),
                name: ext.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
        for helper in &compiled.helper_externs {
            extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(helper.sym.0),
                name: helper.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: if helper.name == "_tls_index" {
                    SymbolKind::Data
                } else {
                    SymbolKind::Function
                },
                weak_import: false,
                verbatim_name: false,
            });
        }

        let obj_mod = ObjectModule {
            target: module.target,
            options: ObjectOptions::default(),
            functions: obj_funcs,
            function_aliases: Vec::new(),
            data: obj_data,
            data_aliases: Vec::new(),
            extern_symbols,
            debug_info: None,
            personality: None,
            retained_symbols: Vec::new(),
            dllexport_symbols: Vec::new(),
            embedded_wzir: None,
        };
        let obj_bytes = wz_obj::write_object(&module.target, &obj_mod, &obj_mod.options)
            .expect("write PE/COFF object");

        let id = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "wz_x86_64_simd_parity_{}_{}_{}",
            tag,
            std::process::id(),
            id
        )));
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).expect("create temp dir");
        let obj_path = dir.0.join("test.obj");
        let exe_path = dir.0.join("test.exe");
        std::fs::write(&obj_path, &obj_bytes).expect("write .obj");

        let link_out = Command::new("link.exe")
            .arg("/NOLOGO")
            .arg("/SUBSYSTEM:CONSOLE")
            .arg("/INCREMENTAL:NO")
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .arg("libcmt.lib")
            .arg("libvcruntime.lib")
            .arg("libucrt.lib")
            .arg("kernel32.lib")
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            link_out.status.success(),
            "link.exe failed for {tag}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );

        let run_out = Command::new(&exe_path).output().expect("execute test.exe");
        run_out
            .status
            .code()
            .expect("process terminated without exit code")
    }

    fn run_parity_suite(
        suite_tag: &str,
        build: impl Fn(X86_64Features, Option<u64>) -> (Module, FuncId),
    ) {
        let (ref_mod, ref_fn) = build(X86_64Features::baseline(), None);
        verify_module(&ref_mod).expect("reference IR must verify");
        let expected = interp_call_i64(&ref_mod, ref_fn, &[]);

        for (tier_name, features) in exec_tiers() {
            let (exec_mod, _) = build(features, Some(expected));
            let tag = format!("{suite_tag}_{tier_name}");
            let code = compile_link_and_run(&tag, &exec_mod);
            assert_eq!(
                code, 0,
                "native Win64 execution parity mismatch for {tag} (expected hash 0x{expected:016x})"
            );
        }
    }

    #[test]
    fn win64_exec_vec_swizzle_v128_v256_v512_parity() {
        run_parity_suite("swizzle", |f, exp| {
            build_swizzle_module(
                f,
                &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
                exp,
            )
        });
    }

    #[test]
    fn win64_exec_vec_bitwise_bswap_bitrev_clz_ctz_popcnt_parity() {
        run_parity_suite("bitwise", |f, exp| {
            build_bitwise_unary_module(
                f,
                &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
                exp,
            )
        });
    }

    #[test]
    fn win64_exec_vec_fp_rounding_and_non_fma_parity() {
        run_parity_suite("fp_round_fma", |f, exp| {
            build_fp_round_and_fma_module(
                f,
                &[IrVecWidth::V128, IrVecWidth::V256, IrVecWidth::V512],
                exp,
            )
        });
    }

    #[test]
    fn win64_exec_vec_casts_zext_sext_and_non_avx_v256_v512_parity() {
        run_parity_suite("casts", build_vec_casts_module);
    }

    #[test]
    fn win64_exec_ptest_and_movemask_parity() {
        run_parity_suite("ptest_movemask", build_ptest_and_movemask_module);
    }
}

/// Builds a module exercising S5 `ptest`/`vptest` (`MKind::VecTestZero`), `VecMovemask`
/// MSB-peeling (`ICmp(Slt, x, 0)` / `ICmp(Sgt, 0, x)`), and scalar-XOR mask inversion
/// (`Not`, `Xor(_, all_ones)`, `ICmp(Ne)` including 32-lane `V256_I8` zero-extension).
fn build_ptest_and_movemask_module(
    features: X86_64Features,
    expected_main: Option<u64>,
) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(target_with(features));
    let check_id = declare_internal(&mut mb, "check_ptest_movemask", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(check_id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let mut acc = fb.const_int(TypeId::I64, 0x51A7_E9C3_B24D_80F1u64 as u128);

        for (w, ty8, ty32, mm_ty8, mm_ty32, all8) in [
            (IrVecWidth::V128, TypeId::V128_I8, TypeId::V128_I32, TypeId::I16, TypeId::I16, 0xFFFFu128),
            (IrVecWidth::V256, TypeId::V256_I8, TypeId::V256_I32, TypeId::I32, TypeId::I16, 0xFFFF_FFFFu128),
        ] {
            let n = w.bytes() as usize;
            let bytes_a: Vec<u8> = (0..n).map(|i| if i % 3 == 0 { 0x80 | (i as u8) } else { (i as u8) & 0x7F }).collect();
            let bytes_b: Vec<u8> = (0..n).map(|i| if i % 5 == 0 { bytes_a[i] } else { bytes_a[i] ^ 0x3C }).collect();
            let bytes_disjoint_a: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { 0x55 } else { 0x0F }).collect();
            let bytes_disjoint_b: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { 0xAA } else { 0xF0 }).collect();
            let mut bytes_overlap_b = bytes_disjoint_b.clone();
            bytes_overlap_b[n - 1] |= 0x01;
            let bytes_zero = vec![0u8; n];
            let bytes_ones = vec![0xFFu8; n];

            let va = load_vec_via_slot(&mut fb, ty8, &bytes_a);
            let vb = load_vec_via_slot(&mut fb, ty8, &bytes_b);
            let vda = load_vec_via_slot(&mut fb, ty8, &bytes_disjoint_a);
            let vdb = load_vec_via_slot(&mut fb, ty8, &bytes_disjoint_b);
            let vob = load_vec_via_slot(&mut fb, ty8, &bytes_overlap_b);
            let vz = load_vec_via_slot(&mut fb, ty8, &bytes_zero);
            let z_const = fb.const_zero(ty8);
            let ones_const = fb.const_vec(ty8, &bytes_ones);

            // 1. MSB peel: `VecMovemask(ICmp(Slt, va, 0))` and `VecMovemask(ICmp(Sgt, 0, vb))`.
            let slt_a = fb.icmp(ICmpPred::Slt, va, z_const);
            let mm_slt = fb.vec_movemask(slt_a, mm_ty8);
            let mm_slt64 = fb.cast(Opcode::ZExt, mm_slt, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_slt64);

            let sgt_b = fb.icmp(ICmpPred::Sgt, z_const, vb);
            let mm_sgt = fb.vec_movemask(sgt_b, mm_ty8);
            let mm_sgt64 = fb.cast(Opcode::ZExt, mm_sgt, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_sgt64);

            // 2. Scalar-XOR inversion: `Not`, `Xor(_, all_ones)`, `ICmp(Ne)`.
            let not_a = fb.unop(Opcode::Not, InstFlags::NONE, va);
            let mm_not = fb.vec_movemask(not_a, mm_ty8);
            let mm_not64 = fb.cast(Opcode::ZExt, mm_not, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_not64);

            let xor_b = fb.binop(Opcode::Xor, InstFlags::NONE, vb, ones_const);
            let mm_xor = fb.vec_movemask(xor_b, mm_ty8);
            let mm_xor64 = fb.cast(Opcode::ZExt, mm_xor, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_xor64);

            let ne_ab = fb.icmp(ICmpPred::Ne, va, vb);
            let mm_ne = fb.vec_movemask(ne_ab, mm_ty8);
            let mm_ne64 = fb.cast(Opcode::ZExt, mm_ne, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_ne64);

            // Also test I32 lanes (4 or 8 lanes) for MSB peel + scalar-XOR inversion.
            let va32 = fb.cast(Opcode::Bitcast, va, ty32);
            let vb32 = fb.cast(Opcode::Bitcast, vb, ty32);
            let z32 = fb.const_zero(ty32);
            let slt32 = fb.icmp(ICmpPred::Slt, va32, z32);
            let mm_slt32 = fb.vec_movemask(slt32, mm_ty32);
            let mm_slt32_64 = fb.cast(Opcode::ZExt, mm_slt32, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_slt32_64);

            let ne32 = fb.icmp(ICmpPred::Ne, va32, vb32);
            let mm_ne32 = fb.vec_movemask(ne32, mm_ty32);
            let mm_ne32_64 = fb.cast(Opcode::ZExt, mm_ne32, TypeId::I64);
            acc = mix_i64_hash(&mut fb, acc, mm_ne32_64);

            // 3. `VecTestZero` Case A: `Eq(x, 0) == ALL_LANES` & `Ne(x, 0) == 0` (direct + And peel + ZExt).
            let c_all = fb.const_int(mm_ty8, all8);
            let c_zero = fb.const_int(mm_ty8, 0);
            let c_zero64 = fb.const_int(TypeId::I64, 0);
            let t_val = fb.const_int(TypeId::I64, 0x1111_2222);
            let f_val = fb.const_int(TypeId::I64, 0x3333_4444);

            // Direct zero vs non-zero (standalone ICmp + Select).
            for cand in [vz, va] {
                let eq0 = fb.icmp(ICmpPred::Eq, cand, z_const);
                let mm = fb.vec_movemask(eq0, mm_ty8);
                let is_all_z = fb.icmp(ICmpPred::Eq, mm, c_all);
                let b64 = fb.cast(Opcode::ZExt, is_all_z, TypeId::I64);
                acc = mix_i64_hash(&mut fb, acc, b64);

                let ne0 = fb.icmp(ICmpPred::Ne, cand, z_const);
                let mm2 = fb.vec_movemask(ne0, mm_ty8);
                let mm2_64 = fb.cast(Opcode::ZExt, mm2, TypeId::I64);
                let any_nz = fb.icmp(ICmpPred::Ne, mm2_64, c_zero64);
                let sel = fb.select(any_nz, t_val, f_val);
                acc = mix_i64_hash(&mut fb, acc, sel);
            }

            // Case A with `And(a, b)` peel (disjoint -> ZF=1, overlapping -> ZF=0) + Branch fusion.
            for rhs in [vdb, vob] {
                let and_v = fb.binop(Opcode::And, InstFlags::NONE, vda, rhs);
                let eq0 = fb.icmp(ICmpPred::Eq, and_v, z_const);
                let mm = fb.vec_movemask(eq0, mm_ty8);
                let is_zero = fb.icmp(ICmpPred::Eq, mm, c_all);
                let bb_t = fb.create_block();
                let bb_f = fb.create_block();
                let bb_m = fb.create_block();
                fb.branch(is_zero, bb_t, bb_f);
                fb.switch_to_block(bb_t);
                let vt = fb.const_int(TypeId::I64, 0xAAAA_0001);
                fb.jump(bb_m);
                fb.switch_to_block(bb_f);
                let vf = fb.const_int(TypeId::I64, 0xBBBB_0002);
                fb.jump(bb_m);
                fb.switch_to_block(bb_m);
                let (_, pv) = fb.phi(TypeId::I64, &[(bb_t, vt), (bb_f, vf)]);
                acc = mix_i64_hash(&mut fb, acc, pv);
            }

            // 4. `VecTestZero` Case B: `VecMovemask(And(m1, m2)) == 0` for all-bits masks.
            let m_eq_ab = fb.icmp(ICmpPred::Eq, va, vb);
            let m_ne_ab = fb.icmp(ICmpPred::Ne, va, vb);
            let m_eq_aa = fb.icmp(ICmpPred::Eq, va, va);
            for (m1, m2) in [(m_eq_ab, m_ne_ab), (m_eq_ab, m_eq_aa)] {
                let both = fb.binop(Opcode::And, InstFlags::NONE, m1, m2);
                let mm = fb.vec_movemask(both, mm_ty8);
                let none_set = fb.icmp(ICmpPred::Eq, mm, c_zero);
                let sel = fb.select(none_set, t_val, f_val);
                acc = mix_i64_hash(&mut fb, acc, sel);
            }
        }

        fb.ret(&[acc]);
        fb.finish();
    }

    if let Some(exp) = expected_main {
        add_main_checker(&mut mb, check_id, exp);
    }
    (mb.finish(), check_id)
}

#[test]
fn all_tiers_compile_ptest_and_movemask_and_skip_xmm15_save() {
    for (tier_name, features) in all_compile_tiers() {
        let (module, _) = build_ptest_and_movemask_module(features, None);
        let compiled = compile_checked(&module, &format!("ptest_movemask_{tier_name}"));
        let bytes = &compiled.functions[0].bytes;
        assert!(!bytes.is_empty());
        if tier_name == "sse41_ssse3" {
            // SSE4.1 `ptest`: `66 [REX] 0F 38 17`
            let has_ptest = bytes.windows(4).any(|w| w == [0x66, 0x0F, 0x38, 0x17])
                || bytes
                    .windows(5)
                    .any(|w| w[0] == 0x66 && (w[1] & 0xF0) == 0x40 && w[2..] == [0x0F, 0x38, 0x17]);
            assert!(has_ptest, "expected SSE4.1 ptest encoding in {tier_name}");
        }
        if tier_name == "x86_64_v3" {
            // VEX 3-byte `vptest`: `C4 [RXB+map2(0x02)] [W0 vvvv=1111 L pp=01] 17`
            let has_vptest = bytes
                .windows(4)
                .any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x7B) == 0x79 && w[3] == 0x17);
            assert!(has_vptest, "expected AVX/AVX2 vptest encoding in {tier_name}");
        }
    }

    // Verify a pure Win64 AVX2 `vptest` + `VecMovemask(ICmp(Ne))` function saves zero XMM regs.
    let mut mb = ModuleBuilder::new(target_with(X86_64Features::x86_64_v3()));
    let fid = declare_internal(&mut mb, "pure_vptest_leaf", vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let a = fb.load(p0, TypeId::V256_I8, 1);
        let b = fb.load(p1, TypeId::V256_I8, 1);
        let zero = fb.const_zero(TypeId::V256_I8);
        let and_v = fb.binop(Opcode::And, InstFlags::NONE, a, b);
        let eq0 = fb.icmp(ICmpPred::Eq, and_v, zero);
        let mm = fb.vec_movemask(eq0, TypeId::I32);
        let all32 = fb.const_int(TypeId::I32, 0xFFFF_FFFF);
        let cond = fb.icmp(ICmpPred::Eq, mm, all32);
        let ne = fb.icmp(ICmpPred::Ne, a, b);
        let mm_ne = fb.vec_movemask(ne, TypeId::I32);
        let mm_ne64 = fb.cast(Opcode::ZExt, mm_ne, TypeId::I64);
        let z64 = fb.const_int(TypeId::I64, 0);
        let res = fb.select(cond, z64, mm_ne64);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let compiled = compile_checked(&module, "pure_vptest_leaf_v3");
    let unwind = &compiled.functions[0].unwind;
    let has_xmm_save = matches!(
        unwind,
        wz_obj::UnwindRecord::Win64Unwind { codes, .. }
            if codes.iter().any(|op| matches!(
                op,
                wz_obj::Win64UnwindCode::SaveXmm128 { .. }
                    | wz_obj::Win64UnwindCode::SaveXmm128Far { .. }
            ))
    );
    assert!(
        !has_xmm_save,
        "pure vptest + VecMovemask(Ne) leaf must NOT save xmm15 (or any XMM) on Win64: {unwind:?}"
    );
}
