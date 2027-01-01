use wz_ir::{
    DataSection, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, LaneType, Module,
    ModuleBuilder, Opcode, TargetSpec, TypeId, VecWidth, verify_module,
};
use wz_target::{CallingConv, CpuFeatures, OptLevel, X86_64Features};

use super::*;
use crate::pipeline::{AnalysisCache, FunctionAnalysisCache, OptPipelineConfig};

fn x86_portable_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn func_has_inst(m: &Module, fn_name: &str, pred: impl Fn(&Function, &Inst) -> bool) -> bool {
    let f = m
        .functions
        .iter()
        .find(|f| f.name == fn_name)
        .unwrap_or_else(|| panic!("missing function {fn_name}"));
    f.insts.iter().any(|inst| pred(f, inst))
}

fn run_mv_then_simd(m: &mut Module, cfg: &OptPipelineConfig) -> PreservedAnalyses {
    let mut analyses = AnalysisCache::new();
    let mv_pres = MultiversionX86SimdLoopsPass
        .run(m, cfg, &mut analyses, None)
        .unwrap();
    let n_funcs = m.functions.len();
    for idx in 0..n_funcs {
        let mut fc = FunctionAnalysisCache::new();
        let mut f = m.functions[idx].clone();
        SimdLoopVecPass
            .run(&mut f, Some(m), cfg, &mut fc)
            .unwrap();
        m.functions[idx] = f;
    }
    mv_pres
}

#[test]
fn multiversion_simd_loops_clones_wide_reduce_to_v3_and_keeps_sse2_fallback() {
    let target = x86_portable_target();
    let vs: Vec<i16> = (0..128).map(|i| ((i * 37) % 600) as i16 - 200).collect();
    let ws: Vec<i16> = (0..128).map(|i| ((i * 19) % 240) as i16 - 120).collect();

    let mut mb = ModuleBuilder::new(target);
    let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
    let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&ws));
    let k = mb.declare_function(
        "screlu_eval",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let vp = fb.param(0);
        let wp = fb.param(1);
        let len = fb.param(2);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let s0 = fb.const_int(TypeId::I32, 0);
        let lo = fb.const_int(TypeId::I16, 0);
        let hi = fb.const_int(TypeId::I16, 255);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pv = fb.ptr_offset(vp, off);
        let vv = fb.load(pv, TypeId::I16, 2);
        let pw = fb.ptr_offset(wp, off);
        let wv = fb.load(pw, TypeId::I16, 2);
        let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
        let t_hi = fb.select(c_hi, vv, hi);
        let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
        let x = fb.select(c_lo, lo, t_hi);
        let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
        let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
        let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.add_phi_incoming(acc_id, body, acc_next);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pv = fb.addr_of_data(d_v);
        let pw = fb.addr_of_data(d_w);
        let cn = fb.const_int(TypeId::I64, 128);
        let r = fb.call(k, &[pv, pw, cn], TypeId::I32, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let mut m = mb.finish();
    let expected = wz_ir::Interpreter::new(&m, InterpConfig::default())
        .run(entry, &[])
        .unwrap()
        .status;

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let pres = run_mv_then_simd(&mut m, &cfg);
    assert_ne!(pres, PreservedAnalyses::ALL);
    verify_module(&m).expect("verify_module clean");

    // Shared CPUID state + probe created, `.__wz_v3` clone created, NO `.__wz_v2` clone!
    assert!(m.data_objects.iter().any(|d| d.name == V3_STATE_NAME));
    assert!(m.functions.iter().any(|f| f.name == V3_PROBE_NAME));
    assert!(m.functions.iter().any(|f| f.name == "screlu_eval.__wz_v3"));
    assert!(!m.functions.iter().any(|f| f.name == "screlu_eval.__wz_v2"));

    // `.__wz_v3` clone has AVX2 `V256(I32)` `VecSDot` and `x86_64_v3` features.
    let v3_fn = m
        .functions
        .iter()
        .find(|f| f.name == "screlu_eval.__wz_v3")
        .unwrap();
    assert!(matches!(
        v3_fn.meta.target_features,
        CpuFeatures::X86_64(f) if f.supports_avx2()
    ));
    assert!(func_has_inst(&m, "screlu_eval.__wz_v3", |f, inst| {
        inst.op == Opcode::VecSDot
            && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
    }));

    // Outlined `.__wz_v1` fallback has SSE2 `V128(I32)` `VecSDot` (and no `V256`), while
    // the public entry `screlu_eval` is a frameless 3-block `TailCall` dispatcher thunk.
    assert!(func_has_inst(&m, "screlu_eval.__wz_v1", |f, inst| {
        inst.op == Opcode::VecSDot
            && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
    }));
    assert!(!func_has_inst(&m, "screlu_eval.__wz_v1", |f, inst| {
        inst.result.is_valid()
            && f.value_type(inst.result)
                .and_then(|t| t.vec_info())
                .is_some_and(|(w, _, _)| w == VecWidth::V256)
    }));
    let thunk = m.functions.iter().find(|f| f.name == "screlu_eval").unwrap();
    assert_eq!(thunk.blocks.len(), 3, "entry thunk must be 3-block fast dispatcher");
    assert!(thunk.insts.iter().any(|i| i.op == Opcode::TailCall));
    assert!(!thunk.insts.iter().any(|i| i.op == Opcode::Call));

    // Interpreter executes baseline fallback path (`probe -> 1`) bit-exact!
    let got_sse2 = wz_ir::Interpreter::new(&m, InterpConfig::default())
        .run(entry, &[])
        .unwrap()
        .status;
    assert_eq!(got_sse2, expected);

    // Also execute via the `x86-64-v3` dispatch path by seeding `__wz_x86_64_v3_state = 3`!
    let mut m_v3 = m.clone();
    let state_obj = m_v3
        .data_objects
        .iter_mut()
        .find(|d| d.name == V3_STATE_NAME)
        .unwrap();
    state_obj.bytes = 3u32.to_le_bytes().to_vec();
    let got_v3 = wz_ir::Interpreter::new(&m_v3, InterpConfig::default())
        .run(entry, &[])
        .unwrap()
        .status;
    assert_eq!(got_v3, expected);
}

#[test]
fn multiversion_simd_loops_clones_elem_map_and_skips_static_avx2() {
    let target = x86_portable_target();
    let a: Vec<i16> = (0..96).map(|i| (i * 5 - 100) as i16).collect();
    let b: Vec<i16> = (0..96).map(|i| (i * 3 + 7) as i16).collect();
    let dst = vec![0i16; 96];

    let mut mb = ModuleBuilder::new(target);
    let d_dst = mb.add_data("dst", 2, DataSection::Data, i16_bytes(&dst));
    let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
    let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&b));
    let k = mb.declare_function(
        "vec_add",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dp = fb.param(0);
        let ap = fb.param(1);
        let bp = fb.param(2);
        let len = fb.param(3);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pa = fb.ptr_offset(ap, off);
        let va = fb.load(pa, TypeId::I16, 2);
        let pb = fb.ptr_offset(bp, off);
        let vb = fb.load(pb, TypeId::I16, 2);
        let s = fb.binop(Opcode::Add, InstFlags::NONE, va, vb);
        let pd = fb.ptr_offset(dp, off);
        fb.store(pd, s, 2);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I16], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pd = fb.addr_of_data(d_dst);
        let pa = fb.addr_of_data(d_a);
        let pb = fb.addr_of_data(d_b);
        let cn = fb.const_int(TypeId::I64, 96);
        let _ = fb.call(k, &[pd, pa, pb, cn], TypeId::VOID, None, None);
        let c95 = fb.const_int(TypeId::I64, 95 * 2);
        let p95 = fb.ptr_offset(pd, c95);
        let last = fb.load(p95, TypeId::I16, 2);
        fb.ret(&[last]);
        fb.finish();
    }
    let orig_m = mb.finish();

    // 1. Portable baseline x86-64: clones `vec_add.__wz_v3` (V256) + keeps `vec_add` (V128).
    let mut m = orig_m.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let pres = run_mv_then_simd(&mut m, &cfg);
    assert_ne!(pres, PreservedAnalyses::ALL);
    verify_module(&m).expect("verify_module clean");
    assert!(func_has_inst(&m, "vec_add.__wz_v3", |f, inst| {
        inst.op == Opcode::Add
            && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
    }));
    assert!(func_has_inst(&m, "vec_add.__wz_v1", |f, inst| {
        inst.op == Opcode::Add
            && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I16))
    }));
    assert!(func_has_inst(&m, "vec_add", |_f, inst| inst.op == Opcode::TailCall));
    assert!(!func_has_inst(&m, "vec_add", |_f, inst| inst.op == Opcode::Call));
    let res = wz_ir::Interpreter::new(&m, InterpConfig::default())
        .run(entry, &[])
        .unwrap()
        .status;
    assert_eq!(
        res,
        InterpStatus::Returned(vec![InterpValue::int(
            a[95].wrapping_add(b[95]) as u16 as u128,
            16
        )])
    );

    // 2. Static AVX2 target: `MultiversionX86SimdLoopsPass` must be a complete no-op.
    let mut avx2_target = target;
    avx2_target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    let mut m_static = orig_m;
    m_static.target = avx2_target;
    let cfg_static = OptPipelineConfig::for_level(OptLevel::Aggressive, avx2_target);
    let mut analyses = AnalysisCache::new();
    let p_static = MultiversionX86SimdLoopsPass
        .run(&mut m_static, &cfg_static, &mut analyses, None)
        .unwrap();
    assert_eq!(p_static, PreservedAnalyses::ALL);
    assert!(
        !m_static
            .functions
            .iter()
            .any(|f| f.name.ends_with(V3_FUNC_SUFFIX))
    );
}

#[test]
fn multiversion_simd_loops_upgrades_preexisting_v3_clone_without_double_cloning() {
    let target = x86_portable_target();
    let mut mb = ModuleBuilder::new(target);
    let k = mb.declare_function(
        "mixed.__wz_v3",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dp = fb.param(0);
        let sp = fb.param(1);
        let len = fb.param(2);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c7 = fb.const_int(TypeId::I16, 7);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let ps = fb.ptr_offset(sp, off);
        let v = fb.load(ps, TypeId::I16, 2);
        let r = fb.binop(Opcode::Add, InstFlags::NONE, v, c7);
        let pd = fb.ptr_offset(dp, off);
        fb.store(pd, r, 2);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.functions[0].meta.target_features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut analyses = AnalysisCache::new();
    let pres = MultiversionX86SimdLoopsPass
        .run(&mut m, &cfg, &mut analyses, None)
        .unwrap();
    assert_ne!(pres, PreservedAnalyses::ALL);
    verify_module(&m).expect("verify_module clean");
    assert_eq!(
        m.functions.len(),
        1,
        "must upgrade in-place without double-cloning"
    );
    assert!(func_has_inst(&m, "mixed.__wz_v3", |f, inst| {
        inst.op == Opcode::Add
            && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
    }));
}

#[test]
fn multiversion_simd_loops_supports_two_return_scalar_pairs_with_few_and_many_params() {
    let target = x86_portable_target();
    let vs: Vec<i16> = (0..128).map(|i| ((i * 37) % 600) as i16 - 200).collect();
    let w0s: Vec<i16> = (0..128).map(|i| ((i * 19) % 240) as i16 - 120).collect();
    let w1s: Vec<i16> = (0..128).map(|i| ((i * 23) % 240) as i16 - 110).collect();

    // Test both <= 6 params (4 params) and > 6 params (7 params: extra biases b0, b1, scale).
    for &(extra_params, fn_name) in &[(false, "eval_pair_4p"), (true, "eval_pair_7p")] {
        let mut mb = ModuleBuilder::new(target);
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0s));
        let d_w1 = mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(&w1s));
        let params = if extra_params {
            vec![
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::I64,
                TypeId::I32,
                TypeId::I32,
                TypeId::I32,
            ]
        } else {
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64]
        };
        let k = mb.declare_function(
            fn_name,
            params,
            vec![TypeId::I32, TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let w0p = fb.param(1);
            let w1p = fb.param(2);
            let len = fb.param(3);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let s0 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (a0_id, a0) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let (a1_id, a1) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let pw0 = fb.ptr_offset(w0p, off);
            let wv0 = fb.load(pw0, TypeId::I16, 2);
            let pw1 = fb.ptr_offset(w1p, off);
            let wv1 = fb.load(pw1, TypeId::I16, 2);
            let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
            let t_hi = fb.select(c_hi, vv, hi);
            let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
            let x = fb.select(c_lo, lo, t_hi);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let xw0 = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv0);
            let xw0_32 = fb.cast(Opcode::SExt, xw0, TypeId::I32);
            let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xw0_32, x32);
            let a0_next = fb.binop(Opcode::Add, InstFlags::NONE, a0, p0);
            let xw1 = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv1);
            let xw1_32 = fb.cast(Opcode::SExt, xw1, TypeId::I32);
            let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xw1_32, x32);
            let a1_next = fb.binop(Opcode::Add, InstFlags::NONE, a1, p1);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(a0_id, body, a0_next);
            fb.add_phi_incoming(a1_id, body, a1_next);
            fb.switch_to_block(exit);
            if extra_params {
                let b0 = fb.param(4);
                let b1 = fb.param(5);
                let sc = fb.param(6);
                let r0 = fb.binop(Opcode::Add, InstFlags::NONE, a0, b0);
                let r1_add = fb.binop(Opcode::Add, InstFlags::NONE, a1, b1);
                let r1 = fb.binop(Opcode::Xor, InstFlags::NONE, r1_add, sc);
                fb.ret(&[r0, r1]);
            } else {
                fb.ret(&[a0, a1]);
            }
            fb.finish();
        }

        let entry = mb.declare_function(
            "main",
            vec![],
            vec![TypeId::I32, TypeId::I32],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pw0 = fb.addr_of_data(d_w0);
            let pw1 = fb.addr_of_data(d_w1);
            let cn = fb.const_int(TypeId::I64, 128);
            let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32).unwrap();
            let args = if extra_params {
                let b0 = fb.const_int(TypeId::I32, 13);
                let b1 = fb.const_int(TypeId::I32, 29);
                let sc = fb.const_int(TypeId::I32, 0x55aa);
                vec![pv, pw0, pw1, cn, b0, b1, sc]
            } else {
                vec![pv, pw0, pw1, cn]
            };
            let pair = fb.call(k, &args, pair_ty, None, None).unwrap();
            let r0 = fb.extract_result(pair, 0);
            let r1 = fb.extract_result(pair, 1);
            fb.ret(&[r0, r1]);
            fb.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).expect("initial 2-return module verifies");
        let expected = wz_ir::Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let pres = run_mv_then_simd(&mut m, &cfg);
        assert_ne!(pres, PreservedAnalyses::ALL);
        verify_module(&m).expect("2-return multiversioned module must verify");

        let v3_name = format!("{fn_name}{V3_FUNC_SUFFIX}");
        assert!(m.functions.iter().any(|f| f.name == v3_name));
        assert!(func_has_inst(&m, &v3_name, |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
        }));
        let v1_name = format!("{fn_name}{V1_FUNC_SUFFIX}");
        assert!(func_has_inst(&m, &v1_name, |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
        }));
        if extra_params {
            assert!(func_has_inst(&m, fn_name, |_f, inst| {
                inst.op == Opcode::ExtractResult
            }));
        } else {
            assert!(func_has_inst(&m, fn_name, |_f, inst| {
                inst.op == Opcode::TailCall
            }));
        }

        // SSE2 fallback path (`probe -> 1`) matches bit-exact `(r0, r1)`.
        let got_sse2 = wz_ir::Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;
        assert_eq!(got_sse2, expected, "{fn_name} SSE2 mismatch");

        // `x86-64-v3` AVX2 dispatched path (`state = 3`) matches bit-exact `(r0, r1)`.
        let mut m_v3 = m.clone();
        m_v3.data_objects
            .iter_mut()
            .find(|d| d.name == V3_STATE_NAME)
            .unwrap()
            .bytes = 3u32.to_le_bytes().to_vec();
        let got_v3 = wz_ir::Interpreter::new(&m_v3, InterpConfig::default())
            .run(entry, &[])
            .unwrap()
            .status;
        assert_eq!(got_v3, expected, "{fn_name} AVX2 v3 dispatch mismatch");
    }
}

#[test]
fn multiversion_v3_clone_skips_dead_avx2_scalar_tail_for_aligned_length() {
    let mut target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::baseline());
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function_with_meta(
        "dot_u8_aligned32",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::C,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let pa = fb.param(0);
        let pb = fb.param(1);
        let blocks = fb.param(2);
        let sh5 = fb.const_int(TypeId::I64, 5);
        let n = fb.binop(Opcode::Shl, InstFlags::NONE, blocks, sh5); // `n = blocks * 32`: guaranteed 32-byte aligned!
        let zero64 = fb.const_int(TypeId::I64, 0);
        let one64 = fb.const_int(TypeId::I64, 1);
        let zero32 = fb.const_int(TypeId::I32, 0);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero64)]);
        let (s_phi, s) = fb.phi(TypeId::I32, &[(entry, zero32)]);
        let cond = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let a_ptr = fb.ptr_offset(pa, i);
        let b_ptr = fb.ptr_offset(pb, i);
        let a8 = fb.load(a_ptr, TypeId::I8, 1);
        let b8 = fb.load(b_ptr, TypeId::I8, 1);
        let a32 = fb.cast(Opcode::ZExt, a8, TypeId::I32);
        let b32 = fb.cast(Opcode::ZExt, b8, TypeId::I32);
        let prod = fb.mul(a32, b32);
        let s_next = fb.add(s, prod);
        let i_next = fb.add(i, one64);
        fb.add_phi_incoming(i_phi, body, i_next);
        fb.add_phi_incoming(s_phi, body, s_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        fb.ret(&[s]);
        fb.finish();
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let mut analyses = AnalysisCache::new();
    let preserved = MultiversionX86Pass
        .run(&mut module, &cfg, &mut analyses, None)
        .unwrap();
    assert_eq!(preserved, PreservedAnalyses::NONE);
    verify_module(&module).expect("multiversioned module must verify");

    let v3_fn = module
        .functions
        .iter()
        .find(|f| f.name == "dot_u8_aligned32.__wz_v3")
        .expect("x86-64-v3 clone must be created");
    // Vectorized AVX2 body uses `VecUDot` and has NO scalar `Mul` remaining because the
    // dead scalar tail loop was statically pruned!
    assert!(
        v3_fn.insts.iter().any(|i| i.op == Opcode::VecUDot),
        "v3 clone must contain VecUDot"
    );
    let reachable_scalar_muls = (0..v3_fn.blocks.len())
        .flat_map(|bi| v3_fn.block_insts(BlockId::from_usize(bi)))
        .filter(|&iid| v3_fn.insts[iid.index()].op == Opcode::Mul)
        .count();
    assert_eq!(
        reachable_scalar_muls,
        0,
        "v3 clone must eliminate the dead scalar tail loop when trip count is 32-byte aligned:\n{}",
        wz_ir::print_function(&module, v3_fn)
    );
}

#[test]
fn multiversion_win64_two_return_seh_emits_frameless_tailcall_thunk() {
    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(X86_64Features::baseline());
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    let mut mb = ModuleBuilder::new(target);
    let panic_fn = mb.declare_extern(
        "rust_panic_stub",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );
    let fid = mb.declare_function_with_meta(
        "win64_seh_pair",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Rust,
        ),
        FunctionMeta::new(target.features),
    );
    {
        let mut fb = mb.build_function(fid);
        let p = fb.param(0);
        let len = fb.param(1);
        let entry = fb.create_block();
        let cold_panic = fb.create_block();
        let pre = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        let cleanup = fb.create_block();

        fb.switch_to_block(entry);
        let z = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let is_zero = fb.icmp(ICmpPred::Eq, len, z);
        fb.branch(is_zero, cold_panic, pre);

        fb.switch_to_block(cold_panic);
        fb.invoke(panic_fn, &[], TypeId::VOID, exit, cleanup, None, None);

        fb.switch_to_block(cleanup);
        let (_, pad) = fb.cleanup_pad(None, &[]);
        fb.cleanup_ret(pad, None);

        fb.switch_to_block(pre);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (ip, iv) = fb.phi(TypeId::I64, &[(pre, z)]);
        let (sp, sum) = fb.phi(TypeId::I64, &[(pre, z)]);
        let more = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(more, body, exit);

        fb.switch_to_block(body);
        let bp = fb.ptr_offset(p, iv);
        let bv = fb.load(bp, TypeId::I8, 1);
        let b64 = fb.cast(Opcode::ZExt, bv, TypeId::I64);
        let sum_next = fb.add(sum, b64);
        let iv_next = fb.add(iv, one);
        fb.add_phi_incoming(ip, body, iv_next);
        fb.add_phi_incoming(sp, body, sum_next);
        fb.jump(hdr);

        fb.switch_to_block(exit);
        let (_, out_sum) = fb.phi(TypeId::I64, &[(hdr, sum), (cold_panic, z)]);
        fb.ret(&[out_sum, len]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).expect("initial Win64 SEH module must verify");

    let mut analyses = AnalysisCache::new();
    let pres = MultiversionX86Pass
        .run(&mut module, &cfg, &mut analyses, None)
        .unwrap();
    assert_eq!(pres, PreservedAnalyses::NONE);
    verify_module(&module).expect("multiversioned Win64 SEH module must verify");

    let thunk = module
        .functions
        .iter()
        .find(|f| f.name == "win64_seh_pair")
        .expect("entry thunk exists");
    assert_eq!(thunk.blocks.len(), 3);
    assert!(
        thunk.insts.iter().any(|i| i.op == Opcode::TailCall),
        "Win64 2-return SEH entry thunk must tail-call v3/v1"
    );
    assert!(
        !thunk.insts.iter().any(|i| matches!(
            i.op,
            Opcode::Call | Opcode::Invoke | Opcode::CleanupPad | Opcode::CleanupRet
        )),
        "entry thunk must contain zero calls or EH instructions"
    );
    assert!(module.functions.iter().any(|f| f.name == "win64_seh_pair.__wz_v1"));
    assert!(module.functions.iter().any(|f| f.name == "win64_seh_pair.__wz_v3"));
}
