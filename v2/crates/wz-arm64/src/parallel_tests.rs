use super::*;
use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
use wz_target::{CallingConv, TargetSpec};

fn build_32_func_arm64_module() -> Module {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let mut fids = Vec::with_capacity(32);
    for i in 0..32usize {
        let fid = mb.declare_function(
            format!("f_{i}"),
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        fids.push(fid);
    }
    for (i, &fid) in fids.iter().enumerate() {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let then_bb = fb.create_block();
        let else_bb = fb.create_block();
        let merge = fb.create_block();

        fb.switch_to_block(entry);
        let mut acc = fb.param(0);
        let b = fb.param(1);
        // Vary instruction counts across functions to exercise LPT scheduling and >4096 total insts.
        let steps = 24 + (i % 5) * 6;
        for step in 0..steps {
            let c = fb.const_int(
                TypeId::I64,
                ((i as u64 * 17) + (step as u64 * 3) + 1) as u128,
            );
            let tmp = fb.add(acc, c);
            let shifted = fb.binop(Opcode::Xor, InstFlags::NONE, tmp, b);
            acc = fb.sub(shifted, c);
        }
        let cond = fb.icmp(ICmpPred::Slt, acc, b);
        fb.branch(cond, then_bb, else_bb);

        fb.switch_to_block(then_bb);
        let v1 = fb.mul(acc, b);
        let v1_next = if i > 0 {
            let prev = fids[i - 1];
            fb.call(prev, &[v1, b], TypeId::I64, None, None)
                .expect("call returns i64")
        } else {
            v1
        };
        fb.jump(merge);

        fb.switch_to_block(else_bb);
        let v2 = fb.add(acc, b);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let (_, out) = fb.phi(TypeId::I64, &[(then_bb, v1_next), (else_bb, v2)]);
        fb.ret(&[out]);
        fb.finish();
    }
    mb.finish()
}

#[test]
fn parallel_compile_module_is_byte_identical_to_single_thread() {
    let module = build_32_func_arm64_module();
    let total_insts: usize = module.functions.iter().map(|f| f.insts.len()).sum();
    assert_eq!(module.functions.len(), 32);
    assert!(
        total_insts >= 4096,
        "test module must exceed parallel gate (got {total_insts} insts)"
    );

    let func_syms: Vec<SymRef> = (0..module.func_index.len())
        .map(|i| SymRef(i as u32))
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: true,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: true,
    };

    let seq = compile_module(&module, &ctx).expect("1-thread compile must succeed");
    let par4 = compile_module_with_threads(&module, &ctx, 4)
        .expect("4-thread compile must succeed");
    let par8 = compile_module_with_threads(&module, &ctx, 8)
        .expect("8-thread compile must succeed");

    for par in [&par4, &par8] {
        assert_eq!(seq.functions.len(), par.functions.len());
        assert_eq!(seq.helper_externs, par.helper_externs);
        assert_eq!(seq.outlined_functions.len(), par.outlined_functions.len());
        for (a, b) in seq.functions.iter().zip(par.functions.iter()) {
            assert_eq!(a.func, b.func);
            assert_eq!(a.bytes, b.bytes);
            assert_eq!(a.relocs, b.relocs);
            assert_eq!(a.align, b.align);
            assert_eq!(a.unwind, b.unwind);
            assert_eq!(a.inst_offsets, b.inst_offsets);
        }
        for (a, b) in seq
            .outlined_functions
            .iter()
            .zip(par.outlined_functions.iter())
        {
            assert_eq!(a.sym, b.sym);
            assert_eq!(a.name, b.name);
            assert_eq!(a.bytes, b.bytes);
            assert_eq!(a.relocs, b.relocs);
            assert_eq!(a.align, b.align);
            assert_eq!(a.unwind, b.unwind);
        }
    }
}

#[test]
fn o0_fast_regalloc_and_debug_anchors_verify_cleanly() {
    let module = build_32_func_arm64_module();
    let func_syms: Vec<SymRef> = (0..module.func_index.len())
        .map(|i| SymRef(i as u32))
        .collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: true,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 4,
        outline_size_opt: false,
    };
    let compiled = compile_module(&module, &ctx).expect("O0 arm64 compile must succeed");
    assert_eq!(compiled.functions.len(), 32);
    for cf in &compiled.functions {
        assert!(cf.bytes.len() >= 4);
        assert!(
            !cf.inst_offsets.is_empty(),
            "expected debug inst_offsets at -O0"
        );
        // Offsets must be strictly increasing (deduplicated consecutive offsets).
        assert!(
            cf.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
            "debug offsets must be strictly increasing: {:?}",
            cf.inst_offsets
        );
    }
}

#[test]
fn cold_tail_outlining_runs_at_o2_and_o3_and_skips_mono_cache_hits() {
    use wz_ir::{FunctionMeta, Signature};
    use wz_obj::{UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_FRAME, UNWIND_ARM64_MODE_MASK};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let panic_ext = mb.declare_extern(
        "panic_helper",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
    );
    let work_ext = mb.declare_extern(
        "work_helper",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );

    let build_panic_fn = |mb: &mut ModuleBuilder, name: &str| {
        let fid = mb.declare_function(
            name,
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let panic_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let (a, b) = (fb.param(0), fb.param(1));
        // Keep entry non-shrink-wrapped so cold-tail outlining is exercised.
        let w = fb.call(work_ext, &[a], TypeId::I64, None, None).unwrap();
        let cond = fb.icmp(ICmpPred::Eq, w, b);
        fb.branch(cond, panic_bb, ok_bb);

        fb.switch_to_block(panic_bb);
        let k1 = fb.const_int(TypeId::I64, 0x1111);
        let k2 = fb.const_int(TypeId::I64, 0x2222);
        fb.call(panic_ext, &[k1, k2], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        let sum = fb.add(w, b);
        fb.ret(&[sum]);
        fb.finish();
        fid
    };

    let f0 = build_panic_fn(&mut mb, "panic_tail_a");
    let f1 = build_panic_fn(&mut mb, "panic_tail_b");
    let f2 = build_panic_fn(&mut mb, "panic_tail_c");
    let f3 = build_panic_fn(&mut mb, "panic_tail_d");

    let module = mb.finish();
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
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    // `-O0` keeps cold-tail outlining off.
    {
        let compiled = compile_module_with_opt(&module, &ctx, OptLevel::None).expect("compile");
        assert!(
            compiled.outlined_functions.is_empty(),
            "outlining must stay off at OptLevel::None"
        );
    }
    // `-O1`/`-O2`/`-O3` run unwind-safe framed `bl __wz_out_0; brk #1` cold-tail outlining.
    let stp_fp_lr = enc::encode(&enc::A64Inst::LoadStorePair {
        op: enc::PairOp::StpX,
        rt: enc::Gpr::FP,
        rt2: enc::Gpr::LR,
        rn: enc::Gpr::SP,
        mode: enc::PairMode::PreIndex,
        offset: -16,
    });
    let mov_fp_sp = enc::encode(&enc::A64Inst::mov(enc::Size::X, enc::Gpr::FP, enc::Gpr::SP));
    let bl_zero = enc::encode(&enc::A64Inst::Bl { offset: 0 });
    let brk_1 = enc::encode(&enc::A64Inst::Brk { imm: 1 });
    for opt in [OptLevel::Less, OptLevel::Default, OptLevel::Aggressive] {
        let compiled = compile_module_with_opt(&module, &ctx, opt).expect("compile");
        assert_eq!(
            compiled.outlined_functions.len(),
            1,
            "expected 1 framed cold-tail stub at {opt:?}"
        );
        let stub = &compiled.outlined_functions[0];
        assert_eq!(stub.name, "__wz_out_0");
        assert!(matches!(
            stub.unwind,
            UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAME, .. }
        ));
        let sws: Vec<u32> = stub
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(&sws[..2], &[stp_fp_lr, mov_fp_sp]);
        for cf in &compiled.functions {
            let ws: Vec<u32> = cf
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let n = ws.len();
            assert_eq!(ws[n - 2], bl_zero, "caller must end in `bl __wz_out_0; brk #1`");
            assert_eq!(ws[n - 1], brk_1);
            assert!(
                cf.relocs
                    .iter()
                    .any(|r| r.symbol.0 == stub.sym.0 && r.kind == wz_obj::RelocKind::Arm64Call26)
            );
        }
    }

    // Verify a mono_cache hit returns cached bytes verbatim under Default.
    struct HitOnlyFirstHook {
        cached: CompiledFunction,
        hit_func: FuncId,
    }
    impl MonoBodyHook for HitOnlyFirstHook {
        fn lookup(
            &self,
            _ctx: &MonoSymContext<'_>,
            func: &wz_ir::Function,
        ) -> MonoLookup<CompiledFunction> {
            if func.id == self.hit_func {
                MonoLookup::Hit(self.cached.clone())
            } else {
                MonoLookup::Miss(None)
            }
        }
        fn store(
            &self,
            _ctx: &MonoSymContext<'_>,
            _func: &wz_ir::Function,
            _compiled: &CompiledFunction,
            _miss_token: Box<dyn std::any::Any>,
        ) {
        }
    }
    let baseline = compile_module_with_opt(&module, &ctx, OptLevel::None).expect("baseline");
    let cached_f0 = baseline
        .functions
        .iter()
        .find(|cf| cf.func == f0)
        .unwrap()
        .clone();
    let hook = HitOnlyFirstHook {
        cached: cached_f0.clone(),
        hit_func: f0,
    };
    let with_hit = compile_module_with_opt_mono_cache_and_threads(
        &module,
        &ctx,
        OptLevel::Default,
        Some(&hook),
        1,
    )
    .expect("compile with mono cache hit");
    let got_f0 = with_hit.functions.iter().find(|cf| cf.func == f0).unwrap();
    assert_eq!(got_f0.bytes, cached_f0.bytes, "mono_cache hit must return cached bytes");
    let _ = (f1, f2, f3);

    // Verify `func.meta.cold` skips shrink-wrapping (stays compact unwind on Mach-O).
    let mut sw_mb = ModuleBuilder::new(target);
    let ext_slow = sw_mb.declare_extern(
        "slow_path_fn",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let build_sw = |mb: &mut ModuleBuilder, name: &str, cold: bool| {
        let mut meta = FunctionMeta::new(target.features);
        meta.cold = cold;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let z = fb.const_int(TypeId::I64, 0);
        let is_z = fb.icmp(ICmpPred::Eq, x, z);
        fb.branch(is_z, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[x]);
        fb.switch_to_block(slow);
        let r0 = fb.call(ext_slow, &[x], TypeId::I64, None, None).unwrap();
        let r1 = fb.call(ext_slow, &[r0], TypeId::I64, None, None).unwrap();
        let r2 = fb.call(ext_slow, &[r1], TypeId::I64, None, None).unwrap();
        let r3 = fb.call(ext_slow, &[r2], TypeId::I64, None, None).unwrap();
        let r4 = fb.call(ext_slow, &[r3], TypeId::I64, None, None).unwrap();
        let s1 = fb.add(r0, r1);
        let s2 = fb.add(s1, r2);
        let s3 = fb.add(s2, r3);
        let s4 = fb.add(s3, r4);
        fb.ret(&[s4]);
        fb.finish();
        fid
    };
    let sw_warm = build_sw(&mut sw_mb, "sw_warm", false);
    let sw_cold = build_sw(&mut sw_mb, "sw_cold", true);
    let sw_mod = sw_mb.finish();
    let sw_syms: Vec<SymRef> = (0..sw_mod.func_index.len())
        .map(|i| SymRef(i as u32))
        .collect();
    let sw_ctx = ModuleCtx {
        func_syms: &sw_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: sw_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let sw_compiled = compile_module_with_opt(&sw_mod, &sw_ctx, OptLevel::Default).unwrap();
    let warm_cf = sw_compiled.functions.iter().find(|cf| cf.func == sw_warm).unwrap();
    let cold_cf = sw_compiled.functions.iter().find(|cf| cf.func == sw_cold).unwrap();
    match warm_cf.unwind {
        UnwindRecord::MachoCompact { encoding, .. } => {
            assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_DWARF);
        }
        _ => panic!("expected Mach-O unwind record for warm fn"),
    }
    match cold_cf.unwind {
        UnwindRecord::MachoCompact { encoding, .. } => {
            assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_FRAME);
        }
        _ => panic!("expected Mach-O unwind record for cold fn"),
    }
}

#[test]
fn module_emits_single_shared_copy_dyn_32_stub_and_keeps_jit_inline() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f0 = mb.declare_function(
        "dyn_copy_a",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::C,
    );
    let f1 = mb.declare_function(
        "dyn_copy_b",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::C,
    );
    for fid in [f0, f1] {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let (dst, src, len) = (fb.param(0), fb.param(1), fb.param(2));
        fb.memcpy(dst, src, len, 1, false);
        fb.ret(&[]);
        fb.finish();
    }
    let mut m = mb.finish();
    for f in &mut m.functions {
        f.meta.opt_level = wz_ir::OptLevel::Default;
    }
    let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();

    // AOT mode: emits ONE `__wz_copy_dyn_32` stub; both callers are tiny and call it.
    let ctx_aot = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled_aot = compile_module_with_opt(&m, &ctx_aot, OptLevel::Default).unwrap();
    let copy_stubs: Vec<_> = compiled_aot
        .outlined_functions
        .iter()
        .filter(|o| o.name == "__wz_copy_dyn_32")
        .collect();
    assert_eq!(copy_stubs.len(), 1, "expected exactly one shared __wz_copy_dyn_32 stub");
    let stub_sym = copy_stubs[0].sym.0;
    assert!(
        compiled_aot.helper_externs.iter().any(|h| h.name == "memcpy"),
        "stub tail branch must keep memcpy in helper_externs"
    );
    for cf in &compiled_aot.functions {
        assert!(
            cf.relocs.iter().any(|r| r.symbol.0 == stub_sym),
            "expected caller to emit bl __wz_copy_dyn_32"
        );
        assert!(cf.bytes.len() <= 24, "expected tiny caller using shared stub, got {} B", cf.bytes.len());
    }

    // Patchable/JIT mode: keeps inline expansion and emits NO `__wz_copy_dyn_32` stub.
    let mut ctx_jit = ctx_aot;
    ctx_jit.patchable_min_prefix = 4;
    let compiled_jit = compile_module_with_opt(&m, &ctx_jit, OptLevel::Default).unwrap();
    assert!(
        !compiled_jit
            .outlined_functions
            .iter()
            .any(|o| o.name == "__wz_copy_dyn_32"),
        "JIT/patchable mode must keep InlineCopyDyn inline"
    );
    for cf in &compiled_jit.functions {
        assert!(cf.bytes.len() > 80, "expected full inline expansion in JIT mode, got {} B", cf.bytes.len());
    }
}

#[test]
fn lsda_coalesces_across_nounwind_calls_and_splits_across_unwinding_call() {
    use wz_ir::{FunctionBuilder, FunctionMeta, Signature};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let void_sig = Signature::new(vec![], vec![], CallingConv::C);
    let dealloc_sig = Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I64],
        vec![],
        CallingConv::C,
    );
    let pers = m.declare_extern_func("rust_eh_personality", void_sig.clone());
    let may_unwind = m.declare_extern_func("external_may_unwind", void_sig.clone());
    let rust_dealloc = m.declare_extern_func("__rust_dealloc", dealloc_sig);

    // Module-local provably nounwind helper calling only `__rust_dealloc`.
    let local_nw = m.define_function(
        "local_nounwind_helper",
        void_sig.clone(),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(local_nw).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.const_int(TypeId::PTR, 0);
        let sz = fb.const_int(TypeId::I64, 8);
        fb.call(rust_dealloc, &[p, sz, sz], TypeId::VOID, None, None);
        fb.ret(&[]);
    }

    let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
    let build_caller = |m: &mut Module, name: &str, middle_callee: FuncId| {
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = m.define_function(name, void_sig.clone(), Some(meta));
        let f = m.defined_func_mut(fid).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        let mid = fb.create_block();
        let done = fb.create_block();
        let lp = fb.create_block();

        fb.switch_to_block(entry);
        fb.invoke(may_unwind, &[], TypeId::VOID, mid, lp, None, None);

        fb.switch_to_block(mid);
        if middle_callee == rust_dealloc {
            let p = fb.const_int(TypeId::PTR, 0);
            let sz = fb.const_int(TypeId::I64, 8);
            fb.call(rust_dealloc, &[p, sz, sz], TypeId::VOID, None, None);
            fb.call(local_nw, &[], TypeId::VOID, None, None);
        } else {
            fb.call(middle_callee, &[], TypeId::VOID, None, None);
        }
        fb.invoke(may_unwind, &[], TypeId::VOID, done, lp, None, None);

        fb.switch_to_block(done);
        fb.ret(&[]);

        fb.switch_to_block(lp);
        let _ = fb.landingpad(lp_ty, pers, true, Vec::new());
        fb.ret(&[]);
        fid
    };

    let coalesced_fid = build_caller(&mut m, "caller_coalesced", rust_dealloc);
    let split_fid = build_caller(&mut m, "caller_split", may_unwind);
    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m, &ctx).expect("compile nounwind LSDA module");
    let lsda_of = |fid: FuncId| {
        let cf = compiled.functions.iter().find(|c| c.func == fid).unwrap();
        match &cf.unwind {
            UnwindRecord::MachoCompact { lsda: Some(lsda), .. } => lsda,
            other => panic!("expected MachoCompact LSDA, got {other:?}"),
        }
    };

    let c_lsda = lsda_of(coalesced_fid);
    let c_invoking: Vec<_> = c_lsda
        .call_sites
        .iter()
        .filter(|cs| cs.landing_pad != 0)
        .collect();
    assert_eq!(
        c_invoking.len(),
        1,
        "invokes separated only by __rust_dealloc + local nounwind must coalesce: {:?}",
        c_lsda.call_sites
    );

    let s_lsda = lsda_of(split_fid);
    let s_invoking: Vec<_> = s_lsda
        .call_sites
        .iter()
        .filter(|cs| cs.landing_pad != 0)
        .collect();
    assert_eq!(
        s_invoking.len(),
        2,
        "intervening potentially-unwinding call must prevent coalescing: {:?}",
        s_lsda.call_sites
    );
    let first_end = s_invoking[0].start + s_invoking[0].length;
    assert!(
        s_lsda
            .call_sites
            .iter()
            .any(|cs| cs.landing_pad == 0 && cs.start >= first_end && cs.start + cs.length <= s_invoking[1].start),
        "expected lp=0 gap between split invokes: {:?}",
        s_lsda.call_sites
    );
}

#[test]
fn nounwind_syms_dense_overflow_boundary() {
    let limit = NounwindSyms::DENSE_LIMIT as u32;
    let mut syms = NounwindSyms::with_max_sym(limit as usize + 128);
    let probes = [
        SymRef(0),
        SymRef(63),
        SymRef(64),
        SymRef(limit - 1),
        SymRef(limit),
        SymRef(limit + 1),
        SymRef(limit + 63),
        SymRef(limit + 64),
    ];
    for &s in &probes {
        assert!(!syms.contains(s), "unexpected initial hit for {s:?}");
        syms.insert(s);
        assert!(syms.contains(s), "missing inserted sym {s:?}");
    }
    assert!(!syms.contains(SymRef(limit + 2)));
    assert!(!syms.contains(SymRef(limit - 2)));
}

#[test]
fn cold_tail_outlining_outlines_mono_cache_hits_with_persisted_meta() {
    use std::sync::Mutex;
    use wz_ir::Signature;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let panic_ext = mb.declare_extern(
        "panic_helper",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
    );
    let work_ext = mb.declare_extern(
        "work_helper",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    for i in 0..4 {
        let fid = mb.declare_function(
            format!("mc_hit_fn_{i}"),
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let panic_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let (a, b) = (fb.param(0), fb.param(1));
        let w = fb.call(work_ext, &[a], TypeId::I64, None, None).unwrap();
        let cond = fb.icmp(ICmpPred::Eq, w, b);
        fb.branch(cond, panic_bb, ok_bb);
        fb.switch_to_block(panic_bb);
        let k1 = fb.const_int(TypeId::I64, 0x1111);
        let k2 = fb.const_int(TypeId::I64, 0x2222);
        fb.call(panic_ext, &[k1, k2], TypeId::VOID, None, None);
        fb.unreachable();
        fb.switch_to_block(ok_bb);
        let sum = fb.add(w, b);
        fb.ret(&[sum]);
        fb.finish();
    }
    let module = mb.finish();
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
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    struct InMemoryMetaHook {
        entries: Mutex<std::collections::HashMap<FuncId, (CompiledFunction, outline::OutlineFuncMeta)>>,
        hits: AtomicUsize,
    }
    impl MonoBodyHook for InMemoryMetaHook {
        fn lookup(
            &self,
            _ctx: &MonoSymContext<'_>,
            _func: &wz_ir::Function,
        ) -> MonoLookup<CompiledFunction> {
            MonoLookup::Miss(None)
        }
        fn store(
            &self,
            _ctx: &MonoSymContext<'_>,
            _func: &wz_ir::Function,
            _compiled: &CompiledFunction,
            _miss_token: Box<dyn std::any::Any>,
        ) {
        }
        fn lookup_with_meta(
            &self,
            _ctx: &MonoSymContext<'_>,
            func: &wz_ir::Function,
        ) -> MonoLookup<(CompiledFunction, outline::OutlineFuncMeta)> {
            if let Some(entry) = self.entries.lock().unwrap().get(&func.id).cloned() {
                self.hits.fetch_add(1, Ordering::Relaxed);
                MonoLookup::Hit(entry)
            } else {
                MonoLookup::Miss(Some(Box::new(func.id)))
            }
        }
        fn store_with_meta(
            &self,
            _ctx: &MonoSymContext<'_>,
            _func: &wz_ir::Function,
            compiled: &CompiledFunction,
            outline_meta: &outline::OutlineFuncMeta,
            miss_token: Box<dyn std::any::Any>,
        ) {
            let fid = *miss_token.downcast::<FuncId>().unwrap();
            self.entries
                .lock()
                .unwrap()
                .insert(fid, (compiled.clone(), outline_meta.clone()));
        }
    }

    let hook = InMemoryMetaHook {
        entries: Mutex::new(std::collections::HashMap::new()),
        hits: AtomicUsize::new(0),
    };
    let miss_run = compile_module_with_opt_mono_cache_and_threads(
        &module,
        &ctx,
        OptLevel::Default,
        Some(&hook),
        1,
    )
    .expect("miss compile");
    assert_eq!(miss_run.outlined_functions.len(), 1);
    assert_eq!(hook.hits.load(Ordering::Relaxed), 0);

    let hit_run = compile_module_with_opt_mono_cache_and_threads(
        &module,
        &ctx,
        OptLevel::Default,
        Some(&hook),
        1,
    )
    .expect("hit compile");
    assert_eq!(hook.hits.load(Ordering::Relaxed), 4);
    assert_eq!(hit_run.outlined_functions.len(), 1);
    for (a, b) in miss_run.functions.iter().zip(hit_run.functions.iter()) {
        assert_eq!(a.bytes, b.bytes);
        assert_eq!(a.relocs, b.relocs);
    }
}

#[test]
fn cold_blocks_with_one_ending_are_emitted_once() {
    let count_last_store = |triple: &str, cold: bool| {
        let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
        let params = vec![TypeId::PTR, TypeId::I64, TypeId::I64];
        let func = mb.declare_function("two_errors", params, vec![], CallingConv::C);
        let mut fb = mb.build_function(func);
        let [entry, check, exit, first, second] = std::array::from_fn(|_| fb.create_block());
        let (out, word, extra) = (fb.param(0), fb.param(1), fb.param(2));
        for (block, limit, error, next) in [(entry, 1, first, check), (check, 2, second, exit)] {
            fb.switch_to_block(block);
            let limit = fb.const_int(TypeId::I64, limit);
            let equal = fb.icmp(ICmpPred::Eq, word, limit);
            fb.branch(equal, error, next);
        }
        for (block, value) in [(first, word), (second, extra)] {
            fb.set_block_cold(block, cold);
            fb.switch_to_block(block);
            fb.store(out, value, 8);
            for offset in [32, 64, 96] {
                let offset = fb.const_int(TypeId::I64, offset);
                let field = fb.ptr_offset(out, offset);
                fb.store(field, extra, 8);
            }
            fb.ret(&[]);
        }
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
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
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module_with_opt(&module, &ctx, OptLevel::Aggressive).unwrap();
        compiled.functions[0]
            .bytes
            .chunks_exact(4)
            .filter(|word| *word == 0xF900_3002u32.to_le_bytes())
            .count()
    };
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        assert_eq!(count_last_store(triple, true), 1);
        assert_eq!(count_last_store(triple, false), 2);
    }
    assert_eq!(count_last_store("aarch64-pc-windows-msvc", true), 2);
}
