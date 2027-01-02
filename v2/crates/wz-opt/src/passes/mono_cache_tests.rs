use wz_ir::{Arm64Features, FunctionMeta, ModuleBuilder, X86_64Features};

use super::*;

fn test_ctx(target: TargetSpec) -> MonoCacheContext<'static> {
    MonoCacheContext {
        compiler_fingerprint: b"whizzler-v2-test-fp",
        target,
        cpu_tune: "generic",
        opt_level: OptLevel::Default,
        reloc_model: "pic",
        unwind_model: "eh_frame",
        debug_mode: DebugInfoMode::None,
        source_span_hash: None,
        post_opt: false,
        patchable_min_prefix: 0,
        pic: true,
        extern_data: &[],
        fn_align_override: None,
    }
}

#[test]
fn strip_crate_disambiguator_handles_legacy_v0_and_paths() {
    assert_eq!(
        strip_crate_disambiguator("alloc::vec::Vec<usize>::len::h0123456789abcdef"),
        "alloc::vec::Vec<usize>::len"
    );
    assert_eq!(
        strip_crate_disambiguator("crate_a[deadbeefcafebabe]::vec::len::h1122334455667788"),
        "crate_a::vec::len"
    );
    assert_eq!(
        strip_crate_disambiguator(
            "_ZN4core3ops8function6FnOnce9call_once17h1234567890abcdefE"
        ),
        "_ZN4core3ops8function6FnOnce9call_onceE"
    );
    assert_eq!(
        strip_crate_disambiguator("_RNvCs4a1b2c3d_7mycrate3foo"),
        strip_crate_disambiguator("_RNvCs9z8y7x6w_7mycrate3foo")
    );
    assert_eq!(
        strip_crate_disambiguator("_RNvCs4a1b2c3d_7mycrate3foo"),
        "_RNvC7mycrate3foo"
    );
    assert_eq!(strip_crate_disambiguator("plain_symbol"), "plain_symbol");
}

#[test]
fn identical_cross_crate_functions_hit_wfc6_and_rebind_relocs() {
    let target = TargetSpec::host();

    // Crate A: callee is FuncId(0), rodata is DataId(0), blocks created in order [bb0, bb1, bb2].
    let mut mb_a = ModuleBuilder::new(target);
    let callee_a = mb_a.declare_extern(
        "crate_a::helper::h1111111111111111",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
    );
    let ro_a = mb_a.add_data(
        "crate_a::CONST::h1111",
        8,
        DataSection::Rodata,
        42u64.to_le_bytes().to_vec(),
    );
    let fn_a = mb_a.declare_function(
        "crate_a::Vec::push::haaaaaaaaaaaaaaaa",
        vec![TypeId::I1, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_a.build_function(fn_a);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        let cond = fb.param(0);
        let x = fb.param(1);

        fb.switch_to_block(bb0);
        let s = fb.create_slot(8, 8);
        let p = fb.addr_of_slot(s);
        fb.store(p, x, 8);
        fb.branch(cond, bb1, bb2);

        fb.switch_to_block(bb1);
        let loaded = fb.load(p, TypeId::I64, 8);
        let called = fb
            .call(callee_a, &[loaded], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[called]);

        fb.switch_to_block(bb2);
        let gptr = fb.addr_of_data(ro_a);
        let gval = fb.load(gptr, TypeId::I64, 8);
        fb.ret(&[gval]);
        fb.finish();
    }
    let mod_a = mb_a.finish();

    // Crate B: extra dummy decls/data/slots/blocks so FuncId, DataId, SlotId, BlockId, ValueId ALL differ!
    let mut mb_b = ModuleBuilder::new(target);
    let _dummy_ext = mb_b.declare_extern(
        "crate_b::unrelated",
        Signature::new(vec![], vec![], CallingConv::C),
    );
    let callee_b = mb_b.declare_extern(
        "crate_b::helper::h2222222222222222",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
    );
    let _dummy_data = mb_b.add_data("crate_b::unused", 4, DataSection::Data, vec![9; 4]);
    let ro_b = mb_b.add_data(
        "crate_b::CONST::h2222",
        8,
        DataSection::Rodata,
        42u64.to_le_bytes().to_vec(),
    );
    let fn_b = mb_b.declare_function(
        "crate_b::Vec::push::hbbbbbbbbbbbbbbbb",
        vec![TypeId::I1, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb_b.build_function(fn_b);
        let bb0 = fb.create_block();
        // Create unused slot before the real slot so SlotId is shifted!
        let _unused_slot = fb.create_slot(64, 16);
        let bb_else = fb.create_block(); // bb1 is else!
        let bb_then = fb.create_block(); // bb2 is then!
        let cond = fb.param(0);
        let x = fb.param(1);

        fb.switch_to_block(bb0);
        let s = fb.create_slot(8, 8);
        let p = fb.addr_of_slot(s);
        fb.store(p, x, 8);
        fb.branch(cond, bb_then, bb_else);

        fb.switch_to_block(bb_then);
        let loaded = fb.load(p, TypeId::I64, 8);
        let called = fb
            .call(callee_b, &[loaded], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[called]);

        fb.switch_to_block(bb_else);
        let gptr = fb.addr_of_data(ro_b);
        let gval = fb.load(gptr, TypeId::I64, 8);
        fb.ret(&[gval]);
        fb.finish();
    }
    let mod_b = mb_b.finish();

    let ctx = test_ctx(target);
    let canon_a = canonicalize_function(&mod_a, fn_a, &ctx).expect("crate A canonicalizes");
    let canon_b = canonicalize_function(&mod_b, fn_b, &ctx).expect("crate B canonicalizes");

    assert_eq!(
        canon_a.canonical_stream, canon_b.canonical_stream,
        "alpha-canonicalized streams must match despite different IDs and block numbering"
    );
    assert_eq!(
        canon_a.cache_key, canon_b.cache_key,
        "identical cross-crate monomorphizations must produce the exact same BLAKE3 cache_key"
    );
    // In RPO (`[bb0, else_bb, then_bb]`), `else_bb` (rodata) is visited before `then_bb` (callee).
    assert_eq!(canon_a.bindings.len(), 2);
    assert_eq!(canon_b.bindings.len(), 2);
    assert_eq!(canon_a.bindings[0].kind, ConcreteSymbolKind::Data(ro_a));
    assert_eq!(canon_b.bindings[0].kind, ConcreteSymbolKind::Data(ro_b));
    assert_eq!(canon_a.bindings[1].kind, ConcreteSymbolKind::Func(callee_a));
    assert_eq!(canon_b.bindings[1].kind, ConcreteSymbolKind::Func(callee_b));
    assert!(canon_a.bindings[0].rodata_content_hash.is_some());
    assert_eq!(
        canon_a.bindings[0].rodata_content_hash,
        canon_b.bindings[0].rodata_content_hash
    );

    // Store cached machine body via WFC6 ContentCache under crate A's key, hit under crate B's key!
    let cache = ContentCache::in_memory(1024 * 1024);
    assert!(lookup_mono_body(&cache, &canon_a.cache_key).is_none());

    let template_body = CachedMachineBody {
        code_bytes: vec![0x90; 32],
        align: 16,
        relocs: vec![
            RelocTemplate {
                offset: 4,
                kind: WireRelocKind::Abs64,
                target: RelocTarget::ExtRef(0),
                addend: 0,
            },
            RelocTemplate {
                offset: 16,
                kind: WireRelocKind::CallRel32,
                target: RelocTarget::ExtRef(1),
                addend: -4,
            },
            RelocTemplate {
                offset: 24,
                kind: WireRelocKind::PcRel32,
                target: RelocTarget::None,
                addend: 8,
            },
        ],
        unwind: CachedUnwind::RawBytes(vec![0x01, 0x02, 0x03, 0x04]),
        funclets: Vec::new(),
        inst_offsets: vec![(0, 0), (1, 8)],
        outline_meta: None,
    };
    store_mono_body(&cache, &canon_a.cache_key, &template_body)
        .expect("store_mono_body must succeed");

    let hit = lookup_mono_body(&cache, &canon_b.cache_key)
        .expect("crate B must hit cached body stored by crate A");
    assert_eq!(hit, template_body);

    // Rebind relocations to each crate's concrete symbols.
    let bound_a = bind_reloc_templates(&hit, &canon_a.bindings).unwrap();
    let bound_b = bind_reloc_templates(&hit, &canon_b.bindings).unwrap();
    assert!(matches!(
        &bound_a[0].2,
        BoundRelocTarget::Symbol(s) if s.kind == ConcreteSymbolKind::Data(ro_a)
    ));
    assert!(matches!(
        &bound_b[0].2,
        BoundRelocTarget::Symbol(s) if s.kind == ConcreteSymbolKind::Data(ro_b)
    ));
    assert!(matches!(
        &bound_a[1].2,
        BoundRelocTarget::Symbol(s) if s.kind == ConcreteSymbolKind::Func(callee_a)
    ));
    assert!(matches!(
        &bound_b[1].2,
        BoundRelocTarget::Symbol(s) if s.kind == ConcreteSymbolKind::Func(callee_b)
    ));
    assert_eq!(
        bound_b[2].2,
        BoundRelocTarget::None,
        "local reloc keeps None concrete target"
    );

    // Out-of-bounds ordinal must be rejected cleanly.
    let bad_body = CachedMachineBody {
        code_bytes: vec![0xC3; 8],
        align: 16,
        relocs: vec![RelocTemplate {
            offset: 0,
            kind: WireRelocKind::Abs64,
            target: RelocTarget::ExtRef(99),
            addend: 0,
        }],
        unwind: CachedUnwind::None,
        funclets: Vec::new(),
        inst_offsets: Vec::new(),
        outline_meta: None,
    };
    assert!(bind_reloc_templates(&bad_body, &canon_b.bindings).is_err());
}

#[test]
fn distinct_target_features_abi_sigs_and_full_debug_spans_produce_distinct_keys() {
    let target = TargetSpec::host();

    // Build two functions differing ONLY in `meta.target_features`.
    let alt_features = match target.features {
        CpuFeatures::X86_64(_) => CpuFeatures::X86_64(X86_64Features::x86_64_v3()),
        CpuFeatures::AArch64(_) => CpuFeatures::AArch64(Arm64Features::apple_silicon()),
        CpuFeatures::Wasm32(w) => CpuFeatures::Wasm32(wz_target::WasmFeatures {
            simd128: !w.simd128,
            ..w
        }),
    };

    let mut mb = ModuleBuilder::new(target);
    let sig_i64 = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let sig_c = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let callee_rust = mb.declare_extern("ext_rust", sig_i64.clone());
    let callee_c = mb.declare_extern("ext_c", sig_c);

    let f_base = mb.declare_function_with_meta(
        "f_base",
        sig_i64.clone(),
        FunctionMeta::new(target.features),
    );
    let f_feat = mb.declare_function_with_meta(
        "f_feat",
        sig_i64.clone(),
        FunctionMeta::new(alt_features),
    );
    let f_cc = mb.declare_function_with_meta(
        "f_cc",
        sig_i64,
        FunctionMeta::new(target.features),
    );

    for (fid, callee) in [(f_base, callee_rust), (f_feat, callee_rust), (f_cc, callee_c)] {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let r = fb.call(callee, &[x], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();

    let ctx = test_ctx(target);
    let k_base = canonicalize_function(&module, f_base, &ctx).unwrap().cache_key;
    let k_cc = canonicalize_function(&module, f_cc, &ctx).unwrap().cache_key;
    assert_ne!(
        k_base, k_cc,
        "different callee ABI calling conventions must produce distinct cache keys"
    );

    if alt_features != target.features {
        let k_feat = canonicalize_function(&module, f_feat, &ctx).unwrap().cache_key;
        assert_ne!(
            k_base, k_feat,
            "different per-function target_features must produce distinct cache keys"
        );
    }

    // DebugInfoMode::Full policy: None source_span_hash bypasses cache, distinct hashes differ.
    let mut full_no_span = test_ctx(target);
    full_no_span.debug_mode = DebugInfoMode::Full;
    full_no_span.source_span_hash = None;
    assert!(
        canonicalize_function(&module, f_base, &full_no_span).is_none(),
        "DebugInfoMode::Full without source_span_hash must bypass cache"
    );

    let mut full_span_a = test_ctx(target);
    full_span_a.debug_mode = DebugInfoMode::Full;
    full_span_a.source_span_hash = Some([0x11; 32]);

    let mut full_span_b = test_ctx(target);
    full_span_b.debug_mode = DebugInfoMode::Full;
    full_span_b.source_span_hash = Some([0x22; 32]);

    let k_span_a = canonicalize_function(&module, f_base, &full_span_a)
        .unwrap()
        .cache_key;
    let k_span_b = canonicalize_function(&module, f_base, &full_span_b)
        .unwrap()
        .cache_key;
    assert_ne!(k_span_a, k_span_b, "distinct Full debug span hashes must produce distinct keys");
    assert_ne!(k_span_a, k_base, "Full debug mode key must differ from DebugInfoMode::None");
}

#[test]
fn cyclic_or_mutable_data_is_conservatively_non_content_hashed() {
    let target = TargetSpec::host();
    let mut mb = ModuleBuilder::new(target);
    let mut_d = mb.add_data("mut_g", 8, DataSection::Data, vec![1; 8]);
    let cyc_d = mb.add_data("cyc_ro", 8, DataSection::Rodata, vec![0; 8]);
    mb.add_data_reloc(cyc_d, 0, GlobalRef::Data(cyc_d), 0);

    let fid = mb.declare_function("use_globals", vec![], vec![TypeId::PTR], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let _p1 = fb.addr_of_data(mut_d);
        let p2 = fb.addr_of_data(cyc_d);
        fb.ret(&[p2]);
        fb.finish();
    }
    let module = mb.finish();

    let ctx = test_ctx(target);
    let canon = canonicalize_function(&module, fid, &ctx).unwrap();
    assert_eq!(canon.bindings.len(), 2);
    assert!(
        canon.bindings[0].rodata_content_hash.is_none(),
        "mutable .data global must NOT be content-hashed"
    );
    assert!(
        canon.bindings[1].rodata_content_hash.is_none(),
        "self-referential .rodata global must conservatively NOT be content-hashed"
    );
}

#[test]
fn internal_vs_external_data_linkage_and_visibility_produce_distinct_keys() {
    let target = TargetSpec::host();
    let mut mb = ModuleBuilder::new(target);
    let d = mb.add_data("g_sym", 8, DataSection::Rodata, 99u64.to_le_bytes().to_vec());
    let fid = mb.declare_function("load_g", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_data(d);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }
    let mod_ext = mb.finish();

    let mut mod_int = mod_ext.clone();
    mod_int.data_objects[d.index()].linkage = Linkage::Internal;

    let mut mod_hidden = mod_ext.clone();
    mod_hidden.data_objects[d.index()].visibility = Visibility::Hidden;

    let ctx = test_ctx(target);
    let k_ext = canonicalize_function(&mod_ext, fid, &ctx)
        .unwrap()
        .cache_key;
    let k_int = canonicalize_function(&mod_int, fid, &ctx)
        .unwrap()
        .cache_key;
    let k_hidden = canonicalize_function(&mod_hidden, fid, &ctx)
        .unwrap()
        .cache_key;

    assert_ne!(
        k_ext, k_int,
        "Internal vs External data global must produce distinct cache keys"
    );
    assert_ne!(
        k_ext, k_hidden,
        "Hidden vs Default data global visibility must produce distinct cache keys"
    );
}

#[test]
fn local_defined_callees_bypass_cache_under_opt_default_and_distinguish_defined_vs_extern() {
    let target = TargetSpec::host();
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

    let mut mb = ModuleBuilder::new(target);
    let ext_callee = mb.declare_extern("ext_callee", sig.clone());
    let def_a = mb.declare_function_sig("local_add1", sig.clone());
    let def_b = mb.declare_function_sig("local_add2", sig.clone());
    {
        let mut fb = mb.build_function(def_a);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let r = fb.add(x, c1);
        fb.ret(&[r]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(def_b);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let c2 = fb.const_int(TypeId::I64, 2);
        let r = fb.add(x, c2);
        fb.ret(&[r]);
        fb.finish();
    }

    let caller_a = mb.declare_function_sig("caller_a", sig.clone());
    let caller_b = mb.declare_function_sig("caller_b", sig.clone());
    let caller_ext = mb.declare_function_sig("caller_ext", sig);
    for (caller, callee) in [
        (caller_a, def_a),
        (caller_b, def_b),
        (caller_ext, ext_callee),
    ] {
        let mut fb = mb.build_function(caller);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let r = fb.call(callee, &[x], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();

    // Under OptLevel::Default, functions calling non-self local Defined callees MUST bypass cache.
    let ctx_opt = test_ctx(target);
    assert!(
        canonicalize_function(&module, caller_a, &ctx_opt).is_none(),
        "caller_a referencing local Defined callee must bypass cache under OptLevel::Default"
    );
    assert!(
        canonicalize_function(&module, caller_b, &ctx_opt).is_none(),
        "caller_b referencing local Defined callee must bypass cache under OptLevel::Default"
    );
    assert!(
        canonicalize_function(&module, caller_ext, &ctx_opt).is_some(),
        "caller referencing Extern callee must still cache under OptLevel::Default"
    );

    // Under OptLevel::None, caching is allowed and Defined vs Extern callees still produce distinct keys.
    let mut ctx_o0 = test_ctx(target);
    ctx_o0.opt_level = OptLevel::None;
    let k_def = canonicalize_function(&module, caller_a, &ctx_o0)
        .expect("OptLevel::None may cache local Defined callee")
        .cache_key;
    let k_ext = canonicalize_function(&module, caller_ext, &ctx_o0)
        .expect("OptLevel::None caches Extern callee")
        .cache_key;
    assert_ne!(
        k_def, k_ext,
        "FuncEntry::Defined vs FuncEntry::Extern callee must produce distinct cache keys"
    );
}

#[test]
fn distinct_func_meta_opt_level_produces_distinct_keys() {
    let target = TargetSpec::host();
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

    let mut meta_default = FunctionMeta::new(target.features);
    meta_default.opt_level = OptLevel::Default;

    let mut meta_size = FunctionMeta::new(target.features);
    meta_size.opt_level = OptLevel::MinSize;

    let mut mb = ModuleBuilder::new(target);
    let f_default = mb.declare_function_with_meta("f_default", sig.clone(), meta_default);
    let f_size = mb.declare_function_with_meta("f_size", sig, meta_size);
    for fid in [f_default, f_size] {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let c = fb.const_int(TypeId::I64, 7);
        let r = fb.add(x, c);
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();

    let ctx = test_ctx(target);
    let k_default = canonicalize_function(&module, f_default, &ctx)
        .unwrap()
        .cache_key;
    let k_size = canonicalize_function(&module, f_size, &ctx)
        .unwrap()
        .cache_key;
    assert_ne!(
        k_default, k_size,
        "distinct func.meta.opt_level must produce distinct cache keys"
    );
}

#[test]
fn post_opt_allows_local_callees_skips_rodata_hashes_all_slots_and_guards_inline_asm() {
    let target = TargetSpec::host();
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

    // 1. Local defined callee is allowed in post_opt mode, and distinct rodata bytes share key.
    let build_mod = |ro_bytes: Vec<u8>, swap_unused_slots: bool| {
        let mut mb = ModuleBuilder::new(target);
        let local = mb.declare_function_sig("local_callee", sig.clone());
        {
            let mut fb = mb.build_function(local);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            fb.ret(&[x]);
            fb.finish();
        }
        let ro = mb.add_data("msg", 8, DataSection::Rodata, ro_bytes);
        let f = mb.declare_function_sig("entry", sig.clone());
        {
            let mut fb = mb.build_function(f);
            if swap_unused_slots {
                let _s0 = fb.create_slot(16, 8);
                let _s1 = fb.create_slot(8, 8);
            } else {
                let _s0 = fb.create_slot(8, 8);
                let _s1 = fb.create_slot(16, 8);
            }
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let x = fb.param(0);
            let _p = fb.addr_of_data(ro);
            let r = fb.call(local, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        (mb.finish(), f)
    };

    let (m1, f1) = build_mod(b"alpha".to_vec(), false);
    let (m2, f2) = build_mod(b"longer-beta-msg".to_vec(), false);
    let (m_slots, f_slots) = build_mod(b"alpha".to_vec(), true);

    let mut ctx = test_ctx(target);
    ctx.post_opt = true;
    ctx.debug_mode = DebugInfoMode::LineTablesOnly;
    ctx.extern_data = &[false];

    let c1 = canonicalize_function(&m1, f1, &ctx).expect("post_opt allows local callee");
    let c2 = canonicalize_function(&m2, f2, &ctx).expect("post_opt ignores rodata content");
    let c_slots = canonicalize_function(&m_slots, f_slots, &ctx).unwrap();

    assert_eq!(c1.cache_key, c2.cache_key);
    assert!(!c1.canon_inst_ids.is_empty());
    assert_ne!(
        c1.cache_key, c_slots.cache_key,
        "swapped unused stack slots must change post_opt cache key"
    );

    // Changing extern_data, patchable_min_prefix, pic, or fn_align_override changes key.
    let mut ctx_ext = ctx.clone();
    ctx_ext.extern_data = &[true];
    assert_ne!(c1.cache_key, canonicalize_function(&m1, f1, &ctx_ext).unwrap().cache_key);

    let mut ctx_patch = ctx.clone();
    ctx_patch.patchable_min_prefix = 5;
    assert_ne!(c1.cache_key, canonicalize_function(&m1, f1, &ctx_patch).unwrap().cache_key);

    let mut ctx_nopic = ctx.clone();
    ctx_nopic.pic = false;
    assert_ne!(c1.cache_key, canonicalize_function(&m1, f1, &ctx_nopic).unwrap().cache_key);

    let mut ctx_align = ctx.clone();
    ctx_align.fn_align_override = Some(64);
    assert_ne!(c1.cache_key, canonicalize_function(&m1, f1, &ctx_align).unwrap().cache_key);

    // InlineAsm fails closed in post_opt mode.
    let mut mb_asm = ModuleBuilder::new(target);
    let f_asm = mb_asm.declare_function("with_asm", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb_asm.build_function(f_asm);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.inline_asm(
            wz_ir::AsmData {
                template: "nop".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: wz_ir::AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }
    let m_asm = mb_asm.finish();
    assert!(canonicalize_function(&m_asm, f_asm, &ctx).is_none());
}

#[test]
fn v2_codec_roundtrips_win64_seh_funclets_inst_offsets_and_rejects_corruption() {
    let body = CachedMachineBody {
        code_bytes: vec![0x55, 0x48, 0x89, 0xE5, 0xE8, 0, 0, 0, 0, 0xC3],
        align: 32,
        relocs: vec![
            RelocTemplate {
                offset: 5,
                kind: WireRelocKind::CoffRel32,
                target: RelocTarget::RuntimeHelper("__chkstk".to_owned()),
                addend: 0,
            },
            RelocTemplate {
                offset: 6,
                kind: WireRelocKind::CoffRel32,
                target: RelocTarget::Funclet(0),
                addend: 0,
            },
        ],
        unwind: CachedUnwind::Win64 {
            begin_offset: 0,
            prolog_size: 4,
            frame_reg: 5,
            frame_offset: 0,
            codes: vec![
                CachedWin64UnwindCode {
                    prolog_offset: 4,
                    op: CachedWin64UnwindOp::SetFpReg,
                },
                CachedWin64UnwindCode {
                    prolog_offset: 1,
                    op: CachedWin64UnwindOp::PushNonVol(5),
                },
            ],
            handler: Some(RelocTarget::RuntimeHelper("__CxxFrameHandler3".to_owned())),
            eh_handler: true,
            unwind_handler: true,
            seh_func_info: Some(CachedMsvcSehFuncInfo {
                magic_number: 0x1993_0522,
                max_state: 1,
                unwind_map: vec![CachedMsvcUnwindMapEntry {
                    to_state: -1,
                    action: Some(RelocTarget::Funclet(0)),
                }],
                try_blocks: vec![CachedMsvcTryBlockMapEntry {
                    try_low: 0,
                    try_high: 0,
                    catch_high: 1,
                    handlers: vec![CachedMsvcHandlerType {
                        adjectives: 0x40,
                        type_desc: None,
                        catch_obj_disp: -8,
                        catch_handler: RelocTarget::Funclet(1),
                        disp_frame: 48,
                    }],
                }],
                ip_to_state: vec![CachedMsvcIpToStateEntry {
                    ip_offset: 5,
                    state: 0,
                }],
                disp_unwind_help: -16,
                eh_flags: 1,
            }),
            chained_parent: None,
        },
        funclets: vec![
            CachedFunclet {
                is_catch: false,
                code_bytes: vec![0xC3],
                align: 16,
                relocs: Vec::new(),
                unwind: CachedUnwind::Win64 {
                    begin_offset: 0,
                    prolog_size: 0,
                    frame_reg: 0,
                    frame_offset: 0,
                    codes: Vec::new(),
                    handler: None,
                    eh_handler: false,
                    unwind_handler: false,
                    seh_func_info: None,
                    chained_parent: None,
                },
                section_override: None,
            },
            CachedFunclet {
                is_catch: true,
                code_bytes: vec![0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3],
                align: 16,
                relocs: vec![RelocTemplate {
                    offset: 3,
                    kind: WireRelocKind::CoffRel32,
                    target: RelocTarget::SelfParent,
                    addend: 4,
                }],
                unwind: CachedUnwind::None,
                section_override: None,
            },
        ],
        inst_offsets: vec![(0, 0), (2, 4), (5, 9)],
        outline_meta: None,
    };

    let encoded = encode_mono_body(&body).expect("encode v2");
    let decoded = decode_mono_body(&encoded).expect("decode v2");
    assert_eq!(decoded, body);

    // Trailing byte rejected.
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_mono_body(&trailing).is_none());

    // Truncation rejected.
    assert!(decode_mono_body(&encoded[..encoded.len() - 1]).is_none());

    // Unknown WireRelocKind tag rejected.
    assert!(WireRelocKind::from_tag(u16::MAX).is_none());

    // Out-of-bounds funclet index rejected during decode.
    let mut bad_fl = body.clone();
    bad_fl.relocs[1].target = RelocTarget::Funclet(9);
    let bad_enc = encode_mono_body(&bad_fl).unwrap();
    assert!(decode_mono_body(&bad_enc).is_none());
}

#[test]
fn self_recursive_callee_never_collides_with_distinct_callee() {
    let target = TargetSpec::host();
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    let mut mb = ModuleBuilder::new(target);

    let helper = mb.declare_function_sig("helper", sig.clone());
    {
        let mut fb = mb.build_function(helper);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        fb.ret(&[x]);
        fb.finish();
    }
    let rec_fn = mb.declare_function_sig("rec_fn", sig.clone());
    {
        let mut fb = mb.build_function(rec_fn);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let r = fb.call(rec_fn, &[x], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let call_helper = mb.declare_function_sig("call_helper", sig.clone());
    {
        let mut fb = mb.build_function(call_helper);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let x = fb.param(0);
        let r = fb.call(helper, &[x], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let addr_self = mb.declare_function_sig("addr_self", Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust));
    {
        let mut fb = mb.build_function(addr_self);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_func(addr_self);
        fb.ret(&[p]);
        fb.finish();
    }
    let addr_other = mb.declare_function_sig("addr_other", Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust));
    {
        let mut fb = mb.build_function(addr_other);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.addr_of_func(helper);
        fb.ret(&[p]);
        fb.finish();
    }

    let module = mb.finish();
    let mut ctx = test_ctx(target);
    ctx.post_opt = true;

    let c_rec = canonicalize_function(&module, rec_fn, &ctx).unwrap();
    let c_hlp = canonicalize_function(&module, call_helper, &ctx).unwrap();
    assert_ne!(c_rec.cache_key, c_hlp.cache_key);
    assert_ne!(c_rec.canonical_stream, c_hlp.canonical_stream);

    let c_aself = canonicalize_function(&module, addr_self, &ctx).unwrap();
    let c_aother = canonicalize_function(&module, addr_other, &ctx).unwrap();
    assert_ne!(c_aself.cache_key, c_aother.cache_key);
    assert_ne!(c_aself.canonical_stream, c_aother.canonical_stream);
}

#[test]
fn canonicalize_distinguishes_param_deref_bounds_and_alignment() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
    let build_fn = |mb: &mut ModuleBuilder, name: &str, deref: Option<(u32, u32)>| {
        let fid = mb.declare_function_sig(name, sig.clone());
        let mut fb = mb.build_function(fid);
        if let Some((bytes, align)) = deref {
            fb.set_param_deref(0, bytes, align);
        }
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
        fid
    };
    let f_wide = build_fn(&mut mb, "f_wide", Some((64, 8)));
    let f_narrow = build_fn(&mut mb, "f_narrow", Some((16, 8)));
    let f_unaligned = build_fn(&mut mb, "f_unaligned", Some((64, 1)));
    let f_none = build_fn(&mut mb, "f_none", None);

    let module = mb.finish();
    let ctx = test_ctx(target);
    let k_wide = canonicalize_function(&module, f_wide, &ctx).unwrap().cache_key;
    let k_narrow = canonicalize_function(&module, f_narrow, &ctx).unwrap().cache_key;
    let k_unaligned = canonicalize_function(&module, f_unaligned, &ctx).unwrap().cache_key;
    let k_none = canonicalize_function(&module, f_none, &ctx).unwrap().cache_key;
    assert_ne!(k_wide, k_narrow, "distinct param_deref byte sizes must not share cache key");
    assert_ne!(k_wide, k_unaligned, "distinct param_deref alignments must not share cache key");
    assert_ne!(k_wide, k_none, "present vs absent param_deref must not share cache key");
}
