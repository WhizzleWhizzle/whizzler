//! Per-parameter / per-return ABI attributes on `Signature` (`sret`, `byval(size, align)`,
//! `zext`, `sext`): builder, text print/parse round-trip, `WZIR` v2 codec round-trip and
//! version gate, verifier rules, interpreter extern-boundary extension, and fuzzer coverage.

use wz_ir::*;

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

/// `(ptr sret, i8 zext, ptr byval(24, 8), i16 sext) -> i16 sext` with C calling convention.
fn attr_sig() -> Signature {
    Signature::new(
        vec![TypeId::PTR, TypeId::I8, TypeId::PTR, TypeId::I16],
        vec![TypeId::I16],
        CallingConv::C,
    )
    .with_param_attrs(vec![
        ParamAttrs::SRET,
        ParamAttrs::ext(AbiExt::Zext),
        ParamAttrs::byval(24, 8),
        ParamAttrs::ext(AbiExt::Sext),
    ])
    .with_ret_attrs(vec![RetAttrs { ext: AbiExt::Sext }])
}

/// Module exercising attrs on an extern, a defined function, an `indirect_call` site and an
/// indirect `tail_call` site.
fn build_attr_module() -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(arm64_target());
    let ext_id = mb.declare_extern(
        "ext_narrow",
        Signature::new(
            vec![TypeId::I8, TypeId::I16],
            vec![TypeId::I8],
            CallingConv::C,
        )
        .with_param_attrs(vec![
            ParamAttrs::ext(AbiExt::Zext),
            ParamAttrs::ext(AbiExt::Sext),
        ])
        .with_ret_attrs(vec![RetAttrs { ext: AbiExt::Zext }]),
    );
    let callee = mb.declare_function_sig("callee", attr_sig());
    {
        let mut fb = mb.build_function(callee);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sret = fb.param(0);
        let byval = fb.param(2);
        let v = fb.load(byval, TypeId::I64, 8);
        fb.store(sret, v, 8);
        let narrow = fb.param(3);
        fb.ret(&[narrow]);
        fb.finish();
    }
    let tail = mb.declare_function_sig("tail_fwd", attr_sig());
    {
        let mut fb = mb.build_function(tail);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let args: Vec<ValueId> = (0..4).map(|i| fb.param(i)).collect();
        let fptr = fb.addr_of_func(callee);
        fb.indirect_tail_call(fptr, attr_sig(), &args, None);
        fb.finish();
    }
    let entry = mb.declare_function(
        "entry",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(entry);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        let dst = fb.create_slot(8, 8);
        let src = fb.create_slot(24, 8);
        let dst_p = fb.addr_of_slot(dst);
        let src_p = fb.addr_of_slot(src);
        let zero8 = fb.const_int(TypeId::I8, 0);
        let len = fb.const_int(TypeId::I64, 24);
        fb.memset(src_p, zero8, len, 8, false);
        fb.store(src_p, p, 8);
        let a8 = fb.cast(Opcode::Trunc, p, TypeId::I8);
        let a16 = fb.cast(Opcode::Trunc, p, TypeId::I16);
        let fptr = fb.addr_of_func(tail);
        let r = fb
            .indirect_call(fptr, attr_sig(), &[dst_p, a8, src_p, a16], None, None)
            .unwrap();
        let back = fb.load(dst_p, TypeId::I64, 8);
        let r64 = fb.cast(Opcode::SExt, r, TypeId::I64);
        let out = fb.add(back, r64);
        fb.ret(&[out]);
        fb.finish();
    }
    let _ = ext_id;
    (mb.finish(), entry)
}

#[test]
fn blocks_round_trip_through_text_and_codec() {
    let mut mb = ModuleBuilder::new(arm64_target());
    let sig = Signature::new(vec![TypeId::I64; 4], vec![], CallingConv::C).with_param_attrs(vec![
        ParamAttrs::PLAIN,
        ParamAttrs::block(0, 3),
        ParamAttrs::block(1, 3),
        ParamAttrs::block(2, 3),
    ]);
    mb.declare_extern("ext_struct", sig.clone());
    let module = mb.finish();
    let text = print_module(&module);
    let decoded = decode_module(&encode_module(&module)).unwrap();
    for read_back in [parse_module(&text).unwrap(), decoded] {
        let ext = read_back.extern_funcs.iter().find(|e| e.name == "ext_struct").unwrap();
        assert_eq!(ext.sig.param_attrs, sig.param_attrs, "{text}");
    }
}

#[test]
fn signature_attrs_are_canonical_and_queryable() {
    let plain = Signature::new(vec![TypeId::I8], vec![TypeId::I8], CallingConv::C)
        .with_param_attrs(vec![ParamAttrs::PLAIN])
        .with_ret_attrs(vec![RetAttrs::PLAIN]);
    assert!(plain.param_attrs.is_empty() && plain.ret_attrs.is_empty());
    assert_eq!(
        plain,
        Signature::new(vec![TypeId::I8], vec![TypeId::I8], CallingConv::C)
    );
    assert!(!plain.has_abi_attrs());

    let s = attr_sig();
    assert!(s.has_abi_attrs());
    assert_eq!(s.sret_index(), Some(0));
    assert_eq!(s.param_attr(1).ext, AbiExt::Zext);
    assert_eq!(
        s.param_attr(2).kind,
        ParamKind::ByVal { size: 24, align: 8 }
    );
    assert_eq!(s.ret_attr(0).ext, AbiExt::Sext);
    assert_eq!(s.param_attr(99), ParamAttrs::PLAIN);
    assert!(s.abi_attrs_eq(&s.clone()));
    assert!(!s.abi_attrs_eq(&plain));
}

#[test]
fn attrs_print_parse_and_codec_round_trip() {
    let (m, entry) = build_attr_module();
    verify_module(&m).expect("attr module verifies");

    let text = print_module(&m);
    assert!(
        text.contains("extern func @ext_narrow(i8 zext, i16 sext) -> i8 zext [cc=c"),
        "{text}"
    );
    assert!(
        text.contains("func @callee(%v0: ptr sret, %v1: i8 zext, %v2: ptr byval(24, 8), %v3: i16 sext) -> i16 sext ["),
        "{text}"
    );
    let inline = "sig((ptr sret, i8 zext, ptr byval(24, 8), i16 sext) -> i16 sext cc=c)";
    assert_eq!(
        text.matches(inline).count(),
        2,
        "indirect_call + tail_call sigs: {text}"
    );

    let reparsed = parse_module(&text).expect("printed attrs parse");
    assert_eq!(reparsed, m);
    assert_eq!(print_module(&reparsed), text);

    let bytes = encode_module(&m);
    assert_eq!(&bytes[0..8], b"WZIR\x03\x00\x00\x00");
    assert_eq!(decode_module(&bytes).expect("v3 decodes"), m);

    // Attrs never change IR-level semantics: (p & 0xffff) sign-extended + p.
    let out = Interpreter::new(&m, InterpConfig::default())
        .run(entry, &[InterpValue::i64(0x1_8001)])
        .unwrap();
    let expect = 0x1_8001i64 + i64::from(0x8001u16 as i16);
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(expect)])
    );
}

#[test]
fn codec_rejects_v1_streams_with_version_error() {
    let (m, _) = build_attr_module();
    let mut bytes = encode_module(&m);
    bytes[4] = 1; // major = 1 (pre-attribute format)
    assert_eq!(
        decode_module(&bytes).unwrap_err(),
        CodecError::UnsupportedVersion { major: 1, minor: 0 }
    );
}

#[test]
fn parser_rejects_malformed_attrs() {
    let base = "target = \"aarch64-apple-darwin\"\n\nextern func @f(PARAMS) RET [cc=c linkage=external vis=default]\n";
    let parse =
        |params: &str, ret: &str| parse_module(&base.replace("PARAMS", params).replace("RET", ret));
    assert!(parse("ptr sret, i8 zext", "-> i8 sext").is_ok());
    assert!(parse("ptr byval(16, 8)", "").is_ok());
    assert!(parse("ptr sret byval(16, 8)", "").is_err(), "two kinds");
    assert!(parse("i8 zext sext", "").is_err(), "two exts");
    assert!(
        parse("ptr byval(16)", "").is_err(),
        "byval needs size and align"
    );
    assert!(parse("i8", "-> void zext").is_err(), "ext on void return");
    // Plain-only attribute lists parse to the canonical empty form.
    let m = parse("i8, i16", "-> i8").unwrap();
    assert!(m.extern_funcs[0].sig.param_attrs.is_empty());
}

fn errs_for(sig: Signature) -> Vec<VerifyError> {
    let mut mb = ModuleBuilder::new(arm64_target());
    mb.declare_extern("x", sig);
    match verify_module(&mb.finish()) {
        Ok(()) => Vec::new(),
        Err(e) => e,
    }
}

fn assert_abi_err(sig: Signature, needle: &str) {
    let errs = errs_for(sig);
    assert!(
        errs.iter()
            .any(|e| e.kind == VerifyErrorKind::AbiAttr && e.message.contains(needle)),
        "expected AbiAttr error containing {needle:?}, got {errs:?}"
    );
}

#[test]
fn verifier_enforces_attr_rules() {
    let sig = |params: Vec<TypeId>, attrs: Vec<ParamAttrs>| {
        Signature::new(params, vec![], CallingConv::C).with_param_attrs(attrs)
    };
    assert!(errs_for(attr_sig()).is_empty());
    assert_abi_err(
        sig(vec![TypeId::I64], vec![ParamAttrs::SRET]),
        "sret param 0 must have type ptr",
    );
    assert_abi_err(
        sig(
            vec![TypeId::PTR, TypeId::PTR],
            vec![ParamAttrs::SRET, ParamAttrs::SRET],
        ),
        "at most 1",
    );
    assert_abi_err(
        sig(
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![ParamAttrs::PLAIN, ParamAttrs::PLAIN, ParamAttrs::SRET],
        ),
        "param 0 or 1",
    );
    assert_abi_err(
        sig(vec![TypeId::I64], vec![ParamAttrs::byval(8, 8)]),
        "byval param 0 must have type ptr",
    );
    assert_abi_err(
        sig(vec![TypeId::PTR], vec![ParamAttrs::byval(0, 8)]),
        "zero size",
    );
    assert_abi_err(
        sig(vec![TypeId::PTR], vec![ParamAttrs::byval(8, 3)]),
        "power of two",
    );
    assert_abi_err(
        sig(vec![TypeId::I32], vec![ParamAttrs::ext(AbiExt::Zext)]),
        "only allowed on i1/i8/i16",
    );
    assert_abi_err(
        sig(
            vec![TypeId::PTR],
            vec![ParamAttrs {
                ext: AbiExt::Sext,
                kind: ParamKind::SRet,
            }],
        ),
        "cannot be combined",
    );
    assert_abi_err(
        Signature::new(vec![], vec![TypeId::I64], CallingConv::C)
            .with_ret_attrs(vec![RetAttrs { ext: AbiExt::Sext }]),
        "return 0: zext/sext only allowed",
    );
    // Length / canonical-form invariants (bypassing the canonicalizing setters).
    let mut bad_len = Signature::new(vec![TypeId::I8, TypeId::I8], vec![], CallingConv::C);
    bad_len.param_attrs = vec![ParamAttrs::ext(AbiExt::Zext)];
    assert_abi_err(bad_len, "must be 0 or equal");
    let mut non_canon = Signature::new(vec![TypeId::I8], vec![TypeId::I8], CallingConv::C);
    non_canon.ret_attrs = vec![RetAttrs::PLAIN];
    assert_abi_err(non_canon, "non-canonical return attrs");
    // i1 / i8 / i16 all accept extension.
    assert!(
        errs_for(sig(
            vec![TypeId::I1, TypeId::I8, TypeId::I16],
            vec![
                ParamAttrs::ext(AbiExt::Zext),
                ParamAttrs::ext(AbiExt::Sext),
                ParamAttrs::ext(AbiExt::Zext)
            ],
        ))
        .is_empty()
    );
}

#[test]
fn verifier_rejects_call_site_attr_mismatch_with_known_callee() {
    let build = |site_sig: Signature| {
        let mut mb = ModuleBuilder::new(arm64_target());
        let callee = mb.declare_extern(
            "narrow",
            Signature::new(vec![TypeId::I8], vec![], CallingConv::C)
                .with_param_attrs(vec![ParamAttrs::ext(AbiExt::Sext)]),
        );
        let f = mb.declare_function("f", vec![TypeId::I8], vec![], CallingConv::C);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let fptr = fb.addr_of_func(callee);
            fb.indirect_call(fptr, site_sig, &[a], None, None);
            fb.ret(&[]);
            fb.finish();
        }
        verify_module(&mb.finish())
    };
    let matching = Signature::new(vec![TypeId::I8], vec![], CallingConv::C)
        .with_param_attrs(vec![ParamAttrs::ext(AbiExt::Sext)]);
    assert!(build(matching).is_ok());
    let errs = build(
        Signature::new(vec![TypeId::I8], vec![], CallingConv::C)
            .with_param_attrs(vec![ParamAttrs::ext(AbiExt::Zext)]),
    )
    .unwrap_err();
    assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::AbiAttr
        && e.message.contains("differ from callee")));
    // Missing attrs at the call site are also a mismatch.
    assert!(build(Signature::new(vec![TypeId::I8], vec![], CallingConv::C)).is_err());
}

fn ret_sext_image_ok(_: &mut ShadowMemory, _: &[InterpValue]) -> Result<ExternAction, InterpError> {
    Ok(ExternAction::Return(vec![InterpValue::int(
        0xFFFF_FF80,
        32,
    )]))
}

fn ret_sext_image_bad(
    _: &mut ShadowMemory,
    _: &[InterpValue],
) -> Result<ExternAction, InterpError> {
    Ok(ExternAction::Return(vec![InterpValue::int(
        0x0000_0080,
        32,
    )]))
}

fn ret_exact_width(_: &mut ShadowMemory, _: &[InterpValue]) -> Result<ExternAction, InterpError> {
    Ok(ExternAction::Return(vec![InterpValue::int(0x80, 8)]))
}

#[test]
fn interpreter_honours_return_ext_at_extern_boundary() {
    let build = |ext: AbiExt| {
        let mut mb = ModuleBuilder::new(arm64_target());
        let src = mb.declare_extern(
            "narrow_src",
            Signature::new(vec![], vec![TypeId::I8], CallingConv::C)
                .with_ret_attrs(vec![RetAttrs { ext }]),
        );
        let f = mb.declare_function("f", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(f);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let r = fb.call(src, &[], TypeId::I8, None, None).unwrap();
            let w = fb.cast(Opcode::SExt, r, TypeId::I64);
            fb.ret(&[w]);
            fb.finish();
        }
        (mb.finish(), f)
    };
    let run = |m: &Module, f: FuncId, h: ExternHandler| {
        let mut it = Interpreter::new(m, InterpConfig::default());
        it.register_extern("narrow_src", h);
        it.run(f, &[]).map(|o| o.status)
    };
    let (m, f) = build(AbiExt::Sext);
    verify_module(&m).unwrap();
    let minus_128 = InterpStatus::Returned(vec![InterpValue::i64(-128)]);
    assert_eq!(run(&m, f, ret_sext_image_ok).unwrap(), minus_128);
    assert_eq!(run(&m, f, ret_exact_width).unwrap(), minus_128);
    let err = run(&m, f, ret_sext_image_bad).unwrap_err();
    assert!(format!("{err:?}").contains("sext contract"), "{err:?}");

    let (mz, fz) = build(AbiExt::Zext);
    assert_eq!(run(&mz, fz, ret_sext_image_bad).unwrap(), minus_128);
    assert!(run(&mz, fz, ret_sext_image_ok).is_err());
}

#[test]
fn fuzzer_generates_valid_abi_attrs() {
    let generator = RandomIrGenerator::new(FuzzGenConfig::default());
    let (mut saw_sret, mut saw_byval, mut saw_ext, mut saw_indirect) = (false, false, false, false);
    for seed in 0..32u64 {
        let (m, entry) = generator.generate(seed);
        verify_module(&m).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let helper = m
            .find_func_by_name("abi_helper")
            .expect("abi_helper generated");
        let sig = m.func_signature(helper).unwrap();
        saw_sret |= sig.sret_index().is_some();
        saw_byval |= sig
            .param_attrs
            .iter()
            .any(|a| matches!(a.kind, ParamKind::ByVal { .. }));
        saw_ext |= sig.ret_attr(0).ext != AbiExt::None
            || sig.param_attrs.iter().any(|a| a.ext != AbiExt::None);
        let text = print_module(&m);
        saw_indirect |= text.contains("indirect_call") && text.contains("sret");
        assert_eq!(
            parse_module(&text).unwrap(),
            m,
            "seed {seed} text round-trip"
        );
        assert_eq!(
            decode_module(&encode_module(&m)).unwrap(),
            m,
            "seed {seed} codec"
        );
        let out = Interpreter::new(&m, InterpConfig::default())
            .run(entry, &[InterpValue::i64(seed as i64), InterpValue::i64(7)]);
        assert!(out.is_ok(), "seed {seed}: {out:?}");
    }
    assert!(saw_sret && saw_byval && saw_ext && saw_indirect);
}
