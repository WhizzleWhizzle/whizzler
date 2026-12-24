use super::*;
use wz_ir::{CallingConv, DataSection, ModuleBuilder, Signature, TypeId};
use wz_runtime::lto_envelope::LtoEnvelopeBuilder;
use wz_target::TargetSpec;

fn sample_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").expect("parse target")
}

/// Reference oracle matching the original `CallGraph` + `compute_module_effects_with_extern_nounwind`
/// + `compute_interposable_unwind_taint` pipeline for exact-equivalence testing.
fn oracle_nounwind_funcs(ir: &Module, extern_nounwind: Option<&FxHashSet<String>>) -> Vec<String> {
    if ir.functions.is_empty() {
        return Vec::new();
    }
    let cg = wz_opt::analysis::CallGraph::compute(ir);
    let effects =
        wz_opt::analysis::alias::compute_module_effects_with_extern_nounwind(ir, &cg, extern_nounwind);
    let tainted = wz_opt::passes::invoke_to_call::compute_interposable_unwind_taint(ir);
    let mut cand: FxHashSet<&str> = FxHashSet::default();
    let mut non_nw: FxHashSet<&str> = FxHashSet::default();
    for func in &ir.functions {
        let is_nw = matches!(
            func.meta.linkage,
            Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
        ) && !func.blocks.is_empty()
            && !tainted.contains(&func.id)
            && effects.get(&func.id).is_some_and(|s| s.nounwind);
        if is_nw {
            cand.insert(func.name.as_str());
        } else {
            non_nw.insert(func.name.as_str());
        }
    }
    for alias in &ir.aliases {
        non_nw.insert(alias.name.as_str());
    }
    let mut out: Vec<String> = cand
        .into_iter()
        .filter(|name| !non_nw.contains(name))
        .map(str::to_owned)
        .collect();
    out.sort();
    out
}

#[test]
fn wzlt_flag_pre_lto_done_roundtrips_both_states() {
    let ir = Module::new(sample_target());
    for done in [false, true] {
        let meta = WzModuleMeta {
            module_name: "cgu.0".to_owned(),
            pre_lto_optimized: done,
            ..WzModuleMeta::default()
        };
        let encoded = encode_wzlt_bundle_with_meta(&ir, &meta, false).expect("encode");
        let env = LtoEnvelopeRef::decode(&encoded).expect("decode env");
        assert_eq!((env.flags() & WZLT_FLAG_PRE_LTO_DONE) != 0, done);
        assert_eq!(env.flags() & WZLT_FLAG_THIN_LTO, 0);

        let (_decoded_ir, decoded_meta) = decode_wzlt_bundle_full(&encoded).expect("decode");
        assert_eq!(decoded_meta.pre_lto_optimized, done);
        assert_eq!(decoded_meta.module_name, "cgu.0");
    }
}

#[test]
fn wz_symbol_summary_roundtrips_and_tracks_local_and_global_edges() {
    let target = sample_target();
    let mut mb = ModuleBuilder::new(target);
    let sig_v = Signature::new(vec![], vec![], CallingConv::C);
    let ext_callee = mb.declare_extern("ext_callee", sig_v.clone());
    let helper = mb.declare_function_sig("priv_helper", sig_v.clone());
    let entry = mb.declare_function_sig("pub_entry", sig_v);
    mb.module_mut()
        .defined_func_mut(helper)
        .unwrap()
        .meta
        .linkage = Linkage::Internal;
    {
        let mut b = mb.build_function(helper);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(ext_callee, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    let ro_data = mb.add_data("priv_ro", 8, DataSection::Rodata, vec![1, 2, 3, 4]);
    mb.module_mut().data_objects[ro_data.index()].linkage = Linkage::Internal;
    let global_data = mb.add_data("GLOBAL_SYM", 8, DataSection::Data, vec![0; 8]);
    mb.add_data_reloc(ro_data, 0, GlobalRef::Data(global_data), 0);
    {
        let mut b = mb.build_function(entry);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(helper, &[], TypeId::VOID, None, None);
        let _ = b.addr_of_data(ro_data);
        b.ret(&[]);
        b.finish();
    }
    mb.add_alias("pub_alias", entry, Linkage::External, Visibility::Default);
    mb.add_global_asm(".nop");
    let ir = mb.finish();

    let mut meta = WzModuleMeta {
        module_name: "mod_a".to_owned(),
        used_symbols: vec!["pub_entry".to_owned()],
        pre_lto_optimized: true,
        ..WzModuleMeta::default()
    };
    meta.fn_link_sections
        .insert(entry, "__DATA,__mod_init_func".to_owned());
    meta.fn_link_sections
        .insert(helper, ".init_array".to_owned());

    let encoded = encode_wzlt_bundle_with_meta(&ir, &meta, false).expect("encode");
    let (flags, summary) =
        decode_wzlt_reach_summary_and_flags(&encoded).expect("header-only summary");
    assert_ne!(flags & WZLT_FLAG_PRE_LTO_DONE, 0);
    let owned_summary = WzSymbolSummary::from_ir_and_meta(&ir, &meta);
    assert_eq!(summary, owned_summary);
    // Direct `encode_wzrs_direct` wire bytes must be bit-identical to `from_ir_and_meta().to_binary_bytes()`.
    let env = LtoEnvelopeRef::decode(&encoded).expect("decode env");
    let reach_rec = env
        .first_of_kind(RecordKind::ReachSummary)
        .expect("ReachSummary record");
    assert_eq!(reach_rec.payload, owned_summary.to_binary_bytes().as_slice());
    assert!(summary.has_global_asm);
    assert!(summary.defined_funcs.contains(&"pub_entry".to_owned()));
    assert!(summary.defined_funcs.contains(&"pub_alias".to_owned()));
    assert!(!summary.defined_funcs.contains(&"priv_helper".to_owned()));
    assert!(summary.defined_data.contains(&"GLOBAL_SYM".to_owned()));
    assert!(
        summary
            .aliases
            .contains(&("pub_alias".to_owned(), "pub_entry".to_owned()))
    );
    assert!(summary.used_symbols.contains(&"pub_entry".to_owned()));
    assert!(
        summary
            .root_link_section_syms
            .contains(&"pub_entry".to_owned())
    );
    assert_eq!(summary.root_local_nodes.len(), 1);
    assert_eq!(summary.local_nodes.len(), 2);

    // Local helper references ext_callee; local rodata references GLOBAL_SYM.
    let flat_local_globals: FxHashSet<&str> = summary
        .local_nodes
        .iter()
        .flat_map(|(gs, _)| gs.iter().map(String::as_str))
        .collect();
    assert!(flat_local_globals.contains("ext_callee"));
    assert!(flat_local_globals.contains("GLOBAL_SYM"));

    // Exact binary round-trip.
    let raw = summary.to_binary_bytes();
    assert_eq!(WzSymbolSummary::from_binary_bytes(&raw).unwrap(), summary);

    // Legacy envelope without ReachSummary returns None cleanly.
    let legacy = LtoEnvelopeBuilder::new()
        .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
        .encode()
        .unwrap();
    assert_eq!(decode_wzlt_reach_summary(&legacy), None);

    // Corrupted/truncated WZRS bytes fail cleanly without panicking.
    assert!(WzSymbolSummary::from_binary_bytes(&raw[..raw.len() - 1]).is_err());
    let mut bad = raw.clone();
    bad[0] = b'X';
    assert!(WzSymbolSummary::from_binary_bytes(&bad).is_err());
}

#[test]
fn module_symbol_summary_roundtrips_nounwind_funcs_and_excludes_interposable_and_tainted() {
    let target = sample_target();
    let mut mb = ModuleBuilder::new(target);
    let sig_v = Signature::new(vec![], vec![], CallingConv::C);
    let pers = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let ext_unknown = mb.declare_extern("ext_unknown", sig_v.clone());

    let nw_leaf = mb.declare_function_sig("nw_leaf", sig_v.clone());
    let odr_leaf = mb.declare_function_sig("odr_leaf", sig_v.clone());
    let weak_leaf = mb.declare_function_sig("weak_leaf", sig_v.clone());
    let calls_weak = mb.declare_function_sig("calls_weak", sig_v.clone());
    let local_leaf = mb.declare_function_sig("local_leaf", sig_v.clone());
    let calls_ext = mb.declare_function_sig("calls_ext", sig_v.clone());
    let unwinding = mb.declare_function_sig("unwinding_fn", sig_v);

    mb.module_mut()
        .defined_func_mut(odr_leaf)
        .unwrap()
        .meta
        .linkage = Linkage::LinkOnceOdr;
    mb.module_mut()
        .defined_func_mut(weak_leaf)
        .unwrap()
        .meta
        .linkage = Linkage::WeakAny;
    mb.module_mut()
        .defined_func_mut(local_leaf)
        .unwrap()
        .meta
        .linkage = Linkage::Internal;
    mb.module_mut()
        .defined_func_mut(unwinding)
        .unwrap()
        .meta
        .personality = Some(pers);

    for fid in [nw_leaf, odr_leaf, weak_leaf, local_leaf] {
        let mut b = mb.build_function(fid);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.ret(&[]);
        b.finish();
    }
    {
        let mut b = mb.build_function(calls_weak);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(weak_leaf, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    {
        let mut b = mb.build_function(calls_ext);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(ext_unknown, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    {
        let mut b = mb.build_function(unwinding);
        let entry = b.create_block();
        let normal = b.create_block();
        let unwind = b.create_block();
        b.switch_to_block(entry);
        b.invoke(ext_unknown, &[], TypeId::VOID, normal, unwind, None, None);
        b.switch_to_block(normal);
        b.ret(&[]);
        b.switch_to_block(unwind);
        let (_, lp) = b.landingpad(TypeId::PTR, pers, true, Vec::new());
        b.resume(lp);
        b.finish();
    }

    mb.add_alias("alias_to_nw", nw_leaf, Linkage::External, Visibility::Default);
    let ir = mb.finish();

    let summary = ModuleSymbolSummary::from_ir_with_used("mod_nw", &ir, &[]);
    assert_eq!(
        summary.nounwind_funcs,
        vec!["nw_leaf".to_owned(), "odr_leaf".to_owned()]
    );
    assert!(summary.defined_funcs.contains(&"alias_to_nw".to_owned()));

    // Direct JSON writer round-trips including escaped quotes/backslashes.
    let mut escaped = summary.clone();
    escaped.module_name = "mod\"with\\esc\n".to_owned();
    let json = escaped.to_json_bytes();
    assert_eq!(ModuleSymbolSummary::from_json_bytes(&json).unwrap(), escaped);

    // Legacy JSON missing `nounwind_funcs` decodes cleanly with an empty list.
    let legacy_json = br#"{"module_name":"old","defined_funcs":["f"],"extern_funcs":[],"defined_data":[],"used_symbols":[]}"#;
    let legacy = ModuleSymbolSummary::from_json_bytes(legacy_json).unwrap();
    assert!(legacy.nounwind_funcs.is_empty());

    // WZLT thin bundle emits compact binary `WZMS` and round-trips via `decode_wzlt_summary`.
    let meta = WzModuleMeta {
        module_name: "mod_nw".to_owned(),
        pre_lto_optimized: true,
        ..WzModuleMeta::default()
    };
    let wzlt = encode_wzlt_bundle_with_meta(&ir, &meta, true).expect("encode thin WZLT");
    let env = LtoEnvelopeRef::decode(&wzlt).expect("decode env");
    let rec = env.first_of_kind(RecordKind::ModuleSummary).expect("ModuleSummary");
    assert!(rec.payload.starts_with(&WZMS_MAGIC));
    let decoded = decode_wzlt_summary(&wzlt).expect("decode WZLT summary");
    assert_eq!(decoded, summary);

    // Legacy JSON `RecordKind::ModuleSummary` envelope still decodes seamlessly.
    let legacy_env = LtoEnvelopeBuilder::with_flags(WZLT_FLAG_THIN_LTO)
        .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
        .add_record(RecordKind::ModuleSummary, 0, summary.to_json_bytes())
        .encode()
        .unwrap();
    assert_eq!(decode_wzlt_summary(&legacy_env).unwrap(), summary);
}

#[test]
fn target_meta_wztm_binary_roundtrip_and_legacy_json_fallback() {
    let mut mb = ModuleBuilder::new(sample_target());
    let sig_v = Signature::new(vec![], vec![], CallingConv::C);
    let f0 = mb.declare_function_sig("f0", sig_v.clone());
    let f1 = mb.declare_function_sig("f1", sig_v);
    for fid in [f0, f1] {
        let mut b = mb.build_function(fid);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.ret(&[]);
        b.finish();
    }
    let d_ext = mb.add_data("EXT_D", 8, DataSection::Data, vec![]);
    let d_def = mb.add_data("DEF_D", 8, DataSection::Rodata, vec![1, 2, 3, 4]);
    let d_alias = mb.add_data("ALIAS_D", 8, DataSection::Rodata, vec![]);
    let ir = mb.finish();

    let mut meta = WzModuleMeta {
        module_name: "cgu_meta".to_owned(),
        used_symbols: vec!["f0".to_owned(), "DEF_D".to_owned()],
        pre_lto_optimized: true,
        ..WzModuleMeta::default()
    };
    meta.extern_data.insert(d_ext);
    meta.fn_link_sections.insert(f0, ".text.hot".to_owned());
    meta.fn_link_sections.insert(f1, "__TEXT,__custom".to_owned());
    meta.data_link_sections.insert(d_def, ".rodata.pin".to_owned());
    meta.fn_aligns.insert(f0, 32);
    meta.fn_aligns.insert(f1, 64);
    meta.data_aliases
        .push((d_alias, d_def, Linkage::WeakOdr, Visibility::Hidden));

    let wzlt = encode_wzlt_bundle_with_meta(&ir, &meta, true).expect("encode");
    let env = LtoEnvelopeRef::decode(&wzlt).expect("decode env");
    let tm_rec = env.first_of_kind(RecordKind::TargetMeta).expect("TargetMeta");
    assert!(tm_rec.payload.starts_with(&WZTM_MAGIC));

    let (_dec_ir, dec_meta) = decode_wzlt_bundle_full(&wzlt).expect("decode full");
    assert_eq!(dec_meta, meta);

    // Legacy JSON TargetMeta envelope decodes identically.
    let legacy_json = serde_json::json!({
        "module_name": meta.module_name,
        "extern_data": [d_ext.raw()],
        "fn_link_sections": [[f0.raw(), ".text.hot"], [f1.raw(), "__TEXT,__custom"]],
        "data_link_sections": [[d_def.raw(), ".rodata.pin"]],
        "fn_aligns": [[f0.raw(), 32], [f1.raw(), 64]],
        "data_aliases": [[d_alias.raw(), d_def.raw(), linkage_to_tag(Linkage::WeakOdr), visibility_to_tag(Visibility::Hidden)]],
        "used_symbols": meta.used_symbols,
    })
    .to_string()
    .into_bytes();
    let legacy_env = LtoEnvelopeBuilder::with_flags(WZLT_FLAG_PRE_LTO_DONE)
        .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
        .add_record(RecordKind::TargetMeta, 0, legacy_json)
        .encode()
        .unwrap();
    let (_leg_ir, leg_meta) = decode_wzlt_bundle_full(&legacy_env).expect("decode legacy");
    assert_eq!(leg_meta, meta);
}

#[test]
fn nounwind_fast_bfs_matches_full_effect_oracle() {
    let mut mb = ModuleBuilder::new(sample_target());
    let sig_v = Signature::new(vec![], vec![], CallingConv::C);
    let sig_alloc = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C);
    let sig_memcmp = Signature::new(
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::C,
    );
    let pers = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let ext_alloc = mb.declare_extern("__rust_alloc", sig_alloc);
    let ext_memcmp = mb.declare_extern("memcmp", sig_memcmp);
    let ext_cross = mb.declare_extern("cross_cgu_nw", sig_v.clone());
    let ext_bad = mb.declare_extern("ext_unwinds", sig_v.clone());

    let scc_a = mb.declare_function_sig("scc_a", sig_v.clone());
    let scc_b = mb.declare_function_sig("scc_b", sig_v.clone());
    let calls_alloc = mb.declare_function_sig("calls_alloc", sig_v.clone());
    let calls_memcmp = mb.declare_function_sig("calls_memcmp", sig_v.clone());
    let calls_cross = mb.declare_function_sig("calls_cross", sig_v.clone());
    let calls_chain = mb.declare_function_sig("calls_chain", sig_v.clone());
    let invoke_caught = mb.declare_function_sig("invoke_caught", sig_v.clone());
    let weak_fn = mb.declare_function_sig("weak_fn", sig_v.clone());
    let unreach_taint = mb.declare_function_sig("unreach_taint", sig_v.clone());
    let calls_bad_indirect = mb.declare_function_sig("calls_bad", sig_v);

    mb.module_mut().defined_func_mut(weak_fn).unwrap().meta.linkage = Linkage::WeakAny;
    mb.module_mut().defined_func_mut(invoke_caught).unwrap().meta.personality = Some(pers);

    // Mutually recursive nounwind SCC: scc_a <-> scc_b
    for (src, dst) in [(scc_a, scc_b), (scc_b, scc_a)] {
        let mut b = mb.build_function(src);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(dst, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    // Calls allocator (nounwind)
    {
        let mut b = mb.build_function(calls_alloc);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c1 = b.const_int(TypeId::I64, 16);
        let c2 = b.const_int(TypeId::I64, 8);
        b.call(ext_alloc, &[c1, c2], TypeId::PTR, None, None);
        b.ret(&[]);
        b.finish();
    }
    // Calls memcmp (readonly C libcall, nounwind)
    {
        let mut b = mb.build_function(calls_memcmp);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.const_zero(TypeId::PTR);
        let n = b.const_int(TypeId::I64, 4);
        b.call(ext_memcmp, &[p, p, n], TypeId::I32, None, None);
        b.ret(&[]);
        b.finish();
    }
    // Cross-CGU extern nounwind chain: calls_chain -> calls_cross -> ext_cross
    {
        let mut b = mb.build_function(calls_cross);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(ext_cross, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    {
        let mut b = mb.build_function(calls_chain);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(calls_cross, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    // Invoke caught (does not resume) -> nounwind!
    {
        let mut b = mb.build_function(invoke_caught);
        let e = b.create_block();
        let n = b.create_block();
        let u = b.create_block();
        b.switch_to_block(e);
        b.invoke(ext_bad, &[], TypeId::VOID, n, u, None, None);
        b.switch_to_block(n);
        b.ret(&[]);
        b.switch_to_block(u);
        let _ = b.landingpad(TypeId::PTR, pers, true, Vec::new());
        b.ret(&[]);
        b.finish();
    }
    // WeakAny leaf + caller calling WeakAny in an unreachable block (tests taint parity)
    {
        let mut b = mb.build_function(weak_fn);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.ret(&[]);
        b.finish();
    }
    {
        let mut b = mb.build_function(unreach_taint);
        let entry = b.create_block();
        let dead = b.create_block();
        b.switch_to_block(entry);
        b.ret(&[]);
        b.switch_to_block(dead);
        b.call(weak_fn, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    // Transitive unwind caller
    {
        let mut b = mb.build_function(calls_bad_indirect);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.call(ext_bad, &[], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }
    let ir = mb.finish();

    assert_eq!(
        compute_module_nounwind_funcs_with_extern(&ir, None),
        oracle_nounwind_funcs(&ir, None)
    );
    let mut ext_nw = FxHashSet::default();
    ext_nw.insert("cross_cgu_nw".to_owned());
    let fast_with_ext = compute_module_nounwind_funcs_with_extern(&ir, Some(&ext_nw));
    assert_eq!(fast_with_ext, oracle_nounwind_funcs(&ir, Some(&ext_nw)));
    assert!(fast_with_ext.contains(&"calls_chain".to_owned()));
    assert!(fast_with_ext.contains(&"scc_a".to_owned()));
    assert!(fast_with_ext.contains(&"invoke_caught".to_owned()));
    assert!(!fast_with_ext.contains(&"unreach_taint".to_owned()));
}

#[test]
fn wztm_and_wzms_reject_truncated_bad_magic_trailing_and_overflow_counts() {
    let mut mb = ModuleBuilder::new(sample_target());
    let sig_v = Signature::new(vec![], vec![], CallingConv::C);
    let f0 = mb.declare_function_sig("f0", sig_v);
    {
        let mut b = mb.build_function(f0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        b.ret(&[]);
        b.finish();
    }
    let ir = mb.finish();
    let meta = WzModuleMeta {
        module_name: "neg_mod".to_owned(),
        used_symbols: vec!["f0".to_owned()],
        ..WzModuleMeta::default()
    };
    let wzlt = encode_wzlt_bundle_with_meta(&ir, &meta, true).expect("encode");
    let env = LtoEnvelopeRef::decode(&wzlt).expect("decode env");
    let valid_wztm = env.first_of_kind(RecordKind::TargetMeta).unwrap().payload;
    let valid_wzms = env.first_of_kind(RecordKind::ModuleSummary).unwrap().payload;

    // --- WZTM negative cases ---
    let mut out = WzModuleMeta::default();
    assert!(decode_target_meta_binary(b"WZTM", &ir, &mut out).is_err());
    assert!(decode_target_meta_binary(&valid_wztm[..valid_wztm.len() - 1], &ir, &mut out).is_err());
    let mut bad_magic = valid_wztm.to_vec();
    bad_magic[0] = b'X';
    assert!(decode_target_meta_binary(&bad_magic, &ir, &mut out).is_err());
    let mut bad_ver = valid_wztm.to_vec();
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(decode_target_meta_binary(&bad_ver, &ir, &mut out).is_err());
    let mut trailing = valid_wztm.to_vec();
    trailing.push(0xAA);
    assert!(decode_target_meta_binary(&trailing, &ir, &mut out).is_err());
    // Overflow count right after module_name (`extern_data` count = u32::MAX)
    let mut overflow_wztm = Vec::new();
    overflow_wztm.extend_from_slice(&WZTM_MAGIC);
    overflow_wztm.extend_from_slice(&WZTM_VERSION_1.to_le_bytes());
    overflow_wztm.extend_from_slice(&0u16.to_le_bytes());
    overflow_wztm.extend_from_slice(&0u32.to_le_bytes()); // empty module_name
    overflow_wztm.extend_from_slice(&u32::MAX.to_le_bytes()); // bogus extern_data count
    assert!(decode_target_meta_binary(&overflow_wztm, &ir, &mut out).is_err());

    // Malformed WZTM embedded in a valid WZLT envelope must fail closed via `decode_wzlt_bundle_full`.
    let bad_wztm_env = LtoEnvelopeBuilder::new()
        .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
        .add_record(RecordKind::TargetMeta, 0, valid_wztm[..valid_wztm.len() - 1].to_vec())
        .encode()
        .unwrap();
    assert!(decode_wzlt_bundle_full(&bad_wztm_env).is_err());

    // --- WZMS negative cases ---
    assert!(ModuleSymbolSummary::from_binary_bytes(b"WZMS").is_err());
    assert!(ModuleSymbolSummary::from_binary_bytes(&valid_wzms[..valid_wzms.len() - 1]).is_err());
    let mut bad_magic = valid_wzms.to_vec();
    bad_magic[0] = b'X';
    assert!(ModuleSymbolSummary::from_binary_bytes(&bad_magic).is_err());
    let mut bad_ver = valid_wzms.to_vec();
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(ModuleSymbolSummary::from_binary_bytes(&bad_ver).is_err());
    let mut trailing = valid_wzms.to_vec();
    trailing.push(0xBB);
    assert!(ModuleSymbolSummary::from_binary_bytes(&trailing).is_err());
    // Overflow count right after module_name (`defined_funcs` count = u32::MAX)
    let mut overflow_wzms = Vec::new();
    overflow_wzms.extend_from_slice(&WZMS_MAGIC);
    overflow_wzms.extend_from_slice(&WZMS_VERSION_1.to_le_bytes());
    overflow_wzms.extend_from_slice(&0u16.to_le_bytes());
    overflow_wzms.extend_from_slice(&0u32.to_le_bytes()); // empty module_name
    overflow_wzms.extend_from_slice(&u32::MAX.to_le_bytes()); // bogus defined_funcs count
    assert!(ModuleSymbolSummary::from_binary_bytes(&overflow_wzms).is_err());

    // Malformed WZMS embedded in a valid WZLT envelope must fail closed via `decode_wzlt_summary`.
    let bad_wzms_env = LtoEnvelopeBuilder::with_flags(WZLT_FLAG_THIN_LTO)
        .add_record(RecordKind::WzirBitcode, 0, encode_module(&ir))
        .add_record(RecordKind::ModuleSummary, 0, overflow_wzms)
        .encode()
        .unwrap();
    assert!(decode_wzlt_summary(&bad_wzms_env).is_err());
}

#[test]
fn decode_wzlt_verifies_outer_digest_and_skips_redundant_inner_hash() {
    let ir = Module::new(sample_target());
    let wzir = encode_module(&ir);
    let mut bad_inner = wzir.clone();
    let last = bad_inner.len() - 1;
    bad_inner[last] ^= 0xFF;

    // Re-wrap with a valid outer WZLT digest: outer verification passes, so
    // `decode_wzlt_bundle_full` uses `decode_module_unchecked` and succeeds.
    let mut builder = LtoEnvelopeBuilder::new();
    builder.add_record(RecordKind::WzirBitcode, 0, bad_inner);
    let mut wrapped = builder.encode().expect("encode wrapped");
    assert!(decode_wzlt_bundle_full(&wrapped).is_ok());

    // Flipping a byte in the outer WZLT payload still fails outer BLAKE3 verification.
    let tail = wrapped.len() - 1;
    wrapped[tail] ^= 0xFF;
    assert!(decode_wzlt_bundle_full(&wrapped).is_err());

    // Standalone raw `WZIR` input still runs the full checked trailer verification.
    let mut bad_raw = wzir;
    let raw_last = bad_raw.len() - 1;
    bad_raw[raw_last] ^= 0xFF;
    assert!(decode_wzlt_bundle_full(&bad_raw).is_err());
}
