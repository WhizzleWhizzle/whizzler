//! Milestone 7A integration tests covering:
//! - H1: `dllimport` / `dllexport` preservation across ICF (`FuncAlias` `/EXPORT:`),
//!   WZLT/WZCM round-trips, LTO GC/merge/partition/ThinLTO import, and object cache keys.
//! - H10: Exhaustive `X86_64Features` hashing (all 7 newly added ISA flags) across
//!   `BisimulationIcfPass`, `dedup_identical_functions`, and `mono_cache::canonicalize_function`.
//! - H8: Archive linker symbol index emission (`/`, COFF 2nd `/`, BSD `__.SYMDEF SORTED`)
//!   in `write_native_only_rlib_archive`.
//! - H11: COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`) section & `.rmeta` extraction in `rmeta_slice`.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use object::read::archive::{ArchiveFile, ArchiveKind};
use object::{Object, ObjectSymbol};
use rustc_hash::FxHashSet;
use whizzler_core::emit::artifacts::CoreTargetMachine;
use whizzler_core::emit::{
    CodegenEmitter, EmitOptions, ObjectArtifactKind, SessionCodegenSettings, X86_64Emitter,
    object_cache_key_with_kind,
};
use whizzler_core::lto::rlib_scan::write_native_only_rlib_archive;
use whizzler_core::lto::{
    LtoInputModule, dedup_identical_functions, gc_dead_module_items,
    import_thin_functions_with_dll, merge_lto_modules, partition_modules_balanced,
    split_oversized_modules,
};
use whizzler_core::module::{CoreModule, decode_core_module, encode_core_module};
use whizzler_core::pre_lto::{
    WzModuleMeta, decode_wzlt_bundle_full, encode_wzlt_bundle_full, encode_wzlt_bundle_with_meta,
};
use whizzler_core::rmeta_slice::{extract_rlib_metadata_slice, find_object_section};
use wz_ir::{
    DataId, DataSection, FuncId, FunctionMeta, Linkage, Module as IrModule, ModuleBuilder,
    Signature, TypeId, Visibility,
};
use wz_obj::{
    DataObject as ObjDataObject, DebugFormat, DefinedFunction as ObjDefinedFunction,
    Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind,
    Relocation as ObjRelocation, SectionKind, SymbolDecl, SymbolKind,
    Visibility as ObjVisibility,
};
use wz_opt::passes::BisimulationIcfPass;
use wz_opt::passes::mono_cache::{DebugInfoMode, MonoCacheContext, canonicalize_function};
use wz_opt::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
use wz_target::{Abi, Arch, CallingConv, CpuFeatures, OptLevel, Os, TargetSpec, X86_64Features};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("wz-m7a-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

fn win_x64_target() -> TargetSpec {
    TargetSpec::from_parts(Arch::X86_64, Os::Windows, Abi::Msvc).unwrap()
}

fn linux_x64_target() -> TargetSpec {
    TargetSpec::from_parts(Arch::X86_64, Os::Linux, Abi::Gnu).unwrap()
}

fn macos_arm64_target() -> TargetSpec {
    TargetSpec::from_parts(Arch::AArch64, Os::MacOs, Abi::Default).unwrap()
}

fn build_add_const_fn(
    mb: &mut ModuleBuilder,
    name: &str,
    meta: FunctionMeta,
    addend: i64,
) -> FuncId {
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let fid = mb.declare_function_with_meta(name, sig, meta);
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let p0 = fb.param(0);
    let c = fb.const_int(TypeId::I64, addend as u128);
    let res = fb.add(p0, c);
    fb.ret(&[res]);
    fid
}

fn build_call_extern_fn(
    mb: &mut ModuleBuilder,
    name: &str,
    meta: FunctionMeta,
    callee: FuncId,
    addend: i64,
) -> FuncId {
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let fid = mb.declare_function_with_meta(name, sig, meta);
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let p0 = fb.param(0);
    let called = fb
        .call(callee, &[p0], TypeId::I64, None, None)
        .expect("i64 call result");
    let c = fb.const_int(TypeId::I64, addend as u128);
    let res = fb.add(called, c);
    fb.ret(&[res]);
    fid
}

fn func_id_by_name(ir: &IrModule, name: &str) -> Option<FuncId> {
    ir.functions.iter().find(|f| f.name == name).map(|f| f.id)
}

fn extern_func_id_by_name(ir: &IrModule, name: &str) -> Option<FuncId> {
    ir.extern_funcs.iter().find(|e| e.name == name).map(|e| e.id)
}

fn data_id_by_name(ir: &IrModule, name: &str) -> Option<DataId> {
    ir.data_objects
        .iter()
        .enumerate()
        .find(|(_, d)| d.name == name)
        .map(|(i, _)| DataId::from_usize(i))
}

type X86FeatureToggle = (&'static str, fn(&mut X86_64Features));

fn seven_new_x86_features() -> [X86FeatureToggle; 7] {
    [
        ("cx16", |f| f.cx16 = true),
        ("avx_vnni", |f| f.avx_vnni = true),
        ("avx512_vnni", |f| f.avx512_vnni = true),
        ("avx512_bf16", |f| f.avx512_bf16 = true),
        ("avx512_vbmi2", |f| f.avx512_vbmi2 = true),
        ("avx_ifma", |f| f.avx_ifma = true),
        ("avx512_ifma", |f| f.avx512_ifma = true),
    ]
}

// ===========================================================================
// H1a: ICF Compaction, FuncAlias `/EXPORT:`, and `dllimport` Preservation
// ===========================================================================

#[test]
fn h1a_dllimport_dllexport_preserved_across_icf_and_func_alias_export() {
    let target = win_x64_target();
    let mut mb = ModuleBuilder::new(target);

    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let mut fn_meta = FunctionMeta::new(target.features);
    fn_meta.linkage = Linkage::External;
    fn_meta.visibility = Visibility::Default;
    fn_meta.address_significant = false;
    fn_meta.opt_level = OptLevel::Default;

    // Reserve `imp_fn` at a HIGHER FuncId than `folded_dllexport` so ICF compaction
    // shifts BOTH `survivor_dllexport` and `imp_fn` to lower FuncIds.
    let canon_fid = mb.declare_function_with_meta("canon_non_export", ext_sig.clone(), fn_meta.clone());
    let folded_fid = mb.declare_function_with_meta("folded_dllexport", ext_sig.clone(), fn_meta.clone());
    let survivor_fid = mb.declare_function_with_meta("survivor_dllexport", ext_sig.clone(), fn_meta);
    let imp_fid = mb.declare_extern("imp_fn", ext_sig);

    let fill_body = |mb: &mut ModuleBuilder, fid: FuncId, addend: i64| {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let called = fb
            .call(imp_fid, &[p0], TypeId::I64, None, None)
            .expect("i64 call");
        let c = fb.const_int(TypeId::I64, addend as u128);
        let res = fb.add(called, c);
        fb.ret(&[res]);
    };
    fill_body(&mut mb, canon_fid, 10);
    fill_body(&mut mb, folded_fid, 10);
    fill_body(&mut mb, survivor_fid, 20);

    let mut cm = CoreModule::from_ir("m7_icf_dll".to_owned(), mb.finish());
    cm.dllexport_funcs.insert(folded_fid);
    cm.dllexport_funcs.insert(survivor_fid);
    cm.dllimport_funcs.insert(imp_fid);

    CoreTargetMachine::run_opt_preserving_fn_meta(&mut cm, |ir| {
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut cache = AnalysisCache::new();
        BisimulationIcfPass.run(ir, &cfg, &mut cache, None)?;
        Ok(())
    })
    .expect("ICF pass should succeed");

    // `folded_dllexport` must have folded into a zero-byte FuncAlias pointing to `canon_non_export`.
    assert!(
        func_id_by_name(&cm.ir, "folded_dllexport").is_none(),
        "folded_dllexport body should be folded away by ICF"
    );
    let folded_alias = cm
        .ir
        .aliases
        .iter()
        .find(|a| a.name == "folded_dllexport")
        .expect("folded_dllexport must become a zero-byte FuncAlias");
    let new_canon_fid = func_id_by_name(&cm.ir, "canon_non_export").expect("canon survives");
    assert_eq!(folded_alias.target, new_canon_fid);

    // `dllexport_func_aliases` tracks ONLY the folded dllexport alias, NOT `canon_non_export`.
    assert!(cm.dllexport_func_aliases.contains("folded_dllexport"));
    assert!(!cm.dllexport_func_aliases.contains("canon_non_export"));

    // `survivor_dllexport` shifted down from FuncId(2) -> FuncId(1) and stayed in `dllexport_funcs`.
    let new_survivor_fid =
        func_id_by_name(&cm.ir, "survivor_dllexport").expect("survivor survives");
    assert_ne!(new_survivor_fid, survivor_fid, "ICF must compact FuncIds");
    assert!(cm.dllexport_funcs.contains(&new_survivor_fid));
    assert!(
        !cm.dllexport_funcs.contains(&new_canon_fid),
        "non-exported canonical function must not spuriously gain dllexport"
    );

    // `imp_fn` shifted down from FuncId(3) -> FuncId(2), stayed in `dllimport_funcs`, and was never aliased.
    let new_imp_fid = extern_func_id_by_name(&cm.ir, "imp_fn").expect("imp_fn survives");
    assert_ne!(new_imp_fid, imp_fid, "ICF must shift extern FuncIds");
    assert!(cm.dllimport_funcs.contains(&new_imp_fid));
    assert!(!cm.dllimport_funcs.contains(&imp_fid));
    assert!(!cm.ir.aliases.iter().any(|a| a.name == "imp_fn"));

    // Emit a real Windows COFF `.obj` and verify `.drectve` `/EXPORT:` and `__imp_imp_fn`!
    let emit_opts = EmitOptions {
        opt_level: OptLevel::Default,
        pic: true,
        emit_debug: false,
        object_options: ObjectOptions {
            unwind_info: true,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        },
    };
    let obj_bytes = X86_64Emitter
        .emit_wz_object(&cm, &target, &emit_opts)
        .expect("emit Windows COFF object");

    let drectve =
        find_object_section(&obj_bytes, ".drectve").expect("COFF .drectve section present");
    let drectve_str = std::str::from_utf8(drectve).expect(".drectve UTF-8");
    assert!(
        drectve_str.contains("/EXPORT:folded_dllexport"),
        "folded ICF FuncAlias must keep /EXPORT: in .drectve, got: {drectve_str:?}"
    );
    assert!(
        drectve_str.contains("/EXPORT:survivor_dllexport"),
        "surviving dllexport function must keep /EXPORT: in .drectve, got: {drectve_str:?}"
    );
    assert!(
        !drectve_str.contains("/EXPORT:canon_non_export"),
        "non-exported canonical function must NOT be exported in .drectve, got: {drectve_str:?}"
    );

    let parsed = object::File::parse(obj_bytes.as_slice()).expect("parse COFF object");
    let sym_names: HashSet<String> = parsed
        .symbols()
        .filter_map(|s| s.name().ok().map(str::to_owned))
        .collect();
    assert!(
        sym_names.contains("__imp_imp_fn"),
        "dllimport function must remain indirected via __imp_imp_fn after ICF compaction; symbols={sym_names:?}"
    );
}

// ===========================================================================
// H1b: WZLT / WZCM Round-Trip & LTO (GC, Merge, Partition, ThinLTO Import)
// ===========================================================================

#[test]
fn h1b_wzlt_and_wzcm_roundtrip_preserve_dll_storage_metadata() {
    let target = win_x64_target();
    let mut mb = ModuleBuilder::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

    let exp_fn = build_add_const_fn(&mut mb, "exp_fn", meta.clone(), 7);
    let imp_fn = mb.declare_extern("imp_fn", sig);
    mb.add_alias("exp_alias", exp_fn, Linkage::External, Visibility::Default);

    let exp_data = mb.add_data("exp_data", 8, DataSection::Data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let imp_data = mb.add_data("imp_data", 8, DataSection::Data, Vec::new());

    let mut cm = CoreModule::from_ir("dll_rt".to_owned(), mb.finish());
    cm.extern_data.insert(imp_data);
    cm.dllimport_funcs.insert(imp_fn);
    cm.dllimport_data.insert(imp_data);
    cm.dllexport_funcs.insert(exp_fn);
    cm.dllexport_data.insert(exp_data);
    cm.dllexport_func_aliases.insert("exp_alias".to_owned());

    // 1. WZLT round-trip.
    let wzlt = encode_wzlt_bundle_full(&cm, false).expect("encode WZLT");
    let (dec_ir, dec_meta) = decode_wzlt_bundle_full(&wzlt).expect("decode WZLT");
    assert_eq!(dec_meta.dllimport_funcs, cm.dllimport_funcs);
    assert_eq!(dec_meta.dllimport_data, cm.dllimport_data);
    assert_eq!(dec_meta.dllexport_funcs, cm.dllexport_funcs);
    assert_eq!(dec_meta.dllexport_data, cm.dllexport_data);
    assert_eq!(dec_meta.dllexport_func_aliases, cm.dllexport_func_aliases);

    // 2. WZCM round-trip.
    let wzcm = encode_core_module(&cm).expect("encode WZCM");
    let dec_cm = decode_core_module(&wzcm).expect("decode WZCM");
    assert_eq!(dec_cm.dllimport_funcs, cm.dllimport_funcs);
    assert_eq!(dec_cm.dllimport_data, cm.dllimport_data);
    assert_eq!(dec_cm.dllexport_funcs, cm.dllexport_funcs);
    assert_eq!(dec_cm.dllexport_data, cm.dllexport_data);
    assert_eq!(dec_cm.dllexport_func_aliases, cm.dllexport_func_aliases);

    // 3. Backward-compatible empty-DLL WZLT round-trip (`WZTM_FLAG_DLL_STORAGE` omitted).
    let plain_meta = WzModuleMeta::with_extern_data("plain".to_owned(), dec_meta.extern_data);
    let plain_wzlt = encode_wzlt_bundle_with_meta(&dec_ir, &plain_meta, false).expect("encode plain");
    let (_, plain_dec) = decode_wzlt_bundle_full(&plain_wzlt).expect("decode plain");
    assert!(plain_dec.dllimport_funcs.is_empty());
    assert!(plain_dec.dllimport_data.is_empty());
    assert!(plain_dec.dllexport_funcs.is_empty());
    assert!(plain_dec.dllexport_data.is_empty());
    assert!(plain_dec.dllexport_func_aliases.is_empty());
}

#[test]
fn h1b_lto_gc_preserves_dllexport_roots_and_remaps_all_dll_sets() {
    let target = win_x64_target();
    let mut mb = ModuleBuilder::new(target);
    let mut local_meta = FunctionMeta::new(target.features);
    local_meta.linkage = Linkage::Internal;
    let mut ext_meta = FunctionMeta::new(target.features);
    ext_meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

    // Place dead items at index 0 so GC shifts every surviving FuncId and DataId!
    let _dead_fn = build_add_const_fn(&mut mb, "dead_internal_fn", local_meta, 1);
    let imp_fn = mb.declare_extern("imp_helper", sig.clone());
    let _dead_data = mb.add_data("dead_data", 8, DataSection::Rodata, vec![0; 8]);
    let imp_data = mb.add_data("imp_global", 8, DataSection::Data, Vec::new());
    let exp_data = mb.add_data("exp_global", 8, DataSection::Data, vec![42; 8]);

    let exp_fn = mb.declare_function_with_meta("exp_root_fn", sig, ext_meta.clone());
    {
        let mut fb = mb.build_function(exp_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let ptr = fb.addr_of_data(imp_data);
        let loaded = fb.load(ptr, TypeId::I64, 8);
        let sum = fb.add(p0, loaded);
        let res = fb.call(imp_fn, &[sum], TypeId::I64, None, None).unwrap();
        fb.ret(&[res]);
    }
    let alias_target = build_add_const_fn(&mut mb, "alias_target_fn", ext_meta, 99);
    mb.add_alias(
        "exp_alias_root",
        alias_target,
        Linkage::External,
        Visibility::Default,
    );

    let mut ir = mb.finish();
    let mut meta = WzModuleMeta::default();
    meta.extern_data.insert(imp_data);
    meta.dllimport_funcs.insert(imp_fn);
    meta.dllimport_data.insert(imp_data);
    meta.dllexport_funcs.insert(exp_fn);
    meta.dllexport_data.insert(exp_data);
    meta.dllexport_func_aliases
        .insert("exp_alias_root".to_owned());

    // Exact empty root set: ONLY `dllexport_*` keeps exported symbols and their callees alive.
    let empty_roots: HashSet<String> = HashSet::new();
    gc_dead_module_items(&mut ir, &mut meta, Some(&empty_roots));

    assert!(func_id_by_name(&ir, "dead_internal_fn").is_none());
    assert!(data_id_by_name(&ir, "dead_data").is_none());

    let new_exp_fn = func_id_by_name(&ir, "exp_root_fn").expect("dllexport func rooted");
    let new_imp_fn = extern_func_id_by_name(&ir, "imp_helper").expect("dllimport callee kept");
    let new_exp_data = data_id_by_name(&ir, "exp_global").expect("dllexport data rooted");
    let new_imp_data = data_id_by_name(&ir, "imp_global").expect("dllimport data kept");
    assert!(ir.aliases.iter().any(|a| a.name == "exp_alias_root"));
    assert!(func_id_by_name(&ir, "alias_target_fn").is_some());

    assert_ne!(new_exp_fn, exp_fn, "GC must compact FuncIds");
    assert_ne!(new_exp_data, exp_data, "GC must compact DataIds");
    assert!(meta.dllexport_funcs.contains(&new_exp_fn));
    assert!(meta.dllimport_funcs.contains(&new_imp_fn));
    assert!(meta.dllexport_data.contains(&new_exp_data));
    assert!(meta.dllimport_data.contains(&new_imp_data));
    assert!(meta.dllexport_func_aliases.contains("exp_alias_root"));
}

#[test]
fn h1b_lto_merge_drops_locally_resolved_dllimport_and_preserves_exports() {
    let target = win_x64_target();
    let mut ext_meta = FunctionMeta::new(target.features);
    ext_meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

    // Module A imports two functions and two globals as `dllimport`, and exports `caller_a`.
    let mut mb_a = ModuleBuilder::new(target);
    let ext_only_fn = mb_a.declare_extern("external_only_fn", sig.clone());
    let local_res_fn = mb_a.declare_extern("resolved_locally_fn", sig.clone());
    let ext_only_data = mb_a.add_data("external_only_data", 8, DataSection::Data, Vec::new());
    let local_res_data = mb_a.add_data("resolved_locally_data", 8, DataSection::Data, Vec::new());
    let caller_a = mb_a.declare_function_with_meta("caller_a", sig, ext_meta.clone());
    {
        let mut fb = mb_a.build_function(caller_a);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let r1 = fb.call(ext_only_fn, &[p0], TypeId::I64, None, None).unwrap();
        let r2 = fb.call(local_res_fn, &[r1], TypeId::I64, None, None).unwrap();
        let p_ext = fb.addr_of_data(ext_only_data);
        let v_ext = fb.load(p_ext, TypeId::I64, 8);
        let p_loc = fb.addr_of_data(local_res_data);
        let v_loc = fb.load(p_loc, TypeId::I64, 8);
        let s1 = fb.add(r2, v_ext);
        let s2 = fb.add(s1, v_loc);
        fb.ret(&[s2]);
    }
    let mut meta_a = WzModuleMeta {
        module_name: "mod_a".to_owned(),
        ..WzModuleMeta::default()
    };
    meta_a.extern_data.insert(ext_only_data);
    meta_a.extern_data.insert(local_res_data);
    meta_a.dllimport_funcs.insert(ext_only_fn);
    meta_a.dllimport_funcs.insert(local_res_fn);
    meta_a.dllimport_data.insert(ext_only_data);
    meta_a.dllimport_data.insert(local_res_data);
    meta_a.dllexport_funcs.insert(caller_a);

    // Module B defines `resolved_locally_fn` and `resolved_locally_data` locally inside the LTO unit!
    let mut mb_b = ModuleBuilder::new(target);
    let _def_fn = build_add_const_fn(&mut mb_b, "resolved_locally_fn", ext_meta, 5);
    let _def_data = mb_b.add_data("resolved_locally_data", 8, DataSection::Data, vec![7; 8]);
    let exp_b_data = mb_b.add_data("exported_b_data", 8, DataSection::Data, vec![9; 8]);
    let mut meta_b = WzModuleMeta {
        module_name: "mod_b".to_owned(),
        ..WzModuleMeta::default()
    };
    meta_b.dllexport_data.insert(exp_b_data);

    let inputs = vec![
        LtoInputModule {
            crate_name: "a".to_owned(),
            is_local: true,
            ir: mb_a.finish(),
            meta: meta_a,
        },
        LtoInputModule {
            crate_name: "b".to_owned(),
            is_local: true,
            ir: mb_b.finish(),
            meta: meta_b,
        },
    ];

    let empty_roots: HashSet<String> = HashSet::new();
    let (merged_ir, merged_meta) =
        merge_lto_modules(inputs, Some(&empty_roots)).expect("merge LTO modules");

    // `caller_a` and `exported_b_data` remain `dllexport` and are NOT internalized.
    let m_caller = func_id_by_name(&merged_ir, "caller_a").expect("caller_a merged");
    assert!(merged_meta.dllexport_funcs.contains(&m_caller));
    assert_eq!(
        merged_ir.defined_func(m_caller).unwrap().meta.linkage,
        Linkage::External
    );
    let m_exp_b = data_id_by_name(&merged_ir, "exported_b_data").expect("exported_b_data merged");
    assert!(merged_meta.dllexport_data.contains(&m_exp_b));
    assert_eq!(merged_ir.data_objects[m_exp_b.index()].linkage, Linkage::External);

    // Truly external symbols keep `dllimport`.
    let m_ext_fn = extern_func_id_by_name(&merged_ir, "external_only_fn").expect("ext fn merged");
    let m_ext_data = data_id_by_name(&merged_ir, "external_only_data").expect("ext data merged");
    assert!(merged_meta.dllimport_funcs.contains(&m_ext_fn));
    assert!(merged_meta.dllimport_data.contains(&m_ext_data));

    // Locally resolved symbols MUST drop `dllimport` so they bind directly!
    let m_res_fn = func_id_by_name(&merged_ir, "resolved_locally_fn").expect("local fn merged");
    let m_res_data =
        data_id_by_name(&merged_ir, "resolved_locally_data").expect("local data merged");
    assert!(!merged_meta.dllimport_funcs.contains(&m_res_fn));
    assert!(!merged_meta.dllimport_data.contains(&m_res_data));
    assert!(!merged_meta.extern_data.contains(&m_res_data));
}

#[test]
fn h1b_partition_split_and_thin_import_propagate_dll_storage() {
    let target = win_x64_target();
    let mut ext_meta = FunctionMeta::new(target.features);
    ext_meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

    // 1. Test `split_oversized_modules` + `partition_modules_balanced`.
    let mut mb = ModuleBuilder::new(target);
    let imp_fn = mb.declare_extern("dll_imp_f", sig.clone());
    let imp_data = mb.add_data("dll_imp_d", 8, DataSection::Data, Vec::new());
    let exp_data = mb.add_data("dll_exp_d", 8, DataSection::Data, vec![3; 8]);
    let f0 = build_call_extern_fn(&mut mb, "part_f0", ext_meta.clone(), imp_fn, 1);
    let f1 = mb.declare_function_with_meta("part_f1", sig.clone(), ext_meta.clone());
    {
        let mut fb = mb.build_function(f1);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let ptr = fb.addr_of_data(imp_data);
        let v = fb.load(ptr, TypeId::I64, 8);
        let c = fb.call(f0, &[p0], TypeId::I64, None, None).unwrap();
        let sum = fb.add(c, v);
        fb.ret(&[sum]);
    }
    mb.add_alias("part_f0_alias", f0, Linkage::External, Visibility::Default);

    let mut meta = WzModuleMeta {
        module_name: "big_win".to_owned(),
        ..WzModuleMeta::default()
    };
    meta.extern_data.insert(imp_data);
    meta.dllimport_funcs.insert(imp_fn);
    meta.dllimport_data.insert(imp_data);
    meta.dllexport_funcs.insert(f0);
    meta.dllexport_funcs.insert(f1);
    meta.dllexport_data.insert(exp_data);
    meta.dllexport_func_aliases.insert("part_f0_alias".to_owned());

    let input = LtoInputModule {
        crate_name: "big_win".to_owned(),
        is_local: true,
        ir: mb.finish(),
        meta,
    };
    let chunks = split_oversized_modules(vec![input], 1, 1);
    assert!(chunks.len() >= 2, "must split into >= 2 chunks");

    let parts = partition_modules_balanced(chunks, 2).expect("partition modules");
    let mut saw_f0_exp = false;
    let mut saw_f1_exp = false;
    let mut saw_alias_exp = false;
    let mut saw_data_exp = false;
    let mut saw_fn_imp = false;
    let mut saw_data_imp = false;
    for (p_ir, p_meta) in &parts {
        if let Some(fid) = func_id_by_name(p_ir, "part_f0") {
            assert!(p_meta.dllexport_funcs.contains(&fid));
            saw_f0_exp = true;
        }
        if let Some(fid) = func_id_by_name(p_ir, "part_f1") {
            assert!(p_meta.dllexport_funcs.contains(&fid));
            saw_f1_exp = true;
        }
        if p_ir.aliases.iter().any(|a| a.name == "part_f0_alias") {
            assert!(p_meta.dllexport_func_aliases.contains("part_f0_alias"));
            saw_alias_exp = true;
        }
        if let Some(did) = data_id_by_name(p_ir, "dll_exp_d")
            && !p_meta.extern_data.contains(&did)
        {
            assert!(p_meta.dllexport_data.contains(&did));
            saw_data_exp = true;
        }
        if let Some(fid) = extern_func_id_by_name(p_ir, "dll_imp_f") {
            assert!(p_meta.dllimport_funcs.contains(&fid));
            saw_fn_imp = true;
        }
        if let Some(did) = data_id_by_name(p_ir, "dll_imp_d") {
            assert!(p_meta.dllimport_data.contains(&did));
            saw_data_imp = true;
        }
        // Cross-chunk reference to sibling `part_f0` must NEVER be marked `dllimport`!
        if let Some(fid) = extern_func_id_by_name(p_ir, "part_f0") {
            assert!(!p_meta.dllimport_funcs.contains(&fid));
        }
    }
    assert!(
        saw_f0_exp && saw_f1_exp && saw_alias_exp && saw_data_exp && saw_fn_imp && saw_data_imp,
        "all DLL metadata must survive splitting and partitioning"
    );

    // 2. Test `import_thin_functions_with_dll`: importing a helper propagates `dllimport`
    //    for both external functions and external data referenced inside the imported body.
    let mut src_mb = ModuleBuilder::new(target);
    let src_dll_fn = src_mb.declare_extern("win_kernel_fn", sig.clone());
    let src_dll_data = src_mb.add_data("win_kernel_var", 8, DataSection::Data, Vec::new());
    let src_helper = src_mb.declare_function_with_meta("src_helper", sig.clone(), ext_meta.clone());
    {
        let mut fb = src_mb.build_function(src_helper);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let ptr = fb.addr_of_data(src_dll_data);
        let v = fb.load(ptr, TypeId::I64, 8);
        let r = fb.call(src_dll_fn, &[p0], TypeId::I64, None, None).unwrap();
        let sum = fb.add(r, v);
        fb.ret(&[sum]);
    }
    let src_ir = src_mb.finish();
    let mut src_ext_data = FxHashSet::default();
    src_ext_data.insert(src_dll_data);
    let mut src_dll_fns = FxHashSet::default();
    src_dll_fns.insert(src_dll_fn);
    let mut src_dll_datas = FxHashSet::default();
    src_dll_datas.insert(src_dll_data);

    let mut dst_mb = ModuleBuilder::new(target);
    let dst_ext_helper = dst_mb.declare_extern("src_helper", sig);
    let _dst_caller = build_call_extern_fn(&mut dst_mb, "dst_entry", ext_meta, dst_ext_helper, 0);
    let mut dst_ir = dst_mb.finish();
    let mut dst_ext_data = FxHashSet::default();
    let mut dst_dll_fns = FxHashSet::default();
    let mut dst_dll_datas = FxHashSet::default();

    let plan = vec![(0usize, "src_helper".to_owned())];
    import_thin_functions_with_dll(
        &mut dst_ir,
        &mut dst_ext_data,
        &mut dst_dll_fns,
        &mut dst_dll_datas,
        1,
        &plan,
        |idx| {
            (idx == 0).then_some((&src_ir, &src_ext_data, &src_dll_fns, &src_dll_datas))
        },
    );

    let imported_fn =
        extern_func_id_by_name(&dst_ir, "win_kernel_fn").expect("dllimport callee declared");
    let imported_data =
        data_id_by_name(&dst_ir, "win_kernel_var").expect("dllimport data declared");
    assert!(dst_dll_fns.contains(&imported_fn));
    assert!(dst_dll_datas.contains(&imported_data));
}

// ===========================================================================
// H1c: Object Cache Key Distinguishes All DLL Storage Sets
// ===========================================================================

#[test]
fn h1c_object_cache_key_distinguishes_dll_storage_metadata() {
    let target = win_x64_target();
    let mut mb = ModuleBuilder::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.linkage = Linkage::External;
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

    let def_fn = build_add_const_fn(&mut mb, "f_def", meta, 3);
    let ext_fn = mb.declare_extern("f_ext", sig);
    mb.add_alias("f_alias", def_fn, Linkage::External, Visibility::Default);
    let def_data = mb.add_data("d_def", 8, DataSection::Data, vec![1; 8]);
    let ext_data = mb.add_data("d_ext", 8, DataSection::Data, Vec::new());

    let mut base = CoreModule::from_ir("cache_dll".to_owned(), mb.finish());
    base.extern_data.insert(ext_data);

    let build_id = [0x5Au8; 32];
    let settings = SessionCodegenSettings::default();
    let opts = EmitOptions::default();
    let key_of = |cm: &CoreModule| {
        object_cache_key_with_kind(
            &build_id,
            &settings,
            &target,
            &X86_64Emitter,
            &opts,
            cm,
            ObjectArtifactKind::NativeOnly,
            None,
        )
    };

    let k_base = key_of(&base);

    let mut m_imp_fn = base.clone();
    m_imp_fn.dllimport_funcs.insert(ext_fn);
    let k_imp_fn = key_of(&m_imp_fn);

    let mut m_imp_data = base.clone();
    m_imp_data.dllimport_data.insert(ext_data);
    let k_imp_data = key_of(&m_imp_data);

    let mut m_exp_fn = base.clone();
    m_exp_fn.dllexport_funcs.insert(def_fn);
    let k_exp_fn = key_of(&m_exp_fn);

    let mut m_exp_data = base.clone();
    m_exp_data.dllexport_data.insert(def_data);
    let k_exp_data = key_of(&m_exp_data);

    let mut m_exp_alias = base.clone();
    m_exp_alias.dllexport_func_aliases.insert("f_alias".to_owned());
    let k_exp_alias = key_of(&m_exp_alias);

    let all_keys: HashSet<[u8; 32]> =
        [k_base, k_imp_fn, k_imp_data, k_exp_fn, k_exp_data, k_exp_alias]
            .into_iter()
            .collect();
    assert_eq!(
        all_keys.len(),
        6,
        "each DLL storage-class set must produce a distinct object cache key"
    );
}

// ===========================================================================
// H10: All 7 Newly Added `X86_64Features` Hashed in ICF, LTO Dedup & mono_cache
// ===========================================================================

#[test]
fn h10_icf_dedup_and_mono_cache_distinguish_all_seven_new_x86_64_features() {
    let base_feats = X86_64Features::baseline();
    let base_target = linux_x64_target()
        .with_features(CpuFeatures::X86_64(base_feats))
        .unwrap();

    // Sanity check: matching baseline features DO fold in ICF and DO dedup across modules.
    {
        let mut mb = ModuleBuilder::new(base_target);
        let mut fm = FunctionMeta::new(CpuFeatures::X86_64(base_feats));
        fm.linkage = Linkage::Internal;
        fm.address_significant = false;
        fm.opt_level = OptLevel::Default;
        let _ = build_add_const_fn(&mut mb, "same_a", fm.clone(), 42);
        let _ = build_add_const_fn(&mut mb, "same_b", fm, 42);
        let mut ir = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, base_target);
        let mut cache = AnalysisCache::new();
        BisimulationIcfPass
            .run(&mut ir, &cfg, &mut cache, None)
            .expect("baseline ICF");
        assert_eq!(ir.functions.len(), 1, "matching-feature functions must fold");
    }

    for (feat_name, enable_feat) in seven_new_x86_features() {
        let mut mutated = base_feats;
        enable_feat(&mut mutated);
        let feat_cpu = CpuFeatures::X86_64(mutated);
        let base_cpu = CpuFeatures::X86_64(base_feats);

        // 1. ICF (`BisimulationIcfPass`) must NOT merge baseline with `feat_name`.
        {
            let mut mb = ModuleBuilder::new(base_target);
            let mut m_base = FunctionMeta::new(base_cpu);
            m_base.linkage = Linkage::Internal;
            m_base.address_significant = false;
            m_base.opt_level = OptLevel::Default;
            let mut m_feat = m_base.clone();
            m_feat.target_features = feat_cpu;

            let _ = build_add_const_fn(&mut mb, "f_base", m_base, 42);
            let _ = build_add_const_fn(&mut mb, "f_feat", m_feat, 42);
            let mut ir = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, base_target);
            let mut cache = AnalysisCache::new();
            BisimulationIcfPass
                .run(&mut ir, &cfg, &mut cache, None)
                .expect("ICF run");
            assert_eq!(
                ir.functions.len(),
                2,
                "ICF must NOT fold functions differing in X86_64Features::{feat_name}"
            );
        }

        // 2. LTO cross-module dedup (`dedup_identical_functions`) must NOT merge baseline with `feat_name`.
        {
            let rust_sym = "_ZN3m7a3fnx17h0123456789abcdefE";
            let make_mod = |name: &str, cpu: CpuFeatures| {
                let mut mb = ModuleBuilder::new(base_target);
                let mut fm = FunctionMeta::new(cpu);
                fm.linkage = Linkage::Internal;
                fm.address_significant = false;
                fm.opt_level = OptLevel::Default;
                let _ = build_add_const_fn(&mut mb, rust_sym, fm, 42);
                LtoInputModule {
                    crate_name: name.to_owned(),
                    is_local: true,
                    ir: mb.finish(),
                    meta: WzModuleMeta {
                        module_name: name.to_owned(),
                        ..WzModuleMeta::default()
                    },
                }
            };
            let mut mismatched = vec![make_mod("m0", base_cpu), make_mod("m1", feat_cpu)];
            assert_eq!(
                dedup_identical_functions(&mut mismatched),
                0,
                "LTO dedup must NOT merge functions differing in X86_64Features::{feat_name}"
            );
            let mut matched = vec![make_mod("m0", feat_cpu), make_mod("m1", feat_cpu)];
            assert_eq!(
                dedup_identical_functions(&mut matched),
                1,
                "LTO dedup must merge functions with matching X86_64Features::{feat_name}"
            );
        }

        // 3. `mono_cache::canonicalize_function` must produce distinct keys for `feat_name`
        //    (both via per-function `target_features` and via `ctx.target.features`).
        {
            let make_ir = |cpu: CpuFeatures| {
                let mut mb = ModuleBuilder::new(base_target);
                let mut fm = FunctionMeta::new(cpu);
                fm.linkage = Linkage::External;
                fm.opt_level = OptLevel::Default;
                let fid = build_add_const_fn(&mut mb, "mono_fn", fm, 42);
                (mb.finish(), fid)
            };
            let (ir_base, fid_base) = make_ir(base_cpu);
            let (ir_feat, fid_feat) = make_ir(feat_cpu);
            let ctx_base = MonoCacheContext {
                compiler_fingerprint: b"test-fp",
                target: base_target,
                cpu_tune: "x86-64",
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
            };
            let canon_base = canonicalize_function(&ir_base, fid_base, &ctx_base)
                .expect("canonicalize baseline");
            let canon_fn_feat = canonicalize_function(&ir_feat, fid_feat, &ctx_base)
                .expect("canonicalize per-fn feature");
            assert_ne!(
                canon_base.cache_key, canon_fn_feat.cache_key,
                "mono_cache must hash per-function X86_64Features::{feat_name}"
            );

            let mut ctx_feat = ctx_base;
            ctx_feat.target = base_target.with_features(feat_cpu).unwrap();
            let canon_tgt_feat = canonicalize_function(&ir_base, fid_base, &ctx_feat)
                .expect("canonicalize target feature");
            assert_ne!(
                canon_base.cache_key, canon_tgt_feat.cache_key,
                "mono_cache must hash target X86_64Features::{feat_name}"
            );
        }
    }
}

// ===========================================================================
// H8: Archive Symbol Index in `write_native_only_rlib_archive`
// ===========================================================================

fn make_simple_native_object(
    target: TargetSpec,
    fn_names: &[&str],
    data_names: &[&str],
    undef_fn_name: Option<&str>,
) -> Vec<u8> {
    let mut obj = ObjectModule::new(target);
    obj.options = ObjectOptions {
        unwind_info: false,
        debug_format: DebugFormat::None,
        emit_addrsig: false,
        ..ObjectOptions::default()
    };
    let mut next_id = 0u32;
    let undef_id = undef_fn_name.map(|name| {
        let id = ObjSymbolId(next_id);
        next_id += 1;
        obj.extern_symbols.push(SymbolDecl {
            id,
            name: name.to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
        id
    });

    let code_bytes: Vec<u8> = match target.arch {
        Arch::AArch64 => 0xD65F_03C0u32.to_le_bytes().to_vec(), // `ret`
        Arch::X86_64 => {
            if undef_id.is_some() {
                vec![0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3] // `call rel32; ret`
            } else {
                vec![0xC3] // `ret`
            }
        }
        Arch::Wasm32 => vec![0x0B],
    };

    for (i, &name) in fn_names.iter().enumerate() {
        let id = ObjSymbolId(next_id);
        next_id += 1;
        let relocs = if i == 0
            && target.arch == Arch::X86_64
            && let Some(uid) = undef_id
        {
            let kind = if target.os == Os::Windows {
                RelocKind::CoffRel32
            } else {
                RelocKind::CallRel32
            };
            vec![ObjRelocation {
                offset: 1,
                symbol: uid,
                kind,
                addend: 0,
            }]
        } else {
            Vec::new()
        };
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id,
                name: name.to_owned(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: code_bytes.clone(),
            align: 4,
            relocs,
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    for &name in data_names {
        let id = ObjSymbolId(next_id);
        next_id += 1;
        obj.data.push(ObjDataObject {
            symbol: SymbolDecl {
                id,
                name: name.to_owned(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Data,
            bytes: vec![1, 2, 3, 4],
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    wz_obj::write_object(&target, &obj, &obj.options).expect("write test native object")
}

#[test]
fn h8_write_native_only_rlib_archive_emits_valid_symbol_indices() {
    let dir = temp_dir("archive-symtab");
    let tmpl = dir.join("__WZ_PART__.rlib").to_string_lossy().into_owned();
    let mut temp_archives = Vec::new();

    // 1. Linux ELF64 GNU archive (`/`, long-name `//`, member offset lookup).
    {
        let elf_target = linux_x64_target();
        let obj_a = make_simple_native_object(elf_target, &["alpha_fn"], &["alpha_global"], None);
        let obj_b = make_simple_native_object(elf_target, &["beta_fn"], &[], Some("alpha_fn"));
        let members = vec![
            ("mod_a.o".to_owned(), obj_a),
            ("very_long_elf_member_name_beta.o".to_owned(), obj_b),
        ];
        let ar_path = write_native_only_rlib_archive(
            &elf_target,
            &tmpl,
            "elf_crate",
            &members,
            &mut temp_archives,
        )
        .expect("write ELF archive")
        .expect("non-empty archive");
        let bytes = std::fs::read(&ar_path).expect("read ELF archive");
        let archive = ArchiveFile::parse(bytes.as_slice()).expect("parse ELF archive");
        assert_eq!(archive.kind(), ArchiveKind::Gnu);

        let sym_iter = archive
            .symbols()
            .expect("parse GNU symtab")
            .expect("GNU symtab present");
        let mut sym_to_member: BTreeMap<String, String> = BTreeMap::new();
        for sym_res in sym_iter {
            let sym = sym_res.expect("valid archive symbol");
            let member = archive
                .member(sym.offset())
                .expect("symbol offset must resolve to valid member header");
            let sym_name = std::str::from_utf8(sym.name()).unwrap().to_owned();
            let mem_name = std::str::from_utf8(member.name()).unwrap().to_owned();
            sym_to_member.insert(sym_name, mem_name);
        }
        assert_eq!(sym_to_member.get("alpha_fn").map(String::as_str), Some("mod_a.o"));
        assert_eq!(
            sym_to_member.get("alpha_global").map(String::as_str),
            Some("mod_a.o")
        );
        assert_eq!(
            sym_to_member.get("beta_fn").map(String::as_str),
            Some("very_long_elf_member_name_beta.o")
        );
        assert_eq!(sym_to_member.len(), 3, "no undefined symbols in archive index");
    }

    // 2. Windows COFF archive (1st `/` + COFF 2nd `/` sorted index + NUL-terminated `//`).
    {
        let coff_target = win_x64_target();
        let obj_a =
            make_simple_native_object(coff_target, &["win_z_fn"], &["win_a_data"], None);
        let obj_b =
            make_simple_native_object(coff_target, &["win_m_fn"], &[], Some("win_z_fn"));
        let members = vec![
            ("win_a.obj".to_owned(), obj_a),
            ("very_long_coff_member_name_b.obj".to_owned(), obj_b),
        ];
        let ar_path = write_native_only_rlib_archive(
            &coff_target,
            &tmpl,
            "coff_crate",
            &members,
            &mut temp_archives,
        )
        .expect("write COFF archive")
        .expect("non-empty archive");
        let bytes = std::fs::read(&ar_path).expect("read COFF archive");
        let archive = ArchiveFile::parse(bytes.as_slice()).expect("parse COFF archive");
        assert_eq!(
            archive.kind(),
            ArchiveKind::Coff,
            "COFF archive must contain 1st and 2nd `/` linker members"
        );

        let sym_iter = archive
            .symbols()
            .expect("parse COFF 2nd linker member")
            .expect("COFF symtab present");
        let mut names_in_order = Vec::new();
        let mut sym_to_member: BTreeMap<String, String> = BTreeMap::new();
        for sym_res in sym_iter {
            let sym = sym_res.expect("valid COFF archive symbol");
            let member = archive
                .member(sym.offset())
                .expect("COFF 2nd member 1-based index must resolve to valid member");
            let sym_name = std::str::from_utf8(sym.name()).unwrap().to_owned();
            let mem_name = std::str::from_utf8(member.name()).unwrap().to_owned();
            names_in_order.push(sym_name.clone());
            sym_to_member.insert(sym_name, mem_name);
        }
        assert_eq!(names_in_order, vec!["win_a_data", "win_m_fn", "win_z_fn"]);
        assert_eq!(
            sym_to_member.get("win_a_data").map(String::as_str),
            Some("win_a.obj")
        );
        assert_eq!(
            sym_to_member.get("win_z_fn").map(String::as_str),
            Some("win_a.obj")
        );
        assert_eq!(
            sym_to_member.get("win_m_fn").map(String::as_str),
            Some("very_long_coff_member_name_b.obj")
        );
    }

    // 3. macOS Mach-O BSD archive (`__.SYMDEF SORTED`, 8-byte aligned members).
    {
        let macho_target = macos_arm64_target();
        let obj_a = make_simple_native_object(macho_target, &["macho_zeta"], &[], None);
        let obj_b = make_simple_native_object(macho_target, &["macho_alpha"], &[], None);
        let members = vec![
            ("macho_a.o".to_owned(), obj_a),
            ("macho_b.o".to_owned(), obj_b),
        ];
        let ar_path = write_native_only_rlib_archive(
            &macho_target,
            &tmpl,
            "macho_crate",
            &members,
            &mut temp_archives,
        )
        .expect("write Mach-O archive")
        .expect("non-empty archive");
        let bytes = std::fs::read(&ar_path).expect("read Mach-O archive");
        let archive = ArchiveFile::parse(bytes.as_slice()).expect("parse Mach-O archive");
        assert_eq!(archive.kind(), ArchiveKind::Bsd);

        let sym_iter = archive
            .symbols()
            .expect("parse BSD symtab")
            .expect("BSD symtab present");
        let mut sym_to_member: BTreeMap<String, String> = BTreeMap::new();
        for sym_res in sym_iter {
            let sym = sym_res.expect("valid BSD archive symbol");
            let member = archive.member(sym.offset()).expect("resolve Mach-O member");
            let sym_name = std::str::from_utf8(sym.name()).unwrap().to_owned();
            let mem_name = std::str::from_utf8(member.name()).unwrap().to_owned();
            sym_to_member.insert(sym_name, mem_name);
        }
        assert_eq!(
            sym_to_member.get("_macho_alpha").map(String::as_str),
            Some("macho_b.o")
        );
        assert_eq!(
            sym_to_member.get("_macho_zeta").map(String::as_str),
            Some("macho_a.o")
        );
    }

    // 4. Empty symbol list (only non-object metadata member): omits `/` cleanly.
    {
        let coff_target = win_x64_target();
        let members = vec![("lib.rmeta".to_owned(), b"opaque_rmeta_bytes".to_vec())];
        let ar_path = write_native_only_rlib_archive(
            &coff_target,
            &tmpl,
            "empty_sym_crate",
            &members,
            &mut temp_archives,
        )
        .expect("write empty-sym archive")
        .expect("non-empty archive");
        let bytes = std::fs::read(&ar_path).expect("read empty-sym archive");
        let archive = ArchiveFile::parse(bytes.as_slice()).expect("parse empty-sym archive");
        assert!(archive.symbols().expect("symbols() ok").is_none());
        let names: Vec<String> = archive
            .members()
            .map(|m| std::str::from_utf8(m.unwrap().name()).unwrap().to_owned())
            .collect();
        assert_eq!(names, vec!["lib.rmeta"]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ===========================================================================
// H11: COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`) Support in `rmeta_slice`
// ===========================================================================

#[test]
fn h11_rmeta_slice_extracts_sections_from_real_coff_bigobj() {
    let target = win_x64_target();
    let mut obj = ObjectModule::new(target);
    obj.options = ObjectOptions {
        unwind_info: false,
        fold_identical: false,
        fold_rodata: false,
        fold_relro: false,
        cold_section_split: false,
        emit_addrsig: false,
        emit_per_symbol_comdats: false,
        strip_local_symbols: false,
        debug_format: DebugFormat::None,
        macho_min_os: None,
        macho_sdk: None,
        macho_platform: None,
    };

    // 65,300 Weak functions -> 65,300 mandatory COMDAT sections (> 65,279 limit),
    // triggering `wz_obj`'s `BigObjWriter` (`ANON_OBJECT_HEADER_BIGOBJ`).
    const BIGOBJ_FUNCS: u32 = 65_300;
    obj.functions.reserve(BIGOBJ_FUNCS as usize);
    for i in 0..BIGOBJ_FUNCS {
        obj.functions.push(ObjDefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(i),
                name: format!("b{i}"),
                linkage: ObjLinkage::Weak,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xC3],
            align: 1,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }

    let rmeta_payload = b"WZ_BIGOBJ_RMETA_SENTINEL_12345".to_vec();
    let longsec_payload = b"WZ_BIGOBJ_LONG_SECTION_OK".to_vec();
    let wzir_payload = b"WZLT_BIGOBJ_EMBED_OK".to_vec();

    obj.data.push(ObjDataObject {
        symbol: SymbolDecl {
            id: ObjSymbolId(BIGOBJ_FUNCS),
            name: "bigobj_rmeta_sym".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: false,
        },
        section: SectionKind::Custom(".rmeta".to_owned()),
        bytes: rmeta_payload.clone(),
        zero_fill_len: 0,
        align: 1,
        relocs: Vec::new(),
        address_significant: true,
        comdat: None,
        section_override: None,
    });
    obj.data.push(ObjDataObject {
        symbol: SymbolDecl {
            id: ObjSymbolId(BIGOBJ_FUNCS + 1),
            name: "bigobj_longsec_sym".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: false,
        },
        section: SectionKind::Custom(".wz_bigobj_longsec".to_owned()),
        bytes: longsec_payload.clone(),
        zero_fill_len: 0,
        align: 1,
        relocs: Vec::new(),
        address_significant: true,
        comdat: None,
        section_override: None,
    });
    obj.embedded_wzir = Some(wzir_payload.clone());

    let bytes = wz_obj::write_object(&target, &obj, &obj.options)
        .expect("emit real COFF BigObj via wz-obj");

    // Verify genuine COFF BigObj header (`Sig1=0x0000`, `Sig2=0xFFFF`, `Version>=2`, >65,279 sections).
    assert_eq!(&bytes[0..4], &[0x00, 0x00, 0xFF, 0xFF], "BigObj magic");
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    assert!(version >= 2, "BigObj version must be >= 2");
    let num_sections = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
    assert!(
        num_sections > 65_279,
        "BigObj must exceed standard COFF 65,279-section ceiling, got {num_sections}"
    );

    assert_eq!(
        find_object_section(&bytes, ".rmeta").expect("extract .rmeta from BigObj"),
        rmeta_payload.as_slice()
    );
    assert_eq!(
        find_object_section(&bytes, ".wzir").expect("extract .wzir from BigObj"),
        wzir_payload.as_slice()
    );
    assert_eq!(
        find_object_section(&bytes, ".wz_bigobj_longsec")
            .expect("extract >8-char section via 20-byte BigObj symtab/strtab"),
        longsec_payload.as_slice()
    );

    // Wrap the BigObj as `lib.rmeta` inside an `ar` archive and verify `extract_rlib_metadata_slice`.
    let mut ar = Vec::with_capacity(8 + 60 + bytes.len() + 1);
    ar.extend_from_slice(b"!<arch>\n");
    ar.extend_from_slice(
        format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "lib.rmeta/",
            0,
            0,
            0,
            "100644",
            bytes.len()
        )
        .as_bytes(),
    );
    ar.extend_from_slice(&bytes);
    if bytes.len() & 1 != 0 {
        ar.push(b'\n');
    }
    assert_eq!(
        extract_rlib_metadata_slice(&ar).expect("unwrap BigObj lib.rmeta from archive"),
        rmeta_payload.as_slice()
    );
}
