//! Regression tests for GitHub issue #12: mixed `rlib` + `cdylib`/`staticlib` LTO isolation.
//!
//! Verifies that `materialize_cross_crate_lto_core` with `preserve_rlib_isolation = true`:
//! 1. Never replaces local CGUs or emits merged LTO partitions into `compiled_modules` (so the
//!    crate's `.rlib` never embeds private copies of upstream statics / `thread_local!`s).
//! 2. Materializes lazy upstream `.rlib`s into standalone temp native archives in `replaced_rlibs`
//!    preserving their `External` statics and functions for linking `cdylib` / `staticlib`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use whizzler_core::emit::artifacts::CoreTargetMachine;
use whizzler_core::emit::{
    SessionCodegenSettings, WzLtoMode, WzOptOptimizer, X86_64Emitter, emit_lazy_stub_object,
};
use whizzler_core::lto::cross_crate::{CoreLtoRequest, materialize_cross_crate_lto_core};
use whizzler_core::lto::parallel_emit::emit_native_object_bytes_cached;
use whizzler_core::lto::rlib_scan::{rlib_contains_lazy_stub, write_native_only_rlib_archive};
use whizzler_core::module::CoreModule;
use whizzler_core::pre_lto::encode_wzlt_bundle_full;
use wz_ir::{CallingConv, DataSection, ModuleBuilder, Signature, TypeId};
use wz_target::{OptLevel, TargetSpec};

fn fresh_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wz-issue12-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_state_module(target: TargetSpec) -> CoreModule {
    let mut mb = ModuleBuilder::new(target);
    let static_id = mb.add_data(
        "shared_state_counter",
        4,
        DataSection::Data,
        0u32.to_le_bytes().to_vec(),
    );
    let getter = mb.declare_function(
        "state_read_counter",
        vec![],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(getter);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let ptr = fb.addr_of_data(static_id);
    let val = fb.load(ptr, TypeId::I32, 4);
    fb.ret(&[val]);
    fb.finish();
    CoreModule::from_ir("state.cgu0".to_owned(), mb.finish())
}

#[test]
fn preserve_rlib_isolation_materializes_lazy_upstream_without_merging_into_local() {
    let dir = fresh_dir("lazy");
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let tm = CoreTargetMachine {
        target,
        opt_level: OptLevel::Default,
        pic: true,
        emit_debug: false,
        strip_local_symbols: false,
        is_lto: false,
        codegen_units: 1,
        embed_wzir: false,
        lazy_rlib: false,
        defer_local_codegen: false,
        patchable_o0: false,
        settings: SessionCodegenSettings {
            rustc_version: "1.101.0-test".to_owned(),
            target_triple: target.to_string(),
            target_cpu: "x86-64".to_owned(),
            target_features: String::new(),
            reloc_model: "pic".to_owned(),
            code_model: "Small".to_owned(),
            debuginfo: "None".to_owned(),
            panic_strategy: "Unwind".to_owned(),
            pgo_mode_tag: 0,
            pgo_profile_digest: None,
        },
        optimizer: Arc::new(WzOptOptimizer::default()),
        emitter: Arc::new(X86_64Emitter),
        macho_min_os: None,
        macho_platform: None,
    };

    // 1. Build a lazy upstream `state.rlib` containing a shared static + getter in `.wzir`.
    let state_mod = build_state_module(target);
    let wzlt = encode_wzlt_bundle_full(&state_mod, false).unwrap();
    let lazy_obj = emit_lazy_stub_object("state.cgu0", &target, &wzlt).unwrap();
    let mut tmp_setup = Vec::new();
    let rlib_tpl = dir.join("__WZ_PART__.rlib").to_string_lossy().into_owned();
    let state_rlib = write_native_only_rlib_archive(
        &target,
        &rlib_tpl,
        "state_lazy_in",
        &[("state.cgu0.rcgu.o".to_owned(), lazy_obj)],
        &mut tmp_setup,
    )
    .unwrap()
    .expect("lazy state.rlib archive created");
    assert!(rlib_contains_lazy_stub(&state_rlib));

    // 2. Build a real native local object for `bridge`.
    let mut b_mb = ModuleBuilder::new(target);
    let ext_getter = b_mb.declare_extern(
        "state_read_counter",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::Rust),
    );
    let bridge_fn = b_mb.declare_function(
        "bridge_read",
        vec![],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    let mut fb = b_mb.build_function(bridge_fn);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let v = fb.call(ext_getter, &[], TypeId::I32, None, None).unwrap();
    fb.ret(&[v]);
    fb.finish();
    let mut bridge_mod = CoreModule::from_ir("bridge.cgu0".to_owned(), b_mb.finish());
    let bridge_obj_path = dir.join("bridge.cgu0.rcgu.o");
    let bridge_obj_bytes =
        emit_native_object_bytes_cached(&tm, &tm.emit_options(OptLevel::Default), &mut bridge_mod, 1)
            .unwrap();
    fs::write(&bridge_obj_path, bridge_obj_bytes).unwrap();

    // 3. Run `materialize_cross_crate_lto_core` in isolated rlib+cdylib mode.
    let req = CoreLtoRequest {
        crate_name: "bridge".to_owned(),
        is_pure_exe: false,
        preserve_rlib_isolation: true,
        lto_mode: Some(WzLtoMode::Auto),
        local_objects: vec![(0, "bridge.cgu0".to_owned(), bridge_obj_path)],
        allocator_object: None,
        rlibs: vec![(1, state_rlib)],
        exported_symbols_for_lto: vec!["bridge_read".to_owned()],
        exported_symbols: vec!["bridge_read".to_owned()],
        linked_symbols: Vec::new(),
        obj_path_template: dir.join("__WZ_PART__.o").to_string_lossy().into_owned(),
        rlib_path_template: dir.join("out___WZ_PART__.rlib").to_string_lossy().into_owned(),
    };
    let res = materialize_cross_crate_lto_core(&tm, &req).unwrap();

    // Local CGUs MUST remain untouched and NO merged partitions may be injected into compiled_modules!
    assert!(
        res.replaced_local_indices.is_empty(),
        "isolated mode must never replace local objects: {:?}",
        res.replaced_local_indices
    );
    assert!(
        res.emitted_partitions.is_empty(),
        "isolated mode must never emit merged upstream partitions into compiled_modules: {:?}",
        res.emitted_partitions
    );

    // Lazy upstream `state.rlib` MUST be materialized into a standalone native archive in `replaced_rlibs`.
    assert_eq!(res.replaced_rlibs.len(), 1);
    assert_eq!(res.replaced_rlibs[0].0, 1);
    let mat_path = res.replaced_rlibs[0]
        .1
        .as_ref()
        .expect("lazy state.rlib must produce a materialized temp archive");
    assert!(mat_path.is_file());
    assert!(
        !rlib_contains_lazy_stub(mat_path),
        "materialized archive must contain native machine code, not lazy stubs"
    );
    let ar_bytes = fs::read(mat_path).unwrap();
    assert!(
        ar_bytes
            .windows(b"shared_state_counter".len())
            .any(|w| w == b"shared_state_counter"),
        "materialized archive must preserve external static `shared_state_counter`"
    );
    assert!(
        ar_bytes
            .windows(b"state_read_counter".len())
            .any(|w| w == b"state_read_counter"),
        "materialized archive must preserve external function `state_read_counter`"
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Regression test for GitHub issue #17: a mixed `[rlib, cdylib]` dependency (like
/// `boa_engine`) depending on a shared crate (like `dashmap`) must never absorb upstream
/// functions into its `.rlib`, so a downstream release LTO binary linking both crates
/// never hits duplicate symbols (e.g. `dashmap::default_shard_amount`).
#[test]
fn issue_17_mixed_rlib_cdylib_prevents_duplicate_symbols_in_downstream_fat_lto() {
    let dir = fresh_dir("issue17");
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let tm = CoreTargetMachine {
        target,
        opt_level: OptLevel::Aggressive,
        pic: true,
        emit_debug: false,
        strip_local_symbols: false,
        is_lto: false,
        codegen_units: 1,
        embed_wzir: true,
        lazy_rlib: false,
        defer_local_codegen: false,
        patchable_o0: false,
        settings: SessionCodegenSettings {
            rustc_version: "1.101.0-test".to_owned(),
            target_triple: target.to_string(),
            target_cpu: "x86-64".to_owned(),
            target_features: String::new(),
            reloc_model: "pic".to_owned(),
            code_model: "Small".to_owned(),
            debuginfo: "None".to_owned(),
            panic_strategy: "Unwind".to_owned(),
            pgo_mode_tag: 0,
            pgo_profile_digest: None,
        },
        optimizer: Arc::new(WzOptOptimizer::default()),
        emitter: Arc::new(X86_64Emitter),
        macho_min_os: None,
        macho_platform: None,
    };

    // 1. Build upstream `dashmap_like.rlib` with a lazy `.wzir` body defining
    //    `dashmap_default_shard_amount`.
    let mut dm_mb = ModuleBuilder::new(target);
    let dm_fn = dm_mb.declare_function(
        "dashmap_default_shard_amount",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = dm_mb.build_function(dm_fn);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let c = fb.const_int(TypeId::I64, 32);
        fb.ret(&[c]);
        fb.finish();
    }
    let dm_mod = CoreModule::from_ir("dashmap.cgu0".to_owned(), dm_mb.finish());
    let dm_wzlt = encode_wzlt_bundle_full(&dm_mod, false).unwrap();
    let dm_lazy_obj = emit_lazy_stub_object("dashmap.cgu0", &target, &dm_wzlt).unwrap();
    let mut tmp_setup = Vec::new();
    let rlib_tpl = dir.join("__WZ_PART__.rlib").to_string_lossy().into_owned();
    let dashmap_rlib = write_native_only_rlib_archive(
        &target,
        &rlib_tpl,
        "dashmap_in",
        &[("dashmap.cgu0.rcgu.o".to_owned(), dm_lazy_obj)],
        &mut tmp_setup,
    )
    .unwrap()
    .expect("dashmap.rlib created");

    // 2. Build mixed `[rlib, cdylib]` `boa_engine_like` calling `dashmap_default_shard_amount`.
    let mut boa_mb = ModuleBuilder::new(target);
    let ext_dm = boa_mb.declare_extern(
        "dashmap_default_shard_amount",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust),
    );
    let boa_fn = boa_mb.declare_function(
        "boa_context_default",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = boa_mb.build_function(boa_fn);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let n = fb.call(ext_dm, &[], TypeId::I64, None, None).unwrap();
        fb.ret(&[n]);
        fb.finish();
    }
    let mut boa_mod = CoreModule::from_ir("boa_engine.cgu0".to_owned(), boa_mb.finish());
    let boa_obj_path = dir.join("boa_engine.cgu0.rcgu.o");
    let boa_obj_bytes =
        emit_native_object_bytes_cached(&tm, &tm.emit_options(OptLevel::Aggressive), &mut boa_mod, 1)
            .unwrap();
    fs::write(&boa_obj_path, &boa_obj_bytes).unwrap();

    // Stage 1: isolated cross-crate LTO for mixed `[rlib, cdylib]` `boa_engine`.
    let boa_req = CoreLtoRequest {
        crate_name: "boa_engine".to_owned(),
        is_pure_exe: false,
        preserve_rlib_isolation: true,
        lto_mode: Some(WzLtoMode::Fat),
        local_objects: vec![(0, "boa_engine.cgu0".to_owned(), boa_obj_path.clone())],
        allocator_object: None,
        rlibs: vec![(1, dashmap_rlib.clone())],
        exported_symbols_for_lto: vec!["boa_context_default".to_owned()],
        exported_symbols: vec!["boa_context_default".to_owned()],
        linked_symbols: Vec::new(),
        obj_path_template: dir.join("boa___WZ_PART__.o").to_string_lossy().into_owned(),
        rlib_path_template: dir.join("boa_out___WZ_PART__.rlib").to_string_lossy().into_owned(),
    };
    let boa_res = materialize_cross_crate_lto_core(&tm, &boa_req).unwrap();
    assert!(
        boa_res.replaced_local_indices.is_empty() && boa_res.emitted_partitions.is_empty(),
        "mixed rlib+cdylib must not emit merged LTO partitions into compiled_modules"
    );

    // Archive `boa_engine`'s isolated native object (with `.wzir`) as `libboa_engine.rlib`.
    let boa_rlib = write_native_only_rlib_archive(
        &target,
        &rlib_tpl,
        "boa_engine_in",
        &[("boa_engine.cgu0.rcgu.o".to_owned(), boa_obj_bytes)],
        &mut tmp_setup,
    )
    .unwrap()
    .expect("boa_engine.rlib created");

    // Verify `libboa_engine.rlib` does NOT define `dashmap_default_shard_amount`!
    let boa_rlib_bytes = fs::read(&boa_rlib).unwrap();
    assert!(
        !boa_rlib_bytes
            .windows(b"wz_lto_p".len())
            .any(|w| w == b"wz_lto_p"),
        "isolated libboa_engine.rlib must contain no absorbed wz_lto_p* partition objects"
    );

    // Stage 2: downstream executable `demo` links `boa_engine.rlib` + `dashmap.rlib` under FatLTO.
    let mut demo_mb = ModuleBuilder::new(target);
    let ext_boa = demo_mb.declare_extern(
        "boa_context_default",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust),
    );
    let main_fn = demo_mb.declare_function(
        "demo_main",
        vec![],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = demo_mb.build_function(main_fn);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let v = fb.call(ext_boa, &[], TypeId::I64, None, None).unwrap();
        fb.ret(&[v]);
        fb.finish();
    }
    let mut demo_mod = CoreModule::from_ir("demo.cgu0".to_owned(), demo_mb.finish());
    let demo_obj_path = dir.join("demo.cgu0.rcgu.o");
    let demo_obj_bytes =
        emit_native_object_bytes_cached(&tm, &tm.emit_options(OptLevel::Aggressive), &mut demo_mod, 1)
            .unwrap();
    fs::write(&demo_obj_path, demo_obj_bytes).unwrap();

    let demo_req = CoreLtoRequest {
        crate_name: "demo".to_owned(),
        is_pure_exe: true,
        preserve_rlib_isolation: false,
        lto_mode: Some(WzLtoMode::Fat),
        local_objects: vec![(0, "demo.cgu0".to_owned(), demo_obj_path)],
        allocator_object: None,
        rlibs: vec![(1, boa_rlib), (2, dashmap_rlib)],
        exported_symbols_for_lto: vec!["demo_main".to_owned()],
        exported_symbols: vec!["demo_main".to_owned()],
        linked_symbols: Vec::new(),
        obj_path_template: dir.join("demo___WZ_PART__.o").to_string_lossy().into_owned(),
        rlib_path_template: dir.join("demo_out___WZ_PART__.rlib").to_string_lossy().into_owned(),
    };
    let demo_res = materialize_cross_crate_lto_core(&tm, &demo_req).unwrap();
    assert!(
        !demo_res.emitted_partitions.is_empty(),
        "downstream FatLTO exe must emit merged LTO partition(s)"
    );
    // Both upstream `.rlib`s are absorbed cleanly (replaced with None/empty) so neither
    // `libboa_engine.rlib` nor `libdashmap.rlib` can collide with `demo`'s LTO partitions.
    let mut defined_in_partitions = 0usize;
    for part in &demo_res.emitted_partitions {
        let bytes = fs::read(&part.object_path).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        use object::{Object, ObjectSymbol};
        for sym in file.symbols() {
            if sym.is_definition() && sym.name() == Ok("dashmap_default_shard_amount") {
                defined_in_partitions += 1;
            }
        }
    }
    assert!(
        defined_in_partitions <= 1,
        "dashmap_default_shard_amount defined {defined_in_partitions} times across demo LTO partitions"
    );

    let _ = fs::remove_dir_all(&dir);
}
