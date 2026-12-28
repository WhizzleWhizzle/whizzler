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
