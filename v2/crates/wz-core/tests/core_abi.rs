//! Integration tests for `libwhizzler_core` (`wz-core`) C ABI entrypoints:
//! ABI version check, WZCM/WZLT codecs, optimizer + PGO across FFI, ARM64/x86-64/Wasm
//! object emission, ThinLTO session handle lifecycle, FatLTO, zero-copy rmeta slicing,
//! delta verification, and cache control.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use whizzler_core::abi::{
    WZ_CORE_ABI_VERSION, WZ_CORE_ERR, WZ_CORE_OK, WzCoreBuf, WzCoreSlice, wz_core_abi_version,
    wz_core_buf_free, wz_core_cache_control, wz_core_check_object, wz_core_decode_wzlt,
    wz_core_emit_object, wz_core_encode_wzlt, wz_core_extract_rmeta, wz_core_lto_helper,
    wz_core_optimize_module, wz_core_thin_session_codegen, wz_core_thin_session_create,
    wz_core_thin_session_free, wz_core_verify_delta,
};
use whizzler_core::emit::obj_checks::prune_or_reject_llvm_extern_symbols;
use whizzler_core::module::{CoreModule, decode_core_module, encode_core_module};
use wz_ir::{
    Linkage, Module as IrModule, ModuleBuilder, Signature, TypeId, decode_module, encode_module,
};
use wz_obj::{
    DefinedFunction as ObjDefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    RelocKind, Relocation as ObjRelocation, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoProfile};
use wz_target::{CallingConv, TargetSpec};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("wz-core-abi-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn slice_of(b: &[u8]) -> WzCoreSlice {
    WzCoreSlice {
        ptr: b.as_ptr(),
        len: b.len(),
    }
}

unsafe fn take_buf(buf: WzCoreBuf) -> Vec<u8> {
    if buf.ptr.is_null() || buf.len == 0 {
        // SAFETY: `buf` came from `wz-core`.
        unsafe { wz_core_buf_free(buf) };
        return Vec::new();
    }
    // SAFETY: `buf` came from `wz-core` with `len` initialized bytes.
    let v = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
    // SAFETY: free via matching allocator in `wz-core`.
    unsafe { wz_core_buf_free(buf) };
    v
}

fn build_sample_ir(target: TargetSpec, fn_name: &str, constant: i64) -> IrModule {
    let mut mb = ModuleBuilder::new(target);
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let fid = mb.declare_function_sig(fn_name, sig);
    let mut fb = mb.build_function(fid);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let p0 = fb.param(0);
    let c = fb.const_int(TypeId::I64, constant as u128);
    let sum = fb.add(p0, c);
    fb.ret(&[sum]);
    mb.finish()
}

#[test]
fn abi_version_and_mismatch_contract() {
    assert_eq!(wz_core_abi_version(), WZ_CORE_ABI_VERSION);
    assert_eq!(WZ_CORE_ABI_VERSION, 1);
    let features = whizzler_core::wz_core_features();
    assert_ne!(features & whizzler_core::WZ_CORE_FEAT_WZIR_UNHASHED, 0);
    assert_ne!(features & whizzler_core::abi::WZ_CORE_FEAT_FUSED_OPT, 0);
    assert_ne!(features & whizzler_core::WZ_CORE_FEAT_WZCM_COMPACT_DEBUG, 0);
    let expected_mismatch = WZ_CORE_ABI_VERSION + 1;
    assert_ne!(wz_core_abi_version(), expected_mismatch);
}

#[test]
fn fused_full_matches_two_hop_artifacts_at_o2_and_o3() {
    fn call(
        f: unsafe extern "C" fn(WzCoreSlice, WzCoreSlice, *mut WzCoreBuf, *mut WzCoreBuf) -> u32,
        input: &[u8],
        opts: serde_json::Value,
    ) -> Vec<u8> {
        let json = serde_json::to_vec(&opts).unwrap();
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        // SAFETY: both inputs are live encoder outputs and the buffers are writable.
        let rc = unsafe { f(slice_of(input), slice_of(&json), &mut out, &mut err) };
        let (out, err) = unsafe { (take_buf(out), take_buf(err)) };
        assert_eq!(rc, WZ_CORE_OK, "{}", String::from_utf8_lossy(&err));
        out
    }

    let dir = temp_dir("fused");
    let triple = "aarch64-apple-darwin";
    let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
    let sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::C);
    let fid = mb.declare_function_sig("fold_me", sig);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.const_int(TypeId::I64, 19);
        let b = fb.const_int(TypeId::I64, 23);
        let sum = fb.add(a, b);
        fb.ret(&[sum]);
    }
    let ir = mb.finish();
    for level in ["default", "aggressive"] {
        let optimized = call(
            wz_core_optimize_module,
            &encode_module(&ir),
            serde_json::json!({"opt_level": level, "stage": "full", "threads": 1}),
        );
        let optimized = decode_module(&optimized).unwrap();
        assert_ne!(wz_ir::print_module(&ir), wz_ir::print_module(&optimized));
        let emit = |input, stage: Option<&str>, threads: Option<usize>, tag: &str| {
            let cm = CoreModule::from_ir("fused".to_owned(), input);
            let obj = dir.join(format!("{level}-{tag}.o"));
            let dump = obj.with_extension("ir");
            call(
                wz_core_emit_object,
                &encode_core_module(&cm).unwrap(),
                serde_json::json!({
                    "mode": "artifacts", "artifact_kind": "native", "threads": 1,
                    "opt_stage": stage, "opt_threads": threads,
                    "emit_options": {"opt_level": level, "pic": true},
                    "tm": {"target": triple, "opt_level": level, "emitter": "arm64",
                           "optimizer": "wz-opt", "settings": {"target_triple": triple}},
                    "paths": {"obj_path": obj, "ir_path": dump}
                }),
            );
            let bytes = std::fs::read(obj).unwrap();
            assert!(!bytes.is_empty());
            (bytes, std::fs::read(dump).unwrap())
        };
        let expected = emit(optimized, None, None, "split");
        assert_eq!(emit(ir.clone(), Some("full"), Some(1), "fixed"), expected);
        assert_eq!(emit(ir.clone(), Some("full"), None, "leased"), expected);
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn optimize_and_emit_arm64_x86_64_wasm_and_pgo_across_ffi() {
    let dir = temp_dir("opt-emit");

    // 1. ARM64 Mach-O optimize + emit + check_object
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let ir = build_sample_ir(arm64, "add_forty_two", 42);
    let raw_ir = encode_module(&ir);

    // Prepare a real `.wzpgo` v1 profile to verify PGO across FFI.
    let prof_path = dir.join("sample.wzpgo");
    let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
    prof.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: "add_forty_two".to_owned(),
        cfg_hash: 1,
        entry_count: 5000,
        block_counts: vec![(0, 5000)],
        edge_counts: vec![],
    });
    prof.write_file(&prof_path).unwrap();

    let opt_json = serde_json::json!({
        "opt_level": "aggressive",
        "stage": "full",
        "threads": 1,
        "use_cache": false,
        "pgo_mode": 2,
        "pgo_profile_path": prof_path.to_string_lossy(),
    })
    .to_string();

    let mut out_ir = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_optimize_module(
            slice_of(&raw_ir),
            slice_of(opt_json.as_bytes()),
            &mut out_ir,
            &mut out_err,
        )
    };
    let err_bytes = unsafe { take_buf(out_err) };
    assert_eq!(
        rc,
        WZ_CORE_OK,
        "optimize failed: {}",
        String::from_utf8_lossy(&err_bytes)
    );
    let opt_ir_bytes = unsafe { take_buf(out_ir) };
    let opt_ir = decode_module(&opt_ir_bytes).unwrap();

    let cm = CoreModule::from_ir("test_arm64".to_owned(), opt_ir);
    let cm_bytes = encode_core_module(&cm).unwrap();
    let emit_json = serde_json::json!({
        "mode": "bytes",
        "emitter": "arm64",
        "emit_options": {
            "opt_level": "aggressive",
            "pic": true,
            "emit_debug": false,
            "object_options": {}
        }
    })
    .to_string();
    let mut out_obj = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_emit_object(
            slice_of(&cm_bytes),
            slice_of(emit_json.as_bytes()),
            &mut out_obj,
            &mut out_err,
        )
    };
    let err_bytes = unsafe { take_buf(out_err) };
    assert_eq!(
        rc,
        WZ_CORE_OK,
        "arm64 emit failed: {}",
        String::from_utf8_lossy(&err_bytes)
    );
    let obj_bytes = unsafe { take_buf(out_obj) };
    assert!(obj_bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]));

    // Validate via wz_core_check_object
    let mut check_err = WzCoreBuf::empty();
    let rc = unsafe { wz_core_check_object(slice_of(&obj_bytes), &mut check_err) };
    let _ = unsafe { take_buf(check_err) };
    assert_eq!(rc, WZ_CORE_OK);

    // 2. x86-64 ELF emit
    let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let x86_cm = CoreModule::from_ir("test_x86".to_owned(), build_sample_ir(x86, "f_x86", 7));
    let x86_bytes = encode_core_module(&x86_cm).unwrap();
    let x86_json = serde_json::json!({
        "mode": "bytes",
        "emitter": "x86_64",
        "emit_options": { "opt_level": "default", "pic": true, "emit_debug": false, "object_options": {} }
    })
    .to_string();
    let mut out_x86 = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_emit_object(
            slice_of(&x86_bytes),
            slice_of(x86_json.as_bytes()),
            &mut out_x86,
            &mut out_err,
        )
    };
    let _ = unsafe { take_buf(out_err) };
    assert_eq!(rc, WZ_CORE_OK);
    let elf = unsafe { take_buf(out_x86) };
    assert!(elf.starts_with(b"\x7fELF"));

    // 3. Wasm32 emit
    let wasm = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
    let wasm_cm = CoreModule::from_ir("test_wasm".to_owned(), build_sample_ir(wasm, "f_wasm", 3));
    let wasm_bytes = encode_core_module(&wasm_cm).unwrap();
    let wasm_json = serde_json::json!({
        "mode": "bytes",
        "emitter": "wasm",
        "emit_options": { "opt_level": "default", "pic": false, "emit_debug": false, "object_options": {} }
    })
    .to_string();
    let mut out_wasm = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_emit_object(
            slice_of(&wasm_bytes),
            slice_of(wasm_json.as_bytes()),
            &mut out_wasm,
            &mut out_err,
        )
    };
    let _ = unsafe { take_buf(out_err) };
    assert_eq!(rc, WZ_CORE_OK);
    let wasm_obj = unsafe { take_buf(out_wasm) };
    assert!(wasm_obj.starts_with(b"\0asm"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wzlt_roundtrip_thin_session_and_lto_helpers() {
    let dir = temp_dir("thin-lto");
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cm = CoreModule::from_ir("cgu0".to_owned(), build_sample_ir(target, "exported_fn", 9));
    let cm_bytes = encode_core_module(&cm).unwrap();

    // Encode WZLT via FFI
    let mut out_wzlt = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe { wz_core_encode_wzlt(slice_of(&cm_bytes), 1, &mut out_wzlt, &mut out_err) };
    let _ = unsafe { take_buf(out_err) };
    assert_eq!(rc, WZ_CORE_OK);
    let wzlt = unsafe { take_buf(out_wzlt) };
    assert!(wzlt.starts_with(b"WZLT"));

    // Decode mode 0 (WZCM) + mode 1 (summary JSON)
    let mut out_m0 = WzCoreBuf::empty();
    let mut err_m0 = WzCoreBuf::empty();
    assert_eq!(
        unsafe { wz_core_decode_wzlt(slice_of(&wzlt), 0, &mut out_m0, &mut err_m0) },
        WZ_CORE_OK
    );
    let _ = unsafe { take_buf(err_m0) };
    let decoded_cm = decode_core_module(&unsafe { take_buf(out_m0) }).unwrap();
    assert_eq!(decoded_cm.name, "cgu0");
    assert_eq!(decoded_cm.ir.functions.len(), 1);

    let mut out_m1 = WzCoreBuf::empty();
    let mut err_m1 = WzCoreBuf::empty();
    assert_eq!(
        unsafe { wz_core_decode_wzlt(slice_of(&wzlt), 1, &mut out_m1, &mut err_m1) },
        WZ_CORE_OK
    );
    let _ = unsafe { take_buf(err_m1) };
    let sum_json: serde_json::Value =
        serde_json::from_slice(&unsafe { take_buf(out_m1) }).unwrap();
    assert_eq!(sum_json["module_name"], "cgu0");
    assert_eq!(sum_json["defined_funcs"], serde_json::json!(["exported_fn"]));

    // ThinLTO session create -> codegen -> free
    let mut blob = Vec::new();
    blob.extend_from_slice(&1u32.to_le_bytes());
    blob.push(0u8); // InMemory WZCM
    blob.extend_from_slice(&4u32.to_le_bytes());
    blob.extend_from_slice(b"cgu0");
    blob.extend_from_slice(&(cm_bytes.len() as u32).to_le_bytes());
    blob.extend_from_slice(&cm_bytes);

    let req = serde_json::json!({
        "exported_symbols_for_lto": ["exported_fn"],
        "linked_rlibs": [],
        "absorb_rlibs": false,
        "opt_level": "default"
    })
    .to_string();

    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut info = WzCoreBuf::empty();
    let mut err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_thin_session_create(
            slice_of(req.as_bytes()),
            slice_of(&blob),
            &mut handle,
            &mut info,
            &mut err,
        )
    };
    let err_v = unsafe { take_buf(err) };
    assert_eq!(rc, WZ_CORE_OK, "{}", String::from_utf8_lossy(&err_v));
    assert!(!handle.is_null());
    let info_json: serde_json::Value =
        serde_json::from_slice(&unsafe { take_buf(info) }).unwrap();
    assert_eq!(info_json["module_names"], serde_json::json!(["cgu0"]));

    let out_obj_path = dir.join("cgu0.o");
    let cg_opts = serde_json::json!({
        "opt_level": "default",
        "tm": {
            "target": "aarch64-apple-darwin",
            "opt_level": "default",
            "pic": true,
            "emit_debug": false,
            "emitter": "arm64",
            "optimizer": "wz-opt",
            "settings": { "rustc_version": "1.101.0", "target_triple": "aarch64-apple-darwin" }
        },
        "paths": {
            "obj_path": out_obj_path.to_string_lossy()
        }
    })
    .to_string();
    let mut cg_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_thin_session_codegen(handle, 0, slice_of(cg_opts.as_bytes()), &mut cg_err)
    };
    let err_v = unsafe { take_buf(cg_err) };
    assert_eq!(rc, WZ_CORE_OK, "{}", String::from_utf8_lossy(&err_v));
    assert!(out_obj_path.is_file());
    let emitted = std::fs::read(&out_obj_path).unwrap();
    assert!(emitted.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]));

    unsafe { wz_core_thin_session_free(handle) };

    // Internalize helper check (non-empty export set internalizes non-exported LinkOnceOdr functions)
    let op = serde_json::json!({
        "op": "internalize_thin_module",
        "exported": ["keep_other_fn"]
    })
    .to_string();
    let mut ir_for_int = cm.ir.clone();
    ir_for_int.functions[0].meta.linkage = Linkage::LinkOnceOdr;
    let raw_ir = encode_module(&ir_for_int);
    let mut out_int = WzCoreBuf::empty();
    let mut err_int = WzCoreBuf::empty();
    assert_eq!(
        unsafe {
            wz_core_lto_helper(
                slice_of(op.as_bytes()),
                slice_of(&raw_ir),
                &mut out_int,
                &mut err_int,
            )
        },
        WZ_CORE_OK
    );
    let _ = unsafe { take_buf(err_int) };
    let internalized = decode_module(&unsafe { take_buf(out_int) }).unwrap();
    assert_eq!(internalized.functions[0].meta.linkage, Linkage::Internal);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn zero_copy_rmeta_slicer_delta_verify_and_cache_control() {
    // Build a minimal `ar` archive with `lib.rmeta`
    let payload = b"RUST_RMETA_TEST_PAYLOAD";
    let mut ar = Vec::from(b"!<arch>\n".as_slice());
    ar.extend_from_slice(
        format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "lib.rmeta/", 0, 0, 0, 100644, payload.len()
        )
        .as_bytes(),
    );
    ar.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        ar.push(b'\n');
    }

    let mut off = 0usize;
    let mut len = 0usize;
    let mut err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_extract_rmeta(
            0,
            slice_of(&ar),
            slice_of(b"lib.rmeta"),
            &mut off,
            &mut len,
            &mut err,
        )
    };
    let _ = unsafe { take_buf(err) };
    assert_eq!(rc, WZ_CORE_OK);
    assert_eq!(&ar[off..off + len], payload);

    // Delta verify fails closed on invalid base binary
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cm = CoreModule::from_ir("d".to_owned(), build_sample_ir(target, "f", 1));
    let cm_bytes = encode_core_module(&cm).unwrap();
    let mut out_json = WzCoreBuf::empty();
    let mut err_d = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_verify_delta(
            1,
            slice_of(&cm_bytes),
            slice_of(b"not-a-binary"),
            slice_of(&[]),
            &mut out_json,
            &mut err_d,
        )
    };
    let _ = unsafe { take_buf(err_d) };
    assert_eq!(rc, WZ_CORE_OK);
    let v: serde_json::Value =
        serde_json::from_slice(&unsafe { take_buf(out_json) }).unwrap();
    assert_eq!(v["status"], "base_binary_unreadable");

    // Cache control check
    let ctl = serde_json::json!({ "op": "mono_cache_stats" }).to_string();
    let mut out_c = WzCoreBuf::empty();
    let mut err_c = WzCoreBuf::empty();
    assert_eq!(
        unsafe { wz_core_cache_control(slice_of(ctl.as_bytes()), &mut out_c, &mut err_c) },
        WZ_CORE_OK
    );
    let _ = unsafe { take_buf(err_c) };
    let stats: serde_json::Value =
        serde_json::from_slice(&unsafe { take_buf(out_c) }).unwrap();
    assert!(stats.get("hits").is_some());

    // Invalid op returns WZ_CORE_ERR cleanly without panicking
    let bad = serde_json::json!({ "op": "nonexistent_op" }).to_string();
    let mut out_b = WzCoreBuf::empty();
    let mut err_b = WzCoreBuf::empty();
    assert_eq!(
        unsafe { wz_core_cache_control(slice_of(bad.as_bytes()), &mut out_b, &mut err_b) },
        WZ_CORE_ERR
    );
    let _ = unsafe { take_buf(out_b) };
    let msg = String::from_utf8(unsafe { take_buf(err_b) }).unwrap();
    assert!(msg.contains("unknown"));
}

#[test]
fn prune_or_reject_llvm_extern_symbols_works() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut obj = ObjectModule::new(target);
    let dead_llvm = ObjSymbolId(0);
    let normal_ext = ObjSymbolId(1);
    obj.extern_symbols.push(SymbolDecl {
        id: dead_llvm,
        name: "llvm.aarch64.neon.st1x2.v16i8.p0".to_owned(),
        linkage: ObjLinkage::External,
        visibility: ObjVisibility::Default,
        kind: SymbolKind::Function,
        weak_import: false,
        verbatim_name: false,
    });
    obj.extern_symbols.push(SymbolDecl {
        id: normal_ext,
        name: "my_c_helper".to_owned(),
        linkage: ObjLinkage::External,
        visibility: ObjVisibility::Default,
        kind: SymbolKind::Function,
        weak_import: false,
        verbatim_name: false,
    });
    prune_or_reject_llvm_extern_symbols(&mut obj).unwrap();
    assert_eq!(obj.extern_symbols.len(), 1);

    let live_llvm = ObjSymbolId(2);
    obj.extern_symbols.push(SymbolDecl {
        id: live_llvm,
        name: "llvm.aarch64.neon.urhadd.v16i8".to_owned(),
        linkage: ObjLinkage::External,
        visibility: ObjVisibility::Default,
        kind: SymbolKind::Function,
        weak_import: false,
        verbatim_name: false,
    });
    obj.functions.push(ObjDefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(3),
            name: "caller".to_owned(),
            linkage: ObjLinkage::Global,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        align: 4,
        bytes: vec![0, 0, 0, 0],
        relocs: vec![ObjRelocation {
            offset: 0,
            symbol: live_llvm,
            kind: RelocKind::Arm64Branch26,
            addend: 0,
        }],
        unwind: None,
        cold: false,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
        comdat: None,
        address_significant: true,
    });
    assert!(prune_or_reject_llvm_extern_symbols(&mut obj).is_err());
}

#[test]
fn custom_section_and_align_preserved_through_opt_and_emit_at_o2() {
    use std::sync::Arc;
    use whizzler_core::emit::artifacts::CoreTargetMachine;
    use whizzler_core::emit::{Arm64Emitter, SessionCodegenSettings, WzOptOptimizer};
    use wz_target::OptLevel;

    let dir = temp_dir("custom-sec");
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Dead internal function at FuncId(0) so post-opt compaction shifts subsequent FuncIds.
    let dead_sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::C);
    let dead_id = mb.declare_function_sig("dead_internal_helper", dead_sig);
    {
        let mut fb = mb.build_function(dead_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let z = fb.const_int(TypeId::I64, 0);
        fb.ret(&[z]);
    }

    // Custom-section function at FuncId(1).
    let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let custom_id = mb.declare_function_sig("my_custom_sec_fn", sig);
    {
        let mut fb = mb.build_function(custom_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let c = fb.const_int(TypeId::I64, 7);
        let sum = fb.add(p0, c);
        fb.ret(&[sum]);
    }

    let mut ir = mb.finish();
    ir.functions[0].meta.linkage = Linkage::Internal;
    let mut cm = CoreModule::from_ir("custom_sec_cgu".to_owned(), ir);
    cm.fn_link_sections
        .insert(custom_id, "__TEXT,__wz_custom".to_owned());
    cm.fn_aligns.insert(custom_id, 32);

    // 1. Direct CoreTargetMachine::optimize_module_with_threads pins identity & remaps metadata.
    let mut cm_direct = cm.clone();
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
        settings: SessionCodegenSettings::default(),
        optimizer: Arc::new(WzOptOptimizer::default()),
        emitter: Arc::new(Arm64Emitter),
    };
    tm.optimize_module_with_threads(&mut cm_direct, OptLevel::Default, 1)
        .unwrap();
    let surviving = cm_direct
        .ir
        .functions
        .iter()
        .find(|f| f.name == "my_custom_sec_fn")
        .expect("custom-section function must survive -O2 optimization");
    assert!(surviving.meta.pin_identity);
    assert_eq!(
        cm_direct.fn_link_sections.get(&surviving.id).map(String::as_str),
        Some("__TEXT,__wz_custom")
    );
    assert_eq!(cm_direct.fn_aligns.get(&surviving.id).copied(), Some(32));

    // 2. End-to-end FFI `wz_core_emit_object` (artifacts mode at -O2) emits the custom section.
    let obj_path = dir.join("custom_sec.o");
    let cm_bytes = encode_core_module(&cm).unwrap();
    let emit_json = serde_json::json!({
        "mode": "artifacts",
        "finish_post_lto": true,
        "emit_options": {
            "opt_level": "default",
            "pic": true,
            "emit_debug": false,
            "object_options": {}
        },
        "tm": {
            "target": "aarch64-apple-darwin",
            "opt_level": "default",
            "pic": true,
            "emit_debug": false,
            "emitter": "arm64",
            "optimizer": "wz-opt",
            "settings": { "rustc_version": "1.101.0", "target_triple": "aarch64-apple-darwin" }
        },
        "paths": {
            "obj_path": obj_path.to_string_lossy()
        }
    })
    .to_string();
    let mut out_meta = WzCoreBuf::empty();
    let mut out_err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_emit_object(
            slice_of(&cm_bytes),
            slice_of(emit_json.as_bytes()),
            &mut out_meta,
            &mut out_err,
        )
    };
    let err_bytes = unsafe { take_buf(out_err) };
    let _ = unsafe { take_buf(out_meta) };
    assert_eq!(
        rc,
        WZ_CORE_OK,
        "emit_object artifacts failed: {}",
        String::from_utf8_lossy(&err_bytes)
    );
    let obj_bytes = std::fs::read(&obj_path).unwrap();
    assert!(obj_bytes.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]));
    assert!(
        obj_bytes.windows(b"__wz_custom".len()).any(|w| w == b"__wz_custom"),
        "Mach-O object must preserve custom section name `__wz_custom` after -O2 optimization"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compiler_build_id_folds_both_adapter_and_core_digests() {
    use whizzler_core::emit::{
        backend_image_digest, compiler_build_id, compiler_build_id_for_digests,
        self_core_image_digest, set_canonical_backend_image,
    };

    let core_a = [0x11u8; 32];
    let core_b = [0x22u8; 32];
    let adapter_a = [0xAAu8; 32];
    let adapter_b = [0xBBu8; 32];

    let id_aa = compiler_build_id_for_digests("1.101.0", adapter_a, core_a);
    let id_ba = compiler_build_id_for_digests("1.101.0", adapter_b, core_a);
    let id_ab = compiler_build_id_for_digests("1.101.0", adapter_a, core_b);
    assert_ne!(id_aa, id_ba, "changing adapter digest must change compiler_build_id");
    assert_ne!(id_aa, id_ab, "changing core digest must change compiler_build_id");
    assert_ne!(id_ba, id_ab);

    // Live process self-core digest is present and folds with canonical backend image overrides.
    assert!(self_core_image_digest().is_some());
    let dir = temp_dir("build-id");
    let fake_adapter_1 = dir.join("adapter_v1.bin");
    let fake_adapter_2 = dir.join("adapter_v2.bin");
    std::fs::write(&fake_adapter_1, b"adapter-image-v1").unwrap();
    std::fs::write(&fake_adapter_2, b"adapter-image-v2").unwrap();

    set_canonical_backend_image(fake_adapter_1);
    let d1 = backend_image_digest().expect("digest v1");
    let b1 = compiler_build_id("1.101.0").expect("build_id v1");

    set_canonical_backend_image(fake_adapter_2);
    let d2 = backend_image_digest().expect("digest v2");
    let b2 = compiler_build_id("1.101.0").expect("build_id v2");

    assert_ne!(d1, d2);
    assert_ne!(b1, b2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pgo_profile_cache_reloads_in_place_overwrite_and_resets() {
    use whizzler_core::emit::{load_pgo_profile_cached, reset_daemon_state_core};

    let dir = temp_dir("pgo-reload");
    let prof_path = dir.join("hot.wzpgo");

    let mut p1 = WzPgoProfile::new_instr("aarch64-apple-darwin");
    p1.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: "hot_fn".to_owned(),
        cfg_hash: 1,
        entry_count: 111,
        block_counts: vec![(0, 111)],
        edge_counts: vec![],
    });
    p1.write_file(&prof_path).unwrap();

    let loaded1 = load_pgo_profile_cached(&prof_path).unwrap();
    assert_eq!(loaded1.instr_records.len(), 1);
    assert_eq!(loaded1.instr_records[0].entry_count, 111);

    // Overwrite in place at the exact same path with updated counts and a second symbol.
    let mut p2 = WzPgoProfile::new_instr("aarch64-apple-darwin");
    p2.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: "hot_fn".to_owned(),
        cfg_hash: 1,
        entry_count: 9999,
        block_counts: vec![(0, 9999)],
        edge_counts: vec![],
    });
    p2.instr_records.push(WzPgoInstrRecord {
        normalized_symbol: "cold_fn".to_owned(),
        cfg_hash: 2,
        entry_count: 3,
        block_counts: vec![(0, 3)],
        edge_counts: vec![],
    });
    p2.write_file(&prof_path).unwrap();

    let loaded2 = load_pgo_profile_cached(&prof_path).unwrap();
    assert_eq!(loaded2.instr_records.len(), 2);
    let hot2 = loaded2
        .instr_records
        .iter()
        .find(|r| r.normalized_symbol == "hot_fn")
        .expect("hot_fn record");
    let cold2 = loaded2
        .instr_records
        .iter()
        .find(|r| r.normalized_symbol == "cold_fn")
        .expect("cold_fn record");
    assert_eq!(hot2.entry_count, 9999);
    assert_eq!(cold2.entry_count, 3);

    // Resetting daemon state clears the cache and subsequent reads still succeed cleanly.
    reset_daemon_state_core();
    let loaded3 = load_pgo_profile_cached(&prof_path).unwrap();
    assert_eq!(loaded3.instr_records.len(), 2);
    let hot3 = loaded3
        .instr_records
        .iter()
        .find(|r| r.normalized_symbol == "hot_fn")
        .expect("hot_fn record after reset");
    assert_eq!(hot3.entry_count, 9999);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn core_target_machine_emit_options_enables_folding_and_cold_split_at_o1() {
    use std::sync::Arc;
    use whizzler_core::emit::artifacts::CoreTargetMachine;
    use whizzler_core::emit::{Arm64Emitter, SessionCodegenSettings, WzOptOptimizer};
    use wz_target::OptLevel;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let tm = CoreTargetMachine {
        target,
        opt_level: OptLevel::Less,
        pic: true,
        emit_debug: false,
        strip_local_symbols: false,
        is_lto: false,
        codegen_units: 1,
        embed_wzir: false,
        lazy_rlib: false,
        defer_local_codegen: false,
        patchable_o0: false,
        settings: SessionCodegenSettings::default(),
        optimizer: Arc::new(WzOptOptimizer::default()),
        emitter: Arc::new(Arm64Emitter),
    };

    let o0 = tm.emit_options(OptLevel::None).object_options;
    assert!(!o0.fold_identical, "-O0 must keep fold_identical disabled");
    assert!(!o0.fold_rodata, "-O0 must keep fold_rodata disabled");
    assert!(!o0.fold_relro, "-O0 must keep fold_relro disabled");
    assert!(!o0.cold_section_split, "-O0 must keep cold_section_split disabled");

    for level in [
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Aggressive,
        OptLevel::Size,
        OptLevel::MinSize,
    ] {
        let oo = tm.emit_options(level).object_options;
        assert!(oo.fold_identical, "{level:?} must enable fold_identical");
        assert!(oo.fold_rodata, "{level:?} must enable fold_rodata");
        assert!(oo.fold_relro, "{level:?} must enable fold_relro");
        assert!(oo.cold_section_split, "{level:?} must enable cold_section_split");
    }
}

#[test]
fn lazy_stub_artifacts_reuses_single_wzlt_for_bc_and_stub_obj() {
    check_lazy_stub(false);
    check_lazy_stub(true);
}

fn check_lazy_stub(unhashed: bool) {
    let dir = temp_dir("lazy-stub-bc-obj");
    let bc_path = dir.join("unit.rcgu.bc");
    let obj_path = dir.join("unit.rcgu.o");

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut cm = CoreModule::from_ir(
        "lazy_unit".to_owned(),
        build_sample_ir(target, "lazy_add", 7),
    );
    cm.is_deferred_lazy = true;
    cm.pre_lto_only = true;
    let mut wire = encode_core_module(&cm).unwrap();
    if unhashed {
        let start = 16 + cm.name.len();
        let mut ephemeral = Vec::new();
        wz_ir::codec::encode_module_unhashed_into(&cm.ir, &mut ephemeral);
        wire[start..start + ephemeral.len()].copy_from_slice(&ephemeral);
        assert!(decode_core_module(&wire).is_err());
    }

    let req = serde_json::json!({
        "mode": "artifacts",
        "artifact_kind": "lazy_stub_with_wzir",
        "remaining_cgus": 1,
        "finish_post_lto": false,
        "tm": {
            "target": "aarch64-apple-darwin",
            "opt_level": "none",
            "pic": true,
            "emit_debug": false,
            "strip_local_symbols": false,
            "is_lto": false,
            "codegen_units": 1,
            "embed_wzir": true,
            "lazy_rlib": true,
            "defer_local_codegen": false,
            "patchable_o0": false,
            "optimizer": "wz-opt",
            "emitter": "wz-arm64",
            "settings": { "rustc_version": "1.101.0" }
        },
        "emit_options": { "opt_level": "none", "pic": true, "emit_debug": false },
        "paths": {
            "ir_path": null,
            "bc_path": bc_path.to_string_lossy(),
            "asm_path": null,
            "obj_path": obj_path.to_string_lossy(),
        }
    })
    .to_string();

    let mut out = WzCoreBuf::empty();
    let mut err = WzCoreBuf::empty();
    let rc = unsafe {
        wz_core_emit_object(
            slice_of(&wire),
            slice_of(req.as_bytes()),
            &mut out,
            &mut err,
        )
    };
    let _ = unsafe { take_buf(out) };
    let err_bytes = unsafe { take_buf(err) };
    assert_eq!(
        rc,
        WZ_CORE_OK,
        "lazy_stub_with_wzir artifacts failed: {}",
        String::from_utf8_lossy(&err_bytes)
    );

    let bc_bytes = std::fs::read(&bc_path).expect("read .bc");
    let obj_bytes = std::fs::read(&obj_path).expect("read .o");
    let info = wz_obj::inspect_wzir_member_borrowed(&obj_bytes).expect("inspect stub .o");
    assert!(info.is_deferred, "lazy stub must carry __wz_deferred_ marker");
    let embedded = info.wzir.expect("lazy stub must carry embedded .wzir");
    assert_eq!(whizzler_core::pre_lto::decode_wzlt_module(embedded).unwrap(), cm.ir);
    let hashed = encode_module(&cm.ir);
    assert!(embedded.windows(hashed.len()).any(|w| w == hashed));
    assert_eq!(
        embedded,
        bc_bytes.as_slice(),
        "bc_path and stub .o must share exact single-encoded WZLT bytes"
    );
    let summary = whizzler_core::pre_lto::decode_wzlt_reach_summary(embedded)
        .expect("WZLT must carry WZRS");
    assert!(!summary.func_prios.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}
