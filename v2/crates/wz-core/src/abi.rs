//! Versioned C ABI (`WZ_CORE_ABI_VERSION = 1`) exposed by `libwhizzler_core`
//! for thin per-toolchain `wz-mir` adapters (`1.99.1`, `1.100.1`, `1.101.0`, `nightly`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustc_hash::FxHashSet;
use wz_ir::{decode_module, encode_module};
use wz_obj::{DebugFormat, ObjectOptions};
use wz_opt::PgoMode;
use wz_runtime::pgo::WzPgoProfile;
use wz_target::{OptLevel, TargetSpec};

use crate::delta_verify::{
    serialize_delta_verify_json, verify_delta_module_against_bytes,
    verify_emitted_delta_fits_slack_bytes,
};
use crate::emit::artifacts::{
    CoreArtifactPaths, CoreTargetMachine, acquire_codegen_lease, acquire_opt_lease,
    emit_module_artifacts_core, resolve_emitter_by_name, resolve_optimizer,
};
use crate::emit::{
    EmitOptions, ObjectArtifactKind, SessionCodegenSettings, WzLtoMode, active_content_cache,
    backend_image_digest, compiler_build_id, demote_available_externally_for_module,
    emit_lazy_stub_object, enable_ram_body_cache, is_mono_cache_enabled_for, mono_cache_stats,
    object_cache_key_with_kind_and_nounwind, publish_mono_cache, publish_mono_cache_force,
    reset_daemon_state_core, reset_mono_cache_stats, set_canonical_backend_image, set_daemon_mode,
    sync_content_cache_dir,
};
use crate::lto::cross_crate::{CoreLtoRequest, materialize_cross_crate_lto_core};
use crate::lto::rlib_scan::{rlib_contains_lazy_stub, rlib_contains_wzir};
use crate::lto::thin_session::{CoreLtoModuleInput, CoreThinSession, run_fat_lto_core};
use crate::lto::{internalize_thin_module, merge_ir_modules};
use crate::module::{
    CoreModule, decode_core_module, decode_core_module_with_raw_wzir,
    decode_core_module_with_raw_wzir_trusted, encode_core_module,
};
use crate::pre_lto::{
    decode_wzlt_bundle_full, decode_wzlt_module, decode_wzlt_summary,
    encode_wzlt_bundle_full, encode_wzlt_bundle_full_with_raw_wzir,
};
use crate::rmeta_slice::{extract_rlib_metadata_range, find_object_section_range};

/// Authoritative C ABI version checked fail-closed by every thin `wz-mir` adapter.
pub const WZ_CORE_ABI_VERSION: u32 = 1;

pub const WZ_CORE_FEAT_WZIR_UNHASHED: u64 = 1 << 0;
pub const WZ_CORE_FEAT_WZCM_COMPACT_DEBUG: u64 = 1 << 1;
pub const WZ_CORE_FEAT_FUSED_OPT: u64 = 1 << 2;
pub const WZ_CORE_FEAT_WZIR_FAST_BULK: u64 = 1 << 3;

#[unsafe(no_mangle)]
pub extern "C" fn wz_core_features() -> u64 {
    WZ_CORE_FEAT_WZIR_UNHASHED
        | WZ_CORE_FEAT_WZCM_COMPACT_DEBUG
        | WZ_CORE_FEAT_FUSED_OPT
        | WZ_CORE_FEAT_WZIR_FAST_BULK
}

/// C ABI status codes.
pub const WZ_CORE_OK: u32 = 0;
pub const WZ_CORE_ERR: u32 = 1;

/// Owned byte buffer returned across the C ABI; caller must release with [`wz_core_buf_free`].
#[repr(C)]
#[derive(Debug)]
pub struct WzCoreBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl WzCoreBuf {
    pub const fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    pub fn from_vec(mut v: Vec<u8>) -> Self {
        let out = Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        };
        std::mem::forget(v);
        out
    }

    pub fn from_string(s: String) -> Self {
        Self::from_vec(s.into_bytes())
    }
}

/// Borrowed byte slice passed across the C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WzCoreSlice {
    pub ptr: *const u8,
    pub len: usize,
}

impl WzCoreSlice {
    /// # Safety
    /// Caller guarantees `ptr` is valid for `len` bytes when `len > 0`.
    unsafe fn as_bytes<'a>(self) -> &'a [u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: guaranteed by C ABI contract.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

fn write_buf(dst: *mut WzCoreBuf, buf: WzCoreBuf) {
    if !dst.is_null() {
        // SAFETY: caller provides a valid writable out-pointer.
        unsafe { *dst = buf };
    } else if !buf.ptr.is_null() {
        // SAFETY: reclaim allocation if caller ignored the out-pointer.
        unsafe { drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap)) };
    }
}

fn run_ffi(out_err: *mut WzCoreBuf, f: impl FnOnce() -> Result<(), String>) -> u32 {
    write_buf(out_err, WzCoreBuf::empty());
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => WZ_CORE_OK,
        Ok(Err(msg)) => {
            write_buf(out_err, WzCoreBuf::from_string(msg));
            WZ_CORE_ERR
        }
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("wz-core panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("wz-core panic: {s}")
            } else {
                "wz-core panic: unknown payload".to_owned()
            };
            write_buf(out_err, WzCoreBuf::from_string(msg));
            WZ_CORE_ERR
        }
    }
}

/// Returns [`WZ_CORE_ABI_VERSION`].
#[unsafe(no_mangle)]
pub extern "C" fn wz_core_abi_version() -> u32 {
    WZ_CORE_ABI_VERSION
}

/// Frees a [`WzCoreBuf`] previously returned by a `wz_core_*` entrypoint.
///
/// # Safety
/// `buf` must have been allocated by `libwhizzler_core` and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_buf_free(buf: WzCoreBuf) {
    if !buf.ptr.is_null() && buf.cap > 0 {
        // SAFETY: `buf` originated from `WzCoreBuf::from_vec`.
        unsafe { drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap)) };
    }
}

// ---------------------------------------------------------------------------
// JSON option parsers (using existing workspace `serde_json`)
// ---------------------------------------------------------------------------

fn parse_json(slice: WzCoreSlice) -> Result<serde_json::Value, String> {
    // SAFETY: FFI contract.
    let bytes = unsafe { slice.as_bytes() };
    serde_json::from_slice(bytes).map_err(|e| format!("invalid wz-core JSON: {e}"))
}

fn parse_opt_level(v: &serde_json::Value) -> OptLevel {
    match v.as_str().unwrap_or("none") {
        "less" | "1" => OptLevel::Less,
        "default" | "2" => OptLevel::Default,
        "aggressive" | "3" => OptLevel::Aggressive,
        "size" | "s" => OptLevel::Size,
        "min_size" | "z" => OptLevel::MinSize,
        _ => OptLevel::None,
    }
}

fn parse_pgo_mode(v: &serde_json::Value) -> PgoMode {
    match v.as_u64().unwrap_or(0) {
        1 => PgoMode::Record,
        2 => PgoMode::Use,
        _ => PgoMode::Off,
    }
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = match bytes[2 * i] {
            b'0'..=b'9' => bytes[2 * i] - b'0',
            b'a'..=b'f' => bytes[2 * i] - b'a' + 10,
            b'A'..=b'F' => bytes[2 * i] - b'A' + 10,
            _ => return None,
        };
        let lo = match bytes[2 * i + 1] {
            b'0'..=b'9' => bytes[2 * i + 1] - b'0',
            b'a'..=b'f' => bytes[2 * i + 1] - b'a' + 10,
            b'A'..=b'F' => bytes[2 * i + 1] - b'A' + 10,
            _ => return None,
        };
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn to_hex32(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

fn parse_pgo_from_json(v: &serde_json::Value) -> Result<(PgoMode, Option<Arc<WzPgoProfile>>), String> {
    let mode = parse_pgo_mode(&v["pgo_mode"]);
    if mode != PgoMode::Use {
        return Ok((mode, None));
    }
    if let Some(p) = v["pgo_profile_path"].as_str().filter(|s| !s.is_empty()) {
        return Ok((
            mode,
            Some(crate::emit::cache_state::load_pgo_profile_cached(Path::new(p))?),
        ));
    }
    Ok((mode, None))
}

fn parse_debug_format(v: &serde_json::Value) -> DebugFormat {
    match v.as_str().unwrap_or("auto") {
        "none" => DebugFormat::None,
        "dwarf" => DebugFormat::Dwarf,
        "codeview" => DebugFormat::CodeView,
        _ => DebugFormat::Auto,
    }
}

fn parse_os_ver(v: &serde_json::Value) -> Option<(u16, u8, u8)> {
    let arr = v.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some((
        arr[0].as_u64()? as u16,
        arr[1].as_u64()? as u8,
        arr[2].as_u64()? as u8,
    ))
}

fn parse_emit_options(v: &serde_json::Value) -> EmitOptions {
    let oo = &v["object_options"];
    let def_oo = ObjectOptions::default();
    EmitOptions {
        opt_level: parse_opt_level(&v["opt_level"]),
        pic: v["pic"].as_bool().unwrap_or(true),
        emit_debug: v["emit_debug"].as_bool().unwrap_or(false),
        object_options: ObjectOptions {
            unwind_info: oo["unwind_info"].as_bool().unwrap_or(def_oo.unwind_info),
            fold_identical: oo["fold_identical"]
                .as_bool()
                .unwrap_or(def_oo.fold_identical),
            fold_rodata: oo["fold_rodata"].as_bool().unwrap_or(def_oo.fold_rodata),
            fold_relro: oo["fold_relro"].as_bool().unwrap_or(def_oo.fold_relro),
            cold_section_split: oo["cold_section_split"]
                .as_bool()
                .unwrap_or(def_oo.cold_section_split),
            emit_addrsig: oo["emit_addrsig"].as_bool().unwrap_or(def_oo.emit_addrsig),
            emit_per_symbol_comdats: oo["emit_per_symbol_comdats"]
                .as_bool()
                .unwrap_or(def_oo.emit_per_symbol_comdats),
            strip_local_symbols: oo["strip_local_symbols"]
                .as_bool()
                .unwrap_or(def_oo.strip_local_symbols),
            debug_format: parse_debug_format(&oo["debug_format"]),
            macho_min_os: parse_os_ver(&oo["macho_min_os"]),
            macho_sdk: parse_os_ver(&oo["macho_sdk"]),
            macho_platform: oo["macho_platform"].as_u64().and_then(|v| u32::try_from(v).ok()),
        },
    }
}

fn parse_session_settings(v: &serde_json::Value) -> SessionCodegenSettings {
    SessionCodegenSettings {
        rustc_version: v["rustc_version"].as_str().unwrap_or("").to_owned(),
        target_triple: v["target_triple"].as_str().unwrap_or("").to_owned(),
        target_cpu: v["target_cpu"].as_str().unwrap_or("").to_owned(),
        target_features: v["target_features"].as_str().unwrap_or("").to_owned(),
        reloc_model: v["reloc_model"].as_str().unwrap_or("pic").to_owned(),
        code_model: v["code_model"].as_str().unwrap_or("None").to_owned(),
        debuginfo: v["debuginfo"].as_str().unwrap_or("None").to_owned(),
        panic_strategy: v["panic_strategy"].as_str().unwrap_or("Unwind").to_owned(),
        pgo_mode_tag: v["pgo_mode_tag"].as_u64().unwrap_or(0) as u8,
        pgo_profile_digest: v["pgo_profile_digest"].as_str().and_then(parse_hex32),
    }
}

fn parse_target_machine(v: &serde_json::Value) -> Result<CoreTargetMachine, String> {
    let target_str = v["target"]
        .as_str()
        .ok_or_else(|| "missing `target` in CoreTargetMachine JSON".to_owned())?;
    let target = TargetSpec::parse(target_str)
        .map_err(|e| format!("invalid target `{target_str}`: {e}"))?;
    let (pgo_mode, pgo_profile) = parse_pgo_from_json(v)?;
    let opt_name = v["optimizer"].as_str().unwrap_or("wz-opt");
    let emit_name = v["emitter"].as_str().unwrap_or("auto");
    Ok(CoreTargetMachine {
        target,
        opt_level: parse_opt_level(&v["opt_level"]),
        pic: v["pic"].as_bool().unwrap_or(true),
        emit_debug: v["emit_debug"].as_bool().unwrap_or(false),
        strip_local_symbols: v["strip_local_symbols"].as_bool().unwrap_or(false),
        is_lto: v["is_lto"].as_bool().unwrap_or(false),
        codegen_units: v["codegen_units"].as_u64().unwrap_or(16) as usize,
        embed_wzir: v["embed_wzir"].as_bool().unwrap_or(false),
        lazy_rlib: v["lazy_rlib"].as_bool().unwrap_or(false),
        defer_local_codegen: v["defer_local_codegen"].as_bool().unwrap_or(false),
        patchable_o0: v["patchable_o0"].as_bool().unwrap_or(false),
        settings: parse_session_settings(&v["settings"]),
        optimizer: resolve_optimizer(opt_name, pgo_mode, pgo_profile),
        emitter: resolve_emitter_by_name(emit_name, &target),
    })
}

fn parse_artifact_kind(v: &serde_json::Value) -> ObjectArtifactKind {
    match v.as_str().unwrap_or("native") {
        "native_with_wzir" => ObjectArtifactKind::NativeWithWzir,
        "lazy_stub_with_wzir" => ObjectArtifactKind::LazyStubWithWzir,
        _ => ObjectArtifactKind::NativeOnly,
    }
}

fn parse_artifact_paths(v: &serde_json::Value) -> CoreArtifactPaths {
    CoreArtifactPaths {
        ir_path: v["ir_path"].as_str().map(PathBuf::from),
        bc_path: v["bc_path"].as_str().map(PathBuf::from),
        asm_path: v["asm_path"].as_str().map(PathBuf::from),
        obj_path: v["obj_path"].as_str().map(PathBuf::from),
    }
}

fn parse_string_set(v: &serde_json::Value) -> Option<Arc<FxHashSet<String>>> {
    let arr = v.as_array()?;
    let mut set = FxHashSet::with_capacity_and_hasher(arr.len(), Default::default());
    for item in arr {
        if let Some(s) = item.as_str() {
            set.insert(s.to_owned());
        }
    }
    Some(Arc::new(set))
}

fn parse_lto_mode(v: &serde_json::Value) -> Option<WzLtoMode> {
    let s = v.as_str()?;
    WzLtoMode::parse(s).ok()
}

// ---------------------------------------------------------------------------
// Exported C ABI Entrypoints
// ---------------------------------------------------------------------------

/// Process-wide cache and daemon state control (`WFC6` mono/object caches & build identity).
///
/// # Safety
/// `req_json` must be valid for reads; `out_json` and `out_err` must be valid writable pointers or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_cache_control(
    req_json: WzCoreSlice,
    out_json: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_json, WzCoreBuf::empty());
    run_ffi(out_err, || {
        let req = parse_json(req_json)?;
        let op = req["op"].as_str().unwrap_or("");
        let resp = match op {
            "sync_content_cache_dir" => {
                let dir = req["dir"].as_str().map(PathBuf::from);
                sync_content_cache_dir(dir.as_deref());
                serde_json::json!({ "ok": true })
            }
            "enable_ram_body_cache" => {
                let max_bytes = req["max_bytes"].as_u64().unwrap_or(0) as usize;
                enable_ram_body_cache(max_bytes);
                serde_json::json!({ "ok": true })
            }
            "publish_mono_cache" => {
                publish_mono_cache();
                serde_json::json!({ "ok": true })
            }
            "publish_mono_cache_force" => {
                publish_mono_cache_force();
                serde_json::json!({ "ok": true })
            }
            "reset_daemon_state" => {
                reset_daemon_state_core();
                serde_json::json!({ "ok": true })
            }
            "mono_cache_stats" => {
                let (h, m, s, k) = mono_cache_stats();
                serde_json::json!({ "hits": h, "misses": m, "stores": s, "skips": k })
            }
            "reset_mono_cache_stats" => {
                reset_mono_cache_stats();
                serde_json::json!({ "ok": true })
            }
            "set_daemon_mode" => {
                set_daemon_mode(req["on"].as_bool().unwrap_or(false));
                serde_json::json!({ "ok": true })
            }
            "set_canonical_backend_image" => {
                if let Some(p) = req["path"].as_str() {
                    set_canonical_backend_image(PathBuf::from(p));
                }
                serde_json::json!({ "ok": true })
            }
            "backend_image_digest" => {
                let hex = backend_image_digest().map(|d| to_hex32(&d));
                serde_json::json!({ "digest": hex })
            }
            "compiler_build_id" => {
                let ver = req["rustc_version"].as_str().unwrap_or("");
                let hex = compiler_build_id(ver).map(|d| to_hex32(&d));
                serde_json::json!({ "build_id": hex })
            }
            other => return Err(format!("unknown wz_core_cache_control op `{other}`")),
        };
        write_buf(out_json, WzCoreBuf::from_string(resp.to_string()));
        Ok(())
    })
}

/// Optimizes a `WZIR` v2 module in-core using `WzOptOptimizer` (with PGO, threads,
/// `extern_nounwind`, and `WFC6` cache) and returns optimized `WZIR` v2 bytes.
///
/// # Safety
/// `ir_bytes`/`opts_json` must be valid for reads; `out_ir`/`out_err` writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_optimize_module(
    ir_bytes: WzCoreSlice,
    opts_json: WzCoreSlice,
    out_ir: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_ir, WzCoreBuf::empty());
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let raw_ir = unsafe { ir_bytes.as_bytes() };
        let opts = parse_json(opts_json)?;
        let opt_level = parse_opt_level(&opts["opt_level"]);
        if opt_level == OptLevel::None {
            write_buf(out_ir, WzCoreBuf::from_vec(raw_ir.to_vec()));
            return Ok(());
        }
        let mut ir = decode_module(raw_ir).map_err(|e| format!("WZIR decode failed: {e}"))?;
        let (pgo_mode, pgo_profile) = parse_pgo_from_json(&opts)?;
        let opt_name = opts["optimizer"].as_str().unwrap_or("wz-opt");
        let optimizer = resolve_optimizer(opt_name, pgo_mode, pgo_profile);
        let stage = opts["stage"].as_str().unwrap_or("full");
        let remaining = opts["remaining_cgus"].as_u64().unwrap_or(1).max(1) as usize;
        let explicit_threads = opts["threads"].as_u64().map(|t| t as usize);
        let lease = if explicit_threads.is_none() {
            acquire_opt_lease(&ir, opt_level, remaining)
        } else {
            None
        };
        let threads = explicit_threads.unwrap_or_else(|| lease.as_ref().map_or(1, |l| l.threads()));
        let use_cache = opts["use_cache"].as_bool().unwrap_or(true)
            && is_mono_cache_enabled_for(opt_level);
        let cache = if use_cache {
            active_content_cache()
        } else {
            None
        };
        let extern_nounwind = parse_string_set(&opts["extern_nounwind"]);
        let res = match stage {
            "pre_lto" => optimizer.optimize_pre_lto_with_threads(
                &mut ir,
                opt_level,
                cache.as_deref(),
                threads,
            ),
            "post_lto" => optimizer.optimize_post_lto_with_extern_nounwind(
                &mut ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            ),
            "post_lto_early" => optimizer.optimize_post_lto_early_with_extern_nounwind(
                &mut ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            ),
            "post_lto_late" => optimizer.optimize_post_lto_late_with_extern_nounwind(
                &mut ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            ),
            _ => optimizer.optimize_with_cache_and_threads(
                &mut ir,
                opt_level,
                cache.as_deref(),
                threads,
            ),
        };
        drop(lease);
        res?;
        let encoded = encode_module(&ir);
        write_buf(out_ir, WzCoreBuf::from_vec(encoded));
        Ok(())
    })
}

fn bundle_for_emit(module: &CoreModule, raw: &[u8], thin: bool) -> Result<Vec<u8>, String> {
    if wz_ir::codec::wzir_is_unhashed(raw) {
        encode_wzlt_bundle_full(module, thin)
    } else {
        encode_wzlt_bundle_full_with_raw_wzir(module, raw, thin)
    }
}

/// Compiles/emits a `WZCM` [`CoreModule`] into object bytes, assembly text, lazy stub,
/// or streams directly to `CoreArtifactPaths` on disk (with optional fused post-LTO opt).
///
/// # Safety
/// `mod_bytes`/`opts_json` must be valid for reads; `out_bytes`/`out_err` writable or null.
/// WZCM input must come directly from a trusted in-process encoder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_emit_object(
    mod_bytes: WzCoreSlice,
    opts_json: WzCoreSlice,
    out_bytes: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_bytes, WzCoreBuf::empty());
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let raw_mod = unsafe { mod_bytes.as_bytes() };
        let opts = parse_json(opts_json)?;
        let mode = opts["mode"].as_str().unwrap_or("bytes");
        let emit_opts = parse_emit_options(&opts["emit_options"]);
        let finish_post_lto = opts["finish_post_lto"].as_bool().unwrap_or(false);
        let opt_stage = opts["opt_stage"].as_str();
        let opt_threads = opts["opt_threads"].as_u64().map(|t| t as usize);
        let needs_cfg =
            finish_post_lto || opt_stage == Some("full") || emit_opts.opt_level != OptLevel::None;
        let decode = || decode_core_module_with_raw_wzir_trusted(raw_mod, needs_cfg);
        match mode {
            "lazy_stub" => {
                let module_name = opts["module_name"].as_str().unwrap_or("lazy");
                let target_str = opts["target"].as_str().ok_or("missing target for lazy_stub")?;
                let target = TargetSpec::parse(target_str)
                    .map_err(|e| format!("invalid target `{target_str}`: {e}"))?;
                let stub = emit_lazy_stub_object(module_name, &target, raw_mod)?;
                write_buf(out_bytes, WzCoreBuf::from_vec(stub));
                Ok(())
            }
            "artifacts" => {
                let (mut module, raw_wzir) = decode()?;
                let tm = parse_target_machine(&opts["tm"])?;
                let paths = parse_artifact_paths(&opts["paths"]);
                let artifact_kind = parse_artifact_kind(&opts["artifact_kind"]);
                let extern_nounwind = parse_string_set(&opts["extern_nounwind"]);
                let remaining = opts["remaining_cgus"].as_u64().unwrap_or(1).max(1) as usize;

                let mut pre_lto_wzir: Option<Vec<u8>> = None;
                if artifact_kind == ObjectArtifactKind::NativeWithWzir {
                    pre_lto_wzir = Some(bundle_for_emit(&module, raw_wzir, false)?);
                } else if artifact_kind == ObjectArtifactKind::LazyStubWithWzir
                    && paths.ir_path.is_none()
                    && paths.asm_path.is_none()
                {
                    pre_lto_wzir = Some(bundle_for_emit(&module, raw_wzir, paths.bc_path.is_some())?);
                }

                if finish_post_lto
                    && artifact_kind != ObjectArtifactKind::LazyStubWithWzir
                    && emit_opts.opt_level != OptLevel::None
                {
                    let opt_lease = acquire_opt_lease(&module.ir, emit_opts.opt_level, remaining);
                    let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
                    let res = tm.optimize_module_post_lto_with_extern_nounwind(
                        &mut module,
                        emit_opts.opt_level,
                        opt_threads,
                        extern_nounwind.clone(),
                    );
                    drop(opt_lease);
                    res?;
                } else if opt_stage == Some("full")
                    && artifact_kind == ObjectArtifactKind::NativeOnly
                    && emit_opts.opt_level != OptLevel::None
                {
                    let opt_lease = if opt_threads.is_none() {
                        acquire_opt_lease(&module.ir, emit_opts.opt_level, remaining)
                    } else {
                        None
                    };
                    let eff_opt_threads = opt_threads
                        .map(|t| t.max(1))
                        .or_else(|| opt_lease.as_ref().map(|lease| lease.threads()))
                        .unwrap_or(1);
                    let res = tm.optimize_module_with_threads(
                        &mut module,
                        emit_opts.opt_level,
                        eff_opt_threads,
                    );
                    drop(opt_lease);
                    res?;
                }

                let explicit_threads = opts["threads"].as_u64().map(|t| t as usize);
                let cg_lease = if explicit_threads.is_none()
                    && artifact_kind != ObjectArtifactKind::LazyStubWithWzir
                {
                    acquire_codegen_lease(&module.ir, paths.obj_path.is_some(), remaining)
                } else {
                    None
                };
                let cg_threads =
                    explicit_threads.unwrap_or_else(|| cg_lease.as_ref().map_or(1, |l| l.threads()));
                let live_dispatch_ov = opts["live_dispatch"].as_bool();
                let force_dwarf_ov = opts["force_dwarf_unwind"].as_bool();
                let res = crate::emit::live_dispatch::with_live_emit_overrides(
                    live_dispatch_ov,
                    force_dwarf_ov,
                    || {
                        emit_module_artifacts_core(
                            &paths,
                            &mut module,
                            &tm,
                            &emit_opts,
                            cg_threads,
                            artifact_kind,
                            pre_lto_wzir.as_deref(),
                            extern_nounwind.as_deref(),
                        )
                    },
                );
                drop(cg_lease);
                res?;
                Ok(())
            }
            "asm" => {
                let (mut module, _) = decode()?;
                let target = if let Some(ts) = opts["target"].as_str() {
                    TargetSpec::parse(ts).map_err(|e| format!("invalid target `{ts}`: {e}"))?
                } else {
                    module.ir.target
                };
                let emitter_name = opts["emitter"].as_str().unwrap_or("auto");
                let emitter = resolve_emitter_by_name(emitter_name, &target);
                demote_available_externally_for_module(&mut module);
                let asm = emitter.emit_assembly(&module.ir, &target, &emit_opts)?;
                write_buf(out_bytes, WzCoreBuf::from_string(asm));
                Ok(())
            }
            _ => {
                // In-memory object emission returning raw `.o` bytes.
                let (mut module, raw_wzir) = decode()?;
                let target = if let Some(ts) = opts["target"].as_str() {
                    TargetSpec::parse(ts).map_err(|e| format!("invalid target `{ts}`: {e}"))?
                } else {
                    module.ir.target
                };
                let emitter_name = opts["emitter"].as_str().unwrap_or("auto");
                let emitter = resolve_emitter_by_name(emitter_name, &target);
                let threads = opts["threads"].as_u64().unwrap_or(1).max(1) as usize;
                let patchable_o0 = opts["patchable_o0"].as_bool().unwrap_or(false);
                let extern_nounwind = parse_string_set(&opts["extern_nounwind"]);
                let embed_wzir = opts["embed_wzir"].as_bool().unwrap_or(false);
                let wzir_bytes = if embed_wzir {
                    Some(bundle_for_emit(&module, raw_wzir, false)?)
                } else {
                    None
                };
                let live_dispatch_ov = opts["live_dispatch"].as_bool();
                let force_dwarf_ov = opts["force_dwarf_unwind"].as_bool();
                demote_available_externally_for_module(&mut module);
                let obj = crate::emit::live_dispatch::with_live_emit_overrides(
                    live_dispatch_ov,
                    force_dwarf_ov,
                    || {
                        emitter.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
                            &module,
                            &target,
                            &emit_opts,
                            wzir_bytes.as_deref(),
                            None,
                            threads,
                            patchable_o0,
                            extern_nounwind.as_deref(),
                        )
                    },
                )?;
                write_buf(out_bytes, WzCoreBuf::from_vec(obj));
                Ok(())
            }
        }
    })
}

/// Encodes a `WZCM` [`CoreModule`] into a canonical `WZLT` v1 envelope.
///
/// # Safety
/// `mod_bytes` must be valid for reads; `out_wzlt`/`out_err` writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_encode_wzlt(
    mod_bytes: WzCoreSlice,
    is_thin: u8,
    out_wzlt: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_wzlt, WzCoreBuf::empty());
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let raw = unsafe { mod_bytes.as_bytes() };
        let (module, raw_wzir) = decode_core_module_with_raw_wzir(raw)?;
        let encoded = encode_wzlt_bundle_full_with_raw_wzir(&module, raw_wzir, is_thin != 0)?;
        write_buf(out_wzlt, WzCoreBuf::from_vec(encoded));
        Ok(())
    })
}

/// Decodes a `WZLT` v1 envelope:
/// - `mode == 0`: returns encoded `WZCM` [`CoreModule`] (IR + complete `WzModuleMeta`).
/// - `mode == 1`: returns JSON `ModuleSymbolSummary`.
/// - `mode == 2`: returns raw `WZIR` v2 module bytes.
///
/// # Safety
/// `wzlt_bytes` must be valid for reads; `out_bytes`/`out_err` writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_decode_wzlt(
    wzlt_bytes: WzCoreSlice,
    mode: u8,
    out_bytes: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_bytes, WzCoreBuf::empty());
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let raw = unsafe { wzlt_bytes.as_bytes() };
        match mode {
            0 => {
                let (ir, meta) = decode_wzlt_bundle_full(raw)?;
                let mut cm = CoreModule::from_ir(meta.module_name.clone(), ir);
                let pre_opt = meta.pre_lto_optimized;
                meta.apply_to(&mut cm);
                cm.pre_lto_only = pre_opt;
                write_buf(out_bytes, WzCoreBuf::from_vec(encode_core_module(&cm)?));
            }
            1 => {
                let sum = decode_wzlt_summary(raw)?;
                let json = serde_json::json!({
                    "module_name": sum.module_name,
                    "defined_funcs": sum.defined_funcs,
                    "extern_funcs": sum.extern_funcs,
                    "defined_data": sum.defined_data,
                    "used_symbols": sum.used_symbols,
                    "nounwind_funcs": sum.nounwind_funcs,
                });
                write_buf(out_bytes, WzCoreBuf::from_string(json.to_string()));
            }
            2 => {
                let ir = decode_wzlt_module(raw)?;
                let enc = encode_module(&ir);
                write_buf(out_bytes, WzCoreBuf::from_vec(enc));
            }
            other => return Err(format!("invalid wz_core_decode_wzlt mode {other}")),
        }
        Ok(())
    })
}

/// Multi-operation LTO & cache-key helper covering:
/// - `rlib_contains_wzir`, `rlib_contains_lazy_stub`
/// - `internalize_thin_module`, `merge_ir_modules`
/// - `materialize_cross_crate_lto`
/// - `run_fat_lto`
/// - `object_cache_key`
///
/// # Safety
/// `op_json`/`payload` must be valid for reads; `out_bytes`/`out_err` writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_lto_helper(
    op_json: WzCoreSlice,
    payload: WzCoreSlice,
    out_bytes: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_bytes, WzCoreBuf::empty());
    run_ffi(out_err, || {
        let req = parse_json(op_json)?;
        // SAFETY: FFI contract.
        let raw = unsafe { payload.as_bytes() };
        let op = req["op"].as_str().unwrap_or("");
        match op {
            "rlib_contains_wzir" => {
                let path = req["path"].as_str().ok_or("missing path")?;
                let yes = rlib_contains_wzir(Path::new(path));
                write_buf(
                    out_bytes,
                    WzCoreBuf::from_string(serde_json::json!({ "result": yes }).to_string()),
                );
            }
            "rlib_contains_lazy_stub" => {
                let path = req["path"].as_str().ok_or("missing path")?;
                let yes = rlib_contains_lazy_stub(Path::new(path));
                write_buf(
                    out_bytes,
                    WzCoreBuf::from_string(serde_json::json!({ "result": yes }).to_string()),
                );
            }
            "internalize_thin_module" => {
                let mut ir = decode_module(raw).map_err(|e| format!("WZIR decode failed: {e}"))?;
                let exported: HashSet<String> = req["exported"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                internalize_thin_module(&mut ir, &exported);
                let enc = encode_module(&ir);
                write_buf(out_bytes, WzCoreBuf::from_vec(enc));
            }
            "merge_ir_modules" => {
                let exported: HashSet<String> = req["exported"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                let modules = decode_framed_ir_modules(raw)?;
                let merged = merge_ir_modules(&modules, &exported)?;
                let enc = encode_module(&merged);
                write_buf(out_bytes, WzCoreBuf::from_vec(enc));
            }
            "object_cache_key" => {
                let module = decode_core_module(raw)?;
                let build_id = req["build_id"]
                    .as_str()
                    .and_then(parse_hex32)
                    .ok_or("invalid build_id hex")?;
                let settings = parse_session_settings(&req["settings"]);
                let target_str = req["target"].as_str().ok_or("missing target")?;
                let target = TargetSpec::parse(target_str)
                    .map_err(|e| format!("invalid target `{target_str}`: {e}"))?;
                let emitter_name = req["emitter"].as_str().unwrap_or("auto");
                let emitter = resolve_emitter_by_name(emitter_name, &target);
                let emit_opts = parse_emit_options(&req["emit_options"]);
                let kind = parse_artifact_kind(&req["artifact_kind"]);
                let extern_nounwind = parse_string_set(&req["extern_nounwind"]);
                let key = object_cache_key_with_kind_and_nounwind(
                    &build_id,
                    &settings,
                    &target,
                    emitter.as_ref(),
                    &emit_opts,
                    &module,
                    kind,
                    None,
                    extern_nounwind.as_deref(),
                );
                write_buf(
                    out_bytes,
                    WzCoreBuf::from_string(serde_json::json!({ "key": to_hex32(&key) }).to_string()),
                );
            }
            "materialize_cross_crate_lto" => {
                let tm = parse_target_machine(&req["tm"])?;
                let local_objects = req["local_objects"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|item| {
                        Some((
                            item["idx"].as_u64()? as usize,
                            item["name"].as_str()?.to_owned(),
                            PathBuf::from(item["path"].as_str()?),
                        ))
                    })
                    .collect();
                let rlibs = req["rlibs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|item| {
                        Some((
                            item["cnum"].as_u64()? as u32,
                            PathBuf::from(item["path"].as_str()?),
                        ))
                    })
                    .collect();
                let str_vec = |k: &str| -> Vec<String> {
                    req[k]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                };
                let core_req = CoreLtoRequest {
                    crate_name: req["crate_name"].as_str().unwrap_or("").to_owned(),
                    is_pure_exe: req["is_pure_exe"].as_bool().unwrap_or(false),
                    preserve_rlib_isolation: req["preserve_rlib_isolation"].as_bool().unwrap_or(false),
                    lto_mode: parse_lto_mode(&req["lto_mode"]),
                    local_objects,
                    allocator_object: req["allocator_object"].as_str().map(PathBuf::from),
                    rlibs,
                    exported_symbols_for_lto: str_vec("exported_symbols_for_lto"),
                    exported_symbols: str_vec("exported_symbols"),
                    linked_symbols: str_vec("linked_symbols"),
                    obj_path_template: req["obj_path_template"].as_str().unwrap_or("").to_owned(),
                    rlib_path_template: req["rlib_path_template"].as_str().unwrap_or("").to_owned(),
                };
                let res = materialize_cross_crate_lto_core(&tm, &core_req)?;
                let resp = serde_json::json!({
                    "replaced_local_indices": res.replaced_local_indices,
                    "emitted_partitions": res.emitted_partitions.iter().map(|p| {
                        serde_json::json!({
                            "name": p.name,
                            "object_path": p.object_path.to_string_lossy(),
                        })
                    }).collect::<Vec<_>>(),
                    "replaced_rlibs": res.replaced_rlibs.iter().map(|(c, p)| {
                        serde_json::json!({
                            "cnum": c,
                            "path": p.as_ref().map(|x| x.to_string_lossy().into_owned()),
                        })
                    }).collect::<Vec<_>>(),
                    "temp_archives": res.temp_archives.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
                });
                write_buf(out_bytes, WzCoreBuf::from_string(resp.to_string()));
            }
            "run_fat_lto" => {
                let target_str = req["target"].as_str().ok_or("missing target")?;
                let target = TargetSpec::parse(target_str)
                    .map_err(|e| format!("invalid target `{target_str}`: {e}"))?;
                let tm = parse_target_machine(&req["tm"])?;
                let paths = parse_artifact_paths(&req["paths"]);
                let exported: Vec<String> = req["exported_symbols_for_lto"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                let rlibs: Vec<PathBuf> = req["linked_rlibs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(PathBuf::from))
                    .collect();
                let inputs = decode_framed_lto_inputs(raw)?;
                run_fat_lto_core(target, &tm, inputs, &exported, &rlibs, &paths)?;
                write_buf(out_bytes, WzCoreBuf::from_string("{\"ok\":true}".to_owned()));
            }
            other => return Err(format!("unknown wz_core_lto_helper op `{other}`")),
        }
        Ok(())
    })
}

fn decode_framed_ir_modules(blob: &[u8]) -> Result<Vec<wz_ir::Module>, String> {
    let mut pos = 0usize;
    let take_u32 = |pos: &mut usize| -> Result<u32, String> {
        let end = pos.checked_add(4).ok_or("framed IR overflow")?;
        let s = blob.get(*pos..end).ok_or("truncated framed IR")?;
        *pos = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let count = take_u32(&mut pos)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = take_u32(&mut pos)? as usize;
        let end = pos.checked_add(len).ok_or("framed IR item overflow")?;
        let slice = blob.get(pos..end).ok_or("truncated framed IR item")?;
        pos = end;
        out.push(decode_module(slice).map_err(|e| format!("WZIR decode failed: {e}"))?);
    }
    Ok(out)
}

/// Framed LTO module input stream:
/// `[u32 count]` followed by `count` entries of:
/// - `u8 kind` (`0` = `WZCM` CoreModule, `1` = file path UTF-8 + name, `2` = `WZLT` bytes + name)
/// - `u32 name_len` + `name_bytes`
/// - `u32 data_len` + `data_bytes`
fn decode_framed_lto_inputs(blob: &[u8]) -> Result<Vec<CoreLtoModuleInput>, String> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = pos.checked_add(n).ok_or("framed LTO overflow")?;
        let s = blob.get(*pos..end).ok_or("truncated framed LTO blob")?;
        *pos = end;
        Ok(s)
    };
    let take_u32 = |pos: &mut usize| -> Result<u32, String> {
        let b = take(pos, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let count = take_u32(&mut pos)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let kind = take(&mut pos, 1)?[0];
        let name_len = take_u32(&mut pos)? as usize;
        let name = std::str::from_utf8(take(&mut pos, name_len)?)
            .map_err(|e| format!("invalid module name UTF-8: {e}"))?
            .to_owned();
        let data_len = take_u32(&mut pos)? as usize;
        let data = take(&mut pos, data_len)?;
        match kind {
            0 => out.push(CoreLtoModuleInput::InMemory(Box::new(decode_core_module(data)?))),
            1 => {
                let p = std::str::from_utf8(data)
                    .map_err(|e| format!("invalid path UTF-8: {e}"))?;
                out.push(CoreLtoModuleInput::BitcodeFile(name, PathBuf::from(p)));
            }
            2 => out.push(CoreLtoModuleInput::WzltBytes(name, data.to_vec())),
            other => return Err(format!("invalid framed LTO input kind {other}")),
        }
    }
    Ok(out)
}

/// Creates an opaque in-core ThinLTO session (`*mut CoreThinSession`).
///
/// # Safety
/// Pointer parameters must satisfy C ABI validity contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_thin_session_create(
    req_json: WzCoreSlice,
    modules_blob: WzCoreSlice,
    out_handle: *mut *mut c_void,
    out_info_json: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    if !out_handle.is_null() {
        // SAFETY: writable out-pointer.
        unsafe { *out_handle = std::ptr::null_mut() };
    }
    write_buf(out_info_json, WzCoreBuf::empty());
    run_ffi(out_err, || {
        let req = parse_json(req_json)?;
        // SAFETY: FFI contract.
        let blob = unsafe { modules_blob.as_bytes() };
        let inputs = decode_framed_lto_inputs(blob)?;
        let exported: Vec<String> = req["exported_symbols_for_lto"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let rlibs: Vec<PathBuf> = req["linked_rlibs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(PathBuf::from))
            .collect();
        let absorb_rlibs = req["absorb_rlibs"].as_bool().unwrap_or(false);
        let opt_level = parse_opt_level(&req["opt_level"]);
        let session =
            CoreThinSession::create(inputs, &exported, &rlibs, absorb_rlibs, opt_level)?;
        let info = serde_json::json!({
            "module_names": session.module_names,
        });
        let boxed = Box::new(session);
        let raw_ptr = Box::into_raw(boxed) as *mut c_void;
        if !out_handle.is_null() {
            // SAFETY: writable out-pointer.
            unsafe { *out_handle = raw_ptr };
        } else {
            // SAFETY: free if caller passed null handle out-ptr.
            unsafe { drop(Box::from_raw(raw_ptr as *mut CoreThinSession)) };
        }
        write_buf(out_info_json, WzCoreBuf::from_string(info.to_string()));
        Ok(())
    })
}

/// Runs ThinLTO codegen for partition `idx` inside an active [`CoreThinSession`].
/// Safe to call concurrently from multiple rustc ThinLTO worker threads.
///
/// # Safety
/// `handle` must be a live pointer returned by [`wz_core_thin_session_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_thin_session_codegen(
    handle: *const c_void,
    idx: usize,
    opts_json: WzCoreSlice,
    out_err: *mut WzCoreBuf,
) -> u32 {
    run_ffi(out_err, || {
        if handle.is_null() {
            return Err("null CoreThinSession handle".to_owned());
        }
        // SAFETY: `handle` points to an immutable `CoreThinSession` (`Sync`).
        let session = unsafe { &*(handle as *const CoreThinSession) };
        let opts = parse_json(opts_json)?;
        let tm = parse_target_machine(&opts["tm"])?;
        let opt_level = parse_opt_level(&opts["opt_level"]);
        let paths = parse_artifact_paths(&opts["paths"]);
        session.codegen_module(idx, &tm, opt_level, &paths)
    })
}

/// Frees a [`CoreThinSession`] created by [`wz_core_thin_session_create`].
///
/// # Safety
/// `handle` must have been returned by [`wz_core_thin_session_create`] and not freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_thin_session_free(handle: *mut c_void) {
    if !handle.is_null() {
        // SAFETY: reconstruct Box from `Box::into_raw`.
        unsafe { drop(Box::from_raw(handle as *mut CoreThinSession)) };
    }
}

/// Zero-copy metadata slicer returning `(offset, len)` into the caller's buffer:
/// - `kind == 0`: extract `ar` member named `name` (e.g. `"lib.rmeta"`) and unwrap `.rmeta`.
/// - `kind == 1`: extract object section named `name` (e.g. `".rustc"` or `".rmeta"`).
///
/// # Safety
/// Pointer parameters must satisfy C ABI validity contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_extract_rmeta(
    kind: u8,
    bytes: WzCoreSlice,
    name: WzCoreSlice,
    out_off: *mut usize,
    out_len: *mut usize,
    out_err: *mut WzCoreBuf,
) -> u32 {
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let buf = unsafe { bytes.as_bytes() };
        // SAFETY: FFI contract.
        let name_str = std::str::from_utf8(unsafe { name.as_bytes() })
            .map_err(|e| format!("invalid section/member name UTF-8: {e}"))?;
        let (off, len) = match kind {
            0 => extract_rlib_metadata_range(buf, name_str)?,
            1 => find_object_section_range(buf, name_str)?,
            other => return Err(format!("invalid wz_core_extract_rmeta kind {other}")),
        };
        if !out_off.is_null() {
            // SAFETY: writable out-pointer.
            unsafe { *out_off = off };
        }
        if !out_len.is_null() {
            // SAFETY: writable out-pointer.
            unsafe { *out_len = len };
        }
        Ok(())
    })
}

/// Verifies a delta `WZCM` module (or raw `WZIR` module when `is_wzcm == 0`) against raw
/// base binary bytes using `wz-patcher`, returning JSON [`CoreDeltaVerifyResult`].
///
/// # Safety
/// Pointer parameters must satisfy C ABI validity contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_verify_delta(
    is_wzcm: u8,
    mod_bytes: WzCoreSlice,
    base_bytes: WzCoreSlice,
    emitted_obj_bytes: WzCoreSlice,
    out_json: *mut WzCoreBuf,
    out_err: *mut WzCoreBuf,
) -> u32 {
    write_buf(out_json, WzCoreBuf::empty());
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let raw_mod = unsafe { mod_bytes.as_bytes() };
        // SAFETY: FFI contract.
        let raw_base = unsafe { base_bytes.as_bytes() };
        // SAFETY: FFI contract.
        let raw_obj = unsafe { emitted_obj_bytes.as_bytes() };

        if is_wzcm == 2 {
            let require_dispatch = raw_mod != b"no_dispatch_req";
            let resp = match wz_patcher::live_verify::verify_live_patch_against_binary(
                raw_obj, raw_base, require_dispatch,
            ) {
                Err(detail) => serde_json::json!({
                    "ok": false,
                    "reject_kind": "BaseBinaryUnreadable",
                    "reject_detail": detail,
                }),
                Ok(verified) => {
                    match verified {
                        Ok(rep) => serde_json::json!({
                            "ok": true,
                            "defined_functions": rep.defined_functions,
                            "private_definitions": rep.private_definitions,
                            "required_externs": rep.required_externs,
                            "has_eh_frame": rep.has_eh_frame,
                            "has_lsda": rep.has_lsda,
                            "reloc_count": rep.reloc_count,
                        }),
                        Err(rej) => {
                            let kind = match &rej {
                                wz_patcher::live_verify::LivePatchReject::MalformedObject(_) => {
                                    "MalformedObject"
                                }
                                wz_patcher::live_verify::LivePatchReject::UnsupportedTarget(_) => {
                                    "UnsupportedTarget"
                                }
                                wz_patcher::live_verify::LivePatchReject::ImageTargetMismatch {
                                    ..
                                } => "ImageTargetMismatch",
                                wz_patcher::live_verify::LivePatchReject::NoDefinedFunctions => {
                                    "NoDefinedFunctions"
                                }
                                wz_patcher::live_verify::LivePatchReject::UnsupportedTlsRelocation {
                                    ..
                                } => "UnsupportedTlsRelocation",
                                wz_patcher::live_verify::LivePatchReject::UnsupportedRelocation {
                                    ..
                                } => "UnsupportedRelocation",
                                wz_patcher::live_verify::LivePatchReject::MissingExternalSymbol(
                                    _,
                                ) => "MissingExternalSymbol",
                                wz_patcher::live_verify::LivePatchReject::AmbiguousBaseSymbol(
                                    _,
                                ) => "AmbiguousBaseSymbol",
                                wz_patcher::live_verify::LivePatchReject::MissingDarwinDwarfUnwind => {
                                    "MissingDarwinDwarfUnwind"
                                }
                                wz_patcher::live_verify::LivePatchReject::MissingDispatchTable => {
                                    "MissingDispatchTable"
                                }
                            };
                            serde_json::json!({
                                "ok": false,
                                "reject_kind": kind,
                                "reject_detail": rej.to_string(),
                            })
                        }
                    }
                }
            };
            write_buf(out_json, WzCoreBuf::from_string(resp.to_string()));
            return Ok(());
        }

        let mut res = if is_wzcm != 0 {
            let cm = decode_core_module(raw_mod)?;
            verify_delta_module_against_bytes(&cm.ir, Some(&cm.extern_data), raw_base)
        } else {
            let ir = decode_module(raw_mod).map_err(|e| format!("WZIR decode failed: {e}"))?;
            verify_delta_module_against_bytes(&ir, None, raw_base)
        };

        if !raw_obj.is_empty()
            && let crate::delta_verify::CoreDeltaVerifyResult::Patchable(ref mut rep) = res
        {
            verify_emitted_delta_fits_slack_bytes(raw_obj, raw_base, rep)?;
            if !rep.is_patchable() {
                res = crate::delta_verify::CoreDeltaVerifyResult::SymbolNotPatchable(rep.clone());
            }
        }

        write_buf(
            out_json,
            WzCoreBuf::from_string(serialize_delta_verify_json(&res)),
        );
        Ok(())
    })
}

/// Validates a relocatable object file's structure via `wz-obj`.
///
/// # Safety
/// Pointer parameters must satisfy C ABI validity contracts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_core_check_object(
    obj_bytes: WzCoreSlice,
    out_err: *mut WzCoreBuf,
) -> u32 {
    run_ffi(out_err, || {
        // SAFETY: FFI contract.
        let bytes = unsafe { obj_bytes.as_bytes() };
        wz_obj::read_undefined_symbols(bytes)
            .ok_or_else(|| "wz-core: unrecognized or malformed object file".to_owned())?;
        Ok(())
    })
}

/// Starts the Phase 1 in-process live-patch agent if `WHIZZLER_PATCH_SOCK` is present in
/// the process environment (no-op otherwise).
#[unsafe(no_mangle)]
pub extern "C" fn wz_live_agent_bootstrap() {
    #[cfg(unix)]
    wz_patcher::live_loader::agent::start_from_env();
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[used]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(target_os = "linux", unsafe(link_section = ".init_array"))]
static WZ_LIVE_AGENT_CTOR: extern "C" fn() = wz_live_agent_bootstrap;
