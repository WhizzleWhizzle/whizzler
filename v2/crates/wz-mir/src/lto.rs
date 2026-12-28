//! Thin ThinLTO/FatLTO adapter delegating all LTO planning, merging, internalization,
//! and partition emission to `libwhizzler_core` (`wz-core`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;

use wz_ir::{Module, decode_module, encode_module};

use crate::core_ffi::core_lib;
use crate::rustc_compat::{CrateType, non_rlib_crate_types};

/// Returns `true` when this crate emits an `rlib` output (including mixed crate types like
/// `["rlib", "cdylib"]` or `["rlib", "staticlib"]`, excluding `--test` harnesses).
#[inline]
pub(crate) fn has_rlib_crate_type(crate_types: &[CrateType], is_test: bool) -> bool {
    !is_test && crate_types.contains(&CrateType::Rlib)
}

/// Returns `true` when this crate emits `CrateType::Rlib` alongside at least one non-rlib
/// linked crate type (`cdylib`, `staticlib`, `dylib`, `bin`, etc.).
///
/// Such crates must NOT merge upstream `.rlib` code/statics into `compiled_modules` (which
/// `link_binary` archives directly into this crate's `.rlib`, duplicating upstream statics
/// and `thread_local!`s for downstream crates that also depend on them — issue #12).
#[inline]
pub(crate) fn mixed_rlib_needs_isolation(crate_types: &[CrateType], is_test: bool) -> bool {
    has_rlib_crate_type(crate_types, is_test) && !non_rlib_crate_types(crate_types).is_empty()
}

/// Returns `true` when `path` points inside a prebuilt rustc sysroot (`.../lib/rustlib/...`)
/// whose `.rlib` archives never carry `.wzir` or `__wz_deferred_*` lazy stubs.
pub(crate) fn is_prebuilt_sysroot_rlib(path: &Path) -> bool {
    let mut saw_lib = false;
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if s.eq_ignore_ascii_case("rustlib") && saw_lib {
            return true;
        }
        saw_lib = s.eq_ignore_ascii_case("lib");
    }
    false
}

/// Returns `true` when `dev_lazy` applies to this crate.
///
/// Host build tools (`CrateType::ProcMacro` and Cargo `build_script_*`) never enable
/// `dev_lazy` (`lazy_rlib`/`defer_local_codegen`/`embed_wzir`) when `lto_mode.is_none()`.
#[inline]
pub(crate) fn effective_dev_lazy(
    dev_lazy: bool,
    lto_mode_is_none: bool,
    is_proc_macro: bool,
    crate_name: &str,
) -> bool {
    dev_lazy && !(lto_mode_is_none && crate::pgo::is_pgo_excluded_crate(is_proc_macro, crate_name))
}

/// Decides whether link-time `materialize_cross_crate_lto_ffi` should run.
///
/// Under `dev_lazy` with `lto_mode.is_none()`, host crates (`proc_macro` and
/// `build_script_*`) skip cross-crate LTO unless an upstream `.rlib` actually
/// contains a `__wz_deferred_*` lazy stub (checked lazily via `any_lazy_rlib`).
pub(crate) fn should_run_cross_crate_lto(
    lto_mode_is_some: bool,
    dev_lazy: bool,
    is_proc_macro: bool,
    crate_name: &str,
    any_lazy_rlib: impl FnOnce() -> bool,
) -> bool {
    if lto_mode_is_some {
        if is_proc_macro {
            dev_lazy && any_lazy_rlib()
        } else {
            true
        }
    } else if dev_lazy {
        if crate::pgo::is_pgo_excluded_crate(is_proc_macro, crate_name) {
            any_lazy_rlib()
        } else {
            true
        }
    } else {
        false
    }
}

pub(crate) fn rlib_contains_wzir(rlib_path: &Path) -> bool {
    if is_prebuilt_sysroot_rlib(rlib_path) {
        return false;
    }
    let op = serde_json::json!({
        "op": "rlib_contains_wzir",
        "path": rlib_path.to_string_lossy().into_owned(),
    });
    core_lib()
        .ok()
        .and_then(|lib| lib.lto_helper(&op, &[]).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v["result"].as_bool())
        .unwrap_or(false)
}

pub(crate) fn rlib_contains_lazy_stub(rlib_path: &Path) -> bool {
    if is_prebuilt_sysroot_rlib(rlib_path) {
        return false;
    }
    let op = serde_json::json!({
        "op": "rlib_contains_lazy_stub",
        "path": rlib_path.to_string_lossy().into_owned(),
    });
    core_lib()
        .ok()
        .and_then(|lib| lib.lto_helper(&op, &[]).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v["result"].as_bool())
        .unwrap_or(false)
}

/// Opaque handle to a live in-core ThinLTO session (`CoreThinSession`) allocated inside
/// `libwhizzler_core`, released deterministically on `Drop`.
pub struct WzThinData {
    handle: *mut c_void,
}

// SAFETY: `CoreThinSession` inside `libwhizzler_core` is immutable during parallel
// `optimize_and_codegen_thin` calls and uses internal atomics for `remaining_modules`.
unsafe impl Send for WzThinData {}
unsafe impl Sync for WzThinData {}

impl WzThinData {
    /// Wraps a raw `CoreThinSession` pointer returned by `wz_core_thin_session_create`.
    pub(crate) fn from_raw(handle: *mut c_void) -> Self {
        Self { handle }
    }

    #[inline]
    pub(crate) fn raw_handle(&self) -> *const c_void {
        self.handle as *const c_void
    }
}

impl Drop for WzThinData {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Ok(lib) = core_lib() {
                lib.thin_session_free(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Internalizes non-exported symbols in `ir` via `libwhizzler_core`.
pub fn internalize_thin_module(ir: &mut Module, exported_symbols: &HashSet<String>) {
    let raw = encode_module(ir);
    let op = serde_json::json!({
        "op": "internalize_thin_module",
        "exported": exported_symbols.iter().collect::<Vec<_>>(),
    });
    if let Ok(lib) = core_lib()
        && let Ok(out) = lib.lto_helper(&op, &raw)
        && let Ok(decoded) = decode_module(&out)
    {
        *ir = decoded;
    }
}

/// Merges multiple `wz_ir::Module`s into a single FatLTO module via `libwhizzler_core`.
pub fn merge_ir_modules(
    modules: &[Module],
    exported_symbols: &HashSet<String>,
) -> Result<Module, String> {
    let mut blob = Vec::new();
    blob.extend_from_slice(&(modules.len() as u32).to_le_bytes());
    for m in modules {
        let enc = encode_module(m);
        blob.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        blob.extend_from_slice(&enc);
    }
    let op = serde_json::json!({
        "op": "merge_ir_modules",
        "exported": exported_symbols.iter().collect::<Vec<_>>(),
    });
    let out = core_lib()?.lto_helper(&op, &blob)?;
    decode_module(&out).map_err(|e| format!("WZIR decode failed after merge_ir_modules: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn dev_lazy_excludes_proc_macro_and_build_script_when_lto_none() {
        assert!(!effective_dev_lazy(true, true, true, "my_derive"));
        assert!(!effective_dev_lazy(true, true, false, "build_script_build"));
        assert!(!effective_dev_lazy(true, true, false, "build_script_main"));
        assert!(effective_dev_lazy(true, true, false, "regular_dep"));
        assert!(!effective_dev_lazy(false, true, false, "regular_dep"));
    }

    #[test]
    fn cross_crate_lto_skips_host_crates_under_dev_lazy_unless_lazy_stub_present() {
        // Without lazy upstream stubs, proc_macro and build_script_* skip cross-crate LTO.
        assert!(!should_run_cross_crate_lto(false, true, true, "my_derive", || false));
        assert!(!should_run_cross_crate_lto(false, true, false, "build_script_build", || false));

        // Soundness guard: if an upstream .rlib contains a __wz_deferred_* lazy stub,
        // host crates MUST still materialize it.
        assert!(should_run_cross_crate_lto(false, true, true, "my_derive", || true));
        assert!(should_run_cross_crate_lto(false, true, false, "build_script_build", || true));

        // Regular binaries under dev_lazy always run without needing the rlib probe.
        let probed = Cell::new(false);
        assert!(should_run_cross_crate_lto(false, true, false, "my_app", || {
            probed.set(true);
            false
        }));
        assert!(!probed.get());

        // When neither lto_mode nor dev_lazy is set, LTO never runs.
        assert!(!should_run_cross_crate_lto(false, false, false, "my_app", || true));

        // With explicit lto_mode, proc_macro only runs if dev_lazy && lazy upstream stub exists.
        assert!(!should_run_cross_crate_lto(true, false, true, "my_derive", || true));
        assert!(!should_run_cross_crate_lto(true, true, true, "my_derive", || false));
        assert!(should_run_cross_crate_lto(true, true, true, "my_derive", || true));
        assert!(should_run_cross_crate_lto(true, false, false, "my_app", || false));
    }

    #[test]
    fn sysroot_rlib_filter_matches_rustlib_paths_only() {
        assert!(is_prebuilt_sysroot_rlib(Path::new(
            "/Users/me/.rustup/toolchains/1.101.0/lib/rustlib/aarch64-apple-darwin/lib/libstd-abc.rlib"
        )));
        assert!(!is_prebuilt_sysroot_rlib(Path::new(
            "/tmp/target/debug/deps/libserde-1234.rlib"
        )));
    }

    #[test]
    fn mixed_rlib_crate_types_require_isolation() {
        assert!(!mixed_rlib_needs_isolation(&[CrateType::Rlib], false));
        assert!(!mixed_rlib_needs_isolation(&[CrateType::Cdylib], false));
        assert!(!mixed_rlib_needs_isolation(&[CrateType::Executable], false));
        assert!(mixed_rlib_needs_isolation(&[CrateType::Rlib, CrateType::Cdylib], false));
        assert!(mixed_rlib_needs_isolation(&[CrateType::Rlib, CrateType::StaticLib], false));
        assert!(mixed_rlib_needs_isolation(&[CrateType::Rlib, CrateType::Dylib], false));
        assert!(!mixed_rlib_needs_isolation(&[CrateType::Rlib, CrateType::Cdylib], true));
        assert!(has_rlib_crate_type(&[CrateType::Rlib, CrateType::Cdylib], false));
        assert!(!has_rlib_crate_type(&[CrateType::Cdylib], false));
    }
}
