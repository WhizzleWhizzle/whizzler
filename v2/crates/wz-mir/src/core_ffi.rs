//! Dynamic loader and typed Rust FFI bridge from the thin per-toolchain `wz-mir`
//! adapter into the shared compiler core library (`libwhizzler_core.{dylib,so}` /
//! `whizzler_core.dll`).
//!
//! Zero external loader crates are required: Unix uses `libc::{dlopen, dlsym, dladdr}`
//! and Windows uses `kernel32::{LoadLibraryW, GetProcAddress, GetModuleHandleExW}`.
//! Every load verifies `wz_core_abi_version() == EXPECTED_CORE_ABI_VERSION` and fails
//! closed with an actionable diagnostic if missing or mismatched.

use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, DataId, FuncId, InstId, Linkage, Module as IrModule, SlotId, ValueId, Visibility,
    decode_module,
};
use wz_ir::codec::encode_module_into;
use wz_target::OptLevel;

use crate::cx::WzModule;
use crate::debuginfo::{
    DebugFileRecord, DebugInstLoc, DebugScopeRecord, DebugSourceLoc, DebugUnitInfo,
    DebugVarBinding, DebugVarLocation, DebugVarRecord,
};
use crate::repr::{WzDebugLoc, WzDebugScope, WzDebugVar};

/// Expected `wz_core_abi_version()` returned by `libwhizzler_core`.
pub const EXPECTED_CORE_ABI_VERSION: u32 = 1;
const WZ_CORE_FEAT_WZIR_UNHASHED: u64 = 1 << 0;
const WZ_CORE_FEAT_WZCM_COMPACT_DEBUG: u64 = 1 << 1;
const WZ_CORE_FEAT_WZIR_FAST_BULK: u64 = 1 << 3;
/// Environment variable overriding the path to `libwhizzler_core`.
pub const CORE_LIB_ENV: &str = "WHIZZLER_CORE_LIB";

const WZ_CORE_OK: u32 = 0;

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
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WzCoreSlice {
    pub ptr: *const u8,
    pub len: usize,
}

impl WzCoreSlice {
    #[inline]
    pub fn from_bytes(b: &[u8]) -> Self {
        Self {
            ptr: b.as_ptr(),
            len: b.len(),
        }
    }
}

type FnAbiVersion = unsafe extern "C" fn() -> u32;
type FnBufFree = unsafe extern "C" fn(WzCoreBuf);
type FnCacheControl = unsafe extern "C" fn(WzCoreSlice, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnOptimizeModule =
    unsafe extern "C" fn(WzCoreSlice, WzCoreSlice, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnEmitObject =
    unsafe extern "C" fn(WzCoreSlice, WzCoreSlice, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnEncodeWzlt =
    unsafe extern "C" fn(WzCoreSlice, u8, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnDecodeWzlt =
    unsafe extern "C" fn(WzCoreSlice, u8, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnLtoHelper =
    unsafe extern "C" fn(WzCoreSlice, WzCoreSlice, *mut WzCoreBuf, *mut WzCoreBuf) -> u32;
type FnThinCreate = unsafe extern "C" fn(
    WzCoreSlice,
    WzCoreSlice,
    *mut *mut c_void,
    *mut WzCoreBuf,
    *mut WzCoreBuf,
) -> u32;
type FnThinCodegen =
    unsafe extern "C" fn(*const c_void, usize, WzCoreSlice, *mut WzCoreBuf) -> u32;
type FnThinFree = unsafe extern "C" fn(*mut c_void);
type FnExtractRmeta = unsafe extern "C" fn(
    u8,
    WzCoreSlice,
    WzCoreSlice,
    *mut usize,
    *mut usize,
    *mut WzCoreBuf,
) -> u32;
type FnVerifyDelta = unsafe extern "C" fn(
    u8,
    WzCoreSlice,
    WzCoreSlice,
    WzCoreSlice,
    *mut WzCoreBuf,
    *mut WzCoreBuf,
) -> u32;
type FnCheckObject = unsafe extern "C" fn(WzCoreSlice, *mut WzCoreBuf) -> u32;

/// Loaded `libwhizzler_core` function table (pinned for process lifetime).
pub struct CoreLib {
    _handle: usize,
    pub loaded_path: PathBuf,
    pub abi_version: u32,
    pub features: u64,
    buf_free: FnBufFree,
    cache_control: FnCacheControl,
    optimize_module: FnOptimizeModule,
    emit_object: FnEmitObject,
    encode_wzlt: FnEncodeWzlt,
    decode_wzlt: FnDecodeWzlt,
    lto_helper: FnLtoHelper,
    thin_create: FnThinCreate,
    thin_codegen: FnThinCodegen,
    thin_free: FnThinFree,
    extract_rmeta: FnExtractRmeta,
    verify_delta: FnVerifyDelta,
    check_object: FnCheckObject,
}

// SAFETY: Every function pointer targets a thread-safe `extern "C"` symbol in `libwhizzler_core`,
// and the loaded dynamic library handle stays resident for the process lifetime.
unsafe impl Send for CoreLib {}
unsafe impl Sync for CoreLib {}

/// Platform filename for the shared compiler core library.
pub const fn core_lib_filename() -> &'static str {
    if cfg!(target_os = "macos") {
        "libwhizzler_core.dylib"
    } else if cfg!(windows) {
        "whizzler_core.dll"
    } else {
        "libwhizzler_core.so"
    }
}

#[cfg(unix)]
fn self_image_path() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let addr = self_image_path as fn() -> Option<PathBuf> as *const c_void;
    let rc = unsafe { libc::dladdr(addr, &mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(name.to_bytes())))
}

#[cfg(windows)]
fn self_image_path() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const c_void,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameW(h_module: *mut c_void, lp_filename: *mut u16, n_size: u32) -> u32;
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    let addr = self_image_path as fn() -> Option<PathBuf> as *const c_void;
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut cap = 260usize;
    loop {
        let mut buf = vec![0u16; cap];
        let written = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if written == 0 {
            return None;
        }
        if written < buf.len() {
            return Some(PathBuf::from(OsString::from_wide(&buf[..written])));
        }
        if cap >= 65_536 {
            return None;
        }
        cap = (cap * 2).min(65_536);
    }
}

#[cfg(not(any(unix, windows)))]
fn self_image_path() -> Option<PathBuf> {
    None
}

fn candidate_core_paths_with(
    self_path: Option<&Path>,
    current_exe: Option<&Path>,
    cargo_target_dir: Option<&Path>,
    whizzler_home: Option<&Path>,
    home: Option<&Path>,
    userprofile: Option<&Path>,
    leaf: &str,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_if_new = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };

    if let Some(dir) = self_path.and_then(Path::parent) {
        push_if_new(dir.join(leaf));
        if let Some(parent) = dir.parent() {
            push_if_new(parent.join(leaf));
            push_if_new(parent.join("backend").join(leaf));
            push_if_new(parent.join("release").join(leaf));
            push_if_new(parent.join("debug").join(leaf));
            if let Some(gp) = parent.parent() {
                push_if_new(gp.join("release").join(leaf));
                push_if_new(gp.join("debug").join(leaf));
            }
        }
    }
    if let Some(dir) = current_exe.and_then(Path::parent) {
        push_if_new(dir.join(leaf));
        if let Some(parent) = dir.parent() {
            push_if_new(parent.join(leaf));
            push_if_new(parent.join("backend").join(leaf));
            push_if_new(parent.join("release").join(leaf));
            push_if_new(parent.join("debug").join(leaf));
        }
    }
    if let Some(td) = cargo_target_dir.filter(|p| !p.as_os_str().is_empty()) {
        push_if_new(td.join("release").join(leaf));
        push_if_new(td.join("debug").join(leaf));
    }
    if let Some(wh) = whizzler_home.filter(|p| !p.as_os_str().is_empty()) {
        push_if_new(wh.join("backend").join(leaf));
    } else {
        if let Some(h) = home.filter(|p| !p.as_os_str().is_empty()) {
            push_if_new(h.join(".whizzler").join("backend").join(leaf));
        }
        if let Some(up) = userprofile.filter(|p| !p.as_os_str().is_empty()) {
            push_if_new(up.join(".whizzler").join("backend").join(leaf));
        }
    }
    out
}

fn candidate_core_paths() -> Result<Vec<PathBuf>, String> {
    if let Some(explicit) = std::env::var_os(CORE_LIB_ENV) {
        let p = PathBuf::from(&explicit);
        if explicit.is_empty() {
            return Err(format!("{CORE_LIB_ENV} is set but empty"));
        }
        if !p.is_file() {
            return Err(format!(
                "{CORE_LIB_ENV} points to `{}` which does not exist or is not a file",
                p.display()
            ));
        }
        return Ok(vec![p]);
    }

    let self_path = self_image_path();
    let current_exe = std::env::current_exe().ok();
    let cargo_target_dir = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from);
    let whizzler_home = std::env::var_os("WHIZZLER_HOME").map(PathBuf::from);
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let userprofile = std::env::var_os("USERPROFILE").map(PathBuf::from);
    Ok(candidate_core_paths_with(
        self_path.as_deref(),
        current_exe.as_deref(),
        cargo_target_dir.as_deref(),
        whizzler_home.as_deref(),
        home.as_deref(),
        userprofile.as_deref(),
        core_lib_filename(),
    ))
}

#[cfg(unix)]
unsafe fn open_lib_raw(path: &Path) -> Result<*mut c_void, String> {
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("NUL byte in core library path `{}`", path.display()))?;
    let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(format!("dlopen(`{}`) failed: {err}", path.display()));
    }
    Ok(handle)
}

#[cfg(unix)]
unsafe fn load_sym_raw(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name `{name}`"))?;
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing required symbol `{name}` in libwhizzler_core"));
    }
    Ok(ptr)
}

#[cfg(windows)]
unsafe fn open_lib_raw(path: &Path) -> Result<*mut c_void, String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        return Err(format!(
            "LoadLibraryW(`{}`) failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok(handle)
}

#[cfg(windows)]
unsafe fn load_sym_raw(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
    }
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name `{name}`"))?;
    let ptr = unsafe { GetProcAddress(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing required symbol `{name}` in whizzler_core.dll"));
    }
    Ok(ptr)
}

unsafe fn load_sym_opt(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    unsafe { load_sym_raw(handle, name) }.ok()
}

/// Loads `libwhizzler_core` from `path` and verifies `wz_core_abi_version()` fail-closed.
pub fn load_core_from_path(path: &Path) -> Result<CoreLib, String> {
    unsafe {
        let handle = open_lib_raw(path)?;
        let abi_fn: FnAbiVersion =
            std::mem::transmute(load_sym_raw(handle, "wz_core_abi_version")?);
        let ver = abi_fn();
        if ver != EXPECTED_CORE_ABI_VERSION {
            return Err(format!(
                "libwhizzler_core ABI version mismatch at `{}`: adapter expects v{EXPECTED_CORE_ABI_VERSION}, found v{ver}",
                path.display()
            ));
        }
        let features = load_sym_opt(handle, "wz_core_features").map_or(0, |ptr| {
            let probe: unsafe extern "C" fn() -> u64 = std::mem::transmute(ptr);
            probe()
        });
        let lib = CoreLib {
            _handle: handle as usize,
            loaded_path: path.to_path_buf(),
            abi_version: ver,
            features,
            buf_free: std::mem::transmute::<*mut c_void, FnBufFree>(load_sym_raw(
                handle,
                "wz_core_buf_free",
            )?),
            cache_control: std::mem::transmute::<*mut c_void, FnCacheControl>(load_sym_raw(
                handle,
                "wz_core_cache_control",
            )?),
            optimize_module: std::mem::transmute::<*mut c_void, FnOptimizeModule>(load_sym_raw(
                handle,
                "wz_core_optimize_module",
            )?),
            emit_object: std::mem::transmute::<*mut c_void, FnEmitObject>(load_sym_raw(
                handle,
                "wz_core_emit_object",
            )?),
            encode_wzlt: std::mem::transmute::<*mut c_void, FnEncodeWzlt>(load_sym_raw(
                handle,
                "wz_core_encode_wzlt",
            )?),
            decode_wzlt: std::mem::transmute::<*mut c_void, FnDecodeWzlt>(load_sym_raw(
                handle,
                "wz_core_decode_wzlt",
            )?),
            lto_helper: std::mem::transmute::<*mut c_void, FnLtoHelper>(load_sym_raw(
                handle,
                "wz_core_lto_helper",
            )?),
            thin_create: std::mem::transmute::<*mut c_void, FnThinCreate>(load_sym_raw(
                handle,
                "wz_core_thin_session_create",
            )?),
            thin_codegen: std::mem::transmute::<*mut c_void, FnThinCodegen>(load_sym_raw(
                handle,
                "wz_core_thin_session_codegen",
            )?),
            thin_free: std::mem::transmute::<*mut c_void, FnThinFree>(load_sym_raw(
                handle,
                "wz_core_thin_session_free",
            )?),
            extract_rmeta: std::mem::transmute::<*mut c_void, FnExtractRmeta>(load_sym_raw(
                handle,
                "wz_core_extract_rmeta",
            )?),
            verify_delta: std::mem::transmute::<*mut c_void, FnVerifyDelta>(load_sym_raw(
                handle,
                "wz_core_verify_delta",
            )?),
            check_object: std::mem::transmute::<*mut c_void, FnCheckObject>(load_sym_raw(
                handle,
                "wz_core_check_object",
            )?),
        };
        // Register the adapter plugin image path with `libwhizzler_core` when loaded inside
        // `librustc_codegen_whizzler_v2`, so direct `rustc` invocations and pooled `whizzlerd-v2`
        // workers always fold the exact same `(adapter, core)` image digest pair.
        if let Some(self_path) = self_image_path()
            && self_path
                .file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|stem| stem.contains("rustc_codegen_whizzler_v2"))
        {
            let req = serde_json::json!({
                "op": "set_canonical_backend_image",
                "path": self_path.to_string_lossy(),
            });
            let _ = lib.cache_control(&req);
        }
        Ok(lib)
    }
}

/// Returns the process-wide loaded `libwhizzler_core` handle, discovering and loading it
/// once on first success and failing closed with a clear diagnostic if absent or incompatible.
/// Failures are not permanently cached so a subsequent attempt (for example after setting
/// `WHIZZLER_CORE_LIB`) can retry cleanly.
pub fn core_lib() -> Result<&'static CoreLib, String> {
    static INSTANCE: OnceLock<CoreLib> = OnceLock::new();
    static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(lib) = INSTANCE.get() {
        return Ok(lib);
    }
    let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(lib) = INSTANCE.get() {
        return Ok(lib);
    }
    let candidates = candidate_core_paths()?;
    let mut errors = Vec::new();
    for p in &candidates {
        if !p.is_file() {
            continue;
        }
        match load_core_from_path(p) {
            Ok(lib) => {
                let _ = INSTANCE.set(lib);
                return Ok(INSTANCE.get().expect("just initialized"));
            }
            Err(e) => errors.push(e),
        }
    }
    if !errors.is_empty() {
        return Err(format!(
            "failed to load {}: {}",
            core_lib_filename(),
            errors.join("; ")
        ));
    }
    let searched: Vec<String> = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    Err(format!(
        "unable to locate {} (set {CORE_LIB_ENV} or install beside/above adapter; searched: [{}])",
        core_lib_filename(),
        searched.join(", ")
    ))
}

impl CoreLib {
    pub fn supports_unhashed_wzir(&self) -> bool {
        self.features & WZ_CORE_FEAT_WZIR_UNHASHED != 0
    }

    pub fn supports_compact_debug(&self) -> bool {
        self.features & WZ_CORE_FEAT_WZCM_COMPACT_DEBUG != 0
    }

    pub fn supports_fast_bulk_wzir(&self) -> bool {
        self.features & WZ_CORE_FEAT_WZIR_FAST_BULK != 0
    }

    pub(crate) fn encode_for_emit(&self, m: &WzModule, native_only: bool) -> Result<Vec<u8>, String> {
        encode_wz_module_wire_with_opts(
            m,
            native_only && self.supports_unhashed_wzir(),
            native_only && self.supports_fast_bulk_wzir(),
            self.supports_compact_debug(),
        )
    }

    unsafe fn take_buf(&self, buf: WzCoreBuf) -> Vec<u8> {
        if buf.ptr.is_null() || buf.len == 0 {
            unsafe { (self.buf_free)(buf) };
            return Vec::new();
        }
        let v = unsafe { std::slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
        unsafe { (self.buf_free)(buf) };
        v
    }

    unsafe fn take_err(&self, err: WzCoreBuf) -> String {
        String::from_utf8_lossy(&unsafe { self.take_buf(err) }).into_owned()
    }

    pub fn cache_control(&self, req: &serde_json::Value) -> Result<serde_json::Value, String> {
        let req_str = req.to_string();
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.cache_control)(WzCoreSlice::from_bytes(req_str.as_bytes()), &mut out, &mut err)
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        let bytes = unsafe { self.take_buf(out) };
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid cache_control JSON: {e}"))
    }

    pub fn optimize_ir(&self, ir_bytes: &[u8], opts: &serde_json::Value) -> Result<Vec<u8>, String> {
        let opts_str = opts.to_string();
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.optimize_module)(
                WzCoreSlice::from_bytes(ir_bytes),
                WzCoreSlice::from_bytes(opts_str.as_bytes()),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(unsafe { self.take_buf(out) })
    }

    pub fn emit_object(&self, mod_bytes: &[u8], opts: &serde_json::Value) -> Result<Vec<u8>, String> {
        let opts_str = opts.to_string();
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.emit_object)(
                WzCoreSlice::from_bytes(mod_bytes),
                WzCoreSlice::from_bytes(opts_str.as_bytes()),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(unsafe { self.take_buf(out) })
    }

    pub fn encode_wzlt(&self, mod_bytes: &[u8], is_thin: bool) -> Result<Vec<u8>, String> {
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.encode_wzlt)(
                WzCoreSlice::from_bytes(mod_bytes),
                u8::from(is_thin),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(unsafe { self.take_buf(out) })
    }

    pub fn decode_wzlt(&self, wzlt_bytes: &[u8], mode: u8) -> Result<Vec<u8>, String> {
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.decode_wzlt)(
                WzCoreSlice::from_bytes(wzlt_bytes),
                mode,
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(unsafe { self.take_buf(out) })
    }

    pub fn lto_helper(&self, op: &serde_json::Value, payload: &[u8]) -> Result<Vec<u8>, String> {
        let op_str = op.to_string();
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.lto_helper)(
                WzCoreSlice::from_bytes(op_str.as_bytes()),
                WzCoreSlice::from_bytes(payload),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(unsafe { self.take_buf(out) })
    }

    pub fn thin_session_create(
        &self,
        req: &serde_json::Value,
        modules_blob: &[u8],
    ) -> Result<(*mut c_void, serde_json::Value), String> {
        let req_str = req.to_string();
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut info = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.thin_create)(
                WzCoreSlice::from_bytes(req_str.as_bytes()),
                WzCoreSlice::from_bytes(modules_blob),
                &mut handle,
                &mut info,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(info) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        let info_bytes = unsafe { self.take_buf(info) };
        let parsed = serde_json::from_slice(&info_bytes)
            .map_err(|e| format!("invalid thin_session info JSON: {e}"))?;
        Ok((handle, parsed))
    }

    pub fn thin_session_codegen(
        &self,
        handle: *const c_void,
        idx: usize,
        opts: &serde_json::Value,
    ) -> Result<(), String> {
        let opts_str = opts.to_string();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.thin_codegen)(
                handle,
                idx,
                WzCoreSlice::from_bytes(opts_str.as_bytes()),
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(())
    }

    pub fn thin_session_free(&self, handle: *mut c_void) {
        if !handle.is_null() {
            unsafe { (self.thin_free)(handle) };
        }
    }

    pub fn extract_rmeta_range(
        &self,
        kind: u8,
        bytes: &[u8],
        name: &str,
    ) -> Result<(usize, usize), String> {
        let mut off = 0usize;
        let mut len = 0usize;
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.extract_rmeta)(
                kind,
                WzCoreSlice::from_bytes(bytes),
                WzCoreSlice::from_bytes(name.as_bytes()),
                &mut off,
                &mut len,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok((off, len))
    }

    pub fn verify_delta(
        &self,
        is_wzcm: bool,
        mod_bytes: &[u8],
        base_bytes: &[u8],
        emitted_obj_bytes: &[u8],
    ) -> Result<serde_json::Value, String> {
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let rc = unsafe {
            (self.verify_delta)(
                u8::from(is_wzcm),
                WzCoreSlice::from_bytes(mod_bytes),
                WzCoreSlice::from_bytes(base_bytes),
                WzCoreSlice::from_bytes(emitted_obj_bytes),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        let bytes = unsafe { self.take_buf(out) };
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid verify_delta JSON: {e}"))
    }

    pub fn verify_live_patch(
        &self,
        base_bytes: &[u8],
        emitted_obj_bytes: &[u8],
        require_dispatch_table: bool,
    ) -> Result<serde_json::Value, String> {
        let mut out = WzCoreBuf::empty();
        let mut err = WzCoreBuf::empty();
        let mode_flag: &[u8] = if require_dispatch_table {
            b""
        } else {
            b"no_dispatch_req"
        };
        let rc = unsafe {
            (self.verify_delta)(
                2,
                WzCoreSlice::from_bytes(mode_flag),
                WzCoreSlice::from_bytes(base_bytes),
                WzCoreSlice::from_bytes(emitted_obj_bytes),
                &mut out,
                &mut err,
            )
        };
        if rc != WZ_CORE_OK {
            let _ = unsafe { self.take_buf(out) };
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        let bytes = unsafe { self.take_buf(out) };
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid verify_live_patch JSON: {e}"))
    }

    pub fn check_object(&self, obj_bytes: &[u8]) -> Result<(), String> {
        let mut err = WzCoreBuf::empty();
        let rc = unsafe { (self.check_object)(WzCoreSlice::from_bytes(obj_bytes), &mut err) };
        if rc != WZ_CORE_OK {
            return Err(unsafe { self.take_err(err) });
        }
        let _ = unsafe { self.take_buf(err) };
        Ok(())
    }
}

/// Converts [`OptLevel`] to the canonical JSON string expected by `libwhizzler_core`.
pub const fn opt_level_str(opt: OptLevel) -> &'static str {
    match opt {
        OptLevel::None => "none",
        OptLevel::Less => "less",
        OptLevel::Default => "default",
        OptLevel::Aggressive => "aggressive",
        OptLevel::Size => "size",
        OptLevel::MinSize => "min_size",
    }
}

pub fn hex32(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

pub fn parse_hex32(s: &str) -> Option<[u8; 32]> {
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

// ---------------------------------------------------------------------------
// Compact binary wire format (`WZCM` v1) matching `wz-core::module`
// ---------------------------------------------------------------------------

const WZCM_MAGIC: [u8; 4] = *b"WZCM";
const WZCM_VERSION: u16 = 1;
const WZCM_VERSION_V2: u16 = 2;

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}
fn put_sorted_raw_ids(out: &mut Vec<u8>, mut ids: Vec<u32>) {
    ids.sort_unstable();
    put_u32(out, ids.len() as u32);
    for raw in ids {
        put_u32(out, raw);
    }
}

fn linkage_to_u8(l: Linkage) -> u8 {
    match l {
        Linkage::External => 0,
        Linkage::Internal => 1,
        Linkage::AvailableExternally => 2,
        Linkage::LinkOnceAny => 3,
        Linkage::LinkOnceOdr => 4,
        Linkage::WeakAny => 5,
        Linkage::WeakOdr => 6,
        Linkage::Private => 7,
        Linkage::Common => 8,
    }
}

fn u8_to_linkage(b: u8) -> Result<Linkage, String> {
    match b {
        0 => Ok(Linkage::External),
        1 => Ok(Linkage::Internal),
        2 => Ok(Linkage::AvailableExternally),
        3 => Ok(Linkage::LinkOnceAny),
        4 => Ok(Linkage::LinkOnceOdr),
        5 => Ok(Linkage::WeakAny),
        6 => Ok(Linkage::WeakOdr),
        7 => Ok(Linkage::Private),
        8 => Ok(Linkage::Common),
        _ => Err(format!("invalid WZCM linkage tag {b}")),
    }
}

fn visibility_to_u8(v: Visibility) -> u8 {
    match v {
        Visibility::Default => 0,
        Visibility::Hidden => 1,
        Visibility::Protected => 2,
    }
}

fn u8_to_visibility(b: u8) -> Result<Visibility, String> {
    match b {
        0 => Ok(Visibility::Default),
        1 => Ok(Visibility::Hidden),
        2 => Ok(Visibility::Protected),
        _ => Err(format!("invalid WZCM visibility tag {b}")),
    }
}

/// Optional `WZCM` v1 flags bit indicating a trailing Windows DLL storage table
/// (`dllimport_funcs`, `dllimport_data`, `dllexport_funcs`, `dllexport_data`).
const WZCM_FLAG_DLL_STORAGE: u16 = 1 << 3;

/// Encodes a [`WzModule`] into compact binary `WZCM` v1 bytes for `libwhizzler_core`.
pub fn encode_wz_module_wire(m: &WzModule) -> Result<Vec<u8>, String> {
    encode_wz_module_wire_with_opts(m, false, false, false)
}

pub fn encode_wz_module_wire_with_opts(
    m: &WzModule,
    unhashed_ir: bool,
    fast_bulk_ir: bool,
    compact_debug: bool,
) -> Result<Vec<u8>, String> {
    let is_deferred_lazy = m.ir.global_asm.is_empty()
        && m.target_machine
            .as_ref()
            .is_some_and(|tm| tm.lazy_rlib || tm.defer_local_codegen);
    encode_wz_module_parts_wire_with_dll(
        &m.name,
        &m.ir,
        &m.extern_data,
        &m.data_link_sections,
        &m.fn_link_sections,
        &m.fn_aligns,
        &m.data_aliases,
        &m.used_symbols,
        Some(&m.debug),
        m.pre_lto_only,
        is_deferred_lazy,
        (
            &m.dllimport_funcs,
            &m.dllimport_data,
            &m.dllexport_funcs,
            &m.dllexport_data,
        ),
        unhashed_ir,
        fast_bulk_ir,
        compact_debug,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_wz_module_parts_wire(
    name: &str,
    ir: &IrModule,
    extern_data: &FxHashSet<DataId>,
    data_link_sections: &FxHashMap<DataId, String>,
    fn_link_sections: &FxHashMap<FuncId, String>,
    fn_aligns: &FxHashMap<FuncId, u32>,
    data_aliases: &[(DataId, DataId, Linkage, Visibility)],
    used_symbols: &[String],
    debug: Option<&DebugUnitInfo>,
    pre_lto_only: bool,
    is_deferred_lazy: bool,
) -> Result<Vec<u8>, String> {
    let empty_funcs = FxHashSet::default();
    let empty_data = FxHashSet::default();
    encode_wz_module_parts_wire_with_dll(
        name,
        ir,
        extern_data,
        data_link_sections,
        fn_link_sections,
        fn_aligns,
        data_aliases,
        used_symbols,
        debug,
        pre_lto_only,
        is_deferred_lazy,
        (&empty_funcs, &empty_data, &empty_funcs, &empty_data),
        false,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_wz_module_parts_wire_with_dll(
    name: &str,
    ir: &IrModule,
    extern_data: &FxHashSet<DataId>,
    data_link_sections: &FxHashMap<DataId, String>,
    fn_link_sections: &FxHashMap<FuncId, String>,
    fn_aligns: &FxHashMap<FuncId, u32>,
    data_aliases: &[(DataId, DataId, Linkage, Visibility)],
    used_symbols: &[String],
    debug: Option<&DebugUnitInfo>,
    pre_lto_only: bool,
    is_deferred_lazy: bool,
    dll: (
        &FxHashSet<FuncId>,
        &FxHashSet<DataId>,
        &FxHashSet<FuncId>,
        &FxHashSet<DataId>,
    ),
    unhashed_ir: bool,
    fast_bulk_ir: bool,
    compact_debug: bool,
) -> Result<Vec<u8>, String> {
    let (dllimport_funcs, dllimport_data, dllexport_funcs, dllexport_data) = dll;
    let mut out = Vec::with_capacity(wire_capacity(ir, debug));
    out.extend_from_slice(&WZCM_MAGIC);
    put_u16(&mut out, WZCM_VERSION);
    let has_debug = debug.is_some_and(|d| {
        !d.is_empty() || !d.files.is_empty() || !d.scopes.is_empty() || !d.locs.is_empty()
    });
    let has_dll = !dllimport_funcs.is_empty()
        || !dllimport_data.is_empty()
        || !dllexport_funcs.is_empty()
        || !dllexport_data.is_empty();
    let mut flags = 0u16;
    if pre_lto_only {
        flags |= 1 << 0;
    }
    if is_deferred_lazy {
        flags |= 1 << 1;
    }
    if has_debug {
        flags |= 1 << 2;
    }
    if has_dll {
        flags |= WZCM_FLAG_DLL_STORAGE;
    }
    put_u16(&mut out, flags);
    put_str(&mut out, name);

    let len_pos = out.len();
    put_u32(&mut out, 0);
    let ir_start = out.len();
    if fast_bulk_ir {
        wz_ir::codec::encode_module_fast_inproc_into(ir, &mut out);
    } else if unhashed_ir {
        wz_ir::codec::encode_module_unhashed_into(ir, &mut out);
    } else {
        encode_module_into(ir, &mut out);
    }
    let ir_len = u32::try_from(out.len() - ir_start).map_err(|_| "WZIR exceeds 4 GiB")?;
    out[len_pos..len_pos + 4].copy_from_slice(&ir_len.to_le_bytes());

    put_u32(&mut out, extern_data.len() as u32);
    for &id in extern_data {
        put_u32(&mut out, id.raw());
    }
    put_u32(&mut out, data_link_sections.len() as u32);
    for (&id, sec) in data_link_sections {
        put_u32(&mut out, id.raw());
        put_str(&mut out, sec);
    }
    put_u32(&mut out, fn_link_sections.len() as u32);
    for (&id, sec) in fn_link_sections {
        put_u32(&mut out, id.raw());
        put_str(&mut out, sec);
    }
    put_u32(&mut out, fn_aligns.len() as u32);
    for (&id, &align) in fn_aligns {
        put_u32(&mut out, id.raw());
        put_u32(&mut out, align);
    }
    put_u32(&mut out, data_aliases.len() as u32);
    for &(alias, target, linkage, vis) in data_aliases {
        put_u32(&mut out, alias.raw());
        put_u32(&mut out, target.raw());
        put_u8(&mut out, linkage_to_u8(linkage));
        put_u8(&mut out, visibility_to_u8(vis));
    }
    put_u32(&mut out, used_symbols.len() as u32);
    for sym in used_symbols {
        put_str(&mut out, sym);
    }

    if let Some(dbg) = debug
        && has_debug
    {
        encode_debug_unit_info(dbg, &mut out, compact_debug);
    }
    if has_dll {
        put_sorted_raw_ids(
            &mut out,
            dllimport_funcs.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            dllimport_data.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            dllexport_funcs.iter().map(|id| id.raw()).collect(),
        );
        put_sorted_raw_ids(
            &mut out,
            dllexport_data.iter().map(|id| id.raw()).collect(),
        );
    }
    Ok(out)
}

const DFLAG_COMPACT_LOCS: u8 = 1 << 2;
const DFLAG_RLE_INST_LOCS_BY_FUNC: u8 = 1 << 3;
const DFLAG_OMIT_FLAT_INST_LOCS: u8 = 1 << 4;

fn wire_capacity(ir: &IrModule, debug: Option<&DebugUnitInfo>) -> usize {
    let data = ir.data_objects.iter().map(|d| d.bytes.len()).sum::<usize>();
    let code = ir.functions.iter().map(|f| 96 + 24 * f.insts.len()).sum::<usize>();
    let side = debug.map_or(0, |d| {
        24 * d.locs.len() + 12 * d.inst_locs.len()
            + d.inst_locs_by_func().iter().map(|v| 4 + v.len() * 4).sum::<usize>()
    });
    4096 + data + code + side
}

fn encode_debug_unit_info(dbg: &DebugUnitInfo, out: &mut Vec<u8>, compact: bool) {
    let mut dflags = 0u8;
    if dbg.line_tables_only {
        dflags |= 1 << 0;
    }
    if dbg.ir_anchors_invalidated {
        dflags |= 1 << 1;
    }
    let by_func = dbg.inst_locs_by_func();
    if compact && !by_func.is_empty() {
        dflags |= DFLAG_RLE_INST_LOCS_BY_FUNC | DFLAG_OMIT_FLAT_INST_LOCS;
    }
    if compact && dbg.line_tables_only && dbg.locs.iter().all(|l| {
        l.col == 0 && l.scope.0 == 0 && l.inlined_at.is_none() && l.discriminator == 0
    }) {
        dflags |= DFLAG_COMPACT_LOCS;
    }
    put_u8(out, dflags);

    put_u32(out, dbg.files.len() as u32);
    for f in &dbg.files {
        put_u32(out, f.id);
        put_str(out, &f.path);
    }
    put_u32(out, dbg.scopes.len() as u32);
    for s in &dbg.scopes {
        put_u32(out, s.id.0);
        put_u32(out, s.parent.map_or(u32::MAX, |p| p.0));
        put_u32(out, s.func.map_or(u32::MAX, |f| f.raw()));
        put_str(out, &s.name);
        put_u32(out, s.file_id);
        put_u32(out, s.line);
    }
    put_u32(out, dbg.locs.len() as u32);
    for l in &dbg.locs {
        put_u32(out, l.file_id);
        put_u32(out, l.line);
        if dflags & DFLAG_COMPACT_LOCS != 0 {
            continue;
        }
        put_u32(out, l.col);
        put_u32(out, l.scope.0);
        put_u32(out, l.inlined_at.map_or(u32::MAX, |i| i.0));
        put_u32(out, l.discriminator);
    }
    put_u32(out, dbg.vars.len() as u32);
    for v in &dbg.vars {
        put_u32(out, v.id.0);
        put_str(out, &v.name);
        put_str(out, &v.type_name);
        put_u64(out, v.type_size);
        put_u64(out, v.type_align);
        put_u32(out, v.scope.0);
        put_u8(out, u8::from(v.is_arg));
        put_u32(out, v.arg_index);
        put_u32(out, v.file_id);
        put_u32(out, v.line);
        put_u32(out, v.slot.map_or(u32::MAX, |s| s.raw()));
    }
    put_u32(out, dbg.vtable_debug_names.len() as u32);
    for name in &dbg.vtable_debug_names {
        put_str(out, name);
    }
    if dflags & DFLAG_OMIT_FLAT_INST_LOCS == 0 {
        put_u32(out, dbg.inst_locs.len() as u32);
        for il in &dbg.inst_locs {
            put_u32(out, il.func.raw());
            put_u32(out, il.inst.raw());
            put_u32(out, il.loc.0);
        }
    }
    put_u32(out, by_func.len() as u32);
    for row in by_func {
        if dflags & DFLAG_RLE_INST_LOCS_BY_FUNC == 0 {
            put_u32(out, row.len() as u32);
            for loc in row {
                put_u32(out, loc.0);
            }
        } else {
            let pos = out.len();
            put_u32(out, 0);
            for run in row.chunk_by(|a, b| a == b) {
                put_u32(out, run[0].0);
                put_u32(out, run.len() as u32);
            }
            let runs = ((out.len() - pos - 4) / 8) as u32;
            out[pos..pos + 4].copy_from_slice(&runs.to_le_bytes());
        }
    }
    put_u32(out, dbg.var_bindings.len() as u32);
    for b in &dbg.var_bindings {
        put_u32(out, b.var.0);
        put_u32(out, b.func.raw());
        put_u32(out, b.loc.0);
        put_u32(out, b.block.raw());
        put_u32(out, b.after_inst.map_or(u32::MAX, |i| i.raw()));
        match b.location {
            DebugVarLocation::Slot(s) => {
                put_u8(out, 0);
                put_u32(out, s.raw());
            }
            DebugVarLocation::Address(v) => {
                put_u8(out, 1);
                put_u32(out, v.raw());
            }
            DebugVarLocation::Value(v) => {
                put_u8(out, 2);
                put_u32(out, v.raw());
            }
            DebugVarLocation::Const(c) => {
                put_u8(out, 3);
                put_u32(out, c);
            }
            DebugVarLocation::Unavailable => {
                put_u8(out, 4);
                put_u32(out, 0);
            }
        }
        put_u8(out, u8::from(b.is_address));
        put_u64(out, b.direct_offset);
        put_u32(out, b.indirect_offsets.len() as u32);
        for &off in &b.indirect_offsets {
            put_u64(out, off);
        }
        match b.fragment {
            Some((s, e)) => {
                put_u8(out, 1);
                put_u64(out, s);
                put_u64(out, e);
            }
            None => put_u8(out, 0),
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn count(&mut self, width: usize) -> Result<usize, String> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / width {
            return Err("truncated WZCM table".to_owned());
        }
        Ok(n)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("WZCM offset overflow")?;
        let s = self.buf.get(self.pos..end).ok_or("truncated WZCM payload")?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        std::str::from_utf8(self.take(len)?)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in WZCM: {e}"))
    }
}

/// Decodes a `WZCM` v1 payload returned by `libwhizzler_core` into a [`WzModule`].
pub fn decode_wz_module_wire(bytes: &[u8]) -> Result<WzModule, String> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != WZCM_MAGIC {
        return Err("invalid WZCM magic".to_owned());
    }
    let ver = r.u16()?;
    if ver != WZCM_VERSION && ver != WZCM_VERSION_V2 {
        return Err(format!("unsupported WZCM version {ver}"));
    }
    let flags = r.u16()?;
    let name = r.string()?;
    let ir_len = r.u32()? as usize;
    let ir = decode_module(r.take(ir_len)?).map_err(|e| format!("WZIR decode failed: {e}"))?;

    let mut m = WzModule::from_ir(name, ir);
    m.pre_lto_only = (flags & (1 << 0)) != 0;

    let n_ext = r.u32()? as usize;
    for _ in 0..n_ext {
        m.extern_data.insert(DataId::new(r.u32()?));
    }
    let n_dsec = r.u32()? as usize;
    for _ in 0..n_dsec {
        let id = DataId::new(r.u32()?);
        m.data_link_sections.insert(id, r.string()?);
    }
    let n_fsec = r.u32()? as usize;
    for _ in 0..n_fsec {
        let id = FuncId::new(r.u32()?);
        m.fn_link_sections.insert(id, r.string()?);
    }
    let n_align = r.u32()? as usize;
    for _ in 0..n_align {
        let id = FuncId::new(r.u32()?);
        m.fn_aligns.insert(id, r.u32()?);
    }
    let n_alias = r.u32()? as usize;
    for _ in 0..n_alias {
        let a = DataId::new(r.u32()?);
        let t = DataId::new(r.u32()?);
        let l = u8_to_linkage(r.u8()?)?;
        let v = u8_to_visibility(r.u8()?)?;
        m.data_aliases.push((a, t, l, v));
    }
    let n_used = r.u32()? as usize;
    for _ in 0..n_used {
        m.used_symbols.push(r.string()?);
    }
    if (flags & (1 << 2)) != 0 {
        m.debug = decode_debug_unit_info(&mut r, ir_len)?;
    }
    if (flags & WZCM_FLAG_DLL_STORAGE) != 0 || (ver >= WZCM_VERSION_V2 && r.pos < r.buf.len()) {
        let n_imp_f = r.u32()? as usize;
        for _ in 0..n_imp_f {
            m.dllimport_funcs.insert(FuncId::new(r.u32()?));
        }
        let n_imp_d = r.u32()? as usize;
        for _ in 0..n_imp_d {
            m.dllimport_data.insert(DataId::new(r.u32()?));
        }
        let n_exp_f = r.u32()? as usize;
        for _ in 0..n_exp_f {
            m.dllexport_funcs.insert(FuncId::new(r.u32()?));
        }
        let n_exp_d = r.u32()? as usize;
        for _ in 0..n_exp_d {
            m.dllexport_data.insert(DataId::new(r.u32()?));
        }
    }
    Ok(m)
}

fn decode_debug_unit_info(r: &mut Reader<'_>, ir_len: usize) -> Result<DebugUnitInfo, String> {
    let mut dbg = DebugUnitInfo::default();
    let dflags = r.u8()?;
    dbg.line_tables_only = (dflags & (1 << 0)) != 0;
    dbg.ir_anchors_invalidated = (dflags & (1 << 1)) != 0;

    let n_files = r.count(8)?;
    dbg.files.reserve_exact(n_files);
    for _ in 0..n_files {
        dbg.files.push(DebugFileRecord {
            id: r.u32()?,
            path: r.string()?,
        });
    }
    let n_scopes = r.count(24)?;
    dbg.scopes.reserve_exact(n_scopes);
    for _ in 0..n_scopes {
        let id = WzDebugScope(r.u32()?);
        let parent_raw = r.u32()?;
        let func_raw = r.u32()?;
        dbg.scopes.push(DebugScopeRecord {
            id,
            parent: (parent_raw != u32::MAX).then_some(WzDebugScope(parent_raw)),
            func: (func_raw != u32::MAX).then_some(FuncId::new(func_raw)),
            name: r.string()?,
            file_id: r.u32()?,
            line: r.u32()?,
        });
    }
    let n_locs = r.count(8)?;
    dbg.locs.reserve_exact(n_locs);
    for _ in 0..n_locs {
        let file_id = r.u32()?;
        let line = r.u32()?;
        let (col, scope, inl_raw, discriminator) = if dflags & DFLAG_COMPACT_LOCS != 0 {
            (0, WzDebugScope(0), u32::MAX, 0)
        } else {
            (r.u32()?, WzDebugScope(r.u32()?), r.u32()?, r.u32()?)
        };
        dbg.locs.push(DebugSourceLoc {
            file_id,
            line,
            col,
            scope,
            inlined_at: (inl_raw != u32::MAX).then_some(WzDebugLoc(inl_raw)),
            discriminator,
        });
    }
    let n_vars = r.count(49)?;
    dbg.vars.reserve_exact(n_vars);
    for _ in 0..n_vars {
        let id = WzDebugVar(r.u32()?);
        let name = r.string()?;
        let type_name = r.string()?;
        let type_size = r.u64()?;
        let type_align = r.u64()?;
        let scope = WzDebugScope(r.u32()?);
        let is_arg = r.u8()? != 0;
        let arg_index = r.u32()?;
        let file_id = r.u32()?;
        let line = r.u32()?;
        let slot_raw = r.u32()?;
        dbg.vars.push(DebugVarRecord {
            id,
            name,
            type_name,
            type_size,
            type_align,
            scope,
            is_arg,
            arg_index,
            file_id,
            line,
            slot: (slot_raw != u32::MAX).then_some(SlotId::new(slot_raw)),
        });
    }
    let n_vt = r.count(4)?;
    dbg.vtable_debug_names.reserve_exact(n_vt);
    for _ in 0..n_vt {
        dbg.vtable_debug_names.push(r.string()?);
    }
    let n_il = if dflags & DFLAG_OMIT_FLAT_INST_LOCS == 0 { r.count(12)? } else { 0 };
    dbg.inst_locs.reserve_exact(n_il);
    for _ in 0..n_il {
        dbg.inst_locs.push(DebugInstLoc {
            func: FuncId::new(r.u32()?),
            inst: InstId::new(r.u32()?),
            loc: WzDebugLoc(r.u32()?),
        });
    }
    let n_ilbf = r.count(4)?;
    let rle = dflags & DFLAG_RLE_INST_LOCS_BY_FUNC != 0;
    // Each indexed instruction has a WZIR record. Bound expansion across all rows.
    let mut budget = ir_len;
    let mut rows = Vec::with_capacity(n_ilbf);
    for _ in 0..n_ilbf {
        let n = r.count(if rle { 8 } else { 4 })?;
        let mut row = Vec::with_capacity(n);
        for _ in 0..n {
            let loc = WzDebugLoc(r.u32()?);
            if rle {
                let len = r.u32()? as usize;
                if len == 0 || len > budget {
                    return Err("invalid WZCM location run".to_owned());
                }
                budget -= len;
                row.resize(row.len() + len, loc);
            } else {
                row.push(loc);
            }
        }
        rows.push(row);
    }
    dbg.set_inst_locs_by_func(rows);
    let n_vb = r.count(39)?;
    dbg.var_bindings.reserve_exact(n_vb);
    for _ in 0..n_vb {
        let var = WzDebugVar(r.u32()?);
        let func = FuncId::new(r.u32()?);
        let loc = WzDebugLoc(r.u32()?);
        let block = BlockId::new(r.u32()?);
        let after_raw = r.u32()?;
        let tag = r.u8()?;
        let val = r.u32()?;
        let location = match tag {
            0 => DebugVarLocation::Slot(SlotId::new(val)),
            1 => DebugVarLocation::Address(ValueId::new(val)),
            2 => DebugVarLocation::Value(ValueId::new(val)),
            3 => DebugVarLocation::Const(val),
            4 => DebugVarLocation::Unavailable,
            _ => return Err(format!("invalid DebugVarLocation tag {tag}")),
        };
        let is_address = r.u8()? != 0;
        let direct_offset = r.u64()?;
        let n_ind = r.count(8)?;
        let mut indirect_offsets = Vec::with_capacity(n_ind);
        for _ in 0..n_ind {
            indirect_offsets.push(r.u64()?);
        }
        let has_frag = r.u8()? != 0;
        let fragment = if has_frag {
            Some((r.u64()?, r.u64()?))
        } else {
            None
        };
        dbg.var_bindings.push(DebugVarBinding {
            var,
            func,
            loc,
            block,
            after_inst: (after_raw != u32::MAX).then_some(InstId::new(after_raw)),
            location,
            is_address,
            direct_offset,
            indirect_offsets,
            fragment,
        });
    }
    Ok(dbg)
}

#[cfg(test)]
mod tests {
    use super::candidate_core_paths_with;
    use std::path::{Path, PathBuf};

    #[test]
    fn compact_debug_roundtrip_and_legacy_layout() {
        use super::*;

        let mut dbg = DebugUnitInfo::new_line_tables_only();
        dbg.locs.push(DebugSourceLoc {
            file_id: 2,
            line: 7,
            col: 0,
            scope: WzDebugScope(0),
            inlined_at: None,
            discriminator: 0,
        });
        for i in [0, 1, 3] {
            dbg.record_inst_loc(FuncId::new(0), InstId::new(i), WzDebugLoc(1));
        }
        let mut compact = Vec::new();
        let mut legacy = Vec::new();
        encode_debug_unit_info(&dbg, &mut compact, true);
        encode_debug_unit_info(&dbg, &mut legacy, false);
        assert_eq!(legacy[0], 1);
        assert_eq!(compact[0], 0b11101);
        let old = decode_debug_unit_info(&mut Reader::new(&legacy), 128).unwrap();
        let new = decode_debug_unit_info(&mut Reader::new(&compact), 128).unwrap();
        assert_eq!(old.inst_locs, dbg.inst_locs);
        assert!(new.inst_locs.is_empty());
        assert_eq!(new.locs, old.locs);
        assert_eq!(new.inst_locs_by_func(), dbg.inst_locs_by_func());
        assert_eq!(old.inst_locs_by_func(), dbg.inst_locs_by_func());
        assert!(compact.len() < legacy.len());
    }

    #[test]
    fn candidate_core_paths_discovers_userprofile_and_deduplicates() {
        let leaf = "whizzler_core.dll";
        let up = Path::new("C:\\Users\\alice");

        // Windows cmd/PowerShell/MSBuild: `HOME` unset, `USERPROFILE` set.
        let paths = candidate_core_paths_with(None, None, None, None, None, Some(up), leaf);
        assert_eq!(
            paths,
            vec![up.join(".whizzler").join("backend").join(leaf)]
        );

        // Both `HOME` and `USERPROFILE` set to distinct directories: probe both in order.
        let home = Path::new("/home/alice");
        let both = candidate_core_paths_with(None, None, None, None, Some(home), Some(up), leaf);
        assert_eq!(
            both,
            vec![
                home.join(".whizzler").join("backend").join(leaf),
                up.join(".whizzler").join("backend").join(leaf),
            ]
        );

        // Identical `HOME` and `USERPROFILE`: deduplicated.
        let dedup = candidate_core_paths_with(None, None, None, None, Some(up), Some(up), leaf);
        assert_eq!(dedup, vec![up.join(".whizzler").join("backend").join(leaf)]);

        // Empty `HOME` is ignored rather than probing a relative `.whizzler/backend/...` path.
        let empty_home = PathBuf::new();
        let skip_empty =
            candidate_core_paths_with(None, None, None, None, Some(&empty_home), Some(up), leaf);
        assert_eq!(
            skip_empty,
            vec![up.join(".whizzler").join("backend").join(leaf)]
        );

        // Explicit `WHIZZLER_HOME` isolates discovery and does not leak `$HOME/.whizzler`.
        let custom_home = Path::new("/tmp/custom-wz-home");
        let isolated = candidate_core_paths_with(
            None,
            None,
            None,
            Some(custom_home),
            Some(home),
            Some(up),
            leaf,
        );
        assert_eq!(
            isolated,
            vec![custom_home.join("backend").join(leaf)]
        );
    }
}
