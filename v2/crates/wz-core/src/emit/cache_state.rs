//! Process-wide `WFC6` mono/object caches, compiler build identity, and cache-key hashing.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::{Arc, OnceLock, RwLock};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{FuncId, Module as IrModule, encode_module, print_module};
use wz_obj::DebugFormat;
use wz_opt::passes::mono_cache::{self, ConcreteSymbolKind, WFC6_NS_MONO_BODY};
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
use wz_runtime::pgo::WzPgoProfile;
use wz_target::{OptLevel, TargetSpec};

use crate::module::{CoreDebugUnitInfo as DebugUnitInfo, CoreModule as WzModule};
use super::{
    CodegenEmitter, EmitOptions, ModuleOptimizer, NoMachineBackendEmitter, WzOptOptimizer,
};

/// Session codegen settings forwarded from the thin `wz-mir` adapter into `wz-core`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionCodegenSettings {
    pub rustc_version: String,
    pub target_triple: String,
    pub target_cpu: String,
    pub target_features: String,
    pub reloc_model: String,
    pub code_model: String,
    pub debuginfo: String,
    pub panic_strategy: String,
    pub pgo_mode_tag: u8,
    pub pgo_profile_digest: Option<[u8; 32]>,
}

pub(crate) struct GlobalPipeline {
    optimizer: Arc<dyn ModuleOptimizer>,
    emitter: Arc<dyn CodegenEmitter>,
}

pub(crate) fn global_pipeline() -> &'static RwLock<GlobalPipeline> {
    static PIPELINE: OnceLock<RwLock<GlobalPipeline>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        RwLock::new(GlobalPipeline {
            optimizer: Arc::new(WzOptOptimizer::default()),
            emitter: Arc::new(NoMachineBackendEmitter),
        })
    })
}

/// Replaces the process-wide optimizer and machine-code emitter picked up by
/// subsequently constructed [`WzCodegenBackend::new`] instances (used when
/// `wz-opt`, `wz-arm64`, or `wz-x86_64` attach). The default emitter is
/// [`NoMachineBackendEmitter`].
pub fn register_pipeline(optimizer: Arc<dyn ModuleOptimizer>, emitter: Arc<dyn CodegenEmitter>) {
    if let Ok(mut guard) = global_pipeline().write() {
        guard.optimizer = optimizer;
        guard.emitter = emitter;
    }
}

/// Returns the currently registered process-wide `(optimizer, emitter)` pair (the
/// defaults are [`NoopOptimizer`] and [`NoMachineBackendEmitter`]), so callers that
/// temporarily swap it with [`register_pipeline`] can restore exactly what was there.
pub fn registered_pipeline() -> (Arc<dyn ModuleOptimizer>, Arc<dyn CodegenEmitter>) {
    let guard = global_pipeline()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    (Arc::clone(&guard.optimizer), Arc::clone(&guard.emitter))
}

#[cfg(any(unix, windows))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LatestPointerStamp {
    dev: u64,
    ino: u64,
    len: u64,
    #[cfg(unix)]
    modified: Option<std::time::SystemTime>,
    #[cfg(windows)]
    last_write_time: u64,
}

#[cfg(unix)]
pub(crate) fn read_latest_stamp(dir: &std::path::Path) -> Option<LatestPointerStamp> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(dir.join("latest")).ok()?;
    Some(LatestPointerStamp {
        dev: meta.dev(),
        ino: meta.ino(),
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

#[cfg(windows)]
pub(crate) fn read_latest_stamp(dir: &std::path::Path) -> Option<LatestPointerStamp> {
    use std::ffi::c_void;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;

    const FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let path = dir.join("latest");
    let file = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_ALL)
        .open(&path)
        .ok()?;
    let mut info = ByHandleFileInformation::default();
    // SAFETY: `file.as_raw_handle()` is a live Win32 file handle and `info` is a valid out-pointer.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok != 0 {
        let len = (u64::from(info.file_size_high) << 32) | u64::from(info.file_size_low);
        let ino = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
        let last_write_time =
            (u64::from(info.last_write_time.high) << 32) | u64::from(info.last_write_time.low);
        return Some(LatestPointerStamp {
            dev: u64::from(info.volume_serial_number),
            ino,
            len,
            last_write_time,
        });
    }
    let meta = file.metadata().ok()?;
    Some(LatestPointerStamp {
        dev: 0,
        ino: 0,
        len: meta.len(),
        last_write_time: meta.last_write_time(),
    })
}

#[derive(Default)]
pub(crate) struct GlobalCacheState {
    cache: Option<Arc<ContentCache>>,
    dir: Option<PathBuf>,
    ram_bytes: usize,
    #[cfg(any(unix, windows))]
    latest_stamp: Option<Option<LatestPointerStamp>>,
}

pub(crate) fn global_content_cache() -> &'static RwLock<GlobalCacheState> {
    static CACHE: OnceLock<RwLock<GlobalCacheState>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let dir = parse_cache_dir_from_env();
        #[cfg(any(unix, windows))]
        let latest_stamp = dir.as_deref().map(read_latest_stamp);
        let initial = dir.as_deref().and_then(|d| {
            open_mono_cache_at(d, DEFAULT_RAM_LRU_BYTES).map(Arc::new)
        });
        RwLock::new(GlobalCacheState {
            cache: initial,
            dir,
            ram_bytes: DEFAULT_RAM_LRU_BYTES,
            #[cfg(any(unix, windows))]
            latest_stamp,
        })
    })
}

pub(crate) fn global_object_cache() -> &'static RwLock<Option<Arc<ContentCache>>> {
    static OBJ_CACHE: OnceLock<RwLock<Option<Arc<ContentCache>>>> = OnceLock::new();
    OBJ_CACHE.get_or_init(|| RwLock::new(None))
}

pub(crate) fn parse_cache_dir_from_env() -> Option<PathBuf> {
    let raw = std::env::var("WHIZZLER_CACHE_DIR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(raw))
}

pub(crate) fn open_mono_cache_at(path: &std::path::Path, ram_bytes: usize) -> Option<ContentCache> {
    if path.is_file() {
        ContentCache::open(wz_runtime::content_cache::ContentCacheConfig {
            snapshot_path: Some(path.to_path_buf()),
            ram_lru_bytes: ram_bytes,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
        })
        .ok()
    } else {
        ContentCache::open_dir(path, ram_bytes, MAX_SNAPSHOT_BYTES).ok()
    }
}

/// Ensures the process-wide `WFC6_NS_MONO_BODY` cache matches `cache_dir` without wiping an
/// already-open cache for the same directory (reloading any newer sibling snapshot instead).
pub fn sync_content_cache_dir(cache_dir: Option<&std::path::Path>) {
    let Some(dir) = cache_dir else {
        return;
    };
    #[cfg(any(unix, windows))]
    let mut pending_stamp: Option<Option<LatestPointerStamp>> = None;
    let reload_existing = {
        let guard = global_content_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.dir.as_deref() == Some(dir)
            && let Some(ref c) = guard.cache
        {
            if c.store_dir().is_none() {
                return;
            }
            #[cfg(any(unix, windows))]
            {
                let stamp = read_latest_stamp(dir);
                if guard.latest_stamp == Some(stamp) {
                    return;
                }
                pending_stamp = Some(stamp);
            }
            Some(Arc::clone(c))
        } else {
            None
        }
    };
    if let Some(c) = reload_existing {
        c.reload();
        #[cfg(any(unix, windows))]
        if let Some(stamp) = pending_stamp
            && let Ok(mut guard) = global_content_cache().write()
            && guard.dir.as_deref() == Some(dir)
        {
            guard.latest_stamp = Some(stamp);
        }
        return;
    }
    let ram_bytes = {
        let guard = global_content_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.ram_bytes > 0 {
            guard.ram_bytes
        } else {
            DEFAULT_RAM_LRU_BYTES
        }
    };
    #[cfg(any(unix, windows))]
    let stamp = read_latest_stamp(dir);
    let opened = open_mono_cache_at(dir, ram_bytes).map(Arc::new);
    if let Ok(mut guard) = global_content_cache().write()
        && (guard.dir.as_deref() != Some(dir) || guard.cache.is_none())
    {
        guard.dir = Some(dir.to_path_buf());
        guard.ram_bytes = ram_bytes;
        guard.cache = opened;
        #[cfg(any(unix, windows))]
        {
            guard.latest_stamp = Some(stamp);
        }
    }
}

/// Returns the process-wide `ContentCache` only if it is already open (never lazily
/// opens `WHIZZLER_CACHE_DIR` from disk).
pub(crate) fn opened_content_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    global_content_cache()
        .read()
        .ok()
        .and_then(|g| g.cache.as_ref().map(Arc::clone))
}

pub(crate) fn active_content_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    let current = global_content_cache()
        .read()
        .ok()
        .and_then(|g| g.cache.as_ref().map(Arc::clone));
    if current.is_some() {
        return current;
    }
    if let Some(dir) = parse_cache_dir_from_env() {
        sync_content_cache_dir(Some(&dir));
        return global_content_cache()
            .read()
            .ok()
            .and_then(|g| g.cache.as_ref().map(Arc::clone));
    }
    None
}

pub(crate) fn active_object_cache() -> Option<Arc<ContentCache>> {
    if std::env::var("WHIZZLER_DISABLE_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return None;
    }
    global_object_cache()
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(Arc::clone))
}

/// Set by `whizzlerd-v2` on startup so resident workers batch disk `WFC6` snapshot
/// publishes instead of rewriting the cumulative snapshot after every single small crate.
pub(crate) static DAEMON_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Marks whether this process is a long-lived `whizzlerd-v2` worker daemon.
pub fn set_daemon_mode(on: bool) {
    DAEMON_MODE.store(on, AtomicOrdering::Relaxed);
}

/// Publishes staged `WFC6_NS_MONO_BODY` entries to the configured directory/file store when
/// new entries have been written since the last publish. Resident daemon workers keep entries
/// hot in RAM and batch disk publishes (every 16384 new entries, or immediately if `latest` does
/// not exist yet) to avoid O(K²) lock-contended snapshot rewrites on large multi-crate builds.
pub fn publish_mono_cache() {
    super::mono_hook::log_mono_sizes();
    let Some(cache) = opened_content_cache() else { return };
    let dirty = cache.dirty_puts();
    if dirty == 0 { return }
    if cache.is_dir_backed() && cache.has_latest_pointer() {
        if DAEMON_MODE.load(AtomicOrdering::Relaxed) {
            if dirty < 16384 { return }
            let _ = cache.publish_namespace(WFC6_NS_MONO_BODY);
        } else if cache.active_snapshot_bytes() < 16 * 1024 * 1024 || dirty >= 512 {
            let _ = cache.try_publish_namespace(WFC6_NS_MONO_BODY);
        }
        return;
    }
    if cache.is_dir_backed() {
        // Another cold publisher can seed latest. Keep our dirty entries for a later flush.
        let _ = cache.try_publish_namespace(WFC6_NS_MONO_BODY);
    } else if cache.snapshot_path().is_some() {
        let _ = cache.publish_namespace(WFC6_NS_MONO_BODY);
    }
}

/// Unconditionally flushes any dirty staged `WFC6_NS_MONO_BODY` entries to disk (called on
/// `whizzlerd-v2` graceful shutdown).
pub fn publish_mono_cache_force() {
    let Some(cache) = opened_content_cache() else {
        return;
    };
    if cache.dirty_puts() == 0 {
        return;
    }
    if cache.is_dir_backed() || cache.snapshot_path().is_some() {
        let _ = cache.publish_namespace(WFC6_NS_MONO_BODY);
    }
}

/// Enables or resizes the in-RAM `WFC6` cache tier without wiping an existing process-wide
/// RAM+disk `ContentCache` (exported for `whizzlerd-v2`).
pub fn enable_ram_body_cache(max_bytes: usize) {
    let budget = if max_bytes == 0 {
        DEFAULT_RAM_LRU_BYTES
    } else {
        max_bytes
    };
    if let Ok(mut guard) = global_content_cache().write() {
        guard.ram_bytes = budget;
        if let Some(ref c) = guard.cache {
            c.set_ram_max_bytes(budget);
        } else if let Some(dir) = parse_cache_dir_from_env() {
            #[cfg(any(unix, windows))]
            {
                guard.latest_stamp = Some(read_latest_stamp(&dir));
            }
            guard.cache = open_mono_cache_at(&dir, budget).map(Arc::new);
            guard.dir = Some(dir);
        } else {
            guard.cache = Some(Arc::new(ContentCache::in_memory(budget)));
        }
    }
    if let Ok(mut obj_guard) = global_object_cache().write() {
        if let Some(ref c) = *obj_guard {
            c.set_ram_max_bytes(budget);
        } else {
            *obj_guard = Some(Arc::new(ContentCache::in_memory(budget)));
        }
    }
}

/// Resets process-wide daemon caches between isolated daemon sessions while preserving any
/// disk-backed `WFC6` generation store and reloading sibling updates (exported for `whizzlerd-v2`).
pub fn reset_daemon_state_core() {
    clear_pgo_profile_cache();
    if let Ok(obj_guard) = global_object_cache().read()
        && let Some(ref c) = *obj_guard
    {
        c.clear_ram();
    }
    let disk_cache = {
        #[cfg_attr(not(any(unix, windows)), allow(unused_mut))]
        let mut guard = global_content_cache()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.dir.is_some() {
            #[cfg(any(unix, windows))]
            {
                guard.latest_stamp = None;
            }
            guard.cache.as_ref().map(Arc::clone)
        } else {
            if let Some(ref c) = guard.cache {
                c.clear_ram();
            }
            None
        }
    };
    if let Some(c) = disk_cache {
        c.reload();
    }
}

pub(crate) fn maybe_dump_ir_module(module_name: &str, ir: &IrModule) {
    let Ok(dir_str) = std::env::var("WZ_MIR_DUMP_IR_DIR") else {
        return;
    };
    if dir_str.is_empty() {
        return;
    }
    let dir = PathBuf::from(dir_str);
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let safe_name: String = module_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let bin_bytes = encode_module(ir);
    let _ = fs::write(dir.join(format!("{safe_name}.wzir.bin")), bin_bytes);
    let text = print_module(ir);
    let _ = fs::write(dir.join(format!("{safe_name}.wzir")), text);
}


#[cfg(unix)]
pub(crate) fn backend_image_path() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: `Dl_info` is a plain C struct for which all-zero is a valid value.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let addr = backend_image_path as fn() -> Option<PathBuf> as *const libc::c_void;
    // SAFETY: `dladdr` only reads loader tables and writes into `info`.
    let rc = unsafe { libc::dladdr(addr, &mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: on success `dli_fname` is a NUL-terminated path owned by the loader.
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(name.to_bytes())))
}

#[cfg(windows)]
pub(crate) fn backend_image_path() -> Option<PathBuf> {
    use std::ffi::{OsString, c_void};
    use std::os::windows::ffi::OsStringExt;

    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const MAX_WIN_PATH_U16: usize = 65_536;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const c_void,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameW(
            h_module: *mut c_void,
            lp_filename: *mut u16,
            n_size: u32,
        ) -> u32;
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    let addr = backend_image_path as fn() -> Option<PathBuf> as *const c_void;
    // SAFETY: `addr` points inside this currently loaded image; `UNCHANGED_REFCOUNT`
    // avoids taking a reference that would require `FreeLibrary`; `module` is a valid out-pointer.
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

    let mut cap: usize = 260;
    loop {
        let mut buf = vec![0u16; cap];
        let n_size = u32::try_from(buf.len()).ok()?;
        // SAFETY: `module` is a valid HMODULE for this image and `buf` holds `n_size` UTF-16 units.
        let written = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), n_size) } as usize;
        if written == 0 {
            return None;
        }
        if written < buf.len() {
            return Some(PathBuf::from(OsString::from_wide(&buf[..written])));
        }
        if cap >= MAX_WIN_PATH_U16 {
            return None;
        }
        cap = cap.saturating_mul(2).min(MAX_WIN_PATH_U16);
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn backend_image_path() -> Option<PathBuf> {
    None
}

pub(crate) fn plugin_image_override_slot() -> &'static RwLock<Option<PathBuf>> {
    static SLOT: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

/// Overrides the backend image path hashed into [`compiler_build_id`] (used by
/// `whizzlerd-v2` so pooled daemon workers hash the exact same plugin dylib as direct
/// `rustc -Zcodegen-backend=<plugin>` invocations).
pub fn set_canonical_backend_image(path: PathBuf) {
    if path.is_file()
        && let Ok(mut slot) = plugin_image_override_slot().write()
    {
        *slot = Some(path);
    }
}

pub(crate) fn companion_plugin_dylib_name() -> &'static str {
    if cfg!(windows) {
        "rustc_codegen_whizzler_v2.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else {
        "librustc_codegen_whizzler_v2.so"
    }
}

pub(crate) fn resolve_canonical_backend_image() -> Option<PathBuf> {
    if let Some(overridden) = plugin_image_override_slot()
        .read()
        .ok()
        .and_then(|g| g.clone())
        && overridden.is_file()
    {
        return Some(overridden);
    }
    let self_path = backend_image_path()?;
    let is_daemon = self_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem.starts_with("whizzlerd"));
    if is_daemon && let Some(dir) = self_path.parent() {
        let leaf = companion_plugin_dylib_name();
        let sibling = dir.join(leaf);
        if sibling.is_file() {
            return Some(sibling);
        }
        if let Some(parent) = dir.parent() {
            let backend = parent.join("backend").join(leaf);
            if backend.is_file() {
                return Some(backend);
            }
        }
    }
    Some(self_path)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct PgoFileStamp {
    len: u64,
    mtime_ns: u128,
}

type PgoProfileCacheMap = FxHashMap<PathBuf, (PgoFileStamp, Arc<WzPgoProfile>)>;

fn global_pgo_profile_cache() -> &'static RwLock<PgoProfileCacheMap> {
    static CACHE: OnceLock<RwLock<PgoProfileCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(FxHashMap::default()))
}

/// Evicts all cached decoded `.wzpgo` profiles (invoked by `reset_daemon_state_core`).
pub fn clear_pgo_profile_cache() {
    if let Ok(mut w) = global_pgo_profile_cache().write() {
        w.clear();
    }
}

/// Process-wide cache of decoded `.wzpgo` profiles keyed by canonical path and
/// `(file_len, mtime_ns)` so repeated CGUs skip re-decoding unchanged profiles while
/// in-place overwrites in resident `whizzlerd-v2` workers always reload fresh bytes.
pub fn load_pgo_profile_cached(path: &Path) -> Result<Arc<WzPgoProfile>, String> {
    let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = fs::metadata(&key)
        .map_err(|e| format!("failed to stat PGO profile `{}`: {e}", key.display()))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let stamp = PgoFileStamp {
        len: meta.len(),
        mtime_ns,
    };
    let map = global_pgo_profile_cache();
    if let Ok(r) = map.read()
        && let Some((cached_stamp, prof)) = r.get(&key)
        && *cached_stamp == stamp
    {
        return Ok(Arc::clone(prof));
    }
    let raw = fs::read(&key)
        .map_err(|e| format!("failed to read PGO profile `{}`: {e}", key.display()))?;
    let prof = Arc::new(
        WzPgoProfile::decode_multi(&raw)
            .map_err(|e| format!("invalid .wzpgo profile `{}`: {e}", key.display()))?,
    );
    if let Ok(mut w) = map.write() {
        w.insert(key, (stamp, Arc::clone(&prof)));
    }
    Ok(prof)
}

fn file_blake3_cached(path: &Path) -> Option<[u8; 32]> {
    static DIGESTS: OnceLock<RwLock<FxHashMap<PathBuf, [u8; 32]>>> = OnceLock::new();
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let cache = DIGESTS.get_or_init(|| RwLock::new(FxHashMap::default()));
    if let Ok(read) = cache.read()
        && let Some(&digest) = read.get(&canon)
    {
        return Some(digest);
    }
    let file = fs::File::open(&canon).ok()?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(file).ok()?;
    let digest = *hasher.finalize().as_bytes();
    if let Ok(mut write) = cache.write() {
        write.insert(canon, digest);
    }
    Some(digest)
}

/// BLAKE3 of the loaded `libwhizzler_core` shared-library image itself, cached once per
/// process so in-place upgrades of `libwhizzler_core` under the same ABI version always
/// invalidate `WFC6` mono/object caches and incremental mode tags.
pub fn self_core_image_digest() -> Option<[u8; 32]> {
    static SELF_CORE_DIGEST: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    *SELF_CORE_DIGEST.get_or_init(|| {
        let self_path = backend_image_path()?;
        file_blake3_cached(&self_path)
    })
}

fn parse_adapter_env_digest() -> Option<[u8; 32]> {
    let hex = std::env::var("__WHIZZLER_BACKEND_BLAKE3").ok()?;
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut digest = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = match bytes[2 * i] {
            b'0'..=b'9' => bytes[2 * i] - b'0',
            b => b - b'a' + 10,
        };
        let lo = match bytes[2 * i + 1] {
            b'0'..=b'9' => bytes[2 * i + 1] - b'0',
            b => b - b'a' + 10,
        };
        digest[i] = (hi << 4) | lo;
    }
    Some(digest)
}

/// Combines the thin Rust ABI adapter digest and the shared `libwhizzler_core` digest via a
/// domain-separated BLAKE3 hash so changing either image invalidates every downstream cache key.
pub fn combine_adapter_and_core_digests(
    adapter_digest: [u8; 32],
    core_digest: [u8; 32],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-backend-image-pair-v1");
    hash_field(&mut h, &adapter_digest);
    hash_field(&mut h, &core_digest);
    *h.finalize().as_bytes()
}

/// BLAKE3 combining the canonical adapter plugin image digest and `libwhizzler_core`'s own
/// image digest, so pooled `whizzlerd-v2` workers and direct `rustc` invocations agree on the
/// exact same digest AND upgrading either `libwhizzler_core` or the adapter invalidates caches.
pub fn backend_image_digest() -> Option<[u8; 32]> {
    let core_digest = self_core_image_digest()?;
    let adapter_digest = if let Some(env_digest) = parse_adapter_env_digest() {
        env_digest
    } else if let Some(path) = resolve_canonical_backend_image() {
        file_blake3_cached(&path)?
    } else {
        core_digest
    };
    Some(combine_adapter_and_core_digests(adapter_digest, core_digest))
}

/// Compiler build id for cache keys given explicit adapter and core digests.
pub fn compiler_build_id_for_digests(
    rustc_version: &str,
    adapter_digest: [u8; 32],
    core_digest: [u8; 32],
) -> [u8; 32] {
    let image = combine_adapter_and_core_digests(adapter_digest, core_digest);
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-mir-build-id-v1");
    hash_field(&mut h, rustc_version.as_bytes());
    hash_field(&mut h, env!("CARGO_PKG_VERSION").as_bytes());
    hash_field(&mut h, &image);
    *h.finalize().as_bytes()
}

/// Compiler build id for cache keys: BLAKE3 over the rustc version string (which
/// embeds the rustc commit), the `wz-core` package version, and the combined content
/// digests of both the adapter plugin and `libwhizzler_core`. `None` (=> caching
/// disabled, fail-closed) when either image cannot be identified.
pub fn compiler_build_id(rustc_version: &str) -> Option<[u8; 32]> {
    let image = backend_image_digest()?;
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-mir-build-id-v1");
    hash_field(&mut h, rustc_version.as_bytes());
    hash_field(&mut h, env!("CARGO_PKG_VERSION").as_bytes());
    hash_field(&mut h, &image);
    Some(*h.finalize().as_bytes())
}

pub(crate) fn hash_field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Distinguishes emitted object file variants so `WFC6_NS_OBJECT` never serves
/// a native-only object when a `.wzir`-bearing or lazy stub object is requested.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ObjectArtifactKind {
    #[default]
    NativeOnly,
    NativeWithWzir,
    LazyStubWithWzir,
}

/// Content-addressed key for a whole-CGU object in the `WFC6` cache (namespace
/// `WFC6_NS_OBJECT`). Covers the compiler build id, every session codegen setting,
/// the target, the emitter's full identity and options, the canonical `WZIR` bytes,
/// all CGU side metadata that can influence an object, and (with `-g`) the
/// debuginfo side table.
pub fn object_cache_key(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
) -> [u8; 32] {
    object_cache_key_with_kind(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        ObjectArtifactKind::NativeOnly,
        None,
    )
}

#[inline]
pub(crate) fn hash_u8(h: &mut blake3::Hasher, v: u8) {
    h.update(&[v]);
}

#[inline]
pub(crate) fn hash_u32(h: &mut blake3::Hasher, v: u32) {
    h.update(&v.to_le_bytes());
}

#[inline]
pub(crate) fn hash_u64(h: &mut blake3::Hasher, v: u64) {
    h.update(&v.to_le_bytes());
}

#[inline]
pub(crate) fn hash_str(h: &mut blake3::Hasher, s: &str) {
    hash_field(h, s.as_bytes());
}

pub(crate) fn hash_opt_os_version(h: &mut blake3::Hasher, v: Option<(u16, u8, u8)>) {
    match v {
        None => hash_u8(h, 0),
        Some((maj, min, pat)) => {
            hash_u8(h, 1);
            h.update(&maj.to_le_bytes());
            h.update(&[min, pat]);
        }
    }
}

pub(crate) fn hash_session_settings(h: &mut blake3::Hasher, s: &SessionCodegenSettings) {
    hash_str(h, &s.rustc_version);
    hash_str(h, &s.target_triple);
    hash_str(h, &s.target_cpu);
    hash_str(h, &s.target_features);
    hash_str(h, &s.reloc_model);
    hash_str(h, &s.code_model);
    hash_str(h, &s.debuginfo);
    hash_str(h, &s.panic_strategy);
    if s.pgo_mode_tag != 0 || s.pgo_profile_digest.is_some() {
        hash_u8(h, s.pgo_mode_tag);
        match &s.pgo_profile_digest {
            Some(d) => {
                hash_u8(h, 1);
                hash_field(h, d);
            }
            None => hash_u8(h, 0),
        }
    }
}

pub(crate) fn hash_emit_options(h: &mut blake3::Hasher, opts: &EmitOptions) {
    let opt_byte = match opts.opt_level {
        OptLevel::None => 0u8,
        OptLevel::Less => 1,
        OptLevel::Default => 2,
        OptLevel::Aggressive => 3,
        OptLevel::Size => 4,
        OptLevel::MinSize => 5,
    };
    let dbg_fmt_byte = match opts.object_options.debug_format {
        DebugFormat::None => 0u8,
        DebugFormat::Dwarf => 1,
        DebugFormat::CodeView => 2,
        DebugFormat::Auto => 3,
    };
    h.update(&[
        opt_byte,
        u8::from(opts.pic),
        u8::from(opts.emit_debug),
        u8::from(opts.object_options.unwind_info),
        u8::from(opts.object_options.fold_identical),
        u8::from(opts.object_options.fold_rodata),
        u8::from(opts.object_options.fold_relro),
        u8::from(opts.object_options.cold_section_split),
        u8::from(opts.object_options.emit_addrsig),
        u8::from(opts.object_options.emit_per_symbol_comdats),
        u8::from(opts.object_options.strip_local_symbols),
        dbg_fmt_byte,
    ]);
    h.update(&opts.object_options.macho_platform.unwrap_or_default().to_le_bytes());
    hash_opt_os_version(h, opts.object_options.macho_min_os);
    hash_opt_os_version(h, opts.object_options.macho_sdk);
}

pub(crate) fn hash_debug_unit_info(h: &mut blake3::Hasher, dbg: &DebugUnitInfo) {
    hash_u8(h, u8::from(dbg.ir_anchors_invalidated));
    hash_u8(h, u8::from(dbg.line_tables_only));

    hash_u64(h, dbg.files.len() as u64);
    for f in &dbg.files {
        hash_u32(h, f.id);
        hash_str(h, &f.path);
    }

    hash_u64(h, dbg.scopes.len() as u64);
    if !dbg.scopes.is_empty() {
        for s in &dbg.scopes {
            hash_u32(h, s.id.0);
            match s.parent {
                None => hash_u8(h, 0),
                Some(p) => {
                    hash_u8(h, 1);
                    hash_u32(h, p.0);
                }
            }
            match s.func {
                None => hash_u8(h, 0),
                Some(f) => {
                    hash_u8(h, 1);
                    hash_u32(h, f.raw());
                }
            }
            hash_str(h, &s.name);
            hash_u32(h, s.file_id);
            hash_u32(h, s.line);
        }
    }

    hash_u64(h, dbg.vtable_debug_names.len() as u64);
    if !dbg.vtable_debug_names.is_empty() {
        for name in &dbg.vtable_debug_names {
            hash_str(h, name);
        }
    }

    hash_u64(h, dbg.locs.len() as u64);
    for l in &dbg.locs {
        hash_u32(h, l.file_id);
        hash_u32(h, l.line);
        hash_u32(h, l.col);
        hash_u32(h, l.scope.0);
        match l.inlined_at {
            None => hash_u8(h, 0),
            Some(ia) => {
                hash_u8(h, 1);
                hash_u32(h, ia.0);
            }
        }
        hash_u32(h, l.discriminator);
    }

    let by_func = dbg.inst_locs_by_func();
    if !by_func.is_empty() {
        hash_u8(h, 1);
        hash_u64(h, by_func.len() as u64);
        for entries in by_func {
            hash_u64(h, entries.len() as u64);
            for &loc in entries {
                hash_u32(h, loc.0);
            }
        }
    } else {
        hash_u8(h, 0);
        hash_u64(h, dbg.inst_locs.len() as u64);
        for il in &dbg.inst_locs {
            hash_u32(h, il.func.raw());
            hash_u32(h, il.inst.raw());
            hash_u32(h, il.loc.0);
        }
    }

    hash_u64(h, dbg.vars.len() as u64);
    if !dbg.vars.is_empty() {
        for v in &dbg.vars {
            hash_u32(h, v.id.0);
            hash_str(h, &v.name);
            hash_str(h, &v.type_name);
            hash_u64(h, v.type_size);
            hash_u64(h, v.type_align);
            hash_u32(h, v.scope.0);
            hash_u8(h, u8::from(v.is_arg));
            hash_u32(h, v.arg_index);
            hash_u32(h, v.file_id);
            hash_u32(h, v.line);
            match v.slot {
                None => hash_u8(h, 0),
                Some(s) => {
                    hash_u8(h, 1);
                    hash_u32(h, s.raw());
                }
            }
        }
    }

    hash_u64(h, dbg.var_bindings.len() as u64);
    if !dbg.var_bindings.is_empty() {
        for b in &dbg.var_bindings {
            hash_u32(h, b.var.0);
            hash_u32(h, b.func.raw());
            hash_u32(h, b.loc.0);
            hash_u32(h, b.block.raw());
            match b.after_inst {
                None => hash_u8(h, 0),
                Some(i) => {
                    hash_u8(h, 1);
                    hash_u32(h, i.raw());
                }
            }
            match b.location {
                crate::module::DebugVarLocation::Slot(s) => {
                    hash_u8(h, 1);
                    hash_u32(h, s.raw());
                }
                crate::module::DebugVarLocation::Address(v) => {
                    hash_u8(h, 2);
                    hash_u32(h, v.raw());
                }
                crate::module::DebugVarLocation::Value(v) => {
                    hash_u8(h, 3);
                    hash_u32(h, v.raw());
                }
                crate::module::DebugVarLocation::Const(c) => {
                    hash_u8(h, 4);
                    hash_u32(h, c);
                }
                crate::module::DebugVarLocation::Unavailable => hash_u8(h, 5),
            }
            hash_u8(h, u8::from(b.is_address));
            hash_u64(h, b.direct_offset);
            hash_u64(h, b.indirect_offsets.len() as u64);
            for &off in &b.indirect_offsets {
                hash_u64(h, off);
            }
            match b.fragment {
                None => hash_u8(h, 0),
                Some((s, e)) => {
                    hash_u8(h, 1);
                    hash_u64(h, s);
                    hash_u64(h, e);
                }
            }
        }
    }
}

/// Returns the sorted, deduplicated subset of `extern_nounwind` symbols present in
/// `module` (covering every defined and declared function symbol in `module`, matching
/// `wz-arm64::is_extern_nounwind` with exact unprefixed IR symbol names).
pub(crate) fn relevant_extern_nounwind_for_module<'a>(
    module: &'a IrModule,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Vec<&'a str> {
    let Some(nw) = extern_nounwind else {
        return Vec::new();
    };
    if nw.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<&'a str> = module
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .chain(module.extern_funcs.iter().map(|e| e.name.as_str()))
        .filter(|name| nw.contains(*name))
        .collect();
    if hits.len() > 1 {
        hits.sort_unstable();
        hits.dedup();
    }
    hits
}

/// Folds the 1-bit ARM64 `nounwind` status of `func_id` and every canonicalized
/// `ConcreteSymbolKind::Func` binding into a `WFC6_NS_MONO_BODY` cache key so cached
/// LSDAs never go stale across direct or transitive callee unwind changes.
pub(crate) fn fold_arm64_nounwind_bits(
    cache_key: [u8; 32],
    func_id: FuncId,
    bindings: &[mono_cache::ConcreteSymbol],
    nw_bits: &[bool],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"WFC6-MONO-NW-BITS-v1");
    hash_field(&mut h, &cache_key);
    hash_u8(
        &mut h,
        u8::from(nw_bits.get(func_id.index()).copied().unwrap_or(false)),
    );
    for binding in bindings {
        if let ConcreteSymbolKind::Func(fid) = binding.kind {
            hash_u8(
                &mut h,
                u8::from(nw_bits.get(fid.index()).copied().unwrap_or(false)),
            );
        }
    }
    *h.finalize().as_bytes()
}

/// Content-addressed `WFC6_NS_OBJECT` key distinguishing native-only, native+`.wzir`,
/// and lazy stub+`.wzir` object artifacts.
#[allow(clippy::too_many_arguments)]
pub fn object_cache_key_with_kind(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
) -> [u8; 32] {
    object_cache_key_with_kind_inner(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        artifact_kind,
        wzir_bytes,
        false,
        None,
    )
}

/// Same as [`object_cache_key_with_kind`], additionally hashing any module-relevant
/// symbols in `extern_nounwind` so `WFC6_NS_OBJECT` never serves stale unwind metadata.
#[allow(clippy::too_many_arguments)]
pub fn object_cache_key_with_kind_and_nounwind(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> [u8; 32] {
    object_cache_key_with_kind_inner(
        build_id,
        settings,
        target,
        emitter,
        opts,
        module,
        artifact_kind,
        wzir_bytes,
        false,
        extern_nounwind,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn object_cache_key_with_kind_inner(
    build_id: &[u8; 32],
    settings: &SessionCodegenSettings,
    target: &TargetSpec,
    emitter: &dyn CodegenEmitter,
    opts: &EmitOptions,
    module: &WzModule,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    wzir_matches_module: bool,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"WFC6-OBJ-v3");
    hash_u8(&mut h, artifact_kind as u8);
    hash_field(&mut h, build_id);
    hash_session_settings(&mut h, settings);
    hash_field(&mut h, target.to_string().as_bytes());
    hash_field(&mut h, emitter.identity().as_bytes());
    hash_emit_options(&mut h, opts);
    if wzir_matches_module && wzir_bytes.is_some() {
        // Caller just encoded `wzir_bytes` directly from `module.ir`, so skip re-encoding.
        hash_u8(&mut h, 2);
    } else {
        hash_u8(&mut h, 0);
        hash_field(&mut h, &encode_module(&module.ir));
    }

    let mut ext_ids: Vec<u32> = module.extern_data.iter().map(|d| d.raw()).collect();
    ext_ids.sort_unstable();
    hash_u64(&mut h, ext_ids.len() as u64);
    for id in ext_ids {
        hash_u32(&mut h, id);
    }

    let mut data_sections: Vec<(u32, &str)> = module
        .data_link_sections
        .iter()
        .map(|(d, s)| (d.raw(), s.as_str()))
        .collect();
    data_sections.sort_unstable();
    hash_u64(&mut h, data_sections.len() as u64);
    for (id, sec) in data_sections {
        hash_u32(&mut h, id);
        hash_str(&mut h, sec);
    }

    let mut fn_sections: Vec<(u32, &str)> = module
        .fn_link_sections
        .iter()
        .map(|(f, s)| (f.raw(), s.as_str()))
        .collect();
    fn_sections.sort_unstable();
    hash_u64(&mut h, fn_sections.len() as u64);
    for (id, sec) in fn_sections {
        hash_u32(&mut h, id);
        hash_str(&mut h, sec);
    }

    let mut fn_aligns: Vec<(u32, u32)> = module
        .fn_aligns
        .iter()
        .map(|(f, a)| (f.raw(), *a))
        .collect();
    fn_aligns.sort_unstable();
    hash_u64(&mut h, fn_aligns.len() as u64);
    for (id, align) in fn_aligns {
        hash_u32(&mut h, id);
        hash_u32(&mut h, align);
    }

    hash_u64(&mut h, module.data_aliases.len() as u64);
    for &(alias, target_id, linkage, visibility) in &module.data_aliases {
        hash_u32(&mut h, alias.raw());
        hash_u32(&mut h, target_id.raw());
        hash_u8(&mut h, linkage as u8);
        hash_u8(&mut h, visibility as u8);
    }

    hash_u64(&mut h, module.used_symbols.len() as u64);
    for sym in &module.used_symbols {
        hash_str(&mut h, sym);
    }

    let hash_sorted_u32_ids =
        |h: &mut blake3::Hasher, tag: &[u8], iter: &mut dyn Iterator<Item = u32>| {
            hash_field(h, tag);
            let mut ids: Vec<u32> = iter.collect();
            ids.sort_unstable();
            hash_u64(h, ids.len() as u64);
            for id in ids {
                hash_u32(h, id);
            }
        };
    hash_sorted_u32_ids(
        &mut h,
        b"WFC6-OBJ-DLLIMP-FN-v1",
        &mut module.dllimport_funcs.iter().map(|f| f.raw()),
    );
    hash_sorted_u32_ids(
        &mut h,
        b"WFC6-OBJ-DLLIMP-DATA-v1",
        &mut module.dllimport_data.iter().map(|d| d.raw()),
    );
    hash_sorted_u32_ids(
        &mut h,
        b"WFC6-OBJ-DLLEXP-FN-v1",
        &mut module.dllexport_funcs.iter().map(|f| f.raw()),
    );
    hash_sorted_u32_ids(
        &mut h,
        b"WFC6-OBJ-DLLEXP-DATA-v1",
        &mut module.dllexport_data.iter().map(|d| d.raw()),
    );
    hash_field(&mut h, b"WFC6-OBJ-DLLEXP-ALIAS-v1");
    let mut dllexp_aliases: Vec<&str> = module
        .dllexport_func_aliases
        .iter()
        .map(String::as_str)
        .collect();
    dllexp_aliases.sort_unstable();
    hash_u64(&mut h, dllexp_aliases.len() as u64);
    for sym in dllexp_aliases {
        hash_str(&mut h, sym);
    }

    if let Some(wzir) = wzir_bytes {
        hash_u8(&mut h, 1);
        hash_field(&mut h, wzir);
    } else {
        hash_u8(&mut h, 0);
    }

    if opts.emit_debug {
        hash_u8(&mut h, 1);
        hash_debug_unit_info(&mut h, &module.debug);
    } else {
        hash_u8(&mut h, 0);
    }

    let relevant_nw = relevant_extern_nounwind_for_module(&module.ir, extern_nounwind);
    if relevant_nw.is_empty() {
        hash_u8(&mut h, 0);
    } else {
        hash_u8(&mut h, 1);
        hash_field(&mut h, b"WFC6-OBJ-EXT-NW-v1");
        hash_u64(&mut h, relevant_nw.len() as u64);
        for sym in relevant_nw {
            hash_str(&mut h, sym);
        }
    }
    *h.finalize().as_bytes()
}

// ---------------------------------------------------------------------------
// Backend environment (`WHIZZLER_*`) & session settings
// ---------------------------------------------------------------------------

/// Cross-crate LTO mode parsed from `WHIZZLER_LTO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WzLtoMode {
    /// `WHIZZLER_LTO=0`/`off`/`false`/`no`.
    Off,
    /// `WHIZZLER_LTO=auto`: FatLTO for small reachable graphs, parallel partitioned ThinLTO otherwise.
    Auto,
    /// `WHIZZLER_LTO=thin`: parallel partitioned cross-crate ThinLTO.
    Thin,
    /// `WHIZZLER_LTO=1`/`fat`/`true`: whole-program FatLTO merge + optimize + emit.
    Fat,
}

impl WzLtoMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "0" | "off" | "false" | "no" => Ok(Self::Off),
            "thin" => Ok(Self::Thin),
            "1" | "fat" | "true" => Ok(Self::Fat),
            other => Err(format!(
                "invalid WHIZZLER_LTO value `{other}` (expected `auto`, `thin`, `fat`, `1`, or `0`)"
            )),
        }
    }

    pub fn from_process_env() -> Option<Self> {
        std::env::var("WHIZZLER_LTO")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
    }
}

