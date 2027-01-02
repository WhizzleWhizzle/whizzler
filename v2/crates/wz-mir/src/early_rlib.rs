//! Early `.rlib` handoff support and shared-memory critical-path priority yielding for `wz-mir`.
//!
//! Works in lockstep with `whizzler-conductor`'s `frontdesk::inflight` and `budget::critpath`:
//! 1. [`EarlyRlibMetadataLoader`]: intercepts tiny (`< 4 KiB`) `!<arch>\n__wz_pending`
//!    placeholder `.rlib` files written at `.rmeta` handoff time and loads the sibling
//!    `.rmeta` directly zero-copy so binaries (`rg`, `hx`) and proc-macros (`serde_derive`)
//!    can run their entire frontend + codegen while upstream libraries finish codegen.
//! 2. [`wait_for_inflight_rlibs_before_link`]: fail-closed link barrier invoked at the top
//!    of `WzCodegenBackend::link` before LTO inspection or `link_binary`, waiting over
//!    `__WHIZZLER_INFLIGHT_SOCK` for every direct and transitive `.rlib` and rejecting any
//!    remaining `__wz_pending` placeholder.
//! 3. [`link_binary_with_early_rlib`]: when `__WHIZZLER_EARLY_RLIB_ATOMIC=1` is set on a
//!    pure `rlib` compile, directs stock `link_binary` into a sibling temp directory and
//!    atomically `rename`s the finished `.rlib` onto its final path (never truncating in place).
//! 4. [`spine_frontend_active`] & [`lower_current_thread_priority_gently`]: 1-nanosecond
//!    `MAP_SHARED` atomic load from `__WHIZZLER_SCHED_SHM` allowing post-`.rmeta` library
//!    backends to gently yield CPU priority (`QOS_CLASS_UTILITY` / `nice +10`) to active
//!    critical-path spine frontends without throttling idle P-cores.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::RwLock;

use rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder;
use rustc_codegen_ssa::back::link::link_binary;
use rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
use rustc_codegen_ssa::{CompiledModules, CrateInfo};
use rustc_data_structures::owned_slice::{OwnedSlice, slice_owned};
use rustc_metadata::EncodedMetadata;
use rustc_metadata::creader::{MetadataLoader, MetadataLoaderDyn};
use rustc_session::Session;
use rustc_session::config::{OptLevel, OutFileName, OutputFilenames, OutputType};
use rustc_target::spec::Target;

use crate::rmeta_loader::{CachingMetadataLoader, global_rmeta_cache};
use crate::rustc_compat::{CrateType, non_rlib_crate_types};

const INFLIGHT_SOCK_ENV: &str = "__WHIZZLER_INFLIGHT_SOCK";
const EARLY_RLIB_ATOMIC_ENV: &str = "__WHIZZLER_EARLY_RLIB_ATOMIC";
const SCHED_SHM_ENV: &str = "__WHIZZLER_SCHED_SHM";
const SPINE_UNIT_ENV: &str = "__WHIZZLER_SPINE_UNIT";
const PLACEHOLDER_AR_PREFIX: &[u8] = b"!<arch>\n__wz_pending";
const PLACEHOLDER_MAGIC: &[u8] = b"WZPENDr1\n";
const SCHED_SHM_MAGIC: u32 = 0x575A_5343;
const SCHED_SHM_BYTES: usize = 64;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Parses a `< 4 KiB` placeholder `.rlib` and returns its target `.rmeta` path if present.
pub(crate) fn parse_placeholder_rmeta_path(path: &Path) -> Option<PathBuf> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file()
        || meta.len() >= 4096
        || meta.len() < PLACEHOLDER_AR_PREFIX.len() as u64
    {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    parse_placeholder_bytes(&bytes)
}

fn parse_placeholder_bytes(bytes: &[u8]) -> Option<PathBuf> {
    if bytes.len() < 8 + 60 + PLACEHOLDER_MAGIC.len() || !bytes.starts_with(PLACEHOLDER_AR_PREFIX) {
        return None;
    }
    let body = &bytes[8 + 60..];
    let rest = body.strip_prefix(PLACEHOLDER_MAGIC)?;
    let end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    let path_str = std::str::from_utf8(&rest[..end]).ok()?.trim();
    (!path_str.is_empty()).then(|| PathBuf::from(path_str))
}

/// Metadata loader wrapper that transparently resolves pending placeholder `.rlib` files
/// to their sibling `.rmeta` without adding any `open()` overhead on real `.rlib`s (`>= 4 KiB`).
pub(crate) struct EarlyRlibMetadataLoader<L> {
    inner: L,
}

impl<L: MetadataLoader> MetadataLoader for EarlyRlibMetadataLoader<L> {
    fn get_rlib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        if let Some(rmeta_path) = parse_placeholder_rmeta_path(path) {
            let slice = global_rmeta_cache()
                .get_or_load(&rmeta_path)
                .map_err(|e| {
                    format!(
                        "wz-mir early_rlib: failed to read placeholder target `{}` for `{}`: {e}",
                        rmeta_path.display(),
                        path.display()
                    )
                })?;
            return Ok(slice_owned(slice, |bytes| bytes));
        }
        self.inner.get_rlib_metadata(target, path)
    }

    fn get_dylib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        self.inner.get_dylib_metadata(target, path)
    }
}

/// Constructs the metadata loader used by `WzCodegenBackend::metadata_loader`.
pub(crate) fn make_metadata_loader(daemon_mode: bool) -> Box<MetadataLoaderDyn> {
    if daemon_mode {
        Box::new(EarlyRlibMetadataLoader {
            inner: CachingMetadataLoader::global(),
        })
    } else {
        Box::new(EarlyRlibMetadataLoader {
            inner: DefaultMetadataLoader,
        })
    }
}

/// Fail-closed link barrier waiting for every direct and transitive `.rlib` in `crate_info`
/// to finish background compilation and atomic rename before LTO inspection or `link_binary`.
pub(crate) fn wait_for_inflight_rlibs_before_link(
    sess: &Session,
    crate_info: &CrateInfo,
    outputs: &OutputFilenames,
) {
    let is_pure_rlib = !sess.opts.test && non_rlib_crate_types(&crate_info.crate_types).is_empty();
    if is_pure_rlib || !outputs.outputs.should_link() {
        return;
    }
    let rlibs: Vec<PathBuf> = crate_info
        .used_crates
        .iter()
        .filter_map(|&cnum| crate_info.used_crate_source.get(&cnum)?.rlib.clone())
        .collect();
    if rlibs.is_empty() {
        return;
    }

    #[cfg(unix)]
    if let Some(sock) = std::env::var_os(INFLIGHT_SOCK_ENV).filter(|v| !v.is_empty())
        && let Err(err) = query_inflight_wait(Path::new(&sock), &rlibs)
    {
        sess.dcx().fatal(format!("wz-mir early_rlib barrier: {err}"));
    }

    // Belt-and-suspenders check: never hand a pending placeholder archive to the linker.
    for rlib in &rlibs {
        if parse_placeholder_rmeta_path(rlib).is_some() {
            sess.dcx().fatal(format!(
                "wz-mir early_rlib: refusing to link against unfinished placeholder `{}`",
                rlib.display()
            ));
        }
    }
}

#[cfg(unix)]
fn query_inflight_wait(sock: &Path, rlibs: &[PathBuf]) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let mut stream = UnixStream::connect(sock)
        .map_err(|e| format!("failed to connect to inflight coordinator `{}`: {e}", sock.display()))?;
    let paths: Vec<String> = rlibs
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let req = serde_json::to_vec(&serde_json::json!({
        "op": "wait_rlibs",
        "paths": paths,
    }))
    .map_err(|e| format!("failed to serialize wait_rlibs request: {e}"))?;
    let len = u32::try_from(req.len()).map_err(|_| "wait_rlibs request too large".to_owned())?;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(&req))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("failed writing wait_rlibs request: {e}"))?;

    let mut hdr = [0u8; 4];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed reading wait_rlibs response header: {e}"))?;
    let resp_len = u32::from_le_bytes(hdr) as usize;
    if resp_len == 0 || resp_len > 16 * 1024 * 1024 {
        return Err(format!("invalid wait_rlibs response length {resp_len}"));
    }
    let mut body = vec![0u8; resp_len];
    stream
        .read_exact(&mut body)
        .map_err(|e| format!("failed reading wait_rlibs response body: {e}"))?;
    let resp: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|e| format!("invalid wait_rlibs JSON response: {e}"))?;
    if resp.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        Ok(())
    } else {
        Err(resp
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("upstream background compilation failed")
            .to_owned())
    }
}

fn atomic_rlib_requested(sess: &Session, crate_info: &CrateInfo, outputs: &OutputFilenames) -> bool {
    let is_pure_rlib = !sess.opts.test && non_rlib_crate_types(&crate_info.crate_types).is_empty();
    is_pure_rlib
        && outputs.outputs.should_link()
        && outputs.single_output_file.is_none()
        && std::env::var_os(EARLY_RLIB_ATOMIC_ENV).is_some_and(|v| v == "1")
}

struct TempFileCleanup(PathBuf);
impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Runs stock `link_binary`, writing to a sibling temp `.rlib` + atomic `rename`
/// when `__WHIZZLER_EARLY_RLIB_ATOMIC=1` is active on a background-handed-off `rlib` so
/// readers never see a truncated or half-written archive.
pub(crate) fn link_binary_with_early_rlib(
    sess: &Session,
    compiled_modules: CompiledModules,
    crate_info: CrateInfo,
    metadata: EncodedMetadata,
    outputs: &OutputFilenames,
    backend_name: &'static str,
) {
    if !atomic_rlib_requested(sess, &crate_info, outputs) {
        link_binary(
            sess,
            &ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            backend_name,
        );
        return;
    }

    let final_rlib = match rustc_session::output::out_filename(
        sess,
        CrateType::Rlib,
        outputs,
        crate_info.local_crate_name,
    ) {
        OutFileName::Real(p) => p,
        OutFileName::Stdout => {
            link_binary(
                sess,
                &ArArchiveBuilderBuilder,
                compiled_modules,
                crate_info,
                metadata,
                outputs,
                backend_name,
            );
            return;
        }
    };
    let Some(out_dir) = final_rlib.parent().map(Path::to_path_buf) else {
        link_binary(
            sess,
            &ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            backend_name,
        );
        return;
    };
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_rlib = out_dir.join(format!(".wz-rlib-tmp-{}-{seq}.rlib", std::process::id()));
    let _cleanup = TempFileCleanup(tmp_rlib.clone());
    let krate = crate_info.local_crate_name.as_str().to_owned();
    let tmp_outputs = OutputFilenames::new(
        out_dir,
        krate.clone(),
        krate,
        Some(OutFileName::Real(tmp_rlib.clone())),
        None,
        None,
        None,
        sess.opts.cg.extra_filename.clone(),
        rustc_session::config::OutputTypes::new(&[(OutputType::Exe, None)]),
    );

    link_binary(
        sess,
        &ArArchiveBuilderBuilder,
        compiled_modules,
        crate_info,
        metadata,
        &tmp_outputs,
        backend_name,
    );

    if tmp_rlib.is_file()
        && let Err(e) = fs::rename(&tmp_rlib, &final_rlib)
    {
        sess.dcx().fatal(format!(
            "wz-mir early_rlib: failed atomic rename `{}` -> `{}`: {e}",
            tmp_rlib.display(),
            final_rlib.display()
        ));
    }
}

// ---------------------------------------------------------------------------
// 1-ns shared-memory spine frontend detector (`RunDir/sched.shm`) & gentle priority yield
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[repr(C, align(64))]
struct SchedShmHeader {
    magic: u32,
    active_spine_frontends: std::sync::atomic::AtomicU32,
    _rest: [u32; 14],
}

#[cfg(unix)]
struct MappedSchedShm {
    path: PathBuf,
    ptr: *mut SchedShmHeader,
}

#[cfg(unix)]
unsafe impl Send for MappedSchedShm {}
#[cfg(unix)]
unsafe impl Sync for MappedSchedShm {}

#[cfg(unix)]
impl Drop for MappedSchedShm {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by `mmap` with size `SCHED_SHM_BYTES`.
        unsafe {
            libc::munmap(self.ptr.cast::<libc::c_void>(), SCHED_SHM_BYTES);
        }
    }
}

#[cfg(unix)]
static SCHED_SHM: RwLock<Option<MappedSchedShm>> = RwLock::new(None);
#[cfg(unix)]
static HOLDING_SPINE_SLOT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Refreshes the cached shared `sched.shm` mapping if `__WHIZZLER_SCHED_SHM` changed
/// (important for resident `whizzlerd-v2` workers reused across builds).
pub(crate) fn refresh_sched_shm() {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let want = std::env::var_os(SCHED_SHM_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        {
            let guard = SCHED_SHM.read().unwrap_or_else(|e| e.into_inner());
            match (&*guard, &want) {
                (None, None) => return,
                (Some(cur), Some(w)) if cur.path == *w => return,
                _ => {}
            }
        }
        let next = want.and_then(|path| {
            let file = fs::OpenOptions::new().read(true).write(true).open(&path).ok()?;
            if file.metadata().ok()?.len() < SCHED_SHM_BYTES as u64 {
                return None;
            }
            // SAFETY: valid shared read/write file mapping of `SCHED_SHM_BYTES`.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    SCHED_SHM_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return None;
            }
            let ptr = raw.cast::<SchedShmHeader>();
            // SAFETY: mapped valid header.
            let magic = unsafe { (*ptr).magic };
            if magic != SCHED_SHM_MAGIC {
                unsafe {
                    libc::munmap(raw, SCHED_SHM_BYTES);
                }
                return None;
            }
            Some(MappedSchedShm { path, ptr })
        });
        *SCHED_SHM.write().unwrap_or_else(|e| e.into_inner()) = next;
    }
}

/// Synchronously registers an active spine frontend inside `WzCodegenBackend::init`
/// when `__WHIZZLER_SPINE_UNIT=1` is set on a cold direct compile.
pub(crate) fn on_init_session() {
    #[cfg(unix)]
    {
        release_own_spine_slot();
        refresh_sched_shm();
        if std::env::var_os(SPINE_UNIT_ENV)
            .is_some_and(|v| v == "1" || v == "spine_hub")
            && !HOLDING_SPINE_SLOT.swap(true, Ordering::AcqRel)
        {
            let guard = SCHED_SHM.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mapped) = *guard {
                // SAFETY: `mapped.ptr` stays valid while `guard` is held.
                unsafe {
                    (*mapped.ptr)
                        .active_spine_frontends
                        .fetch_add(1, Ordering::AcqRel);
                }
            } else {
                HOLDING_SPINE_SLOT.store(false, Ordering::Release);
            }
        }
    }
}

/// Synchronously releases this compile's own spine-frontend slot at `codegen_crate`
/// entry (after `.rmeta` is written) so a spine crate NEVER throttles its own backend.
pub(crate) fn release_own_spine_slot() {
    #[cfg(unix)]
    {
        if HOLDING_SPINE_SLOT.swap(false, Ordering::AcqRel) {
            let guard = SCHED_SHM.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mapped) = *guard {
                // SAFETY: `mapped.ptr` stays valid while `guard` is held.
                let ctr = unsafe { &(*mapped.ptr).active_spine_frontends };
                let mut cur = ctr.load(Ordering::Acquire);
                while cur > 0 {
                    match ctr.compare_exchange_weak(
                        cur,
                        cur - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(obs) => cur = obs,
                    }
                }
            }
        }
    }
}

/// Returns `true` when at least one critical-path spine frontend is currently running.
#[inline]
pub(crate) fn spine_frontend_active() -> bool {
    #[cfg(unix)]
    {
        let guard = SCHED_SHM.read().unwrap_or_else(|e| e.into_inner());
        let Some(ref mapped) = *guard else {
            return false;
        };
        // SAFETY: `mapped.ptr` stays valid while `guard` is held.
        unsafe { (*mapped.ptr).active_spine_frontends.load(Ordering::Acquire) > 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Gently lowers the calling thread's scheduling priority on Linux so post-`.rmeta`
/// library codegen yields cores to active spine frontends without throttling idle CPUs.
///
/// Intentionally a no-op on macOS Apple Silicon: `QOS_CLASS_UTILITY` pins threads onto
/// efficiency cores (and persists across resident `whizzlerd-v2` requests), causing severe
/// multi-second throughput regressions across saturated builds.
pub(crate) fn lower_current_thread_priority_gently() {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `gettid` + `setpriority(PRIO_PROCESS, tid, 10)` lowers only this thread.
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            if tid > 0 {
                let _ = libc::setpriority(libc::PRIO_PROCESS, tid, 10);
            }
        }
    }
}

/// Called on entry to `codegen_crate` for cold `-O0` libraries:
/// 1. Synchronously releases this compile's own spine-frontend slot (preventing self-throttling).
/// 2. Gently lowers thread priority ONLY for non-linker-blocking `rlib`s when ANOTHER spine
///    frontend is currently active.
pub(crate) fn maybe_lower_post_rmeta_priority_for_rlib(sess: &Session, is_pure_rlib: bool) {
    refresh_sched_shm();
    release_own_spine_slot();
    let is_linker_blocking = std::env::var_os(EARLY_RLIB_ATOMIC_ENV).is_some_and(|v| v == "1");
    if is_pure_rlib
        && !is_linker_blocking
        && sess.opts.optimize == OptLevel::No
        && spine_frontend_active()
    {
        lower_current_thread_priority_gently();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_placeholder_ar_archive_and_ignores_normal_files() {
        let mut payload = Vec::new();
        payload.extend_from_slice(PLACEHOLDER_MAGIC);
        payload.extend_from_slice(b"/tmp/deps/libfoo-123.rmeta\n");
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "__wz_pending",
            0,
            0,
            0,
            100644,
            payload.len()
        );
        let mut ar = b"!<arch>\n".to_vec();
        ar.extend_from_slice(hdr.as_bytes());
        ar.extend_from_slice(&payload);

        assert_eq!(
            parse_placeholder_bytes(&ar),
            Some(PathBuf::from("/tmp/deps/libfoo-123.rmeta"))
        );
        assert_eq!(parse_placeholder_bytes(b"!<arch>\nlib.rmeta"), None);
        assert_eq!(parse_placeholder_bytes(b"not an archive"), None);
    }
}
