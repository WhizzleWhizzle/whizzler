//! Persistent frontdesk async depot-shelving worker (TS-1574).
//!
//! Runs a listener thread inside `frontdesk` backed by a bounded queue and a small fixed
//! pool of worker threads. On Unix, the listener binds an owner-private Unix domain socket
//! (`0600`). On Windows, it binds a loopback TCP socket (`127.0.0.1:0`, `TCP_NODELAY`) and
//! atomically publishes `127.0.0.1:<port> <token>\n` with a 256-bit OS CSPRNG token
//! (`BCryptGenRandom`), mirroring `whizzlerd-v2`'s endpoint format.
//!
//! `rustcwrap` synchronously stages compiled crate outputs into
//! `$depot/ed1/dock/stage-<pid>-<seq>/` (via APFS `clonefile` on macOS, `FICLONE` on
//! Linux CoW filesystems, ReFS block clone on Windows Dev Drive, or single-write byte
//! copy with move-in-place on Windows NTFS), writes tiny `.rmeta.wzid` sidecars
//! synchronously, and sends a length-prefixed JSON `Shelve` message over
//! `__WHIZZLER_SHELF_SOCK` (prefixed with the 64-byte hex auth token on Windows, verified
//! in constant time). Once the worker ACKs (`b'K'`), ownership of `stage_dir` transfers to
//! the worker, which ingests the staged files into the depot and always removes
//! `stage_dir` on completion or error.
//!
//! `frontdesk` calls [`ShelfWorker::drain`] right after child `cargo` finishes and strictly
//! before whole-tree `cast` recording and `drop(rundir)`.

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
#[cfg(any(unix, windows))]
use crate::rustcwrap::depot_route::{StagedOutput, StagedUnit};
use crate::rustcwrap::staged_shelve::DeferredVariant;
use crate::rustcwrap::wzid::PendingLinkUnit;
use whizzler_depot::HexKey;

/// Internal env var exporting the frontdesk shelf worker's socket path (Unix) or
/// loopback endpoint file path (Windows) to `rustcwrap`.
pub const SHELF_SOCK_ENV: &str = "__WHIZZLER_SHELF_SOCK";
/// Driver-only switch to disable async shelving (`WHIZZLER_ASYNC_SHELVE=0`).
pub const ASYNC_SHELVE_ENV: &str = "WHIZZLER_ASYNC_SHELVE";

/// Returns `true` when async shelving is enabled on this platform and environment.
pub fn async_shelve_enabled(env: &ConductorEnv) -> bool {
    cfg!(any(unix, windows))
        && wz_runtime::conductor::env_registry::default_on_flag_is_on(env.get(ASYNC_SHELVE_ENV))
}

/// Wire payload for one staged async shelve request.
#[derive(Clone, Debug)]
pub struct ShelvePayload {
    pub depot_root: PathBuf,
    pub stage_dir: PathBuf,
    pub primary: HexKey,
    pub variant: HexKey,
    pub label: String,
    pub compile_ms: u64,
    pub inputs: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
    pub depinfo_name: String,
    pub depinfo_text: String,
    pub stderr_text: String,
    pub leak_needles: Vec<String>,
    pub outputs: Vec<(String, bool)>,
    /// Deferred `.wzid` targets `(rel_path, original_output_path)` written by the shelf worker
    /// right after single-pass `shelve_owned_staged_unit` completes (avoiding double-hashing `.rlib`).
    pub wzid_targets: Vec<(String, PathBuf)>,
    pub unit_id: Option<HexKey>,
    pub complete: bool,
    pub unit_iface: Option<HexKey>,
    pub pending_link_unit: Option<PendingLinkUnit>,
    pub deferred_variant: Option<DeferredVariant>,
}

#[cfg(any(unix, windows))]
mod imp {
    use super::*;
    use std::collections::BTreeSet;
    use std::io::{Read, Write};
    #[cfg(windows)]
    use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Component;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use serde_json::{json, Value};
    use whizzler_depot::{Depot, RootState, EDITION_AREA};

    #[cfg(unix)]
    use crate::nativecc::async_shelve::{
        execute_cc_shelve_frame, CcShelfCache, RawCcFrame, CC_SHELVE_MAGIC,
    };
    use crate::rustcwrap::staged_shelve::{
        decode_deferred_variant_json, decode_pending_link_unit_json, encode_deferred_variant_json,
        encode_pending_link_unit_json, finalize_deferred_variant, join_rel_path, shelve_owned_staged_unit,
    };

    const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
    #[cfg(windows)]
    const AUTH_TOKEN_HEX_LEN: usize = 64;
    #[cfg(windows)]
    const MAX_ENDPOINT_FILE_BYTES: u64 = 1024;
    const QUEUE_CAPACITY: usize = 512;
    #[cfg(unix)]
    const CC_QUEUE_CAPACITY: usize = 512;
    const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(5);
    const LISTENER_IO_TIMEOUT: Duration = Duration::from_secs(2);
    const DRAIN_IO_TIMEOUT: Duration = Duration::from_secs(120);
    const ACCEPT_ERR_BACKOFF: Duration = Duration::from_millis(5);
    const ACK_OK: u8 = b'K';
    const ACK_ERR: u8 = b'E';
    const ACK_DRAINED: u8 = b'D';

    #[cfg(windows)]
    enum ShelfListener {
        Tcp {
            listener: TcpListener,
            auth_token: String,
        },
    }

    #[cfg(unix)]
    enum ShelfListener {
        Unix(UnixListener),
    }

    impl ShelfListener {
        fn accept_next(&self) -> std::io::Result<ShelfStream> {
            match self {
                #[cfg(unix)]
                ShelfListener::Unix(l) => l.accept().map(|(s, _)| ShelfStream::Unix(s)),
                #[cfg(windows)]
                ShelfListener::Tcp { listener: l, .. } => l.accept().map(|(s, _)| {
                    let _ = s.set_nodelay(true);
                    ShelfStream::Tcp(s)
                }),
            }
        }
    }

    #[cfg(windows)]
    enum ShelfStream {
        Tcp(TcpStream),
    }

    #[cfg(unix)]
    enum ShelfStream {
        Unix(UnixStream),
    }

    impl ShelfStream {
        fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
            match self {
                #[cfg(unix)]
                ShelfStream::Unix(s) => s.set_read_timeout(dur),
                #[cfg(windows)]
                ShelfStream::Tcp(s) => s.set_read_timeout(dur),
            }
        }

        fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
            match self {
                #[cfg(unix)]
                ShelfStream::Unix(s) => s.set_write_timeout(dur),
                #[cfg(windows)]
                ShelfStream::Tcp(s) => s.set_write_timeout(dur),
            }
        }

        /// Writes `ACK_ERR` and cleanly closes the write half. On Windows TCP, also performs
        /// a bounded non-blocking drain of already-queued unread bytes so Winsock closes with
        /// `FIN` rather than `RST` (preventing `ACK_ERR` from being clobbered on rejection).
        fn reply_error_and_finish(&mut self) {
            let _ = self.write_all(&[ACK_ERR]);
            let _ = self.flush();
            #[cfg(windows)]
            {
                let ShelfStream::Tcp(s) = self;
                let _ = s.shutdown(Shutdown::Write);
                if s.set_nonblocking(true).is_ok() {
                    let mut sink = [0u8; 4096];
                    let mut drained = 0usize;
                    while drained < 64 * 1024 {
                        match s.read(&mut sink) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => drained += n,
                        }
                    }
                }
            }
        }
    }

    impl Read for ShelfStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self {
                #[cfg(unix)]
                ShelfStream::Unix(s) => s.read(buf),
                #[cfg(windows)]
                ShelfStream::Tcp(s) => s.read(buf),
            }
        }
    }

    impl Write for ShelfStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self {
                #[cfg(unix)]
                ShelfStream::Unix(s) => s.write(buf),
                #[cfg(windows)]
                ShelfStream::Tcp(s) => s.write(buf),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            match self {
                #[cfg(unix)]
                ShelfStream::Unix(s) => s.flush(),
                #[cfg(windows)]
                ShelfStream::Tcp(s) => s.flush(),
            }
        }
    }

    /// Generates a 256-bit (64 lowercase hex char) auth token from Windows' OS CSPRNG,
    /// mirroring `whizzlerd-v2`'s loopback TCP authentication.
    #[cfg(windows)]
    fn generate_csprng_token_hex() -> std::io::Result<String> {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        let mut raw = [0u8; 32];
        // SAFETY: `raw` is valid for 32 writable bytes; null algorithm handle is valid
        // when `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is set.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                raw.as_mut_ptr(),
                raw.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(std::io::Error::other(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                status as u32
            )));
        }
        Ok(wz_runtime::hash::hex_of(&raw))
    }

    /// Coalesces `<4-byte BE total len><64-byte hex token><payload>` into one contiguous
    /// buffer and sends it with a single `write_all` call (avoiding 3 tiny TCP segments
    /// under `TCP_NODELAY`).
    #[cfg(windows)]
    pub(super) fn write_auth_frame(stream: &mut impl Write, token: &str, payload: &[u8]) -> std::io::Result<()> {
        if token.len() != AUTH_TOKEN_HEX_LEN {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid auth token length"));
        }
        let total = AUTH_TOKEN_HEX_LEN
            .checked_add(payload.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        let len = u32::try_from(total)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        let mut buf = Vec::with_capacity(4 + total);
        buf.extend_from_slice(&len.to_be_bytes());
        buf.extend_from_slice(token.as_bytes());
        buf.extend_from_slice(payload);
        stream.write_all(&buf)?;
        stream.flush()
    }

    #[cfg(unix)]
    fn write_frame(stream: &mut impl Write, payload: &[u8]) -> std::io::Result<()> {
        let len = u32::try_from(payload.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        let mut buf = Vec::with_capacity(4 + payload.len());
        buf.extend_from_slice(&len.to_be_bytes());
        buf.extend_from_slice(payload);
        stream.write_all(&buf)?;
        stream.flush()
    }

    fn connect_shelf(sock_path: &Path) -> std::io::Result<(ShelfStream, Option<String>)> {
        #[cfg(unix)]
        {
            let stream = UnixStream::connect(sock_path)?;
            Ok((ShelfStream::Unix(stream), None))
        }
        #[cfg(windows)]
        {
            let file = whizzler_depot::open_unfollowed(sock_path)?;
            let mut raw = Vec::new();
            file.take(MAX_ENDPOINT_FILE_BYTES).read_to_end(&mut raw)?;
            let (addr, token) = crate::pool::wire::endpoint_of(&raw).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid shelf loopback endpoint file")
            })?;
            if token.len() != AUTH_TOKEN_HEX_LEN {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid shelf auth token length"));
            }
            let stream = TcpStream::connect_timeout(&addr, CLIENT_IO_TIMEOUT)?;
            let _ = stream.set_nodelay(true);
            Ok((ShelfStream::Tcp(stream), Some(token)))
        }
    }

    fn send_client_frame(stream: &mut ShelfStream, token: Option<&str>, payload: &[u8]) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            let _ = token;
            write_frame(stream, payload)
        }
        #[cfg(windows)]
        {
            let tok = token.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "missing shelf auth token")
            })?;
            write_auth_frame(stream, tok, payload)
        }
    }

    /// Reads one length-prefixed request frame. On Windows, verifies the 64-byte hex auth
    /// token in constant time BEFORE allocating the payload buffer so unauthenticated
    /// connections cannot trigger large allocations.
    fn read_server_frame(stream: &mut ShelfStream, expected_token: Option<&str>) -> std::io::Result<Vec<u8>> {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr)?;
        let len = u32::from_be_bytes(hdr) as usize;
        #[cfg(unix)]
        {
            let _ = expected_token;
            if len == 0 || len > MAX_FRAME_BYTES {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid frame length"));
            }
            let mut buf = vec![0u8; len];
            stream.read_exact(&mut buf)?;
            Ok(buf)
        }
        #[cfg(windows)]
        {
            let expected = expected_token.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "missing expected shelf auth token")
            })?;
            if len <= AUTH_TOKEN_HEX_LEN || len > MAX_FRAME_BYTES + AUTH_TOKEN_HEX_LEN {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "invalid authenticated frame length"));
            }
            let mut tok = [0u8; AUTH_TOKEN_HEX_LEN];
            stream.read_exact(&mut tok)?;
            if !wz_runtime::hash::constant_time_eq(&tok, expected.as_bytes()) {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "invalid shelf auth token"));
            }
            let mut payload = vec![0u8; len - AUTH_TOKEN_HEX_LEN];
            stream.read_exact(&mut payload)?;
            Ok(payload)
        }
    }

    /// True when `meta` describes a symbolic link or (on Windows) an NTFS reparse point
    /// such as a directory junction or mount point.
    fn is_reparse_or_symlink(meta: &std::fs::Metadata) -> bool {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            meta.file_type().is_symlink() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
        }
        #[cfg(not(windows))]
        {
            meta.file_type().is_symlink()
        }
    }

    fn has_dot_or_parent_component(path: &Path) -> bool {
        path.components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    }

    fn is_safe_rel_path(rel: &str) -> bool {
        if rel.is_empty() || rel.contains('\0') {
            return false;
        }
        let mut has_normal = false;
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(_) => has_normal = true,
                _ => return false,
            }
        }
        has_normal
    }

    /// Validates that `depot_root` is a real claimed depot (matching `allowed_depot_root`
    /// when pinned) and `stage_dir` is a real, non-symlink/non-junction direct `stage-*`
    /// child of `<depot_root>/ed1/dock/` with no `..`/`.` traversal components.
    ///
    /// Called strictly BEFORE constructing [`ShelveJob`] (whose `Drop` removes `stage_dir`).
    pub(super) fn validate_stage_dir(
        depot_root: &Path,
        stage_dir: &Path,
        allowed_depot_root: Option<&Path>,
    ) -> Option<(PathBuf, PathBuf)> {
        if !depot_root.is_absolute()
            || !stage_dir.is_absolute()
            || has_dot_or_parent_component(depot_root)
            || has_dot_or_parent_component(stage_dir)
        {
            return None;
        }
        let leaf = stage_dir.file_name()?.to_str()?;
        if !leaf.starts_with("stage-")
            || leaf.len() <= "stage-".len()
            || leaf.contains('/')
            || leaf.contains('\\')
            || leaf.contains('\0')
        {
            return None;
        }
        let parent = stage_dir.parent()?;
        let canon_depot = std::fs::canonicalize(depot_root).ok()?;
        if let Some(allowed) = allowed_depot_root {
            let expected_depot = std::fs::canonicalize(allowed).unwrap_or_else(|_| allowed.to_path_buf());
            if canon_depot != expected_depot {
                return None;
            }
        }
        if whizzler_depot::inspect_root(&canon_depot) != RootState::Ready {
            return None;
        }
        let edition_dir = canon_depot.join(EDITION_AREA);
        let edition_meta = std::fs::symlink_metadata(&edition_dir).ok()?;
        if !edition_meta.is_dir() || is_reparse_or_symlink(&edition_meta) {
            return None;
        }
        let expected_dock = edition_dir.join("dock");
        let dock_meta = std::fs::symlink_metadata(&expected_dock).ok()?;
        if !dock_meta.is_dir() || is_reparse_or_symlink(&dock_meta) {
            return None;
        }
        let canon_parent = std::fs::canonicalize(parent).ok()?;
        if canon_parent != expected_dock {
            return None;
        }
        let safe_stage_dir = expected_dock.join(leaf);
        let stage_meta = std::fs::symlink_metadata(&safe_stage_dir).ok()?;
        if !stage_meta.is_dir() || is_reparse_or_symlink(&stage_meta) {
            return None;
        }
        Some((canon_depot, safe_stage_dir))
    }

    /// Owned job queued in the worker pool. Dropping it ALWAYS removes `stage_dir`.
    struct ShelveJob {
        depot_root: PathBuf,
        stage_dir: PathBuf,
        unit: StagedUnit,
        wzid_targets: Vec<(String, PathBuf)>,
        unit_id: Option<HexKey>,
        complete: bool,
        unit_iface: Option<HexKey>,
        pending_link_unit: Option<PendingLinkUnit>,
        deferred_variant: Option<DeferredVariant>,
    }

    impl Drop for ShelveJob {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.stage_dir);
        }
    }

    fn encode_shelve_payload(req: &ShelvePayload) -> Option<Vec<u8>> {
        let depot_root = req.depot_root.to_str()?;
        let stage_dir = req.stage_dir.to_str()?;
        let inputs: Vec<Value> = req.inputs.iter().map(|(k, v)| json!([k, v])).collect();
        let env: Vec<Value> = req.env.iter().map(|(k, v)| json!([k, v])).collect();
        let outputs: Vec<Value> = req
            .outputs
            .iter()
            .map(|(rel, exec)| json!({ "rel_path": rel, "executable": exec }))
            .collect();
        let wzid_targets: Vec<Value> = req
            .wzid_targets
            .iter()
            .filter_map(|(rel, orig)| Some(json!([rel, orig.to_str()?])))
            .collect();
        if wzid_targets.len() != req.wzid_targets.len() {
            return None;
        }
        let deferred_variant = match &req.deferred_variant {
            Some(dv) => Some(encode_deferred_variant_json(dv)?),
            None => None,
        };
        let pending_link_unit = match &req.pending_link_unit {
            Some(p) => Some(encode_pending_link_unit_json(p)?),
            None => None,
        };
        let val = json!({
            "op": "shelve",
            "depot_root": depot_root,
            "stage_dir": stage_dir,
            "primary": req.primary.as_str(),
            "variant": req.variant.as_str(),
            "label": req.label,
            "compile_ms": req.compile_ms,
            "inputs": inputs,
            "env": env,
            "depinfo_name": req.depinfo_name,
            "depinfo_text": req.depinfo_text,
            "stderr_text": req.stderr_text,
            "leak_needles": req.leak_needles,
            "outputs": outputs,
            "wzid_targets": wzid_targets,
            "unit_id": req.unit_id.as_ref().map(HexKey::as_str),
            "complete": req.complete,
            "unit_iface": req.unit_iface.as_ref().map(HexKey::as_str),
            "pending_link_unit": pending_link_unit,
            "deferred_variant": deferred_variant,
        });
        serde_json::to_vec(&val).ok()
    }

    fn decode_shelve_job(val: &Value, allowed_depot_root: Option<&Path>) -> Option<ShelveJob> {
        let str_field = |k: &str| val.get(k).and_then(Value::as_str);
        let raw_depot_root = PathBuf::from(str_field("depot_root")?);
        let raw_stage_dir = PathBuf::from(str_field("stage_dir")?);
        let (depot_root, stage_dir) =
            validate_stage_dir(&raw_depot_root, &raw_stage_dir, allowed_depot_root)?;

        let primary = HexKey::parse(str_field("primary")?)?;
        let variant = HexKey::parse(str_field("variant")?)?;
        let label = str_field("label")?.to_string();
        let compile_ms = val.get("compile_ms").and_then(Value::as_u64)?;
        let depinfo_name = str_field("depinfo_name")?.to_string();
        let depinfo_text = str_field("depinfo_text")?.to_string();
        let stderr_text = str_field("stderr_text")?.to_string();

        let inputs = val
            .get("inputs")?
            .as_array()?
            .iter()
            .map(|pair| {
                let arr = pair.as_array()?;
                Some((arr.first()?.as_str()?.to_string(), arr.get(1)?.as_str()?.to_string()))
            })
            .collect::<Option<Vec<_>>>()?;

        let env = val
            .get("env")?
            .as_array()?
            .iter()
            .map(|pair| {
                let arr = pair.as_array()?;
                let k = arr.first()?.as_str()?.to_string();
                let v = match arr.get(1)? {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    _ => return None,
                };
                Some((k, v))
            })
            .collect::<Option<Vec<_>>>()?;

        let leak_needles = val
            .get("leak_needles")?
            .as_array()?
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()?;

        let outputs = val
            .get("outputs")?
            .as_array()?
            .iter()
            .map(|item| {
                let rel_path = item.get("rel_path")?.as_str()?.to_string();
                if !is_safe_rel_path(&rel_path) {
                    return None;
                }
                let executable = item.get("executable")?.as_bool()?;
                let source_path = join_rel_path(&stage_dir, &rel_path);
                Some(StagedOutput { source_path, rel_path, executable })
            })
            .collect::<Option<Vec<_>>>()?;

        let wzid_targets = val
            .get("wzid_targets")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|pair| {
                        let p = pair.as_array()?;
                        let rel = p.first()?.as_str()?.to_string();
                        if !is_safe_rel_path(&rel) {
                            return None;
                        }
                        Some((rel, PathBuf::from(p.get(1)?.as_str()?)))
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .unwrap_or(Some(Vec::new()))?;
        let unit_id = match val.get("unit_id") {
            Some(Value::String(s)) => Some(HexKey::parse(s)?),
            _ => None,
        };
        let complete = val.get("complete").and_then(Value::as_bool).unwrap_or(false);
        let unit_iface = match val.get("unit_iface") {
            Some(Value::String(s)) => Some(HexKey::parse(s)?),
            _ => None,
        };
        let pending_link_unit = match val.get("pending_link_unit") {
            Some(v) if !v.is_null() => Some(decode_pending_link_unit_json(v)?),
            _ => None,
        };
        let deferred_variant = match val.get("deferred_variant") {
            Some(v) if !v.is_null() => Some(decode_deferred_variant_json(v)?),
            _ => None,
        };

        Some(ShelveJob {
            depot_root,
            stage_dir,
            unit: StagedUnit {
                primary,
                variant,
                label,
                compile_ms,
                inputs,
                env,
                depinfo_name,
                depinfo_text,
                stderr_text,
                leak_needles,
                outputs,
            },
            wzid_targets,
            unit_id,
            complete,
            unit_iface,
            pending_link_unit,
            deferred_variant,
        })
    }

    fn lower_shelf_worker_thread_priority() {
        #[cfg(target_os = "macos")]
        {
            // QOS_CLASS_UTILITY (0x11) steers background depot hashing onto Apple Silicon
            // efficiency cores so it does not preempt performance cores running `rustc`.
            const QOS_CLASS_UTILITY: u32 = 0x11;
            unsafe extern "C" {
                fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: libc::c_int) -> libc::c_int;
            }
            // SAFETY: pure thread-local QoS hint with valid Apple QoS constant.
            unsafe {
                let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            }
        }
        #[cfg(target_os = "linux")]
        {
            // Lower ONLY this worker thread's nice value (explicit kernel `tid`) so background
            // depot hashing yields CPU to active `rustc -Zthreads=N` compiles on the critical path.
            // SAFETY: `gettid` and `setpriority` on the current thread ID are always safe.
            unsafe {
                let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
                if tid != 0 {
                    let _ = libc::setpriority(libc::PRIO_PROCESS, tid, 10);
                }
            }
        }
    }

    fn shelf_pool_threads() -> usize {
        // Keep background Rust shelving at 2 threads so it overlaps I/O and hashing without
        // stealing CPU cores from active Cargo compiles.
        2
    }

    #[cfg(unix)]
    fn cc_pool_threads() -> usize {
        // Keep background C/C++ shelving to 2..=4 threads so header/object hashing overlaps
        // cleanly without stealing half the machine's P-cores from active C/Rust compiles.
        thread::available_parallelism()
            .map_or(2, |n| (n.get() / 4).clamp(2, 4))
    }

    #[cfg(unix)]
    struct CcLane {
        sender: mpsc::SyncSender<RawCcFrame>,
        workers: Vec<JoinHandle<()>>,
    }

    #[cfg(unix)]
    impl CcLane {
        fn start() -> Self {
            let (cc_tx, cc_rx) = mpsc::sync_channel::<RawCcFrame>(CC_QUEUE_CAPACITY);
            let shared_cc_rx = Arc::new(Mutex::new(cc_rx));
            let cc_cache = Arc::new(CcShelfCache::default());
            let count = cc_pool_threads();
            let mut workers = Vec::with_capacity(count);
            for idx in 0..count {
                let rx_clone = Arc::clone(&shared_cc_rx);
                let cache_clone = Arc::clone(&cc_cache);
                if let Ok(handle) = thread::Builder::new()
                    .name(format!("wz-cc-shelf-{idx}"))
                    .spawn(move || loop {
                        let next = {
                            let Ok(guard) = rx_clone.lock() else { break };
                            guard.recv()
                        };
                        let Ok(frame) = next else { break };
                        execute_cc_shelve_frame(frame, &cache_clone);
                    })
                {
                    workers.push(handle);
                }
            }
            Self { sender: cc_tx, workers }
        }

        fn drain(self) {
            drop(self.sender);
            for w in self.workers {
                let _ = w.join();
            }
        }
    }

    fn collect_deferred_wzid_identities(
        job: &ShelveJob,
        shelved: Option<&crate::rustcwrap::depot_route::ShelvedUnit>,
    ) -> Vec<(PathBuf, HexKey)> {
        let mut ids: Vec<(PathBuf, HexKey)> = Vec::with_capacity(job.wzid_targets.len());
        for (rel, orig_path) in &job.wzid_targets {
            let staged_path = join_rel_path(&job.stage_dir, rel);
            let key = shelved
                .and_then(|s| s.identities.iter().find(|(p, _)| *p == staged_path).map(|(_, k)| *k))
                .or_else(|| whizzler_depot::digest_file(&staged_path).ok().map(|(k, _)| k))
                .or_else(|| whizzler_depot::digest_file(orig_path).ok().map(|(k, _)| k));
            if let Some(sha) = key {
                ids.push((orig_path.clone(), sha));
            }
        }
        ids
    }

    fn execute_shelve_job(mut job: ShelveJob, depot: &Depot) {
        let (unit_id, complete, pending, res) = if let Some(dv) = job.deferred_variant.take() {
            match finalize_deferred_variant(&mut job.unit, &dv) {
                Some((u, c, p)) => {
                    let res = shelve_owned_staged_unit(depot, &job.unit).ok().flatten();
                    (u, c, p, res)
                }
                None => (None, false, None, None),
            }
        } else {
            let res = shelve_owned_staged_unit(depot, &job.unit).ok().flatten();
            (job.unit_id, job.complete, job.pending_link_unit.take(), res)
        };
        let ids = collect_deferred_wzid_identities(&job, res.as_ref());
        let unit_iface = job.unit_iface;
        // Remove `job.stage_dir` BEFORE writing `.wzid` sidecars! On non-CoW Unix (`ext4`),
        // unlinking the hard-linked files inside `stage_dir` decrements `st_nlink` and bumps
        // `st_ctime` on the original `target/` artifacts; writing `.wzid` afterward guarantees
        // `FileStamp::at(orig_path)` records the final, settled `ctime`.
        drop(job);
        if !ids.is_empty() {
            for (path, sha) in &ids {
                let is_lib = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("rmeta") || e.eq_ignore_ascii_case("rlib"));
                if is_lib && (unit_iface.is_some() || pending.is_some()) {
                    crate::rustcwrap::wzid::write_wzid_with_pending(
                        path,
                        sha,
                        unit_id.as_ref(),
                        complete,
                        unit_iface.as_ref(),
                        pending.as_ref(),
                    );
                } else {
                    crate::rustcwrap::wzid::write_wzid(path, sha, unit_id.as_ref(), complete);
                }
            }
        }
    }

    /// Accepts the next stream resiliently: transient `accept()` errors (`EINTR`,
    /// `ECONNABORTED`, `WSAECONNRESET`, `WouldBlock`, resource pressure) never kill the
    /// listener loop; returns `None` only when `shutdown` is observed.
    pub(super) fn accept_resilient<T>(
        shutdown: &AtomicBool,
        mut accept: impl FnMut() -> std::io::Result<T>,
        mut on_backoff: impl FnMut(),
    ) -> Option<T> {
        loop {
            if shutdown.load(Ordering::Acquire) {
                return None;
            }
            match accept() {
                Ok(stream) => return Some(stream),
                Err(err) => {
                    if shutdown.load(Ordering::Acquire) {
                        return None;
                    }
                    if !matches!(
                        err.kind(),
                        std::io::ErrorKind::Interrupted
                            | std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::ConnectionAborted
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::TimedOut
                    ) {
                        on_backoff();
                    }
                }
            }
        }
    }

    /// Non-blocking, starvation-free Rust shelve barrier tracker: each `"flush"` captures
    /// the current `next_id` watermark and hands its stream to the worker pool so the
    /// listener thread never stalls accepting `"shelve"` or `WCC1` C-shelve frames.
    struct FlushTracker {
        next_id: u64,
        pending_ids: BTreeSet<u64>,
        waiters: Vec<(u64, ShelfStream)>,
    }

    impl FlushTracker {
        fn new() -> Self {
            Self { next_id: 1, pending_ids: BTreeSet::new(), waiters: Vec::new() }
        }

        fn register_job(&mut self) -> u64 {
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            self.pending_ids.insert(id);
            id
        }

        fn complete_job(&mut self, id: u64) -> Vec<ShelfStream> {
            self.pending_ids.remove(&id);
            let min_active = self.pending_ids.first().copied().unwrap_or(u64::MAX);
            let mut ready = Vec::new();
            let mut remaining = Vec::with_capacity(self.waiters.len());
            for (target, stream) in self.waiters.drain(..) {
                if target <= min_active {
                    ready.push(stream);
                } else {
                    remaining.push((target, stream));
                }
            }
            self.waiters = remaining;
            ready
        }

        fn register_flush(&mut self, stream: ShelfStream) -> Option<ShelfStream> {
            let target = self.next_id;
            let min_active = self.pending_ids.first().copied().unwrap_or(u64::MAX);
            if target <= min_active {
                Some(stream)
            } else {
                self.waiters.push((target, stream));
                None
            }
        }

        fn drain_all_waiters(&mut self) -> Vec<ShelfStream> {
            self.waiters.drain(..).map(|(_, s)| s).collect()
        }
    }

    fn reply_drained(mut stream: ShelfStream) {
        let _ = stream.set_write_timeout(Some(DRAIN_IO_TIMEOUT));
        let _ = stream.write_all(&[ACK_DRAINED]);
        let _ = stream.flush();
    }

    fn run_listener(
        listener: ShelfListener,
        allowed_depot_root: Option<PathBuf>,
        shutdown: Arc<AtomicBool>,
    ) {
        let (tx, rx) = mpsc::sync_channel::<(u64, ShelveJob)>(QUEUE_CAPACITY);
        let shared_rx = Arc::new(Mutex::new(rx));
        let tracker = Arc::new(Mutex::new(FlushTracker::new()));
        let worker_count = shelf_pool_threads();
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let rx_clone = Arc::clone(&shared_rx);
            let tracker_clone = Arc::clone(&tracker);
            if let Ok(handle) = thread::Builder::new()
                .name(format!("wz-shelf-{idx}"))
                .spawn(move || {
                    lower_shelf_worker_thread_priority();
                    // Reuse `Depot` (and its `CloneMemo`) per worker thread so non-CoW filesystems
                    // (`ext4`, NTFS) probe `FICLONE` once instead of once per shelved crate.
                    let mut depots: std::collections::HashMap<PathBuf, Depot> = std::collections::HashMap::new();
                    loop {
                        let next = {
                            let Ok(guard) = rx_clone.lock() else { break };
                            guard.recv()
                        };
                        let Ok((job_id, job)) = next else { break };
                        let depot = depots
                            .entry(job.depot_root.clone())
                            .or_insert_with(|| Depot::at(job.depot_root.clone()));
                        execute_shelve_job(job, depot);
                        let ready = {
                            let mut guard = tracker_clone.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.complete_job(job_id)
                        };
                        for stream in ready {
                            reply_drained(stream);
                        }
                    }
                })
            {
                workers.push(handle);
            }
        }
        // Dedicated C/C++ shelving lane (Unix), started lazily on the first `"shelve_cc"` message
        // so pure-Rust builds spawn zero CC threads. Kept separate from Rust `tracker` so `flush`
        // (Rust link barriers) never stalls on C TUs, while `drain` joins both pools cleanly.
        let mut sender = Some(tx);
        #[cfg(unix)]
        let mut cc_lane: Option<CcLane> = None;
        let expected_token: Option<&str> = match &listener {
            #[cfg(unix)]
            ShelfListener::Unix(_) => None,
            #[cfg(windows)]
            ShelfListener::Tcp { auth_token, .. } => Some(auth_token.as_str()),
        };
        while let Some(mut stream) = accept_resilient(
            &shutdown,
            || listener.accept_next(),
            || thread::sleep(ACCEPT_ERR_BACKOFF),
        ) {
            let _ = stream.set_read_timeout(Some(LISTENER_IO_TIMEOUT));
            let _ = stream.set_write_timeout(Some(LISTENER_IO_TIMEOUT));
            let Ok(bytes) = read_server_frame(&mut stream, expected_token) else {
                stream.reply_error_and_finish();
                continue;
            };
            // Fast binary CC shelving path (Unix): enqueue raw `WCC1` bytes straight onto the
            // lazy worker lane with zero JSON parsing or decoding on the listener thread.
            #[cfg(unix)]
            if bytes.starts_with(CC_SHELVE_MAGIC) {
                let lane = cc_lane.get_or_insert_with(CcLane::start);
                let accepted = match lane.sender.try_send(RawCcFrame::new(bytes)) {
                    Ok(()) => true,
                    Err(mut err) => {
                        match &mut err {
                            mpsc::TrySendError::Full(f) | mpsc::TrySendError::Disconnected(f) => {
                                f.disarm();
                            }
                        }
                        false
                    }
                };
                if accepted {
                    let _ = stream.write_all(&[ACK_OK]);
                    let _ = stream.flush();
                } else {
                    stream.reply_error_and_finish();
                }
                continue;
            }
            let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
                stream.reply_error_and_finish();
                continue;
            };
            match val.get("op").and_then(Value::as_str) {
                Some("drain") => {
                    // Stop intake on both lanes, close channels, wait for every queued job to finish
                    // shelving and cleaning up its dock dir, then reply Drained.
                    shutdown.store(true, Ordering::Release);
                    drop(sender.take());
                    #[cfg(unix)]
                    let cc_to_drain = cc_lane.take();
                    for w in workers.drain(..) {
                        let _ = w.join();
                    }
                    let leftover = tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain_all_waiters();
                    for waiter in leftover {
                        reply_drained(waiter);
                    }
                    #[cfg(unix)]
                    if let Some(lane) = cc_to_drain {
                        lane.drain();
                    }
                    reply_drained(stream);
                    break;
                }
                Some("flush") => {
                    // Register a non-blocking barrier for all Rust jobs already queued before
                    // this flush (without stalling listener intake or starving behind later jobs).
                    let ready = {
                        let mut guard = tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.register_flush(stream)
                    };
                    if let Some(stream) = ready {
                        reply_drained(stream);
                    }
                }
                Some("shelve") => {
                    let Some(job) = decode_shelve_job(&val, allowed_depot_root.as_deref()) else {
                        stream.reply_error_and_finish();
                        continue;
                    };
                    let job_id = {
                        let mut guard = tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.register_job()
                    };
                    let accepted = sender.as_ref().is_some_and(|s| s.send((job_id, job)).is_ok());
                    if !accepted {
                        let ready = {
                            let mut guard = tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.complete_job(job_id)
                        };
                        for waiter in ready {
                            reply_drained(waiter);
                        }
                    }
                    if accepted {
                        let _ = stream.write_all(&[ACK_OK]);
                        let _ = stream.flush();
                    } else {
                        stream.reply_error_and_finish();
                    }
                }
                _ => {
                    stream.reply_error_and_finish();
                }
            }
        }
        drop(sender.take());
        for w in workers {
            let _ = w.join();
        }
        let leftover = tracker.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain_all_waiters();
        for waiter in leftover {
            reply_drained(waiter);
        }
        #[cfg(unix)]
        if let Some(lane) = cc_lane.take() {
            lane.drain();
        }
    }

    /// Persistent background async shelving service owned by `frontdesk`.
    pub struct ShelfWorker {
        sock_path: PathBuf,
        #[cfg(windows)]
        tcp_endpoint: (SocketAddr, String),
        shutdown: Arc<AtomicBool>,
        listener: Option<JoinHandle<()>>,
    }

    impl ShelfWorker {
        /// Starts the listener thread bound to `<run_dir>/shelf.sock` (Unix domain socket on
        /// Unix, or authenticated loopback TCP endpoint file on Windows).
        /// Returns `None` if binding or spawning fails (callers fall back to sync shelving).
        pub fn start(run_dir: &Path) -> Option<Self> {
            Self::start_inner(run_dir, None)
        }

        /// Like [`ShelfWorker::start`], additionally pinning `allowed_depot_root` so every
        /// incoming `shelve` request must target that exact depot's `ed1/dock/stage-*`.
        pub fn start_for_depot(run_dir: &Path, depot_root: &Path) -> Option<Self> {
            let pinned = std::fs::canonicalize(depot_root).unwrap_or_else(|_| depot_root.to_path_buf());
            Self::start_inner(run_dir, Some(pinned))
        }

        fn start_inner(run_dir: &Path, allowed_depot_root: Option<PathBuf>) -> Option<Self> {
            let sock_path = run_dir.join("shelf.sock");
            #[cfg(unix)]
            let listener = {
                let _ = std::fs::remove_file(&sock_path);
                let bound = UnixListener::bind(&sock_path).ok()?;
                let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
                ShelfListener::Unix(bound)
            };
            #[cfg(windows)]
            let (listener, tcp_endpoint) = {
                let bound = TcpListener::bind("127.0.0.1:0").ok()?;
                let addr = bound.local_addr().ok()?;
                let auth_token = generate_csprng_token_hex().ok()?;
                let endpoint = format!("{addr} {auth_token}\n");
                whizzler_depot::swap_in_owner_note(&sock_path, endpoint.as_bytes()).ok()?;
                (
                    ShelfListener::Tcp { listener: bound, auth_token: auth_token.clone() },
                    (addr, auth_token),
                )
            };
            let shutdown = Arc::new(AtomicBool::new(false));
            let listener_shutdown = Arc::clone(&shutdown);
            let handle = thread::Builder::new()
                .name("wz-shelf-listener".into())
                .spawn(move || run_listener(listener, allowed_depot_root, listener_shutdown))
                .ok()?;
            Some(Self {
                sock_path,
                #[cfg(windows)]
                tcp_endpoint,
                shutdown,
                listener: Some(handle),
            })
        }

        /// Path to the Unix domain socket (or Windows endpoint file) exported via
        /// `__WHIZZLER_SHELF_SOCK`.
        pub fn sock_path(&self) -> &Path {
            &self.sock_path
        }

        /// Closes intake, waits for all queued units to finish shelving and remove their
        /// dock staging directories, joins the background threads, and removes the socket
        /// or endpoint file.
        pub fn drain(mut self) {
            self.drain_inner();
        }

        fn connect_self(&self) -> std::io::Result<(ShelfStream, Option<String>)> {
            #[cfg(unix)]
            {
                connect_shelf(&self.sock_path)
            }
            #[cfg(windows)]
            {
                // Connect via the in-memory endpoint so drain still succeeds even if the
                // endpoint file was removed externally.
                let (addr, ref token) = self.tcp_endpoint;
                TcpStream::connect_timeout(&addr, CLIENT_IO_TIMEOUT).map(|s| {
                    let _ = s.set_nodelay(true);
                    (ShelfStream::Tcp(s), Some(token.clone()))
                })
            }
        }

        fn drain_inner(&mut self) {
            let Some(handle) = self.listener.take() else {
                return;
            };
            let mut drained = false;
            if let Ok((mut stream, token)) = self.connect_self() {
                let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
                let _ = stream.set_read_timeout(Some(DRAIN_IO_TIMEOUT));
                let req = br#"{"op":"drain"}"#;
                if send_client_frame(&mut stream, token.as_deref(), req).is_ok() {
                    let mut ack = [0u8; 1];
                    drained = stream.read_exact(&mut ack).is_ok() && ack[0] == ACK_DRAINED;
                }
            }
            if !drained {
                self.shutdown.store(true, Ordering::Release);
                // Best-effort wake connect so a listener blocked in `accept()` observes `shutdown`.
                let _ = self.connect_self();
            }
            let _ = handle.join();
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }

    impl Drop for ShelfWorker {
        fn drop(&mut self) {
            self.drain_inner();
        }
    }

    /// Waits for all currently queued/active shelf jobs (including deferred `.rlib.wzid`
    /// writes) to finish without shutting down the worker.
    pub fn flush_pending(sock_path: &Path) {
        let Ok((mut stream, token)) = connect_shelf(sock_path) else {
            return;
        };
        let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
        let _ = stream.set_read_timeout(Some(DRAIN_IO_TIMEOUT));
        if send_client_frame(&mut stream, token.as_deref(), br#"{"op":"flush"}"#).is_ok() {
            let mut ack = [0u8; 1];
            let _ = stream.read_exact(&mut ack);
        }
    }

    /// Sends one pre-encoded request frame over `sock_path` and waits for `ACK_OK` (`b'K'`).
    pub(crate) fn enqueue_raw_frame(sock_path: &Path, bytes: &[u8]) -> bool {
        let Ok((mut stream, token)) = connect_shelf(sock_path) else {
            return false;
        };
        let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
        let _ = stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT));
        if send_client_frame(&mut stream, token.as_deref(), bytes).is_err() {
            return false;
        }
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack).is_ok() && ack[0] == ACK_OK
    }

    /// Sends one staged shelve request over `sock_path` and waits for enqueue ACK (`b'K'`).
    /// Returns `true` ONLY when ownership of `req.stage_dir` transferred safely to the worker.
    pub fn enqueue_shelve(sock_path: &Path, req: &ShelvePayload) -> bool {
        let Some(bytes) = encode_shelve_payload(req) else {
            return false;
        };
        enqueue_raw_frame(sock_path, &bytes)
    }

    pub fn encode_detached_shelve_payload(req: &ShelvePayload) -> Option<Vec<u8>> {
        encode_shelve_payload(req)
    }

    /// Executes a detached `whizzler __shelve-staged <job_file>` job and removes its `stage_dir`.
    pub fn run_detached_shelve_job(job_file: &Path) {
        let Ok(file) = whizzler_depot::open_unfollowed(job_file) else { return };
        let mut raw = Vec::new();
        if file.take((MAX_FRAME_BYTES as u64) + 1).read_to_end(&mut raw).is_err() || raw.len() > MAX_FRAME_BYTES {
            return;
        }
        let Ok(val) = serde_json::from_slice::<Value>(&raw) else { return };
        let Some(job) = decode_shelve_job(&val, None) else { return };
        let depot = Depot::at(job.depot_root.clone());
        execute_shelve_job(job, &depot);
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use super::*;

    pub struct ShelfWorker;

    impl ShelfWorker {
        pub fn start(_run_dir: &Path) -> Option<Self> {
            None
        }

        pub fn start_for_depot(_run_dir: &Path, _depot_root: &Path) -> Option<Self> {
            None
        }

        pub fn sock_path(&self) -> &Path {
            Path::new("")
        }

        pub fn drain(self) {}
    }

    pub fn flush_pending(_sock_path: &Path) {}

    pub fn enqueue_shelve(_sock_path: &Path, _req: &ShelvePayload) -> bool {
        false
    }

    pub fn encode_detached_shelve_payload(_req: &ShelvePayload) -> Option<Vec<u8>> {
        None
    }

    pub fn run_detached_shelve_job(_job_file: &Path) {}
}

pub use imp::{
    encode_detached_shelve_payload, enqueue_shelve, flush_pending, run_detached_shelve_job, ShelfWorker,
};
#[cfg(unix)]
pub(crate) use imp::enqueue_raw_frame;

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use crate::rustcwrap::depot_route::{
        can_async_shelve, restore_hit, seek_hit, shelve_unit, try_async_shelve, Harvest, UnitKey, VariantFacts,
    };
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::route::read_handoff;
    use crate::rustcwrap::UnitJob;
    use whizzler_depot::{digest_file, Depot};

    #[test]
    fn shelf_worker_round_trip_stages_shelves_drains_and_cleans_dock_dir() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let scratch = crate::chores::burrow::scratch_den_in(&base, "shelf-worker-rt");
        let run_dir = scratch.join("run");
        let depot_root = scratch.join("depot");
        let out_dir = scratch.join("out");
        let restore_dir = scratch.join("restore");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::create_dir_all(&restore_dir).unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::at(depot_root.clone());

        let rlib = out_dir.join("libdemo-1.rlib");
        let rmeta = out_dir.join("libdemo-1.rmeta");
        let depinfo = out_dir.join("demo-1.d");
        let rlib_bytes = vec![b'R'; 128 * 1024];
        let rmeta_bytes = vec![b'M'; 32 * 1024];
        std::fs::write(&rlib, &rlib_bytes).unwrap();
        std::fs::write(&rmeta, &rmeta_bytes).unwrap();
        let depinfo_text = format!("{}: src/lib.rs\n", depinfo.display());
        std::fs::write(&depinfo, &depinfo_text).unwrap();

        let worker = ShelfWorker::start_for_depot(&run_dir, &depot_root).expect("shelf worker started");
        let sock = worker.sock_path().to_path_buf();
        assert!(sock.exists());

        let env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "llvm".into()),
            (SHELF_SOCK_ENV.into(), sock.as_os_str().to_os_string()),
        ]);
        let handoff = read_handoff(&env).unwrap();
        let line = read_rustc_line(vec![
            "--crate-name".into(),
            "demo".into(),
            "src/lib.rs".into(),
            "--crate-type".into(),
            "lib".into(),
            "--emit=dep-info,metadata,link".into(),
            "--out-dir".into(),
            out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let programs = [PathBuf::from("/nonexistent-wz/rustc")];
        let job = UnitJob {
            handoff: &handoff,
            line: &line,
            programs: &programs,
            cwd: scratch.clone(),
            base_env: &env,
            dress: Default::default(),
            relocation: Default::default(),
            krate: "demo".into(),
            engine: crate::keys::LLVM_ENGINE.into(),
            rustc_id: "r1".into(),
            target: if cfg!(windows) {
                "x86_64-pc-windows-msvc".into()
            } else {
                "aarch64-apple-darwin".into()
            },
            plugin_unit: false,
        };
        let key = UnitKey { primary: whizzler_depot::hash_of_bytes(b"async-unit-key"), complete: true };
        let variant = VariantFacts { inputs: Vec::new(), env: Vec::new(), settled: true };
        let outputs = vec![rlib.clone(), rmeta.clone()];
        let harvest = Harvest {
            key: &key,
            variant: &variant,
            depinfo_path: &depinfo,
            depinfo_text: &depinfo_text,
            stderr: b"warning: async ok\n",
            stdout: b"",
            outputs: &outputs,
            compile_ms: 17,
        };

        assert!(can_async_shelve(&job, &harvest));
        let unit_id = Some(whizzler_depot::hash_of_bytes(b"unit-id"));
        assert!(try_async_shelve(&depot, &job, &harvest, unit_id.as_ref(), true, std::slice::from_ref(&rlib)).unwrap());
        flush_pending(&sock);
        assert!(
            crate::rustcwrap::wzid::read_wzid(&rlib).is_some(),
            "flush_pending must guarantee deferred .rlib.wzid is written before linking crates key"
        );

        // Drain guarantees shelving finishes and every ed1/dock/stage-* dir is removed.
        worker.drain();
        assert!(!sock.exists(), "drain must remove shelf.sock");
        let dock_dir = depot.base().join("dock");
        if dock_dir.is_dir() {
            let leftover: Vec<_> = std::fs::read_dir(&dock_dir)
                .unwrap()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("stage-"))
                .collect();
            assert!(leftover.is_empty(), "dock stage dirs must be cleaned: {leftover:?}");
        }

        // Subsequent build gets a bit-identical depot cache hit and restore.
        let found = seek_hit(&depot, &key, &job).expect("async shelved unit must be found in depot");
        assert_eq!(found.record.label, "demo");
        assert_eq!(found.record.compile_ms, 17);
        assert_eq!(found.record.outputs.len(), 2);

        let restore_line = read_rustc_line(vec![
            "--crate-name".into(),
            "demo".into(),
            "src/lib.rs".into(),
            "--crate-type".into(),
            "lib".into(),
            "--emit=dep-info,metadata,link".into(),
            "--out-dir".into(),
            restore_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let restore_job = UnitJob { line: &restore_line, ..job };
        let restored = restore_hit(&depot, &found, &restore_job).expect("restore hit");
        assert_eq!(restored.stderr, b"warning: async ok\n");
        assert_eq!(std::fs::read(restore_dir.join("libdemo-1.rlib")).unwrap(), rlib_bytes);
        assert_eq!(std::fs::read(restore_dir.join("libdemo-1.rmeta")).unwrap(), rmeta_bytes);
        assert_eq!(
            digest_file(&restore_dir.join("libdemo-1.rlib")).unwrap().0,
            digest_file(&rlib).unwrap().0
        );

        // Build scripts, dylibs, WHIZZLER_ASYNC_SHELVE=0, and missing socket stay strictly synchronous.
        let bs_line = read_rustc_line(vec![
            "--crate-name".into(),
            "build_script_build".into(),
            "build.rs".into(),
            "--crate-type".into(),
            "bin".into(),
            "--emit=dep-info,link".into(),
            "--out-dir".into(),
            out_dir.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let bs_job = UnitJob { line: &bs_line, krate: "build_script_build".into(), ..restore_job };
        assert!(!can_async_shelve(&bs_job, &harvest), "build scripts must stay sync");

        let dylib = out_dir.join("libpm-1.dylib");
        std::fs::write(&dylib, b"dylib").unwrap();
        let dylib_outputs = vec![dylib];
        let dylib_harvest = Harvest { outputs: &dylib_outputs, ..harvest };
        let normal_job = UnitJob { line: &line, krate: "pm".into(), ..bs_job };
        assert!(!can_async_shelve(&normal_job, &dylib_harvest), "dylib outputs must stay sync");

        let disabled_env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "llvm".into()),
            (SHELF_SOCK_ENV.into(), sock.as_os_str().to_os_string()),
            (ASYNC_SHELVE_ENV.into(), "0".into()),
        ]);
        let disabled_job = UnitJob { base_env: &disabled_env, ..normal_job };
        assert!(!can_async_shelve(&disabled_job, &harvest));

        // Dead socket returns Ok(false), cleans up its dock dir, and sync shelve_unit succeeds.
        let key2 = UnitKey { primary: whizzler_depot::hash_of_bytes(b"fallback-key"), complete: true };
        let harvest2 = Harvest { key: &key2, ..harvest };
        let dead_job = UnitJob { base_env: &env, ..disabled_job };
        assert!(!try_async_shelve(&depot, &dead_job, &harvest2, None, false, &[]).unwrap());
        let shelved = shelve_unit(&depot, &dead_job, &harvest2).unwrap().expect("sync fallback stored");
        assert_eq!(shelved.identities.len(), 2);

        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn shelf_worker_handles_concurrent_enqueues_and_drains_cleanly() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let scratch = crate::chores::burrow::scratch_den_in(&base, "shelf-worker-conc");
        let run_dir = scratch.join("run");
        let depot_root = scratch.join("depot");
        std::fs::create_dir_all(&run_dir).unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::at(depot_root.clone());

        let worker = ShelfWorker::start_for_depot(&run_dir, &depot_root).expect("shelf worker started");
        let sock = worker.sock_path().to_path_buf();

        let keys: Vec<HexKey> = (0..8usize)
            .map(|i| whizzler_depot::hash_of_bytes(format!("conc-unit-{i}").as_bytes()))
            .collect();

        std::thread::scope(|s| {
            for (i, primary) in keys.iter().copied().enumerate() {
                let scratch = &scratch;
                let depot_root = &depot_root;
                let sock = &sock;
                s.spawn(move || {
                    let out_dir = scratch.join(format!("out-{i}"));
                    std::fs::create_dir_all(&out_dir).unwrap();
                    let rlib = out_dir.join(format!("libc{i}-1.rlib"));
                    let depinfo = out_dir.join(format!("c{i}-1.d"));
                    std::fs::write(&rlib, vec![b'A' + (i as u8); 16 * 1024]).unwrap();
                    let depinfo_text = format!("{}: src/lib.rs\n", depinfo.display());
                    std::fs::write(&depinfo, &depinfo_text).unwrap();

                    let env = ConductorEnv::seeded_with([
                        ("__WHIZZLER_GEN_ENGINE".into(), "llvm".into()),
                        (SHELF_SOCK_ENV.into(), sock.as_os_str().to_os_string()),
                    ]);
                    let handoff = read_handoff(&env).unwrap();
                    let line = read_rustc_line(vec![
                        "--crate-name".into(),
                        format!("c{i}"),
                        "src/lib.rs".into(),
                        "--crate-type".into(),
                        "lib".into(),
                        "--emit=dep-info,link".into(),
                        "--out-dir".into(),
                        out_dir.to_string_lossy().into_owned(),
                    ])
                    .unwrap();
                    let programs = [PathBuf::from("/nonexistent-wz/rustc")];
                    let job = UnitJob {
                        handoff: &handoff,
                        line: &line,
                        programs: &programs,
                        cwd: scratch.clone(),
                        base_env: &env,
                        dress: Default::default(),
                        relocation: Default::default(),
                        krate: format!("c{i}"),
                        engine: crate::keys::LLVM_ENGINE.into(),
                        rustc_id: "r1".into(),
                        target: if cfg!(windows) {
                            "x86_64-pc-windows-msvc".into()
                        } else {
                            "aarch64-apple-darwin".into()
                        },
                        plugin_unit: false,
                    };
                    let key = UnitKey { primary, complete: true };
                    let variant = VariantFacts { inputs: Vec::new(), env: Vec::new(), settled: true };
                    let outputs = vec![rlib];
                    let harvest = Harvest {
                        key: &key,
                        variant: &variant,
                        depinfo_path: &depinfo,
                        depinfo_text: &depinfo_text,
                        stderr: b"",
                        stdout: b"",
                        outputs: &outputs,
                        compile_ms: i as u64 + 1,
                    };
                    let d = Depot::at(depot_root.clone());
                    assert!(try_async_shelve(&d, &job, &harvest, None, false, &[]).unwrap());
                });
            }
        });

        worker.drain();
        for (i, primary) in keys.iter().enumerate() {
            let found = depot.scan_units(primary).next();
            assert!(found.is_some(), "unit c{i} must be shelved before drain() returns");
        }
        let dock_dir = depot.base().join("dock");
        if dock_dir.is_dir() {
            let leftover: Vec<_> = std::fs::read_dir(&dock_dir)
                .unwrap()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("stage-"))
                .collect();
            assert!(leftover.is_empty(), "all dock stage dirs must be removed: {leftover:?}");
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn shelf_worker_accept_loop_retries_transient_errors_until_shutdown() {
        use std::io::{Error, ErrorKind};
        use std::sync::atomic::{AtomicBool, Ordering};

        let shutdown = AtomicBool::new(false);
        let mut attempts = 0usize;
        let mut backoffs = 0usize;
        let accepted = imp::accept_resilient(
            &shutdown,
            || {
                attempts += 1;
                match attempts {
                    1 => Err(Error::new(ErrorKind::Interrupted, "EINTR")),
                    2 => Err(Error::new(ErrorKind::ConnectionAborted, "ECONNABORTED")),
                    3 => Err(Error::new(ErrorKind::ConnectionReset, "WSAECONNRESET")),
                    4 => Err(Error::other("EMFILE")),
                    _ => Ok(42usize),
                }
            },
            || backoffs += 1,
        );
        assert_eq!(accepted, Some(42));
        assert_eq!(attempts, 5);
        assert_eq!(backoffs, 1, "only non-transient errors should trigger backoff");

        shutdown.store(true, Ordering::Release);
        let after_shutdown: Option<usize> = imp::accept_resilient(
            &shutdown,
            || Err(Error::new(ErrorKind::Interrupted, "EINTR")),
            || panic!("must not backoff after shutdown"),
        );
        assert_eq!(after_shutdown, None);
    }

    #[test]
    fn shelf_worker_rejects_unsafe_stage_dir_traversal_and_preserves_outside_dirs() {
        let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
        let scratch = crate::chores::burrow::scratch_den_in(&base, "shelf-worker-stage-guard");
        let run_dir = scratch.join("run");
        let depot_root = scratch.join("depot");
        let other_depot = scratch.join("other-depot");
        let outside_dir = scratch.join("precious-outside");
        let outside_sentinel = outside_dir.join("keep.txt");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        std::fs::write(&outside_sentinel, b"must never be deleted").unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        whizzler_depot::claim_root_dir(&other_depot).unwrap();

        let dock = Depot::at(&depot_root).base().join("dock");
        let not_stage = dock.join("not-stage");
        let empty_stage_prefix = dock.join("stage-");
        let real_stage = dock.join("stage-valid-0");
        let nested_child = real_stage.join("nested");
        let other_stage = Depot::at(&other_depot).base().join("dock").join("stage-other-0");
        for d in [&not_stage, &empty_stage_prefix, &nested_child, &other_stage] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("sentinel.txt"), b"keep").unwrap();
        }

        // Direct symlink/junction check inside ed1/dock/stage-link -> outside_dir.
        let stage_link = dock.join("stage-link");
        #[cfg(unix)]
        let link_created = std::os::unix::fs::symlink(&outside_dir, &stage_link).is_ok();
        #[cfg(windows)]
        let link_created = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&stage_link)
            .arg(&outside_dir)
            .output()
            .is_ok_and(|o| o.status.success());

        let worker = ShelfWorker::start_for_depot(&run_dir, &depot_root).expect("shelf worker started");
        let sock = worker.sock_path().to_path_buf();

        let make_payload = |root: PathBuf, stage: PathBuf, outputs: Vec<(String, bool)>| ShelvePayload {
            depot_root: root,
            stage_dir: stage,
            primary: whizzler_depot::hash_of_bytes(b"guard-primary"),
            variant: whizzler_depot::hash_of_bytes(b"guard-variant"),
            label: "guard".into(),
            compile_ms: 1,
            inputs: Vec::new(),
            env: Vec::new(),
            depinfo_name: "guard.d".into(),
            depinfo_text: String::new(),
            stderr_text: String::new(),
            leak_needles: Vec::new(),
            outputs,
            wzid_targets: Vec::new(),
            unit_id: None,
            complete: false,
            unit_iface: None,
            pending_link_unit: None,
            deferred_variant: None,
        };

        // 1. Outside directory directly.
        assert!(!enqueue_shelve(&sock, &make_payload(depot_root.clone(), outside_dir.clone(), Vec::new())));
        // 2. Parent traversal out of dock.
        assert!(!enqueue_shelve(
            &sock,
            &make_payload(depot_root.clone(), dock.join("..").join("..").join("precious-outside"), Vec::new())
        ));
        assert!(!enqueue_shelve(
            &sock,
            &make_payload(depot_root.clone(), real_stage.join("..").join("not-stage"), Vec::new())
        ));
        // 3. Non-`stage-` leaf directly inside dock.
        assert!(!enqueue_shelve(&sock, &make_payload(depot_root.clone(), not_stage.clone(), Vec::new())));
        // 4. Bare `stage-` prefix with empty suffix.
        assert!(!enqueue_shelve(&sock, &make_payload(depot_root.clone(), empty_stage_prefix.clone(), Vec::new())));
        // 5. Nested grandchild under a valid stage dir.
        assert!(!enqueue_shelve(&sock, &make_payload(depot_root.clone(), nested_child.clone(), Vec::new())));
        // 6. Mismatched depot_root when pinned via `start_for_depot`.
        assert!(!enqueue_shelve(&sock, &make_payload(other_depot.clone(), other_stage.clone(), Vec::new())));
        // 7. Traversal inside `outputs[*].rel_path`.
        assert!(!enqueue_shelve(
            &sock,
            &make_payload(depot_root.clone(), real_stage.clone(), vec![("../../keep.txt".into(), false)])
        ));
        // 8. Symlink / NTFS directory junction `ed1/dock/stage-link` -> `outside_dir`.
        if link_created {
            assert!(!enqueue_shelve(&sock, &make_payload(depot_root.clone(), stage_link.clone(), Vec::new())));
            assert!(
                imp::validate_stage_dir(&depot_root, &stage_link, Some(&depot_root)).is_none(),
                "symlink/junction stage_dir must be rejected"
            );
        }

        // Wait for any background activity and drain cleanly.
        worker.drain();

        // NONE of the rejected directories or their sentinel files may have been deleted!
        assert_eq!(std::fs::read(&outside_sentinel).unwrap(), b"must never be deleted");
        for d in [&not_stage, &empty_stage_prefix, &nested_child, &other_stage] {
            assert!(d.join("sentinel.txt").is_file(), "rejected dir {} must remain intact", d.display());
        }

        if link_created {
            #[cfg(windows)]
            let _ = std::fs::remove_dir(&stage_link);
            #[cfg(unix)]
            let _ = std::fs::remove_file(&stage_link);
        }
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[cfg(windows)]
    #[test]
    fn windows_shelf_worker_publishes_loopback_endpoint_rejects_bad_auth_and_survives_aborted_conn() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let scratch = crate::chores::burrow::scratch_den_in(&std::env::temp_dir(), "shelf-worker-win-auth");
        let run_dir = scratch.join("run");
        std::fs::create_dir_all(&run_dir).unwrap();

        let worker = ShelfWorker::start(&run_dir).expect("windows shelf worker started");
        let endpoint_path = worker.sock_path().to_path_buf();
        let raw = std::fs::read(&endpoint_path).expect("endpoint file exists");
        let (addr, token) = crate::pool::wire::endpoint_of(&raw).expect("valid loopback endpoint");
        assert!(addr.ip().is_loopback());
        assert_eq!(token.len(), 64);
        assert!(token.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

        // 1. Wrong 64-byte token must be rejected with `ACK_ERR` (`b'E'`).
        let mut bad_stream = TcpStream::connect(addr).expect("connect loopback");
        let mut bad_frame = vec![b'0'; 64];
        bad_frame.extend_from_slice(br#"{"op":"drain"}"#);
        let mut wire = Vec::with_capacity(4 + bad_frame.len());
        wire.extend_from_slice(&(bad_frame.len() as u32).to_be_bytes());
        wire.extend_from_slice(&bad_frame);
        bad_stream.write_all(&wire).unwrap();
        bad_stream.flush().unwrap();
        let mut ack = [0u8; 1];
        bad_stream.read_exact(&mut ack).unwrap();
        assert_eq!(ack[0], b'E', "invalid auth token must be rejected");

        // 2. Short frame without token prefix must be rejected with `ACK_ERR` (`b'E'`).
        let mut short_stream = TcpStream::connect(addr).expect("connect loopback");
        let short_payload = br#"{"op":"drain"}"#;
        let mut short_wire = Vec::with_capacity(4 + short_payload.len());
        short_wire.extend_from_slice(&(short_payload.len() as u32).to_be_bytes());
        short_wire.extend_from_slice(short_payload);
        short_stream.write_all(&short_wire).unwrap();
        short_stream.flush().unwrap();
        let mut ack2 = [0u8; 1];
        short_stream.read_exact(&mut ack2).unwrap();
        assert_eq!(ack2[0], b'E', "unauthenticated short frame must be rejected");

        // 3. Zero-length and oversized frame headers must be rejected with `ACK_ERR` (`b'E'`).
        for bad_len in [0u32, 64u32, (16 * 1024 * 1024 + 65) as u32] {
            let mut s = TcpStream::connect(addr).expect("connect loopback");
            s.write_all(&bad_len.to_be_bytes()).unwrap();
            s.flush().unwrap();
            let mut resp = [0u8; 1];
            s.read_exact(&mut resp).unwrap();
            assert_eq!(resp[0], b'E', "bad frame length {bad_len} must be rejected");
        }

        // 4. Abruptly dropped TCP connection must NOT kill the listener thread.
        drop(TcpStream::connect(addr).expect("connect and drop immediately"));
        // Listener still responds cleanly to an authenticated `flush` afterwards.
        flush_pending(&endpoint_path);

        // 5. Worker must still drain cleanly even if the endpoint file was removed externally.
        std::fs::remove_file(&endpoint_path).unwrap();
        worker.drain();
        assert!(!endpoint_path.exists(), "drain must remove endpoint file");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[cfg(windows)]
    #[test]
    fn windows_shelf_worker_ntfs_move_in_place_avoids_second_dock_copy() {
        let scratch = crate::chores::burrow::scratch_den_in(&std::env::temp_dir(), "shelf-worker-ntfs-single-write");
        let run_dir = scratch.join("run");
        let depot_root = scratch.join("depot");
        let out_dir = scratch.join("out");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::at(depot_root.clone());

        let rlib = out_dir.join("libntfsdemo-1.rlib");
        let rlib_bytes = vec![b'W'; 256 * 1024];
        std::fs::write(&rlib, &rlib_bytes).unwrap();
        let rlib_key = digest_file(&rlib).unwrap().0;

        // Small (< 4 KiB) output always takes the bare move-in-place path even with default LZ4 packing.
        let rmeta = out_dir.join("libntfsdemo-1.rmeta");
        let rmeta_bytes = vec![b'M'; 2048];
        std::fs::write(&rmeta, &rmeta_bytes).unwrap();
        let rmeta_key = digest_file(&rmeta).unwrap().0;

        // Stage into `ed1/dock/stage-*` via `duplicate_into` exactly like `try_async_shelve`,
        // and capture the staged NTFS file identity before handing it off to `ShelfWorker`.
        let stage_dir = depot.base().join("dock").join("stage-ntfs-inode-0");
        whizzler_depot::mint_owner_dirs(&stage_dir).unwrap();
        let staged_rlib = stage_dir.join("libntfsdemo-1.rlib");
        let _dup_rlib = whizzler_depot::duplicate_into(&rlib, &staged_rlib).unwrap();
        let staged_rmeta = stage_dir.join("libntfsdemo-1.rmeta");
        let dup = whizzler_depot::duplicate_into(&rmeta, &staged_rmeta).unwrap();
        let staged_stamp = whizzler_depot::InodeStamp::at(&staged_rmeta).unwrap();

        let worker = ShelfWorker::start_for_depot(&run_dir, &depot_root).expect("windows shelf worker");
        let sock = worker.sock_path().to_path_buf();
        let primary = whizzler_depot::hash_of_bytes(b"ntfs-single-write");
        let payload = ShelvePayload {
            depot_root: depot.root().to_path_buf(),
            stage_dir: stage_dir.clone(),
            primary,
            variant: whizzler_depot::hash_of_bytes(b"ntfs-single-write-v"),
            label: "ntfsdemo".into(),
            compile_ms: 9,
            inputs: Vec::new(),
            env: Vec::new(),
            depinfo_name: "ntfsdemo-1.d".into(),
            depinfo_text: "ntfsdemo-1.d: src/lib.rs\n".into(),
            stderr_text: String::new(),
            leak_needles: vec!["/never/present/workspace".into()],
            outputs: vec![("libntfsdemo-1.rlib".into(), false), ("libntfsdemo-1.rmeta".into(), false)],
            wzid_targets: vec![("libntfsdemo-1.rlib".into(), rlib.clone())],
            unit_id: Some(whizzler_depot::hash_of_bytes(b"ntfs-unit-id")),
            complete: true,
            unit_iface: None,
            pending_link_unit: None,
            deferred_variant: None,
        };

        assert!(enqueue_shelve(&sock, &payload), "authenticated NTFS shelve must be accepted");
        worker.drain();

        // Stage dir must be removed, deferred `.wzid` written, and objects intact (packed or bare).
        assert!(!stage_dir.exists(), "stage_dir must be removed by shelf worker");
        assert!(crate::rustcwrap::wzid::read_wzid(&rlib).is_some(), "deferred .rlib.wzid must be written");
        assert_eq!(depot.read_object(&rlib_key, Some(rlib_bytes.len() as u64)).unwrap(), rlib_bytes);

        let bare_path = depot.bare_path(&rmeta_key);
        assert_eq!(std::fs::read(&bare_path).unwrap(), rmeta_bytes);

        if dup == whizzler_depot::Duplication::Copied {
            let bare_stamp = whizzler_depot::InodeStamp::at(&bare_path).unwrap();
            assert_eq!(
                (bare_stamp.dev, bare_stamp.ino),
                (staged_stamp.dev, staged_stamp.ino),
                "Windows NTFS async shelving must move staged bare inode directly into ed1/bare with zero second file write"
            );
        }
        assert!(depot.scan_units(&primary).next().is_some(), "unit ledger record must be stored");
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[cfg(windows)]
    #[test]
    fn windows_write_auth_frame_coalesces_into_single_write_call() {
        use std::io::Write;

        struct CountingWriter {
            writes: usize,
            buf: Vec<u8>,
        }
        impl Write for CountingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let token = "a".repeat(64);
        let payload = br#"{"op":"flush"}"#;
        let mut writer = CountingWriter { writes: 0, buf: Vec::new() };
        imp::write_auth_frame(&mut writer, &token, payload).unwrap();
        assert_eq!(writer.writes, 1, "write_auth_frame must coalesce header, token, and payload into one write");
        let expected_len = (64 + payload.len()) as u32;
        assert_eq!(&writer.buf[..4], &expected_len.to_be_bytes());
        assert_eq!(&writer.buf[4..68], token.as_bytes());
        assert_eq!(&writer.buf[68..], payload);

        // Wrong token length must fail cleanly without writing anything.
        let mut writer2 = CountingWriter { writes: 0, buf: Vec::new() };
        assert!(imp::write_auth_frame(&mut writer2, "short", payload).is_err());
        assert_eq!(writer2.writes, 0);
    }
}
