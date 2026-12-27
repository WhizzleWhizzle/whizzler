//! Persistent frontdesk async depot-shelving worker (TS-1574).
//!
//! Runs a listener thread inside `frontdesk` backed by a bounded queue and a small fixed
//! pool of worker threads. On Unix, the listener binds an owner-private Unix domain socket
//! (`0600`). On Windows, it binds a loopback TCP socket (`127.0.0.1:0`, `TCP_NODELAY`) and
//! atomically publishes `127.0.0.1:<port> <token>\n` with a 256-bit OS CSPRNG token
//! (`BCryptGenRandom`), mirroring `whizzlerd-v2`'s endpoint format.
//!
//! `rustcwrap` synchronously stages compiled crate outputs into
//! `$depot/ed1/dock/stage-<pid>-<seq>/` (via APFS `clonefile` on macOS, `FICLONE`/copy
//! fallback elsewhere), writes tiny `.rmeta.wzid` sidecars synchronously, and sends a
//! length-prefixed JSON `Shelve` message over `__WHIZZLER_SHELF_SOCK` (prefixed with the
//! 64-byte hex auth token on Windows, verified in constant time). Once the worker ACKs
//! (`b'K'`), ownership of `stage_dir` transfers to the worker, which ingests the staged
//! files into the depot and always removes `stage_dir` on completion or error.
//!
//! `frontdesk` calls [`ShelfWorker::drain`] right after child `cargo` finishes and strictly
//! before whole-tree `cast` recording and `drop(rundir)`.

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
#[cfg(any(unix, windows))]
use crate::rustcwrap::depot_route::{StagedOutput, StagedUnit};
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
    /// right after single-pass `shelve_staged_unit` completes (avoiding double-hashing `.rlib`).
    pub wzid_targets: Vec<(String, PathBuf)>,
    pub unit_id: Option<HexKey>,
    pub complete: bool,
}

#[cfg(any(unix, windows))]
mod imp {
    use super::*;
    use std::io::{Read, Write};
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(unix)]
    use std::os::unix::net::{UnixListener, UnixStream};
    #[cfg(windows)]
    use std::net::{TcpListener, TcpStream};
    use std::sync::{mpsc, Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use serde_json::{json, Value};
    use whizzler_depot::Depot;

    #[cfg(unix)]
    use crate::nativecc::async_shelve::{
        execute_cc_shelve_frame, CcShelfCache, RawCcFrame, CC_SHELVE_MAGIC,
    };
    use crate::rustcwrap::depot_route::shelve_staged_unit;

    const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
    #[cfg(windows)]
    const AUTH_TOKEN_HEX_LEN: usize = 64;
    const QUEUE_CAPACITY: usize = 64;
    #[cfg(unix)]
    const CC_QUEUE_CAPACITY: usize = 512;
    const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(5);
    const LISTENER_IO_TIMEOUT: Duration = Duration::from_secs(2);
    const DRAIN_IO_TIMEOUT: Duration = Duration::from_secs(120);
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

    #[cfg(windows)]
    fn write_auth_frame(stream: &mut ShelfStream, token: &str, payload: &[u8]) -> std::io::Result<()> {
        if token.len() != AUTH_TOKEN_HEX_LEN {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid auth token length"));
        }
        let total = AUTH_TOKEN_HEX_LEN
            .checked_add(payload.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        let len = u32::try_from(total)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        stream.write_all(&len.to_be_bytes())?;
        stream.write_all(token.as_bytes())?;
        stream.write_all(payload)?;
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
            let raw = std::fs::read(sock_path)?;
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

    fn read_server_frame(stream: &mut ShelfStream, expected_token: Option<&str>) -> std::io::Result<Vec<u8>> {
        let max_len = {
            #[cfg(windows)]
            {
                MAX_FRAME_BYTES + AUTH_TOKEN_HEX_LEN
            }
            #[cfg(unix)]
            {
                MAX_FRAME_BYTES
            }
        };
        let bytes = read_frame_capped(stream, max_len)?;
        #[cfg(unix)]
        {
            let _ = expected_token;
            Ok(bytes)
        }
        #[cfg(windows)]
        {
            let expected = expected_token.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "missing expected shelf auth token")
            })?;
            if bytes.len() <= AUTH_TOKEN_HEX_LEN {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "missing auth token prefix"));
            }
            let (tok, payload) = bytes.split_at(AUTH_TOKEN_HEX_LEN);
            if !wz_runtime::hash::constant_time_eq(tok, expected.as_bytes()) {
                return Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "invalid shelf auth token"));
            }
            Ok(payload.to_vec())
        }
    }

    /// Owned job queued in the worker pool. Dropping it ALWAYS removes `stage_dir`.
    struct ShelveJob {
        depot_root: PathBuf,
        stage_dir: PathBuf,
        unit: StagedUnit,
        wzid_targets: Vec<(String, PathBuf)>,
        unit_id: Option<HexKey>,
        complete: bool,
    }

    impl Drop for ShelveJob {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.stage_dir);
        }
    }

    #[cfg(unix)]
    fn write_frame(stream: &mut impl Write, payload: &[u8]) -> std::io::Result<()> {
        let len = u32::try_from(payload.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        stream.write_all(&len.to_be_bytes())?;
        stream.write_all(payload)?;
        stream.flush()
    }

    fn read_frame_capped(stream: &mut impl Read, max_len: usize) -> std::io::Result<Vec<u8>> {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr)?;
        let len = u32::from_be_bytes(hdr) as usize;
        if len == 0 || len > max_len {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid frame length"));
        }
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf)?;
        Ok(buf)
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
        });
        serde_json::to_vec(&val).ok()
    }

    fn decode_shelve_job(val: &Value) -> Option<ShelveJob> {
        let str_field = |k: &str| val.get(k).and_then(Value::as_str);
        let depot_root = PathBuf::from(str_field("depot_root")?);
        let stage_dir = PathBuf::from(str_field("stage_dir")?);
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
                let executable = item.get("executable")?.as_bool()?;
                let source_path = stage_dir.join(&rel_path);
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
                        Some((p.first()?.as_str()?.to_string(), PathBuf::from(p.get(1)?.as_str()?)))
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .unwrap_or(Some(Vec::new()))?;
        let unit_id = match val.get("unit_id") {
            Some(Value::String(s)) => Some(HexKey::parse(s)?),
            _ => None,
        };
        let complete = val.get("complete").and_then(Value::as_bool).unwrap_or(false);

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
        })
    }

    fn shelf_pool_threads() -> usize {
        // Keep background Rust shelving at 2 threads so it overlaps I/O and hashing without
        // stealing CPU cores from active Cargo compiles.
        2
    }

    #[cfg(unix)]
    fn cc_pool_threads() -> usize {
        // C/C++ builds (e.g. aws-lc-sys, jemalloc-sys) emit hundreds of small `.o` files in
        // parallel; scale the lazy CC shelving lane to 4..=8 threads so `drain()` never
        // bottlenecks on 2 threads after Cargo finishes.
        thread::available_parallelism()
            .map_or(4, |n| (n.get() / 2).clamp(4, 8))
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

    fn write_deferred_wzids(
        job: &ShelveJob,
        shelved: Option<&crate::rustcwrap::depot_route::ShelvedUnit>,
    ) {
        if job.wzid_targets.is_empty() {
            return;
        }
        let mut ids: Vec<(PathBuf, HexKey)> = Vec::with_capacity(job.wzid_targets.len());
        for (rel, orig_path) in &job.wzid_targets {
            let staged_path = job.stage_dir.join(rel);
            let key = shelved
                .and_then(|s| s.identities.iter().find(|(p, _)| *p == staged_path).map(|(_, k)| *k))
                .or_else(|| whizzler_depot::digest_file(&staged_path).ok().map(|(k, _)| k));
            if let Some(sha) = key {
                ids.push((orig_path.clone(), sha));
            }
        }
        crate::rustcwrap::postunit::record_ids(&ids, job.unit_id.as_ref(), job.complete);
    }

    fn run_listener(listener: ShelfListener) {
        let (tx, rx) = mpsc::sync_channel::<ShelveJob>(QUEUE_CAPACITY);
        let shared_rx = Arc::new(Mutex::new(rx));
        let in_flight = Arc::new((Mutex::new(0usize), Condvar::new()));
        let worker_count = shelf_pool_threads();
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let rx_clone = Arc::clone(&shared_rx);
            let flight_clone = Arc::clone(&in_flight);
            if let Ok(handle) = thread::Builder::new()
                .name(format!("wz-shelf-{idx}"))
                .spawn(move || loop {
                    let next = {
                        let Ok(guard) = rx_clone.lock() else { break };
                        guard.recv()
                    };
                    let Ok(job) = next else { break };
                    let depot = Depot::at(job.depot_root.clone());
                    let res = shelve_staged_unit(&depot, &job.unit);
                    write_deferred_wzids(&job, res.ok().flatten().as_ref());
                    // Dropping `job` here removes `job.stage_dir` unconditionally.
                    drop(job);
                    let (lock, cvar) = &*flight_clone;
                    let mut count = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        cvar.notify_all();
                    }
                })
            {
                workers.push(handle);
            }
        }
        // Dedicated C/C++ shelving lane (Unix), started lazily on the first `"shelve_cc"` message
        // so pure-Rust builds spawn zero CC threads. Kept separate from Rust `in_flight` so `flush`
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
        let accept_next = |listener: &ShelfListener| -> Option<ShelfStream> {
            match listener {
                #[cfg(unix)]
                ShelfListener::Unix(l) => l.accept().ok().map(|(s, _)| ShelfStream::Unix(s)),
                #[cfg(windows)]
                ShelfListener::Tcp { listener: l, .. } => l.accept().ok().map(|(s, _)| {
                    let _ = s.set_nodelay(true);
                    ShelfStream::Tcp(s)
                }),
            }
        };
        while let Some(mut stream) = accept_next(&listener) {
            let _ = stream.set_read_timeout(Some(LISTENER_IO_TIMEOUT));
            let _ = stream.set_write_timeout(Some(LISTENER_IO_TIMEOUT));
            let Ok(bytes) = read_server_frame(&mut stream, expected_token) else {
                let _ = stream.write_all(&[ACK_ERR]);
                let _ = stream.flush();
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
                let _ = stream.write_all(&[if accepted { ACK_OK } else { ACK_ERR }]);
                let _ = stream.flush();
                continue;
            }
            let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
                let _ = stream.write_all(&[ACK_ERR]);
                let _ = stream.flush();
                continue;
            };
            match val.get("op").and_then(Value::as_str) {
                Some("drain") => {
                    // Stop intake on both lanes, close channels, wait for every queued job to finish
                    // shelving and cleaning up its dock dir, then reply Drained.
                    drop(sender.take());
                    #[cfg(unix)]
                    let cc_to_drain = cc_lane.take();
                    for w in workers.drain(..) {
                        let _ = w.join();
                    }
                    #[cfg(unix)]
                    if let Some(lane) = cc_to_drain {
                        lane.drain();
                    }
                    let _ = stream.set_write_timeout(Some(DRAIN_IO_TIMEOUT));
                    let _ = stream.write_all(&[ACK_DRAINED]);
                    let _ = stream.flush();
                    break;
                }
                Some("flush") => {
                    // Wait for all currently queued/active Rust jobs to finish (including
                    // deferred `.rlib.wzid` writes) without stopping the worker pool.
                    let (lock, cvar) = &*in_flight;
                    let mut count = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    while *count > 0 {
                        count = cvar
                            .wait(count)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    drop(count);
                    let _ = stream.set_write_timeout(Some(DRAIN_IO_TIMEOUT));
                    let _ = stream.write_all(&[ACK_DRAINED]);
                    let _ = stream.flush();
                }
                Some("shelve") => {
                    let Some(job) = decode_shelve_job(&val) else {
                        let _ = stream.write_all(&[ACK_ERR]);
                        let _ = stream.flush();
                        continue;
                    };
                    let (lock, cvar) = &*in_flight;
                    {
                        let mut count = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        *count += 1;
                    }
                    let accepted = sender.as_ref().is_some_and(|s| s.send(job).is_ok());
                    if !accepted {
                        let mut count = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            cvar.notify_all();
                        }
                    }
                    let _ = stream.write_all(&[if accepted { ACK_OK } else { ACK_ERR }]);
                    let _ = stream.flush();
                }
                _ => {
                    let _ = stream.write_all(&[ACK_ERR]);
                    let _ = stream.flush();
                }
            }
        }
        drop(sender.take());
        for w in workers {
            let _ = w.join();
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
        tcp_endpoint: (std::net::SocketAddr, String),
        listener: Option<JoinHandle<()>>,
    }

    impl ShelfWorker {
        /// Starts the listener thread bound to `<run_dir>/shelf.sock` (Unix domain socket on
        /// Unix, or authenticated loopback TCP endpoint file on Windows).
        /// Returns `None` if binding or spawning fails (callers fall back to sync shelving).
        pub fn start(run_dir: &Path) -> Option<Self> {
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
                let endpoint = format!("{} {auth_token}\n", addr);
                whizzler_depot::swap_in_owner_note(&sock_path, endpoint.as_bytes()).ok()?;
                (ShelfListener::Tcp { listener: bound, auth_token: auth_token.clone() }, (addr, auth_token))
            };
            let handle = thread::Builder::new()
                .name("wz-shelf-listener".into())
                .spawn(move || run_listener(listener))
                .ok()?;
            Some(Self {
                sock_path,
                #[cfg(windows)]
                tcp_endpoint,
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

        fn drain_inner(&mut self) {
            let Some(handle) = self.listener.take() else {
                return;
            };
            let connected = {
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
            };
            if let Ok((mut stream, token)) = connected {
                let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
                let _ = stream.set_read_timeout(Some(DRAIN_IO_TIMEOUT));
                let req = br#"{"op":"drain"}"#;
                if send_client_frame(&mut stream, token.as_deref(), req).is_ok() {
                    let mut ack = [0u8; 1];
                    let _ = stream.read_exact(&mut ack);
                }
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
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use super::*;

    pub struct ShelfWorker;

    impl ShelfWorker {
        pub fn start(_run_dir: &Path) -> Option<Self> {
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
}

pub use imp::{enqueue_shelve, flush_pending, ShelfWorker};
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

        let worker = ShelfWorker::start(&run_dir).expect("shelf worker started");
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
            target: "aarch64-apple-darwin".into(),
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

        let worker = ShelfWorker::start(&run_dir).expect("shelf worker started");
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
                        target: "aarch64-apple-darwin".into(),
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

    #[cfg(windows)]
    #[test]
    fn windows_shelf_worker_publishes_loopback_endpoint_and_rejects_bad_auth() {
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

        // Wrong 64-byte token must be rejected with `ACK_ERR` (`b'E'`).
        let mut bad_stream = TcpStream::connect(addr).expect("connect loopback");
        let mut bad_frame = vec![b'0'; 64];
        bad_frame.extend_from_slice(br#"{"op":"drain"}"#);
        let len = (bad_frame.len() as u32).to_be_bytes();
        bad_stream.write_all(&len).unwrap();
        bad_stream.write_all(&bad_frame).unwrap();
        bad_stream.flush().unwrap();
        let mut ack = [0u8; 1];
        bad_stream.read_exact(&mut ack).unwrap();
        assert_eq!(ack[0], b'E', "invalid auth token must be rejected");

        // Short frame without token prefix must also be rejected with `ACK_ERR` (`b'E'`).
        let mut short_stream = TcpStream::connect(addr).expect("connect loopback");
        let short_payload = br#"{"op":"drain"}"#;
        short_stream.write_all(&(short_payload.len() as u32).to_be_bytes()).unwrap();
        short_stream.write_all(short_payload).unwrap();
        short_stream.flush().unwrap();
        let mut ack2 = [0u8; 1];
        short_stream.read_exact(&mut ack2).unwrap();
        assert_eq!(ack2[0], b'E', "unauthenticated short frame must be rejected");

        // Worker must still drain cleanly even if the endpoint file was removed externally.
        std::fs::remove_file(&endpoint_path).unwrap();
        worker.drain();
        assert!(!endpoint_path.exists(), "drain must remove endpoint file");
        let _ = std::fs::remove_dir_all(&scratch);
    }
}
