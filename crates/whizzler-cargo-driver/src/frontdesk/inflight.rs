//! Frontdesk in-flight background `.rlib` coordinator for early binary & proc-macro start.
//!
//! Keeps 100% stock Cargo and stock `rustc`:
//! - For eligible cold `-O0` pipelined `rlib` crates, `rustcwrap` asks this coordinator
//!   (over an owner-private Unix socket at `RunDir/inflight.sock`) to spawn `rustc` as a
//!   direct child of `frontdesk` (never an orphan) with `__WHIZZLER_EARLY_RLIB_ATOMIC=1`.
//! - The coordinator streams `rustc` stderr lines live back to `rustcwrap` (and thus Cargo)
//!   until `rustc` emits its `.rmeta` artifact notification (with `.d` dep-info already on
//!   disk). It then atomically writes a tiny valid `ar` placeholder `.rlib` containing a
//!   `__wz_pending` pointer to the `.rmeta`, notifies `rustcwrap` to return exit `0` to
//!   Cargo immediately, and continues driving `rustc` to completion in the background.
//! - Stock Cargo immediately launches downstream linking units (final binaries like `rg`
//!   and `hx`, and proc-macros like `serde_derive`) which read metadata from the placeholder
//!   via `wz-mir`'s `EarlyRlibMetadataLoader` and overlap their entire frontend + codegen
//!   with the upstream library's deferred body checks and machine codegen.
//! - Before linking, `WzCodegenBackend::link` queries `wait_rlibs` over `inflight.sock`
//!   for every direct and transitive `.rlib`, failing closed if any background crate failed.
//! - On completion, the background thread refreshes any Cargo-uplifted hard-link, wakes
//!   link waiters immediately, and submits the real `.rlib` to `ShelfWorker` off-path.

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// Magic bytes inside the `__wz_pending` `ar` member of a placeholder `.rlib`.
pub const PLACEHOLDER_MAGIC: &[u8] = b"WZPENDr1\n";
/// Prefix of any placeholder `.rlib` file on disk (`!<arch>\n__wz_pending`).
pub const PLACEHOLDER_AR_PREFIX: &[u8] = b"!<arch>\n__wz_pending";

/// Returns `true` when early binary/proc-macro start is enabled on this host and env.
pub fn early_start_enabled(env: &ConductorEnv, cargo_words: &[std::ffi::OsString]) -> bool {
    if !cfg!(unix) {
        return false;
    }
    if !wz_runtime::conductor::env_registry::default_on_flag_is_on(env.get(names::EARLY_START)) {
        return false;
    }
    // Disable when the user requested machine-readable Cargo JSON messages so post-.rmeta
    // warning replay never diverges from Cargo's JSON wrapper envelope.
    !cargo_words.iter().any(|w| {
        let s = w.to_string_lossy();
        s.starts_with("--message-format=json") || s == "json" || s.starts_with("json-")
    })
}

/// Returns `true` when `path` currently holds a Whizzler pending placeholder `.rlib`.
pub fn is_placeholder_rlib(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() >= 4096 || meta.len() < PLACEHOLDER_AR_PREFIX.len() as u64 {
        return false;
    }
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 32];
    let Ok(n) = std::io::Read::read(&mut f, &mut head) else {
        return false;
    };
    n >= PLACEHOLDER_AR_PREFIX.len() && &head[..PLACEHOLDER_AR_PREFIX.len()] == PLACEHOLDER_AR_PREFIX
}

/// Builds a tiny valid Unix `ar` archive containing only a `__wz_pending` member that
/// points `wz-mir`'s `EarlyRlibMetadataLoader` to `rmeta_path`.
pub fn encode_placeholder_rlib(rmeta_path: &Path) -> Vec<u8> {
    let mut payload = Vec::with_capacity(PLACEHOLDER_MAGIC.len() + rmeta_path.as_os_str().len() + 2);
    payload.extend_from_slice(PLACEHOLDER_MAGIC);
    payload.extend_from_slice(rmeta_path.to_string_lossy().as_bytes());
    payload.push(b'\n');

    let header = format!(
        "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
        "__wz_pending",
        0,
        0,
        0,
        100644,
        payload.len()
    );
    debug_assert_eq!(header.len(), 60);
    let mut ar = Vec::with_capacity(8 + 60 + payload.len() + 1);
    ar.extend_from_slice(b"!<arch>\n");
    ar.extend_from_slice(header.as_bytes());
    ar.extend_from_slice(&payload);
    if payload.len() % 2 == 1 {
        ar.push(b'\n');
    }
    ar
}

static PH_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Atomically publishes a placeholder `.rlib` at `rlib_path` pointing to `rmeta_path`
/// only if `rlib_path` does not already exist, returning its `(dev, ino)` stamp (on Unix)
/// so any Cargo-uplifted hard-link can be detected.
///
/// Uses `hard_link` from a sibling temporary file (POSIX `link(2)` is atomic and fails
/// with `AlreadyExists` rather than overwriting) so a fast crate (such as a thin re-export
/// facade like `grep`) whose background `rustc` already renamed the real `.rlib` into place
/// before the coordinator read `.rmeta` from stderr can never have its real `.rlib` clobbered.
pub fn write_placeholder_rlib_atomic(rlib_path: &Path, rmeta_path: &Path) -> std::io::Result<Option<(u64, u64)>> {
    let bytes = encode_placeholder_rlib(rmeta_path);
    let seq = PH_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!(
        ".wz-ph-{}-{}-{seq}.rlib",
        std::process::id(),
        crate::session::epoch_micros()
    );
    let parent = rlib_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(tmp_name);
    std::fs::write(&tmp, &bytes)?;
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        std::fs::symlink_metadata(&tmp).ok().map(|m| (m.dev(), m.ino()))
    };
    #[cfg(not(unix))]
    let ino = None;
    let link_res = std::fs::hard_link(&tmp, rlib_path);
    let _ = std::fs::remove_file(&tmp);
    link_res?;
    Ok(ino)
}

/// Summary returned by [`InflightCoordinator::drain`] after Cargo exits.
#[derive(Debug, Default)]
pub struct InflightDrainSummary {
    pub any_failed: bool,
    pub observed_timings: Vec<(String, u64)>,
}

/// Self-contained post-handoff depot shelving specification attached by `rustcwrap` right
/// after `.rmeta` + `.d` are written so `InflightCoordinator` can stage and submit the
/// finished `.rlib` to `ShelfWorker` off the critical path.
#[derive(Clone, Debug)]
pub struct DeferredBackgroundShelve {
    pub depot_root: PathBuf,
    pub shelf_sock: PathBuf,
    pub out_dir: PathBuf,
    pub primary_hex: String,
    pub label: String,
    pub depinfo_name: String,
    pub depinfo_text: String,
    pub env_tracked: Vec<(String, Option<String>)>,
    pub leak_needles: Vec<String>,
    pub template_pairs: Vec<(String, String)>,
    pub relocated: bool,
    pub deferred_variant: crate::rustcwrap::staged_shelve::DeferredVariant,
    pub rmeta_path: PathBuf,
    pub rlib_path: PathBuf,
    pub rmeta_sha_hex: Option<String>,
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::cmp::Reverse;
    use std::collections::{HashMap, HashSet};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use serde_json::{json, Value};

    use crate::budget::critpath::SchedShm;
    use crate::frontdesk::shelf_worker::{enqueue_shelve, ShelvePayload};
    use crate::rustcwrap::staged_shelve::{
        decode_deferred_variant_json, encode_deferred_variant_json,
    };
    use crate::rustcwrap::wzid;

    const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
    const WAIT_TIMEOUT: Duration = Duration::from_secs(180);
    const ACCEPT_BACKOFF: Duration = Duration::from_millis(5);
    const SHELVE_ATTACH_TIMEOUT: Duration = Duration::from_millis(500);

    pub const TAG_STDERR: u8 = b'E';
    pub const TAG_STDOUT: u8 = b'O';
    pub const TAG_HANDED_OFF: u8 = b'H';
    pub const TAG_FINISHED: u8 = b'F';
    pub const TAG_SHELVE_ATTACH: u8 = b'S';
    pub const TAG_SHELVE_NONE: u8 = b'N';

    struct SeatWaiter {
        tier: u8,
        b_level: u32,
        seq: u64,
        enqueued_at: Instant,
        pid: u32,
        stream: UnixStream,
    }

    impl SeatWaiter {
        /// Effective priority with delayed anti-starvation aging (`+3` per ms after 700 ms
        /// waited) so `syn`/`serde_derive`/`icu_*` are never preempted in the early burst
        /// while multi-hop medium chains (`futures_core -> futures_task -> futures_util`)
        /// never accumulate multi-second queue waits.
        fn priority_key(&self, now: Instant) -> (u32, u8, Reverse<u64>) {
            let waited_ms = now
                .saturating_duration_since(self.enqueued_at)
                .as_millis()
                .min(50_000) as u32;
            let excess = waited_ms.saturating_sub(700);
            let aged = self.b_level.saturating_add(excess.saturating_mul(3));
            (aged, self.tier, Reverse(self.seq))
        }
    }

    /// Zero-thread critical-path priority admission gate capping concurrent compilers to
    /// `max_seats` (when `max_seats > 0`, i.e., when Cargo's `-j` was widened), with
    /// wait-time aging to prevent leaf starvation and gentle P-core reserve for Spine units.
    struct PrioritySeatGate {
        max_seats: usize,
        next_token: u64,
        next_seq: u64,
        active: HashMap<u64, (u32, u8)>,
        waiters: Vec<SeatWaiter>,
    }

    impl PrioritySeatGate {
        fn new(max_seats: usize) -> Self {
            Self {
                max_seats,
                next_token: 1,
                next_seq: 1,
                active: HashMap::new(),
                waiters: Vec::new(),
            }
        }

        fn active_spines(&self) -> usize {
            self.active.values().filter(|&&(_, t)| t >= 2).count()
        }

        fn can_admit(&self, tier: u8) -> bool {
            if self.max_seats == 0 {
                return true;
            }
            let spines = self.active_spines();
            if tier >= 2 {
                // Spine units never wait behind off-path leaves; keep bounded only against
                // pathological bursts beyond `max_seats + 4`.
                self.active.len() < self.max_seats.saturating_add(4)
            } else {
                // Reserve 2 seats per active Spine (capped at 4, floor `max_seats / 2`)
                // so critical-path frontends (`syn`, `serde_derive`, `helix_lsp_types`)
                // get uncontended P-cores without starving mid-tier chains (`errno`,
                // `rustix`, `synstructure`).
                let reserve = spines.min(2).saturating_mul(2);
                let cap = self
                    .max_seats
                    .saturating_sub(reserve)
                    .max((self.max_seats / 2).max(1));
                self.active.len() < cap
            }
        }

        fn sweep_dead_holders(&mut self) {
            self.active.retain(|_, &mut (pid, _)| {
                if pid == 0 {
                    return true;
                }
                // SAFETY: `kill(pid, 0)` checks process liveness without delivering a signal.
                let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
                rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
            });
        }

        fn best_admittable_waiter_idx(&self, now: Instant) -> Option<usize> {
            self.waiters
                .iter()
                .enumerate()
                .filter(|(_, w)| self.can_admit(w.tier))
                .max_by_key(|(_, w)| w.priority_key(now))
                .map(|(i, _)| i)
        }

        fn acquire(&mut self, tier: u8, b_level: u32, pid: u32, mut stream: UnixStream) {
            if self.max_seats == 0 {
                let _ = write_len_json(&mut stream, &json!({ "ok": true, "token": 0 }));
                return;
            }
            if !self.can_admit(tier) {
                self.sweep_dead_holders();
            }
            let now = Instant::now();
            let higher_waiting = self
                .waiters
                .iter()
                .filter(|w| self.can_admit(w.tier))
                .any(|w| w.priority_key(now) > (b_level, tier, Reverse(self.next_seq)));
            if self.can_admit(tier) && !higher_waiting {
                let token = self.next_token;
                self.next_token = self.next_token.saturating_add(1);
                self.active.insert(token, (pid, tier));
                if write_len_json(&mut stream, &json!({ "ok": true, "token": token })).is_err() {
                    self.active.remove(&token);
                }
                return;
            }
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            self.waiters.push(SeatWaiter {
                tier,
                b_level,
                seq,
                enqueued_at: now,
                pid,
                stream,
            });
            self.dispatch_waiters();
        }

        fn release(&mut self, token: u64) {
            self.active.remove(&token);
            self.dispatch_waiters();
        }

        fn dispatch_waiters(&mut self) {
            let now = Instant::now();
            let mut swept = false;
            loop {
                let best_idx = match self.best_admittable_waiter_idx(now) {
                    Some(idx) => idx,
                    None if !swept && !self.waiters.is_empty() => {
                        swept = true;
                        self.sweep_dead_holders();
                        match self.best_admittable_waiter_idx(now) {
                            Some(idx) => idx,
                            None => break,
                        }
                    }
                    None => break,
                };
                let mut waiter = self.waiters.swap_remove(best_idx);
                let token = self.next_token;
                self.next_token = self.next_token.saturating_add(1);
                if write_len_json(&mut waiter.stream, &json!({ "ok": true, "token": token })).is_ok()
                {
                    self.active.insert(token, (waiter.pid, waiter.tier));
                }
            }
        }

        fn wake_all(&mut self) {
            while let Some(mut waiter) = self.waiters.pop() {
                let _ = write_len_json(&mut waiter.stream, &json!({ "ok": true, "token": 0 }));
            }
        }
    }

    struct EntryState {
        done: bool,
        ok: bool,
        error: Option<String>,
    }

    struct InflightEntry {
        krate: String,
        rlib_path: PathBuf,
        rmeta_path: PathBuf,
        out_dir: PathBuf,
        uplift_rlib: Option<PathBuf>,
        placeholder_inode: Mutex<Option<(u64, u64)>>,
        state: Mutex<EntryState>,
        ready: Condvar,
    }

    impl InflightEntry {
        fn new(
            krate: String,
            rlib_path: PathBuf,
            rmeta_path: PathBuf,
            out_dir: PathBuf,
            uplift_rlib: Option<PathBuf>,
        ) -> Self {
            Self {
                krate,
                rlib_path,
                rmeta_path,
                out_dir,
                uplift_rlib,
                placeholder_inode: Mutex::new(None),
                state: Mutex::new(EntryState {
                    done: false,
                    ok: false,
                    error: None,
                }),
                ready: Condvar::new(),
            }
        }

        fn mark_done(&self, ok: bool, error: Option<String>) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.done = true;
            st.ok = ok;
            st.error = error;
            self.ready.notify_all();
        }

        fn is_pending(&self) -> bool {
            !self.state.lock().unwrap_or_else(|e| e.into_inner()).done
        }

        fn wait_done(&self) -> Result<(), String> {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + WAIT_TIMEOUT;
            while !st.done {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(format!(
                        "timed out waiting for background library `{}` ({})",
                        self.krate,
                        self.rlib_path.display()
                    ));
                };
                let (guard, _) = self
                    .ready
                    .wait_timeout(st, rem)
                    .unwrap_or_else(|e| e.into_inner());
                st = guard;
            }
            if st.ok {
                Ok(())
            } else {
                Err(st.error.clone().unwrap_or_else(|| {
                    format!("background compilation of `{}` failed", self.krate)
                }))
            }
        }
    }

    struct CoordinatorShared {
        /// Indexed by exact `rlib_path` AND normalized filename for fast lookup across symlinks.
        by_path: Mutex<HashMap<PathBuf, Arc<InflightEntry>>>,
        by_name: Mutex<HashMap<String, Vec<Arc<InflightEntry>>>>,
        live_pids: Mutex<HashSet<u32>>,
        workers: Mutex<Vec<JoinHandle<()>>>,
        post_diagnostics: Mutex<Vec<Vec<u8>>>,
        observed_timings: Mutex<Vec<(String, u64)>>,
        seat_gate: Mutex<PrioritySeatGate>,
        any_failed: AtomicBool,
        shutdown: AtomicBool,
        sched_shm_path: Option<PathBuf>,
    }

    impl CoordinatorShared {
        fn register(&self, entry: &Arc<InflightEntry>) {
            self.by_path
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(entry.rlib_path.clone(), Arc::clone(entry));
            if let Some(name) = entry.rlib_path.file_name().and_then(|n| n.to_str()) {
                self.by_name
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(name.to_owned())
                    .or_default()
                    .push(Arc::clone(entry));
            }
        }

        fn unregister(&self, rlib_path: &Path) {
            self.by_path
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(rlib_path);
            if let Some(name) = rlib_path.file_name().and_then(|n| n.to_str()) {
                let mut map = self.by_name.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(list) = map.get_mut(name) {
                    list.retain(|e| e.rlib_path != rlib_path);
                    if list.is_empty() {
                        map.remove(name);
                    }
                }
            }
        }

        fn lookup_entries(&self, paths: &[PathBuf]) -> Vec<Arc<InflightEntry>> {
            let by_path = self.by_path.lock().unwrap_or_else(|e| e.into_inner());
            let by_name = self.by_name.lock().unwrap_or_else(|e| e.into_inner());
            let mut found = Vec::new();
            let mut seen = HashSet::new();
            for p in paths {
                if let Some(e) = by_path.get(p) {
                    if seen.insert(Arc::as_ptr(e) as usize) {
                        found.push(Arc::clone(e));
                    }
                    continue;
                }
                if let Some(name) = p.file_name().and_then(|n| n.to_str())
                    && let Some(list) = by_name.get(name)
                {
                    for e in list {
                        if seen.insert(Arc::as_ptr(e) as usize) {
                            found.push(Arc::clone(e));
                        }
                    }
                }
            }
            found
        }

        fn all_entries(&self) -> Vec<Arc<InflightEntry>> {
            self.by_path
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .cloned()
                .collect()
        }

        fn adjust_bg_shm(&self, delta: i32) {
            if let Some(ref p) = self.sched_shm_path
                && let Some(shm) = SchedShm::open(p)
            {
                shm.adjust_bg_rlibs(delta);
            }
        }

        fn record_timing(&self, krate: &str, millis: u64) {
            self.observed_timings
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((krate.to_owned(), millis));
        }

        fn push_worker(&self, h: JoinHandle<()>) {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            // Reap already-finished handles opportunistically.
            let mut alive = Vec::with_capacity(guard.len() + 1);
            for existing in guard.drain(..) {
                if existing.is_finished() {
                    let _ = existing.join();
                } else {
                    alive.push(existing);
                }
            }
            alive.push(h);
            *guard = alive;
        }
    }

    pub fn write_tagged_frame(stream: &mut UnixStream, tag: u8, payload: &[u8]) -> std::io::Result<()> {
        let len = u32::try_from(payload.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
        let mut hdr = [0u8; 5];
        hdr[0] = tag;
        hdr[1..5].copy_from_slice(&len.to_le_bytes());
        stream.write_all(&hdr)?;
        if !payload.is_empty() {
            stream.write_all(payload)?;
        }
        stream.flush()
    }

    pub fn read_tagged_frame(stream: &mut UnixStream) -> std::io::Result<Option<(u8, Vec<u8>)>> {
        let mut hdr = [0u8; 5];
        match stream.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let tag = hdr[0];
        let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "frame exceeds limit"));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            stream.read_exact(&mut buf)?;
        }
        Ok(Some((tag, buf)))
    }

    pub fn write_len_json(stream: &mut UnixStream, val: &Value) -> std::io::Result<()> {
        let bytes = serde_json::to_vec(val)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let len = u32::try_from(bytes.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "json too large"))?;
        stream.write_all(&len.to_le_bytes())?;
        stream.write_all(&bytes)?;
        stream.flush()
    }

    pub fn read_len_json(stream: &mut UnixStream) -> std::io::Result<Value> {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr)?;
        let len = u32::from_le_bytes(hdr) as usize;
        if len == 0 || len > MAX_FRAME_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid json frame length"));
        }
        let mut buf = vec![0u8; len];
        stream.read_exact(&mut buf)?;
        serde_json::from_slice(&buf)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    fn is_metadata_ready_line(line: &[u8], cwd: &Path, expected_rmeta: &Path) -> bool {
        if memchr::memmem::find(line, b"artifact").is_none() {
            return false;
        }
        crate::rustcwrap::compile::metadata_ready(line, cwd, expected_rmeta)
    }

    fn is_artifact_json_line(line: &[u8]) -> bool {
        if memchr::memmem::find(line, b"artifact").is_none() {
            return false;
        }
        let Ok(v) = serde_json::from_slice::<Value>(line) else {
            return false;
        };
        v["$message_type"] == "artifact" || v["reason"] == "emit-artifact"
    }

    /// Extracts human-rendered text from rustc `--error-format=json` lines for replay on stderr.
    fn extract_rendered_diagnostics(raw_stderr: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for line in raw_stderr.split_inclusive(|&b| b == b'\n') {
            if line.is_empty() || is_artifact_json_line(line) {
                continue;
            }
            if let Ok(v) = serde_json::from_slice::<Value>(line) {
                if let Some(rendered) = v.get("rendered").and_then(Value::as_str) {
                    out.extend_from_slice(rendered.as_bytes());
                    if !rendered.ends_with('\n') {
                        out.push(b'\n');
                    }
                    continue;
                }
                if v.get("$message_type").is_some() {
                    continue;
                }
            }
            out.extend_from_slice(line);
        }
        out
    }

    fn refresh_uplifted_rlib(
        uplift: &Path,
        real_rlib: &Path,
        placeholder_inode: Option<(u64, u64)>,
    ) {
        let Ok(meta) = std::fs::symlink_metadata(uplift) else {
            return;
        };
        let matches_placeholder = placeholder_inode.is_some_and(|(d, i)| meta.dev() == d && meta.ino() == i)
            || is_placeholder_rlib(uplift);
        if !matches_placeholder {
            return;
        }
        let parent = uplift.parent().unwrap_or_else(|| Path::new("."));
        let seq = PH_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = parent.join(format!(
            ".wz-up-{}-{}-{seq}.rlib",
            std::process::id(),
            crate::session::epoch_micros()
        ));
        let staged = std::fs::hard_link(real_rlib, &tmp).is_ok()
            || std::fs::copy(real_rlib, &tmp).is_ok();
        if staged && std::fs::rename(&tmp, uplift).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    fn cleanup_failed_unit(entry: &InflightEntry) {
        let ph_ino = *entry
            .placeholder_inode
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _ = std::fs::remove_file(&entry.rlib_path);
        let _ = std::fs::remove_file(&entry.rmeta_path);
        if let Some(ref uplift) = entry.uplift_rlib
            && let Ok(meta) = std::fs::symlink_metadata(uplift)
            && (ph_ino.is_some_and(|(d, i)| meta.dev() == d && meta.ino() == i)
                || is_placeholder_rlib(uplift))
        {
            let _ = std::fs::remove_file(uplift);
        }
        // Invalidate Cargo's unit fingerprint dir (`<out_dir>/../fingerprint` in build-dir
        // layout) so subsequent Cargo invocations always recompile the failed unit.
        if entry.out_dir.file_name().is_some_and(|n| n == "out")
            && let Some(unit_dir) = entry.out_dir.parent()
        {
            let fp = unit_dir.join("fingerprint");
            if fp.is_dir() {
                let _ = std::fs::remove_dir_all(fp);
            }
        }
    }

    fn decode_shelve_spec(val: &Value) -> Option<DeferredBackgroundShelve> {
        let env_tracked = val
            .get("env_tracked")?
            .as_array()?
            .iter()
            .map(|item| {
                let a = item.as_array()?;
                Some((
                    a.first()?.as_str()?.to_owned(),
                    a.get(1).and_then(Value::as_str).map(str::to_owned),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        let leak_needles = val
            .get("leak_needles")?
            .as_array()?
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()?;
        let template_pairs = val
            .get("template_pairs")?
            .as_array()?
            .iter()
            .map(|item| {
                let a = item.as_array()?;
                Some((a.first()?.as_str()?.to_owned(), a.get(1)?.as_str()?.to_owned()))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(DeferredBackgroundShelve {
            depot_root: PathBuf::from(val.get("depot_root")?.as_str()?),
            shelf_sock: PathBuf::from(val.get("shelf_sock")?.as_str()?),
            out_dir: PathBuf::from(val.get("out_dir")?.as_str()?),
            primary_hex: val.get("primary_hex")?.as_str()?.to_owned(),
            label: val.get("label")?.as_str()?.to_owned(),
            depinfo_name: val.get("depinfo_name")?.as_str()?.to_owned(),
            depinfo_text: val.get("depinfo_text")?.as_str()?.to_owned(),
            env_tracked,
            leak_needles,
            template_pairs,
            relocated: val.get("relocated")?.as_bool()?,
            deferred_variant: decode_deferred_variant_json(val.get("deferred_variant")?)?,
            rmeta_path: PathBuf::from(val.get("rmeta_path")?.as_str()?),
            rlib_path: PathBuf::from(val.get("rlib_path")?.as_str()?),
            rmeta_sha_hex: val.get("rmeta_sha_hex").and_then(Value::as_str).map(str::to_owned),
        })
    }

    pub fn encode_shelve_spec(spec: &DeferredBackgroundShelve) -> Option<Value> {
        let env_tracked: Vec<Value> = spec
            .env_tracked
            .iter()
            .map(|(k, v)| json!([k, v]))
            .collect();
        let template_pairs: Vec<Value> = spec
            .template_pairs
            .iter()
            .map(|(a, b)| json!([a, b]))
            .collect();
        Some(json!({
            "depot_root": spec.depot_root.to_str()?,
            "shelf_sock": spec.shelf_sock.to_str()?,
            "out_dir": spec.out_dir.to_str()?,
            "primary_hex": spec.primary_hex,
            "label": spec.label,
            "depinfo_name": spec.depinfo_name,
            "depinfo_text": spec.depinfo_text,
            "env_tracked": env_tracked,
            "leak_needles": spec.leak_needles,
            "template_pairs": template_pairs,
            "relocated": spec.relocated,
            "deferred_variant": encode_deferred_variant_json(&spec.deferred_variant)?,
            "rmeta_path": spec.rmeta_path.to_str()?,
            "rlib_path": spec.rlib_path.to_str()?,
            "rmeta_sha_hex": spec.rmeta_sha_hex,
        }))
    }

    fn apply_templates(text: &str, pairs: &[(String, String)]) -> String {
        let mut out = text.to_owned();
        for (needle, token) in pairs {
            if !needle.is_empty() && out.contains(needle.as_str()) {
                out = out.replace(needle.as_str(), token.as_str());
            }
        }
        out
    }

    fn submit_background_shelve(
        spec: DeferredBackgroundShelve,
        full_stderr: &[u8],
        compile_ms: u64,
    ) {
        let Some(primary) = whizzler_depot::HexKey::parse(&spec.primary_hex) else {
            return;
        };
        let Ok(stderr_utf8) = std::str::from_utf8(full_stderr) else {
            return;
        };
        let stderr_text = apply_templates(stderr_utf8, &spec.template_pairs);
        if spec.relocated
            && spec
                .template_pairs
                .iter()
                .any(|(needle, _)| !needle.is_empty() && stderr_text.contains(needle.as_str()))
        {
            return;
        }
        let mut outputs = Vec::with_capacity(3);
        if spec.rlib_path.is_file() {
            outputs.push(spec.rlib_path.clone());
        }
        if spec.rmeta_path.is_file() {
            outputs.push(spec.rmeta_path.clone());
        }
        if outputs.is_empty() {
            return;
        }
        let iface_sidecar = wzid::iface_sidecar_path(&spec.rmeta_path);
        let unit_iface = wzid::read_iface_sidecar(&spec.rmeta_path);
        if unit_iface.is_some() && iface_sidecar.is_file() {
            outputs.push(iface_sidecar);
        }

        let dock = spec.depot_root.join(whizzler_depot::EDITION_AREA).join("dock");
        if whizzler_depot::mint_owner_dirs(&dock).is_err() {
            return;
        }
        let stage_dir = dock.join(format!(
            "stage-bg-{}-{}",
            std::process::id(),
            crate::session::epoch_micros()
        ));
        if std::fs::create_dir_all(&stage_dir).is_err() {
            return;
        }

        let mut payload_outputs = Vec::with_capacity(outputs.len());
        let mut wzid_targets = Vec::with_capacity(outputs.len());
        for src in &outputs {
            let Ok(rel) = src.strip_prefix(&spec.out_dir) else {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return;
            };
            let Some(rel_str) = rel.to_str() else {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return;
            };
            let rel_norm = rel_str.replace('\\', "/");
            let dst = stage_dir.join(rel);
            if let Some(p) = dst.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            if whizzler_depot::stage_for_shelve(src, &dst, false).is_err() {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return;
            }
            payload_outputs.push((rel_norm.clone(), false));
            if !wzid::is_iface_sidecar(src) {
                wzid_targets.push((rel_norm, src.clone()));
            }
        }
        // Re-stamp provisional `.rmeta.wzid` if staging bumped hard-link ctime on ext4.
        if let Some(ref hex) = spec.rmeta_sha_hex
            && let Some(sha) = whizzler_depot::HexKey::parse(hex)
            && spec.rmeta_path.is_file()
        {
            wzid::write_wzid_with_iface(&spec.rmeta_path, &sha, None, false, unit_iface.as_ref());
        }

        let payload = ShelvePayload {
            depot_root: spec.depot_root,
            stage_dir: stage_dir.clone(),
            primary,
            variant: whizzler_depot::HexKey::from_digest(&[0u8; 32]),
            label: spec.label,
            compile_ms,
            inputs: Vec::new(),
            env: spec.env_tracked,
            depinfo_name: spec.depinfo_name,
            depinfo_text: spec.depinfo_text,
            stderr_text,
            leak_needles: spec.leak_needles,
            outputs: payload_outputs,
            wzid_targets,
            unit_id: None,
            complete: false,
            unit_iface,
            pending_link_unit: None,
            deferred_variant: Some(spec.deferred_variant),
        };
        if !enqueue_shelve(&spec.shelf_sock, &payload) {
            let _ = std::fs::remove_dir_all(&stage_dir);
        }
    }

    fn handle_spawn(shared: Arc<CoordinatorShared>, mut stream: UnixStream, req: Value) {
        let Some(program) = req.get("program").and_then(Value::as_str).map(PathBuf::from) else {
            return;
        };
        let args: Vec<String> = req
            .get("args")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let cwd = req
            .get("cwd")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let env_pairs: Vec<(String, String)> = req
            .get("env")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|p| {
                let a = p.as_array()?;
                Some((a.first()?.as_str()?.to_owned(), a.get(1)?.as_str()?.to_owned()))
            })
            .collect();
        let krate = req
            .get("krate")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let rmeta_path = PathBuf::from(req.get("rmeta_path").and_then(Value::as_str).unwrap_or(""));
        let rlib_path = PathBuf::from(req.get("rlib_path").and_then(Value::as_str).unwrap_or(""));
        let depinfo_path = PathBuf::from(req.get("depinfo_path").and_then(Value::as_str).unwrap_or(""));
        let out_dir = PathBuf::from(req.get("out_dir").and_then(Value::as_str).unwrap_or(""));
        let uplift_rlib = req
            .get("uplift_rlib")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let lower_priority = req
            .get("lower_priority")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let entry = Arc::new(InflightEntry::new(
            krate.clone(),
            rlib_path.clone(),
            rmeta_path.clone(),
            out_dir,
            uplift_rlib,
        ));
        shared.register(&entry);

        let started = Instant::now();
        // Remove any pre-existing `.rlib` before spawning so `write_placeholder_rlib_atomic`
        // (`hard_link`, create-if-absent) strictly races only with this child's atomic rename.
        let _ = std::fs::remove_file(&rlib_path);
        let mut cmd = Command::new(&program);
        cmd.args(&args)
            .current_dir(&cwd)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &env_pairs {
            if k == names::CARGO_MAKEFLAGS || k == names::MAKEFLAGS {
                continue;
            }
            cmd.env(k, v);
        }
        cmd.env(names::EARLY_RLIB_ATOMIC, "1");
        if lower_priority {
            crate::budget::critpath::lower_offpath_child_priority(&mut cmd);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                shared.unregister(&rlib_path);
                entry.mark_done(false, Some(e.to_string()));
                let _ = write_tagged_frame(
                    &mut stream,
                    TAG_FINISHED,
                    &serde_json::to_vec(&json!({
                        "exit": 1,
                        "signalled": false,
                        "millis": 0,
                        "spawn_error": e.to_string(),
                    }))
                    .unwrap_or_default(),
                );
                return;
            }
        };
        let pid = child.id();
        shared
            .live_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(pid);

        let stdout_reader = child.stdout.take().map(|mut out| {
            thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = out.read_to_end(&mut buf);
                buf
            })
        });

        let mut full_stderr = Vec::new();
        let mut post_stderr = Vec::new();
        let mut handed_off = false;
        let mut shelve_spec: Option<DeferredBackgroundShelve> = None;

        if let Some(err) = child.stderr.take() {
            let mut reader = BufReader::new(err);
            let mut line_buf = Vec::new();
            loop {
                line_buf.clear();
                match reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        full_stderr.extend_from_slice(&line_buf);
                        if !handed_off {
                            let _ = write_tagged_frame(&mut stream, TAG_STDERR, &line_buf);
                            if !rmeta_path.as_os_str().is_empty()
                                && is_metadata_ready_line(&line_buf, &cwd, &rmeta_path)
                                && rmeta_path.is_file()
                                && depinfo_path.is_file()
                                && let Ok(ino) = write_placeholder_rlib_atomic(&rlib_path, &rmeta_path)
                            {
                                *entry
                                    .placeholder_inode
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()) = ino;
                                if write_tagged_frame(&mut stream, TAG_HANDED_OFF, b"{}").is_ok() {
                                    handed_off = true;
                                    shared.adjust_bg_shm(1);
                                    // Receive optional post-handoff shelving metadata from rustcwrap.
                                    let _ = stream.set_read_timeout(Some(SHELVE_ATTACH_TIMEOUT));
                                    if let Ok(Some((TAG_SHELVE_ATTACH, bytes))) =
                                        read_tagged_frame(&mut stream)
                                        && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
                                    {
                                        shelve_spec = decode_shelve_spec(&v);
                                    }
                                    let _ = stream.shutdown(std::net::Shutdown::Both);
                                    // Lower this relay thread priority gently while finishing off-path.
                                    // SAFETY: plain POSIX setpriority on Linux/macOS doesn't block.
                                }
                            }
                        } else {
                            post_stderr.extend_from_slice(&line_buf);
                        }
                    }
                }
            }
        }

        let stdout_bytes = stdout_reader
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let (exit, signalled) = match child.wait() {
            Ok(status) => match (status.code(), status.signal()) {
                (Some(c), _) => (c, false),
                (None, Some(sig)) => (128 + sig, true),
                (None, None) => (1, true),
            },
            Err(_) => (1, true),
        };
        shared
            .live_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&pid);

        let millis = started.elapsed().as_millis() as u64;
        if exit == 0 && !signalled {
            shared.record_timing(&krate, millis);
        }

        if !handed_off {
            shared.unregister(&rlib_path);
            entry.mark_done(exit == 0 && !signalled, None);
            if !stdout_bytes.is_empty() {
                let _ = write_tagged_frame(&mut stream, TAG_STDOUT, &stdout_bytes);
            }
            let _ = write_tagged_frame(
                &mut stream,
                TAG_FINISHED,
                &serde_json::to_vec(&json!({
                    "exit": exit,
                    "signalled": signalled,
                    "millis": millis,
                    "spawn_error": Value::Null,
                }))
                .unwrap_or_default(),
            );
            return;
        }

        shared.adjust_bg_shm(-1);
        let ok = exit == 0 && !signalled && rlib_path.is_file() && !is_placeholder_rlib(&rlib_path);
        if ok {
            let ph_ino = *entry
                .placeholder_inode
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref uplift) = entry.uplift_rlib {
                refresh_uplifted_rlib(uplift, &rlib_path, ph_ino);
            }
            // Wake linking binaries/proc-macros immediately before off-path shelving!
            entry.mark_done(true, None);
            let rendered = extract_rendered_diagnostics(&post_stderr);
            if !rendered.is_empty() {
                shared
                    .post_diagnostics
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(rendered);
            }
            if let Some(spec) = shelve_spec
                && stdout_bytes.is_empty()
            {
                submit_background_shelve(spec, &full_stderr, millis);
            }
        } else {
            cleanup_failed_unit(&entry);
            let rendered = extract_rendered_diagnostics(&post_stderr);
            let summary = if !rendered.is_empty() {
                shared
                    .post_diagnostics
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(rendered.clone());
                String::from_utf8_lossy(&rendered).trim().to_owned()
            } else {
                format!("background compilation of `{krate}` exited with code {exit}")
            };
            shared.any_failed.store(true, Ordering::Release);
            entry.mark_done(false, Some(summary));
        }
    }

    fn handle_connection(shared: Arc<CoordinatorShared>, mut stream: UnixStream) {
        let Ok(req) = read_len_json(&mut stream) else {
            return;
        };
        match req.get("op").and_then(Value::as_str) {
            Some("acquire_seat") => {
                let tier = req.get("tier").and_then(Value::as_u64).unwrap_or(0) as u8;
                let b_level = req.get("b_level").and_then(Value::as_u64).unwrap_or(0) as u32;
                let pid = req.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
                shared
                    .seat_gate
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .acquire(tier, b_level, pid, stream);
            }
            Some("release_seat") => {
                let token = req.get("token").and_then(Value::as_u64).unwrap_or(0);
                if token > 0 {
                    shared
                        .seat_gate
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .release(token);
                }
            }
            Some("spawn") => {
                let s = Arc::clone(&shared);
                let handle = thread::spawn(move || handle_spawn(s, stream, req));
                shared.push_worker(handle);
            }
            Some("wait_rlibs") => {
                let s = Arc::clone(&shared);
                let handle = thread::spawn(move || {
                    let paths: Vec<PathBuf> = req
                        .get("paths")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str().map(PathBuf::from))
                        .collect();
                    let entries = s.lookup_entries(&paths);
                    let mut errors = Vec::new();
                    for e in entries {
                        if let Err(err) = e.wait_done() {
                            errors.push(err);
                        }
                    }
                    let resp = if errors.is_empty() {
                        json!({ "ok": true })
                    } else {
                        json!({ "ok": false, "error": errors.join("\n") })
                    };
                    let _ = write_len_json(&mut stream, &resp);
                });
                shared.push_worker(handle);
            }
            Some("wait_all") => {
                let s = Arc::clone(&shared);
                let handle = thread::spawn(move || {
                    let entries = s.all_entries();
                    let mut errors = Vec::new();
                    for e in entries {
                        if let Err(err) = e.wait_done() {
                            errors.push(err);
                        }
                    }
                    let resp = if errors.is_empty() {
                        json!({ "ok": true })
                    } else {
                        json!({ "ok": false, "error": errors.join("\n") })
                    };
                    let _ = write_len_json(&mut stream, &resp);
                });
                shared.push_worker(handle);
            }
            Some("has_pending") => {
                let paths: Vec<PathBuf> = req
                    .get("paths")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(PathBuf::from))
                    .collect();
                let pending = shared
                    .lookup_entries(&paths)
                    .into_iter()
                    .any(|e| e.is_pending());
                let _ = write_len_json(&mut stream, &json!({ "pending": pending }));
            }
            _ => {}
        }
    }

    pub struct InflightCoordinator {
        sock_path: PathBuf,
        shared: Arc<CoordinatorShared>,
        listener_handle: Option<JoinHandle<()>>,
    }

    impl InflightCoordinator {
        pub fn start(
            rundir_dir: &Path,
            sched_shm_path: Option<PathBuf>,
            max_seats: usize,
        ) -> Option<Self> {
            let sock_path = rundir_dir.join("inflight.sock");
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).ok()?;
            let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
            let shared = Arc::new(CoordinatorShared {
                by_path: Mutex::new(HashMap::new()),
                by_name: Mutex::new(HashMap::new()),
                live_pids: Mutex::new(HashSet::new()),
                workers: Mutex::new(Vec::new()),
                post_diagnostics: Mutex::new(Vec::new()),
                observed_timings: Mutex::new(Vec::new()),
                seat_gate: Mutex::new(PrioritySeatGate::new(max_seats)),
                any_failed: AtomicBool::new(false),
                shutdown: AtomicBool::new(false),
                sched_shm_path,
            });
            let shared_bg = Arc::clone(&shared);
            let listener_handle = thread::spawn(move || loop {
                if shared_bg.shutdown.load(Ordering::Acquire) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _)) => {
                        if shared_bg.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        handle_connection(Arc::clone(&shared_bg), stream);
                    }
                    Err(_) => {
                        if shared_bg.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        thread::sleep(ACCEPT_BACKOFF);
                    }
                }
            });
            Some(Self {
                sock_path,
                shared,
                listener_handle: Some(listener_handle),
            })
        }

        pub fn sock_path(&self) -> &Path {
            &self.sock_path
        }

        /// Joins every in-flight background compiler cleanly, replays post-`.rmeta`
        /// diagnostics to stderr, and returns whether any background unit failed.
        pub fn drain(mut self) -> InflightDrainSummary {
            self.stop_listener();
            let handles: Vec<JoinHandle<()>> = std::mem::take(
                &mut *self.shared.workers.lock().unwrap_or_else(|e| e.into_inner()),
            );
            for h in handles {
                let _ = h.join();
            }
            let diags = std::mem::take(
                &mut *self
                    .shared
                    .post_diagnostics
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            if !diags.is_empty() {
                let mut err = std::io::stderr().lock();
                for block in diags {
                    let _ = err.write_all(&block);
                }
                let _ = err.flush();
            }
            let observed_timings = std::mem::take(
                &mut *self
                    .shared
                    .observed_timings
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let any_failed = self.shared.any_failed.load(Ordering::Acquire);
            let _ = std::fs::remove_file(&self.sock_path);
            InflightDrainSummary {
                any_failed,
                observed_timings,
            }
        }

        fn stop_listener(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared
                .seat_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .wake_all();
            let _ = UnixStream::connect(&self.sock_path);
            if let Some(h) = self.listener_handle.take() {
                let _ = h.join();
            }
        }
    }

    impl Drop for InflightCoordinator {
        fn drop(&mut self) {
            self.stop_listener();
            let pids: Vec<u32> = self
                .shared
                .live_pids
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .collect();
            for pid in pids {
                // SAFETY: terminating direct child rustc processes on abrupt drop/interrupt.
                unsafe {
                    libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
            }
            let handles: Vec<JoinHandle<()>> = std::mem::take(
                &mut *self.shared.workers.lock().unwrap_or_else(|e| e.into_inner()),
            );
            for h in handles {
                let _ = h.join();
            }
            // Remove any leftover placeholders if dropped abnormally.
            for entry in self.shared.all_entries() {
                if is_placeholder_rlib(&entry.rlib_path) {
                    cleanup_failed_unit(&entry);
                }
            }
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }
}

#[cfg(unix)]
pub use imp::{
    encode_shelve_spec, read_len_json, read_tagged_frame, write_len_json, write_tagged_frame,
    InflightCoordinator, TAG_FINISHED, TAG_HANDED_OFF, TAG_SHELVE_ATTACH, TAG_SHELVE_NONE,
    TAG_STDERR, TAG_STDOUT,
};

#[cfg(not(unix))]
pub struct InflightCoordinator;

#[cfg(not(unix))]
impl InflightCoordinator {
    pub fn start(
        _rundir_dir: &Path,
        _sched_shm_path: Option<PathBuf>,
        _max_seats: usize,
    ) -> Option<Self> {
        None
    }

    pub fn sock_path(&self) -> &Path {
        Path::new("")
    }

    pub fn drain(self) -> InflightDrainSummary {
        InflightDrainSummary::default()
    }
}

/// Returns `true` when cold debug critical-path routing will bypass the cold `whizzlerd-v2`
/// pool (so `frontdesk` can skip launching cold Zygote workers unnecessarily).
pub fn cold_bypasses_pool(env: &ConductorEnv, release: bool, lto_active: bool) -> bool {
    if release || lto_active || !crate::budget::critpath::critpath_enabled(env) {
        return false;
    }
    if env.get(names::CPU_QOS).is_some()
        || env.present_value(names::POOL_SIZE).is_some()
        || env.present_value(crate::pool::berth::POOL_WORKERS_ENV).is_some()
    {
        return false;
    }
    !matches!(
        env.get(names::POOL_COLD).and_then(|v| v.to_str()).map(str::trim),
        Some(v) if !v.is_empty() && v != "0"
    )
}

/// Combined frontdesk helper owning the cold debug critical-path scheduler and in-flight
/// background `.rlib` coordinator for one build session.
pub struct ColdRunAssist {
    critpath: Option<crate::budget::critpath::CritPathSession>,
    inflight: Option<InflightCoordinator>,
    saved_cargo_words: Option<Vec<std::ffi::OsString>>,
}

impl ColdRunAssist {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        rundir_dir: Option<&Path>,
        cold: bool,
        release: bool,
        lto_active: bool,
        tree_top: Option<&Path>,
        cargo_home: Option<&Path>,
        whizzler_home: &Path,
        depot_root: Option<&Path>,
        sub: &str,
        user_words: &[std::ffi::OsString],
        cpu_jobs: u32,
        explicit_jobs: bool,
        cargo_words: &mut Vec<std::ffi::OsString>,
        env: &mut ConductorEnv,
    ) -> Self {
        let Some(dir) = rundir_dir.filter(|_| cold && !release && !lto_active) else {
            return Self {
                critpath: None,
                inflight: None,
                saved_cargo_words: None,
            };
        };
        if let Some(root) = depot_root
            && crate::budget::critpath::is_depot_units_empty(root)
        {
            env.set(names::DEPOT_EMPTY, "1");
        }
        let critpath = crate::budget::critpath::CritPathSession::start(
            dir,
            tree_top,
            cargo_home,
            whizzler_home,
            env,
        );
        let shm_path = critpath.as_ref().map(|c| c.shm_path.clone());
        // Only engage PrioritySeatGate admission capping when we actually widen Cargo's
        // ready-unit frontier (`!explicit_jobs`); explicit `-j N` runs (like `ripgrep -j8`)
        // are already bounded by Cargo and must never be throttled below `N`.
        let should_widen = critpath.is_some() && !explicit_jobs && cpu_jobs >= 4;
        let max_seats = if should_widen { (cpu_jobs as usize).max(1) } else { 0 };
        let inflight = if early_start_enabled(env, cargo_words) {
            InflightCoordinator::start(dir, shm_path, max_seats)
        } else {
            None
        };
        let mut saved_cargo_words = None;
        if let Some(ref coord) = inflight {
            env.set(names::INFLIGHT_SOCK, coord.sock_path());
            if should_widen {
                let widened = cpu_jobs.saturating_mul(3).clamp(cpu_jobs + 12, 48);
                if widened > cpu_jobs {
                    saved_cargo_words = Some(cargo_words.clone());
                    *cargo_words = crate::frontdesk::plan::with_jobs(sub, user_words, widened);
                }
            }
        }
        Self {
            critpath,
            inflight,
            saved_cargo_words,
        }
    }

    /// Drains all in-flight background compilers BEFORE `ShelfWorker::drain`, propagates
    /// any background failure into `code`, restores widened `cargo_words`, and persists
    /// observed crate compile weights.
    pub fn finish(
        mut self,
        whizzler_home: &Path,
        code: &mut crate::seams::RunCode,
        cargo_words: &mut Vec<std::ffi::OsString>,
        env: &mut ConductorEnv,
        records: &[crate::session::JournalRecord],
    ) {
        if let Some(prev) = self.saved_cargo_words.take() {
            *cargo_words = prev;
        }
        let mut observed: Vec<(String, u64)> = Vec::new();
        if let Some(coord) = self.inflight.take() {
            let summary = coord.drain();
            if summary.any_failed && *code == crate::seams::RunCode::OK {
                *code = crate::seams::RunCode(101);
            }
            observed.extend(summary.observed_timings);
        }
        env.remove(names::INFLIGHT_SOCK);
        env.remove(names::CRITPATH_FILE);
        env.remove(names::SCHED_SHM);
        env.remove(names::DEPOT_EMPTY);
        if *code == crate::seams::RunCode::OK && self.critpath.is_some() {
            for r in records {
                if let crate::session::JournalRecord::Miss { krate, ms, .. } = r {
                    observed.push((krate.clone(), *ms));
                }
            }
            if !observed.is_empty() {
                crate::budget::critpath::record_observed_crate_weights(whizzler_home, &observed);
            }
        }
        drop(self.critpath);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    #[test]
    fn placeholder_rlib_roundtrips_ar_header_and_detects_sentinel() {
        let dir = std::env::temp_dir().join(format!("wz-ph-test-{}", crate::session::mint_token_hex()));
        std::fs::create_dir_all(&dir).unwrap();
        let rmeta = dir.join("libfoo-123.rmeta");
        let rlib = dir.join("libfoo-123.rlib");
        std::fs::write(&rmeta, b"rust\x00\x00\x00\x0cTESTMETA").unwrap();

        let ino = write_placeholder_rlib_atomic(&rlib, &rmeta).unwrap();
        assert!(ino.is_some());
        assert!(is_placeholder_rlib(&rlib));

        let raw = std::fs::read(&rlib).unwrap();
        assert!(raw.starts_with(b"!<arch>\n__wz_pending"));
        let text = String::from_utf8_lossy(&raw);
        assert!(text.contains("WZPENDr1\n"));
        assert!(text.contains(rmeta.to_str().unwrap()));

        // Replacing with a real archive clears sentinel detection, and a late placeholder
        // attempt must fail with AlreadyExists without clobbering the real archive.
        std::fs::write(&rlib, vec![b'R'; 8192]).unwrap();
        assert!(!is_placeholder_rlib(&rlib));
        let err = write_placeholder_rlib_atomic(&rlib, &rmeta).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&rlib).unwrap(), vec![b'R'; 8192]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coordinator_never_clobbers_rlib_when_fast_crate_finishes_before_handoff() {
        let dir = std::env::temp_dir().join(format!("wz-inf-fast-{}", crate::session::mint_token_hex()));
        std::fs::create_dir_all(&dir).unwrap();
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let rmeta = out_dir.join("libgrep-1.rmeta");
        let rlib = out_dir.join("libgrep-1.rlib");
        let depinfo = out_dir.join("grep-1.d");

        let coord = InflightCoordinator::start(&dir, None, 4).expect("coord starts");
        let sock = coord.sock_path().to_path_buf();

        // Simulate a fast re-export crate whose real .rlib is already renamed into place
        // before the coordinator reads the .rmeta artifact line from stderr.
        let script = format!(
            "printf 'dep: lib.rs\\n' > '{d}'; \
             printf 'rust\\0\\0\\0\\014META' > '{m}'; \
             printf 'REAL_FAST_RLIB_ARCHIVE' > '{r}.tmp'; \
             mv '{r}.tmp' '{r}'; \
             printf '{{\"$message_type\":\"artifact\",\"artifact\":\"{m}\",\"emit\":\"metadata\"}}\\n' >&2; \
             exit 0",
            d = depinfo.display(),
            m = rmeta.display(),
            r = rlib.display(),
        );

        let mut client = UnixStream::connect(&sock).unwrap();
        write_len_json(
            &mut client,
            &serde_json::json!({
                "op": "spawn",
                "program": "/bin/sh",
                "args": ["-c", script],
                "cwd": dir.to_str().unwrap(),
                "env": [["PATH", "/usr/bin:/bin"]],
                "krate": "grep",
                "rmeta_path": rmeta.to_str().unwrap(),
                "rlib_path": rlib.to_str().unwrap(),
                "depinfo_path": depinfo.to_str().unwrap(),
                "out_dir": out_dir.to_str().unwrap(),
                "uplift_rlib": serde_json::Value::Null,
                "lower_priority": false,
            }),
        )
        .unwrap();

        let mut saw_handoff = false;
        let mut saw_finished_ok = false;
        while let Ok(Some((tag, payload))) = read_tagged_frame(&mut client) {
            if tag == TAG_HANDED_OFF {
                saw_handoff = true;
                write_tagged_frame(&mut client, TAG_SHELVE_NONE, &[]).unwrap();
                break;
            }
            if tag == TAG_FINISHED {
                let v: serde_json::Value = serde_json::from_slice(&payload).unwrap();
                saw_finished_ok = v["exit"].as_i64() == Some(0);
                break;
            }
        }
        assert!(!saw_handoff, "must not hand off placeholder once real .rlib already exists");
        assert!(saw_finished_ok, "fast crate must finish synchronously with exit 0");
        assert!(!is_placeholder_rlib(&rlib));
        assert_eq!(std::fs::read(&rlib).unwrap(), b"REAL_FAST_RLIB_ARCHIVE");
        assert!(rmeta.is_file(), "rmeta must remain intact");

        let summary = coord.drain();
        assert!(!summary.any_failed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coordinator_hands_off_on_metadata_and_wakes_link_barrier_cleanly() {
        let dir = std::env::temp_dir().join(format!("wz-inf-test-{}", crate::session::mint_token_hex()));
        std::fs::create_dir_all(&dir).unwrap();
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let rmeta = out_dir.join("libdemo-1.rmeta");
        let rlib = out_dir.join("libdemo-1.rlib");
        let depinfo = out_dir.join("demo-1.d");

        let coord = InflightCoordinator::start(&dir, None, 4).expect("coord starts");
        let sock = coord.sock_path().to_path_buf();

        // Fake compiler script: writes .d and .rmeta, emits artifact JSON, sleeps 120 ms,
        // then atomically swaps the real .rlib into place.
        let script = format!(
            "printf 'dep: src.rs\\n' > '{d}'; \
             printf 'rust\\0\\0\\0\\014META' > '{m}'; \
             printf '{{\"$message_type\":\"artifact\",\"artifact\":\"{m}\",\"emit\":\"metadata\"}}\\n' >&2; \
             sleep 0.12; \
             printf 'REAL_RLIB_ARCHIVE_PAYLOAD_0123456789' > '{r}.tmp'; \
             mv '{r}.tmp' '{r}'; \
             exit 0",
            d = depinfo.display(),
            m = rmeta.display(),
            r = rlib.display(),
        );

        let mut client = UnixStream::connect(&sock).unwrap();
        write_len_json(
            &mut client,
            &serde_json::json!({
                "op": "spawn",
                "program": "/bin/sh",
                "args": ["-c", script],
                "cwd": dir.to_str().unwrap(),
                "env": [["PATH", "/usr/bin:/bin"]],
                "krate": "demo",
                "rmeta_path": rmeta.to_str().unwrap(),
                "rlib_path": rlib.to_str().unwrap(),
                "depinfo_path": depinfo.to_str().unwrap(),
                "out_dir": out_dir.to_str().unwrap(),
                "uplift_rlib": serde_json::Value::Null,
                "lower_priority": false,
            }),
        )
        .unwrap();

        let mut saw_handoff = false;
        while let Ok(Some((tag, _))) = read_tagged_frame(&mut client) {
            if tag == TAG_HANDED_OFF {
                saw_handoff = true;
                write_tagged_frame(&mut client, TAG_SHELVE_NONE, &[]).unwrap();
                break;
            }
        }
        assert!(saw_handoff, "must hand off immediately after metadata artifact");
        assert!(is_placeholder_rlib(&rlib), "placeholder rlib must exist right at handoff");

        // Concurrent link barrier waits until background script swaps in the real .rlib.
        let mut waiter = UnixStream::connect(&sock).unwrap();
        write_len_json(
            &mut waiter,
            &serde_json::json!({
                "op": "wait_rlibs",
                "paths": [rlib.to_str().unwrap()],
            }),
        )
        .unwrap();
        let resp = read_len_json(&mut waiter).unwrap();
        assert_eq!(resp["ok"], serde_json::Value::Bool(true));
        assert!(!is_placeholder_rlib(&rlib));
        assert_eq!(std::fs::read(&rlib).unwrap(), b"REAL_RLIB_ARCHIVE_PAYLOAD_0123456789");

        let summary = coord.drain();
        assert!(!summary.any_failed);
        assert_eq!(summary.observed_timings.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn coordinator_fails_closed_and_cleans_placeholder_when_bg_compile_fails() {
        let dir = std::env::temp_dir().join(format!("wz-inf-fail-{}", crate::session::mint_token_hex()));
        let unit = dir.join("build/bad/abc");
        let out_dir = unit.join("out");
        let fp_dir = unit.join("fingerprint");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::create_dir_all(&fp_dir).unwrap();
        std::fs::write(fp_dir.join("lib-bad"), b"fp").unwrap();
        let rmeta = out_dir.join("libbad-1.rmeta");
        let rlib = out_dir.join("libbad-1.rlib");
        let depinfo = out_dir.join("bad-1.d");

        let coord = InflightCoordinator::start(&dir, None, 4).expect("coord starts");
        let sock = coord.sock_path().to_path_buf();

        let script = format!(
            "printf 'dep: src.rs\\n' > '{d}'; \
             printf 'rust\\0\\0\\0\\014META' > '{m}'; \
             printf '{{\"$message_type\":\"artifact\",\"artifact\":\"{m}\",\"emit\":\"metadata\"}}\\n' >&2; \
             sleep 0.08; \
             printf 'error[E0382]: borrow of moved value\\n' >&2; \
             exit 1",
            d = depinfo.display(),
            m = rmeta.display(),
        );

        let mut client = UnixStream::connect(&sock).unwrap();
        write_len_json(
            &mut client,
            &serde_json::json!({
                "op": "spawn",
                "program": "/bin/sh",
                "args": ["-c", script],
                "cwd": dir.to_str().unwrap(),
                "env": [["PATH", "/usr/bin:/bin"]],
                "krate": "bad",
                "rmeta_path": rmeta.to_str().unwrap(),
                "rlib_path": rlib.to_str().unwrap(),
                "depinfo_path": depinfo.to_str().unwrap(),
                "out_dir": out_dir.to_str().unwrap(),
                "uplift_rlib": serde_json::Value::Null,
                "lower_priority": false,
            }),
        )
        .unwrap();

        while let Ok(Some((tag, _))) = read_tagged_frame(&mut client) {
            if tag == TAG_HANDED_OFF {
                write_tagged_frame(&mut client, TAG_SHELVE_NONE, &[]).unwrap();
                break;
            }
        }

        let mut waiter = UnixStream::connect(&sock).unwrap();
        write_len_json(
            &mut waiter,
            &serde_json::json!({
                "op": "wait_rlibs",
                "paths": [rlib.to_str().unwrap()],
            }),
        )
        .unwrap();
        let resp = read_len_json(&mut waiter).unwrap();
        assert_eq!(resp["ok"], serde_json::Value::Bool(false));
        assert!(!rlib.exists(), "placeholder rlib must be removed on bg failure");
        assert!(!fp_dir.exists(), "Cargo fingerprint dir must be cleared on bg failure");

        let summary = coord.drain();
        assert!(summary.any_failed);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn priority_seat_gate_admits_high_blevel_ahead_of_queued_leaves() {
        let dir = std::env::temp_dir().join(format!("wz-seat-test-{}", crate::session::mint_token_hex()));
        std::fs::create_dir_all(&dir).unwrap();
        let coord = InflightCoordinator::start(&dir, None, 1).expect("coord starts");
        let sock = coord.sock_path().to_path_buf();
        let pid = std::process::id();

        // Fill the single normal seat with a leaf holder.
        let mut h1 = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut h1, &serde_json::json!({ "op": "acquire_seat", "tier": 0, "b_level": 10, "pid": pid })).unwrap();
        let tok1 = read_len_json(&mut h1).unwrap()["token"].as_u64().unwrap();
        assert!(tok1 > 0);

        // Queue a low-priority leaf and a higher-priority mid waiter while the seat is full.
        let mut w_low = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut w_low, &serde_json::json!({ "op": "acquire_seat", "tier": 0, "b_level": 20, "pid": pid })).unwrap();
        let mut w_mid = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut w_mid, &serde_json::json!({ "op": "acquire_seat", "tier": 1, "b_level": 500, "pid": pid })).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Release holder 1 -> mid waiter (higher tier/b_level) MUST win the freed seat first.
        let mut rel1 = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut rel1, &serde_json::json!({ "op": "release_seat", "token": tok1 })).unwrap();

        w_mid.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();
        let tok_mid = read_len_json(&mut w_mid).unwrap()["token"].as_u64().unwrap();
        assert!(tok_mid > 0);

        // Release mid -> now low leaf gets admitted.
        let mut rel_mid = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut rel_mid, &serde_json::json!({ "op": "release_seat", "token": tok_mid })).unwrap();
        w_low.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();
        let tok_low = read_len_json(&mut w_low).unwrap()["token"].as_u64().unwrap();
        assert!(tok_low > 0);

        let mut rel_low = UnixStream::connect(&sock).unwrap();
        write_len_json(&mut rel_low, &serde_json::json!({ "op": "release_seat", "token": tok_low })).unwrap();

        let _ = coord.drain();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
