//! Persistent async C/C++ object shelving via `frontdesk/shelf_worker.rs` and
//! build-lifetime in-RAM caches for headers and search-list ladders.
//!
//! Moving `nativecc::workbench::shelve()` off the `cc` process critical path lets
//! `make` / `cc-rs` advance immediately after `clang` exits, while the persistent
//! worker pool shares header scans and `-E -v` search ladders in RAM across all TUs
//! in the build (eliminating 14-way parallel `clang -E -v` and `hdr-memo` write storms).

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::hash::{Hash as _, Hasher as _};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use whizzler_depot::{digest_file, Depot, HexKey};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::shelf_worker::{async_shelve_enabled, enqueue_raw_frame, SHELF_SOCK_ENV};
use crate::nativecc::answerbook::env_unheard;
use crate::nativecc::argscan::read_cc_line;
use crate::nativecc::headers::SearchLadder;
use crate::nativecc::keying::{plan_masks_and_remaps, CcKeys, PathMasks, ShelfKind};
use crate::nativecc::screen::IncludeProbe;
use crate::nativecc::toolid::ToolPrint;
use crate::nativecc::workbench::shadows::{dir_entries_digest, DIR_ENTRIES_PREFIX};
use crate::nativecc::workbench::{
    hdr_memo_path, meta_print, read_hdr_memo_at, shelve_staged_with_cache, stamp_quiesced,
    CcCall, HeaderInodeStamp, Readied, ABSENT, HDR_MEMO_DIR, HDR_MEMO_MIN_BYTES, PRESENT,
};

static CC_STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Binary wire magic for zero-JSON `"shelve_cc"` frames over `__WHIZZLER_SHELF_SOCK`.
/// Checked on the listener thread so `run_listener` enqueues raw bytes with zero parsing.
pub(crate) const CC_SHELVE_MAGIC: &[u8; 4] = b"WCC1";

/// One cached non-sealed project header scan held in RAM across a single build.
#[derive(Clone, Debug)]
pub(crate) struct CachedHeader {
    pub sha256: [u8; 32],
    pub tainted: bool,
    pub probes: Vec<IncludeProbe>,
}

/// Quiesced immutable directory entry snapshot shared across all TUs in one build,
/// avoiding hundreds of redundant `read_dir` + `canonicalize` + `BLAKE3` scans.
pub(crate) struct CachedStaticDir {
    pub canon_dir: PathBuf,
    pub entries: HashSet<Vec<u8>>,
    pub max_name_len: usize,
    pub digest: String,
}

fn sdk_roots_fingerprint(sdk_roots: &[PathBuf]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    sdk_roots.hash(&mut hasher);
    hasher.finish()
}

/// Build-lifetime in-RAM cache owned by `ShelfWorker`'s CC worker threads.
/// Shares `-E -v` search ladders, project header scans, SDK sealed-parent checks,
/// and quiesced static include-directory listings across every TU in the build.
#[derive(Default)]
pub(crate) struct CcShelfCache {
    ladders: Mutex<HashMap<String, SearchLadder>>,
    headers: Mutex<HashMap<(PathBuf, HeaderInodeStamp), CachedHeader>>,
    sealed_parents: Mutex<HashMap<u64, HashMap<PathBuf, bool>>>,
    static_dirs: Mutex<HashMap<(PathBuf, HeaderInodeStamp), Arc<CachedStaticDir>>>,
}

impl CcShelfCache {
    pub fn lookup_ladder(&self, key: &str) -> Option<SearchLadder> {
        let guard = self.ladders.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(key).cloned()
    }

    pub fn insert_ladder(&self, key: String, ladder: SearchLadder) {
        let mut guard = self.ladders.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, ladder);
    }

    pub fn lookup_header(&self, path: &Path, stamp: HeaderInodeStamp) -> Option<CachedHeader> {
        let guard = self.headers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&(path.to_path_buf(), stamp)).cloned()
    }

    /// Inserts `entry`, returning `true` when this worker is the first to record `(path, stamp)`
    /// in this build (so only one worker writes the on-disk `hdr-memo` file).
    pub fn insert_header(&self, path: PathBuf, stamp: HeaderInodeStamp, entry: CachedHeader) -> bool {
        let mut guard = self.headers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (path, stamp);
        if guard.contains_key(&key) {
            return false;
        }
        guard.insert(key, entry);
        true
    }

    pub fn snapshot_sealed_parents(&self, sdk_roots: &[PathBuf]) -> HashMap<PathBuf, bool> {
        if sdk_roots.is_empty() {
            return HashMap::new();
        }
        let fp = sdk_roots_fingerprint(sdk_roots);
        let guard = self.sealed_parents.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&fp).cloned().unwrap_or_default()
    }

    pub fn merge_sealed_parents(&self, sdk_roots: &[PathBuf], entries: &HashMap<PathBuf, bool>) {
        if sdk_roots.is_empty() || entries.is_empty() {
            return;
        }
        let fp = sdk_roots_fingerprint(sdk_roots);
        let mut guard = self.sealed_parents.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let bucket = guard.entry(fp).or_default();
        for (k, &v) in entries {
            bucket.entry(k.clone()).or_insert(v);
        }
    }

    pub fn lookup_static_dir(&self, dir: &Path, stamp: HeaderInodeStamp) -> Option<Arc<CachedStaticDir>> {
        let guard = self.static_dirs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&(dir.to_path_buf(), stamp)).cloned()
    }

    pub fn insert_static_dir(&self, dir: PathBuf, stamp: HeaderInodeStamp, entry: Arc<CachedStaticDir>) {
        let mut guard = self.static_dirs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entry((dir, stamp)).or_insert(entry);
    }
}

/// Raw `WCC1` binary frame held in `ShelfWorker`'s CC queue.
/// Dropping an armed frame ALWAYS unlinks its flat staged object file in `dock/`,
/// even if the worker shuts down or decoding fails before `execute_cc_shelve_frame` runs.
pub(crate) struct RawCcFrame {
    bytes: Vec<u8>,
    armed: bool,
}

impl RawCcFrame {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, armed: true }
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RawCcFrame {
    fn drop(&mut self) {
        if self.armed && let Some(path) = peek_staged_obj_path(&self.bytes) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Owned background C/C++ shelving job decoded on a worker thread.
struct CcShelveJob {
    cc_objdir: PathBuf,
    staged_obj: PathBuf,
    caller_depfile: Option<Vec<u8>>,
    own_depfile: Option<Vec<u8>>,
    driver: String,
    real: PathBuf,
    args: Vec<OsString>,
    env: ConductorEnv,
    cwd: PathBuf,
    stderr: Vec<u8>,
    compile_ms: u64,
    epoch: SystemTime,
    tool: ToolPrint,
    keys: CcKeys,
    probes: Vec<IncludeProbe>,
}

struct StageFileGuard {
    path: PathBuf,
    armed: bool,
}

impl StageFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StageFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_bool(buf: &mut Vec<u8>, v: bool) {
    buf.push(u8::from(v));
}

fn put_bytes(buf: &mut Vec<u8>, slice: &[u8]) -> Option<()> {
    let len = u32::try_from(slice.len()).ok()?;
    put_u32(buf, len);
    buf.extend_from_slice(slice);
    Some(())
}

fn put_os(buf: &mut Vec<u8>, s: &OsStr) -> Option<()> {
    put_bytes(buf, s.as_bytes())
}

struct WireReader<'a> {
    rest: &'a [u8],
}

impl<'a> WireReader<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        let rest = bytes.strip_prefix(CC_SHELVE_MAGIC)?;
        Some(Self { rest })
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.rest.len() < n {
            return None;
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Some(head)
    }

    fn get_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn get_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn get_bool(&mut self) -> Option<bool> {
        match self.take(1)?[0] {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn get_bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.get_u32()?).ok()?;
        self.take(len)
    }

    fn get_string(&mut self) -> Option<String> {
        String::from_utf8(self.get_bytes()?.to_vec()).ok()
    }

    fn get_os(&mut self) -> Option<OsString> {
        Some(OsString::from_vec(self.get_bytes()?.to_vec()))
    }

    fn get_path(&mut self) -> Option<PathBuf> {
        Some(PathBuf::from(self.get_os()?))
    }

    fn get_hex_key(&mut self) -> Option<HexKey> {
        let arr: [u8; 32] = self.take(32)?.try_into().ok()?;
        Some(HexKey::from_digest(&arr))
    }
}

fn peek_staged_obj_path(bytes: &[u8]) -> Option<PathBuf> {
    let mut r = WireReader::new(bytes)?;
    r.get_path()
}

/// Keeps every variable heard by `fold_heard_env` plus the handful of Cargo/Whizzler
/// variables actually read during `execute_cc_shelve_frame`, dropping ~50+ unrelated
/// `CARGO_*`, `DEP_*`, `RUSTC_*`, and terminal env vars from the IPC payload.
fn keep_cc_shelve_env(k: &OsStr) -> bool {
    let Some(name) = k.to_str() else {
        return true;
    };
    !env_unheard(name)
        || matches!(
            name,
            names::OUT_DIR
                | "CARGO_MANIFEST_DIR"
                | "PWD"
                | names::HOME
                | names::REPROBE
                | names::REMAP_OFF
                | names::STORE_VERIFY
                | "HOME"
                | "XDG_CACHE_HOME"
        )
}

/// Attempts to hand off C/C++ shelving to the persistent `ShelfWorker` over
/// `__WHIZZLER_SHELF_SOCK` using a flat staged object file (`dock/cc-<pid>-<seq>.o`)
/// and compact binary `WCC1` framing decoded off the listener thread.
/// Returns `Some(Ok(ShelfKind::Shared))` ONLY when staging succeeded and the worker
/// ACKed ownership; returns `None` to fall back cleanly to synchronous `shelve()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_enqueue_cc_shelve(
    call: &CcCall,
    ready: &Readied,
    depot: &Depot,
    stdout: &[u8],
    stderr: &[u8],
    own_depfile: Option<&Path>,
    before: Option<(u64, u64, u64, i64, i64)>,
    compile_ms: u64,
) -> Option<Result<ShelfKind, String>> {
    if !async_shelve_enabled(&call.env) || depot.state() != whizzler_depot::RootState::Ready {
        return None;
    }
    let sock_path = call.env.present_value(SHELF_SOCK_ENV).map(PathBuf::from)?;
    if !stdout.is_empty() {
        return Some(Err("the compiler wrote to stdout".into()));
    }
    if own_depfile.is_some()
        && (memchr::memmem::find(stderr, b"-MD").is_some() || memchr::memmem::find(stderr, b"-MF").is_some())
    {
        return Some(Err("stderr mentions the added depfile flags".into()));
    }
    if !ready.debug_remaps.flags.is_empty() && memchr::memmem::find(stderr, b"-fdebug-prefix-map").is_some() {
        return Some(Err("stderr mentions the added debug-prefix-map flags".into()));
    }
    let object_path = call.cwd.join(&ready.line.object);
    let obj_meta = match std::fs::symlink_metadata(&object_path) {
        Ok(m) => m,
        Err(_) => return Some(Err("the compile wrote no object".into())),
    };
    if !obj_meta.is_file() || before == Some(meta_print(&obj_meta)) {
        return Some(Err("the object did not change on disk".into()));
    }
    let source_meta = match std::fs::metadata(call.cwd.join(&ready.line.source)) {
        Ok(m) => m,
        Err(e) => return Some(Err(e.to_string())),
    };
    if !whizzler_depot::has_quiesced(&source_meta, ready.epoch) {
        return Some(Err("the source changed during the compile".into()));
    }

    // Read small depfiles directly from page cache instead of cloning extra files into dock/.
    let caller_depfile = if let Some(mf) = &ready.line.depfile {
        match std::fs::read(call.cwd.join(mf)) {
            Ok(bytes) => Some(bytes),
            Err(_) => return Some(Err("the depfile was not written".into())),
        }
    } else {
        None
    };
    let own_depfile_bytes = if let Some(own) = own_depfile {
        match std::fs::read(own) {
            Ok(bytes) => Some(bytes),
            Err(_) => return Some(Err("the compiler wrote no depfile".into())),
        }
    } else {
        None
    };

    // Flat staging file directly under `ed1/natives/dock/cc-<pid>-<seq>.o` (0 mkdir/chmod/rmdir per TU).
    let dock_dir = depot.base().join("dock");
    if !dock_dir.is_dir() {
        whizzler_depot::mint_owner_dirs(&dock_dir).ok()?;
    }
    let seq = CC_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staged_obj = dock_dir.join(format!("cc-{}-{seq}.o", std::process::id()));
    let mut guard = StageFileGuard::new(staged_obj.clone());
    whizzler_depot::duplicate_into(&object_path, &staged_obj).ok()?;

    let env_pairs: Vec<(OsString, OsString)> = call
        .env
        .pairs()
        .into_iter()
        .filter(|(k, _)| keep_cc_shelve_env(k))
        .collect();
    let epoch_dur = ready.epoch.duration_since(UNIX_EPOCH).unwrap_or_default();

    let mut bytes = Vec::with_capacity(
        1024 + stderr.len()
            + caller_depfile.as_ref().map_or(0, Vec::len)
            + own_depfile_bytes.as_ref().map_or(0, Vec::len),
    );
    bytes.extend_from_slice(CC_SHELVE_MAGIC);
    // Field 1 MUST remain `staged_obj` so `RawCcFrame::drop` can unlink it without full decoding.
    put_os(&mut bytes, staged_obj.as_os_str())?;
    put_os(&mut bytes, depot.root().as_os_str())?;
    put_bytes(&mut bytes, call.driver.as_bytes())?;
    put_os(&mut bytes, call.real.as_os_str())?;
    put_os(&mut bytes, call.cwd.as_os_str())?;
    put_u32(&mut bytes, u32::try_from(call.args.len()).ok()?) ;
    for a in &call.args {
        put_os(&mut bytes, a)?;
    }
    put_u32(&mut bytes, u32::try_from(env_pairs.len()).ok()?);
    for (k, v) in &env_pairs {
        put_os(&mut bytes, k)?;
        put_os(&mut bytes, v)?;
    }
    put_bytes(&mut bytes, stderr)?;
    put_bool(&mut bytes, caller_depfile.is_some());
    if let Some(ref dep) = caller_depfile {
        put_bytes(&mut bytes, dep)?;
    }
    put_bool(&mut bytes, own_depfile_bytes.is_some());
    if let Some(ref dep) = own_depfile_bytes {
        put_bytes(&mut bytes, dep)?;
    }
    put_u64(&mut bytes, compile_ms);
    put_u64(&mut bytes, epoch_dur.as_secs());
    put_u32(&mut bytes, epoch_dur.subsec_nanos());
    put_bytes(&mut bytes, ready.tool.text.as_bytes())?;
    put_bool(&mut bytes, ready.tool.gnu);
    put_u32(&mut bytes, u32::try_from(ready.tool.sdk_roots.len()).ok()?);
    for root in &ready.tool.sdk_roots {
        put_os(&mut bytes, root.as_os_str())?;
    }
    bytes.extend_from_slice(&ready.keys.shared.digest());
    bytes.extend_from_slice(&ready.keys.exact.digest());
    put_u32(&mut bytes, u32::try_from(ready.probes.len()).ok()?);
    for p in &ready.probes {
        put_bool(&mut bytes, p.quoted);
        put_bytes(&mut bytes, p.name.as_bytes())?;
    }

    if enqueue_raw_frame(&sock_path, &bytes) {
        guard.disarm();
        return Some(Ok(ShelfKind::Shared));
    }
    None
}

/// Decodes one `WCC1` binary frame on a CC worker thread (off the listener thread).
fn decode_cc_shelve_frame(bytes: &[u8]) -> Option<CcShelveJob> {
    let mut r = WireReader::new(bytes)?;
    let staged_obj = r.get_path()?;
    let cc_objdir = r.get_path()?;
    let driver = r.get_string()?;
    let real = r.get_path()?;
    let cwd = r.get_path()?;
    let argc = usize::try_from(r.get_u32()?).ok()?;
    let mut args = Vec::with_capacity(argc);
    for _ in 0..argc {
        args.push(r.get_os()?);
    }
    let envc = usize::try_from(r.get_u32()?).ok()?;
    let mut env_pairs = Vec::with_capacity(envc);
    for _ in 0..envc {
        env_pairs.push((r.get_os()?, r.get_os()?));
    }
    let stderr = r.get_bytes()?.to_vec();
    let caller_depfile = if r.get_bool()? { Some(r.get_bytes()?.to_vec()) } else { None };
    let own_depfile = if r.get_bool()? { Some(r.get_bytes()?.to_vec()) } else { None };
    let compile_ms = r.get_u64()?;
    let epoch_secs = r.get_u64()?;
    let epoch_nanos = r.get_u32()?;
    let epoch = UNIX_EPOCH + Duration::new(epoch_secs, epoch_nanos);
    let tool_text = r.get_string()?;
    let tool_gnu = r.get_bool()?;
    let sdkc = usize::try_from(r.get_u32()?).ok()?;
    let mut sdk_roots = Vec::with_capacity(sdkc);
    for _ in 0..sdkc {
        sdk_roots.push(r.get_path()?);
    }
    let keys = CcKeys { shared: r.get_hex_key()?, exact: r.get_hex_key()? };
    let probec = usize::try_from(r.get_u32()?).ok()?;
    let mut probes = Vec::with_capacity(probec);
    for _ in 0..probec {
        probes.push(IncludeProbe { quoted: r.get_bool()?, name: r.get_string()? });
    }
    Some(CcShelveJob {
        cc_objdir,
        staged_obj,
        caller_depfile,
        own_depfile,
        driver,
        real,
        args,
        env: ConductorEnv::seeded_with(env_pairs),
        cwd,
        stderr,
        compile_ms,
        epoch,
        tool: ToolPrint { text: tool_text, gnu: tool_gnu, sdk_roots },
        keys,
        probes,
    })
}

/// Decodes and runs one background C/C++ shelving frame against `Depot::natives_at(&job.cc_objdir)`
/// using the persistent worker's shared `CcShelfCache`. Dropping `frame` always unlinks `staged_obj`.
pub(crate) fn execute_cc_shelve_frame(frame: RawCcFrame, cache: &CcShelfCache) {
    let Some(job) = decode_cc_shelve_frame(&frame.bytes) else {
        return;
    };
    let Ok(line) = read_cc_line(&job.driver, &job.args) else {
        return;
    };
    let (masks, debug_remaps) = plan_masks_and_remaps(&line, &job.tool, &job.env, &job.cwd);
    let call = CcCall {
        driver: job.driver,
        real: job.real,
        args: job.args,
        env: job.env,
        cwd: job.cwd,
        stderr_tty: false,
    };
    let ready = Readied {
        line,
        tool: job.tool,
        masks,
        keys: job.keys,
        debug_remaps,
        epoch: job.epoch,
        probes: job.probes,
        identity: Default::default(),
    };
    let depot = Depot::natives_at(&job.cc_objdir);
    let _ = shelve_staged_with_cache(
        &call,
        &ready,
        &depot,
        &job.staged_obj,
        &job.stderr,
        job.caller_depfile.as_deref(),
        job.own_depfile.as_deref(),
        job.compile_ms,
        Some(cache),
    );
    drop(frame);
}

/// Like `workbench::records_hold`, but consults `<depot_root>/hdr-memo` for quiesced
/// regular headers `> HDR_MEMO_MIN_BYTES` so warm cache hits avoid re-reading and
/// re-hashing unchanged project headers on every TU.
pub(crate) fn records_hold_with_memo(
    depot_root: &Path,
    records: &[(String, String)],
    masks: &PathMasks,
    cwd: &Path,
    epoch: SystemTime,
) -> bool {
    let verify_reads = whizzler_depot::verify_on_read_requested();
    let memo_root = depot_root.join(HDR_MEMO_DIR);
    records.iter().all(|(path, want)| {
        let unmasked = masks.unmask(path);
        let real = if unmasked == "." { cwd.to_path_buf() } else { cwd.join(&unmasked) };
        if let Some(want_dir) = want.strip_prefix(DIR_ENTRIES_PREFIX) {
            return dir_entries_digest(&real).is_some_and(|now| now == want_dir);
        }
        match want.as_str() {
            ABSENT => std::fs::symlink_metadata(&real).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            PRESENT => std::fs::metadata(&real).is_ok(),
            sha => {
                if !verify_reads
                    && let Ok(meta) = std::fs::symlink_metadata(&real)
                    && !meta.file_type().is_symlink()
                    && meta.file_type().is_file()
                    && meta.len() > HDR_MEMO_MIN_BYTES
                {
                    let stamp = HeaderInodeStamp::from_meta(&meta);
                    if stamp_quiesced(stamp, epoch)
                        && let Some(memo) = read_hdr_memo_at(&hdr_memo_path(&memo_root, &real), stamp)
                    {
                        return !memo.tainted && HexKey::from_digest(&memo.sha256).as_str() == sha;
                    }
                }
                digest_file(&real).is_ok_and(|(now, _)| now.as_str() == sha)
            }
        }
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::frontdesk::shelf_worker::ShelfWorker;
    use crate::nativecc::workbench::{drive_cached, CcOutcome, CcStreams};
    use std::os::unix::fs::PermissionsExt as _;

    #[test]
    fn async_shelve_cc_stores_via_shelf_worker_and_serves_warm_hit() {
        let dir = std::env::temp_dir().join(format!("wz-cc-async-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for sub in ["run", "depot", "home", "src", "inc", "out", "bin", "sys"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let dir = std::fs::canonicalize(&dir).unwrap();
        let fake_cc = dir.join("bin/fake-cc");
        let log_path = dir.join("cc.log");
        let sys_dir = dir.join("sys");
        std::fs::write(
            &fake_cc,
            format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$*\" >> \"{}\"\n\
                 case \" $* \" in\n\
                   *\" -E \"*) printf 'fake -cc1\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
                 esac\n\
                 if [ \"$*\" = \"-v\" ]; then printf 'fake cc version 1.0\\nTarget: wz-fake\\n' >&2; exit 0; fi\n\
                 if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: /nonexistent-wz/\\nprograms: =/nonexistent-wz/bin\\n'; exit 0; fi\n\
                 out=\"\"; dep=\"\"; prev=\"\"; src=\"\"\n\
                 for w in \"$@\"; do\n\
                   case \"$prev\" in -o) out=\"$w\" ;; -MF) dep=\"$w\" ;; esac\n\
                   case \"$w\" in *.c) src=\"$w\" ;; esac\n\
                   prev=\"$w\"\n\
                 done\n\
                 printf 'obj-bytes:%s\\n' \"$src\" > \"$out\"\n\
                 if [ -n \"$dep\" ]; then printf '%s: %s inc/big.h\\n' \"$out\" \"$src\" > \"$dep\"; fi\n\
                 exit 0\n",
                log_path.display(),
                sys_dir.display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&fake_cc, std::fs::Permissions::from_mode(0o755)).unwrap();

        let src_file = dir.join("src/unit.c");
        let hdr_file = dir.join("inc/big.h");
        std::fs::write(&src_file, b"#include \"big.h\"\nint f(void) { return 7; }\n").unwrap();
        std::fs::write(&hdr_file, format!("/* {} */\nint g(void);\n", "x".repeat(2048))).unwrap();
        // Backdate mtime and wait for ctime quiesce (Linux FINE_GUARD_MS = 20ms).
        let old = filetime_secs(10);
        set_mtime(&src_file, old);
        set_mtime(&hdr_file, old);
        wait_quiesced(&src_file);
        wait_quiesced(&hdr_file);

        let worker = ShelfWorker::start(&dir.join("run")).expect("start shelf worker");
        let sock = worker.sock_path().to_path_buf();
        whizzler_depot::claim_root_dir(&dir.join("depot")).expect("claim depot");
        let depot = Depot::natives_at(dir.join("depot"));
        let env = ConductorEnv::seeded_with([
            (OsString::from("WHIZZLER_HOME"), dir.join("home").into_os_string()),
            (OsString::from(SHELF_SOCK_ENV), sock.into_os_string()),
        ]);
        let make_call = || CcCall {
            driver: "cc".into(),
            real: fake_cc.clone(),
            args: ["-Iinc", "-c", "src/unit.c", "-o", "out/unit.o"]
                .into_iter()
                .map(OsString::from)
                .collect(),
            env: env.clone(),
            cwd: dir.clone(),
            stderr_tty: false,
        };

        let (mut out1, mut err1) = (Vec::new(), Vec::new());
        let first = drive_cached(&make_call(), &depot, &mut CcStreams { out: &mut out1, err: &mut err1 });
        assert!(matches!(first, CcOutcome::Compiled { stored: Ok(_), .. }), "first run: {first:?}");
        // Drain guarantees the background CC worker finishes shelving and cleans stage-cc-*.
        worker.drain();

        let dock = depot.base().join("dock");
        if dock.is_dir() {
            let leftover: Vec<_> = std::fs::read_dir(&dock)
                .unwrap()
                .flatten()
                .filter(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    n.starts_with("stage-cc-") || n.starts_with("cc-")
                })
                .collect();
            assert!(leftover.is_empty(), "leftover flat/stage cc dock entries: {leftover:?}");
        }

        // Remove the output and re-run: must be a warm cache hit without invoking fake-cc!
        std::fs::remove_file(dir.join("out/unit.o")).unwrap();
        let before_lines = std::fs::read_to_string(&log_path).unwrap().lines().count();
        let (mut out2, mut err2) = (Vec::new(), Vec::new());
        let second = drive_cached(&make_call(), &depot, &mut CcStreams { out: &mut out2, err: &mut err2 });
        assert!(matches!(second, CcOutcome::Hit { .. }), "expected warm Hit after async shelve, got: {second:?}");
        let after_lines = std::fs::read_to_string(&log_path).unwrap().lines().count();
        assert_eq!(before_lines, after_lines, "warm hit must not invoke compiler");
        assert_eq!(std::fs::read_to_string(dir.join("out/unit.o")).unwrap(), "obj-bytes:src/unit.c\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_make_object_artifacts_do_not_invalidate_warm_hit_but_shadow_header_does() {
        let dir = std::env::temp_dir().join(format!("wz-cc-volatile-dir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out_dir = dir.join("t1/debug/build/jemalloc-sys/h1/out");
        let build_src = out_dir.join("build/src");
        let inc_dir = dir.join("registry/inc");
        let sys_dir = dir.join("sys");
        for d in [dir.join("depot"), dir.join("home"), dir.join("bin"), build_src.clone(), inc_dir.clone(), sys_dir.clone()] {
            std::fs::create_dir_all(d).unwrap();
        }
        let dir = std::fs::canonicalize(&dir).unwrap();
        let out_dir = dir.join("t1/debug/build/jemalloc-sys/h1/out");
        let build_dir = out_dir.join("build");
        let build_src = build_dir.join("src");
        let inc_dir = dir.join("registry/inc");
        let sys_dir = dir.join("sys");
        let fake_cc = dir.join("bin/fake-cc");
        std::fs::write(
            &fake_cc,
            format!(
                "#!/bin/sh\n\
                 case \" $* \" in\n\
                   *\" -E \"*) printf 'fake -cc1\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
                 esac\n\
                 if [ \"$*\" = \"-v\" ]; then printf 'fake cc version 1.0\\nTarget: wz-fake\\n' >&2; exit 0; fi\n\
                 if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: /nonexistent-wz/\\nprograms: =/nonexistent-wz/bin\\n'; exit 0; fi\n\
                 out=\"\"; dep=\"\"; prev=\"\"; src=\"\"\n\
                 for w in \"$@\"; do\n\
                   case \"$prev\" in -o) out=\"$w\" ;; -MF) dep=\"$w\" ;; esac\n\
                   case \"$w\" in *.c) src=\"$w\" ;; esac\n\
                   prev=\"$w\"\n\
                 done\n\
                 printf 'obj:%s\\n' \"$src\" > \"$out\"\n\
                 if [ -n \"$dep\" ]; then printf '%s: %s {}/h1.h {}/h2.h {}/h3.h {}/h4.h {}/h5.h\\n' \"$out\" \"$src\" > \"$dep\"; fi\n\
                 exit 0\n",
                inc_dir.display(),
                sys_dir.display(),
                inc_dir.display(),
                inc_dir.display(),
                inc_dir.display(),
                inc_dir.display(),
                inc_dir.display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&fake_cc, std::fs::Permissions::from_mode(0o755)).unwrap();

        let old = filetime_secs(10);
        for h in ["h1.h", "h2.h", "h3.h", "h4.h", "h5.h"] {
            let p = inc_dir.join(h);
            std::fs::write(&p, format!("/* {h} */\n")).unwrap();
            set_mtime(&p, old);
        }
        let src_file = build_src.join("unit.c");
        std::fs::write(&src_file, b"#include \"h1.h\"\n#include \"h2.h\"\n#include \"h3.h\"\n#include \"h4.h\"\n#include \"h5.h\"\nint x;\n").unwrap();
        set_mtime(&src_file, old);
        wait_quiesced(&src_file);
        for h in ["h1.h", "h2.h", "h3.h", "h4.h", "h5.h"] {
            wait_quiesced(&inc_dir.join(h));
        }

        whizzler_depot::claim_root_dir(&dir.join("depot")).expect("claim depot");
        let depot = Depot::natives_at(dir.join("depot"));
        let env = ConductorEnv::seeded_with([
            (OsString::from("WHIZZLER_HOME"), dir.join("home").into_os_string()),
            (OsString::from("OUT_DIR"), out_dir.into_os_string()),
        ]);
        let make_call = || CcCall {
            driver: "cc".into(),
            real: fake_cc.clone(),
            args: [format!("-I{}", inc_dir.display()), "-c".into(), "src/unit.c".into(), "-o".into(), "src/unit.o".into()]
                .into_iter()
                .map(OsString::from)
                .collect(),
            env: env.clone(),
            cwd: build_dir.clone(),
            stderr_tty: false,
        };

        // 1. Cold compile stores the entry (with exact per-leaf ABSENT records in build/src, not dir:<hash>).
        let (mut o1, mut e1) = (Vec::new(), Vec::new());
        let r1 = drive_cached(&make_call(), &depot, &mut CcStreams { out: &mut o1, err: &mut e1 });
        assert!(matches!(r1, CcOutcome::Compiled { stored: Ok(ShelfKind::Shared), .. }), "r1={r1:?}");

        // 2. Simulate parallel `make -j` creating sibling `.o`/`.d`/`.sym` files in `src/` and `build/`.
        std::fs::remove_file(build_src.join("unit.o")).unwrap();
        std::fs::write(build_src.join("sibling.o"), b"elf").unwrap();
        std::fs::write(build_src.join("sibling.pic.o"), b"elf").unwrap();
        std::fs::write(build_src.join("sibling.d"), b"dep").unwrap();
        std::fs::write(build_dir.join("other.o"), b"elf").unwrap();
        let (mut o2, mut e2) = (Vec::new(), Vec::new());
        let r2 = drive_cached(&make_call(), &depot, &mut CcStreams { out: &mut o2, err: &mut e2 });
        assert!(matches!(r2, CcOutcome::Hit { kind: ShelfKind::Shared, .. }), "parallel .o/.d must NOT miss: {r2:?}");

        // 3. Adding an actual shadowing header `src/h1.h` MUST still invalidate the warm hit!
        std::fs::remove_file(build_src.join("unit.o")).unwrap();
        std::fs::write(build_src.join("h1.h"), b"/* hijack */\n").unwrap();
        let (mut o3, mut e3) = (Vec::new(), Vec::new());
        let r3 = drive_cached(&make_call(), &depot, &mut CcStreams { out: &mut o3, err: &mut e3 });
        assert!(matches!(r3, CcOutcome::Compiled { .. }), "shadowing header MUST invalidate cache: {r3:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_env_filter_raw_frame_drop_and_shared_dir_caches_work() {
        // Env filter keeps probe-heard + masking vars and drops noisy Cargo/DEP/terminal vars.
        for kept in [
            "OUT_DIR",
            "CARGO_MANIFEST_DIR",
            "PWD",
            "WHIZZLER_HOME",
            "WHIZZLER_REPROBE",
            "WHIZZLER_REMAP_OFF",
            "__WHIZZLER_CC_SDK",
            "__WHIZZLER_CC_DEVDIR",
            "SDKROOT",
            "CPATH",
            "PATH",
        ] {
            assert!(keep_cc_shelve_env(OsStr::new(kept)), "{kept} must be kept");
        }
        for dropped in [
            "CARGO_PKG_NAME",
            "CARGO_MAKEFLAGS",
            "DEP_OPENSSL_INCLUDE",
            "RUSTC_WRAPPER",
            "WHIZZLER_TIMINGS_LOG",
            "__WHIZZLER_SHELF_SOCK",
            "TERM_SESSION_ID",
            "NUM_JOBS",
        ] {
            assert!(!keep_cc_shelve_env(OsStr::new(dropped)), "{dropped} should be filtered");
        }

        // RawCcFrame::drop unlinks field-1 `staged_obj` when armed, and leaves it intact when disarmed.
        let dir = std::env::temp_dir().join(format!("wz-cc-frame-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f_armed = dir.join("cc-1-0.o");
        let f_disarmed = dir.join("cc-1-1.o");
        std::fs::write(&f_armed, b"obj").unwrap();
        std::fs::write(&f_disarmed, b"obj").unwrap();
        let make_raw = |p: &Path| {
            let mut b = Vec::from(CC_SHELVE_MAGIC.as_slice());
            put_os(&mut b, p.as_os_str()).unwrap();
            RawCcFrame::new(b)
        };
        drop(make_raw(&f_armed));
        assert!(!f_armed.exists(), "armed RawCcFrame drop must unlink flat staged_obj");
        let mut disarmed = make_raw(&f_disarmed);
        disarmed.disarm();
        drop(disarmed);
        assert!(f_disarmed.exists(), "disarmed RawCcFrame drop must not unlink staged_obj");

        // CcShelfCache shares sealed_parents by sdk_roots and static_dirs by (path, stamp).
        let cache = CcShelfCache::default();
        let roots = vec![PathBuf::from("/sdk/usr/include")];
        let mut map = HashMap::new();
        map.insert(PathBuf::from("/sdk/usr/include/sys"), true);
        cache.merge_sealed_parents(&roots, &map);
        assert_eq!(cache.snapshot_sealed_parents(&roots).get(&PathBuf::from("/sdk/usr/include/sys")), Some(&true));
        assert!(cache.snapshot_sealed_parents(&[PathBuf::from("/other")]).is_empty());

        let meta = std::fs::symlink_metadata(&dir).unwrap();
        let stamp = HeaderInodeStamp::from_meta(&meta);
        let shared = Arc::new(CachedStaticDir {
            canon_dir: dir.clone(),
            entries: HashSet::from([b"a.h".to_vec()]),
            max_name_len: 128,
            digest: "deadbeef".into(),
        });
        cache.insert_static_dir(dir.clone(), stamp, Arc::clone(&shared));
        let got = cache.lookup_static_dir(&dir, stamp).expect("static dir hit");
        assert_eq!(got.digest, "deadbeef");
        assert!(got.entries.contains(b"a.h".as_slice()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn filetime_secs(ago: u64) -> libc::time_t {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .saturating_sub(ago) as libc::time_t
    }

    fn set_mtime(path: &Path, sec: libc::time_t) {
        let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let times = [
            libc::timespec { tv_sec: sec, tv_nsec: 0 },
            libc::timespec { tv_sec: sec, tv_nsec: 0 },
        ];
        // SAFETY: valid NUL-terminated path and two timespec entries.
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(rc, 0, "utimensat failed on {}", path.display());
    }

    fn wait_quiesced(path: &Path) {
        for _ in 0..500 {
            let meta = std::fs::symlink_metadata(path).unwrap();
            if whizzler_depot::has_quiesced(&meta, SystemTime::now()) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("file did not quiesce in time: {}", path.display());
    }
}
