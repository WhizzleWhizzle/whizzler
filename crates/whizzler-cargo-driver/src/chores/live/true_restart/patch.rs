//! Supervisor-side live-patch coordinator for `whizzler live --patch`.
//!
//! Manages the per-revision `WHIZZLER_PATCH_SOCK` Unix domain channel to the child's
//! in-process `wz-patcher` agent, invokes `whizzlerd-v2` in `live_patch: true` mode
//! against the running binary's recorded recipe + ABI sidecar, streams verified
//! Mach-O/ELF objects using WZP1 for direct edits or WZP2 for widened groups,
//! and reports why an edit must fall back to Phase 0 True Restart.

use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use whizzler_depot::{InodeStamp, artifact_stamp_if_file};
use wz_patcher::live_loader::agent::{encode_boundary_patch_packet, encode_patch_packet};
use wz_patcher::live_verify::{MAX_PATCH_BOUNDARIES, is_generation_private};

use crate::chores::live::TreeStamp;
use crate::chores::live::ipc::{LiveListener, LiveStream};
use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::envplan::names;
use crate::hotedit::recipe::{Recipe, extern_stamps};
use crate::pool::wire::CrewOrder;
use crate::pool::{CrewJob, crew_env, explicit_pool_workers, run_job_with_detail};
use crate::seams::{Ctx, DiagSink};
use crate::splice::image::sidecar;

mod library;

const PATCH_IO_TIMEOUT: Duration = Duration::from_secs(10);
const ACTIVE_BODIES_ENV: &str = "WHIZZLER_LIVE_ACTIVE_BODIES";

// The daemon writes both paths in the private per-session scratch directory.
// Keep them paired on every exit, including a failed compile or a rejected patch.
struct PatchFiles {
    object: PathBuf,
    manifest: PathBuf,
}

impl PatchFiles {
    fn new(root: &Path, revision: usize) -> Self {
        let object = root.join(format!("live-patch-rev-{revision}.o"));
        let manifest = object.with_extension("o.json");
        let files = Self { object, manifest };
        files.clear();
        files
    }

    fn clear(&self) {
        let _ = fs::remove_file(&self.object);
        let _ = fs::remove_file(&self.manifest);
    }

    fn read(&self) -> Result<(Vec<u8>, PatchManifest), String> {
        let object = fs::read(&self.object)
            .map_err(|err| format!("failed reading live patch object ({err})"))?;
        let json = fs::read(&self.manifest)
            .map_err(|err| format!("failed reading live patch manifest ({err})"))?;
        let manifest = PatchManifest::parse(&json, &self.object, &object)?;
        Ok((object, manifest))
    }
}

impl Drop for PatchFiles {
    fn drop(&mut self) {
        self.clear();
    }
}

#[derive(Debug)]
enum PatchManifest {
    Direct { roots: Vec<String>, active_bodies: String },
    Widened {
        boundaries: Vec<String>,
        widened_inner: usize,
        group_graph: Vec<(String, String)>,
        active_bodies: String,
    },
}

fn valid_patch_symbol(name: &str) -> bool {
    !name.is_empty() && !name.chars().any(|c| c.is_whitespace() || c.is_control() || c == ',')
}

impl PatchManifest {
    fn parse(json: &[u8], path: &Path, object: &[u8]) -> Result<Self, String> {
        let mut doc: serde_json::Value = serde_json::from_slice(json)
            .map_err(|err| format!("invalid live patch manifest ({err})"))?;
        if object.is_empty()
            || doc["object_path"].as_str() != Some(path.to_string_lossy().as_ref())
            || doc["object_bytes"].as_u64() != Some(object.len() as u64)
        {
            return Err("live patch manifest does not match the object".into());
        }
        // This is a complete snapshot keyed by compiler item identity, including
        // private bodies in widened groups. Reverting to the base can yield {}.
        let bodies = doc["active_bodies"].as_object().ok_or("missing or invalid active bodies")?;
        if bodies.iter().any(|(key, value)| {
            key.trim().is_empty()
                || key.chars().any(char::is_control)
                || !value.as_str().is_some_and(|hash| {
                    hash.len() == 32 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                })
        }) {
            return Err("invalid live patch body fingerprint".into());
        }
        let active_bodies = doc["active_bodies"].to_string();
        let roots: Vec<String> = serde_json::from_value(doc["root_symbols"].take())
            .map_err(|_| "invalid live patch roots")?;
        if !(1..=MAX_PATCH_BOUNDARIES).contains(&roots.len()) {
            return Err("live patch requires 1 to 8 roots".into());
        }
        let exports: Vec<String> = serde_json::from_value(doc["defined_functions"].take())
            .map_err(|_| "invalid live patch exports")?;
        let private: Vec<String> = serde_json::from_value(doc["private_definitions"].take())
            .map_err(|_| "invalid live patch private definitions")?;
        let mut names = HashSet::new();
        if exports.len() != roots.len()
            || roots.iter().any(|root| {
                !valid_patch_symbol(root)
                    || root.contains(".__wz_")
                    || is_generation_private(root)
                    || !names.insert(root)
                    || !exports.contains(root)
            })
        {
            return Err("invalid or duplicate live patch roots or exports".into());
        }
        if private.iter().any(|s| s.trim().is_empty() || !names.insert(s)) {
            return Err("invalid or overlapping live patch private definitions".into());
        }
        match doc["format"].as_str() {
            // Never infer direct publication from a missing or malformed allowlist.
            Some("wz-live-patch-v1") => {
                if ["boundaries", "widened_inner", "group_graph", "object_blake3"]
                    .iter()
                    .any(|key| doc.get(*key).is_some())
                {
                    return Err("invalid direct live patch manifest".into());
                }
                Ok(Self::Direct { roots, active_bodies })
            }
            Some("wz-live-patch-v2") => {
                if doc["object_blake3"].as_str() != Some(blake3::hash(object).to_hex().as_str()) {
                    return Err("widened live patch object digest mismatch".into());
                }
                let boundaries: Vec<String> = serde_json::from_value(doc["boundaries"].take())
                    .map_err(|_| "invalid live patch boundaries")?;
                if boundaries != roots {
                    return Err("widened live patch roots differ from boundaries".into());
                }
                let widened_inner: usize = serde_json::from_value(doc["widened_inner"].take())
                    .map_err(|_| "invalid widened inner count")?;
                if widened_inner > private.len() {
                    return Err("widened inner count exceeds private definitions".into());
                }
                // Tracing can omit all edges or include shims absent from the object.
                let group_graph: Vec<(String, String)> =
                    serde_json::from_value(doc["group_graph"].take())
                        .map_err(|_| "invalid live patch group graph")?;
                if group_graph
                    .iter()
                    .any(|(a, b)| !valid_patch_symbol(a) || !valid_patch_symbol(b))
                {
                    return Err("invalid live patch group graph endpoint".into());
                }
                Ok(Self::Widened { boundaries, widened_inner, group_graph, active_bodies })
            }
            _ => Err("unknown live patch manifest format".into()),
        }
    }

    fn roots(&self) -> &[String] {
        match self {
            Self::Direct { roots, .. } => roots,
            Self::Widened { boundaries, .. } => boundaries,
        }
    }

    fn trace(&self, env: &ConductorEnv) -> Option<String> {
        if let Self::Widened { boundaries, group_graph, .. } = self
            && live_trace_enabled(env)
        {
            return Some(format!("WZP2 boundaries={boundaries:?} group_graph={group_graph:?}"));
        }
        None
    }
}

/// Private inputs live until the supervisor removes this revision's staging directory.
#[derive(Debug)]
pub(super) struct PatchBase {
    exe: PathBuf,
    abi: PathBuf,
    inputs: Vec<(PathBuf, InodeStamp)>,
    libraries: Option<library::Libraries>,
}

impl PatchBase {
    pub(super) fn pin(recipe: &Recipe, staged: &Path) -> Option<Self> {
        let source = sidecar(&recipe.rlib, "whizzler-abi");
        let line = crate::rustcwrap::invocation::read_rustc_line(recipe.argv.clone())?;
        let recorded = || {
            artifact_stamp_if_file(&recipe.rlib).as_ref() == Some(&recipe.rlib_stamp)
                && artifact_stamp_if_file(&source).as_ref() == Some(&recipe.abi_stamp)
                && extern_stamps(&line, &recipe.cwd).as_ref() == Some(&recipe.extern_stamps)
        };
        if !recorded() {
            return None;
        }

        // Cargo may already have published another build while awaiting approval.
        // The daemon independently verifies the staged digest against the ABI.
        let exe = staged.to_owned();
        let mut inputs = vec![(exe.clone(), Self::stamp(staged)?)];
        if !Recipe::same_live_image(staged, &recipe.rlib).ok()? {
            return None;
        }

        // Both recorded() checks cover the entire explicit extern set. Keep
        // monitoring those files while the staged image is in use.
        for path in recipe.extern_stamps.keys() {
            inputs.push((path.clone(), Self::stamp(path)?));
        }
        let abi = staged.with_added_extension("whizzler-abi");
        let mut copy = fs::File::create_new(&abi).ok()?;
        io::copy(&mut fs::File::open(&source).ok()?, &mut copy).ok()?;
        drop(copy);
        inputs.push((abi.clone(), Self::stamp(&abi)?));
        let libraries = library::Libraries::pin(recipe);
        let base = Self { exe, abi, inputs, libraries };
        (recorded() && base.intact()).then_some(base)
    }

    fn stamp(path: &Path) -> Option<InodeStamp> {
        let meta = fs::metadata(path).ok()?;
        meta.is_file().then(|| InodeStamp::of(&meta))
    }

    fn intact(&self) -> bool {
        self.inputs.iter().all(|(path, stamp)| Self::stamp(path) == Some(*stamp))
    }

    // This is the last check before mounting. After launch, new builds can
    // legitimately replace the original artifacts while the old app runs.
    fn can_mount(&self, recipe: &Recipe, staged: &Path) -> bool {
        let Some(line) = crate::rustcwrap::invocation::read_rustc_line(recipe.argv.clone()) else {
            return false;
        };
        self.exe == staged
            && artifact_stamp_if_file(&recipe.rlib).as_ref() == Some(&recipe.rlib_stamp)
            && artifact_stamp_if_file(&sidecar(&recipe.rlib, "whizzler-abi")).as_ref()
                == Some(&recipe.abi_stamp)
            && extern_stamps(&line, &recipe.cwd).as_ref() == Some(&recipe.extern_stamps)
            && self.intact()
    }
}

/// Active or pending live-patch IPC connection for one running child revision.
pub(super) struct PatchChannel {
    sock_path: PathBuf,
    listener: Option<LiveListener>,
    peer: Option<PatchPeer>,
    expected_pid: Option<u32>,
    hello_until: Option<Instant>,
    base: Option<PatchBase>,
    recipe: Option<Recipe>,
}

struct PatchPeer {
    reader: BufReader<LiveStream>,
    pid: u32,
    slot_count: usize,
    generation: u64,
    active_bodies: String,
    changed_paths: Vec<PathBuf>,
    last_widened: bool,
}

impl PatchPeer {
    // Scheduling only. A complete analysis still proves the new group and ABI.
    fn predict_widening(&self, paths: &[PathBuf]) -> bool {
        self.last_widened && self.changed_paths == paths
    }

    fn prepare_replay(&self, env: &mut ConductorEnv) {
        env.set(ACTIVE_BODIES_ENV, self.active_bodies.as_str());
    }

    fn replay_paths(&self, edits: &[PathBuf]) -> Vec<PathBuf> {
        // Replay is against the pinned launch image, even after several patches.
        let mut files = self.changed_paths.clone();
        files.extend_from_slice(edits);
        files.sort_unstable();
        files.dedup();
        files
    }
}

/// Outcome of attempting an in-process hot patch on a saved edit.
#[derive(Debug)]
pub(super) enum LivePatchAttempt {
    /// Patch verified by `whizzlerd-v2` and atomically published in-process.
    Patched {
        pid: u32,
        generation: u64,
        patched_count: usize,
        widened_inner: usize,
        #[allow(dead_code)]
        unwind_fdes: usize,
        #[allow(dead_code)]
        symbols: Vec<String>,
        elapsed: Duration,
    },
    /// In-process patching declined safely; escalate automatically to Phase 0 True Restart.
    Escalate(String),
}

impl PatchChannel {
    /// Binds a per-revision Unix domain socket for `WHIZZLER_PATCH_SOCK`.
    pub(super) fn bind(sock_path: PathBuf, prepared: Option<(Recipe, PatchBase)>) -> io::Result<Self> {
        let (recipe, base) = prepared.unzip();
        let _ = fs::remove_file(&sock_path);
        let listener = LiveListener::bind(&sock_path)?;
        let _ = listener.set_nonblocking(true);
        Ok(Self {
            sock_path,
            listener: Some(listener),
            peer: None,
            recipe,
            expected_pid: None,
            hello_until: None,
            base,
        })
    }

    pub(super) fn sock_path(&self) -> &Path {
        &self.sock_path
    }

    pub(super) fn initialize(&mut self, pid: u32, staged: &Path) {
        self.expected_pid = Some(pid);
        self.base = self.base.take().filter(|base| {
            self.recipe.as_ref().is_some_and(|r| base.can_mount(r, staged))
        });
        self.hello_until = self.base.as_ref().map(|_| Instant::now() + Duration::from_secs(2));
        self.poll_accept();
    }

    // The child sends HELLO as soon as it discovers its dispatch slots.
    // Keep scanning and coalescing early saves without blocking startup.
    pub(super) fn awaiting_agent(&self, before: &TreeStamp, after: &TreeStamp) -> bool {
        if self.listener.is_none() || !self.hello_until.is_some_and(|until| Instant::now() < until) {
            return false;
        }
        // A manifest, build script or asset change already needs a rebuild.
        // Only diff the tree here during the short startup handshake.
        let edits = changed_paths(before, after);
        !edits.is_empty() && edits.iter().all(|path| patch_source(path))
    }

    /// Non-blockingly accepts the child agent's `HELLO <pid> <slot_count>` handshake.
    pub(super) fn poll_accept(&mut self) {
        if self.peer.is_some() {
            return;
        }
        let Some(listener) = self.listener.as_ref() else {
            return;
        };
        let Ok(stream) = listener.accept() else {
            return;
        };
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || !line.ends_with('\n') {
            return;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if let ["HELLO", pid, slots] = parts.as_slice()
            && let Ok(pid) = pid.parse::<u32>()
            && Some(pid) == self.expected_pid
            && let Ok(slot_count) = slots.parse::<usize>()
        {
            self.peer = Some(PatchPeer {
                reader,
                pid,
                slot_count,
                generation: 0,
                active_bodies: "{}".into(),
                changed_paths: Vec::new(),
                last_widened: false,
            });
            // Single agent per child revision; drop the listening socket once connected.
            self.listener = None;
        }
    }

    /// Sends one verified patch object over the active agent socket and parses `OK`/`REJECT`.
    fn send_patch_object(
        &mut self,
        obj_bytes: &[u8],
        manifest: &PatchManifest,
        changed_paths: Vec<PathBuf>,
        started: Instant,
        revision: usize,
    ) -> LivePatchAttempt {
        self.poll_accept();
        let Some(peer) = self.peer.as_mut() else {
            return LivePatchAttempt::Escalate(
                "live-patch agent not connected (binary lacks dev dispatch agent)".into(),
            );
        };
        if peer.slot_count == 0 {
            return LivePatchAttempt::Escalate("binary exported zero live dispatch slots".into());
        }
        if manifest.roots().len() > peer.slot_count {
            return LivePatchAttempt::Escalate("too few live dispatch slots".into());
        }
        let encoded = match manifest {
            PatchManifest::Direct { .. } => encode_patch_packet(peer.generation, obj_bytes),
            PatchManifest::Widened { boundaries, .. } => {
                encode_boundary_patch_packet(peer.generation, obj_bytes, boundaries)
            }
        };
        let pkt = match encoded {
            Ok(p) => p,
            Err(why) => return LivePatchAttempt::Escalate(why),
        };
        let _ = peer.reader.get_ref().set_write_timeout(Some(PATCH_IO_TIMEOUT));
        let _ = peer.reader.get_ref().set_read_timeout(Some(PATCH_IO_TIMEOUT));
        if let Err(err) = peer
            .reader
            .get_mut()
            .write_all(&pkt)
            .and_then(|()| peer.reader.get_mut().flush())
        {
            self.invalidate();
            return LivePatchAttempt::Escalate(format!("patch socket write failed ({err})"));
        }
        let ack = Instant::now();
        let mut reply = String::new();
        let outcome = match peer.reader.read_line(&mut reply) {
            Ok(0) => {
                self.invalidate();
                LivePatchAttempt::Escalate("live-patch agent closed connection".into())
            }
            Err(err) => {
                self.invalidate();
                LivePatchAttempt::Escalate(format!("patch socket read failed ({err})"))
            }
            Ok(_) => {
                let result = parse_agent_reply(&reply, peer, manifest, changed_paths, started);
                if matches!(result, LivePatchAttempt::Escalate(_)) && !confirmed_rejection(&reply) {
                    self.invalidate();
                }
                result
            }
        };
        super::trace::span(revision, "patch_ack", ack.elapsed());
        outcome
    }

    fn invalidate(&mut self) {
        // The agent may have published. Never retry against an unknown generation.
        self.peer = None;
        self.base = None;
        self.listener = None;
    }
}

fn confirmed_rejection(reply: &str) -> bool {
    reply.strip_suffix('\n')
        .and_then(|line| line.strip_prefix("REJECT "))
        .is_some_and(|why| !why.trim().is_empty())
}

impl Drop for PatchChannel {
    fn drop(&mut self) {
        self.peer = None;
        self.listener = None;
        let _ = fs::remove_file(&self.sock_path);
    }
}

fn parse_agent_reply(
    reply: &str,
    peer: &mut PatchPeer,
    manifest: &PatchManifest,
    changed_paths: Vec<PathBuf>,
    started: Instant,
) -> LivePatchAttempt {
    let Some(trimmed) = reply.strip_suffix('\n') else {
        return LivePatchAttempt::Escalate("truncated live patch reply".into());
    };
    let trimmed = trimmed.trim_end_matches('\r');
    if let Some(rest) = trimmed.strip_prefix("OK ") {
        let mut parts = rest.splitn(4, ' ');
        let (Some(new_gen), Some(patched_count), Some(unwind_fdes), Some(csv)) = (
            parts.next().and_then(|s| s.parse::<u64>().ok()),
            parts.next().and_then(|s| s.parse::<usize>().ok()),
            parts.next().and_then(|s| s.parse::<usize>().ok()),
            parts.next(),
        ) else {
            return LivePatchAttempt::Escalate("invalid live patch acknowledgement".into());
        };
        let symbols: Vec<String> = csv.split(',').map(str::to_owned).collect();
        let mut published = HashSet::new();
        if peer.generation.checked_add(1) != Some(new_gen)
            || patched_count > peer.slot_count
            || patched_count != symbols.len()
            || symbols.iter().any(|s| !valid_patch_symbol(s) || !published.insert(s))
        {
            return LivePatchAttempt::Escalate("inconsistent live patch acknowledgement".into());
        }
        // The loader reports global names in object order for both packet formats.
        let roots = manifest.roots();
        if roots.len() != patched_count || roots.iter().any(|name| !published.contains(name)) {
            return LivePatchAttempt::Escalate(
                "published slots differ from declared boundaries".into(),
            );
        }
        let (widened_inner, bodies) = match manifest {
            PatchManifest::Direct { active_bodies, .. } => (0, active_bodies),
            PatchManifest::Widened { widened_inner, active_bodies, .. } => {
                (*widened_inner, active_bodies)
            }
        };
        peer.active_bodies.clone_from(bodies);
        peer.last_widened = widened_inner > 0;
        peer.changed_paths = changed_paths;
        peer.generation = new_gen;
        return LivePatchAttempt::Patched {
            pid: peer.pid,
            generation: new_gen,
            patched_count,
            widened_inner,
            unwind_fdes,
            symbols,
            elapsed: started.elapsed(),
        };
    }
    if let Some(why) = trimmed.strip_prefix("REJECT ") {
        return LivePatchAttempt::Escalate(why.to_owned());
    }
    LivePatchAttempt::Escalate(format!("unexpected patch agent reply `{trimmed}`"))
}

/// Computes the exact file paths added, removed, or modified between two tree stamps.
pub(super) fn changed_paths(before: &TreeStamp, after: &TreeStamp) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for (path, stamp) in after {
        if before.get(path) != Some(stamp) {
            changed.push(path.clone());
        }
    }
    for path in before.keys() {
        if !after.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed
}

fn live_trace_enabled(env: &ConductorEnv) -> bool {
    env.text("WHIZZLER_LIVE_TRACE") == Some("1")
}

fn trace_revision(env: &mut ConductorEnv, proc_env: &ConductorEnv, revision: usize) {
    // A recorded recipe must never opt a later request into tracing.
    const KEY: &str = "__WHIZZLER_LIVE_TRACE_REVISION";
    env.remove(KEY);
    env.remove("WHIZZLER_LIVE_TRACE");
    if live_trace_enabled(proc_env) {
        env.set("WHIZZLER_LIVE_TRACE", "1");
        env.set(KEY, revision.to_string());
    }
}

enum PatchDiagSink<W> {
    Null,
    Trace(W),
}

impl<W: Write> PatchDiagSink<W> {
    fn for_env(env: &ConductorEnv, make_out: impl FnOnce() -> W) -> Self {
        if live_trace_enabled(env) {
            Self::Trace(make_out())
        } else {
            Self::Null
        }
    }
}

fn write_trace_line(out: &mut impl Write, bytes: &[u8]) {
    let _ = out.write_all(bytes);
    if !bytes.ends_with(b"\n") {
        let _ = out.write_all(b"\n");
    }
    let _ = out.flush();
}

fn emit_trace_stderr_line(out: &mut impl Write, line: &[u8]) {
    let trimmed = line.trim_ascii();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.starts_with(b"{")
        && let Ok(serde_json::Value::Object(obj)) =
            serde_json::from_slice::<serde_json::Value>(trimmed)
    {
        let msg_type = obj.get("$message_type").and_then(serde_json::Value::as_str);
        if matches!(msg_type, Some("artifact" | "future_incompat")) {
            return;
        }
        if matches!(msg_type, None | Some("unused_extern"))
            && obj
                .get("unused_extern_names")
                .and_then(serde_json::Value::as_array)
                .is_some_and(Vec::is_empty)
        {
            return;
        }
        if matches!(msg_type, None | Some("diagnostic")) {
            if let Some(rendered) = obj
                .get("rendered")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                write_trace_line(out, rendered.as_bytes());
                return;
            }
            if let Some(message) = obj
                .get("message")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                if let Some(level) = obj
                    .get("level")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    write_trace_line(out, format!("{level}: {message}\n").as_bytes());
                } else {
                    write_trace_line(out, message.as_bytes());
                }
                return;
            }
        }
    }
    write_trace_line(out, line);
}

impl<W: Write> DiagSink for PatchDiagSink<W> {
    fn stderr_line(&mut self, line: &[u8]) {
        if let Self::Trace(out) = self {
            emit_trace_stderr_line(out, line);
        }
    }

    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

fn patch_source(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "rs")
        && !path.file_name().is_some_and(|n| n == "build.rs")
}

/// Attempts an end-to-end in-process patch for `changed_files`:
/// 1. Validates only `.rs` source files (no manifest or `build.rs`) changed.
/// 2. Compiles + verifies an in-memory Mach-O/ELF live-patch object via `whizzlerd-v2`.
/// 3. Streams verified bytes over `WHIZZLER_PATCH_SOCK` and confirms `OK`.
///
/// Any failure returns [`LivePatchAttempt::Escalate`] with a one-line explanation so the
/// caller immediately triggers Phase 0 True Restart.
pub(super) fn try_live_patch(
    ctx: &Ctx,
    scratch_root: &Path,
    revision: usize,
    changed_files: &[PathBuf],
    channel: &mut PatchChannel,
) -> LivePatchAttempt {
    let started = Instant::now();
    if changed_files.is_empty() {
        return LivePatchAttempt::Escalate("no changed Rust source files detected".into());
    }
    for path in changed_files {
        if !patch_source(path) {
            let leaf = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            return LivePatchAttempt::Escalate(format!(
                "non-patchable file `{leaf}` modified"
            ));
        }
    }

    channel.poll_accept();
    let Some(peer) = channel.peer.as_ref() else {
        return LivePatchAttempt::Escalate(
            "live-patch agent not connected yet; rebuilding via True Restart".into(),
        );
    };
    let Some(recipe) = channel.recipe.as_ref() else {
        return LivePatchAttempt::Escalate(
            "no recorded build recipe for running executable".into(),
        );
    };
    let Some(base) = channel.base.as_ref().filter(|b| b.intact()) else {
        return LivePatchAttempt::Escalate("live patch base unavailable or changed".into());
    };
    let replay = Instant::now();
    let changed_files = peer.replay_paths(changed_files);
    // The entire acknowledged edit set must still have exactly one owner.
    // In particular a dirty executable must never hide a library edit.
    let owner = match &base.libraries {
        Some(libraries) => match libraries.select(&changed_files) {
            Ok(owner) => owner,
            Err(why) => return LivePatchAttempt::Escalate(why.into()),
        },
        None if changed_files.iter().all(|p| recipe.base_stamps.contains_key(p)) => None,
        None => return LivePatchAttempt::Escalate("unknown live patch source".into()),
    };
    let (recipe, abi) = owner.as_ref().map_or((recipe, base.abi.as_path()), |o| (o.recipe, o.abi));
    let Some(plugin) = recipe.plugin() else {
        return LivePatchAttempt::Escalate(
            "running executable was not compiled with Whizzler backend plugin".into(),
        );
    };
    let Some(engine_id) = recipe.engine_id() else {
        return LivePatchAttempt::Escalate("missing backend engine id in build recipe".into());
    };

    let files = PatchFiles::new(scratch_root, revision);

    let mut env = recipe.replay_env();
    peer.prepare_replay(&mut env);
    env.set("WHIZZLER_LIVE_PATCH_MODE", "1");
    env.remove(names::DELTA_BASELINE);
    env.set("WHIZZLER_LIVE_ABI_SIDECAR", abi.as_os_str());
    let home = whizzler_depot::home_base();
    let proc_env = ConductorEnv::inherit();
    trace_revision(&mut env, &proc_env, revision);
    let knobs = Knobs::read(&proc_env);
    let berths = explicit_pool_workers(&proc_env, knobs.pool_size);
    let claimed = env.present_value(names::CACHE_ROOT).map(PathBuf::from);

    let prune = !knobs.hotedit_prune_off && !peer.predict_widening(&changed_files);
    let order = CrewOrder {
        cwd: recipe.cwd.clone(),
        args: recipe.argv.clone(),
        env: crew_env(&env),
        hotpatch_base: Some(base.exe.clone()),
        hotpatch_out: Some(files.object.clone()),
        live_patch: true,
        changed_files,
        prune_untouched: prune,
        strip_incremental: Some(true),
        ..CrewOrder::default()
    };
    let job = CrewJob {
        home: &home,
        self_exe: &ctx.self_exe,
        explicit_exe: knobs.pool_exe.as_deref(),
        berths,
        rustc: &recipe.rustc,
        engine_id: &engine_id,
        plugin: &plugin,
        claimed_root: claimed.as_deref(),
        krate: &recipe.krate,
        env: &env,
        order,
    };

    let mut sink = PatchDiagSink::for_env(&proc_env, io::stderr);
    super::trace::span(revision, "patch_replay", replay.elapsed());
    let pool = Instant::now();
    let result = run_job_with_detail(&job, &mut sink);
    super::trace::span(revision, "patch_pool", pool.elapsed());
    let (reply, detail) = match result {
        Ok(res) => res,
        Err(why) => {
            return LivePatchAttempt::Escalate(
                why.unwrap_or_else(|| "resident compiler pool unavailable".into()),
            );
        }
    };

    if let Ok(elapsed) = Duration::try_from_secs_f64(reply.compile_ms / 1000.0) {
        super::trace::span(revision, "patch_daemon", elapsed);
    }
    if !reply.ok || reply.exit_code != 0 || !reply.delta_hit {
        let reason = detail.unwrap_or_else(|| {
            if !reply.ok || reply.exit_code != 0 {
                format!("compile check failed (exit {})", reply.exit_code)
            } else {
                "edit not eligible for in-process patch".into()
            }
        });
        return LivePatchAttempt::Escalate(reason);
    }

    let read = Instant::now();
    let result = files.read();
    super::trace::span(revision, "patch_manifest", read.elapsed());
    let (obj_bytes, manifest) = match result {
        Ok(result) => result,
        Err(why) => return LivePatchAttempt::Escalate(why),
    };
    if let Some(trace) = manifest.trace(&proc_env) {
        ctx.voice.note(&trace);
    }
    if owner.is_some() && !matches!(manifest, PatchManifest::Widened { .. }) {
        return LivePatchAttempt::Escalate("missing workspace boundary verification".into());
    }
    if !base.intact() || owner.as_ref().is_some_and(|o| !o.intact()) {
        return LivePatchAttempt::Escalate("live patch inputs changed during compilation".into());
    }
    channel.send_patch_object(&obj_bytes, &manifest, job.order.changed_files, started, revision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn changed_paths_detects_modified_added_and_removed_files() {
        use std::time::UNIX_EPOCH;
        let mut before: TreeStamp = BTreeMap::new();
        before.insert(PathBuf::from("src/a.rs"), (Some(UNIX_EPOCH + Duration::from_secs(10)), 100));
        before.insert(PathBuf::from("src/b.rs"), (Some(UNIX_EPOCH + Duration::from_secs(20)), 200));
        let mut after = before.clone();
        after.insert(PathBuf::from("src/a.rs"), (Some(UNIX_EPOCH + Duration::from_secs(12)), 101));
        after.remove(Path::new("src/b.rs"));
        after.insert(PathBuf::from("src/c.rs"), (Some(UNIX_EPOCH + Duration::from_secs(5)), 300));

        assert_eq!(
            changed_paths(&before, &after),
            vec![
                PathBuf::from("src/a.rs"),
                PathBuf::from("src/b.rs"),
                PathBuf::from("src/c.rs"),
            ]
        );
    }

    fn direct_manifest(path: &Path, object: &[u8]) -> serde_json::Value {
        serde_json::json!({
            "format": "wz-live-patch-v1",
            "object_path": path,
            "object_bytes": object.len(),
            "root_symbols": ["bar", "foo"],
            "defined_functions": ["foo", "bar"],
            "private_definitions": ["inner"],
            "active_bodies": {"app::foo": "1".repeat(32)},
        })
    }

    fn widened_manifest(path: &Path, object: &[u8]) -> serde_json::Value {
        serde_json::json!({
            "format": "wz-live-patch-v2",
            "object_path": path,
            "object_bytes": object.len(),
            "object_blake3": blake3::hash(object).to_hex().as_str(),
            "root_symbols": ["foo", "bar"],
            "defined_functions": ["bar", "foo"],
            "private_definitions": ["inner"],
            "active_bodies": {"app::inner": "2".repeat(32)},
            "boundaries": ["foo", "bar"],
            "widened_inner": 1,
            "group_graph": [["foo", "inner"], ["bar", "inner"]],
        })
    }

    #[test]
    fn both_protocols_require_valid_active_bodies() {
        use serde_json::json;
        let path = Path::new("patch.o");
        let obj = b"obj";
        for mut doc in [direct_manifest(path, obj), widened_manifest(path, obj)] {
            let parse =
                |v: &serde_json::Value| PatchManifest::parse(v.to_string().as_bytes(), path, obj);
            doc.as_object_mut().unwrap().remove("active_bodies");
            assert!(parse(&doc).is_err());
            for invalid in [
                json!(null),
                json!([]),
                json!({" ": "1".repeat(32)}),
                json!({"f": 1}),
                json!({"f": "abc"}),
                json!({"f": "z".repeat(32)}),
            ] {
                doc["active_bodies"] = invalid;
                assert!(parse(&doc).is_err());
            }
            doc["active_bodies"] = json!({});
            assert!(parse(&doc).is_ok());
        }
    }

    #[test]
    fn manifest_controls_protocol_and_trace_and_is_removed_with_object() {
        let dir = crate::chores::burrow::scratch_den("patch-files");
        let files = PatchFiles::new(&dir, 7);
        assert_eq!(files.manifest, dir.join("live-patch-rev-7.o.json"));
        fs::write(&files.object, b"obj1").unwrap();
        assert!(files.read().is_err());
        let direct = direct_manifest(&files.object, b"obj1");
        fs::write(&files.manifest, direct.to_string()).unwrap();
        assert!(matches!(files.read().unwrap().1, PatchManifest::Direct { .. }));

        let doc = widened_manifest(&files.object, b"obj1");
        fs::write(&files.manifest, doc.to_string()).unwrap();
        let (_, manifest) = files.read().unwrap();
        let env = |value| ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_TRACE", value)]);
        assert!(manifest.trace(&env("0")).is_none());
        let trace = manifest.trace(&env("1")).unwrap();
        assert!(trace.contains(r#"[("foo", "inner"), ("bar", "inner")]"#));
        fs::write(&files.object, b"obj2").unwrap();
        assert!(files.read().unwrap_err().contains("digest"));
        drop(files);
        fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn direct_manifest_requires_exact_global_roots() {
        use serde_json::json;
        let path = Path::new("patch.o");
        let object = b"test";
        let valid = direct_manifest(path, object);
        let rejected = |v: &serde_json::Value| {
            assert!(PatchManifest::parse(v.to_string().as_bytes(), path, object).is_err());
        };
        for (key, bad) in [
            ("defined_functions", json!(null)),
            ("defined_functions", json!(["bar", "inner"])),
            ("defined_functions", json!(["bar", "foo", "other"])),
            ("root_symbols", json!(["bar", "bar"])),
            ("private_definitions", json!(["foo"])),
            ("object_blake3", json!(null)),
            ("boundaries", json!(["bar", "foo"])),
            ("widened_inner", json!(0)),
            ("group_graph", json!([])),
        ] {
            let mut doc = valid.clone();
            doc[key] = bad;
            rejected(&doc);
        }
        let too_many: Vec<_> = (0..9).map(|i| format!("root{i}")).collect();
        for roots in [json!([]), json!(["a,b"]), json!(["drop_in_place"]), json!(too_many)] {
            let mut doc = valid.clone();
            doc["root_symbols"] = roots.clone();
            doc["defined_functions"] = roots;
            rejected(&doc);
        }
    }

    #[test]
    fn malformed_widening_never_downgrades_to_wzp1() {
        use serde_json::json;
        let path = Path::new("patch.o");
        let object = b"test";
        let valid = widened_manifest(path, object);
        let rejected = |v: &serde_json::Value| {
            assert!(PatchManifest::parse(v.to_string().as_bytes(), path, object).is_err());
        };
        for (key, bad) in [
            ("format", json!("wz-live-patch-v1")),
            ("format", json!("wz-live-patch-v3")),
            ("object_path", json!("other.o")),
            ("object_bytes", json!(5)),
            ("object_blake3", json!(null)),
            ("boundaries", json!(["foo", "other"])),
            ("defined_functions", json!(["foo", "inner"])),
            ("private_definitions", json!(["foo"])),
            ("private_definitions", json!(["inner", "inner"])),
            ("private_definitions", json!([])),
            ("widened_inner", json!(-1)),
            ("widened_inner", json!(999)),
            ("group_graph", json!([["", ""]])),
            ("group_graph", json!([["foo", " "]])),
            ("group_graph", json!([["incomplete"]])),
        ] {
            let mut doc = valid.clone();
            doc[key] = bad;
            rejected(&doc);
        }
        let mut duplicate = valid.clone();
        for field in ["root_symbols", "boundaries", "defined_functions"] {
            duplicate[field] = json!(["foo", "foo"]);
        }
        rejected(&duplicate);
        let mut doc = valid;
        doc.as_object_mut().unwrap().remove("boundaries");
        rejected(&doc);
        for count in [0, 9] {
            let names: Vec<_> = (0..count).map(|i| format!("b{i}")).collect();
            doc["root_symbols"] = json!(names);
            doc["boundaries"] = json!(names);
            doc["defined_functions"] = json!(names);
            rejected(&doc);
        }
    }

    #[test]
    fn widened_count_is_independent_of_trace_edges() {
        let path = Path::new("patch.o");
        let object = b"test";
        let mut doc = widened_manifest(path, object);
        doc["private_definitions"] = serde_json::json!(["inner", "local_data"]);
        for edges in [serde_json::json!([]), serde_json::json!([["shim", "inner"]])] {
            doc["group_graph"] = edges;
            assert!(matches!(
                PatchManifest::parse(doc.to_string().as_bytes(), path, object),
                Ok(PatchManifest::Widened { widened_inner: 1, .. })
            ));
        }
    }

    fn patch_recipe(dir: &Path) -> Recipe {
        let built = dir.join("app");
        let dep = dir.join("libdep.rlib");
        let abi = sidecar(&built, "whizzler-abi");
        fs::create_dir_all(abi.parent().unwrap()).unwrap();
        fs::write(&built, b"old").unwrap();
        fs::write(&abi, b"original ABI").unwrap();
        fs::write(&dep, b"dep").unwrap();
        let doc = serde_json::json!({
            "recipe": 1, "exe": true, "crate": "app", "setup_print": "",
            "rlib": built, "rlib_stamp": whizzler_depot::artifact_stamp(&built),
            "abi_stamp": whizzler_depot::artifact_stamp(&abi),
            "cwd": dir, "rustc": "rustc", "argv": ["--extern", "dep=libdep.rlib", "main.rs"],
            "extern_stamps": BTreeMap::from([(&dep, crate::splice::image::rlib_identity(&dep))]),
            "envs": [], "env_deps": [], "base_stamps": {}
        });
        Recipe::parse(&doc.to_string()).unwrap().write().unwrap();
        Recipe::for_live_exe(&built).unwrap()
    }

    #[test]
    fn patch_base_rejects_unrecorded_or_replaced_extern_before_pin() {
        let dir = crate::chores::burrow::scratch_den("patch-extern");
        let recipe = patch_recipe(&dir);
        let staged = dir.join("staged");
        fs::copy(&recipe.rlib, &staged).unwrap();

        let mut incomplete = recipe.clone();
        incomplete.extern_stamps.clear();
        assert!(PatchBase::pin(&incomplete, &staged).is_none());
        assert!(!staged.with_added_extension("whizzler-abi").exists());

        let replacement = dir.join("replacement.rlib");
        fs::write(&replacement, b"new").unwrap();
        fs::rename(replacement, dir.join("libdep.rlib")).unwrap();
        assert!(PatchBase::pin(&recipe, &staged).is_none());
        assert!(!staged.with_added_extension("whizzler-abi").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn staged_image_comparison_checks_short_final_block_and_length() {
        let dir = crate::chores::burrow::scratch_den("patch-image");
        let a = dir.join("built");
        let b = dir.join("staged");
        let mut bytes = vec![0; 128 * 1024 + 1];
        fs::write(&a, &bytes).unwrap();
        fs::write(&b, &bytes).unwrap();
        assert!(Recipe::same_live_image(&a, &b).unwrap());
        *bytes.last_mut().unwrap() = 1;
        fs::write(&b, &bytes).unwrap();
        assert!(!Recipe::same_live_image(&a, &b).unwrap());
        bytes.pop();
        fs::write(&b, &bytes).unwrap();
        assert!(!Recipe::same_live_image(&a, &b).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prepared_patch_must_still_match_after_signing_or_approval() {
        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "patch-mount");
        let recipe = patch_recipe(&dir);
        let staged = dir.join("staged");
        fs::copy(&recipe.rlib, &staged).unwrap();
        let base = PatchBase::pin(&recipe, &staged).unwrap();
        let mut channel = PatchChannel::bind(dir.join("patch.sock"), Some((recipe, base))).unwrap();
        // Same content and path but a fresh inode, as with atomic replacement.
        fs::copy(&staged, dir.join("replacement")).unwrap();
        fs::rename(dir.join("replacement"), &staged).unwrap();
        channel.initialize(42, &staged);
        assert!(channel.base.is_none());
        assert!(channel.hello_until.is_none());
        drop(channel);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn patch_base_survives_replacement_but_rejects_mixed_inputs() {
        let dir = crate::chores::burrow::scratch_den("patch-base");
        let recipe = patch_recipe(&dir);
        let built = dir.join("app");
        let dep = dir.join("libdep.rlib");
        let abi = sidecar(&built, "whizzler-abi");
        let staged = dir.join("staged");
        fs::write(&staged, b"new").unwrap();
        assert!(PatchBase::pin(&recipe, &staged).is_none());
        fs::copy(&built, &staged).unwrap();
        let base = PatchBase::pin(&recipe, &staged).unwrap();
        assert!(base.can_mount(&recipe, &staged));
        assert!(!base.can_mount(&recipe, &built));

        // A successor overwrites all Cargo outputs and then fails readiness.
        fs::write(&built, b"new").unwrap();
        fs::write(&abi, b"replacement ABI").unwrap();
        fs::remove_file(crate::hotedit::recipe::recipe_path(&built)).unwrap();
        assert!(base.intact());
        assert!(!base.can_mount(&recipe, &staged));
        assert_eq!(fs::read(&base.exe).unwrap(), b"old");
        assert_eq!(fs::read(&base.abi).unwrap(), b"original ABI");
        fs::write(&dep, b"new dependency").unwrap();
        assert!(!base.intact());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn patch_channel_refuses_other_pids_and_retires_on_truncated_rejection() {
        use std::net::Shutdown;
        use std::os::unix::net::UnixStream;

        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "patch-ack");
        let sock = dir.join("patch.sock");
        let mut chan = PatchChannel::bind(sock.clone(), None).unwrap();
        let mut wrong = UnixStream::connect(&sock).unwrap();
        writeln!(wrong, "HELLO 99 1").unwrap();
        chan.initialize(42, &dir.join("stage"));
        assert!(chan.peer.is_none());
        let before = TreeStamp::new();
        let after = TreeStamp::from([(PathBuf::from("src/lib.rs"), (None, 7))]);
        assert!(!chan.awaiting_agent(&before, &after));
        chan.hello_until = Some(Instant::now());
        assert!(!chan.awaiting_agent(&before, &after));
        chan.hello_until = Some(Instant::now() + Duration::from_secs(2));
        assert!(chan.awaiting_agent(&before, &after));
        assert!(!chan.awaiting_agent(&before, &before));
        for other in ["build.rs", "crate/build.rs", "Cargo.toml", "README.md"] {
            let mut mixed = after.clone();
            mixed.insert(PathBuf::from(other), (None, 1));
            assert!(!chan.awaiting_agent(&before, &mixed));
            assert!(!chan.awaiting_agent(&mixed, &before));
        }
        let mut agent = UnixStream::connect(&sock).unwrap();
        agent.write_all(b"HELLO 42 1\nREJECT incomplete").unwrap();
        agent.shutdown(Shutdown::Write).unwrap();
        chan.poll_accept();
        assert_eq!(chan.peer.as_ref().unwrap().pid, 42);
        assert!(!chan.awaiting_agent(&before, &after));
        let manifest =
            PatchManifest::Direct { roots: vec!["foo".into()], active_bodies: "{}".into() };
        assert!(matches!(
            chan.send_patch_object(b"obj", &manifest, vec![], Instant::now(), 1),
            LivePatchAttempt::Escalate(why) if why.contains("truncated")
        ));
        assert!(chan.peer.is_none() && chan.listener.is_none());
        drop(chan);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn patch_channel_handshakes_and_parses_ok_and_reject() {
        use std::os::unix::net::UnixStream;

        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "patch-chan");
        let sock = dir.join("patch.sock");
        let mut chan = PatchChannel::bind(sock.clone(), None).unwrap();
        chan.initialize(4242, &dir.join("stage"));

        let client = std::thread::spawn(move || {
            let mut s = UnixStream::connect(&sock).unwrap();
            writeln!(s, "HELLO 4242 3").unwrap();
            s.flush().unwrap();
            let mut hdr = [0u8; 16];
            use std::io::Read as _;
            s.read_exact(&mut hdr).unwrap();
            assert_eq!(&hdr[0..4], b"WZP1");
            let len = u32::from_be_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let mut body = vec![0u8; len];
            s.read_exact(&mut body).unwrap();
            writeln!(s, "OK 1 2 1 foo,bar").unwrap();
            s.flush().unwrap();

            // Second patch must include the exact ordered WZP2 list before the payload.
            let mut packet = [0u8; 31];
            s.read_exact(&mut packet).unwrap();
            assert_eq!(&packet[..4], b"WZP2");
            assert_eq!(&packet[4..12], &1u64.to_be_bytes());
            assert_eq!(&packet[12..16], &4u32.to_be_bytes());
            assert_eq!(&packet[16..], b"\x02\x00\x03foo\x00\x03barobj2");
            writeln!(s, "OK 2 2 1 bar,foo").unwrap();

            s.read_exact(&mut packet).unwrap();
            assert_eq!(&packet[4..12], &2u64.to_be_bytes());
            writeln!(s, "REJECT missing symbol bar").unwrap();
            s.read_exact(&mut packet).unwrap();
            assert_eq!(&packet[4..12], &2u64.to_be_bytes());
            writeln!(s, "OK 3 2 1 foo,inner").unwrap();
            s.flush().unwrap();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while chan.peer.is_none() && Instant::now() < deadline {
            chan.poll_accept();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(chan.peer.is_some());

        let path = Path::new("patch.o");
        let doc = direct_manifest(path, b"obj1");
        let direct = PatchManifest::parse(doc.to_string().as_bytes(), path, b"obj1").unwrap();
        let peer = chan.peer.as_mut().unwrap();
        for reply in [
            "OK 0 2 1 foo,bar\n",
            "OK 2 2 1 foo,bar\n",
            "OK 1 2 1 foo,foo\n",
            "OK 1 1 1 foo\n",
            "OK 1 2 1 foo,inner\n",
            "OK 1 3 1 foo,bar,other\n",
        ] {
            assert!(matches!(
                parse_agent_reply(reply, peer, &direct, vec![], Instant::now()),
                LivePatchAttempt::Escalate(_)
            ));
            assert_eq!(peer.generation, 0);
            assert_eq!(peer.active_bodies, "{}");
            assert!(peer.changed_paths.is_empty());
        }

        let a = PathBuf::from("a.rs");
        let b = PathBuf::from("b.rs");
        let mut env = ConductorEnv::from_text_pairs(&[(ACTIVE_BODIES_ENV, "stale")]);
        peer.prepare_replay(&mut env);
        let files = peer.replay_paths(std::slice::from_ref(&a));
        assert_eq!(env.text(ACTIVE_BODIES_ENV), Some("{}"));
        assert_eq!(files, [a.clone()]);
        match chan.send_patch_object(b"obj1", &direct, files, Instant::now(), 2) {
            LivePatchAttempt::Patched {
                pid,
                generation,
                patched_count,
                unwind_fdes,
                symbols,
                widened_inner: 0,
                ..
            } => {
                assert_eq!(pid, 4242);
                assert_eq!(generation, 1);
                assert_eq!(patched_count, 2);
                assert_eq!(unwind_fdes, 1);
                assert_eq!(symbols, vec!["foo", "bar"]);
            }
            other => panic!("expected Patched, got {other:?}"),
        }

        let peer = chan.peer.as_ref().unwrap();
        peer.prepare_replay(&mut env);
        let files = peer.replay_paths(&[b.clone(), a.clone()]);
        assert!(!peer.predict_widening(&files));
        assert_eq!(env.text(ACTIVE_BODIES_ENV).unwrap(), doc["active_bodies"].to_string());
        assert_eq!(files, [a.clone(), b.clone()]);
        let doc = widened_manifest(path, b"obj2");
        let manifest = PatchManifest::parse(doc.to_string().as_bytes(), path, b"obj2").unwrap();
        assert!(matches!(
            chan.send_patch_object(b"obj2", &manifest, files, Instant::now(), 3),
            LivePatchAttempt::Patched {
                generation: 2,
                patched_count: 2,
                widened_inner: 1,
                ..
            }
        ));
        let peer = chan.peer.as_ref().unwrap();
        peer.prepare_replay(&mut env);
        let files = peer.replay_paths(&[PathBuf::from("c.rs")]);
        assert!(peer.predict_widening(&[a.clone(), b.clone()]));
        assert!(!peer.predict_widening(&files));
        assert_eq!(env.text(ACTIVE_BODIES_ENV).unwrap(), doc["active_bodies"].to_string());
        assert_eq!(files, [a.clone(), b.clone(), PathBuf::from("c.rs")]);

        let mut rejected = doc.clone();
        rejected["active_bodies"] = serde_json::json!({});
        let candidate =
            PatchManifest::parse(rejected.to_string().as_bytes(), path, b"obj2").unwrap();
        match chan.send_patch_object(b"obj2", &candidate, files, Instant::now(), 4) {
            LivePatchAttempt::Escalate(why) => assert_eq!(why, "missing symbol bar"),
            other => panic!("expected Escalate, got {other:?}"),
        }
        let peer = chan.peer.as_ref().unwrap();
        assert_eq!(peer.generation, 2);
        assert_eq!(peer.active_bodies, doc["active_bodies"].to_string());
        assert_eq!(peer.changed_paths, [a, b]);
        assert!(matches!(
            chan.send_patch_object(b"obj2", &manifest, vec![], Instant::now(), 5),
            LivePatchAttempt::Escalate(why) if why.contains("boundaries")
        ));
        assert!(chan.peer.is_none());

        client.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn patch_trace_ignores_stale_recipe_revision() {
        let key = "__WHIZZLER_LIVE_TRACE_REVISION";
        let mut env = ConductorEnv::from_text_pairs(&[(key, "17")]);
        trace_revision(&mut env, &ConductorEnv::default(), 18);
        assert_eq!(env.text(key), None);
        let on = ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_TRACE", "1")]);
        trace_revision(&mut env, &on, 19);
        assert_eq!(env.text(key), Some("19"));
    }

    #[test]
    fn patch_diag_sink_is_silent_by_default_and_skips_writer_creation() {
        let env = |value| ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_TRACE", value)]);
        let mut called = false;
        for proc_env in [ConductorEnv::default(), env("0"), env("true")] {
            let mut sink = PatchDiagSink::for_env(&proc_env, || -> Vec<u8> {
                called = true;
                Vec::new()
            });
            sink.stderr_line(
                br#"{"$message_type":"diagnostic","level":"error","rendered":"error: boom\n"}"#,
            );
            sink.stderr_line(b"error: plain stderr\n");
            sink.stdout_bytes(b"stdout bytes");
            assert!(matches!(sink, PatchDiagSink::Null));
        }
        assert!(!called);
    }

    #[test]
    fn patch_diag_sink_emits_compiler_stderr_when_live_trace_enabled() {
        use crate::pool::wire::{CrewReply, FrameVerdict, pump_frames_with_detail};

        let frame = |tag: u8, payload: &[u8]| {
            let mut out = vec![tag];
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(payload);
            out
        };

        let mut wire = Vec::new();
        wire.extend(frame(
            b'E',
            b"{\"$message_type\":\"artifact\",\"artifact\":\"app.d\",\"emit\":\"dep-info\"}\n\
              {\"$message_type\":\"future_incompat\",\"future_incompat_report\":[]}\n\
              {\"$message_type\":\"unused_extern\",\"unused_extern_names\":[]}\n\
              {\"$message_type\":\"diagnostic\",\"level\":\"error\",\"message\":\"cannot find value `x`\",\"rendered\":\"error[E0425]: cannot find value `x`\\n --> src/main.rs:2:5\\n\"}\n\
              {\"$message_type\":\"diagnostic\",\"level\":\"error\",\"message\":\"aborting due to 1 previous error\"}\n\
              error: fallback plain stderr\n\
              trailing backend detail",
        ));
        wire.extend(frame(b'O', b"stdout must stay ignored\n"));
        wire.extend(frame(b'E', b"\nwz-live-trace rev=9 phase=patch_verify us=7\n"));
        wire.extend(frame(
            b'R',
            b"{\"ok\":false,\"exit_code\":1,\"compile_ms\":1.5,\"delta_hit\":false}\n",
        ));

        let env = ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_TRACE", "1")]);
        let mut sink = PatchDiagSink::for_env(&env, Vec::<u8>::new);
        let (verdict, detail) = pump_frames_with_detail(&mut wire.as_slice(), &mut sink);
        assert_eq!(
            verdict,
            FrameVerdict::Replied {
                reply: CrewReply {
                    ok: false,
                    exit_code: 1,
                    compile_ms: 1.5,
                    delta_hit: false,
                },
                streamed: true,
            }
        );
        assert_eq!(detail, None);

        let PatchDiagSink::Trace(buf) = sink else {
            panic!("expected Trace sink when WHIZZLER_LIVE_TRACE=1");
        };
        let emitted = String::from_utf8(buf).unwrap();
        assert_eq!(
            emitted,
            "error[E0425]: cannot find value `x`\n --> src/main.rs:2:5\n\
             error: aborting due to 1 previous error\n\
             error: fallback plain stderr\n\
             trailing backend detail\n\
             wz-live-trace rev=9 phase=patch_verify us=7\n"
        );
    }
}
