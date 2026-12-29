//! Phase 1 supervisor-side live-patch coordinator for `whizzler live --patch`.
//!
//! Manages the per-revision `WHIZZLER_PATCH_SOCK` Unix domain channel to the child's
//! in-process `wz-patcher` agent, invokes `whizzlerd-v2` in `live_patch: true` mode
//! against the running binary's recorded recipe + ABI sidecar, streams verified
//! Mach-O/ELF object bytes framed with `WZP1`, and reports a concise escalation reason
//! whenever an edit must fall back to Phase 0 True Restart.

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(unix)]
use wz_patcher::live_loader::agent::encode_patch_packet;
use wz_runtime::conductor::driver_contract::delta_dir_for;

#[cfg(not(unix))]
fn encode_patch_packet(expected_generation: u64, obj_bytes: &[u8]) -> Result<Vec<u8>, String> {
    const MAX_PATCH_OBJ_BYTES: usize = 32 * 1024 * 1024;
    let len = u32::try_from(obj_bytes.len())
        .ok()
        .filter(|&n| (n as usize) <= MAX_PATCH_OBJ_BYTES && n > 0)
        .ok_or_else(|| format!("patch object length {} out of bounds", obj_bytes.len()))?;
    let mut pkt = Vec::with_capacity(16 + obj_bytes.len());
    pkt.extend_from_slice(b"WZP1");
    pkt.extend_from_slice(&expected_generation.to_be_bytes());
    pkt.extend_from_slice(&len.to_be_bytes());
    pkt.extend_from_slice(obj_bytes);
    Ok(pkt)
}

use crate::chores::live::TreeStamp;
use crate::chores::live::ipc::{LiveListener, LiveStream};
use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::envplan::names;
use crate::hotedit::recipe::{Recipe, recipe_path};
use crate::pool::wire::CrewOrder;
use crate::pool::{CrewJob, crew_env, explicit_pool_workers, run_job_with_detail};
use crate::seams::{Ctx, DiagSink};

const PATCH_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Active or pending live-patch IPC connection for one running child revision.
pub(super) struct PatchChannel {
    sock_path: PathBuf,
    listener: Option<LiveListener>,
    peer: Option<PatchPeer>,
    built_exe: PathBuf,
}

struct PatchPeer {
    reader: BufReader<LiveStream>,
    pid: u32,
    slot_count: usize,
    generation: u64,
}

/// Outcome of attempting a Phase 1 in-process hot patch on a saved edit.
#[derive(Debug)]
pub(super) enum LivePatchAttempt {
    /// Patch verified by `whizzlerd-v2` and atomically published in-process.
    Patched {
        pid: u32,
        generation: u64,
        patched_count: usize,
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
    pub(super) fn bind(sock_path: PathBuf, built_exe: PathBuf) -> io::Result<Self> {
        let _ = fs::remove_file(&sock_path);
        let listener = LiveListener::bind(&sock_path)?;
        let _ = listener.set_nonblocking(true);
        Ok(Self {
            sock_path,
            listener: Some(listener),
            peer: None,
            built_exe,
        })
    }

    pub(super) fn sock_path(&self) -> &Path {
        &self.sock_path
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
        if reader.read_line(&mut line).is_err() {
            return;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && parts[0] == "HELLO" {
            let pid = parts[1].parse::<u32>().unwrap_or(0);
            let slot_count = parts[2].parse::<usize>().unwrap_or(0);
            self.peer = Some(PatchPeer {
                reader,
                pid,
                slot_count,
                generation: 0,
            });
            // Single agent per child revision; drop the listening socket once connected.
            self.listener = None;
        }
    }

    /// Sends one verified patch object over the active agent socket and parses `OK`/`REJECT`.
    fn send_patch_object(&mut self, obj_bytes: &[u8], started: Instant) -> LivePatchAttempt {
        self.poll_accept();
        let Some(peer) = self.peer.as_mut() else {
            return LivePatchAttempt::Escalate(
                "live-patch agent not connected (binary lacks dev dispatch agent)".into(),
            );
        };
        if peer.slot_count == 0 {
            return LivePatchAttempt::Escalate("binary exported zero live dispatch slots".into());
        }
        let pkt = match encode_patch_packet(peer.generation, obj_bytes) {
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
            self.peer = None;
            return LivePatchAttempt::Escalate(format!("patch socket write failed ({err})"));
        }
        let mut reply = String::new();
        match peer.reader.read_line(&mut reply) {
            Ok(0) => {
                self.peer = None;
                LivePatchAttempt::Escalate("live-patch agent closed connection".into())
            }
            Err(err) => {
                self.peer = None;
                LivePatchAttempt::Escalate(format!("patch socket read failed ({err})"))
            }
            Ok(_) => parse_agent_reply(&reply, peer, started),
        }
    }
}

impl Drop for PatchChannel {
    fn drop(&mut self) {
        self.peer = None;
        self.listener = None;
        let _ = fs::remove_file(&self.sock_path);
    }
}

fn parse_agent_reply(reply: &str, peer: &mut PatchPeer, started: Instant) -> LivePatchAttempt {
    let trimmed = reply.trim_end_matches(['\r', '\n']);
    if let Some(rest) = trimmed.strip_prefix("OK ") {
        let mut parts = rest.splitn(4, ' ');
        let new_gen = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(peer.generation + 1);
        let patched_count = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let unwind_fdes = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let symbols: Vec<String> = parts
            .next()
            .map(|csv| csv.split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect())
            .unwrap_or_default();
        peer.generation = new_gen;
        return LivePatchAttempt::Patched {
            pid: peer.pid,
            generation: new_gen,
            patched_count,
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

struct NullDiagSink;

impl DiagSink for NullDiagSink {
    fn stderr_line(&mut self, _line: &[u8]) {}
    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

/// Attempts an end-to-end Phase 1 in-process patch for `changed_files`:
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
    channel.poll_accept();
    if channel.peer.is_none() {
        return LivePatchAttempt::Escalate(
            "live-patch agent not connected yet; rebuilding via True Restart".into(),
        );
    }
    if changed_files.is_empty() {
        return LivePatchAttempt::Escalate("no changed Rust source files detected".into());
    }
    for path in changed_files {
        let is_rs = path.extension().is_some_and(|e| e == "rs");
        let is_build_rs = path.file_name().is_some_and(|n| n == "build.rs");
        if !is_rs || is_build_rs {
            let leaf = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            return LivePatchAttempt::Escalate(format!(
                "non-patchable file `{leaf}` modified"
            ));
        }
    }

    let built_exe = channel.built_exe.clone();
    let rec_path = recipe_path(&built_exe);
    let Some(recipe) = Recipe::read(&rec_path) else {
        return LivePatchAttempt::Escalate(
            "no recorded build recipe for running executable".into(),
        );
    };
    let Some(plugin) = recipe.plugin() else {
        return LivePatchAttempt::Escalate(
            "running executable was not compiled with Whizzler backend plugin".into(),
        );
    };
    let Some(engine_id) = recipe.engine_id() else {
        return LivePatchAttempt::Escalate("missing backend engine id in build recipe".into());
    };

    let abi_sidecar = delta_dir_for(&built_exe).join(format!(
        "{}.whizzler-abi",
        built_exe
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    ));
    let out_obj = scratch_root.join(format!("live-patch-rev-{revision}.o"));
    let _ = fs::remove_file(&out_obj);

    let mut env = recipe.replay_env();
    env.set("WHIZZLER_LIVE_PATCH_MODE", "1");
    if abi_sidecar.is_file() {
        env.set("WHIZZLER_LIVE_ABI_SIDECAR", abi_sidecar.to_string_lossy().into_owned());
    }
    let home = whizzler_depot::home_base();
    let proc_env = ConductorEnv::inherit();
    let knobs = Knobs::read(&proc_env);
    let berths = explicit_pool_workers(&proc_env, knobs.pool_size);
    let claimed = env.present_value(names::CACHE_ROOT).map(PathBuf::from);

    let order = CrewOrder {
        cwd: recipe.cwd.clone(),
        args: recipe.argv.clone(),
        env: crew_env(&env),
        hotpatch_base: Some(built_exe),
        hotpatch_out: Some(out_obj.clone()),
        live_patch: true,
        changed_files: changed_files.to_vec(),
        prune_untouched: !knobs.hotedit_prune_off,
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

    let mut sink = NullDiagSink;
    let (reply, detail) = match run_job_with_detail(&job, &mut sink) {
        Ok(res) => res,
        Err(why) => {
            return LivePatchAttempt::Escalate(
                why.unwrap_or_else(|| "resident compiler pool unavailable".into()),
            );
        }
    };

    if !reply.ok || !reply.delta_hit {
        let reason = detail.unwrap_or_else(|| {
            if !reply.ok {
                format!("compile check failed (exit {})", reply.exit_code)
            } else {
                "edit not eligible for in-process patch".into()
            }
        });
        let _ = fs::remove_file(&out_obj);
        return LivePatchAttempt::Escalate(reason);
    }

    let obj_bytes = match fs::read(&out_obj) {
        Ok(bytes) if !bytes.is_empty() => bytes,
        Ok(_) => return LivePatchAttempt::Escalate("verified patch object was empty".into()),
        Err(err) => {
            return LivePatchAttempt::Escalate(format!("failed reading live patch object ({err})"));
        }
    };
    let _ = fs::remove_file(&out_obj);

    channel.send_patch_object(&obj_bytes, started)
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

    #[cfg(unix)]
    #[test]
    fn patch_channel_handshakes_and_parses_ok_and_reject() {
        use std::os::unix::net::UnixStream;

        let dir = crate::chores::burrow::scratch_den("patch-chan");
        let sock = dir.join("patch.sock");
        let mut chan = PatchChannel::bind(sock.clone(), dir.join("app")).unwrap();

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

            s.read_exact(&mut hdr).unwrap();
            let len2 = u32::from_be_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let mut body2 = vec![0u8; len2];
            s.read_exact(&mut body2).unwrap();
            writeln!(s, "REJECT missing symbol bar").unwrap();
            s.flush().unwrap();
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while chan.peer.is_none() && Instant::now() < deadline {
            chan.poll_accept();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(chan.peer.is_some());

        match chan.send_patch_object(b"obj1", Instant::now()) {
            LivePatchAttempt::Patched {
                pid,
                generation,
                patched_count,
                unwind_fdes,
                symbols,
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

        match chan.send_patch_object(b"obj2", Instant::now()) {
            LivePatchAttempt::Escalate(why) => assert_eq!(why, "missing symbol bar"),
            other => panic!("expected Escalate, got {other:?}"),
        }

        client.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
