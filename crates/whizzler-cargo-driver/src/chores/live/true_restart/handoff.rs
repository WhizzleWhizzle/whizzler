//! Driver-side cooperative handoff (`WHIZZLER_HANDOFF_SOCK`), `LISTEN_FDS`
//! listener inheritance, versioned checkpoint coordination, and TCP readiness probing.

use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use crate::chores::live::ipc::{LiveListener, LiveStream};
use crate::chores::live::watch::{self, ManagedChild};

/// Result of waiting for a freshly spawned successor revision to report readiness.
pub(super) enum ReadyOutcome {
    /// App connected to `WHIZZLER_HANDOFF_SOCK` and sent `READY`.
    HandoffReady(HandoffPeer),
    /// The successor's proxy backend accepted a TCP connection.
    ProxyReady,
    /// No readiness signal. Recheck for plain CLI completion at cutover.
    Plain,
    /// App explicitly rejected startup/checkpoint or exited before becoming ready.
    Rejected(String),
}

pub(super) enum Cutover {
    Running(Option<HandoffPeer>, &'static str),
    Completed,
}

impl ReadyOutcome {
    /// Recheck liveness after any patch-agent I/O, just before committing the switch.
    pub(super) fn into_cutover(
        self,
        child: &mut ManagedChild,
        revision: u64,
        allow_one_shot: bool,
    ) -> Result<Cutover, String> {
        let plain = matches!(self, Self::Plain);
        let (peer, message) = match self {
            Self::HandoffReady(peer) => {
                if peer.pid != child.id() || peer.generation != revision {
                    return Err("handoff HELLO does not match successor PID and revision".into());
                }
                (Some(peer), "readiness verified by handoff READY")
            }
            Self::ProxyReady => (None, "readiness verified by TCP probe"),
            Self::Plain => (None, "readiness unverified (process survived startup)"),
            Self::Rejected(why) => return Err(why),
        };
        match child.try_wait() {
            Ok(None) => Ok(Cutover::Running(peer, message)),
            Ok(Some(s)) if plain && allow_one_shot && s.success() => Ok(Cutover::Completed),
            Ok(Some(s)) => Err(format!("successor exited early ({s})")),
            Err(err) => Err(format!("failed to check successor status ({err})")),
        }
    }
}

/// Active driver-side connection to a cooperating child's `WHIZZLER_HANDOFF_SOCK`.
pub(super) struct HandoffPeer {
    reader: BufReader<LiveStream>,
    pub(super) pid: u32,
    pub(super) generation: u64,
}

impl HandoffPeer {
    /// Requests the running child to write a versioned checkpoint to `path`.
    ///
    /// Returns:
    /// - `Ok(Some(path))` when the child wrote `CHECKPOINT_OK` and the file exists,
    /// - `Ok(None)` when the child has no checkpoint hook (`CHECKPOINT_SKIP`),
    /// - `Err(reason)` when the child returned `CHECKPOINT_ERR` or the channel failed.
    pub(super) fn request_checkpoint(&mut self, path: &Path) -> Result<Option<PathBuf>, String> {
        let _ = self
            .reader
            .get_ref()
            .set_write_timeout(Some(Duration::from_secs(2)));
        let _ = self
            .reader
            .get_ref()
            .set_read_timeout(Some(Duration::from_secs(10)));
        if let Err(err) = writeln!(self.reader.get_mut(), "CHECKPOINT {}", path.display())
            .and_then(|()| self.reader.get_mut().flush())
        {
            return Err(format!("failed to request checkpoint: {err}"));
        }
        let mut line = String::new();
        match self.reader.read_line(&mut line) {
            Ok(0) => Err("running app closed handoff socket during checkpoint".into()),
            Err(err) => Err(format!("checkpoint reply failed: {err}")),
            Ok(_) => {
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed == "CHECKPOINT_OK" {
                    if path.is_file() {
                        Ok(Some(path.to_path_buf()))
                    } else {
                        Err("app reported CHECKPOINT_OK but checkpoint file is missing".into())
                    }
                } else if trimmed == "CHECKPOINT_SKIP" {
                    Ok(None)
                } else if let Some(why) = trimmed.strip_prefix("CHECKPOINT_ERR ") {
                    Err(why.to_string())
                } else {
                    Err(format!("unexpected checkpoint reply `{trimmed}`"))
                }
            }
        }
    }

    /// Signals the old child to drain and waits up to `timeout` for `DRAINED`.
    pub(super) fn request_drain(&mut self, timeout: Duration) {
        let _ = self
            .reader
            .get_ref()
            .set_write_timeout(Some(Duration::from_secs(1)));
        let _ = self.reader.get_ref().set_read_timeout(Some(timeout));
        if writeln!(self.reader.get_mut(), "DRAIN")
            .and_then(|()| self.reader.get_mut().flush())
            .is_ok()
        {
            let mut line = String::new();
            let _ = self.reader.read_line(&mut line);
        }
    }
}

/// Configuration for spawning one revision binary.
pub(super) struct SpawnSpec<'a> {
    pub(super) cwd: &'a Path,
    pub(super) exe: &'a Path,
    pub(super) app_args: &'a [OsString],
    pub(super) generation: u64,
    pub(super) handoff_sock: &'a Path,
    pub(super) checkpoint_path: Option<&'a Path>,
    pub(super) proxy_backend: Option<SocketAddr>,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) inherited_listeners: &'a [TcpListener],
    pub(super) extra_env: &'a [(String, String)],
}

/// Spawns a revision binary directly from its staged executable path (avoiding Cargo/ETXTBSY).
///
/// When `inherited_listeners` is non-empty on Unix, duplicates the bound listeners to
/// FD `3..3+N` (with `FD_CLOEXEC` cleared using only async-signal-safe syscalls in `pre_exec`)
/// and uses `/bin/sh -c 'LISTEN_PID=$$ exec "$@"'` so `LISTEN_PID` matches the child's exact PID
/// for both `whizzler-live::inherited_tcp_listener` and standard `listenfd`/`systemd` crates.
pub(super) fn spawn_revision(spec: &SpawnSpec<'_>) -> io::Result<ManagedChild> {
    #[cfg(unix)]
    let mut cmd = if !spec.inherited_listeners.is_empty() {
        let mut c = Command::new("/bin/sh");
        c.arg("-c")
            .arg("LISTEN_PID=$$ exec \"$@\"")
            .arg("_")
            .arg(spec.exe)
            .args(spec.app_args);
        c.env("LISTEN_FDS", spec.inherited_listeners.len().to_string());
        attach_inherited_fds(&mut c, spec.inherited_listeners)?;
        c
    } else {
        let mut c = Command::new(spec.exe);
        c.args(spec.app_args);
        c
    };

    #[cfg(not(unix))]
    let mut cmd = {
        let mut c = Command::new(spec.exe);
        c.args(spec.app_args);
        c
    };

    cmd.current_dir(spec.cwd);
    cmd.env("WHIZZLER_LIVE_GENERATION", spec.generation.to_string());
    cmd.env("WHIZZLER_HANDOFF_SOCK", spec.handoff_sock);
    if let Some(ckpt) = spec.checkpoint_path {
        cmd.env("WHIZZLER_CHECKPOINT_PATH", ckpt);
    } else {
        cmd.env_remove("WHIZZLER_CHECKPOINT_PATH");
    }
    if let Some(addr) = spec.proxy_backend {
        cmd.env("PORT", addr.port().to_string());
        cmd.env("WHIZZLER_BACKEND_ADDR", addr.to_string());
    }
    for (k, v) in spec.extra_env {
        cmd.env(k, v);
    }

    watch::spawn_in_group(&mut cmd)
}

#[cfg(unix)]
fn attach_inherited_fds(cmd: &mut Command, listeners: &[TcpListener]) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let raw_fds: Vec<libc::c_int> = listeners.iter().map(|l| l.as_raw_fd()).collect();
    // SAFETY: The closure runs in the forked child before `execve` and invokes only
    // async-signal-safe POSIX syscalls (`dup2`, `fcntl`, `close`). `raw_fds` stay open
    // in the parent across `spawn()`, so they remain valid descriptors in the child.
    unsafe {
        cmd.pre_exec(move || {
            let n = raw_fds.len() as libc::c_int;
            let base: libc::c_int = 3;
            let safe_floor = base + n;
            let mut staged = [0 as libc::c_int; 64];
            if raw_fds.len() > staged.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "too many inherited listeners (max 64)",
                ));
            }
            // Move any source FD that falls inside `3..3+N` above `safe_floor` first
            // so `dup2` onto `3..3+N` cannot clobber a later listener FD.
            for (i, &src) in raw_fds.iter().enumerate() {
                if src >= base && src < safe_floor {
                    let moved = libc::fcntl(src, libc::F_DUPFD_CLOEXEC, safe_floor);
                    if moved < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    staged[i] = moved;
                } else {
                    staged[i] = src;
                }
            }
            for (i, &src) in staged[..raw_fds.len()].iter().enumerate() {
                let target = base + (i as libc::c_int);
                if src != target && libc::dup2(src, target) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::fcntl(target, libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    Ok(())
}

/// Prefer an explicit READY. Only apps without a proxy or checkpoint can
/// switch on process survival alone.
pub(super) fn wait_for_ready(
    listener: LiveListener,
    child: &mut ManagedChild,
    proxy_backend: Option<SocketAddr>,
    has_checkpoint: bool,
    timeout: Duration,
    prepare_cutover: impl FnOnce(u32),
) -> ReadyOutcome {
    let deadline = Instant::now() + timeout;
    let ready = poll_ready(&listener, child, proxy_backend, has_checkpoint, deadline, None);
    if matches!(ready, ReadyOutcome::Rejected(_)) {
        return ready;
    }
    prepare_cutover(child.id());
    if Instant::now() >= deadline {
        return ReadyOutcome::Rejected("timed out preparing cutover".into());
    }
    if proxy_backend.is_none() && matches!(ready, ReadyOutcome::HandoffReady(_)) {
        return ready;
    }

    // Seal the fallback only after patch setup. Unlinking leaves queued
    // connections available for accept, including a REJECT racing the probe.
    if let Err(err) = listener.unbind() {
        return ReadyOutcome::Rejected(format!("failed to seal handoff socket: {err}"));
    }
    poll_ready(
        &listener,
        child,
        proxy_backend,
        has_checkpoint,
        deadline,
        Some(ready),
    )
}

fn poll_ready(
    listener: &LiveListener,
    child: &mut ManagedChild,
    proxy_backend: Option<SocketAddr>,
    has_checkpoint: bool,
    deadline: Instant,
    sealed_fallback: Option<ReadyOutcome>,
) -> ReadyOutcome {
    // Give cooperating apps a chance to connect before allowing either fallback.
    let unmodified_grace = Instant::now() + Duration::from_millis(80);
    // Patch setup can involve disk IO and a second handshake. The first
    // successful probe may be stale by now, even with an explicit READY.
    let sealed = sealed_fallback.is_some();
    let mut peer = match sealed_fallback {
        Some(ReadyOutcome::HandoffReady(peer)) => Some(peer),
        _ => None,
    };

    loop {
        if Instant::now() >= deadline {
            let what = if has_checkpoint && peer.is_none() {
                "successor to validate checkpoint and signal READY"
            } else if proxy_backend.is_some() {
                "successor backend port to accept connections"
            } else {
                "successor startup"
            };
            return ReadyOutcome::Rejected(format!("timed out waiting for {what}"));
        }

        // A queued handoff (including REJECT) takes precedence over a plain exit.
        let status = child.try_wait();
        match peer.is_none().then(|| listener.accept()) {
            Some(Ok(stream)) => match read_handoff_ready(stream, child, deadline) {
                ReadyOutcome::HandoffReady(p) if proxy_backend.is_some() => peer = Some(p),
                outcome => return outcome,
            },
            None => {}
            Some(Err(e)) if e.kind() == io::ErrorKind::WouldBlock => {}
            #[cfg(windows)]
            Some(Err(e)) if e.kind() == io::ErrorKind::PermissionDenied => continue,
            Some(Err(err)) => {
                return ReadyOutcome::Rejected(format!("handoff accept error: {err}"));
            }
        }

        let plain = proxy_backend.is_none() && !has_checkpoint;
        match status {
            Ok(None) => {}
            Ok(Some(s)) if plain && s.success() => return ReadyOutcome::Plain,
            Ok(Some(s)) => return ReadyOutcome::Rejected(format!("successor exited early ({s})")),
            Err(e) => {
                return ReadyOutcome::Rejected(format!("failed to check successor status ({e})"));
            }
        }

        let now = Instant::now();
        if now < deadline && (peer.is_some() || (!has_checkpoint && (sealed || now >= unmodified_grace))) {
            let Some(addr) = proxy_backend else {
                return ReadyOutcome::Plain;
            };
            let timeout = (deadline - now).min(Duration::from_millis(50));
            // A loopback self-connect can succeed without a listening backend.
            if let Ok(probe) = TcpStream::connect_timeout(&addr, timeout)
                && probe.peer_addr().is_ok_and(|peer| peer == addr)
                && probe.local_addr().is_ok_and(|local| local != addr)
                && Instant::now() < deadline
            {
                return peer.map_or(ReadyOutcome::ProxyReady, ReadyOutcome::HandoffReady);
            }
        }
        let left = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(left.min(Duration::from_millis(10)));
    }
}

// read_line can issue multiple reads. Bound every refill, even for a trickling peer.
fn startup_line(
    reader: &mut BufReader<LiveStream>,
    line: &mut String,
    deadline: Instant,
) -> io::Result<usize> {
    let mut bytes = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        reader.get_ref().set_read_timeout(Some(left))?;
        let buf = reader.fill_buf()?;
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let n = buf.iter().position(|&b| b == b'\n').map_or(buf.len(), |i| i + 1);
        if bytes.len() + n > 8192 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "handoff line too long"));
        }
        bytes.extend_from_slice(&buf[..n]);
        reader.consume(n);
        if bytes.ends_with(b"\n") {
            *line = String::from_utf8(bytes).map_err(|_| io::ErrorKind::InvalidData)?;
            return Ok(line.len());
        }
    }
}

fn read_handoff_ready(
    stream: LiveStream,
    child: &mut ManagedChild,
    deadline: Instant,
) -> ReadyOutcome {
    if let Err(e) = stream.set_nonblocking(false) {
        return ReadyOutcome::Rejected(format!("failed to configure handoff socket: {e}"));
    }
    let mut reader = BufReader::new(stream);

    let mut hello = String::new();
    if let Err(err) = startup_line(&mut reader, &mut hello, deadline) {
        return ReadyOutcome::Rejected(format!("failed to read HELLO: {err}"));
    }
    let Some(rest) = hello.trim_end_matches(['\r', '\n']).strip_prefix("HELLO ") else {
        return ReadyOutcome::Rejected(format!("expected HELLO, got `{}`", hello.trim()));
    };
    let mut parts = rest.split_whitespace();
    let (Some(pid_s), Some(gen_s)) = (parts.next(), parts.next()) else {
        return ReadyOutcome::Rejected("malformed HELLO handshake".into());
    };
    let (Ok(pid), Ok(generation)) = (pid_s.parse::<u32>(), gen_s.parse::<u64>()) else {
        return ReadyOutcome::Rejected("invalid pid/generation in HELLO".into());
    };

    let mut status_line = String::new();
    match startup_line(&mut reader, &mut status_line, deadline) {
        Ok(0) => {
            let exit = child
                .try_wait()
                .ok()
                .flatten()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            ReadyOutcome::Rejected(format!("successor closed handoff before READY{exit}"))
        }
        Err(err) => ReadyOutcome::Rejected(format!("failed to read READY ({err})")),
        Ok(_) => {
            let trimmed = status_line.trim_end_matches(['\r', '\n']);
            if Instant::now() >= deadline {
                ReadyOutcome::Rejected("timed out waiting for READY".into())
            } else if trimmed == "READY" {
                ReadyOutcome::HandoffReady(HandoffPeer {
                    reader,
                    pid,
                    generation,
                })
            } else if let Some(why) = trimmed.strip_prefix("REJECT ") {
                ReadyOutcome::Rejected(why.to_string())
            } else {
                ReadyOutcome::Rejected(format!("unexpected readiness message `{trimmed}`"))
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    // On Darwin a successful client connect can precede delivery to accept().
    fn accept_probe(backend: &TcpListener) {
        let deadline = Instant::now() + Duration::from_millis(200);
        loop {
            match backend.accept() {
                Ok(_) => return,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(err) => panic!("expected backend probe: {err}"),
            }
        }
    }

    fn startup(
        proxy: Option<SocketAddr>,
        checkpoint: bool,
        handshake: Option<(u64, &str)>,
        timeout: Duration,
    ) -> Result<(bool, &'static str), String> {
        let scratch = super::super::SessionScratch::create().unwrap();
        let listener = LiveListener::bind(scratch.0.join("test.sock")).unwrap();
        listener.set_nonblocking(true).unwrap();
        let mut child = watch::spawn_in_group(Command::new("/bin/sleep").arg("10")).unwrap();
        let _client = handshake.map(|(generation, status)| {
            let mut client = LiveStream::connect(listener.path()).unwrap();
            writeln!(client, "HELLO {} {generation}\n{status}", child.id()).unwrap();
            client
        });
        let outcome = wait_for_ready(listener, &mut child, proxy, checkpoint, timeout, |_| {});
        let result = outcome
            .into_cutover(&mut child, 7, false)
            .map(|outcome| match outcome {
                Cutover::Running(peer, message) => (peer.is_some(), message),
                Cutover::Completed => panic!("unexpected completion"),
            });
        watch::end_group(child);
        result
    }

    #[test]
    fn queued_handoff_after_successful_probe_overrides_fallback() {
        let scratch = super::super::SessionScratch::create().unwrap();
        let path = scratch.0.join("race.sock");
        for status in ["REJECT incompatible", "READY"] {
            let listener = LiveListener::bind(&path).unwrap();
            listener.set_nonblocking(true).unwrap();
            let backend = TcpListener::bind("127.0.0.1:0").unwrap();
            backend.set_nonblocking(true).unwrap();
            let addr = Some(backend.local_addr().unwrap());
            let mut child = watch::spawn_in_group(Command::new("/bin/sleep").arg("10")).unwrap();
            let timeout = Duration::from_secs(2);
            let mut client = None;
            let outcome = wait_for_ready(listener, &mut child, addr, false, timeout, |pid| {
                accept_probe(&backend);
                let stream = client.insert(LiveStream::connect(&path).unwrap());
                writeln!(stream, "HELLO {pid} 7\n{status}").unwrap();
            });
            let result = outcome.into_cutover(&mut child, 7, false);
            watch::end_group(child);
            assert!(!path.exists());
            if status == "READY" {
                assert!(matches!(result, Ok(Cutover::Running(Some(_), _))));
                accept_probe(&backend);
            } else {
                assert!(matches!(result, Err(why) if why == "incompatible"));
            }
        }
    }

    #[test]
    fn proxy_must_still_accept_connections_after_patch_setup() {
        let scratch = super::super::SessionScratch::create().unwrap();
        for explicit in [false, true] {
            let listener = LiveListener::bind(scratch.0.join("closed.sock")).unwrap();
            listener.set_nonblocking(true).unwrap();
            let mut child = watch::spawn_in_group(Command::new("/bin/sleep").arg("10")).unwrap();
            let backend = TcpListener::bind("127.0.0.1:0").unwrap();
            backend.set_nonblocking(true).unwrap();
            let addr = Some(backend.local_addr().unwrap());
            let _client = explicit.then(|| {
                let mut client = LiveStream::connect(listener.path()).unwrap();
                writeln!(client, "HELLO {} 7\nREADY", child.id()).unwrap();
                client
            });
            let timeout = Duration::from_secs(1);
            let mut prepared = false;
            let outcome = wait_for_ready(listener, &mut child, addr, explicit, timeout, |_| {
                accept_probe(&backend);
                drop(backend);
                prepared = true;
            });
            let result = outcome.into_cutover(&mut child, 7, false);
            watch::end_group(child);
            let Err(why) = result else {
                panic!("routed traffic to closed backend (explicit={explicit})");
            };
            assert!(prepared && why.contains("backend port"),
                    "explicit={explicit}, prepared={prepared}, rejected: {why}");
        }
    }

    #[test]
    fn only_plain_startup_can_switch_unverified() {
        let timeout = Duration::from_secs(2);
        let (has_peer, message) = startup(None, false, None, timeout).unwrap();
        assert!(!has_peer);
        assert!(message.contains("readiness unverified"));

        let backend = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = Some(backend.local_addr().unwrap());
        assert_eq!(
            startup(addr, false, None, timeout).unwrap(),
            (false, "readiness verified by TCP probe")
        );
        // Even a reachable backend cannot validate a checkpoint.
        assert!(startup(addr, true, None, Duration::from_millis(150)).is_err());
        assert!(startup(None, true, None, Duration::from_millis(150)).is_err());
        let unavailable = Some(SocketAddr::from(([127, 0, 0, 1], 0)));
        assert!(startup(unavailable, false, None, Duration::from_millis(150)).is_err());
    }

    #[test]
    fn handoff_requires_matching_ready_and_preserves_rejection() {
        let timeout = Duration::from_secs(2);
        assert_eq!(
            startup(None, true, Some((7, "READY")), timeout).unwrap(),
            (true, "readiness verified by handoff READY")
        );
        assert!(startup(None, false, Some((6, "READY")), timeout).is_err());
        assert_eq!(
            startup(None, false, Some((7, "REJECT incompatible")), timeout).unwrap_err(),
            "incompatible"
        );
    }

    #[test]
    fn handoff_also_requires_proxy_reachability() {
        let ready = Some((7, "READY"));
        let closed = Some(SocketAddr::from(([127, 0, 0, 1], 0)));
        for checkpoint in [false, true] {
            let err = startup(closed, checkpoint, ready, Duration::from_millis(150)).unwrap_err();
            assert!(err.contains("backend port"), "{err}");
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backend = Some(listener.local_addr().unwrap());
        assert!(startup(backend, true, ready, Duration::from_secs(2)).unwrap().0);
    }

    #[test]
    fn delayed_ready_cannot_renew_hello_deadline() {
        assert!(startup(None, false, Some((7, "READY")), Duration::ZERO).is_err());
        let scratch = super::super::SessionScratch::create().unwrap();
        let listener = LiveListener::bind(scratch.0.join("late.sock")).unwrap();
        let mut client = LiveStream::connect(listener.path()).unwrap();
        let stream = listener.accept().unwrap();
        let mut child = watch::spawn_in_group(Command::new("/bin/sleep").arg("10")).unwrap();
        let pid = child.id();
        let deadline = Instant::now() + Duration::from_millis(150);
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            let _ = writeln!(client, "HELLO {pid} 7");
            std::thread::sleep(Duration::from_millis(100));
            let _ = writeln!(client, "READY");
        });
        let outcome = read_handoff_ready(stream, &mut child, deadline);
        watch::end_group(child);
        writer.join().unwrap();
        assert!(matches!(outcome, ReadyOutcome::Rejected(_)));
    }

    #[test]
    fn only_a_plain_launch_without_a_predecessor_can_complete() {
        let scratch = super::super::SessionScratch::create().unwrap();
        let mut child = Command::new("/bin/sh").args(["-c", "exit 0"]).spawn().unwrap();
        assert!(child.wait().unwrap().success());
        let mut child = ManagedChild::from(child);
        let timeout = Duration::from_secs(1);
        let mut launch = |checkpoint, allow| {
            let listener = LiveListener::bind(scratch.0.join("cli.sock")).unwrap();
            listener.set_nonblocking(true).unwrap();
            wait_for_ready(listener, &mut child, None, checkpoint, timeout, |_| {})
                .into_cutover(&mut child, 7, allow)
        };
        assert!(matches!(launch(false, true), Ok(Cutover::Completed)));
        assert!(launch(false, false).is_err());
        assert!(launch(true, true).is_err());
        assert!(ReadyOutcome::ProxyReady.into_cutover(&mut child, 7, true).is_err());
    }

    #[test]
    fn exit_after_probe_prevents_cutover() {
        let mut child = Command::new("/bin/sh")
            .args(["-c", "exit 1"])
            .spawn()
            .unwrap();
        child.wait().unwrap();
        let mut child = ManagedChild::from(child);
        assert!(ReadyOutcome::ProxyReady.into_cutover(&mut child, 7, true).is_err());
    }

    #[test]
    fn inherited_listener_sets_matching_listen_pid_and_open_fd3() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let expected_port = listener.local_addr().unwrap().port();
        let dir = crate::chores::burrow::scratch_den("handoff-fd3");
        let sock = dir.join("handoff.sock");
        let out_file = dir.join("probe.txt");
        let script = dir.join("probe.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\necho \"PID=$$ LISTEN_PID=$LISTEN_PID LISTEN_FDS=$LISTEN_FDS\" > {}\n\
                 python3 -c 'import socket; s=socket.fromfd(3, socket.AF_INET, socket.SOCK_STREAM); print(\"PORT=\" + str(s.getsockname()[1]))' >> {}\n",
                out_file.display(),
                out_file.display(),
            ),
        )
        .unwrap();
        crate::chores::burrow::chmod(&script, 0o755);

        let spec = SpawnSpec {
            cwd: &dir,
            exe: &script,
            app_args: &[],
            generation: 1,
            handoff_sock: &sock,
            checkpoint_path: None,
            proxy_backend: None,
            inherited_listeners: std::slice::from_ref(&listener),
            extra_env: &[],
        };
        let mut child = spawn_revision(&spec).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "probe exited with {status}");
                break;
            }
            assert!(Instant::now() < deadline, "probe timed out");
            std::thread::sleep(Duration::from_millis(10));
        }

        let output = std::fs::read_to_string(&out_file).unwrap();
        let mut lines = output.lines();
        let first = lines.next().unwrap();
        let parts: Vec<&str> = first.split_whitespace().collect();
        let pid = parts[0].strip_prefix("PID=").unwrap();
        let listen_pid = parts[1].strip_prefix("LISTEN_PID=").unwrap();
        let listen_fds = parts[2].strip_prefix("LISTEN_FDS=").unwrap();
        assert_eq!(pid, listen_pid, "LISTEN_PID must equal child PID");
        assert_eq!(listen_fds, "1");
        if let Some(port_line) = lines.next() {
            assert_eq!(port_line, format!("PORT={expected_port}"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
