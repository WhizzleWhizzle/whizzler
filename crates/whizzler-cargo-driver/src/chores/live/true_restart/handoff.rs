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
    /// App did not use `WHIZZLER_HANDOFF_SOCK`, but passed TCP/process readiness checks.
    UnmodifiedReady,
    /// App explicitly rejected startup/checkpoint or exited before becoming ready.
    Rejected(String),
}

/// Active driver-side connection to a cooperating child's `WHIZZLER_HANDOFF_SOCK`.
pub(super) struct HandoffPeer {
    reader: BufReader<LiveStream>,
    #[allow(dead_code)]
    pub(super) pid: u32,
    #[allow(dead_code)]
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

/// Waits for a newly spawned successor to prove readiness via `WHIZZLER_HANDOFF_SOCK`,
/// TCP probe (when `--proxy` is active), or brief liveness check (plain unmodified apps).
pub(super) fn wait_for_ready(
    listener: &LiveListener,
    child: &mut ManagedChild,
    proxy_backend: Option<SocketAddr>,
    has_checkpoint: bool,
    timeout: Duration,
) -> ReadyOutcome {
    let deadline = Instant::now() + timeout;
    // Plain unmodified CLIs with neither proxy nor checkpoint do not connect to
    // WHIZZLER_HANDOFF_SOCK; give cooperating apps a short grace window to connect
    // before accepting an unmodified process as ready.
    let unmodified_grace = Instant::now() + Duration::from_millis(if has_checkpoint { 2_000 } else { 80 });

    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return ReadyOutcome::Rejected(format!("successor exited early ({status})"));
        }

        // 1. Prefer explicit handoff socket protocol if the child connects.
        match listener.accept() {
            Ok(stream) => {
                return read_handoff_ready(stream, child, deadline);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::PermissionDenied
                ) => {}
            Err(err) => {
                return ReadyOutcome::Rejected(format!("handoff accept error: {err}"));
            }
        }

        // 2. When proxying an unmodified server, wait until its ephemeral TCP port accepts.
        if let Some(addr) = proxy_backend {
            if !has_checkpoint
                && Instant::now() >= unmodified_grace
                && TcpStream::connect_timeout(&addr, Duration::from_millis(50)).is_ok()
            {
                return ReadyOutcome::UnmodifiedReady;
            }
        } else if !has_checkpoint && Instant::now() >= unmodified_grace {
            // Plain unmodified app stayed alive past startup grace.
            return ReadyOutcome::UnmodifiedReady;
        }

        if Instant::now() >= deadline {
            if has_checkpoint {
                return ReadyOutcome::Rejected(
                    "timed out waiting for successor to validate checkpoint and signal READY".into(),
                );
            }
            if proxy_backend.is_some() {
                return ReadyOutcome::Rejected(
                    "timed out waiting for successor backend port to accept connections".into(),
                );
            }
            return ReadyOutcome::UnmodifiedReady;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn read_handoff_ready(
    stream: LiveStream,
    child: &mut ManagedChild,
    deadline: Instant,
) -> ReadyOutcome {
    let _ = stream.set_nonblocking(false);
    let remaining = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(200));
    let _ = stream.set_read_timeout(Some(remaining));
    let mut reader = BufReader::new(stream);

    let mut hello = String::new();
    if let Err(err) = reader.read_line(&mut hello) {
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
    match reader.read_line(&mut status_line) {
        Ok(0) => {
            let exit = child
                .try_wait()
                .ok()
                .flatten()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            ReadyOutcome::Rejected(format!("successor closed handoff before READY{exit}"))
        }
        Err(err) => ReadyOutcome::Rejected(format!("timed out waiting for READY ({err})")),
        Ok(_) => {
            let trimmed = status_line.trim_end_matches(['\r', '\n']);
            if trimmed == "READY" {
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
