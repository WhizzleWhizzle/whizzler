//! Cooperative listener inheritance (`LISTEN_FDS`) and True Restart handoff
//! control session for `whizzler live`.
//!
//! Protocol over `WHIZZLER_HANDOFF_SOCK` (line-delimited UTF-8):
//! - App -> Driver: `HELLO <pid> <generation>\n`
//! - App -> Driver: `READY\n` or `REJECT <reason>\n`
//! - Driver -> App: `CHECKPOINT <path>\n`
//!   App -> Driver: `CHECKPOINT_OK\n` | `CHECKPOINT_SKIP\n` | `CHECKPOINT_ERR <reason>\n`
//! - Driver -> App: `DRAIN\n`
//!   App -> Driver: `DRAINED\n`

use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::channel::LiveStream;
use crate::checkpoint::Checkpoint;

/// Control socket path set by `whizzler live` for cooperative handoff.
pub const HANDOFF_SOCK_ENV: &str = "WHIZZLER_HANDOFF_SOCK";
/// Revision/generation number set by `whizzler live` on each launched child.
pub const GENERATION_ENV: &str = "WHIZZLER_LIVE_GENERATION";
/// Standard systemd-compatible inherited listener count.
pub const LISTEN_FDS_ENV: &str = "LISTEN_FDS";
/// Standard systemd-compatible PID guard for `LISTEN_FDS`.
pub const LISTEN_PID_ENV: &str = "LISTEN_PID";

/// Returns the current live generation if running under `whizzler live`.
pub fn current_generation() -> u64 {
    std::env::var(GENERATION_ENV)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

/// Claims a pre-bound TCP listener inherited via `LISTEN_FDS` / `LISTEN_PID`
/// (FD `3 + index` on Unix).
///
/// Duplicates the descriptor with `FD_CLOEXEC` via `BorrowedFd::try_clone_to_owned`
/// so invalid descriptors fail cleanly with `EBADF` instead of closing arbitrary FDs,
/// then verifies `local_addr()` succeeds on the socket.
#[cfg(unix)]
pub fn inherited_tcp_listener(index: usize) -> io::Result<Option<TcpListener>> {
    let Some(pid_raw) = std::env::var(LISTEN_PID_ENV).ok() else {
        return Ok(None);
    };
    let Some(fds_raw) = std::env::var(LISTEN_FDS_ENV).ok() else {
        return Ok(None);
    };
    let Ok(pid) = pid_raw.parse::<u32>() else {
        return Ok(None);
    };
    let Ok(count) = fds_raw.parse::<usize>() else {
        return Ok(None);
    };
    if pid != std::process::id() || index >= count {
        return Ok(None);
    }
    let raw_fd = i32::try_from(3usize.saturating_add(index))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "listener fd index overflow"))?;
    clone_tcp_listener_from_raw_fd(raw_fd).map(Some)
}

#[cfg(not(unix))]
pub fn inherited_tcp_listener(_index: usize) -> io::Result<Option<TcpListener>> {
    Ok(None)
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn clone_tcp_listener_from_raw_fd(raw_fd: std::os::fd::RawFd) -> io::Result<TcpListener> {
    use std::os::fd::BorrowedFd;
    // SAFETY: `raw_fd` is >= 3, verified against `LISTEN_PID == getpid()` and
    // `index < LISTEN_FDS`. `try_clone_to_owned` calls `fcntl(F_DUPFD_CLOEXEC)`
    // without taking ownership of `raw_fd`, returning `EBADF` cleanly if closed.
    let owned = unsafe { BorrowedFd::borrow_raw(raw_fd).try_clone_to_owned()? };
    let listener = TcpListener::from(owned);
    // Confirm the inherited descriptor is actually a bound socket.
    let _ = listener.local_addr()?;
    Ok(listener)
}

/// Shared drain flag flipped when the driver signals the running revision to drain.
#[derive(Clone, Debug, Default)]
pub struct DrainSignal {
    draining: Arc<AtomicBool>,
}

impl DrainSignal {
    /// Returns `true` once the driver has requested a graceful drain.
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn trigger(&self) {
        self.draining.store(true, Ordering::Release);
    }
}

/// Connected app-side control session for `whizzler live` True Restart handoffs.
pub struct HandoffSession {
    stream: LiveStream,
    generation: u64,
    drain: DrainSignal,
}

impl HandoffSession {
    /// Connects to `WHIZZLER_HANDOFF_SOCK` and sends `HELLO <pid> <generation>`.
    ///
    /// Returns `Ok(None)` when not launched under a handoff-enabled `whizzler live` session.
    pub fn connect_from_env() -> io::Result<Option<Self>> {
        let Some(path) = std::env::var_os(HANDOFF_SOCK_ENV).filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        Self::connect(&PathBuf::from(path), current_generation()).map(Some)
    }

    /// Connects directly to `sock_path` and sends the `HELLO` handshake.
    pub fn connect(sock_path: &Path, generation: u64) -> io::Result<Self> {
        let mut stream = LiveStream::connect(sock_path)?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        writeln!(stream, "HELLO {} {}", std::process::id(), generation)?;
        stream.flush()?;
        Ok(Self {
            stream,
            generation,
            drain: DrainSignal::default(),
        })
    }

    /// Returns a cloneable drain flag that flips to `true` when `DRAIN` arrives.
    pub fn drain_signal(&self) -> DrainSignal {
        self.drain.clone()
    }

    /// Signals to the driver that startup and any checkpoint restoration succeeded.
    pub fn notify_ready(&mut self) -> io::Result<()> {
        writeln!(self.stream, "READY")?;
        self.stream.flush()
    }

    /// Signals to the driver that startup or checkpoint validation failed so the
    /// driver aborts cutover and keeps the previous revision alive.
    pub fn notify_reject(&mut self, reason: &str) -> io::Result<()> {
        let clean = sanitize_line(reason);
        writeln!(self.stream, "REJECT {clean}")?;
        self.stream.flush()
    }

    /// Spawns a background thread handling `CHECKPOINT <path>` and `DRAIN` commands
    /// from the driver until drain completes or the control socket closes.
    pub fn spawn_control_loop<C, D>(
        self,
        mut on_checkpoint: C,
        mut on_drain: D,
    ) -> io::Result<DrainSignal>
    where
        C: FnMut(u64) -> Result<Option<Checkpoint>, String> + Send + 'static,
        D: FnMut() + Send + 'static,
    {
        let drain = self.drain.clone();
        let drain_bg = self.drain.clone();
        let generation = self.generation;
        let stream = self.stream;
        std::thread::Builder::new()
            .name("whizzler-handoff".into())
            .spawn(move || {
                let mut reader = BufReader::new(stream);
                loop {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if let Some(path_str) = trimmed.strip_prefix("CHECKPOINT ") {
                        let reply = match on_checkpoint(generation) {
                            Ok(Some(ckpt)) => match ckpt.write_atomic(Path::new(path_str)) {
                                Ok(()) => "CHECKPOINT_OK\n".to_string(),
                                Err(err) => {
                                    format!("CHECKPOINT_ERR {}\n", sanitize_line(&err.to_string()))
                                }
                            },
                            Ok(None) => "CHECKPOINT_SKIP\n".to_string(),
                            Err(err) => format!("CHECKPOINT_ERR {}\n", sanitize_line(&err)),
                        };
                        if reader.get_mut().write_all(reply.as_bytes()).is_err()
                            || reader.get_mut().flush().is_err()
                        {
                            break;
                        }
                    } else if trimmed == "DRAIN" {
                        drain_bg.trigger();
                        on_drain();
                        let _ = reader.get_mut().write_all(b"DRAINED\n");
                        let _ = reader.get_mut().flush();
                        break;
                    }
                }
            })?;
        Ok(drain)
    }
}

fn sanitize_line(text: &str) -> String {
    text.chars()
        .map(|c| if matches!(c, '\r' | '\n') { ' ' } else { c })
        .take(512)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::LiveListener;

    #[test]
    fn handoff_session_roundtrips_ready_checkpoint_and_drain() {
        let dir = std::env::temp_dir().join(format!(
            "wz-handoff-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("handoff.sock");
        let ckpt_path = dir.join("state.wzc1");
        let listener = LiveListener::bind(&sock).unwrap();

        let ckpt_path_clone = ckpt_path.clone();
        let server = std::thread::spawn(move || {
            let stream = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("HELLO "));
            assert!(line.trim().ends_with(" 3"));

            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), "READY");

            writeln!(reader.get_mut(), "CHECKPOINT {}", ckpt_path_clone.display()).unwrap();
            reader.get_mut().flush().unwrap();

            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), "CHECKPOINT_OK");

            writeln!(reader.get_mut(), "DRAIN").unwrap();
            reader.get_mut().flush().unwrap();

            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), "DRAINED");
        });

        let mut session = HandoffSession::connect(&sock, 3).unwrap();
        session.notify_ready().unwrap();
        let drained_flag = Arc::new(AtomicBool::new(false));
        let drained_flag_bg = drained_flag.clone();
        let signal = session
            .spawn_control_loop(
                |gen_num| Ok(Some(Checkpoint::new(1, gen_num, b"hello-state".to_vec()))),
                move || drained_flag_bg.store(true, Ordering::SeqCst),
            )
            .unwrap();

        server.join().unwrap();
        assert!(signal.is_draining());
        assert!(drained_flag.load(Ordering::SeqCst));
        let ckpt = Checkpoint::read_from_file(&ckpt_path).unwrap();
        assert_eq!(ckpt.schema_version, 1);
        assert_eq!(ckpt.generation, 3);
        assert_eq!(ckpt.payload, b"hello-state");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
