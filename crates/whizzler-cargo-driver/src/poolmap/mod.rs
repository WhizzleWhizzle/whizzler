//! The pool's on-disk map and the two control words every whizzlerd answers
//! (`PING`, `SHUTDOWN`). Part C builds the pool client on top of this.

pub mod berths;

use std::{
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub use berths::{
    BERTH_LIMIT_COUNT, BerthFiles, CREW_DIR, Lane, badge_pid, berth_files, berth_leaf, crew_quarters,
    parse_rendezvous_leaf, rendezvous_dir, rendezvous_dirs, socket_paths_fit,
};

/// Every pool probe waits at most this long (Appendix A `pool`).
pub const HAIL_TIMEOUT: Duration = Duration::from_secs(2);
/// How long `checkup` waits for a trial whizzlerd to print `READY`.
pub const TRIAL_TIMEOUT: Duration = Duration::from_secs(10);

const PING_LINE: &[u8] = b"PING\n";
const SHUTDOWN_LINE: &[u8] = b"SHUTDOWN\n";

/// What a worker socket said to `PING`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandStatus {
    /// It answered; the pid comes from the berth's badge when one is found.
    Ready { pid: Option<u32> },
    /// Something accepted the connection but gave no valid answer in time (a busy worker looks like this).
    Stale,
    /// Nobody is listening (refused, missing, or an unreadable endpoint file).
    Dead,
}

impl HandStatus {
    pub fn word(self) -> &'static str {
        match self {
            HandStatus::Ready { .. } => "ready",
            HandStatus::Stale => "stale",
            HandStatus::Dead => "dead",
        }
    }
}

/// One rendezvous file found on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrewSighting {
    pub lane: Lane,
    pub berth: u8,
    pub socket: PathBuf,
    pub badge: PathBuf,
}

/// Every `<lane>-NN.rv` in every rendezvous dir of `home`, sorted by lane then berth.
pub fn sight_crew(home: &Path) -> Vec<CrewSighting> {
    let crew = crew_quarters(home);
    let mut seen = Vec::new();
    for dir in rendezvous_dirs(home) {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some((lane, berth)) = name.to_str().and_then(parse_rendezvous_leaf) else { continue };
            seen.push(CrewSighting { lane, berth, socket: entry.path(), badge: crew.join(berth_leaf(lane, berth, "badge")) });
        }
    }
    seen.sort_by(|a, b| (a.lane, a.berth, &a.socket).cmp(&(b.lane, b.berth, &b.socket)));
    seen
}

/// A connected control channel to one worker.
enum Line {
    #[cfg(unix)]
    Local(std::os::unix::net::UnixStream),
    Tcp(std::net::TcpStream),
}

impl Line {
    fn set_timeouts(&self, timeout: Duration) {
        let timeout = Some(timeout.max(Duration::from_millis(1)));
        match self {
            #[cfg(unix)]
            Line::Local(s) => {
                let _ = s.set_read_timeout(timeout);
                let _ = s.set_write_timeout(timeout);
            }
            Line::Tcp(s) => {
                let _ = s.set_read_timeout(timeout);
                let _ = s.set_write_timeout(timeout);
            }
        }
    }

    fn reader(&self) -> std::io::Result<Box<dyn Read>> {
        Ok(match self {
            #[cfg(unix)]
            Line::Local(s) => Box::new(s.try_clone()?),
            Line::Tcp(s) => Box::new(s.try_clone()?),
        })
    }

    fn writer(&mut self) -> &mut dyn Write {
        match self {
            #[cfg(unix)]
            Line::Local(s) => s,
            Line::Tcp(s) => s,
        }
    }

    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        let out = self.writer();
        out.write_all(bytes)?;
        out.flush()
    }
}

/// Why a socket could not be reached at all.
enum Unreachable {
    /// Refused, missing, or an endpoint file that names nothing.
    Nobody,
    /// Reached, but the connection itself failed in an unexpected way.
    Odd,
}

/// Connects to a worker. On Windows the rendezvous file holds `127.0.0.1:<port> <token>`
/// and `AUTH <token>` is exchanged for `READY`; on Unix `<socket>.token` is authenticated
/// the same way when present.
fn open_line(socket: &Path, timeout: Duration) -> Result<Line, Unreachable> {
    let deadline = Instant::now() + timeout;
    let endpoint = std::fs::read(socket).ok().and_then(|bytes| tcp_endpoint(&bytes));
    if let Some((addr, token)) = endpoint {
        let stream = std::net::TcpStream::connect_timeout(&addr, timeout).map_err(|_| Unreachable::Nobody)?;
        let mut line = Line::Tcp(stream);
        line.set_timeouts(timeout);
        line.send(format!("AUTH {token}\n").as_bytes()).map_err(|_| Unreachable::Odd)?;
        if read_reply(&line, deadline).as_deref().map(str::trim) != Some("READY") {
            return Err(Unreachable::Odd);
        }
        return Ok(line);
    }
    #[cfg(unix)]
    {
        use std::io::ErrorKind;
        match std::os::unix::net::UnixStream::connect(socket) {
            Ok(stream) => {
                let mut line = Line::Local(stream);
                line.set_timeouts(timeout);
                let mut token_os = socket.as_os_str().to_os_string();
                token_os.push(".token");
                if let Ok(raw) = std::fs::read_to_string(PathBuf::from(token_os)) {
                    let token = raw.trim();
                    if !token.is_empty() {
                        line.send(format!("AUTH {token}\n").as_bytes()).map_err(|_| Unreachable::Odd)?;
                        if read_reply(&line, deadline).as_deref().map(str::trim) != Some("READY") {
                            return Err(Unreachable::Odd);
                        }
                    }
                }
                Ok(line)
            }
            Err(e) if matches!(e.kind(), ErrorKind::ConnectionRefused | ErrorKind::NotFound) => Err(Unreachable::Nobody),
            Err(_) => Err(Unreachable::Odd),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = deadline;
        Err(Unreachable::Nobody)
    }
}

/// Parses a Windows endpoint file: `127.0.0.1:<port> <token>` or bare `<port> <token>`.
fn tcp_endpoint(bytes: &[u8]) -> Option<(std::net::SocketAddr, String)> {
    let text = std::str::from_utf8(bytes).ok()?.trim();
    let (addr_part, token) = text.split_once(' ')?;
    let addr: std::net::SocketAddr = if let Ok(port) = addr_part.parse::<u16>() {
        std::net::SocketAddr::from(([127, 0, 0, 1], port))
    } else {
        addr_part.parse().ok()?
    };
    (addr.ip().is_loopback() && addr.port() != 0 && !token.is_empty() && !token.contains(char::is_whitespace))
        .then(|| (addr, token.to_string()))
}

/// Reads one reply line, bounded by `deadline`.
fn read_reply(line: &Line, deadline: Instant) -> Option<String> {
    let left = deadline.checked_duration_since(Instant::now())?;
    line.set_timeouts(left);
    let mut reader = BufReader::new(line.reader().ok()?.take(64 * 1024));
    let mut reply = String::new();
    match reader.read_line(&mut reply) {
        Ok(n) if n > 0 => Some(reply),
        _ => None,
    }
}

fn reply_says(reply: &str, key: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(reply.trim())
        .ok()
        .and_then(|v| v.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(false)
}

/// Sends `PING` and waits at most `timeout` for `{"ok":true,"pong":true}`.
pub fn hail(socket: &Path, timeout: Duration) -> HandStatus {
    let deadline = Instant::now() + timeout;
    let mut line = match open_line(socket, timeout) {
        Ok(line) => line,
        Err(Unreachable::Nobody) => return HandStatus::Dead,
        Err(Unreachable::Odd) => return HandStatus::Stale,
    };
    if line.send(PING_LINE).is_err() {
        return HandStatus::Stale;
    }
    match read_reply(&line, deadline) {
        Some(reply) if reply.trim() == "READY" || reply_says(&reply, "pong") => {
            HandStatus::Ready { pid: sibling_badge_pid(socket) }
        }
        _ => HandStatus::Stale,
    }
}

/// The badge beside a socket in the crew dir (`one-03.rv` → `one-03.badge`).
fn sibling_badge_pid(socket: &Path) -> Option<u32> {
    badge_pid(&socket.with_extension("badge"))
}

/// Sends `SHUTDOWN` and waits for the reply or EOF. True when the worker acknowledged or hung up.
fn send_shutdown(socket: &Path, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let Ok(mut line) = open_line(socket, timeout) else { return false };
    if line.send(SHUTDOWN_LINE).is_err() {
        return false;
    }
    match read_reply(&line, deadline) {
        Some(reply) => {
            let trimmed = reply.trim();
            trimmed == "READY" || trimmed == "OK" || reply_says(&reply, "ok")
        }
        // EOF without a reply still means the worker went away.
        None => Instant::now() < deadline,
    }
}

/// Shuts down every worker of `home` and removes every socket and badge. Returns the number halted.
pub fn dismiss_crew(home: &Path, timeout: Duration) -> usize {
    let mut halted = 0;
    let crew = crew_quarters(home);
    let crew_is_real = berths::real_dir_unfollowed(&crew);
    for sighting in sight_crew(home) {
        if send_shutdown(&sighting.socket, timeout) {
            halted += 1;
        }
        let _ = std::fs::remove_file(&sighting.socket);
        if crew_is_real {
            let _ = std::fs::remove_file(&sighting.badge);
        }
    }
    // Badges whose socket already vanished (never through a symlinked crew dir).
    if crew_is_real
        && let Ok(entries) = std::fs::read_dir(&crew)
    {
        for entry in entries.flatten() {
            if entry.file_name().to_str().is_some_and(|n| n.ends_with(".badge"))
                && entry.file_type().is_ok_and(|t| t.is_file())
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    halted
}

/// Starts `whizzlerd` on a socket in a private temp dir, waits for `READY`, then sends `SHUTDOWN`.
pub fn trial_launch(whizzlerd: &Path, timeout: Duration) -> Result<(), String> {
    let dir = trial_dir().map_err(|e| format!("cannot make a temporary directory ({e})"))?;
    let socket = dir.join(berth_leaf(Lane::One, 0, "rv"));
    let outcome = trial_in(whizzlerd, &socket, timeout);
    let _ = std::fs::remove_dir_all(&dir);
    outcome
}

fn trial_dir() -> std::io::Result<PathBuf> {
    // Short base so the socket fits in sun_path even with a long TMPDIR.
    let base = if cfg!(unix) { PathBuf::from("/tmp") } else { std::env::temp_dir() };
    let jitter = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.subsec_nanos());
    let dir = base.join(format!("wz-crew-trial-{}-{jitter:08x}", std::process::id()));
    crate::chores::burrow::owner_dir_builder().create(&dir).map(|()| dir)
}

fn trial_in(whizzlerd: &Path, socket: &Path, timeout: Duration) -> Result<(), String> {
    let mut cmd = Command::new(whizzlerd);
    cmd.arg("--sock")
        .arg(socket)
        .arg("--parent-pid")
        .arg(std::process::id().to_string())
        .arg("--idle-secs")
        .arg("30")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    if let Some((var, val)) = trial_loader_env(whizzlerd) {
        cmd.env(var, val);
    }
    let mut child = cmd.spawn().map_err(|e| format!("cannot start it ({e})"))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        let _ = BufReader::new(stdout).take(64 * 1024).read_line(&mut first);
        let _ = tx.send(first);
    });
    let first = rx.recv_timeout(timeout).ok();
    let verdict = match first.as_deref().map(str::trim) {
        Some("READY") => {
            if send_shutdown(socket, HAIL_TIMEOUT) {
                Ok(())
            } else {
                Err("it started but did not answer SHUTDOWN".to_string())
            }
        }
        Some(line) if line.starts_with("ERROR ") => Err(line["ERROR ".len()..].to_string()),
        Some("") => Err(match child.try_wait() {
            Ok(Some(status)) => format!("it exited with {status} before saying READY"),
            _ => "it closed its output before saying READY".to_string(),
        }),
        Some(other) => Err(format!("it printed {other:?} instead of READY")),
        None => Err(format!("it did not say READY within {} s", timeout.as_secs())),
    };
    if crate::toolfacts::run::wait_bounded(&mut child, Duration::from_secs(2)).ok().flatten().is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    verdict
}

#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
fn trial_loader_env(whizzlerd: &Path) -> Option<(&'static str, std::ffi::OsString)> {
    use crate::toolfacts::plugin_file::driver_tag_of;
    use crate::toolfacts::rustup::{RUSTUP_ASK_SPAN, installed_rustc, toolchain_for_driver};
    let var = if cfg!(windows) {
        "PATH"
    } else if cfg!(target_os = "macos") {
        "DYLD_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(parent) = whizzlerd.parent() {
        if let Some(up) = parent.parent() {
            dirs.push(up.join("backend"));
        }
        dirs.push(parent.to_path_buf());
    }
    if let Some(tag) = driver_tag_of(whizzlerd)
        && let Some(tc) = toolchain_for_driver(&tag, RUSTUP_ASK_SPAN)
        && let Some(rustc) = installed_rustc(&tc)
    {
        if cfg!(windows) {
            if let Some(bin) = rustc.parent() {
                dirs.push(bin.to_path_buf());
            }
        } else if let Some(lib) = rustc.parent().and_then(Path::parent).map(|p| p.join("lib")) {
            dirs.push(lib);
        }
    }
    if let Some(existing) = std::env::var_os(var) {
        dirs.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(dirs).ok().map(|val| (var, val))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;

    fn scratch_home(tag: &str) -> PathBuf {
        let home = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), &format!("pm-{tag}"));
        std::fs::create_dir(home.join(CREW_DIR)).unwrap();
        home
    }

    /// A fake worker: answers PING with pong, SHUTDOWN with ok, then stops.
    fn fake_worker(socket: &Path, answer: bool) -> std::thread::JoinHandle<()> {
        let listener = UnixListener::bind(socket).unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut out = stream;
                if !answer {
                    std::thread::sleep(Duration::from_millis(400));
                    continue;
                }
                match line.trim() {
                    "PING" => {
                        let _ = out.write_all(b"{\"ok\":true,\"pong\":true}\n");
                    }
                    "SHUTDOWN" => {
                        let _ = out.write_all(b"{\"ok\":true}\n");
                        return;
                    }
                    _ => {}
                }
            }
        })
    }

    #[test]
    fn poolmap_pool_list_sees_ready_stale_and_dead_berths() {
        let home = scratch_home("list");
        let crew = crew_quarters(&home);
        let ready = crew.join("one-00.rv");
        let _worker = fake_worker(&ready, true);
        std::fs::write(crew.join("one-00.badge"), "crew-badge 1\nfeed\npid 777\n").unwrap();
        let stale = crew.join("many-02.rv");
        let _mute = fake_worker(&stale, false);
        let dead = crew.join("many-05.rv");
        drop(UnixListener::bind(&dead).unwrap()); // socket file with nobody listening
        std::fs::write(crew.join("junk.rv"), "").unwrap();

        let seen = sight_crew(&home);
        let names: Vec<_> = seen.iter().map(|s| (s.lane, s.berth)).collect();
        assert_eq!(names, vec![(Lane::One, 0), (Lane::Many, 2), (Lane::Many, 5)]);

        let short = Duration::from_millis(200);
        assert_eq!(hail(&ready, HAIL_TIMEOUT), HandStatus::Ready { pid: Some(777) });
        assert_eq!(hail(&stale, short), HandStatus::Stale);
        assert_eq!(hail(&dead, short), HandStatus::Dead);
        assert_eq!(hail(&crew.join("one-09.rv"), short), HandStatus::Dead);

        let rows = crate::chores::pool_cmd::survey_crew(&home, short);
        let states: Vec<_> = rows.iter().map(|r| r.status.word()).collect();
        assert_eq!(states, ["ready", "stale", "dead"]);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn poolmap_dismiss_crew_halts_and_cleans_up() {
        let home = scratch_home("dismiss");
        let crew = crew_quarters(&home);
        let socket = crew.join("one-01.rv");
        let worker = fake_worker(&socket, true);
        std::fs::write(crew.join("one-01.badge"), "crew-badge 1\nfeed\npid 1\n").unwrap();
        std::fs::write(crew.join("many-04.badge"), "crew-badge 1\nfeed\npid 2\n").unwrap();
        assert_eq!(dismiss_crew(&home, HAIL_TIMEOUT), 1);
        worker.join().unwrap();
        assert!(!socket.exists());
        assert!(!crew.join("one-01.badge").exists());
        assert!(!crew.join("many-04.badge").exists());
        assert_eq!(dismiss_crew(&home, HAIL_TIMEOUT), 0, "safe with no workers");
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn poolmap_trial_launch_reports_a_missing_daemon() {
        let err = trial_launch(Path::new("/nonexistent/whizzlerd"), Duration::from_secs(1)).unwrap_err();
        assert!(err.starts_with("cannot start it"), "{err}");
    }

    #[test]
    fn poolmap_endpoint_files_parse() {
        let (addr, token) = tcp_endpoint(b"127.0.0.1:4100 abcd\n").unwrap();
        assert_eq!(addr.port(), 4100);
        assert_eq!(token, "abcd");
        assert!(tcp_endpoint(b"10.0.0.1:4100 abcd").is_none());
        assert!(tcp_endpoint(b"\x00\x01").is_none());
    }
}
