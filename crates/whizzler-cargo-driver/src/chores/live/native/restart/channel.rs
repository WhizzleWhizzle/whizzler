//! The first grant releases main. An app can then exec itself once at
//! startup, closing its control stream but retaining the owned child PID.
//!
//! - On Unix (`#[cfg(unix)]`), uses a private Unix domain socket with kernel peer-PID
//!   verification (`SO_PEERCRED` / `LOCAL_PEERPID`).
//! - On Windows (`#[cfg(windows)]`), uses the authenticated loopback TCP + 256-bit CSPRNG
//!   token transport from `chores::live::ipc`.
#[cfg(unix)]
mod unix_imp {
use super::super::super::{Build, read_byte, watch};
use std::{
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            fs::FileTypeExt,
            net::{UnixListener, UnixStream},
        },
    },
    process::Child,
    sync::{Arc, OnceLock, atomic::AtomicBool},
    time::{Duration, Instant},
};

const ATTACH: Duration = Duration::from_secs(15);
// The owned stream must close within STARTUP. Loading a large debug
// executable on a slow volume can take minutes *after* close-on-exec.
const STARTUP: Duration = Duration::from_secs(90);
const EXEC_LOAD: Duration = Duration::from_secs(5 * 60);

fn disconnected(stream: &UnixStream) -> bool {
    let mut byte = 0u8;
    // SAFETY: the stream and byte remain live for this nonblocking peek.
    // Never consume bytes intended for the publication protocol.
    unsafe {
        libc::recv(
            stream.as_raw_fd(),
            std::ptr::from_mut(&mut byte).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        ) == 0
    }
}

// A second instance of the instrumented binary knows the same build key.
// Check the kernel's peer identity before reading any bytes from a client.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn owned(stream: &UnixStream, pid: u32) -> bool {
    #[cfg(target_os = "macos")]
    let (level, option, mut peer) = (libc::SOL_LOCAL, libc::LOCAL_PEERPID, 0 as libc::pid_t);
    #[cfg(target_os = "linux")]
    let (level, option, mut peer) = (
        libc::SOL_SOCKET,
        libc::SO_PEERCRED,
        libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        },
    );
    let size = std::mem::size_of_val(&peer) as libc::socklen_t;
    let mut len = size;
    // SAFETY: stream is live and the target-specific buffer has exactly
    // the type and size required by this socket option.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            level,
            option,
            std::ptr::from_mut(&mut peer).cast(),
            &mut len,
        )
    };
    #[cfg(target_os = "linux")]
    let peer = peer.pid;
    rc == 0 && len == size && u32::try_from(peer) == Ok(pid)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn owned(_: &UnixStream, _: u32) -> bool {
    false
}

struct Startup {
    listener: UnixListener,
    until: Instant,
    hello: Vec<u8>,
    closed: Arc<OnceLock<Instant>>,
}

impl Startup {
    fn path(&self) -> io::Result<std::path::PathBuf> {
        self.listener
            .local_addr()?
            .as_pathname()
            .map(ToOwned::to_owned)
            .ok_or_else(|| io::Error::other("missing native socket path"))
    }

    // A concurrent fork can retain a descriptor until exec. Unlink the
    // private socket before granting or publishing so even that descriptor
    // cannot accept a new connection by name. Existing streams stay valid.
    fn unbind(&self) -> io::Result<()> {
        let path = self.path()?;
        if !std::fs::symlink_metadata(&path)?.file_type().is_socket() {
            return Err(io::Error::other("native socket was replaced"));
        }
        std::fs::remove_file(path)
    }

    // Timestamp close-on-exec independently of slow workspace scans. This
    // observer cannot accept, send, grant access or extend its own deadline.
    fn observe(&self, stream: &UnixStream) -> io::Result<()> {
        let stream = stream.try_clone()?;
        let closed = Arc::downgrade(&self.closed);
        let until = self.until;
        std::thread::Builder::new()
            .name("native-startup".into())
            .spawn(move || {
                while closed.strong_count() != 0 && Instant::now() < until {
                    if disconnected(&stream) {
                        if let Some(closed) = closed.upgrade() {
                            let _ = closed.set(Instant::now());
                        }
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            })?;
        Ok(())
    }

    fn loading(&mut self, stream: &UnixStream) -> bool {
        if disconnected(stream) {
            let _ = self.closed.set(Instant::now());
        }
        if let Some(&when) = self.closed.get()
            && when < self.until
        {
            self.until = when + EXEC_LOAD;
            return true;
        }
        false
    }

    fn check(&self, app: &mut Child, stop: &AtomicBool) -> io::Result<()> {
        if watch::ctrl_c_seen(stop) {
            return Err(io::Error::other("native attachment interrupted"));
        }
        if Instant::now() >= self.until {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "native attachment timed out",
            ));
        }
        if let Some(status) = app.try_wait()? {
            return Err(io::Error::other(format!(
                "native app exited before attachment ({status})"
            )));
        }
        Ok(())
    }

    fn accept(&self, pid: u32) -> io::Result<Option<UnixStream>> {
        match self.listener.accept() {
            Ok((stream, _)) => Ok(owned(&stream, pid).then_some(stream)),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn wait(&self, app: &mut Child, stop: &AtomicBool) -> io::Result<UnixStream> {
        loop {
            self.check(app, stop)?;
            if let Some(stream) = self.accept(app.id())? {
                return Ok(stream);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn reconnect(
        &self,
        incoming: &mut Option<UnixStream>,
        current: &mut UnixStream,
        app: &mut Child,
        stop: &AtomicBool,
    ) -> io::Result<()> {
        let stream = match incoming {
            Some(stream) => stream,
            None => incoming.insert(self.wait(app, stop)?),
        };
        if self.read_hello(stream, app, stop)? != self.hello {
            return Err(io::Error::other("native handshake changed on exec"));
        }
        self.unbind()?;
        stream.write_all(b"+")?;
        std::mem::swap(current, stream);
        Ok(())
    }

    fn read_hello(
        &self,
        stream: &mut UnixStream,
        app: &mut Child,
        stop: &AtomicBool,
    ) -> io::Result<Vec<u8>> {
        let mut buf = vec![0; self.hello.len()];
        let mut rest = buf.as_mut_slice();
        let deadline = Instant::now() + Duration::from_secs(10);
        stream.set_nonblocking(true)?;
        while !rest.is_empty() {
            self.check(app, stop)?;
            if Instant::now() >= deadline {
                return Err(io::Error::other("native handshake timed out"));
            }
            match stream.read(rest) {
                Ok(0) => return Err(io::Error::other("incomplete native handshake")),
                Ok(n) => rest = &mut rest[n..],
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e),
            }
        }
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        self.check(app, stop)?;
        Ok(buf)
    }
}

struct Decisions {
    path: std::path::PathBuf,
    key: String,
    pid: u32,
    revision: usize,
}

impl Decisions {
    fn commit(&self, control: &mut UnixStream) -> io::Result<u8> {
        let revision = self.revision;
        let listener = UnixListener::bind(&self.path)?;
        let nonce = crate::session::mint_token_hex();
        let pair = (|| -> io::Result<_> {
            listener.set_nonblocking(true)?;
            writeln!(control, "DECIDE {nonce}")?;
            if read_byte(control)? != b'?' {
                return Err(io::Error::other("native decision not ready"));
            }
            // The host queues both connections before signalling readiness.
            let accept = |role: &str| -> io::Result<UnixStream> {
                for _ in 0..32 {
                    let (mut stream, _) = listener.accept()?;
                    if !owned(&stream, self.pid) {
                        continue;
                    }
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
                    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
                    let expected = format!("{} {revision} {role}\n", self.key);
                    let mut hello = vec![0; expected.len()];
                    stream.read_exact(&mut hello)?;
                    if hello == expected.as_bytes() {
                        return Ok(stream);
                    }
                    break;
                }
                Err(io::Error::other("invalid native decision peer"))
            };
            Ok((accept("C")?, accept("S")?))
        })();
        drop(listener);
        if !std::fs::symlink_metadata(&self.path)?.file_type().is_socket() {
            return Err(io::Error::other("native decision socket was replaced"));
        }
        std::fs::remove_file(&self.path)?;
        let (primary, status) = pair?;
        let ask = |mut stream: UnixStream, verb: &str| {
            writeln!(stream, "{verb} {revision} {nonce}")?;
            match read_byte(&mut stream)? {
                code @ (b'.' | b'B' | b'L') => Ok(code),
                _ => Err(io::Error::other("unknown native commit outcome")),
            }
        };
        // Drop the first stream before asking for the decision. Never
        // resend COMMIT, even if the original write itself failed.
        ask(primary, "COMMIT").or_else(|_| ask(status, "STATUS"))
    }
}

pub(in super::super::super) struct Channel {
    stream: UnixStream,
    startup: Option<Startup>,
    decisions: Option<Decisions>,
    expired: Option<std::path::PathBuf>,
}

impl Build {
    pub(in super::super::super) fn attach(
        &mut self,
        listener: UnixListener,
        app: &mut Child,
        stop: &AtomicBool,
    ) -> io::Result<Channel> {
        let greeting = format!("{} {}\n", self.key, app.id());
        let mut startup = Startup {
            listener,
            until: Instant::now() + ATTACH,
            hello: vec![0; greeting.len() + self.layout.static_count],
            closed: Arc::default(),
        };
        let mut stream = startup.wait(app, stop)?;
        startup.hello = startup.read_hello(&mut stream, app, stop)?;
        let mask = startup
            .hello
            .strip_prefix(greeting.as_bytes())
            .ok_or_else(|| io::Error::other("invalid native handshake"))?;
        self.layout.identify_counters(mask)?;
        Ok(Channel {
            stream,
            decisions: self.whole_crate().then_some(Decisions {
                path: startup.path()?.with_file_name("decide"),
                key: self.key.clone(),
                pid: app.id(),
                revision: 0,
            }),
            startup: Some(startup),
            expired: None,
        })
    }
}

impl Channel {
    pub fn admission(&mut self, pause: bool) -> io::Result<()> {
        self.stream.write_all(if pause {b"PAUSE\n"} else {b"RESUME\n"})?;
        match read_byte(&mut self.stream)? {
            b'.' => Ok(()),
            b'B' => Err(io::Error::other("listener still has an active connection")),
            _ => Err(io::Error::other("invalid admission response")),
        }
    }

    pub fn release(&mut self) -> io::Result<()> {
        if let Some(startup) = &mut self.startup {
            startup.until = Instant::now() + STARTUP;
            startup.observe(&self.stream)?;
        }
        self.stream.write_all(b"+")
    }

    pub fn finish(&mut self, commit: bool) -> io::Result<u8> {
        // Never let a new copy of the original host impersonate a live
        // generation, even after undo. A lost commit cannot be replayed.
        if commit {
            if let Some(startup) = self.startup.take() {
                startup.unbind()?;
            }
            if let Some(path) = self.expired.take() {
                std::fs::remove_file(path)?;
            }
            if let Some(decisions) = &self.decisions {
                return decisions.commit(&mut self.stream);
            }
        }
        self.stream
            .write_all(if commit { b"+\n" } else { b"-\n" })?;
        read_byte(&mut self.stream)
    }

    // A late copy must never attach. If this host is still unpatched,
    // allow only its exact greeting to continue without reload support.
    // The controller revokes this fallback before sending any commit.
    fn expire(&mut self, startup: &Startup) -> io::Result<()> {
        let path = startup.path()?.with_file_name("expired");
        std::fs::File::create_new(&path)?.write_all(&startup.hello)?;
        self.expired = Some(path);
        startup.unbind()
    }

    pub fn poll(&mut self, app: &mut Child, stop: &AtomicBool) -> io::Result<bool> {
        let Some(mut startup) = self.startup.take() else {
            if self.expired.is_some() && disconnected(&self.stream) {
                return Err(io::Error::other("native startup re-exec window expired"));
            }
            return Ok(false);
        };
        let mut incoming = startup.accept(app.id())?;
        if !startup.loading(&self.stream) {
            if Instant::now() >= startup.until {
                self.expire(&startup)?;
            } else {
                self.startup = Some(startup);
            }
            return Ok(false);
        }
        // Avoid competing with the system loader for disk bandwidth. Stay
        // responsive to interrupts and follow the exact child as it loads.
        match startup.reconnect(&mut incoming, &mut self.stream, app, stop) {
            Ok(()) => Ok(true),
            Err(e) => {
                // Keep the incoming socket open until an expired host can
                // see its timeout marker on return from the grant read.
                if e.kind() == io::ErrorKind::TimedOut && Instant::now() >= startup.until {
                    self.expire(&startup)?;
                }
                Err(e)
            }
        }
    }

    pub fn stage(&mut self, message: &str, app: &mut Child, stop: &AtomicBool) -> io::Result<u8> {
        if let Some(decisions) = &mut self.decisions {
            let revision = message
                .strip_prefix('W')
                .unwrap_or(message)
                .split_once(' ')
                .and_then(|(word, _)| word.parse::<usize>().ok())
                .filter(|&v| v > decisions.revision)
                .ok_or_else(|| io::Error::other("invalid native stage revision"))?;
            decisions.revision = revision;
        }
        let send = |stream: &mut UnixStream| {
            writeln!(stream, "{message}")?;
            read_byte(stream)
        };
        match send(&mut self.stream) {
            // Exec can race compilation or the very first stage request. A
            // stage has no publication effect and can be retried exactly once.
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::BrokenPipe
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::UnexpectedEof
                ) =>
            {
                if self.poll(app, stop)? {
                    send(&mut self.stream)
                } else {
                    Err(e)
                }
            }
            result => result,
        }
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    use crate::session::mint_token_hex;
    use std::path::Path;

    #[test]
    fn lost_commit_reply_queries_the_same_revision_without_replay() {
        use std::io::{BufRead, BufReader};
        let path = Path::new("/tmp").join(format!("wz-status-{}", mint_token_hex()));
        let (mut stream, peer) = UnixStream::pair().unwrap();
        let mut decisions = Decisions {
            path: path.clone(),
            key: mint_token_hex(),
            pid: std::process::id(),
            revision: 0,
        };
        let key = decisions.key.clone();
        let host = std::thread::spawn(move || {
            let mut control = BufReader::new(peer);
            for (revision, result) in [(1, b'.'), (3, b'B'), (4, b'L')] {
                let mut line = String::new();
                control.read_line(&mut line).unwrap();
                let nonce = line.strip_prefix("DECIDE ").unwrap();
                let connect = |role: &str| {
                    let mut socket = UnixStream::connect(&path).unwrap();
                    writeln!(socket, "{key} {revision} {role}").unwrap();
                    BufReader::new(socket)
                };
                let mut first = connect("C");
                let mut second = connect("S");
                control.get_mut().write_all(b"?").unwrap();
                let mut frame = String::new();
                first.read_line(&mut frame).unwrap();
                assert_eq!(frame, format!("COMMIT {revision} {nonce}"));
                assert!(!path.exists());
                drop(first);
                frame.clear();
                second.read_line(&mut frame).unwrap();
                assert_eq!(frame, format!("STATUS {revision} {nonce}"));
                second.get_mut().write_all(&[result]).unwrap();
            }
        });
        for (revision, result) in [(1, b'.'), (3, b'B'), (4, b'L')] {
            decisions.revision = revision;
            assert_eq!(decisions.commit(&mut stream).unwrap(), result);
        }
        host.join().unwrap();
    }

    #[test]
    fn close_during_a_slow_scan_is_timed_from_the_owned_stream() {
        let path = Path::new("/tmp").join(format!("wz-exec-{}", mint_token_hex()));
        let listener = UnixListener::bind(&path).unwrap();
        let (stream, peer) = UnixStream::pair().unwrap();
        let mut startup = Startup {
            listener,
            until: Instant::now() + STARTUP,
            hello: vec![],
            closed: Arc::default(),
        };
        startup.observe(&stream).unwrap();
        assert!(!startup.loading(&stream));
        drop(peer);
        // No watcher poll while the scan runs. The independent observer
        // must record EOF before the first poll after the deadline.
        let limit = Instant::now() + Duration::from_secs(5);
        while startup.closed.get().is_none() {
            assert!(Instant::now() < limit, "missed close-on-exec");
            std::thread::sleep(Duration::from_millis(10));
        }
        let closed = *startup.closed.get().unwrap();
        startup.until = closed + Duration::from_nanos(1);
        assert!(Instant::now() > startup.until);
        assert!(startup.loading(&stream));
        assert_eq!(startup.until, closed + EXEC_LOAD);
        // A close at or after the cutoff cannot start a new window.
        startup.until = closed;
        assert!(!startup.loading(&stream));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn expiry_allows_only_the_unpatched_original_and_commit_revokes_it() {
        let dir = Path::new("/tmp").join(format!("wz-expiry-{}", mint_token_hex()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("control");
        let listener = UnixListener::bind(&path).unwrap();
        listener.set_nonblocking(true).unwrap();
        let (stream, mut peer) = UnixStream::pair().unwrap();
        let mut app = std::process::Command::new("/bin/cat")
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let hello = format!("key {}\n\x01\x00", app.id()).into_bytes();
        let mut channel = Channel {
            stream,
            startup: Some(Startup {
                listener,
                until: Instant::now(),
                hello: hello.clone(),
                closed: Arc::default(),
            }),
            decisions: None,
            expired: None,
        };
        assert!(!channel.poll(&mut app, &AtomicBool::new(false)).unwrap());
        assert!(UnixStream::connect(&path).is_err());
        let marker = dir.join("expired");
        assert_eq!(std::fs::read(&marker).unwrap(), hello);
        peer.write_all(b"..").unwrap();
        assert_eq!(channel.finish(false).unwrap(), b'.');
        assert!(marker.exists());
        assert_eq!(channel.finish(true).unwrap(), b'.');
        assert!(!marker.exists());
        assert!(app.wait().unwrap().success());
        assert!(!path.exists());
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn only_the_kernel_peer_can_attach_and_publication_closes_the_listener() {
        let path = Path::new("/tmp").join(format!("wz-peer-{}", mint_token_hex()));
        let listener = UnixListener::bind(&path).unwrap();
        // Model a concurrent fork holding the listener until exec. The name
        // must become unreachable even while the extra descriptor is live.
        let inherited = listener.try_clone().unwrap();
        let (stream, mut peer) = UnixStream::pair().unwrap();
        let mut channel = Channel {
            stream,
            startup: Some(Startup {
                listener,
                until: Instant::now() + STARTUP,
                hello: vec![],
                closed: Arc::default(),
            }),
            decisions: None,
            expired: None,
        };
        let startup = channel.startup.as_ref().unwrap();
        let pid = std::process::id();
        // A claimed PID alone must never authorize even a well-formed peer.
        let mut stranger = UnixStream::connect(&path).unwrap();
        writeln!(stranger, "key {}", pid + 1).unwrap();
        assert!(startup.accept(pid + 1).unwrap().is_none());
        let _client = UnixStream::connect(&path).unwrap();
        assert!(startup.accept(pid).unwrap().is_some());

        peer.write_all(b"..").unwrap();
        assert_eq!(channel.finish(false).unwrap(), b'.');
        assert!(channel.startup.is_some());
        assert_eq!(channel.finish(true).unwrap(), b'.');
        assert!(channel.startup.is_none());
        assert!(UnixStream::connect(&path).is_err());
        assert!(!path.exists());
        drop(inherited);
    }
}
}

#[cfg(unix)]
pub(in super::super) use unix_imp::Channel;

#[cfg(windows)]
#[allow(dead_code)]
mod win_imp {
    use super::super::super::{read_byte, watch};
    use crate::chores::live::ipc::{LiveListener, LiveStream};
    use std::{
        io::{self, Read, Write},
        path::PathBuf,
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };

    const ATTACH: Duration = Duration::from_secs(15);

    /// Authenticated loopback TCP control channel for Windows native-reload hosts.
    pub(super) struct Channel {
        stream: LiveStream,
        listener: Option<LiveListener>,
    }

    impl Channel {
        /// Accepts and authenticates a child host over `listener`, verifying the
        /// `<key> <pid>\n<static-mask>` greeting before returning the control channel.
        pub(super) fn attach(
            listener: LiveListener,
            key: &str,
            pid: u32,
            static_count: usize,
            stop: &AtomicBool,
        ) -> io::Result<(Self, Vec<u8>)> {
            let greeting = format!("{key} {pid}\n");
            let expected_len = greeting.len() + static_count;
            let until = Instant::now() + ATTACH;
            listener.set_nonblocking(true)?;
            let mut stream = loop {
                if watch::ctrl_c_seen(stop) {
                    return Err(io::Error::other("native attachment interrupted"));
                }
                if Instant::now() >= until {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "native attachment timed out",
                    ));
                }
                match listener.accept() {
                    Ok(stream) => break stream,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::PermissionDenied
                        ) =>
                    {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => return Err(e),
                }
            };
            stream.set_nonblocking(false)?;
            stream.set_read_timeout(Some(Duration::from_secs(10)))?;
            stream.set_write_timeout(Some(Duration::from_secs(3)))?;
            let mut hello = vec![0u8; expected_len];
            stream.read_exact(&mut hello)?;
            let mask = hello
                .strip_prefix(greeting.as_bytes())
                .ok_or_else(|| io::Error::other("invalid native handshake"))?
                .to_vec();
            Ok((
                Self {
                    stream,
                    listener: Some(listener),
                },
                mask,
            ))
        }

        pub(super) fn endpoint_path(&self) -> Option<PathBuf> {
            self.listener.as_ref().map(|l| l.path().to_path_buf())
        }

        pub(super) fn is_disconnected(&self) -> bool {
            self.stream.is_disconnected()
        }

        pub(super) fn release(&mut self) -> io::Result<()> {
            self.stream.write_all(b"+")?;
            self.stream.flush()
        }

        pub(super) fn stage(&mut self, message: &str) -> io::Result<u8> {
            writeln!(self.stream, "{message}")?;
            self.stream.flush()?;
            read_byte(&mut self.stream)
        }

        pub(super) fn finish(&mut self, commit: bool) -> io::Result<u8> {
            if commit && let Some(listener) = self.listener.take() {
                let _ = listener.unbind();
            }
            self.stream
                .write_all(if commit { b"+\n" } else { b"-\n" })?;
            self.stream.flush()?;
            read_byte(&mut self.stream)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::net::TcpStream;

        #[test]
        fn windows_native_channel_authenticates_stages_commits_and_unbinds() {
            let dir = crate::chores::burrow::scratch_den("native-win-chan");
            let endpoint = dir.join("control");
            let listener = LiveListener::bind(&endpoint).unwrap();
            let raw = std::fs::read_to_string(&endpoint).unwrap();
            let addr: std::net::SocketAddr = raw.lines().next().unwrap().parse().unwrap();
            let pid = std::process::id();
            let stop = AtomicBool::new(false);

            let (bad_done_tx, bad_done_rx) = std::sync::mpsc::channel::<()>();

            std::thread::scope(|scope| {
                // First, an unauthenticated TCP connection with a forged token must be ignored.
                let intruder = scope.spawn(move || {
                    let mut bad = TcpStream::connect(addr).unwrap();
                    let _ = bad.write_all(format!("{}\n", "0".repeat(64)).as_bytes());
                    let _ = bad.flush();
                    let mut sink = [0u8; 8];
                    let _ = bad.read(&mut sink);
                    bad_done_tx.send(()).unwrap();
                });

                let ep = &endpoint;
                let host = scope.spawn(move || {
                    bad_done_rx.recv().unwrap();
                    let mut client = LiveStream::connect(ep).unwrap();
                    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let mut hello = format!("testkey {pid}\n").into_bytes();
                    hello.extend_from_slice(&[1, 0]);
                    client.write_all(&hello).unwrap();
                    client.flush().unwrap();

                    assert_eq!(read_byte(&mut client).unwrap(), b'+');
                    let mut line = String::new();
                    let mut reader = io::BufReader::new(client);
                    io::BufRead::read_line(&mut reader, &mut line).unwrap();
                    assert_eq!(line, "1 1,2 \n");
                    reader.get_mut().write_all(b"?").unwrap();
                    reader.get_mut().flush().unwrap();

                    let mut commit = String::new();
                    io::BufRead::read_line(&mut reader, &mut commit).unwrap();
                    assert_eq!(commit, "+\n");
                    reader.get_mut().write_all(b".").unwrap();
                    reader.get_mut().flush().unwrap();
                });

                let (mut channel, mask) =
                    Channel::attach(listener, "testkey", pid, 2, &stop).unwrap();
                assert_eq!(mask, vec![1, 0]);
                assert_eq!(channel.endpoint_path().as_deref(), Some(endpoint.as_path()));
                assert!(!channel.is_disconnected());

                channel.release().unwrap();
                assert_eq!(channel.stage("1 1,2 ").unwrap(), b'?');
                assert_eq!(channel.finish(true).unwrap(), b'.');
                assert!(
                    !endpoint.exists(),
                    "committing a generation must remove the endpoint file"
                );

                intruder.join().unwrap();
                host.join().unwrap();

                let deadline = Instant::now() + Duration::from_secs(2);
                while !channel.is_disconnected() {
                    assert!(Instant::now() < deadline, "expected disconnect after host exit");
                    std::thread::sleep(Duration::from_millis(10));
                }
            });

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
