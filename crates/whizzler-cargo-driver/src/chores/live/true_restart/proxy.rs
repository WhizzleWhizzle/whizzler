//! Zero-drop local TCP reverse proxy for unmodified servers under `whizzler live --proxy`.
//!
//! The proxy binds the user-facing address once and forwards each accepted connection
//! to the currently active revision's ephemeral loopback backend port. During cutover,
//! `switch_upstream` atomically redirects all new connections to the successor while
//! tracking in-flight connections on the previous generation so they finish draining
//! before the old child process is stopped.

use std::io;
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Tracks one active backend generation behind the dev proxy.
#[derive(Debug)]
pub(super) struct BackendTarget {
    pub(super) addr: SocketAddr,
    #[allow(dead_code)]
    pub(super) generation: u64,
    active_conns: Arc<AtomicUsize>,
}

impl BackendTarget {
    pub(super) fn new(addr: SocketAddr, generation: u64) -> Arc<Self> {
        Arc::new(Self {
            addr,
            generation,
            active_conns: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub(super) fn active_connections(&self) -> usize {
        self.active_conns.load(Ordering::Acquire)
    }

    /// Waits up to `timeout` for all in-flight TCP connections to this generation to finish.
    /// Returns the number of connections still open if the deadline expired.
    pub(super) fn wait_for_drain(&self, timeout: Duration) -> usize {
        let deadline = Instant::now() + timeout;
        loop {
            let active = self.active_connections();
            if active == 0 || Instant::now() >= deadline {
                return active;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

struct ConnGuard(Arc<AtomicUsize>);

impl ConnGuard {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter.clone())
    }
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Running local TCP proxy owned by `whizzler live`.
pub(super) struct DevProxy {
    public_addr: SocketAddr,
    upstream: Arc<RwLock<Option<Arc<BackendTarget>>>>,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl DevProxy {
    /// Binds `bind_addr` immediately and starts accepting connections in the background.
    pub(super) fn start(bind_addr: &str) -> io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let public_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let upstream: Arc<RwLock<Option<Arc<BackendTarget>>>> = Arc::new(RwLock::new(None));
        let stop = Arc::new(AtomicBool::new(false));

        let upstream_bg = upstream.clone();
        let stop_bg = stop.clone();
        let accept_thread = thread::Builder::new()
            .name("whizzler-live-proxy".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((client, _)) => {
                            let target = upstream_bg.read().ok().and_then(|g| g.clone());
                            let Some(target) = target else {
                                drop(client);
                                continue;
                            };
                            let _ = thread::Builder::new()
                                .name("whizzler-proxy-conn".into())
                                .spawn(move || relay_connection(client, target));
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            public_addr,
            upstream,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub(super) fn public_addr(&self) -> SocketAddr {
        self.public_addr
    }

    /// Picks a currently free ephemeral loopback port for the next child backend.
    pub(super) fn reserve_ephemeral_addr() -> io::Result<SocketAddr> {
        let probe = TcpListener::bind("127.0.0.1:0")?;
        probe.local_addr()
    }

    /// Atomically swaps the active upstream target and returns the previous generation
    /// target (if any) so the caller can wait for its in-flight connections to drain.
    pub(super) fn switch_upstream(&self, next: Arc<BackendTarget>) -> Option<Arc<BackendTarget>> {
        let mut guard = self.upstream.write().unwrap();
        guard.replace(next)
    }
}

impl Drop for DevProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

fn relay_connection(client: TcpStream, target: Arc<BackendTarget>) {
    let _guard = ConnGuard::enter(&target.active_conns);
    let _ = client.set_nonblocking(false);
    let _ = client.set_nodelay(true);
    let Ok(backend) = TcpStream::connect_timeout(&target.addr, Duration::from_secs(2)) else {
        return;
    };
    let _ = backend.set_nodelay(true);

    let (Ok(mut client_r), Ok(mut backend_w)) = (client.try_clone(), backend.try_clone()) else {
        return;
    };
    let mut backend_r = backend;
    let mut client_w = client;

    let c2b = thread::spawn(move || {
        let _ = io::copy(&mut client_r, &mut backend_w);
        let _ = backend_w.shutdown(Shutdown::Write);
    });
    let _ = io::copy(&mut backend_r, &mut client_w);
    let _ = client_w.shutdown(Shutdown::Write);
    let _ = c2b.join();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn spawn_echo_server(tag: &'static [u8], hold: Duration) -> (SocketAddr, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 64];
            let n = stream.read(&mut buf).unwrap();
            if !hold.is_zero() {
                thread::sleep(hold);
            }
            stream.write_all(tag).unwrap();
            stream.write_all(&buf[..n]).unwrap();
            stream.flush().unwrap();
        });
        (addr, handle)
    }

    #[test]
    fn dev_proxy_drains_inflight_old_connection_while_routing_new_to_successor() {
        let proxy = DevProxy::start("127.0.0.1:0").unwrap();
        let pub_addr = proxy.public_addr();

        let (v1_addr, v1_srv) = spawn_echo_server(b"v1:", Duration::from_millis(120));
        let (v2_addr, v2_srv) = spawn_echo_server(b"v2:", Duration::ZERO);

        proxy.switch_upstream(BackendTarget::new(v1_addr, 1));

        // Start a slow in-flight client on v1.
        let slow_client = thread::spawn(move || {
            let mut s = TcpStream::connect(pub_addr).unwrap();
            s.write_all(b"ping1").unwrap();
            s.shutdown(Shutdown::Write).unwrap();
            let mut out = Vec::new();
            s.read_to_end(&mut out).unwrap();
            out
        });

        // Wait until the slow connection is active against v1.
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2) {
            let active = proxy
                .upstream
                .read()
                .unwrap()
                .as_ref()
                .unwrap()
                .active_connections();
            if active > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        // Switch proxy to v2 while v1 connection is still in flight.
        let prev = proxy.switch_upstream(BackendTarget::new(v2_addr, 2)).unwrap();

        // New client immediately reaches v2.
        let mut s2 = TcpStream::connect(pub_addr).unwrap();
        s2.write_all(b"ping2").unwrap();
        s2.shutdown(Shutdown::Write).unwrap();
        let mut out2 = Vec::new();
        s2.read_to_end(&mut out2).unwrap();
        assert_eq!(out2, b"v2:ping2");

        // Old connection finishes cleanly on v1 and drains to 0.
        assert_eq!(prev.wait_for_drain(Duration::from_secs(2)), 0);
        assert_eq!(slow_client.join().unwrap(), b"v1:ping1");
        v1_srv.join().unwrap();
        v2_srv.join().unwrap();
    }
}
