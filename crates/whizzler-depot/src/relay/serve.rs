//! The read-only HTTP server behind `whizzler depot share` (§11.11.1, D3.13).
//! One request per connection, GET and HEAD only, regular files inside the depot only.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use super::routes::{parse_route, Route};
use crate::edition::{inspect_root, RootState, EDITION_MARKER, EDITION_TEXT};
use crate::fault::{DepotError, DepotResult};
use crate::fsguard::open_unfollowed;
use crate::hexkey::HexKey;
use crate::layout::{sharded_path, Depot, AREA_LEDGER};
use crate::notices::{say_share_refused, say_sharing};
use crate::upkeep::Survey;

const CONNECTION_TIMEOUT_SECS: u64 = 15;
/// A request head larger than this gets 400.
const REQUEST_HEAD_LIMIT_BYTES: usize = 16 * 1024;
const BODY_NOT_FOUND: &str = "not found\n";
const BODY_NOT_ALLOWED: &str = "method not allowed\n";
const BODY_BAD_REQUEST: &str = "bad request\n";

/// A bound, not yet serving, share listener.
pub struct ShareServer {
    listener: TcpListener,
    depot: Depot,
    slots: Arc<Slots>,
}

struct Slots {
    busy: Mutex<usize>,
    freed: Condvar,
    max: usize,
}

impl Slots {
    fn take(&self) {
        let mut busy = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        while *busy >= self.max {
            busy = self.freed.wait(busy).unwrap_or_else(|p| p.into_inner());
        }
        *busy += 1;
    }

    fn give_back(&self) {
        let mut busy = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        *busy = busy.saturating_sub(1);
        self.freed.notify_one();
    }
}

impl Depot {
    /// Missing/empty root → Ok(Survey::NoDepot) without binding; Foreign → Err(NotADepot); bind error → Err(Io).
    pub fn bind_share(&self, addr: &str, max_connections: usize) -> DepotResult<Survey<ShareServer>> {
        match inspect_root(self.root()) {
            RootState::Missing | RootState::Empty => return Ok(Survey::NoDepot),
            RootState::Foreign { why } => return Err(DepotError::NotADepot { root: self.root().to_path_buf(), why }),
            RootState::Ready => {}
        }
        let listener = TcpListener::bind(addr).map_err(|e| DepotError::io("bind", Path::new(addr), e))?;
        let slots = Arc::new(Slots { busy: Mutex::new(0), freed: Condvar::new(), max: max_connections.max(1) });
        Ok(Survey::Found(ShareServer { listener, depot: self.clone(), slots }))
    }
}

impl ShareServer {
    pub fn local_addr(&self) -> SocketAddr {
        self.listener.local_addr().unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)))
    }

    /// Prints the D6.1 "sharing" note, then serves until the process ends.
    pub fn serve_forever(self) -> io::Error {
        say_sharing(&self.depot.real_root(), &self.local_addr());
        loop {
            if let Err(e) = self.serve_one() {
                match e.kind() {
                    io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset => {}
                    _ => return e,
                }
            }
        }
    }

    /// Tests: serve exactly `n` connections, then return.
    pub fn serve_count(self, n: usize) -> io::Result<()> {
        let mut workers = Vec::new();
        for _ in 0..n {
            if let Some(worker) = self.accept_and_spawn()? {
                workers.push(worker);
            }
        }
        for worker in workers {
            let _ = worker.join();
        }
        Ok(())
    }

    fn serve_one(&self) -> io::Result<()> {
        self.accept_and_spawn().map(|_| ())
    }

    /// Waits for a free slot, accepts one connection and hands it to a thread.
    fn accept_and_spawn(&self) -> io::Result<Option<std::thread::JoinHandle<()>>> {
        self.slots.take();
        let stream = match self.listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) => {
                self.slots.give_back();
                return Err(e);
            }
        };
        let depot = self.depot.clone();
        let slots = Arc::clone(&self.slots);
        let spawned = std::thread::Builder::new().name("depot-share".into()).spawn(move || {
            answer(&depot, stream);
            slots.give_back();
        });
        match spawned {
            Ok(handle) => Ok(Some(handle)),
            Err(_) => {
                // A failed spawn releases its slot (the closure, and the stream, are dropped).
                self.slots.give_back();
                Ok(None)
            }
        }
    }
}

struct Reply {
    status: &'static str,
    content_type: &'static str,
    extra: Option<&'static str>,
    body: Body,
}

enum Body {
    Text(Vec<u8>),
    File(std::fs::File, u64),
}

impl Reply {
    fn text(status: &'static str, body: &str) -> Reply {
        Reply { status, content_type: "text/plain", extra: None, body: Body::Text(body.as_bytes().to_vec()) }
    }

    fn not_found() -> Reply {
        Reply::text("404 Not Found", BODY_NOT_FOUND)
    }
}

fn answer(depot: &Depot, mut stream: TcpStream) {
    let timeout = Some(Duration::from_secs(CONNECTION_TIMEOUT_SECS));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    let (reply, head_only) = match read_request_line(&mut stream) {
        None => (Reply::text("400 Bad Request", BODY_BAD_REQUEST), false),
        Some((method, target)) => {
            if method != "GET" && method != "HEAD" {
                let mut reply = Reply::text("405 Method Not Allowed", BODY_NOT_ALLOWED);
                reply.extra = Some("Allow: GET, HEAD\r\n");
                (reply, false)
            } else {
                let path = target.split('?').next().unwrap_or("");
                (route_reply(depot, &method, path), method == "HEAD")
            }
        }
    };
    let _ = send(&mut stream, reply, head_only);
}

/// Reads the request head (headers ignored) and returns (method, target).
fn read_request_line(stream: &mut TcpStream) -> Option<(String, String)> {
    let mut head = Vec::new();
    let mut buf = [0u8; 2048];
    loop {
        if head.windows(4).any(|w| w == b"\r\n\r\n") || head.windows(2).any(|w| w == b"\n\n") {
            break;
        }
        if head.len() > REQUEST_HEAD_LIMIT_BYTES {
            return None;
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => head.extend_from_slice(&buf[..n]),
            Err(_) => return None,
        }
    }
    if head.len() > REQUEST_HEAD_LIMIT_BYTES {
        return None;
    }
    let line_end = head.iter().position(|b| *b == b'\n')?;
    let line = std::str::from_utf8(&head[..line_end]).ok()?.trim_end_matches('\r');
    let mut parts = line.split(' ');
    let (method, target, version) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || method.is_empty() || !target.starts_with('/') || !version.starts_with("HTTP/1.") {
        return None;
    }
    Some((method.to_string(), target.to_string()))
}

fn refuse(method: &str, path: &str, why: &str) -> Reply {
    say_share_refused(method, path, why);
    Reply::not_found()
}

fn route_reply(depot: &Depot, method: &str, path: &str) -> Reply {
    let route = match parse_route(path) {
        Ok(route) => route,
        Err(refusal) => return refuse(method, path, refusal.why()),
    };
    match route {
        Route::Health => {
            let marker = depot.real_root().join(EDITION_MARKER);
            match inspect_root(depot.root()) {
                RootState::Ready => serve_file(depot, method, path, &marker, "text/plain"),
                _ => Reply::not_found(),
            }
        }
        Route::Listing(pk) | Route::Roster(pk) => match list_variants(depot, &pk) {
            Ok(Some(text)) => Reply { status: "200 OK", content_type: "text/plain", extra: None, body: Body::Text(text.into_bytes()) },
            Ok(None) => Reply::not_found(),
            Err(why) => refuse(method, path, why),
        },
        Route::Entry(pk, vk) => match depot.seek_dir(&[AREA_LEDGER, pk.shard(), pk.as_str()]) {
            Ok(Some(dir)) => serve_file(depot, method, path, &dir.join(vk.as_str()), "application/octet-stream"),
            Ok(None) => Reply::not_found(),
            Err(e) => refuse_dir_error(method, path, e),
        },
        Route::Object(area, key) => match depot.seek_dir(&[area, key.shard()]) {
            Ok(Some(_)) => serve_file(depot, method, path, &sharded_path(&depot.base(), area, &key), "application/octet-stream"),
            Ok(None) => Reply::not_found(),
            Err(e) => refuse_dir_error(method, path, e),
        },
    }
}

fn refuse_dir_error(method: &str, path: &str, err: DepotError) -> Reply {
    match err {
        DepotError::UnsafePath(_) => refuse(method, path, "symlink"),
        _ => Reply::not_found(),
    }
}

fn serve_file(_depot: &Depot, method: &str, path: &str, file_path: &Path, content_type: &'static str) -> Reply {
    let file = match open_unfollowed(file_path) {
        Ok(file) => file,
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return refuse(method, path, "symlink"),
        Err(_) => {
            if std::fs::symlink_metadata(file_path).is_ok_and(|m| m.file_type().is_symlink()) {
                return refuse(method, path, "symlink");
            }
            return Reply::not_found();
        }
    };
    match file.metadata() {
        Ok(meta) if meta.is_file() => {
            if file_path.file_name().is_some_and(|n| n == EDITION_MARKER) && meta.len() != EDITION_TEXT.len() as u64 {
                return Reply::not_found();
            }
            Reply { status: "200 OK", content_type, extra: None, body: Body::File(file, meta.len()) }
        }
        Ok(_) => refuse(method, path, "not a regular file"),
        Err(_) => Reply::not_found(),
    }
}

/// Sorted variant keys of `pk`, one per line; `Ok(None)` when missing or not a directory.
fn list_variants(depot: &Depot, pk: &HexKey) -> Result<Option<String>, &'static str> {
    let dir = match depot.seek_dir(&[AREA_LEDGER, pk.shard(), pk.as_str()]) {
        Ok(Some(dir)) => dir,
        Ok(None) => return Ok(None),
        Err(DepotError::UnsafePath(p)) => {
            if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err("symlink");
            }
            return Ok(None);
        }
        Err(_) => return Ok(None),
    };
    let Ok(entries) = std::fs::read_dir(&dir) else { return Ok(None) };
    let mut keys: Vec<HexKey> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| e.file_name().to_str().and_then(HexKey::parse))
        .collect();
    keys.sort();
    Ok(Some(keys.iter().map(|k| format!("{k}\n")).collect()))
}

fn send(stream: &mut TcpStream, reply: Reply, head_only: bool) -> io::Result<()> {
    let length = match &reply.body {
        Body::Text(bytes) => bytes.len() as u64,
        Body::File(_, len) => *len,
    };
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {length}\r\n{}Connection: close\r\n\r\n",
        reply.status,
        reply.content_type,
        reply.extra.unwrap_or("")
    );
    stream.write_all(head.as_bytes())?;
    if !head_only {
        match reply.body {
            Body::Text(bytes) => stream.write_all(&bytes)?,
            Body::File(file, len) => {
                let copied = crate::cow::pump(&mut file.take(len), stream)?;
                if copied != len {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "file shrank while serving"));
                }
            }
        }
    }
    stream.flush()?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;
    use crate::relay::{Fetched, HttpMirror};
    use crate::testkit::scratch_depot;
    use crate::ledger::{Payload, UnitRecord};

    fn raw_request(addr: SocketAddr, request: &[u8]) -> (String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(request).unwrap();
        let mut out = Vec::new();
        stream.read_to_end(&mut out).unwrap();
        let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        (String::from_utf8_lossy(&out[..split]).into_owned(), out[split + 4..].to_vec())
    }

    fn start(depot: &Depot, n: usize) -> (SocketAddr, std::thread::JoinHandle<io::Result<()>>) {
        let Survey::Found(server) = depot.bind_share("127.0.0.1:0", 4).unwrap() else { panic!("no depot") };
        let addr = server.local_addr();
        (addr, std::thread::spawn(move || server.serve_count(n)))
    }

    fn sample_record() -> UnitRecord {
        UnitRecord {
            label: "demo".into(),
            created_secs: 1,
            compile_ms: 2,
            inputs: vec![],
            env: vec![],
            outputs: vec![],
            depinfo: None,
            stderr: Payload::Empty,
            stdout: Payload::Empty,
        }
    }

    #[test]
    fn relay_server_answers_every_route() {
        let (_root, depot) = scratch_depot("relay-routes");
        let object = depot.put_bytes(b"object bytes").unwrap();
        let pk = hash_of_bytes(b"pk");
        let vk = hash_of_bytes(b"vk");
        let vk2 = hash_of_bytes(b"vk2");
        depot.write_unit(&pk, &vk, &sample_record()).unwrap();
        depot.write_unit(&pk, &vk2, &sample_record()).unwrap();
        let squeezed_dir = depot.ready_dir(&["squeezed", object.shard()]).unwrap();
        std::fs::write(squeezed_dir.join(object.as_str()), b"packed").unwrap();
        let (addr, server) = start(&depot, 11);
        let get = |path: &str| raw_request(addr, format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes());

        let (head, body) = get("/.depot-edition");
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        assert_eq!(body, EDITION_TEXT.as_bytes());
        let mut sorted = [vk, vk2];
        sorted.sort();
        let listing = format!("{}\n{}\n", sorted[0], sorted[1]);
        let (head, body) = get(&format!("/ed1/ledger/{}/{pk}/", pk.shard()));
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        assert_eq!(String::from_utf8(body).unwrap(), listing);
        let (_, body) = get(&format!("/ed1/ledger/{}/{pk}/roster?x=1", pk.shard()));
        assert_eq!(String::from_utf8(body).unwrap(), listing);
        let (head, body) = get(&format!("/ed1/ledger/{}/{pk}/{vk}", pk.shard()));
        assert!(head.contains("Content-Type: application/octet-stream"), "{head}");
        assert_eq!(UnitRecord::decode(&body), Some(sample_record()));
        let (head, body) = get(&format!("/ed1/bare/{}/{object}", object.shard()));
        assert!(head.contains(&format!("Content-Length: {}", b"object bytes".len())), "{head}");
        assert_eq!(body, b"object bytes");
        let (_, body) = get(&format!("/ed1/squeezed/{}/{object}", object.shard()));
        assert_eq!(body, b"packed");
        let (head, body) = get("/ed1/casts/abc/def");
        assert!(head.starts_with("HTTP/1.1 404"), "{head}");
        assert_eq!(body, b"not found\n");
        let (head, body) = raw_request(addr, b"POST /.depot-edition HTTP/1.1\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 405") && head.contains("Allow: GET, HEAD"), "{head}");
        assert_eq!(body, b"method not allowed\n");
        let (head, body) = raw_request(addr, b"HEAD /.depot-edition HTTP/1.1\r\n\r\n");
        assert!(head.contains(&format!("Content-Length: {}", EDITION_TEXT.len())), "{head}");
        assert!(body.is_empty());
        let (head, body) = raw_request(addr, b"NONSENSE\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 400"), "{head}");
        assert_eq!(body, b"bad request\n");
        let (head, _) = get(&format!("/ed1/ledger/{}/{}/", pk.shard(), hash_of_bytes(b"missing")));
        assert!(head.starts_with("HTTP/1.1 404"), "{head}");
        server.join().unwrap().unwrap();
    }

    #[test]
    fn relay_server_rejects_oversized_heads() {
        let (_root, depot) = scratch_depot("relay-big");
        let (addr, server) = start(&depot, 1);
        let mut request = b"GET /.depot-edition HTTP/1.1\r\nX: ".to_vec();
        request.extend(vec![b'a'; REQUEST_HEAD_LIMIT_BYTES + 10]);
        request.extend(b"\r\n\r\n");
        let mut stream = TcpStream::connect(addr).unwrap();
        let _ = stream.write_all(&request);
        let mut out = Vec::new();
        let _ = stream.read_to_end(&mut out);
        assert!(String::from_utf8_lossy(&out).starts_with("HTTP/1.1 400"));
        server.join().unwrap().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn relay_server_refuses_symlinks() {
        let (root, depot) = scratch_depot("relay-symlink");
        let secret = root.parent().unwrap().join("secret");
        std::fs::write(&secret, b"top secret").unwrap();
        let key = hash_of_bytes(b"top secret");
        let shard = depot.ready_dir(&["bare", key.shard()]).unwrap();
        std::os::unix::fs::symlink(&secret, shard.join(key.as_str())).unwrap();
        let other = hash_of_bytes(b"x");
        std::fs::create_dir_all(root.parent().unwrap().join("elsewhere")).unwrap();
        std::fs::create_dir_all(depot.base().join("squeezed")).unwrap();
        std::os::unix::fs::symlink(root.parent().unwrap().join("elsewhere"), depot.base().join("squeezed").join(other.shard())).unwrap();
        let (addr, server) = start(&depot, 2);
        let (head, body) = raw_request(addr, format!("GET /ed1/bare/{}/{key} HTTP/1.1\r\n\r\n", key.shard()).as_bytes());
        assert!(head.starts_with("HTTP/1.1 404"), "{head}");
        assert_eq!(body, b"not found\n");
        let (head, _) = raw_request(addr, format!("GET /ed1/squeezed/{}/{other} HTTP/1.1\r\n\r\n", other.shard()).as_bytes());
        assert!(head.starts_with("HTTP/1.1 404"), "{head}");
        server.join().unwrap().unwrap();
    }

    #[test]
    fn relay_server_caps_concurrent_connections() {
        let (_root, depot) = scratch_depot("relay-cap");
        let Survey::Found(server) = depot.bind_share("127.0.0.1:0", 1).unwrap() else { panic!() };
        let addr = server.local_addr();
        let handle = std::thread::spawn(move || server.serve_count(2));
        // The first connection holds the only slot by never finishing its head.
        let mut slow = TcpStream::connect(addr).unwrap();
        slow.write_all(b"GET /.depot-edition HTTP/1.1\r\n").unwrap();
        let mut waiting = TcpStream::connect(addr).unwrap();
        waiting.write_all(b"GET /.depot-edition HTTP/1.1\r\n\r\n").unwrap();
        waiting.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
        let mut buf = [0u8; 16];
        assert!(waiting.read(&mut buf).is_err(), "second connection must wait in the backlog");
        slow.write_all(b"\r\n").unwrap();
        let mut out = Vec::new();
        slow.read_to_end(&mut out).unwrap();
        waiting.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut out2 = Vec::new();
        waiting.read_to_end(&mut out2).unwrap();
        assert!(String::from_utf8_lossy(&out2).starts_with("HTTP/1.1 200"));
        handle.join().unwrap().unwrap();
    }

    #[test]
    fn relay_bind_share_on_missing_or_foreign_root() {
        let dir = crate::testkit::scratch_dir("relay-bind");
        let missing = Depot::at(dir.join("missing"));
        assert!(matches!(missing.bind_share("127.0.0.1:0", 1), Ok(Survey::NoDepot)));
        assert!(!dir.join("missing").exists());
        let empty = Depot::at(&dir);
        assert!(matches!(empty.bind_share("127.0.0.1:0", 1), Ok(Survey::NoDepot)));
        std::fs::write(dir.join("stray"), b"x").unwrap();
        assert!(matches!(empty.bind_share("127.0.0.1:0", 1), Err(DepotError::NotADepot { .. })));
    }

    #[test]
    fn relay_client_against_server_on_loopback() {
        let (_root, depot) = scratch_depot("relay-client");
        let object = depot.put_bytes(b"shared object").unwrap();
        let (addr, server) = start(&depot, 3);
        let mirror = HttpMirror::parse(&format!("http://{addr}/")).unwrap();
        match mirror.get(&crate::relay::routes::object_route("bare", &object), 1 << 20).unwrap() {
            Fetched::Body(body) => assert_eq!(body, b"shared object"),
            Fetched::NotFound => panic!("expected a body"),
        }
        let missing = hash_of_bytes(b"absent");
        assert!(matches!(mirror.get(&crate::relay::routes::object_route("bare", &missing), 1 << 20), Ok(Fetched::NotFound)));
        assert!(mirror.get(&crate::relay::routes::object_route("bare", &object), 4).is_err(), "size cap");
        server.join().unwrap().unwrap();
    }
}
