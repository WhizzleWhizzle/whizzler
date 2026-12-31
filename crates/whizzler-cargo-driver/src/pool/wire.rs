//! The whizzlerd wire (§3.3.3, §3.3.4): one JSON request line, then framed output.
//!
//! The request and reply field names are a wire contract with whizzlerd and are
//! never renamed.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::seams::DiagSink;

/// Frames larger than this are refused (§3.3.4).
pub const FRAME_LIMIT_BYTES: u32 = 64 << 20;

const TAG_STDERR: u8 = b'E';
const TAG_STDOUT: u8 = b'O';
const TAG_REPLY: u8 = b'R';

/// One compile request, as sent to a worker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrewOrder {
    pub cwd: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub delta_rlib: Option<PathBuf>,
    pub delta_only: bool,
    pub hotpatch_base: Option<PathBuf>,
    pub hotpatch_out: Option<PathBuf>,
    pub live_patch: bool,
    pub changed_files: Vec<PathBuf>,
    pub prune_untouched: bool,
    pub strip_incremental: Option<bool>,
    pub prewarm: bool,
    pub targeted_check: bool,
    pub ram_cache_mb: Option<usize>,
}

impl CrewOrder {
    /// The request line (newline included). Always framed.
    pub fn render_line(&self) -> String {
        let mut obj = serde_json::Map::new();
        obj.insert("cwd".into(), lossy(&self.cwd).into());
        obj.insert("args".into(), serde_json::Value::from(self.args.clone()));
        let env: Vec<serde_json::Value> =
            self.env.iter().map(|(k, v)| serde_json::Value::from(vec![k.clone(), v.clone()])).collect();
        obj.insert("env".into(), serde_json::Value::Array(env));
        if let Some(rlib) = &self.delta_rlib {
            obj.insert("delta_rlib".into(), lossy(rlib).into());
        }
        if self.delta_only {
            obj.insert("delta_only".into(), true.into());
        }
        if let Some(base) = &self.hotpatch_base {
            obj.insert("hotpatch_base".into(), lossy(base).into());
        }
        if let Some(out) = &self.hotpatch_out {
            obj.insert("hotpatch_out".into(), lossy(out).into());
        }
        if self.live_patch {
            obj.insert("live_patch".into(), true.into());
        }
        if !self.changed_files.is_empty() {
            let files: Vec<String> = self.changed_files.iter().map(|p| lossy(p)).collect();
            obj.insert("changed_files".into(), files.into());
        }
        if self.prune_untouched {
            obj.insert("prune_untouched".into(), true.into());
        }
        if let Some(strip) = self.strip_incremental {
            obj.insert("strip_incremental".into(), strip.into());
        }
        if self.prewarm {
            obj.insert("prewarm".into(), true.into());
        }
        if self.targeted_check {
            obj.insert("targeted_check".into(), true.into());
        }
        if let Some(mb) = self.ram_cache_mb {
            obj.insert("ram_cache_mb".into(), (mb as u64).into());
        }
        obj.insert("framed".into(), true.into());
        let mut line = serde_json::Value::Object(obj).to_string();
        line.push('\n');
        line
    }
}

fn lossy(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// The final reply of a compile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrewReply {
    pub ok: bool,
    pub exit_code: i32,
    pub compile_ms: f64,
    pub delta_hit: bool,
}

/// Parses a reply line; `None` when it is not the reply JSON.
pub fn parse_reply(bytes: &[u8]) -> Option<CrewReply> {
    parse_reply_with_fallback(bytes).map(|(r, _)| r)
}

/// Parses a reply line together with any human-readable `delta_fallback` or `error` detail.
pub fn parse_reply_with_fallback(bytes: &[u8]) -> Option<(CrewReply, Option<String>)> {
    let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let obj = v.as_object()?;
    let exit_code = i32::try_from(obj.get("exit_code")?.as_i64()?).ok()?;
    let reply = CrewReply {
        ok: obj.get("ok").and_then(serde_json::Value::as_bool).unwrap_or(false),
        exit_code,
        compile_ms: obj.get("compile_ms").and_then(serde_json::Value::as_f64).unwrap_or(0.0),
        delta_hit: obj.get("delta_hit").and_then(serde_json::Value::as_bool).unwrap_or(false),
    };
    let detail = obj
        .get("fallback_reason")
        .and_then(|s| s.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            obj.get("delta_fallback")
                .and_then(|fb| fb.as_object())
                .map(|fb| {
                    let kind = fb.get("kind").and_then(|s| s.as_str()).unwrap_or("Fallback");
                    let msg = fb.get("detail").and_then(|s| s.as_str()).unwrap_or("");
                    if msg.is_empty() { kind.to_owned() } else { format!("{kind}: {msg}") }
                })
        })
        .or_else(|| obj.get("error").and_then(|s| s.as_str()).map(str::to_owned));
    Some((reply, detail))
}

/// How reading a framed response ended.
#[derive(Debug, PartialEq)]
pub enum FrameVerdict {
    /// The `R` frame arrived; `streamed` says whether output reached the sink before it.
    Replied { reply: CrewReply, streamed: bool },
    /// The stream broke (EOF, bad header, unknown tag, oversized frame or bad JSON);
    /// `streamed` says whether any output already reached the sink, `closed` whether the
    /// worker closed the connection (rather than sending something unreadable).
    Broken { streamed: bool, closed: bool, why: String },
}

/// Reads frames until the reply, forwarding complete stderr lines and stdout bytes.
///
/// A partial stderr line is forwarded only when the reply arrives: from a broken stream
/// it is dropped, because the unit is compiled again and that run prints the whole line.
pub fn pump_frames(stream: &mut dyn Read, sink: &mut dyn DiagSink) -> FrameVerdict {
    pump_frames_with_detail(stream, sink).0
}

/// Same as [`pump_frames`], also returning any `delta_fallback` or `error` detail from the `R` frame.
pub fn pump_frames_with_detail(stream: &mut dyn Read, sink: &mut dyn DiagSink) -> (FrameVerdict, Option<String>) {
    let mut streamed = false;
    let mut pending_line: Vec<u8> = Vec::new();
    loop {
        let mut header = [0u8; 5];
        if let Err(e) = stream.read_exact(&mut header) {
            return (FrameVerdict::Broken { streamed, closed: true, why: format!("the worker closed the connection ({e})") }, None);
        }
        let tag = header[0];
        let len = u32::from_be_bytes([header[1], header[2], header[3], header[4]]);
        if len > FRAME_LIMIT_BYTES {
            return (FrameVerdict::Broken { streamed, closed: false, why: format!("a frame of {len} bytes is over the limit") }, None);
        }
        if !matches!(tag, TAG_STDERR | TAG_STDOUT | TAG_REPLY) {
            return (FrameVerdict::Broken { streamed, closed: false, why: format!("unknown frame tag {tag:#04x}") }, None);
        }
        let mut payload = vec![0u8; len as usize];
        if let Err(e) = stream.read_exact(&mut payload) {
            return (FrameVerdict::Broken { streamed, closed: true, why: format!("a frame was cut short ({e})") }, None);
        }
        match tag {
            TAG_STDERR => {
                pending_line.extend_from_slice(&payload);
                while let Some(end) = memchr::memchr(b'\n', &pending_line) {
                    let rest = pending_line.split_off(end + 1);
                    sink.stderr_line(&pending_line);
                    streamed = true;
                    pending_line = rest;
                }
            }
            TAG_STDOUT => {
                if !payload.is_empty() {
                    sink.stdout_bytes(&payload);
                    streamed = true;
                }
            }
            _ => {
                let Some((reply, detail)) = parse_reply_with_fallback(&payload) else {
                    return (FrameVerdict::Broken { streamed, closed: false, why: "the reply is not valid JSON".to_string() }, None);
                };
                if !pending_line.is_empty() {
                    sink.stderr_line(&pending_line);
                    streamed = true;
                }
                return (FrameVerdict::Replied { reply, streamed }, detail);
            }
        }
    }
}

/// A connection to one worker.
pub enum CrewLine {
    #[cfg(unix)]
    Local(std::os::unix::net::UnixStream),
    Tcp(std::net::TcpStream),
}

impl CrewLine {
    /// Connects to the rendezvous file: a Unix socket (authenticating via `<sock>.token` when
    /// present), or a Windows endpoint file (`127.0.0.1:<port> <token>`, sending `AUTH <token>`
    /// and awaiting `READY\n` per the v2 daemon wire protocol).
    pub fn reach(rendezvous: &Path, timeout: Duration) -> std::io::Result<CrewLine> {
        if let Some((addr, token)) = std::fs::read(rendezvous).ok().and_then(|b| endpoint_of(&b)) {
            let stream = std::net::TcpStream::connect_timeout(&addr, timeout)?;
            let _ = stream.set_nodelay(true);
            let mut line = CrewLine::Tcp(stream);
            line.wait_cap(Some(timeout));
            line.send_bytes(format!("AUTH {token}\n").as_bytes())?;
            let ack = line.take_reply();
            if ack.as_deref().map(str::trim) != Some("READY") {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("worker auth failed: {}", ack.unwrap_or_else(|| "no reply".into())),
                ));
            }
            line.wait_cap(None);
            return Ok(line);
        }
        #[cfg(unix)]
        {
            let stream = std::os::unix::net::UnixStream::connect(rendezvous)?;
            let mut line = CrewLine::Local(stream);
            let mut token_os = rendezvous.as_os_str().to_os_string();
            token_os.push(".token");
            if let Ok(raw) = std::fs::read_to_string(PathBuf::from(token_os)) {
                let token = raw.trim();
                if !token.is_empty() {
                    line.wait_cap(Some(timeout));
                    line.send_bytes(format!("AUTH {token}\n").as_bytes())?;
                    let ack = line.take_reply();
                    if ack.as_deref().map(str::trim) != Some("READY") {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("worker auth failed: {}", ack.unwrap_or_else(|| "no reply".into())),
                        ));
                    }
                    line.wait_cap(None);
                }
            }
            Ok(line)
        }
        #[cfg(not(unix))]
        {
            let _ = timeout;
            Err(std::io::Error::new(std::io::ErrorKind::NotFound, "no endpoint file"))
        }
    }

    pub fn wait_cap(&self, timeout: Option<Duration>) {
        match self {
            #[cfg(unix)]
            CrewLine::Local(s) => {
                let _ = s.set_read_timeout(timeout);
            }
            CrewLine::Tcp(s) => {
                let _ = s.set_read_timeout(timeout);
            }
        }
    }

    /// Writes all of `bytes` and flushes them onto the wire.
    pub fn send_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.write_all(bytes)?;
        self.flush()
    }

    /// Reads one reply line (control messages), bounded by the read timeout.
    /// Control replies (`READY\n`, `OK\n`) are strictly half-duplex (the worker sends
    /// nothing more until the client writes the next command), so reading into a stack
    /// buffer completes in a single `read(2)` syscall instead of one syscall per byte.
    pub fn take_reply(&mut self) -> Option<String> {
        read_reply_line(self)
    }

    /// Waits until the worker closes the connection (after `SHUTDOWN`).
    pub fn await_close(&mut self) {
        let mut buf = [0u8; 256];
        while let Ok(n) = self.read(&mut buf) {
            if n == 0 {
                break;
            }
        }
    }
}

/// Reads a single `\n`-terminated control reply line using a buffered `read()` call.
fn read_reply_line(reader: &mut dyn Read) -> Option<String> {
    const LIMIT: usize = 64 * 1024;
    let mut out = Vec::with_capacity(64);
    let mut buf = [0u8; 256];
    while out.len() < LIMIT {
        let room = (LIMIT - out.len()).min(buf.len());
        match reader.read(&mut buf[..room]) {
            Ok(0) | Err(_) => return None,
            Ok(n) => {
                let chunk = &buf[..n];
                if let Some(nl) = memchr::memchr(b'\n', chunk) {
                    out.extend_from_slice(&chunk[..nl]);
                    return String::from_utf8(out).ok();
                }
                out.extend_from_slice(chunk);
            }
        }
    }
    None
}

impl Read for CrewLine {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            #[cfg(unix)]
            CrewLine::Local(s) => s.read(buf),
            CrewLine::Tcp(s) => s.read(buf),
        }
    }
}

impl Write for CrewLine {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            #[cfg(unix)]
            CrewLine::Local(s) => s.write(buf),
            CrewLine::Tcp(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            #[cfg(unix)]
            CrewLine::Local(s) => s.flush(),
            CrewLine::Tcp(s) => s.flush(),
        }
    }
}

/// The address and token of a Windows endpoint file; loopback only.
/// Accepts both `127.0.0.1:<port> <token>` and bare `<port> <token>` (`whizzlerd-v2`).
pub fn endpoint_of(bytes: &[u8]) -> Option<(std::net::SocketAddr, String)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Caught {
        lines: Vec<Vec<u8>>,
        out: Vec<u8>,
    }

    impl DiagSink for Caught {
        fn stderr_line(&mut self, line: &[u8]) {
            self.lines.push(line.to_vec());
        }
        fn stdout_bytes(&mut self, bytes: &[u8]) {
            self.out.extend_from_slice(bytes);
        }
    }

    fn frame(tag: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![tag];
        v.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn wire_request_carries_every_contract_field() {
        let order = CrewOrder {
            cwd: "/w".into(),
            args: ["--crate-name", "a"].map(String::from).to_vec(),
            env: [("K", "V")].map(|(k, v)| (k.to_owned(), v.to_owned())).to_vec(),
            delta_rlib: Some("/t/debug/deps/liba-1.rlib".into()),
            delta_only: true,
            changed_files: ["/w/src/a.rs"].map(PathBuf::from).to_vec(),
            prune_untouched: true,
            strip_incremental: Some(false),
            ram_cache_mb: Some(128),
            ..CrewOrder::default() // not a prewarm
        };
        let line = order.render_line();
        assert!(line.ends_with('\n'));
        let v: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(v["cwd"], "/w");
        assert_eq!(v["args"], serde_json::json!(["--crate-name", "a"]));
        assert_eq!(v["env"], serde_json::json!([["K", "V"]]));
        assert_eq!(v["delta_rlib"], "/t/debug/deps/liba-1.rlib");
        assert_eq!(v["delta_only"], true);
        assert_eq!(v["changed_files"], serde_json::json!(["/w/src/a.rs"]));
        assert_eq!(v["prune_untouched"], true);
        assert_eq!(v["strip_incremental"], false);
        assert_eq!(v["ram_cache_mb"], 128);
        assert_eq!(v["framed"], true);
        assert!(v.get("prewarm").is_none());
        assert!(v.get("targeted_check").is_none());
        let targeted = CrewOrder {
            args: vec!["x".into()],
            targeted_check: true,
            ..CrewOrder::default()
        }
        .render_line();
        let tv: serde_json::Value = serde_json::from_str(targeted.trim()).unwrap();
        assert_eq!(tv["targeted_check"], true);
        let plain = CrewOrder { args: vec!["x".into()], ..CrewOrder::default() }.render_line();
        let v: serde_json::Value = serde_json::from_str(plain.trim()).unwrap();
        assert!(v.get("delta_only").is_none());
        assert!(v.get("delta_rlib").is_none() && v.get("changed_files").is_none() && v.get("strip_incremental").is_none() && v.get("ram_cache_mb").is_none() && v.get("targeted_check").is_none());
        let (fb_reply, fb_detail) = parse_reply_with_fallback(
            br#"{"ok":true,"exit_code":0,"compile_ms":3,"delta_hit":false,"fallback_reason":"targeted_check: deny lint"}"#,
        )
        .unwrap();
        assert!(fb_reply.ok && !fb_reply.delta_hit);
        assert_eq!(fb_detail.as_deref(), Some("targeted_check: deny lint"));
    }

    #[test]
    fn wire_frames_stream_lines_and_end_at_the_reply() {
        let mut bytes = frame(b'E', b"warn");
        bytes.extend(frame(b'E', b"ing: x\nsecond\n"));
        bytes.extend(frame(b'O', b"{\"a\":1}\n"));
        bytes.extend(frame(b'R', b"{\"ok\":true,\"exit_code\":0,\"compile_ms\":1.5,\"delta_hit\":true}\n"));
        bytes.extend(frame(b'E', b"never read"));
        let mut sink = Caught::default();
        let verdict = pump_frames(&mut bytes.as_slice(), &mut sink);
        assert_eq!(
            verdict,
            FrameVerdict::Replied { reply: CrewReply { ok: true, exit_code: 0, compile_ms: 1.5, delta_hit: true }, streamed: true }
        );
        assert_eq!(sink.lines, vec![b"warning: x\n".to_vec(), b"second\n".to_vec()]);
        assert_eq!(sink.out, b"{\"a\":1}\n");
    }

    #[test]
    fn wire_broken_streams_say_whether_output_was_forwarded() {
        let mut sink = Caught::default();
        assert!(matches!(pump_frames(&mut [].as_slice(), &mut sink), FrameVerdict::Broken { streamed: false, .. }));
        let unknown = frame(b'X', b"?");
        assert!(matches!(pump_frames(&mut unknown.as_slice(), &mut sink), FrameVerdict::Broken { streamed: false, .. }));
        let mut big = vec![b'E'];
        big.extend_from_slice(&(FRAME_LIMIT_BYTES + 1).to_be_bytes());
        assert!(matches!(pump_frames(&mut big.as_slice(), &mut sink), FrameVerdict::Broken { streamed: false, .. }));
        let mut after = frame(b'E', b"whole line\npartial line");
        after.extend_from_slice(&[b'E', 9, 0]);
        let mut sink = Caught::default();
        assert!(matches!(pump_frames(&mut after.as_slice(), &mut sink), FrameVerdict::Broken { streamed: true, .. }));
        assert_eq!(sink.lines, vec![b"whole line\n".to_vec()], "a partial line from a broken stream never reaches Cargo");
        let only_partial = frame(b'E', b"{\"$message_type\":\"arti");
        let mut sink = Caught::default();
        assert!(matches!(pump_frames(&mut only_partial.as_slice(), &mut sink), FrameVerdict::Broken { streamed: false, .. }));
        assert!(sink.lines.is_empty());
        let mut tail = frame(b'E', b"no newline");
        tail.extend(frame(b'R', b"{\"ok\":true,\"exit_code\":0}"));
        let mut sink = Caught::default();
        assert!(matches!(pump_frames(&mut tail.as_slice(), &mut sink), FrameVerdict::Replied { streamed: true, .. }));
        assert_eq!(sink.lines, vec![b"no newline".to_vec()], "with a reply the last partial line is forwarded");
        let bad = frame(b'R', b"not json");
        assert!(matches!(pump_frames(&mut bad.as_slice(), &mut Caught::default()), FrameVerdict::Broken { streamed: false, .. }));
    }

    #[test]
    fn wire_reply_parses_parse_errors_too() {
        let r = parse_reply(b"{\"ok\":false,\"exit_code\":2,\"error\":\"x\"}").unwrap();
        assert_eq!((r.ok, r.exit_code, r.delta_hit), (false, 2, false));
        assert!(parse_reply(b"{\"ok\":true}").is_none());
        assert!(endpoint_of(b"127.0.0.1:4000 abc\n").is_some());
        assert_eq!(
            endpoint_of(b"4000 abc\n"),
            Some((std::net::SocketAddr::from(([127, 0, 0, 1], 4000)), "abc".to_string()))
        );
        assert!(endpoint_of(b"0 abc\n").is_none(), "port 0 rejected");
        assert!(endpoint_of(b"10.0.0.1:4000 abc").is_none(), "loopback only");
    }

    #[test]
    fn wire_buffered_reply_reads_single_syscall_and_chunked_lines() {
        struct CountingReader<'a> {
            chunks: &'a [&'a [u8]],
            idx: usize,
            reads: usize,
        }
        impl Read for CountingReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                let Some(chunk) = self.chunks.get(self.idx) else {
                    return Ok(0);
                };
                self.idx += 1;
                let n = chunk.len().min(buf.len());
                buf[..n].copy_from_slice(&chunk[..n]);
                Ok(n)
            }
        }
        let mut one = CountingReader { chunks: &[b"READY\n"], idx: 0, reads: 0 };
        assert_eq!(read_reply_line(&mut one).as_deref(), Some("READY"));
        assert_eq!(one.reads, 1, "READY\\n must finish in a single read()");

        let mut split = CountingReader { chunks: &[b"REA", b"DY\n"], idx: 0, reads: 0 };
        assert_eq!(read_reply_line(&mut split).as_deref(), Some("READY"));
        assert_eq!(split.reads, 2);

        let mut eof = CountingReader { chunks: &[b"READY"], idx: 0, reads: 0 };
        assert_eq!(read_reply_line(&mut eof), None);
    }
}
