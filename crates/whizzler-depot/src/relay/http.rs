//! Minimal HTTP/1.1 client (standard library only) for `http://` mirrors (§11.11.3).
//! Only the numeric status decides: 200 → body, 404 → not found, anything else → error.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use super::Fetched;

const CONNECT_TIMEOUT_MS: u64 = 2_000;
const IO_TIMEOUT_MS: u64 = 15_000;
/// A response head larger than this is malformed.
pub(crate) const HEAD_LIMIT_BYTES: usize = 16 * 1024;
const USER_AGENT: &str = "whizzler-depot";

/// GET `path` from `host:port`; `cap` bounds the body while it is read.
pub(crate) fn fetch(host: &str, port: u16, path: &str, cap: u64) -> Result<Fetched, String> {
    let addrs = (host, port).to_socket_addrs().map_err(|e| format!("cannot resolve {host}: {e}"))?;
    let mut last_error = format!("no address for {host}");
    let mut stream = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_millis(CONNECT_TIMEOUT_MS)) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_error = format!("cannot connect to {addr}: {e}"),
        }
    }
    let mut stream = stream.ok_or(last_error)?;
    let timeout = Some(Duration::from_millis(IO_TIMEOUT_MS));
    stream.set_read_timeout(timeout).map_err(|e| e.to_string())?;
    stream.set_write_timeout(timeout).map_err(|e| e.to_string())?;
    let host_header = if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") };
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: {USER_AGENT}\r\nAccept: */*\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).map_err(|e| format!("cannot send the request: {e}"))?;
    read_response(BufReader::new(stream), cap)
}

/// Parses one response from `reader`.
pub(crate) fn read_response(mut reader: impl BufRead, cap: u64) -> Result<Fetched, String> {
    let mut head_bytes = 0usize;
    let status_line = take_header_line(&mut reader, &mut head_bytes)?;
    let status = parse_status(&status_line).ok_or_else(|| format!("unparsable status line {status_line:?}"))?;
    let mut length: Option<u64> = None;
    let mut chunked = false;
    loop {
        let line = take_header_line(&mut reader, &mut head_bytes)?;
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            length = Some(value.parse().map_err(|_| format!("bad content-length {value:?}"))?);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.split(',').any(|v| v.trim().eq_ignore_ascii_case("chunked"));
        }
    }
    match status {
        200 => {}
        404 => return Ok(Fetched::NotFound),
        other => return Err(format!("HTTP status {other}")),
    }
    let body = if chunked {
        read_chunked(&mut reader, cap)?
    } else if let Some(length) = length {
        if length > cap {
            return Err(format!("body of {length} bytes is over the {cap}-byte limit"));
        }
        let mut body = Vec::with_capacity(length as usize);
        reader.by_ref().take(length).read_to_end(&mut body).map_err(|e| e.to_string())?;
        if body.len() as u64 != length {
            return Err("body shorter than its content-length".to_string());
        }
        body
    } else {
        let mut body = Vec::new();
        reader.by_ref().take(cap + 1).read_to_end(&mut body).map_err(|e| e.to_string())?;
        if body.len() as u64 > cap {
            return Err(format!("body is over the {cap}-byte limit"));
        }
        body
    };
    Ok(Fetched::Body(body))
}

fn parse_status(line: &str) -> Option<u16> {
    let mut parts = line.split(' ');
    let version = parts.next()?;
    if !version.starts_with("HTTP/1.") {
        return None;
    }
    let code = parts.next()?;
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    code.parse().ok()
}

/// One CRLF (or LF) terminated head line, counted against the head limit.
fn take_header_line(reader: &mut impl BufRead, used: &mut usize) -> Result<String, String> {
    let mut raw = Vec::new();
    let limit = (HEAD_LIMIT_BYTES - (*used).min(HEAD_LIMIT_BYTES)) as u64 + 1;
    reader.by_ref().take(limit).read_until(b'\n', &mut raw).map_err(|e| e.to_string())?;
    *used += raw.len();
    if *used > HEAD_LIMIT_BYTES {
        return Err("response head is too large".to_string());
    }
    if raw.last() != Some(&b'\n') {
        return Err("connection closed inside the response head".to_string());
    }
    raw.pop();
    if raw.last() == Some(&b'\r') {
        raw.pop();
    }
    String::from_utf8(raw).map_err(|_| "response head is not UTF-8".to_string())
}

fn read_chunked(reader: &mut impl BufRead, cap: u64) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let mut used = 0usize;
        let size_line = take_header_line(reader, &mut used)?;
        let size_text = size_line.split(';').next().unwrap_or("").trim();
        let size = u64::from_str_radix(size_text, 16).map_err(|_| format!("bad chunk size {size_text:?}"))?;
        if size == 0 {
            // Trailers until the empty line.
            loop {
                let mut used = 0usize;
                if take_header_line(reader, &mut used)?.is_empty() {
                    return Ok(body);
                }
            }
        }
        if body.len() as u64 + size > cap {
            return Err(format!("body is over the {cap}-byte limit"));
        }
        let before = body.len();
        reader.by_ref().take(size).read_to_end(&mut body).map_err(|e| e.to_string())?;
        if (body.len() - before) as u64 != size {
            return Err("chunk shorter than declared".to_string());
        }
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| e.to_string())?;
        if &crlf != b"\r\n" {
            return Err("chunk not followed by CRLF".to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &[u8], cap: u64) -> Result<Fetched, String> {
        read_response(std::io::Cursor::new(raw.to_vec()), cap)
    }

    fn body(f: Result<Fetched, String>) -> Vec<u8> {
        match f {
            Ok(Fetched::Body(b)) => b,
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn http_client_reads_length_chunked_and_close_bodies() {
        assert_eq!(body(parse(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", 100)), b"hello");
        assert_eq!(
            body(parse(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhel\r\n2;x=y\r\nlo\r\n0\r\nT: v\r\n\r\n", 100)),
            b"hello"
        );
        assert_eq!(body(parse(b"HTTP/1.0 200 OK\n\nuntil close", 100)), b"until close");
    }

    #[test]
    fn http_client_status_rule_and_caps() {
        assert!(matches!(parse(b"HTTP/1.1 404 Not Found\r\nContent-Length: 10\r\n\r\nnot found\n", 100), Ok(Fetched::NotFound)));
        for status in [&b"HTTP/1.1 500 Oops\r\n\r\n"[..], b"HTTP/1.1 405 X\r\n\r\n", b"HTTP/1.1 400 X\r\n\r\n", b"garbage\r\n\r\n", b"HTTP/1.1 2000 X\r\n\r\n"] {
            assert!(parse(status, 100).is_err(), "{}", String::from_utf8_lossy(status));
        }
        assert!(parse(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", 4).is_err());
        assert!(parse(b"HTTP/1.1 200 OK\r\n\r\nhello", 4).is_err());
        assert!(parse(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n", 4).is_err());
        assert!(parse(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort", 100).is_err());
        let mut huge = b"HTTP/1.1 200 OK\r\nX: ".to_vec();
        huge.extend(vec![b'a'; HEAD_LIMIT_BYTES]);
        huge.extend(b"\r\n\r\n");
        assert!(parse(&huge, 100).is_err());
    }
}
