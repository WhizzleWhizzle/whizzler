//! In-process IPC patch agent for compiler-assisted hot reload.
//!
//! Activated exclusively when `WHIZZLER_PATCH_SOCK` is present in the child process
//! environment (zero overhead otherwise). Connects to the supervisor's Unix domain
//! socket, advertises its PID and discovered dispatch-slot count, receives verified
//! in-memory Mach-O/ELF patch objects framed with `WZP1` or `WZP2`, applies them via
//! [`LiveLoader`], and replies `OK` or `REJECT`.

#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Once};

use super::symbols::BaseSymbolResolver;
use super::{LiveLoader, LiveSlotRegistry};
use crate::live_verify::validate_boundary_names;
#[cfg(unix)]
use crate::live_verify::MAX_PATCH_BOUNDARIES;

/// Environment variable specifying the supervisor's Unix domain patch socket path.
pub const PATCH_SOCK_ENV: &str = "WHIZZLER_PATCH_SOCK";

/// 4-byte framing magic for supervisor -> agent live-patch packets.
pub const PATCH_PACKET_MAGIC: [u8; 4] = *b"WZP1";
/// Widened patches carry an explicit allowlist between the header and the object.
pub const BOUNDARY_PACKET_MAGIC: [u8; 4] = *b"WZP2";

/// Maximum accepted live-patch object size (32 MiB).
pub const MAX_PATCH_OBJ_BYTES: usize = 32 * 1024 * 1024;

/// Idempotently starts the background live-patch agent if `WHIZZLER_PATCH_SOCK` is set.
///
/// Safe to call from a dynamic-library initializer (`__mod_init_func` / `.init_array`):
/// returns immediately when the env var is unset, and offloads all symbol scanning and
/// socket I/O onto a dedicated daemon thread so process startup never blocks.
pub fn start_from_env() {
    let Some(sock) = std::env::var_os(PATCH_SOCK_ENV) else {
        return;
    };
    if sock.is_empty() {
        return;
    }
    static STARTED: Once = Once::new();
    let sock_path = PathBuf::from(sock);
    STARTED.call_once(move || {
        let _ = std::thread::Builder::new()
            .name("wz-live-agent".to_owned())
            .spawn(move || {
                let registry = LiveSlotRegistry::discover_from_current_process();
                connect_agent(&sock_path, registry.slot_count(), move || {
                    let resolver = BaseSymbolResolver::from_current_process().ok()?;
                    Some(Arc::new(LiveLoader::new(registry, resolver)))
                });
            });
    });
}

/// Runs the patch-agent client loop against `sock_path` using a pre-constructed
/// [`LiveLoader`] (used directly by unit and integration tests).
pub fn serve_socket_client(sock_path: &std::path::Path, loader: Arc<LiveLoader>) {
    connect_agent(sock_path, loader.slot_count(), move || Some(loader));
}

fn connect_agent(
    sock_path: &std::path::Path,
    slots: usize,
    make_loader: impl FnOnce() -> Option<Arc<LiveLoader>>,
) {
    #[cfg(unix)]
    {
        let Ok(mut stream) = UnixStream::connect(sock_path) else {
            return;
        };
        let pid = std::process::id();
        let hello = format!("HELLO {pid} {slots}\n");
        if stream.write_all(hello.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        // HELLO advertises only the registry. Let the driver compile while
        // we index the executable. No packet is consumed before resolution
        // is available, and publication still requires a separate OK.
        // If indexing failed, close the channel. Falling back to an empty
        // index would let dlsym bypass ambiguity checks in the running image.
        let Some(loader) = make_loader() else { return };
        let mut header = [0u8; 16];
        loop {
            if stream.read_exact(&mut header).is_err() {
                break;
            }
            let widened = header[..4] == BOUNDARY_PACKET_MAGIC;
            if !widened && header[..4] != PATCH_PACKET_MAGIC {
                let _ = write_reply(&mut stream, "REJECT bad packet magic");
                break;
            }
            let expected_gen = u64::from_be_bytes(header[4..12].try_into().unwrap());
            let obj_len = u32::from_be_bytes(header[12..16].try_into().unwrap()) as usize;
            if obj_len == 0 || obj_len > MAX_PATCH_OBJ_BYTES {
                let _ = write_reply(
                    &mut stream,
                    &format!("REJECT patch payload size {obj_len} out of bounds"),
                );
                break;
            }
            let boundaries = if widened {
                match read_boundaries(&mut stream) {
                    Ok(names) => Some(names),
                    Err(why) => {
                        // A malformed variable-length header loses framing. Never
                        // retry it as WZP1 or parse its payload as another request.
                        let _ = write_reply(&mut stream, &format!("REJECT {}", sanitize_line(&why)));
                        break;
                    }
                }
            } else {
                None
            };
            let mut obj_bytes = vec![0u8; obj_len];
            if stream.read_exact(&mut obj_bytes).is_err() {
                break;
            }

            let result = match boundaries {
                Some(names) => loader.apply_boundary_object(&obj_bytes, expected_gen, &names),
                None => loader.apply_object(&obj_bytes, Some(expected_gen)),
            };
            let reply = match result {
                Ok(applied) => format!(
                    "OK {} {} {} {}",
                    applied.generation,
                    applied.patched_symbols.len(),
                    applied.unwind_fdes,
                    applied.patched_symbols.join(",")
                ),
                Err(why) => format!("REJECT {}", sanitize_line(&why)),
            };
            if write_reply(&mut stream, &reply).is_err() {
                break;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (sock_path, slots, make_loader);
    }
}

/// Encodes one framed `WZP1` live-patch request packet for sending from supervisor to agent.
pub fn encode_patch_packet(expected_generation: u64, obj_bytes: &[u8]) -> Result<Vec<u8>, String> {
    encode_packet(PATCH_PACKET_MAGIC, expected_generation, obj_bytes, &[])
}

/// WZP2 uses the same big-endian generation and object length as WZP1.
/// A u8 count precedes the list of u16-length-prefixed UTF-8 compiler symbols.
/// The object length excludes this list.
pub fn encode_boundary_patch_packet(
    expected_generation: u64,
    obj_bytes: &[u8],
    boundaries: &[String],
) -> Result<Vec<u8>, String> {
    validate_boundary_names(boundaries)?;
    encode_packet(BOUNDARY_PACKET_MAGIC, expected_generation, obj_bytes, boundaries)
}

fn encode_packet(
    magic: [u8; 4],
    expected_generation: u64,
    obj_bytes: &[u8],
    boundaries: &[String],
) -> Result<Vec<u8>, String> {
    let len = u32::try_from(obj_bytes.len())
        .ok()
        .filter(|&n| (n as usize) <= MAX_PATCH_OBJ_BYTES && n > 0)
        .ok_or_else(|| format!("patch object length {} out of bounds", obj_bytes.len()))?;
    let extra = if boundaries.is_empty() {
        0
    } else {
        1 + boundaries.iter().map(|s| 2 + s.len()).sum::<usize>()
    };
    let mut pkt = Vec::with_capacity(16 + extra + obj_bytes.len());
    pkt.extend_from_slice(&magic);
    pkt.extend_from_slice(&expected_generation.to_be_bytes());
    pkt.extend_from_slice(&len.to_be_bytes());
    if magic == BOUNDARY_PACKET_MAGIC {
        pkt.push(boundaries.len() as u8);
        for name in boundaries {
            pkt.extend_from_slice(&(name.len() as u16).to_be_bytes());
            pkt.extend_from_slice(name.as_bytes());
        }
    }
    pkt.extend_from_slice(obj_bytes);
    Ok(pkt)
}

#[cfg(unix)]
fn read_boundaries(reader: &mut impl Read) -> Result<Vec<String>, String> {
    let mut count = [0];
    reader.read_exact(&mut count).map_err(|e| e.to_string())?;
    let n = usize::from(count[0]);
    if !(1..=MAX_PATCH_BOUNDARIES).contains(&n) {
        return Err(format!("invalid WZP2 boundary count {n}"));
    }
    let mut names = Vec::with_capacity(n);
    for _ in 0..n {
        let mut len = [0; 2];
        reader.read_exact(&mut len).map_err(|e| e.to_string())?;
        let mut bytes = vec![0; usize::from(u16::from_be_bytes(len))];
        reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        names.push(String::from_utf8(bytes).map_err(|e| e.to_string())?);
    }
    validate_boundary_names(&names)?;
    Ok(names)
}

#[cfg(all(unix, test))]
#[test]
fn hello_is_available_before_symbol_indexing() {
    use std::os::unix::net::UnixListener;
    let pid = std::process::id();
    let path = PathBuf::from(format!("/tmp/wz-agent-{pid}-hello.sock"));
    let listener = UnixListener::bind(&path).unwrap();
    let mut indexed = false;
    connect_agent(&path, 3, || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_nonblocking(true).unwrap();
        let expected = format!("HELLO {pid} 3\n");
        let mut bytes = vec![0; expected.len()];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes, expected.as_bytes());
        indexed = true;
        Some(Arc::new(LiveLoader::new(LiveSlotRegistry::new(), BaseSymbolResolver::empty())))
    });
    std::fs::remove_file(path).unwrap();
    assert!(indexed);
}

#[cfg(all(unix, test))]
#[test]
fn failed_symbol_indexing_closes_the_patch_channel() {
    use std::os::unix::net::UnixListener;
    let pid = std::process::id();
    let path = PathBuf::from(format!("/tmp/wz-agent-{pid}-index-fail.sock"));
    let listener = UnixListener::bind(&path).unwrap();
    connect_agent(&path, 3, || None);
    let (mut peer, _) = listener.accept().unwrap();
    let mut reply = String::new();
    peer.read_to_string(&mut reply).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(reply, format!("HELLO {pid} 3\n"));
}

#[cfg(all(unix, test))]
#[test]
fn wzp2_framing_is_bounded_and_preserves_symbol_spelling() {
    let names = ["_foo".to_owned(), "bar".to_owned()];
    let packet = encode_boundary_patch_packet(9, b"obj", &names).unwrap();
    assert_eq!(&packet[..4], b"WZP2");
    assert_eq!(&packet[4..12], &9u64.to_be_bytes());
    assert_eq!(&packet[12..16], &3u32.to_be_bytes());
    let mut payload = &packet[16..];
    assert_eq!(read_boundaries(&mut payload).unwrap(), names);
    assert_eq!(payload, b"obj");
    for mut bad in [
        &[0u8][..],
        &[9],
        &[1, 0, 0],
        &[1, 0, 2, b'a'],
        &[1, 0, 1, 255],
        &[1, 0, 1, b','],
        &[2, 0, 1, b'a', 0, 1, b'a'],
    ] {
        assert!(read_boundaries(&mut bad).is_err());
    }
    assert!(encode_boundary_patch_packet(0, b"x", &[]).is_err());
    assert!(encode_boundary_patch_packet(0, b"x", &["x".repeat(65536)]).is_err());
}

#[cfg(unix)]
fn write_reply(stream: &mut UnixStream, line: &str) -> std::io::Result<()> {
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n")?;
    stream.flush()
}

#[cfg(unix)]
fn sanitize_line(raw: &str) -> String {
    raw.replace(['\r', '\n'], " ").trim().to_owned()
}
