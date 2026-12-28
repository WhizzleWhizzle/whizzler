//! In-process IPC patch agent for Phase 1 compiler-assisted hot reload.
//!
//! Activated exclusively when `WHIZZLER_PATCH_SOCK` is present in the child process
//! environment (zero overhead otherwise). Connects to the supervisor's Unix domain
//! socket, advertises its PID and discovered dispatch-slot count, receives verified
//! in-memory Mach-O/ELF patch objects framed with magic `WZP1`, applies them via
//! [`LiveLoader`], and replies `OK` or `REJECT`.

#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Once};

use super::symbols::BaseSymbolResolver;
use super::{LiveLoader, LiveSlotRegistry};

/// Environment variable specifying the supervisor's Unix domain patch socket path.
pub const PATCH_SOCK_ENV: &str = "WHIZZLER_PATCH_SOCK";

/// 4-byte framing magic for supervisor -> agent live-patch packets.
pub const PATCH_PACKET_MAGIC: [u8; 4] = *b"WZP1";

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
                let loader = match LiveLoader::for_current_process() {
                    Ok(l) => Arc::new(l),
                    Err(_) => Arc::new(LiveLoader::new(
                        LiveSlotRegistry::discover_from_current_process(),
                        BaseSymbolResolver::empty(),
                    )),
                };
                serve_socket_client(&sock_path, loader);
            });
    });
}

/// Runs the patch-agent client loop against `sock_path` using a pre-constructed
/// [`LiveLoader`] (used directly by unit and integration tests).
pub fn serve_socket_client(sock_path: &std::path::Path, loader: Arc<LiveLoader>) {
    #[cfg(unix)]
    {
        let Ok(mut stream) = UnixStream::connect(sock_path) else {
            return;
        };
        let pid = std::process::id();
        let slots = loader.slot_count();
        let hello = format!("HELLO {pid} {slots}\n");
        if stream.write_all(hello.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }

        let mut header = [0u8; 16];
        loop {
            if stream.read_exact(&mut header).is_err() {
                break;
            }
            if header[0..4] != PATCH_PACKET_MAGIC {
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
            let mut obj_bytes = vec![0u8; obj_len];
            if stream.read_exact(&mut obj_bytes).is_err() {
                break;
            }

            let reply = match loader.apply_object(&obj_bytes, Some(expected_gen)) {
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
        let _ = (sock_path, loader);
    }
}

/// Encodes one framed `WZP1` live-patch request packet for sending from supervisor to agent.
pub fn encode_patch_packet(expected_generation: u64, obj_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(obj_bytes.len())
        .ok()
        .filter(|&n| (n as usize) <= MAX_PATCH_OBJ_BYTES && n > 0)
        .ok_or_else(|| format!("patch object length {} out of bounds", obj_bytes.len()))?;
    let mut pkt = Vec::with_capacity(16 + obj_bytes.len());
    pkt.extend_from_slice(&PATCH_PACKET_MAGIC);
    pkt.extend_from_slice(&expected_generation.to_be_bytes());
    pkt.extend_from_slice(&len.to_be_bytes());
    pkt.extend_from_slice(obj_bytes);
    Ok(pkt)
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
