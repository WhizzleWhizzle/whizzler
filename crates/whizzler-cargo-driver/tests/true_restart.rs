//! End-to-end integration tests for Phase 0 True Restart (`whizzler live`):
//! - Background builds keep the running server alive on broken edits.
//! - Unmodified TCP servers cut over with zero dropped requests via `--proxy`.
//! - Cooperating servers preserve listeners via `--listen` (`LISTEN_FDS`) and
//!   state via `WZC1` versioned checkpoints, rolling back fail-closed on schema mismatch.

#![cfg(unix)]

use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn whizzler_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_whizzler"))
}

fn free_addr() -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap()
}

fn temp_project(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wz-tr-e2e-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(dir.join("src")).unwrap();
    dir
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn query_tcp(addr: SocketAddr, req: &[u8]) -> Option<String> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(300)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
    s.write_all(req).ok()?;
    let _ = s.shutdown(Shutdown::Write);
    let mut out = String::new();
    s.read_to_string(&mut out).ok()?;
    if out.is_empty() { None } else { Some(out) }
}

fn wait_for_reply(addr: SocketAddr, expected_substr: &str, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    let mut last = String::new();
    while Instant::now() < deadline {
        if let Some(reply) = query_tcp(addr, b"ping") {
            if reply.contains(expected_substr) {
                return reply;
            }
            last = reply;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out waiting for `{expected_substr}` from {addr}; last reply: `{last}`");
}

fn write_unmodified_server(dir: &Path, version_tag: &str) {
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"tr_proxy_srv\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n",
    )
    .unwrap();
    fs::write(
        dir.join("src/main.rs"),
        format!(
            r#"use std::io::{{Read, Write}};
use std::net::TcpListener;

fn main() {{
    let port = std::env::var("PORT").expect("PORT env required");
    let listener = TcpListener::bind(format!("127.0.0.1:{{port}}")).unwrap();
    let pid = std::process::id();
    for stream in listener.incoming().flatten() {{
        let mut s = stream;
        let mut buf = [0u8; 64];
        let _ = s.read(&mut buf);
        let _ = write!(s, "{version_tag}:pid={{pid}}");
        let _ = s.flush();
    }}
}}
"#
        ),
    )
    .unwrap();
}

#[test]
fn true_restart_proxy_keeps_running_on_broken_save_and_cuts_over_on_valid_edit() {
    let dir = temp_project("proxy");
    write_unmodified_server(&dir, "v1");

    let public_addr = free_addr();
    let mut cmd = Command::new(whizzler_bin());
    cmd.current_dir(&dir)
        .args([
            "live",
            "--debounce",
            "20ms",
            "--proxy",
            &public_addr.to_string(),
            "--offline",
        ])
        .env("NO_COLOR", "1")
        .env("WHIZZLER_UNCACHED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _guard = ChildGuard(cmd.spawn().expect("spawn whizzler live"));

    // 1. Wait for v1 to serve through the zero-drop proxy.
    let r1 = wait_for_reply(public_addr, "v1:pid=", Duration::from_secs(45));
    let pid1 = r1.split("pid=").nth(1).unwrap().trim().to_string();

    // 2. Introduce a syntax error -> running v1 process must stay alive with the same PID.
    fs::write(dir.join("src/main.rs"), "fn main() { BROKEN_SYNTAX !@# }").unwrap();
    std::thread::sleep(Duration::from_millis(600));
    let r_broken = wait_for_reply(public_addr, "v1:pid=", Duration::from_secs(5));
    let pid_broken = r_broken.split("pid=").nth(1).unwrap().trim().to_string();
    assert_eq!(pid1, pid_broken, "broken edit must never kill running server");

    // 3. Fix with v2 -> background build succeeds and proxy switches to v2 cleanly.
    write_unmodified_server(&dir, "v2");
    let r2 = wait_for_reply(public_addr, "v2:pid=", Duration::from_secs(45));
    let pid2 = r2.split("pid=").nth(1).unwrap().trim().to_string();
    assert_ne!(pid1, pid2, "valid edit must cut over to successor PID");

    drop(_guard);
    let _ = fs::remove_dir_all(&dir);
}

fn write_cooperating_server(dir: &Path, whizzler_live_path: &Path, schema_ver: u32, tag: &str) {
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"tr_coop_srv\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [workspace]\n\
             [dependencies]\nwhizzler-live = {{ path = {:?} }}\n",
            whizzler_live_path
        ),
    )
    .unwrap();
    fs::write(
        dir.join("src/main.rs"),
        format!(
            r#"use std::io::{{Read, Write}};
use std::sync::Arc;
use std::sync::atomic::{{AtomicU64, Ordering}};
use std::time::Duration;
use whizzler_live::{{Checkpoint, HandoffSession, inherited_tcp_listener}};

const SCHEMA: u32 = {schema_ver};

fn main() {{
    let mut session = HandoffSession::connect_from_env().unwrap().expect("handoff session");
    let initial = match Checkpoint::load_from_env(SCHEMA) {{
        Ok(Some(ckpt)) => {{
            let s = String::from_utf8(ckpt.payload).unwrap_or_default();
            s.parse::<u64>().unwrap_or(0)
        }}
        Ok(None) => 0,
        Err(err) => {{
            let _ = session.notify_reject(&err.to_string());
            std::process::exit(2);
        }}
    }};

    let listener = inherited_tcp_listener(0).unwrap().expect("inherited LISTEN_FDS listener");
    listener.set_nonblocking(true).unwrap();

    let count = Arc::new(AtomicU64::new(initial));
    let count_ckpt = count.clone();

    session.notify_ready().unwrap();
    let drain = session
        .spawn_control_loop(
            move |gen_num| {{
                let val = count_ckpt.load(Ordering::SeqCst).to_string().into_bytes();
                Ok(Some(Checkpoint::new(SCHEMA, gen_num, val)))
            }},
            || {{}},
        )
        .unwrap();

    let pid = std::process::id();
    while !drain.is_draining() {{
        match listener.accept() {{
            Ok((mut stream, _)) => {{
                let _ = stream.set_nonblocking(false);
                let mut buf = [0u8; 32];
                let _ = stream.read(&mut buf);
                let next = count.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = write!(stream, "{tag}:count={{next}}:pid={{pid}}");
                let _ = stream.flush();
            }}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {{
                std::thread::sleep(Duration::from_millis(5));
            }}
            Err(_) => break,
        }}
    }}
}}
"#
        ),
    )
    .unwrap();
}

#[test]
fn true_restart_listen_fds_preserves_checkpoint_state_and_rejects_schema_mismatch() {
    let dir = temp_project("coop");
    let live_crate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("whizzler-live");
    write_cooperating_server(&dir, &live_crate, 1, "v1");

    let listen_addr = free_addr();
    let mut cmd = Command::new(whizzler_bin());
    cmd.current_dir(&dir)
        .args([
            "live",
            "--debounce",
            "20ms",
            "--listen",
            &listen_addr.to_string(),
            "--offline",
        ])
        .env("NO_COLOR", "1")
        .env("WHIZZLER_UNCACHED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _guard = ChildGuard(cmd.spawn().expect("spawn whizzler live --listen"));

    let parse_count_pid = |reply: &str| -> (u64, String) {
        let count = reply
            .split("count=")
            .nth(1)
            .and_then(|s| s.split(':').next())
            .and_then(|n| n.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("missing count in `{reply}`"));
        let pid = reply
            .split("pid=")
            .nth(1)
            .unwrap_or_else(|| panic!("missing pid in `{reply}`"))
            .trim()
            .to_string();
        (count, pid)
    };

    // 1. Wait for v1 on the inherited listener (kernel listen queue buffers early probes
    //    while v1 compiles, proving zero-drop listener binding) and verify counter increments.
    let r1 = wait_for_reply(listen_addr, "v1:count=", Duration::from_secs(60));
    let (c1, pid1) = parse_count_pid(&r1);
    let r1b = wait_for_reply(listen_addr, "v1:count=", Duration::from_secs(5));
    let (c1b, pid1b) = parse_count_pid(&r1b);
    assert_eq!(pid1, pid1b);
    assert!(c1b > c1, "counter must advance under v1 ({c1} -> {c1b})");

    // 2. Compatible v2 (same schema=1) -> must inherit listener AND preserve count (> c1b) under new PID.
    write_cooperating_server(&dir, &live_crate, 1, "v2");
    let r2 = wait_for_reply(listen_addr, "v2:count=", Duration::from_secs(60));
    let (c2, pid2) = parse_count_pid(&r2);
    assert_ne!(pid1, pid2, "compatible v2 must replace PID while preserving count");
    assert!(
        c2 > c1b,
        "WZC1 checkpoint must preserve live counter across cutover ({c1b} -> {c2})"
    );

    // 3. Incompatible v3 (schema=2) -> v3 rejects v1 checkpoint, driver must keep v2 alive!
    write_cooperating_server(&dir, &live_crate, 2, "v3");
    std::thread::sleep(Duration::from_secs(3));
    let r3 = wait_for_reply(listen_addr, "v2:count=", Duration::from_secs(10));
    let (c3, pid3) = parse_count_pid(&r3);
    assert_eq!(
        pid2, pid3,
        "schema mismatch must fail closed and keep v2 (pid {pid2}) running; got `{r3}`"
    );
    assert!(c3 > c2, "v2 must keep serving after rejected v3 cutover ({c2} -> {c3})");

    drop(_guard);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn true_restart_ask_restart_holds_cutover_until_approve_ticket() {
    use std::io::{BufRead, BufReader};

    let dir = temp_project("ask");
    write_unmodified_server(&dir, "v1");

    let public_addr = free_addr();
    let mut cmd = Command::new(whizzler_bin());
    cmd.current_dir(&dir)
        .args([
            "live",
            "--debounce",
            "20ms",
            "--proxy",
            &public_addr.to_string(),
            "--ask-restart",
            "--offline",
        ])
        .env("NO_COLOR", "1")
        .env("WHIZZLER_UNCACHED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn whizzler live --ask-restart");
    let stderr = child.stderr.take().expect("piped stderr");
    let _guard = ChildGuard(child);

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(idx) = line.find("--approve ") {
                let code = line[idx + "--approve ".len()..]
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches('`')
                    .to_string();
                if !code.is_empty() {
                    let _ = tx.send(code);
                }
            }
        }
    });

    // 1. Wait for initial launch of v1 (first launch starts immediately without approval).
    let r1 = wait_for_reply(public_addr, "v1:pid=", Duration::from_secs(45));
    let pid1 = r1.split("pid=").nth(1).unwrap().trim().to_string();

    // 2. Edit to v2 -> driver stages v2 and emits an approval ticket while keeping v1 live.
    write_unmodified_server(&dir, "v2");
    let ticket = rx
        .recv_timeout(Duration::from_secs(45))
        .expect("expected --approve <TICKET> prompt on stderr");

    // Verify v1 is STILL active before approval.
    let r_before = wait_for_reply(public_addr, "v1:pid=", Duration::from_secs(5));
    assert!(r_before.contains(&format!("pid={pid1}")));

    // 3. Approve the ticket via `whizzler live --approve <TICKET>` -> proxy cuts over to v2.
    let status = Command::new(whizzler_bin())
        .current_dir(&dir)
        .args(["live", "--approve", &ticket])
        .env("NO_COLOR", "1")
        .status()
        .expect("run whizzler live --approve");
    assert!(status.success(), "approval command must succeed");

    let r2 = wait_for_reply(public_addr, "v2:pid=", Duration::from_secs(15));
    let pid2 = r2.split("pid=").nth(1).unwrap().trim().to_string();
    assert_ne!(pid1, pid2, "approved cutover must switch to v2 PID");

    drop(_guard);
    let _ = fs::remove_dir_all(&dir);
}
