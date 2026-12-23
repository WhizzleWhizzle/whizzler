//! End-to-end streaming stdio tests for `whizzlerd-v2` (`TS-1480`).
//!
//! Verifies against the real `whizzlerd-v2` daemon binary over a Unix socket:
//! 1. Live `b'E'` streaming of Cargo's `--json=artifacts` metadata notification
//!    (`{"$message_type":"artifact",...,"emit":"metadata"}`) before terminal `b'R'`,
//!    with zero frames after `b'R'`, alongside `"framed": false` compatibility.
//! 2. Mid-stream client disconnect (`BrokenPipe`) drains stderr/stdout pipes cleanly
//!    without crashing or hanging the daemon, so subsequent clients succeed normally.

#[cfg(unix)]
mod unix_streaming {
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    static DIR_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    struct TestDaemon {
        root: PathBuf,
        sock: PathBuf,
        child: Option<std::process::Child>,
    }

    impl Drop for TestDaemon {
        fn drop(&mut self) {
            if let Some(mut proc) = self.child.take() {
                let _ = proc.kill();
                let _ = proc.wait();
            }
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn resolve_nightly_sysroot() -> String {
        std::process::Command::new("rustc")
            .args(["--print", "sysroot"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .or_else(|| {
                std::process::Command::new("rustup")
                    .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
            })
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .expect("resolve nightly rustc sysroot")
    }

    impl TestDaemon {
        fn start(label: &str, token: &str) -> Self {
            let seq = DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let root = PathBuf::from(format!("/tmp/wzs-{label}-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("create socket scratch dir");
            let sock = root.join("d.sock");

            let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
            let sysroot = resolve_nightly_sysroot();
            let mut cmd = std::process::Command::new(&daemon_exe);
            cmd.arg("--socket")
                .arg(&sock)
                .args(["--auth-token", token, "--idle-secs", "120"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped());
            let lib_dir = Path::new(&sysroot).join("lib");
            if lib_dir.is_dir() {
                cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
                cmd.env("LD_LIBRARY_PATH", &lib_dir);
            }
            let mut harness = Self {
                root,
                sock,
                child: Some(cmd.spawn().expect("spawn whizzlerd-v2")),
            };
            let deadline = Instant::now() + Duration::from_secs(10);
            while !harness.sock.exists() {
                if let Some(status) = harness.child.as_mut().unwrap().try_wait().unwrap() {
                    let mut err_s = String::new();
                    if let Some(mut se) = harness.child.as_mut().unwrap().stderr.take() {
                        let _ = se.read_to_string(&mut err_s);
                    }
                    panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for daemon socket"
                );
                std::thread::sleep(Duration::from_millis(15));
            }
            harness
        }
    }

    fn decode_next_frame<R: Read>(input: &mut R) -> io::Result<Option<(u8, Vec<u8>)>> {
        let mut header = [0u8; 5];
        if let Err(err) = input.read_exact(&mut header) {
            return if err.kind() == io::ErrorKind::UnexpectedEof {
                Ok(None)
            } else {
                Err(err)
            };
        }
        let [tag, len_bytes @ ..] = header;
        let mut body = vec![0u8; u32::from_be_bytes(len_bytes) as usize];
        input.read_exact(&mut body)?;
        Ok(Some((tag, body)))
    }

    fn connect_and_auth(sock_path: &Path, token: &str) -> BufReader<UnixStream> {
        let stream = UnixStream::connect(sock_path).expect("connect daemon socket");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let mut reader = BufReader::new(stream);
        reader
            .get_mut()
            .write_all(format!("AUTH {token}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n", "AUTH must succeed");
        reader
    }

    #[test]
    fn whizzlerd_v2_streams_metadata_artifact_frames_before_terminal_reply() {
        let token = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";
        let mut daemon = TestDaemon::start("meta", token);
        let sock_path = daemon.sock.clone();
        let root = daemon.root.clone();
        let sysroot = resolve_nightly_sysroot();

        let src_path = root.join("lib.rs");
        let mut src = String::new();
        for i in 0..400 {
            src.push_str(&format!(
                "#[inline(never)] pub fn calc_{i}(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add({i}) }}\n",
                i + 3
            ));
        }
        std::fs::write(&src_path, src).unwrap();

        for (label, framed) in [("framed-true", true), ("framed-false", false)] {
            let out_dir = root.join(label);
            std::fs::create_dir_all(&out_dir).unwrap();
            let req = serde_json::json!({
                "protocol_version": 1,
                "framed": framed,
                "cwd": root.to_str().unwrap(),
                "args": [
                    "--crate-type=lib",
                    "--crate-name=stream_meta_test",
                    "--edition=2024",
                    "--emit=metadata,link",
                    "--error-format=json",
                    "--json=artifacts",
                    "--out-dir",
                    out_dir.to_str().unwrap(),
                    "--sysroot",
                    sysroot,
                    src_path.to_str().unwrap(),
                ],
                "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
            });

            let mut reader = connect_and_auth(&sock_path, token);
            reader
                .get_mut()
                .write_all(format!("{req}\n").as_bytes())
                .unwrap();
            reader.get_mut().flush().unwrap();

            let mut stderr_buf = Vec::new();
            let mut saw_metadata_at: Option<Instant> = None;
            let mut saw_reply_at: Option<Instant> = None;
            let mut reply_json: Option<serde_json::Value> = None;
            let mut frames_after_reply = 0usize;

            while let Some((tag, payload)) = decode_next_frame(&mut reader).expect("read frame") {
                if reply_json.is_some() {
                    frames_after_reply += 1;
                    continue;
                }
                match tag {
                    b'O' => {}
                    b'E' => {
                        stderr_buf.extend_from_slice(&payload);
                        if saw_metadata_at.is_none()
                            && String::from_utf8_lossy(&stderr_buf)
                                .contains("\"emit\":\"metadata\"")
                        {
                            saw_metadata_at = Some(Instant::now());
                        }
                    }
                    b'R' => {
                        saw_reply_at = Some(Instant::now());
                        reply_json = Some(
                            serde_json::from_slice::<serde_json::Value>(&payload)
                                .expect("valid R JSON"),
                        );
                    }
                    other => panic!("{label}: unexpected frame tag 0x{other:02x}"),
                }
            }

            let reply = reply_json.expect("expected terminal R frame");
            let stderr_text = String::from_utf8_lossy(&stderr_buf);
            assert_eq!(
                reply["ok"].as_bool(),
                Some(true),
                "{label}: compile failed: {reply}; stderr={stderr_text}"
            );
            assert_eq!(
                frames_after_reply, 0,
                "{label}: no frames may follow terminal R"
            );
            let t_meta = saw_metadata_at.unwrap_or_else(|| {
                panic!("{label}: expected metadata artifact JSON on stderr, got: {stderr_text}")
            });
            let t_reply = saw_reply_at.unwrap();
            assert!(
                t_meta <= t_reply,
                "{label}: metadata artifact frame must arrive before terminal R"
            );
            assert!(
                out_dir.join("libstream_meta_test.rmeta").is_file(),
                "{label}: expected .rmeta output"
            );
            assert!(
                out_dir.join("libstream_meta_test.rlib").is_file(),
                "{label}: expected .rlib output"
            );
        }

        // Clean shutdown.
        let mut ctrl = connect_and_auth(&sock_path, token);
        ctrl.get_mut().write_all(b"SHUTDOWN\n").unwrap();
        ctrl.get_mut().flush().unwrap();
        let mut ack = String::new();
        ctrl.read_line(&mut ack).unwrap();
        assert_eq!(ack, "READY\n");
        assert!(daemon.child.take().unwrap().wait().unwrap().success());
    }

    #[test]
    fn whizzlerd_v2_survives_client_disconnect_mid_stream_and_serves_next_request() {
        let token = "22334455667788990011aabbccddeeff22334455667788990011aabbccddeeff";
        let mut daemon = TestDaemon::start("bpipe", token);
        let sock_path = daemon.sock.clone();
        let root = daemon.root.clone();
        let sysroot = resolve_nightly_sysroot();

        // Noisy crate so rustc emits hundreds of KiB of warnings across many `b'E'` frames.
        let noisy_src = root.join("noisy.rs");
        let mut src = String::new();
        for i in 0..3000 {
            src.push_str(&format!(
                "pub fn warn_{i}() {{ let unused_{i} = {i}; }}\n"
            ));
        }
        std::fs::write(&noisy_src, src).unwrap();

        let noisy_req = serde_json::json!({
            "protocol_version": 1,
            "framed": true,
            "cwd": root.to_str().unwrap(),
            "args": [
                "--crate-type=lib",
                "--crate-name=noisy_bpipe",
                "--edition=2024",
                "--sysroot",
                sysroot,
                noisy_src.to_str().unwrap(),
                "-o",
                root.join("libnoisy.rlib").to_str().unwrap(),
            ],
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
        });

        // Connect, trigger compile, read the first `b'E'` frame, and abruptly drop the socket.
        {
            let mut reader = connect_and_auth(&sock_path, token);
            reader
                .get_mut()
                .write_all(format!("{noisy_req}\n").as_bytes())
                .unwrap();
            reader.get_mut().flush().unwrap();
            let first = decode_next_frame(&mut reader)
                .expect("read first frame")
                .expect("expected first stderr frame");
            assert_eq!(first.0, b'E', "expected live `b'E'` frame before disconnect");
            // Drop `reader` immediately -> closes client socket mid-stream!
        }

        // A brand-new client must still get `PING` -> `READY` and complete a compile cleanly.
        let clean_src = root.join("clean.rs");
        std::fs::write(&clean_src, "pub fn ok() -> u32 { 42 }\n").unwrap();
        let clean_out = root.join("libclean.rlib");
        let clean_req = serde_json::json!({
            "protocol_version": 1,
            "framed": true,
            "cwd": root.to_str().unwrap(),
            "args": [
                "--crate-type=lib",
                "--crate-name=clean_after_bpipe",
                "--edition=2024",
                "--sysroot",
                sysroot,
                clean_src.to_str().unwrap(),
                "-o",
                clean_out.to_str().unwrap(),
            ],
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
        });

        let mut reader2 = connect_and_auth(&sock_path, token);
        reader2.get_mut().write_all(b"PING\n").unwrap();
        reader2.get_mut().flush().unwrap();
        let mut pong = String::new();
        reader2.read_line(&mut pong).unwrap();
        assert_eq!(pong, "READY\n", "daemon must remain alive after BrokenPipe");

        reader2
            .get_mut()
            .write_all(format!("{clean_req}\n").as_bytes())
            .unwrap();
        reader2.get_mut().flush().unwrap();

        let mut terminal = None;
        while let Some((tag, payload)) = decode_next_frame(&mut reader2).expect("read clean frame") {
            if tag == b'R' {
                terminal = Some(serde_json::from_slice::<serde_json::Value>(&payload).unwrap());
                break;
            }
        }
        let r = terminal.expect("expected terminal R for clean compile");
        assert_eq!(r["ok"].as_bool(), Some(true), "clean compile failed: {r}");
        assert!(clean_out.is_file(), "expected libclean.rlib");

        // Clean shutdown.
        let mut ctrl = connect_and_auth(&sock_path, token);
        ctrl.get_mut().write_all(b"SHUTDOWN\n").unwrap();
        ctrl.get_mut().flush().unwrap();
        let mut ack = String::new();
        ctrl.read_line(&mut ack).unwrap();
        assert_eq!(ack, "READY\n");
        assert!(daemon.child.take().unwrap().wait().unwrap().success());
    }
}
