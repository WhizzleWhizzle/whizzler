//! End-to-end integration tests for `whizzlerd-v2 --zygote` fork-server mode.

use std::process::Command;

fn build_sysroot() -> String {
    option_env!("WZ_MIR_BUILD_SYSROOT")
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            Command::new("rustup")
                .args(["run", "1.101.0", "rustc", "--print", "sysroot"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        })
        .expect("resolve build sysroot")
}

#[cfg(unix)]
mod unix_tests {
    use std::collections::{HashMap, HashSet};
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::process::{Command, ExitStatus, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::build_sysroot;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn find_sysroot_target_lib_dir(sysroot: &str) -> Option<PathBuf> {
        let rustlib = Path::new(sysroot).join("lib").join("rustlib");
        let mut dirs: Vec<PathBuf> = fs::read_dir(rustlib)
            .ok()?
            .flatten()
            .map(|e| e.path().join("lib"))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        dirs.into_iter().find(|dir| {
            fs::read_dir(dir).ok().is_some_and(|entries| {
                entries.flatten().any(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with("libcore-") && n.ends_with(".rlib"))
                })
            })
        })
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("wz_zyg_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct PidCleanupGuard(Vec<u32>);

    impl Drop for PidCleanupGuard {
        fn drop(&mut self) {
            for &pid in &self.0 {
                if let Ok(raw) = libc::pid_t::try_from(pid)
                    && raw > 0
                {
                    // SAFETY: best-effort SIGTERM cleanup for any leaked test worker.
                    unsafe {
                        let _ = libc::kill(raw, libc::SIGTERM);
                    }
                }
            }
        }
    }

    fn zygote_cmd(sysroot: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_whizzlerd-v2"));
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let lib_dir = Path::new(sysroot).join("lib");
        if lib_dir.is_dir() {
            cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
            cmd.env("LD_LIBRARY_PATH", &lib_dir);
        }
        cmd
    }

    fn run_zygote_bounded(cmd: &mut Command, timeout: Duration) -> (ExitStatus, String, String) {
        let mut child = cmd.spawn().expect("spawn whizzlerd-v2 --zygote");
        let mut stdout_pipe = child.stdout.take().expect("stdout piped");
        let mut stderr_pipe = child.stderr.take().expect("stderr piped");
        let (out_tx, out_rx) = mpsc::channel();
        let (err_tx, err_rx) = mpsc::channel();

        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = stdout_pipe.read_to_string(&mut buf);
            let _ = out_tx.send(buf);
        });
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = stderr_pipe.read_to_string(&mut buf);
            let _ = err_tx.send(buf);
        });

        let deadline = Instant::now() + timeout;
        let status = loop {
            if let Some(st) = child.try_wait().expect("try_wait zygote") {
                break st;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("whizzlerd-v2 --zygote did not exit within {timeout:?}");
            }
            std::thread::sleep(Duration::from_millis(15));
        };

        let stdout = out_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("zygote stdout must reach EOF promptly (children must not hold stdout open)");
        let stderr = err_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("zygote stderr must reach EOF promptly (children must not hold stderr open)");
        (status, stdout, stderr)
    }

    fn read_be_frame<R: Read>(r: &mut R) -> std::io::Result<Option<(u8, Vec<u8>)>> {
        let mut hdr = [0u8; 5];
        match r.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let tag = hdr[0];
        let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        assert!(len <= 67_108_864, "frame exceeded 64 MiB cap: {len}");
        let mut payload = vec![0u8; len];
        r.read_exact(&mut payload)?;
        Ok(Some((tag, payload)))
    }

    fn token_path_for(sock_path: &Path) -> PathBuf {
        let mut name = sock_path.as_os_str().to_os_string();
        name.push(".token");
        PathBuf::from(name)
    }

    #[test]
    fn zygote_rejects_invalid_cli_args_with_exit_code_2() {
        let sysroot = build_sysroot();
        let cases: &[&[&str]] = &[
            &["--zygote"],
            &["--zygote", "--spawn", "/tmp/unused.sock", "0"],
            &["--zygote", "--bogus-flag"],
        ];
        for args in cases {
            let mut cmd = zygote_cmd(&sysroot);
            cmd.args(*args);
            let (status, _stdout, stderr) = run_zygote_bounded(&mut cmd, Duration::from_secs(10));
            assert_eq!(
                status.code(),
                Some(2),
                "expected exit code 2 for args {args:?}, got {status}; stderr={stderr}"
            );
            assert!(
                !stderr.trim().is_empty(),
                "expected error message on stderr for args {args:?}"
            );
        }
    }

    #[test]
    fn zygote_forks_four_workers_auth_concurrent_compile_and_clean_shutdown() {
        const WORKER_COUNT: usize = 4;

        let sysroot = build_sysroot();
        let preload_dir = find_sysroot_target_lib_dir(&sysroot);
        let tmp = TempDirGuard(unique_temp_dir("pool4"));
        let sock_paths: Vec<PathBuf> = (0..WORKER_COUNT)
            .map(|i| tmp.0.join(format!("w{i}.sock")))
            .collect();
        let token_paths: Vec<PathBuf> = sock_paths.iter().map(|p| token_path_for(p)).collect();

        // Bind a decoy patch socket and set `WHIZZLER_PATCH_SOCK` to verify `--zygote`
        // defangs `libwhizzler_core`'s live-agent constructor before `dlopen`.
        let decoy_patch_sock = tmp.0.join("patch.sock");
        let decoy_listener = UnixListener::bind(&decoy_patch_sock).expect("bind decoy patch sock");
        decoy_listener
            .set_nonblocking(true)
            .expect("nonblocking decoy listener");

        let mut cmd = zygote_cmd(&sysroot);
        cmd.arg("--zygote");
        cmd.env("WHIZZLER_PATCH_SOCK", &decoy_patch_sock);
        if let Some(ref dir) = preload_dir {
            cmd.arg("--preload-dir").arg(dir);
        }
        for sock in &sock_paths {
            cmd.arg("--spawn").arg(sock).arg("30");
        }

        let (status, stdout, stderr) = run_zygote_bounded(&mut cmd, Duration::from_secs(15));
        assert!(
            status.success(),
            "whizzlerd-v2 --zygote failed ({status}): stdout={stdout:?} stderr={stderr:?}"
        );

        let lines: Vec<&str> = stdout.lines().collect();
        let mut worker_pids: HashMap<usize, u32> = HashMap::new();
        let mut done_line = None;
        for line in &lines {
            if let Some(rest) = line.strip_prefix("OK ") {
                let mut parts = rest.split_whitespace();
                let idx = parts.next().unwrap().parse::<usize>().unwrap();
                let pid = parts.next().unwrap().parse::<u32>().unwrap();
                assert!(pid > 0);
                assert!(
                    worker_pids.insert(idx, pid).is_none(),
                    "duplicate OK for worker {idx}: {stdout}"
                );
            } else if line.starts_with("DONE ") {
                done_line = Some(*line);
            } else {
                panic!("unexpected zygote stdout line `{line}` (stderr={stderr})");
            }
        }
        let mut pid_guard = PidCleanupGuard(worker_pids.values().copied().collect());
        assert_eq!(done_line, Some("DONE 4 0"), "stdout={stdout}");
        assert_eq!(worker_pids.len(), WORKER_COUNT);
        let distinct_pids: HashSet<u32> = worker_pids.values().copied().collect();
        assert_eq!(distinct_pids.len(), WORKER_COUNT, "worker PIDs must be distinct");

        // Confirm `WZ_LIVE_AGENT_CTOR` never connected to `WHIZZLER_PATCH_SOCK`.
        match decoy_listener.accept() {
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            other => panic!("live-agent must be defanged before dlopen; got {other:?}"),
        }

        // Verify 0600 permissions and distinct 256-bit post-fork tokens for every worker.
        let mut tokens: Vec<String> = Vec::with_capacity(WORKER_COUNT);
        let mut distinct_tokens: HashSet<String> = HashSet::new();
        for i in 0..WORKER_COUNT {
            let sock_mode = fs::metadata(&sock_paths[i]).unwrap().permissions().mode() & 0o777;
            assert_eq!(sock_mode, 0o600, "worker {i} socket must be 0600");
            let tok_mode = fs::metadata(&token_paths[i]).unwrap().permissions().mode() & 0o777;
            assert_eq!(tok_mode, 0o600, "worker {i} token file must be 0600");
            let tok = fs::read_to_string(&token_paths[i]).unwrap().trim().to_string();
            assert_eq!(tok.len(), 64, "worker {i} token must be 64 hex chars");
            assert!(tok.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(distinct_tokens.insert(tok.clone()), "worker tokens must be distinct");
            tokens.push(tok);
        }

        // Verify unauthenticated rejection, cross-worker token rejection, and AUTH + PING.
        for i in 0..WORKER_COUNT {
            let mut s = UnixStream::connect(&sock_paths[i]).unwrap();
            s.write_all(b"PING\n").unwrap();
            let mut line = String::new();
            BufReader::new(s).read_line(&mut line).unwrap();
            assert!(line.starts_with("ERROR"), "unauthed PING must fail: {line}");

            let mut s = UnixStream::connect(&sock_paths[i]).unwrap();
            let wrong_tok = &tokens[(i + 1) % WORKER_COUNT];
            s.write_all(format!("AUTH {wrong_tok}\n").as_bytes()).unwrap();
            let mut line = String::new();
            BufReader::new(s).read_line(&mut line).unwrap();
            assert!(line.starts_with("ERROR"), "other worker token must fail: {line}");

            let mut s = UnixStream::connect(&sock_paths[i]).unwrap();
            s.write_all(format!("AUTH {}\n", tokens[i]).as_bytes()).unwrap();
            let mut rdr = BufReader::new(s);
            let mut line = String::new();
            rdr.read_line(&mut line).unwrap();
            assert_eq!(line, "READY\n");
            rdr.get_mut().write_all(b"PING\n").unwrap();
            line.clear();
            rdr.read_line(&mut line).unwrap();
            assert_eq!(line, "READY\n");
        }

        // Run 4 concurrent compile requests across the 4 forked workers in parallel.
        let src_paths: Vec<PathBuf> = (0..WORKER_COUNT)
            .map(|i| {
                let p = tmp.0.join(format!("c{i}.rs"));
                fs::write(
                    &p,
                    format!(
                        "#[unsafe(no_mangle)] pub extern \"C\" fn f{i}(x: i64) -> i64 {{ x + {} }}\n",
                        i + 1
                    ),
                )
                .unwrap();
                p
            })
            .collect();
        let rlib_paths: Vec<PathBuf> = (0..WORKER_COUNT)
            .map(|i| tmp.0.join(format!("libzyg_c{i}.rlib")))
            .collect();

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(WORKER_COUNT);
            for i in 0..WORKER_COUNT {
                let sock = &sock_paths[i];
                let tok = &tokens[i];
                let src = &src_paths[i];
                let rlib = &rlib_paths[i];
                let cwd = &tmp.0;
                let sysroot_ref = &sysroot;
                handles.push(scope.spawn(move || {
                    let mut s = UnixStream::connect(sock).unwrap();
                    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
                    s.set_write_timeout(Some(Duration::from_secs(30))).unwrap();
                    s.write_all(format!("AUTH {tok}\n").as_bytes()).unwrap();
                    let mut rdr = BufReader::new(s);
                    let mut line = String::new();
                    rdr.read_line(&mut line).unwrap();
                    assert_eq!(line, "READY\n");

                    let req = serde_json::json!({
                        "args": [
                            "rustc",
                            "--crate-type=lib",
                            format!("--crate-name=zyg_c{i}"),
                            "--edition=2024",
                            "--sysroot",
                            sysroot_ref,
                            src.to_str().unwrap(),
                            "-o",
                            rlib.to_str().unwrap(),
                        ],
                        "cwd": cwd.to_str().unwrap(),
                        "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
                        "ram_cache_mb": 8,
                    });
                    rdr.get_mut().write_all(format!("{req}\n").as_bytes()).unwrap();
                    rdr.get_mut().flush().unwrap();

                    let mut saw_r = None;
                    let mut stderr_capture = Vec::new();
                    while let Some((tag, payload)) = read_be_frame(&mut rdr).unwrap() {
                        match tag {
                            b'O' => {}
                            b'E' => stderr_capture.extend_from_slice(&payload),
                            b'R' => {
                                saw_r = Some(
                                    serde_json::from_slice::<serde_json::Value>(&payload).unwrap(),
                                );
                                break;
                            }
                            other => panic!("unexpected frame tag 0x{other:02x}"),
                        }
                    }
                    let r = saw_r.expect("expected terminal 'R' frame");
                    assert_eq!(
                        r["ok"].as_bool(),
                        Some(true),
                        "worker {i} compile failed: {r}; stderr={}",
                        String::from_utf8_lossy(&stderr_capture)
                    );
                    assert_eq!(r["exit_code"].as_i64(), Some(0));
                    assert!(
                        fs::metadata(rlib).is_ok_and(|m| m.is_file() && m.len() > 0),
                        "expected non-empty compiled rlib for worker {i}"
                    );
                }));
            }
            for h in handles {
                h.join().expect("concurrent worker compile thread panicked");
            }
        });

        // Clean SHUTDOWN on all 4 workers and verify socket + token unlink.
        for i in 0..WORKER_COUNT {
            let mut s = UnixStream::connect(&sock_paths[i]).unwrap();
            s.write_all(format!("AUTH {}\n", tokens[i]).as_bytes()).unwrap();
            let mut rdr = BufReader::new(s);
            let mut line = String::new();
            rdr.read_line(&mut line).unwrap();
            assert_eq!(line, "READY\n");
            rdr.get_mut().write_all(b"SHUTDOWN\n").unwrap();
            line.clear();
            rdr.read_line(&mut line).unwrap();
            assert_eq!(line, "READY\n");
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if sock_paths.iter().all(|p| !p.exists()) && token_paths.iter().all(|p| !p.exists()) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        for i in 0..WORKER_COUNT {
            assert!(!sock_paths[i].exists(), "worker {i} socket was not unlinked on SHUTDOWN");
            assert!(!token_paths[i].exists(), "worker {i} token was not unlinked on SHUTDOWN");
        }
        pid_guard.0.clear();
    }
}

#[cfg(not(unix))]
#[test]
fn zygote_exits_2_on_non_unix() {
    use std::path::Path;

    let sysroot = build_sysroot();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    cmd.args(["--zygote", "--spawn", "dummy.sock", "30"]);
    let mut path_entries = vec![
        Path::new(&sysroot).join("bin"),
        Path::new(&sysroot).join("lib"),
    ];
    if let Some(existing) = std::env::var_os("PATH") {
        path_entries.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(&path_entries) {
        cmd.env("PATH", joined);
    }
    let output = cmd.output().expect("spawn whizzlerd-v2 --zygote");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("whizzlerd-v2: --zygote is only supported on Unix"),
        "unexpected stderr: {stderr}"
    );
}
