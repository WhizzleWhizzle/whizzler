//! The pool client against a stand-in whizzlerd (a small Python script speaking the
//! framed protocol): reuse, identity respawn across claimed roots, and 101 handling.

use super::*;

#[cfg(unix)]
mod stand_in {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const STAND_IN: &str = r#"
import json, os, socket, struct, sys, time
UNIT = [b"warning: unused variable\n", b'{"$message_type":"artifact","artifact":"/t/libdemo-1.rmeta","emit":"metadata"}\n', b"warning: late\n"]
here = os.path.dirname(os.path.abspath(__file__))
sock = sys.argv[sys.argv.index("--sock") + 1]
with open(os.path.join(here, "starts"), "a") as f:
    f.write("%d\n" % os.getpid())
try:
    os.unlink(sock)
except FileNotFoundError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock)
srv.listen(4)
srv.settimeout(30)
print("READY", flush=True)
def frame(conn, tag, payload):
    conn.sendall(tag + struct.pack(">I", len(payload)) + payload)
while True:
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        break
    data = b""
    while not data.endswith(b"\n"):
        chunk = conn.recv(65536)
        if not chunk:
            break
        data += chunk
    line = data.decode().strip()
    if line == "SHUTDOWN":
        conn.sendall(b"OK\n")
        conn.close()
        break
    with open(os.path.join(here, "last.json"), "w") as f:
        f.write(line)
    mode = open(os.path.join(here, "mode")).read().strip()
    deaths = os.path.join(here, "deaths")
    died = os.path.exists(deaths)
    if mode == "lane":
        frame(conn, b"R", b'{"ok":false,"exit_code":101,"compile_ms":0,"delta_hit":false}')
    elif mode == "eof":
        # Dies after reading the request, before any frame.
        os.kill(os.getpid(), 9)
    elif mode == "quiet-die":
        # A warning reached Cargo, then a partial line, then the worker dies.
        frame(conn, b"E", UNIT[0] + b"partial")
        os.kill(os.getpid(), 9)
    elif mode == "die-always" or (mode == "die-once" and not died):
        open(deaths, "a").write("x")
        frame(conn, b"E", UNIT[0])
        frame(conn, b"E", UNIT[1])
        os.kill(os.getpid(), 9)
    elif mode == "garbage":
        frame(conn, b"E", UNIT[0])
        conn.sendall(b"Z\x01\x00\x00\x00?")
        conn.recv(1)  # like whizzlerd: stop when the client hangs up
        break
    elif mode == "linger":
        frame(conn, b"E", UNIT[0])
        conn.sendall(b"Z\x01\x00\x00\x00?")
        time.sleep(60)  # never stops on its own
    elif mode == "die-once":
        for line in UNIT:
            frame(conn, b"E", line)
        frame(conn, b"R", b'{"ok":true,"exit_code":0,"compile_ms":2.0,"delta_hit":false}')
    else:
        frame(conn, b"E", b"hello from the stand-in\n")
        frame(conn, b"R", b'{"ok":true,"exit_code":0,"compile_ms":1.5,"delta_hit":false}')
    conn.close()
try:
    os.unlink(sock)
except OSError:
    pass
"#;

    struct Kit {
        root: PathBuf,
        home: PathBuf,
        whizzlerd: PathBuf,
        plugin: PathBuf,
    }

    impl Kit {
        fn new(tag: &str) -> Option<Kit> {
            let python = ["/usr/bin/python3", "/usr/local/bin/python3", "/opt/homebrew/bin/python3"]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| p.is_file())?;
            let root = PathBuf::from(format!("/tmp/wzpool-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let bin = root.join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            std::fs::create_dir_all(root.join("backend")).unwrap();
            let whizzlerd = bin.join("whizzlerd");
            std::fs::write(&whizzlerd, format!("#!{}\n{STAND_IN}", python.display())).unwrap();
            std::fs::set_permissions(&whizzlerd, std::fs::Permissions::from_mode(0o755)).unwrap();
            let plugin = root.join("backend").join(crate::toolfacts::plugin_file::v2_dylib_leaf());
            std::fs::write(&plugin, b"engine").unwrap();
            std::fs::write(bin.join("mode"), "ok").unwrap();
            let home = root.join("home");
            std::fs::create_dir_all(&home).unwrap();
            Some(Kit { root, home, whizzlerd, plugin })
        }

        fn starts(&self) -> usize {
            std::fs::read_to_string(self.root.join("bin/starts")).map(|t| t.lines().count()).unwrap_or(0)
        }

        fn mode(&self, mode: &str) {
            std::fs::write(self.root.join("bin/mode"), mode).unwrap();
        }

        fn serve(&self, claimed: Option<&Path>, sink: &mut Caught) -> CrewOutcome {
            self.serve_in(claimed, &ConductorEnv::seeded_with(std::iter::empty()), sink)
        }

        fn serve_in(&self, claimed: Option<&Path>, env: &ConductorEnv, sink: &mut dyn DiagSink) -> CrewOutcome {
            let job = CrewJob {
                home: &self.home,
                self_exe: &self.whizzlerd,
                explicit_exe: Some(&self.whizzlerd),
                berths: Some(1),
                rustc: Path::new("/nonexistent/rustc"),
                engine_id: "engine-x",
                plugin: &self.plugin,
                claimed_root: claimed,
                krate: "demo",
                env,
                order: CrewOrder { cwd: self.root.clone(), args: vec!["--crate-name".into(), "demo".into()], ..CrewOrder::default() },
            };
            // A berth lock can be shared for a moment with a child another test is
            // forking (until its exec); a busy berth is a legitimate "not served".
            for _ in 0..20 {
                let before = self.starts();
                match run_job(&job, sink) {
                    Err(None) if self.mode_is_ok() || self.starts() == before => std::thread::sleep(Duration::from_millis(25)),
                    outcome => return outcome,
                }
            }
            run_job(&job, sink)
        }

        /// The pid the berth's badge records (the running worker).
        fn badge_pid(&self) -> Option<u32> {
            crate::poolmap::badge_pid(&crate::poolmap::berth_files(&self.home, crate::poolmap::Lane::One, 0).badge)
        }

        fn mode_is_ok(&self) -> bool {
            std::fs::read_to_string(self.root.join("bin/mode")).is_ok_and(|m| m == "ok")
        }
    }

    impl Drop for Kit {
        fn drop(&mut self) {
            for lane in [crate::poolmap::Lane::One, crate::poolmap::Lane::Many] {
                retire_worker(&crate::poolmap::berth_files(&self.home, lane, 0));
            }
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[derive(Default)]
    struct Caught {
        lines: Vec<String>,
    }

    impl DiagSink for Caught {
        fn stderr_line(&mut self, line: &[u8]) {
            self.lines.push(String::from_utf8_lossy(line).into_owned());
        }
        fn stdout_bytes(&mut self, _bytes: &[u8]) {}
    }

    #[test]
    fn pool_reuses_a_worker_and_streams_its_output() {
        let Some(kit) = Kit::new("reuse") else { return };
        let mut sink = Caught::default();
        let reply = kit.serve(None, &mut sink).expect("served");
        assert_eq!(reply.exit_code, 0);
        assert_eq!(sink.lines, vec!["hello from the stand-in\n".to_string()]);
        let sent: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(kit.root.join("bin/last.json")).unwrap()).unwrap();
        assert_eq!(sent["framed"], true);
        assert_eq!(sent["args"], serde_json::json!(["--crate-name", "demo"]));
        kit.serve(None, &mut Caught::default()).expect("served again");
        assert_eq!(kit.starts(), 1, "the second request reuses the worker");
    }

    #[test]
    fn pool_never_reuses_a_worker_across_claimed_roots() {
        let Some(kit) = Kit::new("root") else { return };
        let first = kit.home.join("depot-a");
        let second = kit.home.join("depot-b");
        kit.serve(Some(&first), &mut Caught::default()).expect("served");
        kit.serve(Some(&first), &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 1);
        kit.serve(Some(&second), &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 2, "a different claimed root needs its own worker");
        kit.serve(None, &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 3, "no claimed root is an identity of its own");
    }

    #[test]
    fn pool_treats_a_silent_101_as_not_served() {
        let Some(kit) = Kit::new("lane") else { return };
        kit.mode("lane");
        let mut sink = Caught::default();
        assert_eq!(kit.serve(None, &mut sink), Err(None));
        assert!(sink.lines.is_empty());
    }

    #[test]
    fn pool_declines_a_worker_with_another_backend() {
        let Some(kit) = Kit::new("engine") else { return };
        let other = kit.root.join("other-engine.dylib");
        std::fs::write(&other, b"another engine").unwrap();
        let env = ConductorEnv::seeded_with(std::iter::empty());
        let job = CrewJob {
            home: &kit.home,
            self_exe: &kit.whizzlerd,
            explicit_exe: Some(&kit.whizzlerd),
            berths: Some(1),
            rustc: Path::new("/nonexistent/rustc"),
            engine_id: "engine-x",
            plugin: &other,
            claimed_root: None,
            krate: "demo",
            env: &env,
            order: CrewOrder::default(),
        };
        assert_eq!(run_job(&job, &mut Caught::default()), Err(None));
        assert_eq!(kit.starts(), 0, "nothing is started for a mismatched backend");
    }

    const UNIT: [&str; 3] = [
        "warning: unused variable\n",
        "{\"$message_type\":\"artifact\",\"artifact\":\"/t/libdemo-1.rmeta\",\"emit\":\"metadata\"}\n",
        "warning: late\n",
    ];

    /// Whether a process is gone (reaped when this process started it), waiting up to 3 s.
    fn crew_member_gone(pid: u32) -> bool {
        let pid = pid as libc::pid_t;
        for _ in 0..150 {
            let mut status = 0;
            // SAFETY: plain syscalls on a test worker's pid.
            if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) == pid || libc::kill(pid, 0) != 0 } {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    /// A stand-in rustc for the direct run: prints `stderr` lines, then exits with `exit`
    /// (or kills itself when `exit` is "kill").
    fn stand_in_rustc(kit: &Kit, stderr: &[&str], exit: &str) -> PathBuf {
        let path = kit.root.join("bin/rustc");
        let mut script = String::from("#!/bin/sh\nprintf 'stdout-of-rustc'\n");
        for line in stderr {
            script.push_str(&format!("printf '%b' '{}' >&2\n", line.replace('\n', "\\n")));
        }
        script.push_str(if exit == "kill" { "kill -9 $$\n" } else { "exit " });
        if exit != "kill" {
            script.push_str(exit);
            script.push('\n');
        }
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    /// What `rustcwrap` does with a unit the pool handed back: compile it directly with
    /// the same relay. Returns the outcome and every line that reached Cargo.
    fn serve_then_compile_directly(kit: &Kit, rustc: &Path) -> (CrewOutcome, crate::rustcwrap::compile::CompileVerdict, Vec<String>) {
        use crate::rustcwrap::compile::{CompileLine, DiagRelay, spawn_compiler};
        let mut cargo_saw = Vec::new();
        let mut hook = |l: &[u8]| cargo_saw.push(String::from_utf8_lossy(l).into_owned());
        let mut relay = DiagRelay::new(true);
        relay.on_line = Some(&mut hook);
        let pooled = kit.serve_in(None, &ConductorEnv::seeded_with(std::iter::empty()), &mut relay);
        relay.rerun_after_pool();
        let programs = vec![rustc.to_path_buf()];
        let line = CompileLine { programs: &programs, words: &[], extra: &[], extra_os: &[], cwd: None };
        let outcome = spawn_compiler(&line, &ConductorEnv::inherit(), &mut relay, None);
        drop(relay);
        (pooled, outcome, cargo_saw)
    }

    #[test]
    fn pool_worker_dying_before_output_hands_the_unit_back() {
        let Some(kit) = Kit::new("eof") else { return };
        kit.mode("eof");
        let mut sink = Caught::default();
        assert_eq!(kit.serve(None, &mut sink), Err(None), "no exit code is invented");
        assert!(sink.lines.is_empty());
        assert_eq!(kit.starts(), 1, "nothing reached Cargo: no second worker, the caller runs rustc");
        let rendezvous = crate::poolmap::berth_files(&kit.home, crate::poolmap::Lane::One, 0).rendezvous;
        assert!(!rendezvous.exists(), "the broken worker's socket is discarded");
        kit.mode("ok");
        kit.serve(None, &mut Caught::default()).expect("a fresh worker serves the next unit");
        assert_eq!(kit.starts(), 2);
    }

    #[test]
    fn pool_mid_stream_death_reruns_directly_with_the_real_exit_code() {
        let Some(kit) = Kit::new("quietdie") else { return };
        kit.mode("quiet-die");
        let rustc = stand_in_rustc(&kit, &[UNIT[0], "error[E0308]: mismatched types\n"], "1");
        let (pooled, outcome, cargo_saw) = serve_then_compile_directly(&kit, &rustc);
        assert_eq!(pooled, Err(None), "a dead worker is a pool failure, not exit 101");
        assert_eq!(kit.starts(), 1, "no metadata was announced: straight to the direct run");
        assert_eq!(outcome.exit, 1, "the real compiler's exit code");
        assert!(!outcome.signalled);
        assert_eq!(cargo_saw, vec![UNIT[0].to_string(), "error[E0308]: mismatched types\n".to_string()], "no line twice, no partial line");
        assert_eq!(outcome.stderr, format!("{}error[E0308]: mismatched types\n", UNIT[0]).as_bytes(), "the kept copy is the direct run's");
        assert_eq!(outcome.stdout, b"stdout-of-rustc");
        assert_eq!(crate::rustcwrap::veto::backend_failure(Some(outcome.exit), outcome.signalled, &outcome.stderr), None);
    }

    #[test]
    fn pool_mid_stream_death_then_a_crashing_direct_run_takes_the_veto_path() {
        let Some(kit) = Kit::new("crashdie") else { return };
        kit.mode("quiet-die");
        let rustc = stand_in_rustc(&kit, &[UNIT[0]], "kill");
        let (pooled, outcome, cargo_saw) = serve_then_compile_directly(&kit, &rustc);
        assert_eq!(pooled, Err(None));
        assert!(outcome.signalled, "the direct run's own crash is what gets reported");
        assert_eq!(cargo_saw, vec![UNIT[0].to_string()]);
        assert_eq!(
            crate::rustcwrap::veto::backend_failure(Some(outcome.exit), outcome.signalled, &outcome.stderr),
            Some("killed by a signal"),
            "a backend crash in the direct run writes the LLVM-only marker as usual"
        );
    }

    #[test]
    fn pool_revives_a_worker_that_died_after_announcing_metadata() {
        let Some(kit) = Kit::new("dieonce") else { return };
        kit.mode("die-once");
        let mut sink = Caught::default();
        let reply = kit.serve(None, &mut sink).expect("served by a fresh worker of the same backend");
        assert_eq!(reply.exit_code, 0);
        assert_eq!(kit.starts(), 2, "the dead worker was replaced once");
        assert_eq!(sink.lines, UNIT.map(String::from).to_vec(), "Cargo sees every line exactly once");
    }

    #[test]
    fn pool_hands_back_a_unit_whose_workers_keep_dying() {
        let Some(kit) = Kit::new("diealways") else { return };
        kit.mode("die-always");
        let rustc = stand_in_rustc(&kit, &UNIT, "0");
        let (pooled, outcome, cargo_saw) = serve_then_compile_directly(&kit, &rustc);
        assert_eq!(pooled, Err(None));
        assert_eq!(kit.starts(), 1 + REVIVAL_COUNT, "bounded revivals, then the direct run");
        assert_eq!(outcome.exit, 0);
        assert_eq!(cargo_saw, UNIT.map(String::from).to_vec(), "Cargo sees every line exactly once");
        assert_eq!(outcome.stderr, UNIT.concat().as_bytes());
    }

    #[test]
    fn pool_garbage_frame_is_a_pool_failure_and_the_worker_stops() {
        let Some(kit) = Kit::new("garbage") else { return };
        kit.mode("garbage");
        let mut sink = Caught::default();
        assert_eq!(kit.serve(None, &mut sink), Err(None));
        assert_eq!(sink.lines, vec![UNIT[0].to_string()]);
        let pid = kit.badge_pid().expect("badge");
        assert!(crew_member_gone(pid), "the worker stops once its client hangs up");
        kit.mode("ok");
        kit.serve(None, &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 2);
    }

    #[test]
    fn pool_kills_a_worker_that_lingers_after_breaking_the_protocol() {
        let Some(kit) = Kit::new("linger") else { return };
        kit.mode("linger");
        assert_eq!(kit.serve(None, &mut Caught::default()), Err(None));
        let pid = kit.badge_pid().expect("badge");
        let mut status = 0;
        // SAFETY: plain syscalls on the test worker's pid.
        let gone = unsafe { libc::waitpid(pid as libc::pid_t, &mut status, libc::WNOHANG) == pid as libc::pid_t || libc::kill(pid as libc::pid_t, 0) != 0 };
        assert!(gone, "it never writes the unit's outputs alongside the rerun");
    }

    #[test]
    fn pool_replaces_workers_whose_files_changed_or_died_mid_build() {
        let Some(kit) = Kit::new("swap") else { return };
        kit.serve(None, &mut Caught::default()).expect("served");
        let first = kit.badge_pid().unwrap();
        // `kit deploy` swaps whizzlerd in place (a new file).
        let fresh = kit.root.join("bin/whizzlerd.new");
        std::fs::copy(&kit.whizzlerd, &fresh).unwrap();
        std::fs::rename(&fresh, &kit.whizzlerd).unwrap();
        kit.serve(None, &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 2, "a replaced whizzlerd gets a worker of its own");
        assert!(crew_member_gone(first), "the stale worker was shut down");
        // A worker killed between units leaves a matching badge and a dead socket.
        let second = kit.badge_pid().unwrap();
        // SAFETY: plain syscall on the test worker's pid.
        unsafe { libc::kill(second as libc::pid_t, libc::SIGKILL) };
        assert!(crew_member_gone(second));
        let mut sink = Caught::default();
        kit.serve(None, &mut sink).expect("served by a new worker");
        assert_eq!(kit.starts(), 3);
        assert_eq!(sink.lines, vec!["hello from the stand-in\n".to_string()]);
    }

    #[test]
    fn pool_never_reuses_a_worker_across_generic_cache_folders() {
        let Some(kit) = Kit::new("generics") else { return };
        let env_with = |folder: Option<&str>| {
            ConductorEnv::seeded_with(folder.map(|f| (std::ffi::OsString::from(names::GENERIC_CACHE), std::ffi::OsString::from(f))))
        };
        kit.serve_in(None, &env_with(Some("/tmp/generics-a")), &mut Caught::default()).expect("served");
        kit.serve_in(None, &env_with(Some("/tmp/generics-a")), &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 1);
        kit.serve_in(None, &env_with(Some("/tmp/generics-b")), &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 2, "another generic-cache folder needs its own worker");
        kit.serve_in(None, &env_with(None), &mut Caught::default()).expect("served");
        assert_eq!(kit.starts(), 3, "the default folder is an identity of its own");
    }
}

#[test]
fn pool_request_env_drops_wrapper_markers_and_jobserver() {
    let env = ConductorEnv::seeded_with(
        [("KEEP", "1"), (names::ROLE_WRAPPER, "1"), ("RUSTC_WRAPPER", "x"), ("CARGO_MAKEFLAGS", "-j"), ("MAKEFLAGS", "-j")]
            .into_iter()
            .map(|(k, v)| (std::ffi::OsString::from(k), std::ffi::OsString::from(v))),
    );
    let kept = crew_env(&env);
    assert_eq!(kept, vec![("KEEP".to_string(), "1".to_string())]);
}
