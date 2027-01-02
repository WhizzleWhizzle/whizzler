//! Running the compiler (§2.4 step 7): through the pool when it takes the unit, else a
//! spawned rustc whose stderr lines reach Cargo as they arrive (pipelining needs the
//! `artifact` notifications early) while a copy is kept for the depot.

use std::ffi::{OsStr, OsString};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::envplan::child::ConductorEnv;
use crate::pool::encore::EncoreLedger;
use crate::seams::DiagSink;

/// How one compile ended.
#[derive(Debug, Default)]
pub struct CompileVerdict {
    /// The exit code to report (rustc's, or 128+signal, or 1 when it could not start).
    pub exit: i32,
    pub signalled: bool,
    pub stderr: Vec<u8>,
    pub stdout: Vec<u8>,
    pub millis: u64,
    pub spawn_error: Option<String>,
    pub standalone_published: bool,
}

impl CompileVerdict {
    pub fn succeeded(&self) -> bool {
        self.exit == 0 && !self.signalled && self.spawn_error.is_none()
    }
}

/// Match rustc's JSON artifact event, including the reason-based form. The
/// caller computes the destination from rustc's argv, never from a diagnostic.
pub(crate) fn metadata_ready(line: &[u8], cwd: &Path, expected: &Path) -> bool {
    let Ok(event) = serde_json::from_slice::<serde_json::Value>(line) else { return false };
    if event["$message_type"] != "artifact" && event["reason"] != "emit-artifact" {
        return false;
    }
    let artifact = event["artifact"].as_str().or_else(|| event["path"].as_str());
    if artifact.is_some_and(|p| cwd.join(p) != expected) {
        return false;
    }
    event["emit"] == "metadata"
        || (event["emit"].is_null() && artifact.is_some_and(|p| p.ends_with(".rmeta")))
}

/// A hook that sees every stderr line before it is forwarded.
pub type StderrTap<'a> = &'a mut dyn FnMut(&[u8]);

/// Forwards compiler output to our own streams and keeps a copy.
pub struct DiagRelay<'a> {
    pub keep: bool,
    pub stderr: Vec<u8>,
    pub stdout: Vec<u8>,
    /// Called with every stderr line before it is forwarded (e.g. early ID records).
    pub on_line: Option<StderrTap<'a>>,
    /// What Cargo already saw from a pool worker that failed part-way: the direct rerun
    /// does not forward it again (it is still kept).
    pub encore: Option<EncoreLedger>,
    /// Hold a possible ICE and all later lines until we see the whole diagnostic.
    pub(super) hold_ice: bool,
    held_at: Option<usize>,
}

impl<'a> DiagRelay<'a> {
    pub fn new(keep: bool) -> DiagRelay<'a> {
        DiagRelay {
            keep, stderr: Vec::new(), stdout: Vec::new(), on_line: None, encore: None,
            hold_ice: false, held_at: None,
        }
    }

    pub(super) fn finish_attempt(&mut self, result: &CompileVerdict, retry: bool) {
        self.hold_ice = false;
        let end = self.held_at.take().unwrap_or(result.stderr.len());
        if retry {
            self.encore = Some(EncoreLedger::from_shown(&result.stderr[..end], &result.stdout));
        } else if end < result.stderr.len() {
            for line in result.stderr[end..].split_inclusive(|&b| b == b'\n') {
                self.forward_line(line);
            }
        }
    }

    fn forward_line(&mut self, line: &[u8]) {
        let shown = self.encore.as_mut().is_some_and(|ledger| ledger.swallow_line(line));
        if !shown {
            if let Some(hook) = self.on_line.as_mut() {
                hook(line);
            }
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(line);
            let _ = err.flush();
        }
    }

    /// Before compiling a unit again after the pool failed part-way: what was forwarded
    /// (the kept copy) is not forwarded twice, and the kept copy starts over. Pool units
    /// always keep their output, so the kept copy is exactly what Cargo saw.
    pub fn rerun_after_pool(&mut self) {
        if self.stderr.is_empty() && self.stdout.is_empty() {
            return;
        }
        let end = self.held_at.take().unwrap_or(self.stderr.len());
        self.encore = Some(EncoreLedger::from_shown(&self.stderr[..end], &self.stdout));
        self.stderr.clear();
        self.stdout.clear();
    }
}

impl DiagSink for DiagRelay<'_> {
    fn stderr_line(&mut self, line: &[u8]) {
        if self.hold_ice && (self.held_at.is_some() || super::veto::possible_incremental_ice(line)) {
            self.held_at.get_or_insert(self.stderr.len());
            self.stderr.extend_from_slice(line);
            return;
        }
        self.forward_line(line);
        if self.keep {
            self.stderr.extend_from_slice(line);
        }
    }

    fn stdout_bytes(&mut self, bytes: &[u8]) {
        let fresh = match self.encore.as_mut() {
            Some(ledger) => ledger.fresh_stdout(bytes),
            None => bytes,
        };
        if !fresh.is_empty() {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(fresh);
            let _ = out.flush();
        }
        if self.keep {
            self.stdout.extend_from_slice(bytes);
        }
    }
}

/// Conservative UTF-16 length threshold below Windows' 32,767-char `CreateProcessW` cap
/// (`ERROR_FILENAME_EXCED_RANGE`, os error 206). When a spawned `rustc`/`rustdoc` command line
/// reaches this length on Windows, arguments are spilled to a temporary `@response-file` (UTF-8,
/// one verbatim argument per `\n`-terminated line, as supported by `rustc`/`rustdoc`/`clippy-driver`).
pub(crate) const WIN_CMDLINE_SPILL_THRESHOLD: usize = 24_000;

static RSP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Removes temporary `@response-file`s once the spawned compiler process has exited.
#[derive(Debug, Default)]
pub(crate) struct TempRspGuard {
    paths: Vec<PathBuf>,
}

impl Drop for TempRspGuard {
    fn drop(&mut self) {
        for path in &self.paths {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn estimate_windows_arg_len(arg: &OsStr) -> usize {
    let text = arg.to_string_lossy();
    let esc_overhead = text.bytes().filter(|b| matches!(*b, b'"' | b'\\')).count();
    text.encode_utf16().count() + esc_overhead + 3
}

fn estimate_windows_cmdline_len<'a>(
    program: &Path,
    tail_programs: &[PathBuf],
    args: impl Iterator<Item = &'a OsStr>,
) -> usize {
    let mut total = estimate_windows_arg_len(program.as_os_str());
    for p in tail_programs {
        total += estimate_windows_arg_len(p.as_os_str());
    }
    for a in args {
        total += estimate_windows_arg_len(a);
    }
    total
}

fn can_spill_to_rsp(arg: &OsStr) -> Option<&str> {
    let s = arg.to_str()?;
    if s.starts_with('@') || s.contains('\n') || s.contains('\r') {
        return None;
    }
    Some(s)
}

fn write_rsp_chunk(lines: &[&str], guard: &mut TempRspGuard) -> Option<OsString> {
    let seq = RSP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("wz-rustc-{}-{seq}.rsp", std::process::id()));
    let cap: usize = lines.iter().map(|l| l.len() + 1).sum();
    let mut body = String::with_capacity(cap);
    for line in lines {
        body.push_str(line);
        body.push('\n');
    }
    std::fs::write(&path, body.as_bytes()).ok()?;
    let mut at = OsString::with_capacity(path.as_os_str().len() + 1);
    at.push("@");
    at.push(&path);
    guard.paths.push(path);
    Some(at)
}

pub(crate) fn spill_args_if_needed(
    program: &Path,
    tail_programs: &[PathBuf],
    args: &[&OsStr],
    threshold: usize,
) -> (Vec<OsString>, TempRspGuard) {
    let mut guard = TempRspGuard::default();
    if estimate_windows_cmdline_len(program, tail_programs, args.iter().copied()) < threshold {
        return (args.iter().map(|a| a.to_os_string()).collect(), guard);
    }
    let mut out = Vec::new();
    let mut chunk: Vec<&str> = Vec::new();
    let flush = |chunk: &mut Vec<&str>, out: &mut Vec<OsString>, guard: &mut TempRspGuard| {
        if chunk.is_empty() {
            return;
        }
        if let Some(at) = write_rsp_chunk(chunk, guard) {
            out.push(at);
        } else {
            for s in chunk.iter() {
                out.push(OsString::from(*s));
            }
        }
        chunk.clear();
    };
    for &arg in args {
        if let Some(s) = can_spill_to_rsp(arg) {
            chunk.push(s);
        } else {
            flush(&mut chunk, &mut out, &mut guard);
            out.push(arg.to_os_string());
        }
    }
    flush(&mut chunk, &mut out, &mut guard);
    (out, guard)
}

/// The command line of one compile: programs (`rustc`, or `clippy-driver rustc`), Cargo's
/// words (unexpanded) and the injected flags.
pub struct CompileLine<'a> {
    pub programs: &'a [PathBuf],
    pub words: &'a [OsString],
    pub extra: &'a [String],
    pub extra_os: &'a [OsString],
    pub cwd: Option<&'a Path>,
}

impl CompileLine<'_> {
    pub fn command(&self, env: &ConductorEnv) -> Command {
        let mut cmd = Command::new(&self.programs[0]);
        cmd.args(&self.programs[1..]).args(self.words).args(self.extra).args(self.extra_os);
        env.apply(&mut cmd);
        if let Some(dir) = self.cwd {
            cmd.current_dir(dir);
        }
        crate::budget::clamp_child_qos(&mut cmd, env);
        cmd
    }

    fn command_with_rsp(&self, env: &ConductorEnv) -> (Command, TempRspGuard) {
        let mut cmd = Command::new(&self.programs[0]);
        cmd.args(&self.programs[1..]);
        #[cfg(windows)]
        let guard = {
            let mut all: Vec<&OsStr> =
                Vec::with_capacity(self.words.len() + self.extra.len() + self.extra_os.len());
            all.extend(self.words.iter().map(OsString::as_os_str));
            all.extend(self.extra.iter().map(OsStr::new));
            all.extend(self.extra_os.iter().map(OsString::as_os_str));
            let (final_args, guard) =
                spill_args_if_needed(&self.programs[0], &self.programs[1..], &all, WIN_CMDLINE_SPILL_THRESHOLD);
            cmd.args(final_args);
            guard
        };
        #[cfg(not(windows))]
        let guard = {
            cmd.args(self.words).args(self.extra).args(self.extra_os);
            TempRspGuard::default()
        };
        env.apply(&mut cmd);
        if let Some(dir) = self.cwd {
            cmd.current_dir(dir);
        }
        crate::budget::clamp_child_qos(&mut cmd, env);
        (cmd, guard)
    }
}

fn exit_of(status: std::process::ExitStatus) -> (i32, bool) {
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(not(unix))]
    let signal: Option<i32> = None;
    match (status.code(), signal) {
        (Some(code), _) => (code, false),
        (None, Some(sig)) => (128 + sig, true),
        (None, None) => (1, true),
    }
}

/// Spawns the compiler and relays its output; `stdin` feeds a probe's standard input.
pub fn spawn_compiler(line: &CompileLine<'_>, env: &ConductorEnv, relay: &mut DiagRelay<'_>, stdin: Option<&[u8]>) -> CompileVerdict {
    spawn_compiler_with_priority(line, env, relay, stdin, false)
}

/// Like [`spawn_compiler`], optionally lowering child scheduling priority (`nice +10`) for
/// off-path cold leaf crates without throttling idle P-cores.
pub fn spawn_compiler_with_priority(
    line: &CompileLine<'_>,
    env: &ConductorEnv,
    relay: &mut DiagRelay<'_>,
    stdin: Option<&[u8]>,
    lower_offpath: bool,
) -> CompileVerdict {
    let started = Instant::now();
    let (mut cmd, _rsp_guard) = line.command_with_rsp(env);
    if lower_offpath {
        crate::budget::critpath::lower_offpath_child_priority(&mut cmd);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::inherit() });
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            return CompileVerdict { exit: 1, spawn_error: Some(e.to_string()), ..CompileVerdict::default() };
        }
    };
    if let (Some(bytes), Some(mut pipe)) = (stdin, child.stdin.take()) {
        let bytes = bytes.to_vec();
        std::thread::spawn(move || {
            let _ = pipe.write_all(&bytes);
        });
    }
    let stdout_reader = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = out.read_to_end(&mut buf);
            buf
        })
    });
    if let Some(err) = child.stderr.take() {
        let mut reader = BufReader::new(err);
        let mut line_buf = Vec::new();
        loop {
            line_buf.clear();
            match reader.read_until(b'\n', &mut line_buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => relay.stderr_line(&line_buf),
            }
        }
    }
    let out = stdout_reader.and_then(|h| h.join().ok()).unwrap_or_default();
    if !out.is_empty() {
        relay.stdout_bytes(&out);
    }
    let (exit, signalled) = match child.wait() {
        Ok(status) => exit_of(status),
        Err(_) => (1, true),
    };
    CompileVerdict {
        exit,
        signalled,
        stderr: std::mem::take(&mut relay.stderr),
        stdout: std::mem::take(&mut relay.stdout),
        millis: started.elapsed().as_millis() as u64,
        spawn_error: None,
        standalone_published: false,
    }
}

/// Runs a command with inherited streams and returns its exit code (the unchanged route).
pub fn run_verbatim(programs: &[PathBuf], words: &[OsString]) -> i32 {
    let mut cmd = Command::new(&programs[0]);
    cmd.args(&programs[1..]);
    #[cfg(windows)]
    let _rsp_guard = {
        let refs: Vec<&OsStr> = words.iter().map(OsString::as_os_str).collect();
        let (final_args, guard) =
            spill_args_if_needed(&programs[0], &programs[1..], &refs, WIN_CMDLINE_SPILL_THRESHOLD);
        cmd.args(final_args);
        guard
    };
    #[cfg(not(windows))]
    cmd.args(words);
    match cmd.status() {
        Ok(status) => exit_of(status).0,
        Err(e) => {
            crate::voice::Voice::for_stderr().say_error(&crate::voice::lines::rustc_spawn_failed(&programs[0], &e.to_string()));
            1
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn spawned_compilers_relay_and_keep_output_and_report_signals() {
        let sh = vec![PathBuf::from("/bin/sh")];
        let words = vec![OsString::from("-c"), OsString::from("echo out; echo err1 >&2; echo err2 >&2; exit 3")];
        let line = CompileLine { programs: &sh, words: &words, extra: &[], extra_os: &[], cwd: None };
        let env = ConductorEnv::inherit();
        let mut seen = Vec::new();
        let mut hook = |l: &[u8]| seen.push(l.to_vec());
        let mut relay = DiagRelay::new(true);
        relay.on_line = Some(&mut hook);
        let outcome = spawn_compiler(&line, &env, &mut relay, None);
        drop(relay);
        assert_eq!(outcome.exit, 3);
        assert!(!outcome.signalled && !outcome.succeeded());
        assert_eq!(outcome.stderr, b"err1\nerr2\n");
        assert_eq!(outcome.stdout, b"out\n");
        assert_eq!(seen, vec![b"err1\n".to_vec(), b"err2\n".to_vec()]);

        let words = vec![OsString::from("-c"), OsString::from("kill -9 $$")];
        let line = CompileLine { programs: &sh, words: &words, extra: &[], extra_os: &[], cwd: None };
        let outcome = spawn_compiler(&line, &env, &mut DiagRelay::new(false), None);
        assert!(outcome.signalled);
        assert_eq!(outcome.exit, 137);

        let words = vec![OsString::from("-c"), OsString::from("cat")];
        let line = CompileLine { programs: &sh, words: &words, extra: &[], extra_os: &[], cwd: None };
        let outcome = spawn_compiler(&line, &env, &mut DiagRelay::new(true), Some(b"fed"));
        assert_eq!(outcome.stdout, b"fed");
    }

    #[test]
    fn compiles_after_a_failed_worker_forward_only_unseen_output() {
        let mut seen = Vec::new();
        let mut hook = |l: &[u8]| seen.push(l.to_vec());
        let mut relay = DiagRelay::new(true);
        // What the failed worker already streamed to Cargo.
        relay.stderr_line(b"warning: w\n");
        relay.stderr_line(b"{\"$message_type\":\"artifact\",\"emit\":\"metadata\"}\n");
        relay.stdout_bytes(b"o1");
        relay.rerun_after_pool();
        relay.on_line = Some(&mut hook);
        let sh = vec![PathBuf::from("/bin/sh")];
        let script = r#"printf o1o2; echo 'warning: w' >&2; echo '{"$message_type":"artifact","emit":"metadata"}' >&2; echo 'error: real' >&2; exit 1"#;
        let words = vec![OsString::from("-c"), OsString::from(script)];
        let line = CompileLine { programs: &sh, words: &words, extra: &[], extra_os: &[], cwd: None };
        let outcome = spawn_compiler(&line, &ConductorEnv::inherit(), &mut relay, None);
        drop(relay);
        assert_eq!(outcome.exit, 1, "the real compiler's exit code");
        assert!(!outcome.signalled);
        assert_eq!(seen, vec![b"error: real\n".to_vec()], "only unseen lines are forwarded");
        assert_eq!(outcome.stderr, b"warning: w\n{\"$message_type\":\"artifact\",\"emit\":\"metadata\"}\nerror: real\n", "the kept copy is whole");
        assert_eq!(outcome.stdout, b"o1o2");
    }
}

#[cfg(test)]
mod rsp_tests {
    use super::*;

    #[test]
    fn short_cmdline_is_not_spilled() {
        let prog = Path::new("rustc.exe");
        let a1 = OsString::from("--crate-name");
        let a2 = OsString::from("demo");
        let args = [a1.as_os_str(), a2.as_os_str()];
        let (out, guard) = spill_args_if_needed(prog, &[], &args, 1024);
        assert!(guard.paths.is_empty());
        assert_eq!(out, vec![a1, a2]);
    }

    #[test]
    fn long_cmdline_spills_preserving_order_existing_at_files_and_cleans_up() {
        let prog = Path::new("rustc.exe");
        let raw = [
            OsString::from("--cfg"),
            OsString::from(r#"feature="hello""#),
            OsString::from("@cargo-existing.rsp"),
            OsString::from("-L"),
            OsString::from(r"dependency=D:\Repos\whizzle\target\debug\deps"),
        ];
        let refs: Vec<&OsStr> = raw.iter().map(OsString::as_os_str).collect();
        let (out, guard) = spill_args_if_needed(prog, &[], &refs, 10);
        assert_eq!(out.len(), 3, "expected [@rsp1, @cargo-existing.rsp, @rsp2]");
        assert_eq!(out[1], OsString::from("@cargo-existing.rsp"));
        assert_eq!(guard.paths.len(), 2);
        let p0 = guard.paths[0].clone();
        let p1 = guard.paths[1].clone();
        assert_eq!(
            std::fs::read_to_string(&p0).unwrap(),
            "--cfg\nfeature=\"hello\"\n"
        );
        assert_eq!(
            std::fs::read_to_string(&p1).unwrap(),
            "-L\ndependency=D:\\Repos\\whizzle\\target\\debug\\deps\n"
        );
        drop(guard);
        assert!(!p0.exists());
        assert!(!p1.exists());
    }
}
