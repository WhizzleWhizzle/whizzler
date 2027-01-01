//! Collect the foreground listing without changing the invocation used for keys or retries.

use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::SystemTime;

use serde_json::Value;

use crate::envplan::child::ConductorEnv;
use crate::seams::{BuildPlan, Ctx, RunCode};
use crate::voice::lines;

// A test or program can leave descendants holding stdout open after Cargo exits.
pub(super) fn compile_only(subcommand: &str, words: &[OsString]) -> bool {
    matches!(subcommand, "build" | "b" | "check" | "c" | "clippy")
        || (matches!(subcommand, "test" | "t" | "bench") && super::plan::has_flag(words, &["--no-run"]))
}

fn diagnostic_format(words: &[OsString], env: &ConductorEnv, tty: bool) -> &'static str {
    let color = super::plan::option_values(words, "--color", None).pop();
    let ansi = match color.as_deref().or_else(|| env.text("CARGO_TERM_COLOR")) {
        Some("always") => true,
        Some("never") => false,
        _ => tty && env.present_value("NO_COLOR").is_none(),
    };
    if ansi { "--message-format=json-diagnostic-rendered-ansi" } else { "--message-format=json" }
}

pub(super) enum Capture {
    /// Keep the normal lister for invocations whose output belongs to the caller.
    Skipped,
    /// Never consume a partial stream or retry it by running Cargo in the background.
    Incomplete,
    Ready(Listing),
}

impl Capture {
    pub(super) fn listing_bytes(&self) -> Option<&[u8]> {
        match self {
            Capture::Ready(listing) => Some(listing.bytes.as_slice()),
            Capture::Skipped | Capture::Incomplete => None,
        }
    }
}

pub(super) struct Listing {
    pub path: PathBuf,
    pub bytes: Vec<u8>,
    pub started: SystemTime,
    pub finished: SystemTime,
}

impl Drop for Listing {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn format_position(words: &[OsString]) -> Option<usize> {
    for (i, word) in words.iter().enumerate() {
        if word == "--" {
            return Some(i);
        }
        if word == "--message-format" || word.as_encoded_bytes().starts_with(b"--message-format=") {
            return None;
        }
    }
    Some(words.len())
}

pub(super) fn run(ctx: &Ctx, plan: &BuildPlan, tmp: &Path, enabled: bool) -> (RunCode, Capture) {
    let words = &plan.cargo_words;
    let inherited = || super::hand_to_cargo(ctx, &plan.cargo, words, &plan.env);
    let Some(at) = format_position(words).filter(|_| enabled) else {
        return (inherited(), Capture::Skipped);
    };
    // RunDir is removed before post-build recording. This file must outlive it.
    let path = tmp.join(format!("wz-listing-{}.jsonl", crate::session::mint_token_hex()));
    let Ok(file) = whizzler_depot::mint_owner_file(&path) else {
        return (inherited(), Capture::Incomplete);
    };
    let started = SystemTime::now();
    let mut listing = Listing { path, bytes: Vec::new(), started, finished: started };
    let mut cmd = Command::new(&plan.cargo);
    let format = diagnostic_format(words, &plan.env, io::stderr().is_terminal());
    cmd.args(&words[..at]).arg(format).args(&words[at..]);
    plan.env.apply(&mut cmd);
    match run_piped(&mut cmd, BufWriter::new(file)) {
        Ok((status, complete)) => {
            listing.finished = SystemTime::now();
            let capture = if complete
                && let Ok(bytes) = std::fs::read(&listing.path)
            {
                // Our internal JSON format suppresses Cargo's --no-run summary.
                if status.success() && matches!(plan.subcommand.as_str(), "test" | "t" | "bench")
                    && !super::plan::quiet_of(words)
                {
                    report_harnesses(&bytes, &plan.ctx_cwd, &mut io::stderr().lock());
                }
                listing.bytes = bytes;
                Capture::Ready(listing)
            } else {
                Capture::Incomplete
            };
            (RunCode::from_child_exit(status), capture)
        }
        Err(e) => {
            ctx.voice.say_error(&lines::spawn_failed(&plan.cargo, &e.to_string()));
            (RunCode::TOOL_MISSING, Capture::Incomplete)
        }
    }
}

fn report_harnesses(bytes: &[u8], cwd: &Path, err: &mut impl Write) {
    for line in bytes.split(|b| *b == b'\n') {
        let Ok(msg) = serde_json::from_slice::<Value>(line) else { continue };
        if msg["reason"] != "compiler-artifact" || msg["profile"]["test"] != true {
            continue;
        }
        let (Some(exe), Some(src)) = (msg["executable"].as_str(), msg["target"]["src_path"].as_str()) else {
            continue;
        };
        let kind = match msg["target"]["kind"][0].as_str() {
            Some("test") => "tests",
            Some("bench") => "benches",
            _ => "unittests",
        };
        let relative = |path: &Path| path.strip_prefix(cwd).unwrap_or(path).display().to_string();
        let _ = writeln!(err, "  Executable {kind} {} ({})", relative(Path::new(src)), relative(Path::new(exe)));
    }
}

fn run_piped(cmd: &mut Command, mut listing: impl Write) -> io::Result<(ExitStatus, bool)> {
    let mut child = cmd.stdout(Stdio::piped()).spawn()?;
    let stdout = child.stdout.take().expect("piped Cargo stdout");
    let complete = tee(BufReader::new(stdout), &mut listing, &mut io::stdout(), &mut io::stderr());
    child.wait().map(|status| (status, complete))
}

fn tee(mut input: impl BufRead, listing: &mut impl Write, out: &mut impl Write, err: &mut impl Write) -> bool {
    let mut line = Vec::new();
    let mut valid = true;
    let mut artifact = false;
    loop {
        line.clear();
        match input.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return false,
            Ok(_) => {}
        }
        let message = serde_json::from_slice::<Value>(&line).unwrap_or(Value::Null);
        let reason = message.get("reason").and_then(Value::as_str);
        match reason {
            Some("compiler-artifact") => artifact = true,
            Some("build-script-executed" | "build-finished") => {}
            Some("compiler-message") => {
                // Keep the entire record for hot edit while showing the diagnostic immediately.
                if let Some(text) = message.pointer("/message/rendered").and_then(Value::as_str) {
                    let _ = err.write_all(text.as_bytes());
                    let _ = err.flush();
                }
            }
            _ => {
                let _ = out.write_all(&line);
                let _ = out.flush();
                continue;
            }
        }
        // Keep draining after disk errors. A failed cache write must not give Cargo SIGPIPE.
        if valid && listing.write_all(&line).is_err() {
            valid = false;
        }
        if reason == Some("build-finished") {
            // No program or harness runs here. Forward trailing bytes verbatim.
            if io::copy(&mut input, out).is_err() {
                let _ = io::copy(&mut input, &mut io::sink());
                return false;
            }
            let _ = out.flush();
            return valid && artifact && listing.flush().is_ok()
                && message.get("success").and_then(Value::as_bool) == Some(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executing_commands_never_pipe_stdout() {
        for verb in ["test", "t", "bench"] {
            assert!(!compile_only(verb, &[]));
            assert!(!compile_only(verb, &["--".into(), "--no-run".into()]));
            assert!(compile_only(verb, &["--no-run".into()]));
        }
        for verb in ["run", "r", "install", "custom"] {
            assert!(!compile_only(verb, &["--no-run".into()]));
        }
        for verb in ["build", "b", "check", "c", "clippy"] {
            assert!(compile_only(verb, &[]));
        }
    }

    #[test]
    fn diagnostics_use_cargo_color_before_runner_arguments() {
        let plain = "--message-format=json";
        let ansi = "--message-format=json-diagnostic-rendered-ansi";
        let mut env = ConductorEnv::default();
        assert_eq!(diagnostic_format(&[], &env, false), plain);
        assert_eq!(diagnostic_format(&[], &env, true), ansi);
        env.set("CARGO_TERM_COLOR", "always");
        assert_eq!(diagnostic_format(&["--".into(), "--color=never".into()], &env, false), ansi);
        assert_eq!(diagnostic_format(&["--color=never".into()], &env, true), plain);
        assert_eq!(diagnostic_format(&["--color=auto".into()], &env, false), plain);
        env.set("CARGO_TERM_COLOR", "never");
        assert_eq!(diagnostic_format(&[], &env, true), plain);
        assert_eq!(diagnostic_format(&["--color".into(), "always".into()], &env, false), ansi);
    }

    #[test]
    fn source_warning_is_saved_and_flushed_even_before_build_finished() {
        let warning = serde_json::json!({
            "reason": "compiler-message",
            "message": {"level": "warning", "spans": [{"file_name": "src/lib.rs"}],
                        "message": "unused variable", "rendered": "warning: unused variable\n"}
        });
        let input = format!("{warning}\n");
        let mut err = BufWriter::new(Vec::new());
        let mut saved = Vec::new();
        assert!(!tee(input.as_bytes(), &mut saved, &mut io::sink(), &mut err));
        assert_eq!(saved, input.as_bytes());
        assert_eq!(err.get_ref().as_slice(), b"warning: unused variable\n");
    }

    #[test]
    fn rejected_capture_never_reaches_the_recorder() {
        use super::super::upkeep::finish_captured;

        assert!(!finish_captured(None, |names| assert!(names.is_none()), |_| panic!("rejected")));
        let empty = std::collections::BTreeSet::new();
        assert!(finish_captured(Some(&empty), |names| assert!(names.is_some()), |names| names.is_empty()));
    }

    #[test]
    fn respects_explicit_formats_and_runner_words() {
        let pos = |words: &[&str]| format_position(&words.iter().copied().map(OsString::from).collect::<Vec<_>>());
        assert_eq!(pos(&["build", "--offline"]), Some(2));
        assert_eq!(pos(&["b", "--message-format=json"]), None);
        assert_eq!(pos(&["build", "--message-format", "short"]), None);
        assert_eq!(pos(&["test", "--", "--message-format=json"]), Some(1));
    }

    #[test]
    fn raw_messages_and_user_streams_stay_separate() {
        let records = concat!(
            "{\"reason\":\"compiler-artifact\",\"fresh\":false}\r\n",
            "{\"reason\":\"compiler-artifact\",\"fresh\":true}\n",
            "{\"reason\":\"build-script-executed\"}\n",
            "{\"reason\":\"compiler-message\",\"message\":{\"rendered\":\"\\u001b[31merror\\n\"}}\n",
            "{\"reason\":\"build-finished\",\"success\":true}\n",
        );
        let before = b"plain\xff\n{\"other\":1}\n";
        let after = b"{\"reason\":\"compiler-artifact\"}\nno newline";
        let input = [before.as_slice(), records.as_bytes(), after.as_slice()].concat();
        let (mut saved, mut out, mut err) = (Vec::new(), Vec::new(), Vec::new());
        assert!(tee(&input[..], &mut saved, &mut out, &mut err));
        assert_eq!(saved, records.as_bytes());
        assert_eq!(out, [before.as_slice(), after.as_slice()].concat());
        assert_eq!(err, b"\x1b[31merror\n");
    }

    #[test]
    fn incomplete_or_failed_capture_never_becomes_a_listing() {
        let artifact = "{\"reason\":\"compiler-artifact\",\"fresh\":false}\n";
        for end in ["", "{\"reason\":\"build-finished\",\"success\":false}\n"] {
            let input = format!("{artifact}{end}");
            assert!(!tee(input.as_bytes(), &mut Vec::new(), &mut io::sink(), &mut io::sink()));
        }
        let input = format!("{artifact}still here\n{{\"reason\":\"build-finished\",\"success\":true}}\n");
        let mut out = Vec::new();
        let mut full: &mut [u8] = &mut [];
        assert!(!tee(input.as_bytes(), &mut full, &mut out, &mut io::sink()));
        assert_eq!(out, b"still here\n");
    }
}
