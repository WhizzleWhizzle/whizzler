//! Buffer diagnostics until publication. A speculative compile can be retried
//! by Cargo, so forwarding warnings early would print them twice.
use crate::pool::wire::CrewReply;
use crate::seams::DiagSink;
use serde_json::Value;

/// Only rustc's span-free linker output can survive an edit. A summary
/// consumes the warnings from this invocation, never another crate's.
pub(super) fn link_warning<'a>(msg: &'a Value, pending: &mut usize) -> Option<&'a str> {
    if msg["level"] != "warning" || !msg["spans"].as_array()?.is_empty()
        || (!msg["code"].is_null() && msg["code"]["code"] != "linker_messages")
    {
        return None;
    }
    if let Some(children) = msg.get("children") {
        for child in children.as_array()? {
            if !matches!(child["level"].as_str(), Some("note" | "help"))
                || !child["spans"].as_array()?.is_empty()
            {
                return None;
            }
        }
    }
    let text = msg["message"].as_str()?;
    if text.starts_with("linker stderr:") {
        *pending += 1;
    } else {
        let (n, tail) = text.split_once(' ')?;
        let expected = if *pending == 1 { "warning emitted" } else { "warnings emitted" };
        if *pending == 0 || tail != expected || n.parse::<usize>().ok()? != *pending {
            return None;
        }
        *pending = 0;
    }
    Some(text)
}

/// Cargo's automatic force-warn is silent unless the user requested the lint.
pub(super) fn has_silent_unused_extern(args: &[String]) -> bool {
    let mut silent = false;
    for (i, arg) in args.iter().enumerate() {
        let next = || args.get(i + 1).map(String::as_str);
        let json = if arg == "--json" { next() } else { arg.strip_prefix("--json=") };
        if json.is_some_and(|values| values.split(',').any(|v| v == "unused-externs-silent")) {
            silent = true;
        }
        let lint = match arg.as_str() {
            "-W" | "-D" | "-F" | "--warn" | "--deny" | "--forbid" => next(),
            _ => ["-W", "-D", "-F", "--warn=", "--deny=", "--forbid="]
                .into_iter().find_map(|prefix| arg.strip_prefix(prefix)),
        };
        if lint.is_some_and(|s| s.trim_start_matches('=').replace('-', "_") == "unused_crate_dependencies") {
            return false;
        }
    }
    silent
}

/// Keep original lines for Cargo and rendered warnings for direct edits.
#[derive(Default)]
pub(super) struct DeltaSink {
    pub(super) messages: Vec<Vec<u8>>,
    pub(super) diagnostics: usize,
    pub(super) first_diagnostic: Option<String>,
    pub(super) link_warnings: Vec<String>,
    pub(super) link_lines: Vec<Vec<u8>>,
    pending: usize,
    pub(super) last_trace: Option<String>,
    pub(super) artifact_lines: Vec<Vec<u8>>,
    echo_trace: bool,
    silent_unused_extern: bool,
}

impl DeltaSink {
    pub(super) fn new(echo_trace: bool) -> Self {
        Self {
            echo_trace,
            ..Self::default()
        }
    }

    pub(super) fn with_options(echo_trace: bool, silent_unused_extern: bool) -> Self {
        Self { silent_unused_extern, ..Self::new(echo_trace) }
    }

    pub(super) fn checked_reply(
        &self,
        krate: &str,
        outcome: Result<(CrewReply, Option<String>), Option<String>>,
    ) -> Result<CrewReply, String> {
        if self.diagnostics > 0 {
            let first = self.first_diagnostic.as_deref().unwrap_or("unknown");
            return Err(format!("{krate} reported diagnostics ({first})"));
        }
        if !self.messages.is_empty() {
            return Err(format!("{krate} has diagnostics to show"));
        }
        match outcome {
            Ok((reply, _)) if reply.exit_code == 0 && reply.delta_hit => Ok(reply),
            Ok((_, detail)) => Err(detail.or_else(|| self.last_trace.clone())
                .unwrap_or_else(|| format!("{krate} did not compile as a delta"))),
            Err(detail) => Err(detail.unwrap_or_else(|| "the compile pool is unavailable".into())),
        }
    }

    fn record_link_warning(&mut self, line: &[u8], rendered: String) {
        self.link_warnings.push(rendered);
        self.link_lines.push(line.to_vec());
    }

    fn accept_json(&mut self, obj: &Value, line: &[u8]) -> bool {
        let kind = obj["$message_type"].as_str();
        let reason = obj["reason"].as_str();
        let msg = match (kind, reason) {
            (Some("diagnostic"), None) => obj,
            (None, Some("compiler-message")) => &obj["message"],
            _ if obj.get("level").is_some() || obj.get("message").is_some() => return false,
            (Some("artifact" | "artifact_notification"), None) => {
                self.artifact_lines.push(line.to_vec());
                return true;
            }
            (Some("future_incompat"), None) => {
                return obj.get("future_incompat_report")
                    .is_none_or(|r| r.as_array().is_some_and(Vec::is_empty));
            }
            (None | Some("unused_extern"), None) => {
                return obj["unused_extern_names"].as_array()
                    .is_some_and(|names| self.silent_unused_extern || names.is_empty());
            }
            (None, Some("compiler-artifact" | "build-script-executed")) => return true,
            (None, Some("build-finished")) => return obj["success"].as_bool() == Some(true),
            _ => return false,
        };
        if let Some(text) = link_warning(msg, &mut self.pending) {
            let rendered = msg["rendered"].as_str().filter(|s| !s.trim().is_empty())
                .map_or_else(|| format!("warning: {text}"), str::to_owned);
            self.record_link_warning(line, rendered);
        } else if matches!(msg["level"].as_str(), Some("warning" | "note" | "help" | "failure-note")) {
            self.messages.push(line.to_vec());
        } else {
            return false;
        }
        true
    }
}

impl DiagSink for DeltaSink {
    fn stderr_line(&mut self, line: &[u8]) {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with("[whizzler-delta]") {
            self.last_trace = Some(
                trimmed
                    .trim_start_matches("[whizzler-delta]")
                    .trim()
                    .to_string(),
            );
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if trimmed.starts_with("[whizzler") || trimmed.starts_with("[wz-") {
            if self.echo_trace {
                eprintln!("{trimmed}");
            }
            return;
        }
        if let Ok(obj @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
            if self.accept_json(&obj, line) {
                return;
            }
        } else if trimmed.starts_with("ld: warning:") || trimmed.starts_with("clang: warning:") {
            self.record_link_warning(line, trimmed.to_owned());
            return;
        } else if ["warning:", "note:", "help:"].iter().any(|&prefix| trimmed.starts_with(prefix)) {
            self.messages.push(line.to_vec());
            return;
        }
        self.diagnostics += 1;
        self.first_diagnostic.get_or_insert_with(|| trimmed.chars().take(160).collect());
    }

    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn reply(hit: bool, exit: i32) -> CrewReply {
        CrewReply { ok: exit == 0, exit_code: exit, compile_ms: 1.0, delta_hit: hit }
    }

    #[test]
    fn unused_extern_records_require_silent_json_and_no_explicit_lint() {
        let row = br#"{"$message_type":"unused_extern","lint_level":"force-warn","unused_extern_names":["crossbeam_channel"]}"#;
        for (flags, accepted) in [
            ("--json=artifacts,unused-externs-silent --force-warn=unused_crate_dependencies", true),
            ("--json unused-externs-silent,artifacts --force-warn unused_crate_dependencies", true),
            ("--json=artifacts --force-warn=unused_crate_dependencies", false),
            ("--json=unused-externs-silent -W unused-crate-dependencies", false),
            ("-Dunused_crate_dependencies --json=unused-externs-silent", false),
            ("--json unused-externs-silent -Funused-crate-dependencies", false),
            ("--warn=unused-crate-dependencies --json=unused-externs-silent", false),
            ("--json=unused-externs-silent --deny unused_crate_dependencies", false),
        ] {
            let args: Vec<_> = flags.split_whitespace().map(String::from).collect();
            let mut sink = DeltaSink::with_options(false, has_silent_unused_extern(&args));
            sink.stderr_line(row);
            assert_eq!(sink.checked_reply("cli", Ok((reply(true, 0), None))).is_ok(), accepted, "{flags}");
        }
        let mut sink = DeltaSink::with_options(false, true);
        sink.stderr_line(br#"{"unused_extern_names":["crossbeam_channel"]}"#);
        assert_eq!(sink.diagnostics, 0);
        sink.stderr_line(br#"{"$message_type":"unused_extern","unused_extern_names":null}"#);
        assert_eq!(sink.diagnostics, 1);
    }

    #[test]
    fn linker_output_is_buffered_until_a_clean_hit() {
        let mut sink = DeltaSink::default();
        for line in [
            "ld: warning: __eh_frame section too large\n",
            "clang: warning: deployment target\n",
            r#"{"$message_type":"artifact_notification","artifact":"nsh","emit":"link"}"#,
            r#"{"$message_type":"unused_extern","unused_extern_names":[]}"#,
            r#"{"$message_type":"future_incompat","future_incompat_report":[]}"#,
            r#"{"reason":"compiler-artifact","package_id":"nsh"}"#,
            r#"{"reason":"build-finished","success":true}"#,
            r#"{"$message_type":"diagnostic","level":"warning","spans":[],"message":"linker stderr: ld: warning: x","rendered":"warning: linker stderr: ld: warning: x\n"}"#,
            r#"{"$message_type":"diagnostic","level":"warning","spans":[],"message":"1 warning emitted"}"#,
        ] {
            sink.stderr_line(line.as_bytes());
        }
        assert!(sink.checked_reply("nsh", Ok((reply(true, 0), None))).is_ok());
        assert!(sink.checked_reply("nsh", Ok((reply(false, 0), None))).is_err());
        assert!(sink.checked_reply("nsh", Ok((reply(true, 1), None))).is_err());
        assert_eq!(sink.link_warnings.len(), 4);
        assert_eq!(sink.link_warnings[2], "warning: linker stderr: ld: warning: x\n");
        assert_eq!(sink.link_warnings[3], "warning: 1 warning emitted");
        assert_eq!(sink.link_lines[0], b"ld: warning: __eh_frame section too large\n");
        assert_eq!(sink.artifact_lines.len(), 1);
    }

    #[test]
    fn source_warnings_and_unmatched_summaries_refuse_even_a_hit() {
        for msg in [
            json!({"level":"warning","spans":[],"message":"unused variable"}),
            json!({"level":"warning","spans":[{}],"message":"linker stderr: x"}),
            json!({"level":"warning","spans":[],"message":"1 warning emitted"}),
            json!({"level":"error","spans":[],"message":"linker stderr: x"}),
        ] {
            let mut sink = DeltaSink::default();
            let row = json!({"reason":"compiler-message","message":msg});
            sink.stderr_line(row.to_string().as_bytes());
            assert!(sink.checked_reply("nsh", Ok((reply(true, 0), None))).is_err());
            assert!(sink.link_warnings.is_empty());
        }
    }

    #[test]
    fn first_error_survives_other_messages_and_truncates_at_a_character_boundary() {
        let mut sink = DeltaSink::default();
        sink.stderr_line(format!("ld: error: {}", "λ".repeat(200)).as_bytes());
        sink.stderr_line(b"error: link failed");
        sink.stderr_line(b"warning: unused variable");
        assert_eq!(sink.diagnostics, 2);
        let expected: String = format!("ld: error: {}", "λ".repeat(149));
        assert_eq!(sink.first_diagnostic.as_ref(), Some(&expected));
        assert_eq!(
            sink.checked_reply("nsh", Ok((reply(false, 1), None))).err(),
            Some(format!("nsh reported diagnostics ({expected})"))
        );
    }
}
