//! Persistent `whizzlerd-v2` targeted-check dispatch and shared analysis diagnostic
//! collection (reused by `clippy.rs`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::pool::berth::inode_stamp;
use crate::pool::wire::CrewOrder;
use crate::pool::{CrewJob, crew_env, muster_daemon_for_plugin, run_job_with_detail};
use crate::rustcwrap::invocation::drop_incremental;
use crate::seams::{BuildPlan, Ctx, DiagSink};
use crate::toolfacts::cargo_layout::canonical_clean;

use super::is_forbidden_recorded_env;

/// One rendered compiler/Clippy warning tagged with its owning unit and optional single file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RecordedWarning {
    pub unit_key: String,
    pub file: Option<PathBuf>,
    pub rendered: String,
}

/// Recorded unit invocation loaded from `<rmeta>.wz-analysis`.
#[derive(Clone, Debug)]
pub(super) struct RecordedUnit {
    pub meta_sha: String,
    pub cwd: PathBuf,
    pub crate_name: String,
    pub args: Vec<String>,
    pub flags: Vec<String>,
    pub tools: Vec<PathBuf>,
    pub env: Vec<(String, String)>,
    pub extra: Vec<(String, Option<String>)>,
    pub externs: Vec<(String, PathBuf, String)>,
}

impl RecordedUnit {
    pub(super) fn load(rmeta: &Path) -> Option<Self> {
        let raw = fs::read(rmeta.with_extension("wz-analysis")).ok()?;
        let job: Value = serde_json::from_slice(&raw).ok()?;
        let meta_sha = job.get("meta")?.as_str()?.to_owned();
        let cwd = PathBuf::from(job.get("cwd")?.as_str()?);
        let args: Vec<String> = serde_json::from_value(job.get("args")?.clone()).ok()?;
        let flags: Vec<String> = serde_json::from_value(job.get("flags")?.clone()).ok()?;
        let tools: Vec<PathBuf> = serde_json::from_value(job.get("tools")?.clone()).ok()?;
        let extra: Vec<(String, Option<String>)> =
            serde_json::from_value(job.get("extra")?.clone()).ok()?;
        let crate_name = job
            .get("crate_name")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                args.windows(2)
                    .find(|w| w[0] == "--crate-name")
                    .map(|w| w[1].clone())
            })
            .unwrap_or_else(|| "unit".to_owned());

        let mut env = Vec::new();
        for (key, val) in job.get("env")?.as_object()? {
            if is_forbidden_recorded_env(key) {
                return None;
            }
            env.push((key.clone(), val.as_str()?.to_owned()));
        }

        let mut externs = Vec::new();
        if let Some(arr) = job.get("externs").and_then(Value::as_array) {
            for item in arr {
                let tuple = item.as_array()?;
                if tuple.len() != 3 {
                    return None;
                }
                externs.push((
                    tuple[0].as_str()?.to_owned(),
                    PathBuf::from(tuple[1].as_str()?),
                    tuple[2].as_str()?.to_owned(),
                ));
            }
        }

        Some(Self {
            meta_sha,
            cwd,
            crate_name,
            args,
            flags,
            tools,
            env,
            extra,
            externs,
        })
    }

    /// True when every recorded `--extern` `.rmeta`/`.rlib`/`.dylib` still exists with
    /// its exact baseline `inode_stamp`.
    pub(super) fn externs_intact(&self) -> bool {
        self.externs
            .iter()
            .all(|(_, path, stamp)| stamp != "missing" && path.is_file() && inode_stamp(path) == *stamp)
    }

    /// True when `args` or `flags` carry any `-Z` unstable compiler option.
    pub(super) fn has_unstable_z_flag(&self) -> bool {
        self.args
            .iter()
            .chain(self.flags.iter())
            .any(|w| w == "-Z" || w.starts_with("-Z"))
    }

    /// Reconstructs the child compiler environment for this unit without wrapper markers
    /// and without ever injecting `RUSTC_BOOTSTRAP` on stable toolchains.
    pub(super) fn build_env(&self, plan: &BuildPlan, extra_env: &[(String, String)]) -> Option<ConductorEnv> {
        let mut env = plan.env.clone();
        for var in [
            names::TREE_COLD,
            names::TREE_FRESH,
            names::DELTA,
            names::DELTA_BASELINE,
            names::ROLE_WRAPPER,
            names::RUSTC_WRAPPER,
            names::RUSTC_WORKSPACE_WRAPPER,
        ] {
            env.remove(var);
        }
        let user_bootstrap = plan.env.present_value(names::RUSTC_BOOTSTRAP).is_some();
        for (key, val) in self.env.iter().chain(extra_env.iter()) {
            if is_forbidden_recorded_env(key) {
                continue;
            }
            if !plan.nightly_ok && !user_bootstrap && key == names::RUSTC_BOOTSTRAP {
                return None;
            }
            env.set(key, val);
        }
        if !plan.nightly_ok && !user_bootstrap {
            env.remove(names::RUSTC_BOOTSTRAP);
        }
        Some(env)
    }
}

/// Result of running one dirty unit through `whizzlerd-v2` targeted check or `clippy-driver`.
pub(super) enum CheckOutcome {
    Passed {
        warnings: Vec<RecordedWarning>,
        compile_ms: f64,
    },
    Failed {
        exit_code: i32,
        rendered: Vec<String>,
        compile_ms: f64,
    },
    Fallback(String),
}

/// Collects rendered warnings and errors from rustc/clippy JSON or plain stderr streams.
pub(super) struct AnalysisDiagSink {
    unit_key: String,
    tree_top: PathBuf,
    seen: HashSet<String>,
    pub warnings: Vec<RecordedWarning>,
    pub rendered_all: Vec<String>,
}

impl AnalysisDiagSink {
    pub(super) fn new(unit_key: String, tree_top: PathBuf) -> Self {
        Self {
            unit_key,
            tree_top,
            seen: HashSet::new(),
            warnings: Vec::new(),
            rendered_all: Vec::new(),
        }
    }

    pub(super) fn feed_bytes(&mut self, stderr: &[u8]) {
        for line in stderr.split_inclusive(|b| *b == b'\n') {
            self.stderr_line(line);
        }
    }

    fn push_rendered(&mut self, rendered: String) {
        if self.seen.insert(rendered.clone()) {
            self.rendered_all.push(rendered);
        }
    }

    fn single_span_file(&self, msg: &Value) -> Option<PathBuf> {
        let spans = msg.get("spans")?.as_array()?;
        if spans.is_empty() {
            return None;
        }
        let mut resolved: Option<PathBuf> = None;
        for span in spans {
            let raw = span.get("file_name")?.as_str()?;
            let path = canonical_clean(&self.tree_top.join(raw));
            match &resolved {
                None => resolved = Some(path),
                Some(prev) if *prev == path => {}
                Some(_) => return None,
            }
        }
        resolved
    }
}

impl DiagSink for AnalysisDiagSink {
    fn stderr_line(&mut self, line: &[u8]) {
        let text = String::from_utf8_lossy(line);
        let trimmed = text.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("[whizzler")
            || trimmed.starts_with("[wz-")
        {
            return;
        }
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
            let msg_type = obj.get("$message_type").and_then(Value::as_str);
            if matches!(msg_type, Some("artifact" | "future_incompat")) {
                return;
            }
            if obj
                .get("unused_extern_names")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty)
                || obj
                    .get("future_incompat_report")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
            {
                return;
            }
            let level = obj.get("level").and_then(Value::as_str);
            let message = obj.get("message").and_then(Value::as_str).unwrap_or("");
            let spans_empty = obj
                .get("spans")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty);
            let code_none = obj.get("code").is_none_or(Value::is_null);
            if level == Some("warning")
                && spans_empty
                && code_none
                && (message.ends_with("warning emitted") || message.ends_with("warnings emitted"))
            {
                return;
            }
            if let Some(rendered) = obj.get("rendered").and_then(Value::as_str) {
                if !rendered.is_empty() {
                    let owned = rendered.to_owned();
                    if level == Some("warning") {
                        let val = Value::Object(obj);
                        let file = self.single_span_file(&val);
                        if self.seen.insert(owned.clone()) {
                            self.warnings.push(RecordedWarning {
                                unit_key: self.unit_key.clone(),
                                file,
                                rendered: owned.clone(),
                            });
                            self.rendered_all.push(owned);
                        }
                    } else {
                        self.push_rendered(owned);
                    }
                }
                return;
            }
        }
        let is_plain_warning = trimmed.starts_with("warning:");
        let mut plain = text.into_owned();
        if !plain.ends_with('\n') {
            plain.push('\n');
        }
        if is_plain_warning && self.seen.insert(plain.clone()) {
            self.warnings.push(RecordedWarning {
                unit_key: self.unit_key.clone(),
                file: None,
                rendered: plain.clone(),
            });
            self.rendered_all.push(plain);
        } else {
            self.push_rendered(plain);
        }
    }

    fn stdout_bytes(&mut self, _bytes: &[u8]) {}
}

pub(super) fn ensure_sysroot_arg(args: &mut Vec<String>, rustc: &Path) {
    if args.iter().any(|a| a == "--sysroot" || a.starts_with("--sysroot=")) {
        return;
    }
    let Some(root) = rustc.parent().and_then(Path::parent) else {
        return;
    };
    if root.join("lib").join("rustlib").is_dir()
        && let Some(text) = root.to_str()
    {
        args.push("--sysroot".to_owned());
        args.push(text.to_owned());
    }
}

/// Dispatches a body-only `whizzler check` unit directly to the persistent `whizzlerd-v2`
/// daemon with `targeted_check: true` (zero Cargo startup, zero `.rmeta`/`.o` writes).
pub(super) fn run_targeted_check(
    ctx: &Ctx,
    plan: &BuildPlan,
    rmeta: &Path,
    unit_key: &str,
    extra_env: &[(String, String)],
    changed_files: &[PathBuf],
    tree_top: &Path,
) -> CheckOutcome {
    if ctx.knobs.pool_off {
        return CheckOutcome::Fallback("compile pool disabled".to_owned());
    }
    let Some(plugin) = plan.plugin.as_deref() else {
        return CheckOutcome::Fallback("no backend plugin".to_owned());
    };
    // Uses `seek_whizzlerd_for_plugin` internally and verifies the daemon loads `plugin`.
    if muster_daemon_for_plugin(
        ctx.knobs.pool_exe.as_deref(),
        &ctx.self_exe,
        &ctx.home,
        plugin,
        &plan.engine_id,
    )
    .is_none()
    {
        return CheckOutcome::Fallback("matching whizzlerd-v2 daemon unavailable".to_owned());
    }
    let Some(unit) = RecordedUnit::load(rmeta) else {
        return CheckOutcome::Fallback("missing or unreadable .wz-analysis unit record".to_owned());
    };
    if canonical_clean(&unit.cwd) != canonical_clean(&plan.ctx_cwd) {
        return CheckOutcome::Fallback("unit cwd mismatch".to_owned());
    }
    let Ok((digest, _)) = whizzler_depot::digest_file(rmeta) else {
        return CheckOutcome::Fallback("baseline .rmeta missing".to_owned());
    };
    if digest.as_str() != unit.meta_sha {
        return CheckOutcome::Fallback("baseline .rmeta digest changed".to_owned());
    }
    if unit.tools.as_slice() != [plan.rustc.clone()] {
        return CheckOutcome::Fallback("unit compiler mismatch".to_owned());
    }
    if !unit.externs_intact() {
        return CheckOutcome::Fallback("extern dependency changed or missing".to_owned());
    }
    if !plan.nightly_ok && unit.has_unstable_z_flag() {
        return CheckOutcome::Fallback("unstable -Z flag disallowed on stable check".to_owned());
    }
    let Some(env) = unit.build_env(plan, extra_env) else {
        return CheckOutcome::Fallback("environment incompatible with stable targeted check".to_owned());
    };

    let raw_args: Vec<String> = unit
        .args
        .iter()
        .chain(unit.flags.iter())
        .cloned()
        .collect();
    let mut args = drop_incremental(&raw_args);
    ensure_sysroot_arg(&mut args, &plan.rustc);

    let canonical_changed: Vec<PathBuf> = changed_files
        .iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
        .collect();
    if canonical_changed.is_empty() {
        return CheckOutcome::Fallback("empty changed_files".to_owned());
    }

    let order = CrewOrder {
        cwd: plan.ctx_cwd.clone(),
        args,
        env: crew_env(&env),
        changed_files: canonical_changed,
        strip_incremental: Some(true),
        targeted_check: true,
        ..CrewOrder::default()
    };
    let claimed = plan.env.present_value(names::CACHE_ROOT).map(PathBuf::from);
    let job = CrewJob {
        home: &ctx.home,
        self_exe: &ctx.self_exe,
        explicit_exe: ctx.knobs.pool_exe.as_deref(),
        berths: ctx.knobs.pool_size,
        rustc: &plan.rustc,
        engine_id: &plan.engine_id,
        plugin,
        claimed_root: claimed.as_deref(),
        krate: &unit.crate_name,
        env: &env,
        order,
    };

    let mut sink = AnalysisDiagSink::new(unit_key.to_owned(), tree_top.to_path_buf());
    match run_job_with_detail(&job, &mut sink) {
        Ok((reply, detail)) => {
            if !reply.delta_hit || detail.is_some() {
                return CheckOutcome::Fallback(
                    detail.unwrap_or_else(|| "daemon requested fallback".to_owned()),
                );
            }
            if reply.ok && reply.exit_code == 0 {
                CheckOutcome::Passed {
                    warnings: sink.warnings,
                    compile_ms: reply.compile_ms,
                }
            } else if sink.rendered_all.is_empty() {
                CheckOutcome::Fallback("daemon exited non-zero without diagnostics".to_owned())
            } else {
                CheckOutcome::Failed {
                    exit_code: if reply.exit_code > 0 { reply.exit_code } else { 1 },
                    rendered: sink.rendered_all,
                    compile_ms: reply.compile_ms,
                }
            }
        }
        Err(why) => CheckOutcome::Fallback(why.unwrap_or_else(|| "daemon unavailable".to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_sink_parses_json_warnings_errors_and_skips_summaries() {
        let mut sink = AnalysisDiagSink::new("pkg|core|lib".to_owned(), PathBuf::from("/ws"));
        let stream = concat!(
            "{\"$message_type\":\"artifact\",\"artifact\":\"/t/a.rmeta\",\"emit\":\"metadata\"}\n",
            "{\"$message_type\":\"diagnostic\",\"level\":\"warning\",\"message\":\"unused variable: `x`\",\"code\":{\"code\":\"unused_variables\"},\"spans\":[{\"file_name\":\"core/src/lib.rs\"}],\"rendered\":\"warning: unused variable: `x`\\n\"}\n",
            "{\"$message_type\":\"diagnostic\",\"level\":\"warning\",\"message\":\"1 warning emitted\",\"code\":null,\"spans\":[],\"rendered\":\"warning: 1 warning emitted\\n\\n\"}\n",
            "{\"$message_type\":\"diagnostic\",\"level\":\"error\",\"message\":\"mismatched types\",\"code\":{\"code\":\"E0308\"},\"spans\":[{\"file_name\":\"core/src/lib.rs\"}],\"rendered\":\"error[E0308]: mismatched types\\n\"}\n",
        );
        sink.feed_bytes(stream.as_bytes());
        assert_eq!(sink.warnings.len(), 1);
        assert_eq!(sink.warnings[0].rendered, "warning: unused variable: `x`\n");
        assert_eq!(sink.warnings[0].file, Some(PathBuf::from("/ws/core/src/lib.rs")));
        assert_eq!(sink.rendered_all.len(), 2);
        assert!(sink.rendered_all[1].contains("E0308"));
    }
}
