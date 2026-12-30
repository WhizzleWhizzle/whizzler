//! Direct Cargo-env-faithful `libtest` runner bypassing Cargo startup on warm test runs.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use toml_edit::{DocumentMut, Item};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::RunCode;

use super::graph::{FallbackReason, TestSelection};

pub(super) fn is_valued_cargo_test_flag(f: &str) -> bool {
    matches!(
        f,
        "-p" | "--package"
            | "--bin"
            | "--example"
            | "--test"
            | "--bench"
            | "--exclude"
            | "-F"
            | "--features"
            | "--manifest-path"
            | "--lockfile-path"
            | "--target"
            | "--target-dir"
            | "--profile"
            | "-j"
            | "--jobs"
            | "--color"
            | "--message-format"
            | "--config"
            | "-Z"
            | "-C"
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibtestArgs {
    pub passthrough: Vec<OsString>,
    pub has_exact: bool,
    pub has_list: bool,
    pub has_user_filter: bool,
    pub no_fail_fast: bool,
    pub raw_after_dd: Vec<OsString>,
}

pub fn parse_test_args(cargo_words: &[OsString]) -> LibtestArgs {
    let mut out = LibtestArgs::default();
    let start = usize::from(
        cargo_words
            .first()
            .is_some_and(|w| matches!(w.to_str(), Some("test" | "t"))),
    );
    let words = &cargo_words[start..];
    let split = words.iter().position(|w| w == "--").unwrap_or(words.len());
    let (before, after) = (
        &words[..split],
        if split < words.len() { &words[split + 1..] } else { &[] },
    );
    let mut i = 0;
    while i < before.len() {
        let Some(s) = before[i].to_str() else {
            out.has_user_filter = true;
            out.raw_after_dd.push(before[i].clone());
            i += 1;
            continue;
        };
        if s == "--no-fail-fast" {
            out.no_fail_fast = true;
        } else if is_valued_cargo_test_flag(s) {
            i += 2;
            continue;
        } else if !s.starts_with('-') {
            out.has_user_filter = true;
            out.raw_after_dd.push(before[i].clone());
        }
        i += 1;
    }
    out.raw_after_dd.extend(after.iter().cloned());
    let mut j = 0;
    while j < after.len() {
        let arg = &after[j];
        let Some(s) = arg.to_str() else {
            out.has_user_filter = true;
            j += 1;
            continue;
        };
        let (name, inline) = match s.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v)),
            _ => (s, None),
        };
        match name {
            "--list" => out.has_list = true,
            "--exact" if inline.is_none() => {
                out.has_exact = true;
                out.passthrough.push(arg.clone());
            }
            "--bench" | "--help" | "-h" => out.has_user_filter = true,
            "--format" => {
                let val = if let Some(v) = inline {
                    Some(v)
                } else if let Some(n) = after.get(j + 1) {
                    j += 1;
                    n.to_str()
                } else {
                    None
                };
                if val == Some("pretty") {
                    out.passthrough.push(arg.clone());
                    if inline.is_none() {
                        out.passthrough.push(after[j].clone());
                    }
                } else {
                    out.has_user_filter = true;
                }
            }
            "--nocapture"
            | "--include-ignored"
            | "--show-output"
            | "--report-time"
            | "--shuffle"
            | "--ensure-time"
            | "--force-run-in-process"
                if inline.is_none() =>
            {
                out.passthrough.push(arg.clone());
            }
            "--ignored" | "--exclude-should-panic" | "--quiet" | "-q" if inline.is_none() => {
                // Subset filters or terse dot output cannot safely narrow or clear pinned failures.
                out.has_user_filter = true;
            }
            "--skip" => {
                out.has_user_filter = true;
                if inline.is_none() && after.get(j + 1).is_some() {
                    j += 1;
                }
            }
            "--test-threads" | "--color" | "--logfile" | "--shuffle-seed" | "-Z" => {
                if inline.is_some() {
                    out.passthrough.push(arg.clone());
                } else if let Some(n) = after.get(j + 1) {
                    out.passthrough.push(arg.clone());
                    out.passthrough.push(n.clone());
                    j += 1;
                } else {
                    out.has_user_filter = true;
                }
            }
            _ => out.has_user_filter = true,
        }
        j += 1;
    }
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedLibtestOutput {
    pub passed: BTreeSet<String>,
    pub failed: BTreeSet<String>,
    pub ignored: BTreeSet<String>,
}

#[derive(Default)]
pub struct LibtestParser {
    out: ParsedLibtestOutput,
    in_failures_list: bool,
}

fn strip_ansi(s: &str) -> Cow<'_, str> {
    if !s.contains('\x1b') {
        return Cow::Borrowed(s);
    }
    let (mut out, mut chars) = (String::with_capacity(s.len()), s.chars().peekable());
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for n in chars.by_ref() {
                if ('@'..='~').contains(&n) {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

impl LibtestParser {
    pub fn feed_line(&mut self, raw: &str) {
        let line = strip_ansi(raw.trim_end_matches(['\r', '\n']));
        if line == "failures:" {
            self.in_failures_list = true;
            return;
        }
        if self.in_failures_list {
            if let Some(n) = line.strip_prefix("    ")
                && !n.is_empty()
                && !n.chars().any(char::is_whitespace)
            {
                self.out.passed.remove(n);
                self.out.failed.insert(n.to_string());
                return;
            }
            self.in_failures_list = false;
        }
        if let Some(rest) = line.strip_prefix("test ")
            && let Some((raw_n, raw_s)) = rest.rsplit_once(" ... ")
        {
            let n = raw_n.strip_suffix(" - should panic").unwrap_or(raw_n).trim();
            if n.is_empty() || n.chars().any(char::is_whitespace) {
                return;
            }
            let s = raw_s.trim();
            if s == "ok" || s.starts_with("ok ") {
                if !self.out.failed.contains(n) {
                    self.out.passed.insert(n.to_string());
                }
            } else if s == "FAILED" || s.starts_with("FAILED ") {
                self.out.passed.remove(n);
                self.out.failed.insert(n.to_string());
            } else if s == "ignored" || s.starts_with("ignored,") || s.starts_with("ignored ") {
                self.out.ignored.insert(n.to_string());
            }
        }
    }

    pub fn finish(self) -> ParsedLibtestOutput {
        self.out
    }
}

#[derive(Clone, Debug)]
pub struct TestExecSpec {
    pub binary: PathBuf,
    pub package_dir: PathBuf,
    pub target_dir: PathBuf,
    pub profile_dir: PathBuf,
    pub workspace_root: Option<PathBuf>,
    pub cargo_bin: Option<PathBuf>,
    pub rustc_bin: Option<PathBuf>,
    pub host_triple: Option<String>,
    pub recipe_env: Vec<(String, String)>,
    pub extra_lib_dirs: Vec<PathBuf>,
    pub sibling_bins: BTreeMap<String, PathBuf>,
    pub base_env: ConductorEnv,
}

fn set_if_absent(env: &mut ConductorEnv, k: &str, v: &str) {
    if env.get(k).is_none() {
        env.set(k, v);
    }
}

fn pkg_item<'a>(pkg: &'a Item, ws: Option<&'a DocumentMut>, k: &str) -> Option<&'a Item> {
    let item = pkg.get(k)?;
    if item.get("workspace").and_then(Item::as_bool) == Some(true) {
        ws?.get("workspace")?.get("package")?.get(k)
    } else {
        Some(item)
    }
}

fn populate_from_manifest(env: &mut ConductorEnv, spec: &TestExecSpec) {
    let Some(doc) = std::fs::read_to_string(spec.package_dir.join("Cargo.toml"))
        .ok()
        .and_then(|t| t.parse::<DocumentMut>().ok())
    else {
        return;
    };
    let ws = spec
        .workspace_root
        .as_deref()
        .and_then(|r| std::fs::read_to_string(r.join("Cargo.toml")).ok())
        .and_then(|t| t.parse::<DocumentMut>().ok());
    let Some(pkg) = doc.get("package") else { return };
    let pkg_name = pkg.get("name").and_then(Item::as_str).unwrap_or_default();
    if !pkg_name.is_empty() {
        set_if_absent(env, names::CARGO_PKG_NAME, pkg_name);
    }
    let ver = pkg_item(pkg, ws.as_ref(), "version")
        .and_then(Item::as_str)
        .unwrap_or("0.0.0");
    set_if_absent(env, "CARGO_PKG_VERSION", ver);
    let base = ver.split_once('+').map_or(ver, |(b, _)| b);
    let (nums, pre) = base.split_once('-').unwrap_or((base, ""));
    let mut it = nums.split('.');
    for (k, v) in [
        ("CARGO_PKG_VERSION_MAJOR", it.next().unwrap_or("")),
        ("CARGO_PKG_VERSION_MINOR", it.next().unwrap_or("")),
        ("CARGO_PKG_VERSION_PATCH", it.next().unwrap_or("")),
        ("CARGO_PKG_VERSION_PRE", pre),
    ] {
        set_if_absent(env, k, v);
    }
    let authors = pkg_item(pkg, ws.as_ref(), "authors")
        .and_then(Item::as_array)
        .map(|a| {
            a.iter()
                .filter_map(toml_edit::Value::as_str)
                .collect::<Vec<_>>()
                .join(":")
        })
        .unwrap_or_default();
    set_if_absent(env, "CARGO_PKG_AUTHORS", &authors);
    for (f, var) in [
        ("description", "CARGO_PKG_DESCRIPTION"),
        ("homepage", "CARGO_PKG_HOMEPAGE"),
        ("repository", "CARGO_PKG_REPOSITORY"),
        ("license", "CARGO_PKG_LICENSE"),
        ("license-file", "CARGO_PKG_LICENSE_FILE"),
        ("readme", "CARGO_PKG_README"),
        ("rust-version", "CARGO_PKG_RUST_VERSION"),
    ] {
        set_if_absent(
            env,
            var,
            pkg_item(pkg, ws.as_ref(), f).and_then(Item::as_str).unwrap_or(""),
        );
    }
    for name in package_bin_names_from_doc(&doc, &spec.package_dir) {
        let key = format!("CARGO_BIN_EXE_{name}");
        let cand = spec
            .profile_dir
            .join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        if env.get(&key).is_none() && cand.is_file() {
            env.set(key, cand);
        }
    }
}

pub(super) fn package_bin_names(package_dir: &Path) -> BTreeSet<String> {
    let Some(doc) = std::fs::read_to_string(package_dir.join("Cargo.toml"))
        .ok()
        .and_then(|t| t.parse::<DocumentMut>().ok())
    else {
        return BTreeSet::new();
    };
    package_bin_names_from_doc(&doc, package_dir)
}

fn package_bin_names_from_doc(doc: &DocumentMut, package_dir: &Path) -> BTreeSet<String> {
    let mut bins: BTreeSet<String> = BTreeSet::new();
    if let Some(arr) = doc.get("bin").and_then(Item::as_array_of_tables) {
        for b in arr {
            if let Some(n) = b.get("name").and_then(Item::as_str) {
                bins.insert(n.to_string());
            }
        }
    }
    if let Some(pkg) = doc.get("package")
        && pkg.get("autobins").and_then(Item::as_bool) != Some(false)
    {
        if let Some(pkg_name) = pkg.get("name").and_then(Item::as_str)
            && !pkg_name.is_empty()
            && package_dir.join("src").join("main.rs").is_file()
        {
            bins.insert(pkg_name.to_string());
        }
        if let Ok(es) = std::fs::read_dir(package_dir.join("src").join("bin")) {
            for e in es.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "rs")
                    && let Some(s) = p.file_stem().and_then(|s| s.to_str())
                {
                    bins.insert(s.to_string());
                } else if p.is_dir()
                    && p.join("main.rs").is_file()
                    && let Some(s) = p.file_name().and_then(|s| s.to_str())
                {
                    bins.insert(s.to_string());
                }
            }
        }
    }
    bins
}

fn apply_dylib_paths(env: &mut ConductorEnv, spec: &TestExecSpec) {
    let mut dirs = vec![spec.profile_dir.join("deps"), spec.profile_dir.clone()];
    dirs.extend(spec.extra_lib_dirs.iter().cloned());
    if let Some(sr) = spec
        .rustc_bin
        .as_deref()
        .and_then(crate::rustcwrap::remap::rust_sysroot)
    {
        #[cfg(windows)]
        dirs.push(sr.join("bin"));
        dirs.push(sr.join("lib"));
        if let Some(h) = spec.host_triple.as_deref() {
            dirs.push(sr.join("lib").join("rustlib").join(h).join("lib"));
        }
    }
    let var = if cfg!(target_os = "macos") {
        names::DYLD_FALLBACK_LIBRARY_PATH
    } else if cfg!(windows) {
        names::PATH
    } else {
        "LD_LIBRARY_PATH"
    };
    let mut ordered: Vec<PathBuf> = Vec::new();
    let mut push_u = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !ordered.contains(&p) {
            ordered.push(p);
        }
    };
    for d in dirs {
        push_u(d);
    }
    if let Some(cur) = env.present_value(var) {
        for d in std::env::split_paths(cur) {
            push_u(d);
        }
    } else if cfg!(target_os = "macos") {
        if let Some(home) = env.present_value(names::USER_HOME) {
            push_u(Path::new(home).join("lib"));
        }
        push_u(PathBuf::from("/usr/local/lib"));
        push_u(PathBuf::from("/usr/lib"));
    }
    if let Ok(joined) = std::env::join_paths(&ordered) {
        env.set(var, joined);
    }
}

pub fn build_cargo_test_env(spec: &TestExecSpec) -> std::io::Result<ConductorEnv> {
    let mut env = spec.base_env.clone();
    env.drop_family(names::HANDOFF_FAMILY);
    env.drop_family("CARGO_PKG_");
    env.drop_family("CARGO_BIN_EXE_");
    for w in [
        names::RUSTC_WRAPPER,
        names::RUSTC_WORKSPACE_WRAPPER,
        names::RUSTDOC_WRAPPER,
        "CARGO_MANIFEST_DIR",
        "CARGO_MANIFEST_PATH",
        "CARGO_CRATE_NAME",
        "CARGO_TARGET_TMPDIR",
        "OUT_DIR",
    ] {
        env.remove(w);
    }
    for (k, v) in &spec.recipe_env {
        if !k.starts_with(names::HANDOFF_FAMILY)
            && !matches!(
                k.as_str(),
                names::RUSTC_WRAPPER | names::RUSTC_WORKSPACE_WRAPPER | names::RUSTDOC_WRAPPER
            )
        {
            env.set(k, v);
        }
    }
    env.set(names::CARGO_MANIFEST_DIR, &spec.package_dir);
    env.set("CARGO_MANIFEST_PATH", spec.package_dir.join("Cargo.toml"));
    populate_from_manifest(&mut env, spec);
    for (n, p) in &spec.sibling_bins {
        env.set(format!("CARGO_BIN_EXE_{n}"), p);
    }
    if let Some(cargo) = &spec.cargo_bin {
        env.set(names::CARGO, cargo);
    }
    let pkg = env
        .text(names::CARGO_PKG_NAME)
        .map(str::to_string)
        .or_else(|| spec.package_dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "pkg".into());
    let tmp = env
        .present_value("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| spec.target_dir.join("tmp").join(pkg));
    std::fs::create_dir_all(&tmp)?;
    env.set("CARGO_TARGET_TMPDIR", &tmp);
    apply_dylib_paths(&mut env, spec);
    Ok(env)
}

pub fn build_libtest_argv(selection: &TestSelection, args: &LibtestArgs) -> Vec<OsString> {
    match selection {
        TestSelection::RunAll { .. } => args.raw_after_dd.clone(),
        TestSelection::Scoped { tests, .. } => {
            let mut argv = args.passthrough.clone();
            if !args.has_exact {
                argv.push(OsString::from("--exact"));
            }
            argv.extend(tests.iter().map(OsString::from));
            argv
        }
    }
}

pub fn scoped_notice(selected: usize, total: usize) -> String {
    format!("[whizzler] scoped tests: running {selected}/{total} affected tests (use --all-tests to run all)")
}

#[derive(Clone, Debug)]
pub struct TestRunResult {
    pub code: RunCode,
    pub parsed: ParsedLibtestOutput,
    pub notice: Option<String>,
    pub ran_full_suite: bool,
}

pub fn run_test_binary(
    spec: &TestExecSpec,
    selection: &TestSelection,
    args: &LibtestArgs,
) -> std::io::Result<TestRunResult> {
    run_test_binary_with_writers(
        spec,
        selection,
        args,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    )
}

pub fn run_test_binary_with_writers(
    spec: &TestExecSpec,
    selection: &TestSelection,
    args: &LibtestArgs,
    stdout_out: &mut dyn Write,
    notice_out: &mut dyn Write,
) -> std::io::Result<TestRunResult> {
    let notice = match selection {
        TestSelection::Scoped { tests, total } => {
            let line = scoped_notice(tests.len(), *total);
            let _ = writeln!(notice_out, "{line}");
            let _ = notice_out.flush();
            Some(line)
        }
        TestSelection::RunAll { .. } => None,
    };
    if let TestSelection::Scoped { tests, .. } = selection
        && tests.is_empty()
    {
        return Ok(TestRunResult {
            code: RunCode::OK,
            parsed: ParsedLibtestOutput::default(),
            notice,
            ran_full_suite: false,
        });
    }
    let env = build_cargo_test_env(spec)?;
    let mut cmd = Command::new(&spec.binary);
    cmd.current_dir(&spec.package_dir)
        .args(build_libtest_argv(selection, args))
        .stdin(Stdio::inherit())
        .stderr(Stdio::inherit())
        .stdout(Stdio::piped());
    env.apply(&mut cmd);
    let mut child = cmd.spawn()?;
    let mut parser = LibtestParser::default();
    if let Some(out) = child.stdout.take() {
        let (mut reader, mut buf) = (BufReader::new(out), Vec::new());
        while reader.read_until(b'\n', &mut buf)? > 0 {
            let _ = stdout_out.write_all(&buf);
            let _ = stdout_out.flush();
            parser.feed_line(&String::from_utf8_lossy(&buf));
            buf.clear();
        }
    }
    let status = child.wait()?;
    let code = if status.success() {
        RunCode::OK
    } else {
        RunCode(101)
    };
    let ran_full_suite = matches!(
        selection,
        TestSelection::RunAll { reason, .. }
            if !matches!(reason, FallbackReason::ListMode | FallbackReason::UserFilter)
    ) && !args.has_list
        && !args.has_user_filter;
    Ok(TestRunResult {
        code,
        parsed: parser.finish(),
        notice,
        ran_full_suite,
    })
}
