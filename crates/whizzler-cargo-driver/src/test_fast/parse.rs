//! Cargo `test` invocation parser separating compile-affecting flags from
//! execution-only arguments (`[TESTNAME]`, `-- [ARGS...]`, `--no-run`,
//! `--no-fail-fast`, `-q`/`--quiet`) so `whizzler test` can share a single
//! `HotState` across filter changes and execute test harnesses directly.

use std::ffi::OsString;

/// Parsed, fast-path-eligible `whizzler test` / `whizzler t` invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestInvocation {
    /// Canonical compile-affecting Cargo words starting with `"test"`:
    /// strips `-j`/`--jobs`, `--no-run`, `--no-fail-fast`, `-q`/`--quiet`,
    /// `[TESTNAME]`, and `-- [ARGS...]`.
    pub compile_words: Vec<OsString>,
    pub no_run: bool,
    pub no_fail_fast: bool,
    pub quiet: bool,
    /// True when the user selected explicit targets (`--lib`, `--bin`, `--bins`,
    /// `--test`, `--tests`, `--example`, `--examples`, `--bench`, `--benches`,
    /// `--all-targets`), in which case Cargo never runs doctests.
    pub has_target_selector: bool,
    /// Single optional positional `[TESTNAME]` before `--`.
    pub test_filter: Option<OsString>,
    /// Everything after `--`, forwarded verbatim to each test harness.
    pub runner_args: Vec<OsString>,
    /// True when `--lib` was explicitly passed.
    pub lib_only: bool,
    /// True when `--workspace` or `--all` was passed.
    pub workspace: bool,
    /// Package selector from `-p`/`--package`, if exactly one was given.
    pub package: Option<String>,
    /// Explicit `--manifest-path`, if given.
    pub manifest_path: Option<String>,
    /// Whether `--offline` was passed.
    pub offline: bool,
    /// Whether `--no-default-features` was passed.
    pub no_default_features: bool,
    /// Whether `--all-features` was passed.
    pub all_features: bool,
    /// Values from `-F`/`--features`.
    pub features: Vec<String>,
    /// True if any non-lib target selector (`--bin`, `--bins`, `--test`, `--tests`,
    /// `--example`, `--examples`, `--bench`, `--benches`, `--all-targets`) was passed.
    pub has_non_lib_selector: bool,
}

/// Bare Cargo `test` flags that affect compilation and stay in `compile_words`.
const COMPILE_BARE_FLAGS: &[&str] = &[
    "--lib",
    "--bins",
    "--tests",
    "--examples",
    "--benches",
    "--all-targets",
    "--workspace",
    "--all",
    "--all-features",
    "--no-default-features",
    "-r",
    "--release",
    "--frozen",
    "--locked",
    "--offline",
    "--ignore-rust-version",
    "--keep-going",
];

/// Valued Cargo `test` flags (`--opt val`, `--opt=val`, or short glued `-pval`)
/// that affect compilation and stay in `compile_words`.
const COMPILE_VALUED_FLAGS: &[(&str, Option<&str>)] = &[
    ("--package", Some("-p")),
    ("--exclude", None),
    ("--bin", None),
    ("--test", None),
    ("--example", None),
    ("--bench", None),
    ("--features", Some("-F")),
    ("--profile", None),
    ("--target", None),
    ("--target-dir", None),
    ("--manifest-path", None),
    ("--config", None),
    ("--lockfile-path", None),
    ("-C", None),
];

/// Parses `cargo_words` (starting with `"test"` or `"t"`, OR args after subcommand
/// when `includes_subcommand == false`). Returns `None` (fail closed to Cargo) on
/// `--doc`, structured/verbose output flags, unknown flags, or >1 positional filter.
pub fn parse_test_invocation(words: &[OsString], includes_subcommand: bool) -> Option<TestInvocation> {
    let start = if includes_subcommand {
        let sub = words.first()?.to_str()?;
        if sub != "test" && sub != "t" {
            return None;
        }
        1
    } else {
        0
    };

    let mut compile_words = vec![OsString::from("test")];
    let mut no_run = false;
    let mut no_fail_fast = false;
    let mut quiet = false;
    let mut has_target_selector = false;
    let mut has_non_lib_selector = false;
    let mut lib_only = false;
    let mut workspace = false;
    let mut packages: Vec<String> = Vec::new();
    let mut manifest_path: Option<String> = None;
    let mut offline = false;
    let mut no_default_features = false;
    let mut all_features = false;
    let mut features: Vec<String> = Vec::new();
    let mut test_filter: Option<OsString> = None;
    let mut runner_args: Vec<OsString> = Vec::new();

    let mut i = start;
    while i < words.len() {
        let raw = &words[i];
        if raw == "--" {
            runner_args.extend_from_slice(&words[i + 1..]);
            break;
        }
        let Some(text) = raw.to_str() else {
            // Non-UTF-8 positional or flag: fail closed to Cargo.
            return None;
        };

        // Always fail closed on doctests, verbose output, help, unstable flags, or structured output.
        if matches!(
            text,
            "--doc"
                | "-v"
                | "-vv"
                | "--verbose"
                | "--unit-graph"
                | "--timings"
                | "--dry-run"
                | "--future-incompat-report"
                | "-h"
                | "--help"
        ) || text.starts_with("--timings=")
            || text.starts_with("-Z")
        {
            return None;
        }

        // `--message-format`: allow only `human` / `short`; fail closed on `json` etc.
        if text == "--message-format" {
            let val = words.get(i + 1)?.to_str()?;
            if !matches!(val, "human" | "short") {
                return None;
            }
            i += 2;
            continue;
        }
        if let Some(val) = text.strip_prefix("--message-format=") {
            if !matches!(val, "human" | "short") {
                return None;
            }
            i += 1;
            continue;
        }

        // Execution-only / ignored-for-compile-identity flags.
        if text == "--no-run" {
            no_run = true;
            i += 1;
            continue;
        }
        if text == "--no-fail-fast" {
            no_fail_fast = true;
            i += 1;
            continue;
        }
        if text == "-q" || text == "--quiet" {
            quiet = true;
            i += 1;
            continue;
        }
        if text == "-j" || text == "--jobs" {
            let _ = words.get(i + 1)?;
            i += 2;
            continue;
        }
        if (text.starts_with("-j") && text.len() > 2 && !text.starts_with("-j-"))
            || text.starts_with("--jobs=")
        {
            i += 1;
            continue;
        }
        if text == "--color" {
            let _ = words.get(i + 1)?;
            i += 2;
            continue;
        }
        if text.starts_with("--color=") {
            i += 1;
            continue;
        }

        // Bare compile-affecting flags.
        if COMPILE_BARE_FLAGS.contains(&text) {
            compile_words.push(raw.clone());
            match text {
                "--lib" => {
                    has_target_selector = true;
                    lib_only = true;
                }
                "--bins" | "--tests" | "--examples" | "--benches" | "--all-targets" => {
                    has_target_selector = true;
                    has_non_lib_selector = true;
                }
                "--workspace" | "--all" => workspace = true,
                "--offline" => offline = true,
                "--no-default-features" => no_default_features = true,
                "--all-features" => all_features = true,
                _ => {}
            }
            i += 1;
            continue;
        }

        // Valued compile-affecting flags (`--opt val`, `--opt=val`, or short glued `-pval`).
        if let Some((canonical_long, val, consumed)) = match_valued_flag(words, i) {
            for k in 0..consumed {
                compile_words.push(words[i + k].clone());
            }
            match canonical_long {
                "--bin" | "--test" | "--example" | "--bench" => {
                    has_target_selector = true;
                    has_non_lib_selector = true;
                }
                "--package" => packages.push(val),
                "--manifest-path" => manifest_path = Some(val),
                "--features" => features.push(val),
                _ => {}
            }
            i += consumed;
            continue;
        }

        // Any other flag starting with `-` is unrecognized -> fail closed to Cargo.
        if text.starts_with('-') {
            return None;
        }

        // Positional `[TESTNAME]` before `--` (Cargo accepts at most one before `--`).
        if test_filter.is_some() {
            return None;
        }
        test_filter = Some(raw.clone());
        i += 1;
    }

    let package = if packages.len() == 1 {
        packages.pop()
    } else {
        None
    };

    Some(TestInvocation {
        compile_words,
        no_run,
        no_fail_fast,
        quiet,
        has_target_selector,
        test_filter,
        runner_args,
        lib_only,
        workspace,
        package,
        manifest_path,
        offline,
        no_default_features,
        all_features,
        features,
        has_non_lib_selector,
    })
}

fn match_valued_flag(words: &[OsString], idx: usize) -> Option<(&'static str, String, usize)> {
    let text = words[idx].to_str()?;
    for &(long, short) in COMPILE_VALUED_FLAGS {
        if text == long || short.is_some_and(|s| s == text) {
            let next = words.get(idx + 1)?.to_str()?.to_string();
            return Some((long, next, 2));
        }
        if let Some(rest) = text.strip_prefix(long).and_then(|r| r.strip_prefix('=')) {
            return Some((long, rest.to_string(), 1));
        }
        if let Some(s) = short
            && !text.starts_with("--")
            && let Some(rest) = text.strip_prefix(s)
            && !rest.is_empty()
        {
            return Some((long, rest.trim_start_matches('=').to_string(), 1));
        }
    }
    None
}

/// Canonical `HotState::cargo_words` for a command: normalizes `test`/`t` by stripping
/// execution-only args (`[TESTNAME]`, `-- [ARGS...]`, `--no-run`, `--no-fail-fast`, `-q`),
/// while preserving `words_without_jobs` for `build`/`b`.
pub fn hot_compile_words(subcommand: &str, cargo_words: &[OsString]) -> Vec<String> {
    if matches!(subcommand, "test" | "t")
        && let Some(parsed) = parse_test_invocation(cargo_words, true)
    {
        return parsed
            .compile_words
            .into_iter()
            .map(|w| w.to_string_lossy().into_owned())
            .collect();
    }
    crate::hotedit::state::words_without_jobs(cargo_words)
}

/// Cargo `test` listing words for `list_gears`: guarantees `--no-run` is present and
/// strips `[TESTNAME]` / `-- [ARGS...]` so listing NEVER re-executes the test suite.
pub fn test_listing_words(cargo_words: &[OsString]) -> Option<Vec<OsString>> {
    let parsed = parse_test_invocation(cargo_words, true)?;
    let mut out = parsed.compile_words;
    out.push(OsString::from("--no-run"));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(parts: &[&str]) -> Vec<OsString> {
        parts.iter().copied().map(OsString::from).collect()
    }

    #[test]
    fn normalizes_compile_words_across_filters_and_no_run() {
        let a = parse_test_invocation(&os(&["test", "-p", "whizzle-desktop", "--lib", "agents_cache", "--", "--nocapture"]), true).unwrap();
        let b = parse_test_invocation(&os(&["t", "-p", "whizzle-desktop", "--lib", "other_test", "-q", "--no-fail-fast"]), true).unwrap();
        let c = parse_test_invocation(&os(&["test", "-p", "whizzle-desktop", "--lib", "--no-run", "-j", "8"]), true).unwrap();
        assert_eq!(a.compile_words, b.compile_words);
        assert_eq!(a.compile_words, c.compile_words);
        assert_eq!(a.compile_words, os(&["test", "-p", "whizzle-desktop", "--lib"]));
        assert_eq!(a.test_filter, Some(OsString::from("agents_cache")));
        assert_eq!(a.runner_args, os(&["--nocapture"]));
        assert!(a.has_target_selector && a.lib_only && !a.has_non_lib_selector);
        assert_eq!(a.package.as_deref(), Some("whizzle-desktop"));
        assert!(b.quiet && b.no_fail_fast);
        assert!(c.no_run && c.test_filter.is_none());
    }

    #[test]
    fn fails_closed_on_doc_json_verbose_and_unknown_flags() {
        assert!(parse_test_invocation(&os(&["test", "--doc"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "--lib", "--message-format=json"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "--lib", "--message-format", "json"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "-v"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "--unit-graph"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "--unknown-future-flag"]), true).is_none());
        assert!(parse_test_invocation(&os(&["test", "filter1", "filter2"]), true).is_none());
        // human message format is allowed
        assert!(parse_test_invocation(&os(&["test", "--lib", "--message-format=human"]), true).is_some());
    }

    #[test]
    fn test_listing_words_always_adds_no_run_and_drops_runner_args() {
        let words = test_listing_words(&os(&["test", "-p", "foo", "--lib", "my_test", "--", "--nocapture"])).unwrap();
        assert_eq!(words, os(&["test", "-p", "foo", "--lib", "--no-run"]));
    }
}
