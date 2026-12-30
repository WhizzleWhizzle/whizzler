//! CLI surface and environment registry contract tests for the `whizzler` driver.
//!
//! Verifies:
//! 1. The live `whizzler` binary `--help`, `help`, `help env`, `-V`, `-vV`, and
//!    every registered command/subcommand `--help` work cleanly and document
//!    `--codegen <whizzler|whizzler-v2|llvm>`.
//! 2. The retired `--backend` flag is never declared anywhere in the CLI surface
//!    and is rejected as an unknown flag by utility commands (and never parsed
//!    as a whizzler build flag).
//! 3. `environment_registry` registers every driver-owned `WHIZZLER_*` variable
//!    (including `WHIZZLER_V2_PLUGIN`) and exposes all public driver variables
//!    through `whizzler help env`.
//! 4. `--codegen whizzler-v2` fails cleanly with a non-zero exit code and clear
//!    diagnostic when `WHIZZLER_V2_PLUGIN` points to an invalid path.

use std::collections::HashSet;
use std::ffi::OsString;
use std::process::Command;

use wz_runtime::conductor::env_registry::{EnvClass, REGISTRY, Readers, lookup};
use whizzler_conductor::seams::{Backend, BuildFlags, RunCode};
use whizzler_conductor::surface::{grammar::COMMANDS, parse::{Errand, read_command_line}};

fn whizzler_output(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_whizzler"))
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run whizzler {args:?}: {e}"))
}

fn whizzler_ok(args: &[&str]) -> String {
    let out = whizzler_output(args);
    assert!(
        out.status.success(),
        "whizzler {args:?} failed with {:?}:\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn top_level_help_and_version_surface() {
    for args in [&[][..], &["--help"], &["-h"], &["help"]] {
        let out = whizzler_ok(args);
        assert!(
            out.contains("--codegen <whizzler|whizzler-v2|llvm>"),
            "whizzler {args:?} must document --codegen <whizzler|whizzler-v2|llvm>:\n{out}"
        );
        for flag in [
            "--macros",
            "--landing-pads",
            "--uncached",
            "--on-demand",
            "--cpu",
            "--jobs-frontend",
            "--linker",
            "--no-dev-dylib",
            "--explain-misses",
            "--all-tests",
        ] {
            assert!(out.contains(flag), "whizzler {args:?} missing build flag {flag}");
        }
        for cmd in ["kit", "checkup", "depot", "footprint", "timeline", "budget", "pool", "live", "pgo", "help"] {
            assert!(out.contains(cmd), "whizzler {args:?} missing command {cmd}");
        }
        assert!(!out.contains("--backend"), "whizzler {args:?} must not advertise retired --backend");
    }

    let short = whizzler_ok(&["--version"]);
    assert!(short.starts_with("whizzler "), "{short}");
    let v_short = whizzler_ok(&["-V"]);
    assert_eq!(short, v_short);
    let long = whizzler_ok(&["-vV"]);
    assert!(long.contains("host:"), "{long}");
}

#[test]
fn all_registered_commands_and_subcommands_respond_to_help() {
    let paths: Vec<_> = COMMANDS.iter().map(|cmd| cmd.path).collect();

    let expected: &[&[&str]] = &[
        &["kit"],
        &["kit", "deploy"],
        &["kit", "upgrade"],
        &["checkup"],
        &["depot"],
        &["depot", "info"],
        &["depot", "where"],
        &["depot", "trim"],
        &["depot", "cap"],
        &["depot", "sweep"],
        &["depot", "audit"],
        &["depot", "doctor"],
        &["depot", "explain"],
        &["depot", "share"],
        &["depot", "pin"],
        &["depot", "unpin"],
        &["footprint"],
        &["timeline"],
        &["budget"],
        &["budget", "report"],
        &["budget", "lock"],
        &["pool"],
        &["pool", "list"],
        &["pool", "shutdown"],
        &["live"],
        &["pgo"],
        &["pgo", "record"],
        &["pgo", "sample"],
        &["pgo", "import"],
        &["pgo", "info"],
        &["pgo", "clear"],
        &["help"],
    ];
    assert_eq!(paths.as_slice(), expected);

    for spec in COMMANDS {
        let path = spec.path;
        let mut help_flag_args: Vec<&str> = path.to_vec();
        help_flag_args.push("--help");
        let text = whizzler_ok(&help_flag_args);
        let usage = format!("Usage:\n  whizzler {}", spec.usage.join("\n  whizzler "));
        assert!(text.contains(&usage), "`whizzler {}` missing `{usage}`:\n{text}", help_flag_args.join(" "));
        assert!(!text.contains("--backend"), "`whizzler {}` must not mention --backend", help_flag_args.join(" "));

        let mut help_cmd_args = vec!["help"];
        help_cmd_args.extend_from_slice(path);
        let via_help = whizzler_ok(&help_cmd_args);
        assert_eq!(text, via_help, "`whizzler help {}` should match `--help`", path.join(" "));
    }
}

#[test]
fn retired_backend_flag_is_rejected_and_codegen_v2_is_accepted() {
    for spec in COMMANDS {
        for flag in spec.flags {
            assert_ne!(flag.long, "--backend", "command {:?} must not declare --backend", spec.path);
        }
    }

    // Live binary rejects `--backend` as an unknown flag on utility commands.
    for args in [
        &["kit", "deploy", "--backend", "foo"][..],
        &["checkup", "--backend", "foo"],
        &["depot", "--backend", "foo"],
        &["pool", "--backend", "foo"],
        &["help", "--backend"],
    ] {
        let out = whizzler_output(args);
        assert_eq!(out.status.code(), Some(RunCode::USAGE.0), "whizzler {args:?} should exit with usage code");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("unknown flag `--backend`"), "whizzler {args:?} stderr:\n{stderr}");
    }

    // Live binary rejects invalid `--codegen` values cleanly.
    let out = whizzler_output(&["build", "--codegen", "bogus"]);
    assert_eq!(out.status.code(), Some(RunCode::USAGE.0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("invalid value `bogus` for `--codegen`"), "{stderr}");
    assert!(stderr.contains("whizzler, whizzler-v2 or llvm"), "{stderr}");

    let parse_build = |words: &[&str]| {
        let args: Vec<OsString> = words.iter().map(OsString::from).collect();
        let parsed = read_command_line(&args, None).expect("parse build flags");
        let Errand::Cargo(cargo) = parsed.invocation else { panic!("expected Cargo action") };
        cargo
    };
    let cargo = parse_build(&["build", "--codegen", "whizzler-v2", "--release"]);
    assert_eq!(cargo.flags.codegen, Some(Backend::WhizzlerV2));
    assert_eq!(cargo.args, ["--release"]);
    let test = parse_build(&["test", "--codegen=whizzler-v2", "--", "--nocapture"]);
    assert_eq!(test.flags.codegen, Some(Backend::WhizzlerV2));
    assert_eq!(test.args, ["--", "--nocapture"]);
    let cargo = parse_build(&["build", "--backend", "whizzler"]);
    assert_eq!(cargo.flags, BuildFlags::default());
    assert_eq!(cargo.args, ["--backend", "whizzler"]);
    let bad_macro = whizzler_output(&["build", "--macros", "whizzler-v2"]);
    assert_eq!(bad_macro.status.code(), Some(RunCode::USAGE.0));
}

#[test]
fn help_env_and_environment_registry_are_complete() {
    let help_env = whizzler_ok(&["help", "env"]);
    assert!(help_env.contains("WHIZZLER_PLUGIN"), "help env missing WHIZZLER_PLUGIN");
    assert!(help_env.contains("WHIZZLER_V2_PLUGIN"), "help env missing WHIZZLER_V2_PLUGIN");
    assert!(!help_env.contains("__WHIZZLER_"), "help env must not expose internal __WHIZZLER_* variables");

    let mut seen = HashSet::new();
    for var in REGISTRY {
        assert!(seen.insert(var.name), "duplicate registry entry {}", var.name);
        if var.readers.contains(Readers::DRIVER)
            && !var.readers.contains(Readers::BUILD_TIME)
            && !var.readers.contains(Readers::TESTS)
        {
            assert!(help_env.contains(var.name), "driver variable {} missing from `whizzler help env`", var.name);
        }
    }

    // Verify all driver-owned WHIZZLER_* variables are registered with expected metadata.
    let driver_vars = [
        "WHIZZLER_HOME",
        "WHIZZLER_STORE",
        "WHIZZLER_PLUGIN",
        "WHIZZLER_V2_PLUGIN",
        "WHIZZLER_PLUGIN_ALLOW_UNTRUSTED",
        "WHIZZLER_STRICT",
        "WHIZZLER_PIN_CARGO",
        "WHIZZLER_PIN_RUSTC",
        "WHIZZLER_COMPILE_STD",
        "WHIZZLER_REMAP_OFF",
        "WHIZZLER_COLD_INCREMENTAL",
        "WHIZZLER_MACRO_FORCE",
        "WHIZZLER_MACRO_OFF",
        "WHIZZLER_FAST_INSTALL_OFF",
        "WHIZZLER_KIT_REPO",
        "WHIZZLER_EXPLAIN",
        "WHIZZLER_KEYLOG_DIR",
        "WHIZZLER_REPROBE",
        "WHIZZLER_TIMINGS_LOG",
        "WHIZZLER_CC_OFF",
        "WHIZZLER_CC_BUILTIN",
        "WHIZZLER_CC_METAL",
        "WHIZZLER_CC_METAL_BIN",
        "WHIZZLER_CPU_FRONTEND",
        "WHIZZLER_CPU_BUDGET",
        "WHIZZLER_CPU_CONCURRENCY",
        "WHIZZLER_CPU_SHARING_OFF",
        "WHIZZLER_CODEGEN_THREADS",
        "WHIZZLER_LIVE_DEBOUNCE",
        "WHIZZLER_POOL_OFF",
        "WHIZZLER_POOL_SIZE",
        "WHIZZLER_POOL_EXE",
        "WHIZZLER_SPLICE_OFF",
        "WHIZZLER_SPLICE_REPORT",
        "WHIZZLER_HOTEDIT_OFF",
        "WHIZZLER_HOTEDIT_EXPLAIN",
        "WHIZZLER_HOTEDIT_PRUNE_OFF",
        "WHIZZLER_REPLAY",
        "WHIZZLER_REPLAY_SYNC",
        "WHIZZLER_DELTA",
        "WHIZZLER_LINKER",
        "WHIZZLER_DEV_DYLIB",
        "WHIZZLER_PGO",
        "WHIZZLER_PGO_PROFILE",
        "WHIZZLER_PGO_OUT",
    ];
    for name in driver_vars {
        let var = lookup(name).unwrap_or_else(|| panic!("{name} missing from environment_registry"));
        assert!(var.readers.contains(Readers::DRIVER), "{name} should include Readers::DRIVER");
    }

    let v2 = lookup("WHIZZLER_V2_PLUGIN").expect("WHIZZLER_V2_PLUGIN registered");
    assert_eq!(v2.class, EnvClass::DriverOnly);
    assert_eq!(v2.readers, Readers::DRIVER);
}

#[test]
fn codegen_v2_fails_fast_on_invalid_plugin_override() {
    let dir = std::env::temp_dir().join(format!("whizzler-cli-v2-fail-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let missing = dir.join("does-not-exist-v2-plugin.dylib");
    let out = Command::new(env!("CARGO_BIN_EXE_whizzler"))
        .args(["build", "--codegen", "whizzler-v2"])
        .env("WHIZZLER_HOME", &dir)
        .env("WHIZZLER_V2_PLUGIN", &missing)
        .current_dir(&dir)
        .output()
        .expect("run whizzler build --codegen whizzler-v2");
    assert_eq!(out.status.code(), Some(RunCode::FAILED.0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--codegen whizzler-v2:") && stderr.contains("WHIZZLER_V2_PLUGIN="),
        "expected clear v2 failure diagnostic, got:\n{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn codegen_v2_empty_plugin_override_is_treated_as_unset() {
    let dir = std::env::temp_dir().join(format!("whizzler-cli-v2-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_whizzler"))
        .args(["build", "--codegen", "whizzler-v2"])
        .env("WHIZZLER_HOME", &dir)
        .env("WHIZZLER_V2_PLUGIN", "")
        .current_dir(&dir)
        .output()
        .expect("run whizzler build --codegen whizzler-v2 with empty override");
    assert_eq!(out.status.code(), Some(RunCode::FAILED.0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("WHIZZLER_V2_PLUGIN= is not a file"),
        "empty WHIZZLER_V2_PLUGIN should fall back to discovery, got:\n{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn codegen_v2_allows_non_codegen_errands_without_plugin() {
    let dir = std::env::temp_dir().join(format!("whizzler-cli-v2-other-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_whizzler"))
        .args(["metadata", "--codegen", "whizzler-v2", "--help"])
        .env("WHIZZLER_HOME", &dir)
        .env_remove("WHIZZLER_V2_PLUGIN")
        .current_dir(&dir)
        .output()
        .expect("run whizzler metadata --codegen whizzler-v2 --help");
    assert_eq!(
        out.status.code(),
        Some(RunCode::OK.0),
        "non-codegen errand failed without v2 plugin:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
