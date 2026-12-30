//! Black-box gate for the command-line surface (design D8.1): help and exit codes
//! of every command, usage errors with their exact Appendix A wording, the
//! not-implemented roles, `depot where|pin|unpin`, `footprint`, and `kit deploy`
//! into a scratch home when the plugin and whizzlerd are built. The build-path
//! cases (D8.2) build a scratch project: depot restore after `rm -rf target`, a
//! build-script yield hit, a clean-commit whole-tree restore, strict mode with a
//! broken plugin, `+toolchain`, and the wrapper's cache-root handoff.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_whizzler");

/// A scratch directory with its own `WHIZZLER_HOME`, removed at the end.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        // Short and canonical: socket paths stay short and pins compare equal.
        let base = if cfg!(windows) { std::env::temp_dir() } else { PathBuf::from("/tmp") };
        let root = base.join(format!("wz-sg-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("home")).unwrap();
        Scratch { root: std::fs::canonicalize(&root).unwrap() }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    /// Runs `whizzler <args>` with a clean whizzler environment and `cwd` = the scratch root.
    fn run<I, S>(&self, args: I, envs: &[(&str, &str)]) -> Output
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut cmd = Command::new(BIN);
        cmd.args(args).current_dir(&self.root);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if name.starts_with("WHIZZLER") || name.starts_with("__WHIZZLER") || name == "CARGO_TERM_COLOR" || name == "NO_COLOR" {
                cmd.env_remove(&name);
            }
        }
        cmd.env("WHIZZLER_HOME", self.home());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("whizzler runs")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = Command::new(BIN).arg("pool").arg("shutdown").env("WHIZZLER_HOME", self.home()).output();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[track_caller]
fn assert_exit(out: &Output, code: i32) {
    assert_eq!(out.status.code(), Some(code), "stdout:\n{}\nstderr:\n{}", stdout(out), stderr(out));
}

#[track_caller]
fn assert_usage(out: &Output, error: &str, hint: &str) {
    assert_exit(out, 2);
    assert_eq!(stderr(out), format!("[wz error] {error}\n[wz hint] {hint}\n"));
    assert!(out.stdout.is_empty());
}

const COMMANDS: &[&str] = &[
    "kit",
    "kit deploy",
    "kit upgrade",
    "checkup",
    "depot",
    "depot info",
    "depot where",
    "depot trim", "depot cap", "depot sweep",
    "depot audit", "depot doctor", "depot explain",
    "depot share",
    "depot pin",
    "depot unpin",
    "footprint",
    "timeline", "budget", "budget report", "budget lock",
    "pool",
    "pool list",
    "pool shutdown",
    "live", "pgo", "pgo record", "pgo sample", "pgo import", "pgo info", "pgo clear",
    "help",
];

#[test]
fn surface_top_help_goes_to_stdout_with_exit_0() {
    let s = Scratch::new("tophelp");
    let first = s.run(["--help"], &[]);
    assert_exit(&first, 0);
    assert!(stdout(&first).starts_with("whizzler - a drop-in accelerator for Cargo\n"));
    assert!(first.stderr.is_empty());
    for args in [&["-h"][..], &["help"], &[]] {
        let out = s.run(args, &[]);
        assert_exit(&out, 0);
        assert_eq!(stdout(&out), stdout(&first), "{args:?}");
    }
}

#[test]
fn surface_every_command_has_help_on_stdout() {
    let s = Scratch::new("cmdhelp");
    for command in COMMANDS {
        let words: Vec<&str> = command.split(' ').collect();
        for flag in ["--help", "-h"] {
            let out = s.run(words.iter().copied().chain([flag]), &[]);
            assert_exit(&out, 0);
            let text = stdout(&out);
            assert!(text.starts_with(&format!("whizzler {command} - ")), "{command} {flag}:\n{text}");
            assert!(text.contains("Usage:\n"), "{command}");
            assert!(text.contains("-h, --help"), "{command}");
            assert!(out.stderr.is_empty(), "{command}: {}", stderr(&out));
        }
        let via_help = s.run(["help"].into_iter().chain(words.iter().copied()), &[]);
        assert_exit(&via_help, 0);
        let direct = s.run(words.iter().copied().chain(["--help"]), &[]);
        assert_eq!(stdout(&via_help), stdout(&direct), "help {command}");
    }
    // Help wins over other usage errors of the same command.
    assert_exit(&s.run(["depot", "trim", "--frob", "--help"], &[]), 0);
    let env = s.run(["help", "env"], &[]);
    assert_exit(&env, 0);
    for knob in ["WHIZZLER_POOL_OFF", "WHIZZLER_CPU_BUDGET", "WHIZZLER_LIVE_DEBOUNCE", "WHIZZLER_KIT_REPO"] {
        assert!(stdout(&env).contains(knob), "help env lists {knob}");
    }
}

#[test]
fn surface_version_outputs() {
    let s = Scratch::new("version");
    let short = s.run(["--version"], &[]);
    assert_exit(&short, 0);
    let line = stdout(&short);
    assert!(line.starts_with("whizzler ") && line.ends_with(")\n") && line.lines().count() == 1, "{line}");
    assert_eq!(stdout(&s.run(["-V"], &[])), line);
    let detail = s.run(["-vV"], &[]);
    assert_exit(&detail, 0);
    let text = stdout(&detail);
    let rows: Vec<&str> = text.lines().collect();
    assert_eq!(format!("{}\n", rows[0]), line);
    assert!(rows[1].starts_with("commit-hash: "));
    assert!(rows[2].starts_with("channel: "));
    assert!(rows[3].starts_with("toolchains: "));
    assert!(rows[4].starts_with("host: "));
    assert_eq!(rows.len(), 5);
    assert_eq!(stdout(&s.run(["-V", "-v"], &[])), text);
    assert_eq!(stdout(&s.run(["-Vv"], &[])), text);
}

#[test]
fn surface_unknown_flags_and_subcommands_exit_2() {
    let s = Scratch::new("unknown");
    assert_usage(&s.run(["--frob"], &[]), "unknown flag `--frob` for `whizzler`", "run `whizzler --help`");
    for command in ["kit", "checkup", "depot trim", "footprint", "pool list", "timeline", "kit deploy"] {
        let words: Vec<&str> = command.split(' ').collect();
        let out = s.run(words.iter().copied().chain(["--frob"]), &[]);
        assert_usage(
            &out,
            &format!("unknown flag `--frob` for `whizzler {command}`"),
            &format!("run `whizzler {command} --help`"),
        );
    }
    for group in ["depot", "pool", "kit"] {
        assert_usage(
            &s.run([group, "frob"], &[]),
            &format!("unknown {group} subcommand `frob`"),
            &format!("run `whizzler {group} --help`"),
        );
    }
    assert_usage(
        &s.run(["depot", "trim", "--unused-for"], &[]),
        "`--unused-for` needs a value",
        "write it as --unused-for <AGE>",
    );
    assert_usage(
        &s.run(["depot", "trim", "--unused-for", "30x"], &[]),
        "invalid value `30x` for `--unused-for`",
        "expected an age such as 30d",
    );
    assert_usage(
        &s.run(["depot", "trim", "--shrink-to=lots"], &[]),
        "invalid value `lots` for `--shrink-to`",
        "expected a size such as 20G",
    );
    assert_usage(
        &s.run(["checkup", "--format", "xml"], &[]),
        "invalid value `xml` for `--format`",
        "expected text or json",
    );
}

#[test]
fn surface_combination_errors() {
    let s = Scratch::new("combos");
    assert_usage(
        &s.run(["depot", "trim"], &[]),
        "depot trim needs something to select",
        "pass --unused-for <AGE>, --shrink-to <SIZE>, or --all",
    );
    for other in ["--unused-for", "--shrink-to"] {
        let value = if other == "--unused-for" { "30d" } else { "20G" };
        assert_usage(
            &s.run(["depot", "trim", "--all", other, value], &[]),
            &format!("--all cannot be combined with {other}"),
            "use --all alone to empty the depot, or drop it to trim selectively",
        );
    }
    for command in ["pin", "unpin"] {
        let mut args = vec!["depot", command];
        if command == "pin" {
            args.push("/tmp/x");
        }
        args.extend(["--global", "--dir", "/tmp"]);
        assert_usage(
            &s.run(&args, &[]),
            "--global and --dir cannot be used together",
            "--global applies to every project; --dir <DIR> applies to one",
        );
    }
    assert_usage(
        &s.run(["timeline", "--render", "log.tsv", "build"], &[]),
        "--render cannot be combined with the Cargo command `build`",
        "--render only reads a kept log; drop the Cargo command `build`, or drop --render to run a build",
    );
    assert_usage(
        &s.run(["timeline", "--render", "log.tsv", "--keep-log", "x.tsv"], &[]),
        "--render cannot be combined with --keep-log",
        "--render only reads a kept log; drop --keep-log, or drop --render to run a build",
    );
    assert_usage(
        &s.run(["build", "--cpu", "0"], &[]),
        "--cpu needs at least 1 core, got 0",
        "use a positive number, or adaptive, quiet or full",
    );
    assert_usage(
        &s.run(["build"], &[("WHIZZLER_CPU_BUDGET", "0")]),
        "WHIZZLER_CPU_BUDGET needs at least 1 core, got 0",
        "use a positive number, or adaptive, quiet or full",
    );
    assert_usage(
        &s.run(["build", "--cpu=lots"], &[]),
        "invalid value `lots` for `--cpu`",
        "expected adaptive, quiet, full or a number of cores",
    );
}

#[test]
fn surface_unfinished_roles_exit_1_with_the_exact_message() {
    let s = Scratch::new("roles");
    // The linker role and the rustdoc wrapper need the real tool the front end names.
    for (args, marker, tool) in [(["-o", "out"], "__WHIZZLER_ROLE_LINK", if cfg!(windows) { "link.exe" } else { "cc" }), (["--edition", "2021"], "__WHIZZLER_RUSTDOC", "rustdoc")] {
        let out = s.run(args, &[(marker, "1")]);
        assert_exit(&out, 1);
        assert!(stderr(&out).starts_with(&format!("[wz error] cannot find the real `{tool}` on PATH")), "{}", stderr(&out));
    }
    // Internal modes are never taken as rustdoc.
    assert_exit(&s.run(["__stage-base", "a", "b"], &[("__WHIZZLER_RUSTDOC", "1")]), 0);
    // The build path is finished: Cargo commands reach Cargo (no project here, so
    // Cargo's own error), and the wrapper without a handoff runs rustc unchanged.
    for args in [&["build"][..], &["fmt", "--check"], &["test", "--", "--nocapture"]] {
        let out = s.run(args, &[]);
        assert!(!stderr(&out).contains("not implemented yet"), "{args:?}: {}", stderr(&out));
        assert!(stderr(&out).contains("Cargo.toml"), "{args:?}: {}", stderr(&out));
    }
    let wrapped = s.run(["rustc", "-vV"], &[("__WHIZZLER_WRAPPER", "1")]);
    assert_exit(&wrapped, 0);
    assert!(stdout(&wrapped).starts_with("rustc "), "{}", stdout(&wrapped));
    #[cfg(unix)]
    {
        let alias_dir = s.root.join("alias");
        std::fs::create_dir_all(&alias_dir).unwrap();
        for name in ["cc", "whizzler-cc-id"] {
            std::os::unix::fs::symlink(BIN, alias_dir.join(name)).unwrap();
        }
        // The C/C++ alias hands the call to the real compiler, which reports the
        // missing source itself; nothing is cached for a failed compile.
        let cc = Command::new(alias_dir.join("cc")).arg("-c").arg("x.c").current_dir(&s.root).env_remove("__WHIZZLER_ROLE_CC").output().unwrap();
        assert_ne!(cc.status.code(), Some(0));
        assert!(!stderr(&cc).contains("not implemented yet") && stderr(&cc).contains("x.c"), "{}", stderr(&cc));
        // The identity probe describes a real compiler, and fails closed on a missing one.
        if Path::new("/usr/bin/cc").exists() {
            let probe = Command::new(alias_dir.join("whizzler-cc-id")).arg("/usr/bin/cc").env("__WHIZZLER_ROLE_CC", "1").output().unwrap();
            assert_exit(&probe, 0);
            assert!(!stdout(&probe).is_empty());
        }
        let missing = Command::new(alias_dir.join("whizzler-cc-id")).arg(s.root.join("no-such-cc")).env("__WHIZZLER_ROLE_CC", "1").output().unwrap();
        assert_exit(&missing, 1);
        assert!(stderr(&missing).starts_with("[wz error] cannot identify compiler"), "{}", stderr(&missing));
    }
}

#[test]
fn surface_depot_where_honours_whizzler_store() {
    let s = Scratch::new("where");
    let store = s.root.join("elsewhere");
    let out = s.run(["depot", "where"], &[("WHIZZLER_STORE", store.to_str().unwrap())]);
    assert_exit(&out, 0);
    assert_eq!(stdout(&out), format!("{}\n", store.display()));
    let info = s.run(["depot", "info"], &[("WHIZZLER_STORE", store.to_str().unwrap())]);
    assert_exit(&info, 0);
    assert_eq!(
        stdout(&info),
        format!("root       {} (WHIZZLER_STORE; created by the first build)\n", store.display())
    );
    assert!(!store.exists(), "read-only commands create nothing");
    let trim = s.run(["depot", "trim", "--unused-for", "30d"], &[("WHIZZLER_STORE", store.to_str().unwrap())]);
    assert_exit(&trim, 0);
    assert_eq!(stdout(&trim), format!("no depot at {}\n", store.display()));
    assert!(!store.exists());
}

#[test]
fn surface_depot_pin_unpin_round_trip() {
    let s = Scratch::new("pins");
    let project = s.root.join("proj");
    std::fs::create_dir_all(&project).unwrap();
    let depot_a = s.root.join("depot-a");
    let default_root = s.home().join("depot");
    let dir = project.to_str().unwrap();

    let pin = s.run(["depot", "pin", depot_a.to_str().unwrap(), "--dir", dir], &[]);
    assert_exit(&pin, 0);
    assert_eq!(stdout(&pin), format!("depot for project {}: {}\n", project.display(), depot_a.display()));
    assert_eq!(stdout(&s.run(["depot", "where", "--dir", dir], &[])), format!("{}\n", depot_a.display()));
    let nested = project.join("src");
    std::fs::create_dir_all(&nested).unwrap();
    assert_eq!(
        stdout(&s.run(["depot", "where", "--dir", nested.to_str().unwrap()], &[])),
        format!("{}\n", depot_a.display()),
        "a project pin covers its subdirectories"
    );

    let global = s.root.join("depot-g");
    let pin_g = s.run(["depot", "pin", global.to_str().unwrap(), "--global"], &[]);
    assert_exit(&pin_g, 0);
    assert_eq!(stdout(&pin_g), format!("depot for all projects: {}\n", global.display()));

    let unpin = s.run(["depot", "unpin", "--dir", dir], &[]);
    assert_exit(&unpin, 0);
    assert_eq!(stdout(&unpin), format!("depot for project {}: unpinned (now {})\n", project.display(), global.display()));
    let unpin_g = s.run(["depot", "unpin", "--global"], &[]);
    assert_exit(&unpin_g, 0);
    assert_eq!(stdout(&unpin_g), format!("depot for all projects: unpinned (now {})\n", default_root.display()));
    assert_eq!(stdout(&s.run(["depot", "where", "--dir", dir], &[])), format!("{}\n", default_root.display()));
    assert!(!depot_a.exists() && !global.exists(), "pinning creates no depot");
}

#[test]
fn surface_footprint_reports_text_and_json() {
    let s = Scratch::new("footprint");
    let dir = s.root.join("data");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("blob"), vec![7u8; 64 * 1024]).unwrap();
    let out = s.run(["footprint", "data"], &[]);
    assert_exit(&out, 0);
    let text = stdout(&out);
    assert!(text.starts_with("data: ") && text.contains(" on disk (") && text.ends_with(" shared)\n"), "{text}");
    assert!(text.contains("64.0 KiB apparent"), "{text}");
    let json = s.run(["footprint", "data", "--format", "json"], &[]);
    assert_exit(&json, 0);
    let value: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(value["apparent_bytes"], 65536);
    assert_eq!(value["files"], 1);
    let missing = s.run(["footprint", "nope"], &[]);
    assert_exit(&missing, 1);
    assert!(stderr(&missing).starts_with("[wz error] cannot measure nope: "));
}

#[test]
fn surface_pool_list_and_checkup_shapes() {
    let s = Scratch::new("pool");
    let list = s.run(["pool", "list"], &[]);
    assert_exit(&list, 0);
    assert_eq!(stdout(&list), "0 worker(s) ready\n");
    let shutdown = s.run(["pool", "shutdown"], &[]);
    assert_exit(&shutdown, 0);
    assert_eq!(stdout(&shutdown), "halted 0 pool worker(s)\n");
    let checkup = s.run(["checkup", "--format", "json"], &[]);
    let rows: serde_json::Value = serde_json::from_slice(&checkup.stdout).unwrap();
    let rows = rows.as_array().unwrap();
    assert!(rows.len() >= 16);
    for row in rows {
        for key in ["check", "status", "detail", "hint"] {
            assert!(row.get(key).is_some(), "{row}");
        }
    }
    let skipped: Vec<_> = rows
        .iter()
        .filter(|r| r["detail"] == "needs the build path")
        .map(|r| r["check"].as_str().unwrap())
        .collect();
    assert!(skipped.is_empty(), "the build path answers every row: {skipped:?}");
    let failed = rows.iter().any(|r| r["status"] == "fail");
    assert_exit(&checkup, i32::from(failed));
}

#[test]
fn surface_kit_deploy_into_a_scratch_home() {
    // `WZ_GATE_PLUGIN` names a plugin built elsewhere (for example with a nightly
    // target dir); otherwise the plugin next to this test's whizzler is used.
    let leaf = if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else if cfg!(windows) {
        "rustc_codegen_whizzler_v2.dll"
    } else {
        "librustc_codegen_whizzler_v2.so"
    };
    let plugin = std::env::var_os("WZ_GATE_PLUGIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(BIN).parent().unwrap().join(leaf));
    if !plugin.is_file() {
        eprintln!("skipping kit deploy: {} is not built (set WZ_GATE_PLUGIN)", plugin.display());
        return;
    }
    let daemon = plugin.with_file_name(format!("whizzlerd-v2{}", std::env::consts::EXE_SUFFIX));
    let s = Scratch::new("deploy");
    let mut args = vec!["kit", "deploy", "--plugin", plugin.to_str().unwrap()];
    if daemon.is_file() {
        args.extend(["--whizzlerd", daemon.to_str().unwrap()]);
    }
    let out = s.run(&args, &[]);
    assert_exit(&out, 0);
    assert!(!stderr(&out).contains("whizzlerd not installed"), "{}", stderr(&out));
    if daemon.is_file() {
        assert!(s.home().join("bin").join(format!("whizzlerd-v2{}", std::env::consts::EXE_SUFFIX)).is_file());
    }
    assert!(stderr(&out).contains("Installed whizzler "), "{}", stderr(&out));
    // Status rows: no colour without a TTY; CARGO_TERM_COLOR=always forces it; NO_COLOR vetoes it.
    assert!(!out.stderr.contains(&0x1b), "no tty, no colour");
    let forced = s.run(&args, &[("NO_COLOR", ""), ("CARGO_TERM_COLOR", "always")]);
    assert_exit(&forced, 0);
    assert!(forced.stderr.contains(&0x1b), "always forces colour: {}", stderr(&forced));
    let vetoed = s.run(&args, &[("CARGO_TERM_COLOR", "always"), ("NO_COLOR", "1")]);
    assert_exit(&vetoed, 0);
    assert!(!vetoed.stderr.contains(&0x1b), "NO_COLOR wins");
    assert!(s.home().join("bin").join(format!("whizzler{}", std::env::consts::EXE_SUFFIX)).is_file());
    let kit = s.run(["kit", "--format", "json"], &[]);
    assert_exit(&kit, 0);
    let value: serde_json::Value = serde_json::from_slice(&kit.stdout).unwrap();
    assert!(!value["plugins"].as_array().unwrap().is_empty());
}

impl Scratch {
    /// Like `run`, from another working directory.
    fn run_in<I, S>(&self, dir: &Path, args: I, envs: &[(&str, &str)]) -> Output
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut cmd = Command::new(BIN);
        cmd.args(args).current_dir(dir);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if name.starts_with("WHIZZLER") || name.starts_with("__WHIZZLER") || name == "CARGO_TERM_COLOR" || name == "NO_COLOR" {
                cmd.env_remove(&name);
            }
        }
        cmd.env("WHIZZLER_HOME", self.home());
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("whizzler runs")
    }
}

#[test]
fn surface_multibyte_values_are_invalid_not_a_panic() {
    let s = Scratch::new("mb");
    assert_usage(
        &s.run(["depot", "trim", "--unused-for", "30é"], &[]),
        "invalid value `30é` for `--unused-for`",
        "expected an age such as 30d",
    );
    let out = s.run(["depot", "trim", "--shrink-to", "2Gé"], &[]);
    assert_exit(&out, 2);
    assert!(!stderr(&out).contains("panicked"), "{}", stderr(&out));
}

#[test]
fn surface_closed_stdout_exits_quietly() {
    let s = Scratch::new("pipe");
    for args in [&["--help"][..], &["help", "env"], &["depot", "where"], &["-V"]] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let mut cmd = Command::new(BIN);
        cmd.args(args).env("WHIZZLER_HOME", s.home()).stdout(writer).stderr(std::process::Stdio::piped());
        let out = cmd.output().unwrap();
        assert_eq!(out.status.code(), Some(0), "{args:?}: {}", stderr(&out));
        assert!(out.stderr.is_empty(), "{args:?}: {}", stderr(&out));
    }
}

#[test]
fn surface_empty_knobs_mean_unset() {
    let s = Scratch::new("knobs");
    for blank in ["", " \t"] {
        let out = s.run(["build"], &[("WHIZZLER_CPU_BUDGET", blank)]);
        assert!(!stderr(&out).contains("WHIZZLER_CPU_BUDGET"), "{}", stderr(&out));
        assert!(stderr(&out).contains("Cargo.toml"), "reached Cargo: {}", stderr(&out));
    }
    let out = s.run(["depot", "where"], &[("WHIZZLER_STORE", "")]);
    assert_exit(&out, 0);
    assert_eq!(stdout(&out), format!("{}\n", s.home().join("depot").display()));
}

#[test]
fn surface_parser_edges_exit_2() {
    let s = Scratch::new("edges");
    for args in [&["depot", "-V"][..], &["depot", "trim", "-V"], &["kit", "upgrade", "-V"]] {
        let out = s.run(args, &[]);
        assert_exit(&out, 0);
        assert!(stdout(&out).starts_with("whizzler "), "{args:?}: {}", stdout(&out));
    }
    assert_usage(&s.run(["--version=3"], &[]), "invalid value `3` for `--version`", "expected no value");
    assert_usage(&s.run(["depot", "--help=x"], &[]), "invalid value `x` for `--help`", "expected no value");
    assert_usage(&s.run(["--frob=1"], &[]), "unknown flag `--frob` for `whizzler`", "run `whizzler --help`");
    assert_usage(
        &s.run(["depot", "trim", "--frob=1"], &[]),
        "unknown flag `--frob` for `whizzler depot trim`",
        "run `whizzler depot trim --help`",
    );
    assert_usage(
        &s.run(["kit", "upgrade", "v1/../x", "--preview"], &[]),
        "invalid value `v1/../x` for `<RELEASE>`",
        "expected stable, nightly or a release tag such as v2.0.0",
    );
    assert_usage(
        &s.run(["depot", "share", "--bind", "notanaddr"], &[]),
        "invalid value `notanaddr` for `--bind`",
        "expected an address such as 127.0.0.1:7171",
    );
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bad = OsStr::from_bytes(b"v\xff1");
        let out = s.run([OsStr::new("kit"), OsStr::new("upgrade"), bad], &[]);
        assert_exit(&out, 2);
        assert!(stderr(&out).contains("for `<RELEASE>`"), "{}", stderr(&out));
        let out = s.run([OsStr::new("depot"), OsStr::new("where"), OsStr::new("--dir"), bad], &[]);
        assert_exit(&out, 2);
        assert!(stderr(&out).contains("for `--dir`"), "{}", stderr(&out));
        let attached = OsStr::from_bytes(b"--unused-for=v\xff1");
        let out = s.run([OsStr::new("depot"), OsStr::new("trim"), attached], &[]);
        assert_usage(&out, "invalid value `v\u{fffd}1` for `--unused-for`", "expected an age such as 30d");
        let out = s.run([OsStr::new("depot"), OsStr::from_bytes(b"--\xff")], &[]);
        assert_exit(&out, 2);
        assert!(stderr(&out).starts_with("[wz error] unknown flag `--\u{fffd}` for `whizzler depot"), "{}", stderr(&out));
    }
}

#[test]
fn surface_depot_commands_agree_from_a_member_dir() {
    let s = Scratch::new("member");
    let ws = s.root.join("ws");
    let sub = ws.join("sub");
    std::fs::create_dir_all(sub.join("src")).unwrap();
    std::fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"sub\"]\n").unwrap();
    std::fs::write(sub.join("Cargo.toml"), "[package]\nname = \"sub\"\nversion = \"0.1.0\"\n").unwrap();
    std::fs::write(sub.join("src/lib.rs"), "").unwrap();
    let x = s.root.join("depot-x");
    assert_exit(&s.run_in(&sub, ["depot", "pin", x.to_str().unwrap(), "--dir", sub.to_str().unwrap()], &[]), 0);
    let where_ = s.run_in(&sub, ["depot", "where"], &[]);
    assert_exit(&where_, 0);
    assert_eq!(stdout(&where_), format!("{}\n", x.display()));
    let info = s.run_in(&sub, ["depot", "info"], &[]);
    assert_exit(&info, 0);
    assert!(stdout(&info).starts_with(&format!("root       {} ", x.display())), "{}", stdout(&info));
    let trim = s.run_in(&sub, ["depot", "trim", "--unused-for", "30d"], &[]);
    assert_eq!(stdout(&trim), format!("no depot at {}\n", x.display()));
}

#[cfg(unix)]
#[test]
fn surface_trim_never_follows_a_symlinked_cache() {
    let s = Scratch::new("symlink");
    let victim = s.root.join("victim");
    std::fs::create_dir_all(victim.join("deep")).unwrap();
    std::fs::write(victim.join("precious"), "keep me").unwrap();
    std::fs::write(victim.join("deep/also"), "keep me").unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(90 * 86400);
    for f in ["precious", "deep/also"] {
        std::fs::File::options().write(true).open(victim.join(f)).unwrap().set_modified(old).unwrap();
    }
    let cache = s.home().join("cache");
    std::os::unix::fs::symlink(&victim, &cache).unwrap();
    for args in [&["depot", "trim", "--all"][..], &["depot", "trim", "--unused-for", "1d"]] {
        let out = s.run(args, &[]);
        assert_exit(&out, 0);
        assert!(
            stderr(&out).contains(&format!("[wz warn] {} is a symbolic link, so depot trim left it alone", cache.display())),
            "{}",
            stderr(&out)
        );
    }
    assert!(victim.join("precious").is_file() && victim.join("deep/also").is_file());

    // A real cache dir with a symlinked subdirectory: the link is reported, its target kept.
    std::fs::remove_file(&cache).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    std::os::unix::fs::symlink(&victim, cache.join("sub")).unwrap();
    std::fs::write(cache.join("stale"), "x").unwrap();
    std::fs::File::options().write(true).open(cache.join("stale")).unwrap().set_modified(old).unwrap();
    std::fs::write(cache.join("fresh"), "y").unwrap();
    let out = s.run(["depot", "trim", "--all"], &[]);
    assert_exit(&out, 0);
    assert!(stderr(&out).contains("sub is a symbolic link"), "{}", stderr(&out));
    assert!(victim.join("precious").is_file() && victim.join("deep/also").is_file());
    let depot = s.home().join("depot");
    assert_eq!(
        stdout(&out),
        format!(
            "no depot at {}\ntrimmed 1 entries (1 B) from {} (1 kept for the 1 h grace period)\n",
            depot.display(),
            cache.display()
        )
    );
    assert!(!cache.join("stale").exists() && cache.join("fresh").is_file());
}

#[test]
fn surface_kit_deploy_refuses_a_missing_toolchain() {
    let s = Scratch::new("tcmiss");
    let plugin = s.root.join("plugin.bin");
    std::fs::write(&plugin, "not really a plugin").unwrap();
    let out = s.run(["kit", "deploy", "--toolchain", "wz-missing-1", "--plugin", plugin.to_str().unwrap()], &[]);
    assert_exit(&out, 1);
    assert!(
        stderr(&out).starts_with("[wz error] toolchain wz-missing-1 is not installed (rustup toolchain install wz-missing-1)\n"),
        "{}",
        stderr(&out)
    );
    assert_eq!(std::fs::read_dir(s.home()).unwrap().count(), 0, "nothing written to the home");
}

#[test]
fn surface_help_env_lists_every_settable_knob() {
    let s = Scratch::new("henv");
    let out = s.run(["help", "env"], &[]);
    assert_exit(&out, 0);
    for name in ["WHIZZLER_CPU_BUDGET", "WHIZZLER_RAM_CACHE_MB", "WHIZZLER_DELTA", "WHIZZLER_STORE"] {
        assert!(stdout(&out).contains(name), "{name} missing:\n{}", stdout(&out));
    }
}

/// A `rustc` stand-in for a PATH without rustup: answers `-vV` and `--print sysroot`.
#[cfg(unix)]
fn fake_rustc_dir(s: &Scratch) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = s.root.join("fakebin");
    std::fs::create_dir_all(&dir).unwrap();
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n-vV) printf 'rustc 1.99.0 (0123456789 2026-01-01)\\nbinary: rustc\\ncommit-hash: 0123456789abcdef0123456789abcdef01234567\\nhost: x\\nrelease: 1.99.0\\n' ;;\n--print) echo {} ;;\nesac\n",
        dir.display()
    );
    let rustc = dir.join("rustc");
    std::fs::write(&rustc, script).unwrap();
    std::fs::set_permissions(&rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
    dir
}

#[cfg(unix)]
#[test]
fn surface_kit_deploy_uses_path_rustc_when_no_toolchain_is_named() {
    let s = Scratch::new("pathrustc");
    let plugin = s.root.join("plugin.bin");
    std::fs::write(&plugin, "no marker, no driver tag").unwrap();
    let path = format!("{}:/usr/bin:/bin", fake_rustc_dir(&s).display());
    let out = s.run(["kit", "deploy", "--plugin", plugin.to_str().unwrap()], &[("PATH", &path)]);
    assert_exit(&out, 0);
    let leaf = "librustc_codegen_whizzler_v2";
    let backend = s.home().join("backend");
    let marker = [backend.join(format!("{leaf}.rustc-version")), backend.join("rustc-1.99.0-012345678").join(format!("{leaf}.rustc-version"))]
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("no marker under {}: {}", backend.display(), stderr(&out)));
    let text = std::fs::read_to_string(marker).unwrap();
    assert!(text.starts_with("rustc 1.99.0 (") && text.contains("toolchain: rustc-1.99.0-012345678"), "{text}");
}

#[cfg(unix)]
#[test]
fn surface_kit_deploy_preflight_failure_writes_nothing() {
    let s = Scratch::new("preflight");
    let plugin = s.root.join("plugin.bin");
    std::fs::write(&plugin, "no marker, no driver tag").unwrap();
    let elsewhere = s.root.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::os::unix::fs::symlink(&elsewhere, s.home().join("backend")).unwrap();
    let path = format!("{}:/usr/bin:/bin", fake_rustc_dir(&s).display());
    let out = s.run(["kit", "deploy", "--plugin", plugin.to_str().unwrap()], &[("PATH", &path)]);
    assert_exit(&out, 1);
    assert!(stderr(&out).contains("is a symbolic link"), "{}", stderr(&out));
    let left: Vec<_> = std::fs::read_dir(s.home()).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(left, vec![std::ffi::OsString::from("backend")], "nothing written: no bin/, no lock");
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0);
}

// Unix: a read-only object's times are set through a read handle.
#[cfg(unix)]
#[test]
fn surface_trim_all_reports_what_the_grace_kept() {
    let s = Scratch::new("spared");
    let root = s.root.join("store");
    std::fs::create_dir_all(&root).unwrap();
    whizzler_depot::claim_root_dir(&root).unwrap();
    let depot = whizzler_depot::Depot::at(&root);
    let old = depot.bare_path(&depot.put_bytes(b"an old object").unwrap());
    let young = depot.bare_path(&depot.put_bytes(b"a young object").unwrap());
    let two_hours_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 3600);
    // Objects are read-only; the owner may still set their times.
    std::fs::File::open(&old).unwrap().set_modified(two_hours_ago).unwrap();
    let out = s.run(["depot", "trim", "--all"], &[("WHIZZLER_STORE", root.to_str().unwrap())]);
    assert_exit(&out, 0);
    let text = stdout(&out);
    assert!(text.starts_with("trimmed 1 entries ("), "{text}");
    assert!(text.ends_with(&format!(" from {} (1 kept for the 1 h grace period)\n", root.display())), "{text}");
    assert!(!text.contains("(0 B)"), "{text}");
    assert!(!old.exists() && young.exists());
}

// ---- Build path (D8.2) ----------------------------------------------------------

/// Inherited variables that would steer the scratch builds away from their defaults.
const BUILD_ENV_DROPS: &[&str] = &[
    "CARGO_TARGET_DIR",
    "CARGO_BUILD_TARGET_DIR",
    "CARGO_BUILD_TARGET",
    "CARGO_INCREMENTAL",
    "CARGO_BUILD_INCREMENTAL",
    "CARGO_PROFILE_DEV_INCREMENTAL",
    "CI",
    "CARGO_ENCODED_RUSTFLAGS",
    "RUSTFLAGS",
    "RUSTC",
    "RUSTDOC",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_RUSTC_WRAPPER",
    "RUSTUP_TOOLCHAIN",
];

impl Scratch {
    /// Writes the scratch project: a bin over a path lib whose build script reports
    /// the rustc that ran it. Returns the project directory.
    fn project(&self) -> PathBuf {
        let dir = self.root.join("proj");
        let files = [
            (
                "Cargo.toml",
                "[package]\nname = \"gateapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
                 [dependencies]\ngatelib = { path = \"gatelib\" }\n\n[workspace]\n",
            ),
            (
                "src/main.rs",
                "fn main() {\n    println!(\"sum={} gen={} rustc={}\", gatelib::add(2, 3), gatelib::GEN, gatelib::RUSTC_RELEASE);\n}\n",
            ),
            ("gatelib/Cargo.toml", "[package]\nname = \"gatelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            (
                "gatelib/build.rs",
                "fn main() {\n    let rustc = std::env::var(\"RUSTC\").unwrap();\n    \
                 let out = std::process::Command::new(rustc).arg(\"-vV\").output().unwrap();\n    \
                 let text = String::from_utf8(out.stdout).unwrap();\n    \
                 let release = text.lines().find_map(|l| l.strip_prefix(\"release: \")).unwrap_or(\"?\").to_string();\n    \
                 println!(\"cargo:rustc-env=WZ_GATE_RUSTC={release}\");\n    \
                 println!(\"cargo:rustc-env=WZ_GATE_GEN=42\");\n    \
                 println!(\"cargo:rerun-if-changed=build.rs\");\n}\n",
            ),
            (
                "gatelib/src/lib.rs",
                "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n\
                 pub const GEN: &str = env!(\"WZ_GATE_GEN\");\npub const RUSTC_RELEASE: &str = env!(\"WZ_GATE_RUSTC\");\n",
            ),
            (".gitignore", "/target\n"),
        ];
        for (rel, text) in files {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    /// `whizzler <args>` in `dir` with the build-steering variables removed.
    fn build_in(&self, dir: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new(BIN);
        cmd.args(args).current_dir(dir);
        for (name, _) in std::env::vars_os() {
            let name = name.to_string_lossy().into_owned();
            if name.starts_with("WHIZZLER")
                || name.starts_with("__WHIZZLER")
                || name == "CARGO_TERM_COLOR"
                || name == "NO_COLOR"
                || BUILD_ENV_DROPS.contains(&name.as_str())
            {
                cmd.env_remove(&name);
            }
        }
        cmd.env("WHIZZLER_HOME", self.home()).env("CARGO_TERM_COLOR", "never");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("whizzler runs")
    }
}

fn app_output(proj: &Path, profile: &str) -> String {
    let exe = proj.join("target").join(profile).join(format!("gateapp{}", std::env::consts::EXE_SUFFIX));
    let out = Command::new(&exe).output().unwrap_or_else(|e| panic!("{}: {e}", exe.display()));
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}

/// Files named `stderr` under `dir` (Cargo's captured build-script output) that mention `needle`.
fn build_script_logs_mention(dir: &Path, needle: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            build_script_logs_mention(&path, needle)
        } else {
            path.file_name() == Some(OsStr::new("stderr"))
                && std::fs::read_to_string(&path).is_ok_and(|text| text.contains(needle))
        }
    })
}

fn count_files(dir: &Path) -> usize {
    std::fs::read_dir(dir).map_or(0, |entries| {
        entries.flatten().map(|e| if e.path().is_dir() { count_files(&e.path()) } else { 1 }).sum()
    })
}

/// The rustc beside the cargo running this test.
fn sibling_rustc() -> PathBuf {
    let cargo = PathBuf::from(std::env::var_os("CARGO").expect("run under cargo"));
    cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX))
}

#[test]
fn surface_build_restores_units_after_target_is_removed() {
    let s = Scratch::new("restore");
    let proj = s.project();
    let args = ["build", "--release", "--codegen", "llvm"];
    let envs = [("WHIZZLER_REPLAY", "0"), ("WHIZZLER_BUILD_SCRIPT_CACHE_LOG", "1")];
    let first = s.build_in(&proj, &args, &envs);
    assert_exit(&first, 0);
    let expected = app_output(&proj, "release");
    assert!(expected.starts_with("sum=5 gen=42 rustc="), "{expected}");
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let second = s.build_in(&proj, &args, &envs);
    assert_exit(&second, 0);
    assert!(
        stderr(&second).contains("Restored 3 of 3 units from the whizzler depot"),
        "{}",
        stderr(&second)
    );
    assert_eq!(app_output(&proj, "release"), expected);
    // The build script itself is not rerun: its outputs come back as a depot yield (Unix only).
    assert!(!cfg!(unix) || build_script_logs_mention(&proj.join("target"), "depot yield: hit"), "no yield hit recorded");
}

#[test]
fn surface_build_restores_a_clean_commit_as_a_whole_tree() {
    let git = |dir: &Path, args: &[&str]| {
        Command::new("git")
            .args(["-c", "user.name=gate", "-c", "user.email=gate@example.invalid", "-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(dir)
            .output()
    };
    let s = Scratch::new("cast");
    let proj = s.project();
    if git(&proj, &["init", "-q"]).map_or(true, |o| !o.status.success()) {
        eprintln!("skipping whole-tree restore: git is not available");
        return;
    }
    let args = ["build", "--release", "--codegen", "llvm"];
    // Recording in the foreground keeps the test deterministic.
    let envs = [("WHIZZLER_REPLAY_SYNC", "1")];
    assert_exit(&s.build_in(&proj, &args, &envs), 0);
    assert!(git(&proj, &["add", "-A"]).unwrap().status.success());
    assert!(git(&proj, &["commit", "-qm", "gate"]).unwrap().status.success());
    let recorded = s.build_in(&proj, &args, &envs);
    assert_exit(&recorded, 0);
    let expected = app_output(&proj, "release");
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let restored = s.build_in(&proj, &args, &envs);
    assert_exit(&restored, 0);
    assert!(
        stderr(&restored).contains("whole tree restored from the whizzler depot"),
        "{}",
        stderr(&restored)
    );
    assert_eq!(app_output(&proj, "release"), expected);
    // The key covers the environment Cargo is handed, not the caller's: a user
    // RUSTC_WRAPPER (replaced by whizzler) and a Diagnostic knob leave it unchanged.
    let user_wrapper = s.root.join("user-wrapper");
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let handed = s.build_in(
        &proj,
        &args,
        &[envs[0], ("RUSTC_WRAPPER", user_wrapper.to_str().unwrap()), ("WHIZZLER_REPLAY_TRACE", "1")],
    );
    assert_exit(&handed, 0);
    assert!(stderr(&handed).contains("whole tree restored from the whizzler depot"), "{}", stderr(&handed));
    // A DriverOnly knob is keyed: the tree is built (from units), not cast.
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let driver_only = s.build_in(&proj, &args, &[envs[0], ("WHIZZLER_POOL_OFF", "1")]);
    assert_exit(&driver_only, 0);
    assert!(!stderr(&driver_only).contains("whole tree restored"), "{}", stderr(&driver_only));
    assert_eq!(app_output(&proj, "release"), expected);
}

#[cfg(unix)]
#[test]
fn surface_codegen_v2_selects_a_distinct_engine_before_cargo() {
    use std::os::unix::fs::PermissionsExt;
    if !whizzler_conductor::toolfacts::host_loads_plugin(&host_triple()) {
        return;
    }
    let s = Scratch::new("v2-dispatch");
    let proj = s.project();
    let cargo = s.root.join("capture-cargo");
    std::fs::write(&cargo, r#"#!/bin/sh
printf '%s\n' "$__WHIZZLER_GEN_ENGINE" "$__WHIZZLER_GEN_DYLIB" "$@"
"#).unwrap();
    std::fs::set_permissions(&cargo, std::fs::Permissions::from_mode(0o755)).unwrap();
    let plugin = proj.join("v2-plugin");
    std::fs::write(&plugin, b"stand-in for plugin discovery").unwrap();
    let out = s.build_in(
        &proj,
        &["build", "--codegen=whizzler-v2", "--uncached"],
        &[
            ("WHIZZLER_PIN_CARGO", cargo.to_str().unwrap()),
            ("WHIZZLER_PLUGIN", "absent-v1"),
            ("WHIZZLER_V2_PLUGIN", "v2-plugin"),
        ],
    );
    assert_exit(&out, 0);
    let text = stdout(&out);
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("whizzler-v2:"), "{text}");
    assert_eq!(std::fs::canonicalize(lines.next().unwrap()).unwrap(), plugin.canonicalize().unwrap());
    assert_eq!(lines.next(), Some("build"));
    assert!(!lines.any(|arg| arg.starts_with("--codegen")));
}

#[test]
fn surface_strict_mode_refuses_llvm_fallback_for_a_broken_plugin() {
    let s = Scratch::new("strict");
    let proj = s.project();
    let junk = s.root.join(format!("{}junk{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX));
    std::fs::write(&junk, b"not a library").unwrap();
    let missing = s.root.join("absent").join(junk.file_name().unwrap());
    let mut build = vec!["build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    for plugin in [&junk, &missing] {
        let out = s.build_in(&proj, &build, &[("WHIZZLER_STRICT", "1"), ("WHIZZLER_PLUGIN", plugin.to_str().unwrap())]);
        assert_exit(&out, 1);
        assert!(stderr(&out).contains("LLVM fallback refused"), "{}: {}", plugin.display(), stderr(&out));
        assert!(stderr(&out).contains("WHIZZLER_STRICT is set"), "{}", stderr(&out));
    }
    // Strict mode never leaves an LLVM-only marker behind.
    assert_eq!(count_files(&s.home().join("depot").join("ed1").join("wz").join("veto")), 0);
    // Without strict mode the same plugin falls back and the build succeeds.
    let relaxed = s.build_in(&proj, &build, &[("WHIZZLER_PLUGIN", junk.to_str().unwrap())]);
    assert_exit(&relaxed, 0);
    assert!(stderr(&relaxed).contains("LLVM fallback for `"), "{}", stderr(&relaxed));
    assert!(app_output(&proj, "debug").starts_with("sum=5 gen=42"));
}

#[test]
fn surface_plus_toolchain_pins_the_build() {
    let Ok(list) = Command::new("rustup").args(["toolchain", "list"]).output() else {
        eprintln!("skipping +toolchain: rustup is not available");
        return;
    };
    let names: Vec<(String, bool)> = String::from_utf8_lossy(&list.stdout)
        .lines()
        .filter_map(|line| {
            let name = line.split_whitespace().next()?.to_string();
            Some((name, line.contains("default")))
        })
        .collect();
    // Prefer a recent toolchain other than the default, so the pin is visible without
    // picking an ancient installed toolchain (e.g. 1.77.2 on newer macOS SDKs).
    let pick = names
        .iter()
        .rev()
        .find(|(name, default)| {
            !default
                && !name.starts_with("nightly")
                && (name.starts_with("stable")
                    || name.starts_with("beta")
                    || name
                        .strip_prefix("1.")
                        .and_then(|rest| rest.split('.').next())
                        .and_then(|m| m.parse::<u32>().ok())
                        .is_some_and(|minor| minor >= 85))
        })
        .or_else(|| names.iter().find(|(_, default)| *default));
    let Some((toolchain, _)) = pick else {
        eprintln!("skipping +toolchain: no toolchain installed");
        return;
    };
    let rustc = Command::new("rustup").args(["run", toolchain, "rustc", "-vV"]).output().unwrap();
    let release = String::from_utf8_lossy(&rustc.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("release: ").map(str::to_string))
        .unwrap();
    let s = Scratch::new("plustc");
    let proj = s.project();
    let plus = format!("+{toolchain}");
    let out = s.build_in(&proj, &[&plus, "build", "--codegen", "llvm"], &[]);
    assert_exit(&out, 0);
    assert_eq!(app_output(&proj, "debug"), format!("sum=5 gen=42 rustc={release}\n"));
    let bogus = s.build_in(&proj, &["+wz-gate-no-such-toolchain", "build"], &[]);
    assert_exit(&bogus, 1);
    assert!(stderr(&bogus).contains("cannot use toolchain wz-gate-no-such-toolchain"), "{}", stderr(&bogus));
}

#[test]
fn surface_build_restores_with_the_plugin() {
    // Needs a plugin and the toolchain it was built for.
    let (Some(plugin), Some(toolchain)) = (
        std::env::var("WZ_GATE_PLUGIN").ok().filter(|v| !v.is_empty()),
        std::env::var("WZ_GATE_TOOLCHAIN").ok().filter(|v| !v.is_empty()),
    ) else {
        eprintln!("skipping plugin restore: set WZ_GATE_PLUGIN and WZ_GATE_TOOLCHAIN");
        return;
    };
    let s = Scratch::new("plugin");
    let proj = s.project();
    let plus = format!("+{toolchain}");
    let mut args = vec![plus.as_str(), "build", "--release"];
    if cfg!(windows) {
        args.push("--landing-pads");
    }
    let envs = [("WHIZZLER_REPLAY", "0"), ("WHIZZLER_PLUGIN", plugin.as_str()), ("WHIZZLER_STRICT", "1")];
    let first = s.build_in(&proj, &args, &envs);
    assert_exit(&first, 0);
    let expected = app_output(&proj, "release");
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let second = s.build_in(&proj, &args, &envs);
    assert_exit(&second, 0);
    assert!(stderr(&second).contains("Restored 3 of 3 units from the whizzler depot"), "{}", stderr(&second));
    assert_eq!(app_output(&proj, "release"), expected);
}

/// Runs the wrapper role on one lone library crate in `cwd`.
fn wrap_lone_crate(s: &Scratch, cwd: &Path, envs: &[(&str, &str)]) -> (Output, PathBuf) {
    let rustc = sibling_rustc();
    std::fs::create_dir_all(cwd.join("src")).unwrap();
    std::fs::write(cwd.join("src/lib.rs"), "pub fn lone() -> u32 {\n    7\n}\n").unwrap();
    // Let the source file's mtime/ctime settle past `whizzler_depot::fsguard`'s
    // 20 ms fine settle guard on Linux and Windows before invoking the wrapper directly.
    std::thread::sleep(std::time::Duration::from_millis(30));
    let out_dir = cwd.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let rustc_text = rustc.to_str().unwrap();
    let out_text = out_dir.to_str().unwrap();
    let mut all = vec![
        ("__WHIZZLER_WRAPPER", "1"),
        ("__WHIZZLER_GEN_ENGINE", "llvm"),
        ("__WHIZZLER_TC_FINGERPRINT", "wz-gate-toolchain"),
        ("RUSTC", rustc_text),
    ];
    all.extend_from_slice(envs);
    let args = [
        rustc_text,
        "--crate-name",
        "lone",
        "--edition=2021",
        "src/lib.rs",
        "--crate-type",
        "lib",
        "--emit=dep-info,metadata,link",
        "-C",
        "metadata=0123456789abcdef",
        "-C",
        "extra-filename=-0123456789abcdef",
        "--out-dir",
        out_text,
    ];
    (s.build_in(cwd, &args, &all), out_dir.join("liblone-0123456789abcdef.rlib"))
}

#[test]
fn surface_wrapper_without_a_handed_root_runs_uncached() {
    let s = Scratch::new("noroot");
    let other_store = s.root.join("store-not-used");
    let (out, rlib) = wrap_lone_crate(&s, &s.root.join("lone"), &[("WHIZZLER_STORE", other_store.to_str().unwrap())]);
    assert_exit(&out, 0);
    assert!(rlib.is_file(), "{}", stderr(&out));
    assert_eq!(count_files(&s.home()), 0, "nothing under the home");
    assert!(!other_store.exists(), "WHIZZLER_STORE alone is not a handoff");
}

#[test]
fn surface_wrapper_stores_registry_units_under_the_handed_root() {
    let s = Scratch::new("handed");
    let proj = s.project();
    // A front-end build claims the depot.
    assert_exit(&s.build_in(&proj, &["build", "--codegen", "llvm"], &[("WHIZZLER_REPLAY", "0")]), 0);
    let depot = s.home().join("depot");
    let before = count_files(&depot);
    // A registry package: its directory has no pins and is far from the home.
    let registry = s.root.join("cargo-home/registry/src/index.example-0000/lone-1.0.0");
    let elsewhere = s.root.join("elsewhere");
    let (out, rlib) = wrap_lone_crate(
        &s,
        &registry,
        &[
            ("__WHIZZLER_CACHE_ROOT", depot.to_str().unwrap()),
            ("WHIZZLER_STORE", elsewhere.to_str().unwrap()),
            ("WHIZZLER_HOME", elsewhere.to_str().unwrap()),
        ],
    );
    assert_exit(&out, 0);
    assert!(rlib.is_file(), "{}", stderr(&out));
    assert!(count_files(&depot) > before, "the unit was stored under the handed root");
    assert!(!elsewhere.exists(), "nothing else was claimed");
}

/// The host triple of the rustc beside this test's cargo.
fn host_triple() -> String {
    let out = Command::new(sibling_rustc()).arg("-vV").output().unwrap();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| l.strip_prefix("host: ").map(str::to_string)).unwrap()
}

#[cfg(unix)]
#[test]
fn surface_codegen_knobs_reach_a_plugin_compile() {
    use std::os::unix::fs::PermissionsExt;
    let host = host_triple();
    if !["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"].contains(&host.as_str()) {
        eprintln!("skipping plugin env: {host} cannot load the plugin");
        return;
    }
    let s = Scratch::new("knobs-reach");
    // A stand-in rustc that records what a plugin compile receives.
    let bin = s.root.join("tc/bin");
    std::fs::create_dir_all(&bin).unwrap();
    let rustc = bin.join("rustc");
    let seen = s.root.join("seen");
    std::fs::write(&rustc, format!("#!/bin/sh\necho \"$@\" > '{0}.args'\nenv > '{0}.env'\n", seen.display())).unwrap();
    std::fs::set_permissions(&rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
    let plugin = s.root.join("libplugin.so");
    std::fs::write(&plugin, b"stand-in").unwrap();
    let unit = s.root.join("unit");
    std::fs::create_dir_all(unit.join("out")).unwrap();
    std::fs::write(unit.join("lib.rs"), "").unwrap();
    let rustc_text = rustc.to_str().unwrap();
    let out = s.build_in(
        &unit,
        &[rustc_text, "--crate-name", "knobbed", "lib.rs", "--crate-type", "lib", "--out-dir", "out"],
        &[
            ("__WHIZZLER_WRAPPER", "1"),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:gate"),
            ("__WHIZZLER_GEN_DYLIB", plugin.to_str().unwrap()),
            ("__WHIZZLER_TC_HOST", &host),
            ("__WHIZZLER_TC_FINGERPRINT", "gate-toolchain"),
            ("__WHIZZLER_TC_BOOTSTRAP", "nightly"),
            ("RUSTC", rustc_text),
            // AffectsCodegen knobs the plugin reads.
            ("WHIZZLER_LTO_RAW", "1"),
            ("WHIZZLER_DYLIB_LTO", "1"),
            // Front-end-only (§3.2.4): never reach a plugin unit.
            ("WHIZZLER_REMAP_OFF", "1"),
            ("WHIZZLER_MACRO_FORCE", "1"),
        ],
    );
    assert_exit(&out, 0);
    let args = std::fs::read_to_string(seen.with_extension("args")).unwrap();
    assert!(args.contains(&format!("-Zcodegen-backend={}", plugin.display())), "a plugin unit: {args}");
    let env = std::fs::read_to_string(seen.with_extension("env")).unwrap();
    for line in ["WHIZZLER_LTO_RAW=1", "WHIZZLER_DYLIB_LTO=1"] {
        assert!(env.lines().any(|l| l == line), "{line} reaches the plugin");
    }
    for name in ["WHIZZLER_REMAP_OFF=", "WHIZZLER_MACRO_FORCE="] {
        assert!(!env.lines().any(|l| l.starts_with(name)), "{name} is front-end only");
    }
}

#[cfg(unix)]
#[test]
fn surface_user_workspace_wrapper_runs_outside_the_whizzler_wrapper() {
    use std::os::unix::fs::PermissionsExt;
    let s = Scratch::new("wswrap");
    let proj = s.project();
    let log = s.root.join("ws-wrap.log");
    let wrapper = s.root.join("ws-wrap");
    std::fs::write(&wrapper, format!("#!/bin/sh\necho \"$1 $(basename \"$2\")\" >> '{}'\nexec \"$@\"\n", log.display())).unwrap();
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    let envs = [("WHIZZLER_REPLAY", "0"), ("RUSTC_WORKSPACE_WRAPPER", wrapper.to_str().unwrap())];
    let first = s.build_in(&proj, &["build", "--release", "--codegen", "llvm"], &envs);
    assert_exit(&first, 0);
    assert!(app_output(&proj, "release").starts_with("sum=5 gen=42"));
    // The user's wrapper ran outermost, with whizzler standing in for rustc inside it.
    let calls = std::fs::read_to_string(&log).unwrap();
    assert!(calls.lines().count() >= 2, "{calls}");
    let whizzler = std::fs::canonicalize(BIN).unwrap();
    for call in calls.lines() {
        let (exe, program) = call.rsplit_once(' ').unwrap();
        assert_eq!(std::fs::canonicalize(exe).unwrap(), whizzler, "{calls}");
        assert_eq!(program, "rustc", "{calls}");
    }
    // Whizzler's own role still applies inside: the units come back from the depot.
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let second = s.build_in(&proj, &["build", "--release", "--codegen", "llvm"], &envs);
    assert_exit(&second, 0);
    assert!(stderr(&second).contains("Restored 3 of 3 units from the whizzler depot"), "{}", stderr(&second));
}

#[test]
fn surface_cold_dev_builds_are_stored_unless_incremental_is_kept() {
    let s = Scratch::new("cold");
    let proj = s.project();
    let args = ["build", "--codegen", "llvm"];
    let envs = [("WHIZZLER_REPLAY", "0")];
    assert_exit(&s.build_in(&proj, &args, &envs), 0);
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let again = s.build_in(&proj, &args, &envs);
    assert_exit(&again, 0);
    assert!(stderr(&again).contains("Restored 3 of 3 units from the whizzler depot"), "{}", stderr(&again));

    let kept = Scratch::new("cold-kept");
    let proj = kept.project();
    let envs = [("WHIZZLER_REPLAY", "0"), ("WHIZZLER_COLD_INCREMENTAL", "1")];
    assert_exit(&kept.build_in(&proj, &args, &envs), 0);
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let again = kept.build_in(&proj, &args, &envs);
    assert_exit(&again, 0);
    assert!(!stderr(&again).contains("Restored 3 of 3"), "incremental units take the direct route: {}", stderr(&again));
    assert!(app_output(&proj, "debug").starts_with("sum=5 gen=42"));

    // The built profile's own `incremental` (manifest or environment) is a user choice too.
    for (tag, env_choice) in [("cold-prof-toml", None), ("cold-prof-env", Some(("CARGO_PROFILE_DEV_INCREMENTAL", "true")))] {
        let chosen = Scratch::new(tag);
        let proj = chosen.project();
        if env_choice.is_none() {
            let manifest = std::fs::read_to_string(proj.join("Cargo.toml")).unwrap();
            std::fs::write(proj.join("Cargo.toml"), format!("{manifest}\n[profile.dev]\nincremental = true\n")).unwrap();
        }
        let mut envs = vec![("WHIZZLER_REPLAY", "0")];
        envs.extend(env_choice);
        assert_exit(&chosen.build_in(&proj, &args, &envs), 0);
        std::fs::remove_dir_all(proj.join("target")).unwrap();
        let again = chosen.build_in(&proj, &args, &envs);
        assert_exit(&again, 0);
        assert!(!stderr(&again).contains("Restored 3 of 3"), "{tag}: the profile's choice is honoured: {}", stderr(&again));
    }
}

#[cfg(unix)]
#[test]
fn surface_host_macro_notes_steer_later_builds() {
    use std::os::unix::fs::PermissionsExt;
    let host = host_triple();
    if !["aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"].contains(&host.as_str()) {
        eprintln!("skipping host-macro notes: {host} cannot load the plugin");
        return;
    }
    let s = Scratch::new("macronote");
    let rustc = s.root.join("tc/bin/rustc");
    std::fs::create_dir_all(rustc.parent().unwrap()).unwrap();
    let crash = s.root.join("crash");
    // Panics like a crashing backend whenever it is handed the plugin (and `crash` exists).
    let script = format!(
        "#!/bin/sh\ncase \"$*\" in *-Zcodegen-backend=*) if [ -e '{}' ]; then echo \"thread 'rustc' panicked at backend\" >&2; exit 101; fi;; esac\nexit 0\n",
        crash.display()
    );
    std::fs::write(&rustc, script).unwrap();
    std::fs::set_permissions(&rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
    let plugin = s.root.join("libplugin.so");
    std::fs::write(&plugin, b"stand-in").unwrap();
    let unit = s.root.join("unit");
    let deps = unit.join("target/debug/deps");
    std::fs::create_dir_all(&deps).unwrap();
    std::fs::write(unit.join("lib.rs"), "").unwrap();
    let session = s.root.join("events.tsv");
    let rustc_text = rustc.to_str().unwrap();
    let wrap = |engine: &str| {
        s.build_in(
            &unit,
            &[rustc_text, "--crate-name", "hostm", "lib.rs", "--crate-type", "proc-macro", "--out-dir", "target/debug/deps"],
            &[
                ("__WHIZZLER_WRAPPER", "1"),
                ("__WHIZZLER_GEN_ENGINE", engine),
                ("__WHIZZLER_GEN_DYLIB", plugin.to_str().unwrap()),
                ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
                ("__WHIZZLER_TC_HOST", &host),
                ("__WHIZZLER_TC_FINGERPRINT", "gate-toolchain"),
                ("__WHIZZLER_TC_BOOTSTRAP", "nightly"),
                ("__WHIZZLER_SESSION", session.to_str().unwrap()),
                ("RUSTC", rustc_text),
            ],
        )
    };
    let notes = unit.join("target/debug/.wz-hostmacro");
    let records = || std::fs::read_to_string(&session).unwrap_or_default();

    std::fs::write(&crash, b"").unwrap();
    assert_exit(&wrap("whizzler:one"), 101);
    assert_eq!(count_files(&notes), 1, "the crash leaves a note");
    assert!(records().contains("hostmacro\tfallback\thostm"), "{}", records());

    assert_exit(&wrap("whizzler:one"), 0);
    assert!(records().contains("hostmacro\tnote\thostm"), "the note sends it to LLVM: {}", records());

    // A new plugin retries whizzler; success clears the note.
    std::fs::remove_file(&crash).unwrap();
    assert_exit(&wrap("whizzler:two"), 0);
    assert!(records().contains("hostmacro\tretry\thostm"), "{}", records());
    assert!(records().contains("hostmacro\tclear\thostm"), "{}", records());
    assert_eq!(count_files(&notes), 0);
}

#[test]
fn surface_background_recording_restores_a_cold_dev_tree() {
    let git = |dir: &Path, args: &[&str]| {
        Command::new("git")
            .args(["-c", "user.name=gate", "-c", "user.email=gate@example.invalid", "-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(dir)
            .output()
    };
    let s = Scratch::new("castbg");
    let proj = s.project();
    if git(&proj, &["init", "-q"]).map_or(true, |o| !o.status.success()) {
        eprintln!("skipping background recording: git is not available");
        return;
    }
    // The background listing must match the cold dev build with incremental disabled.
    let args = ["build", "--codegen", "llvm"];
    assert_exit(&s.build_in(&proj, &args, &[]), 0);
    assert!(git(&proj, &["add", "-A"]).unwrap().status.success());
    assert!(git(&proj, &["commit", "-qm", "gate"]).unwrap().status.success());
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    assert_exit(&s.build_in(&proj, &args, &[]), 0);
    let expected = app_output(&proj, "debug");
    let casts = s.home().join("depot").join("ed1").join("casts");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while count_files(&casts) == 0 || std::fs::rename(proj.join("target"), s.root.join("recorded-target")).is_err() {
        assert!(std::time::Instant::now() < deadline, "the background recorder never recorded or released target");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let restored = s.build_in(&proj, &args, &[]);
    assert_exit(&restored, 0);
    assert!(stderr(&restored).contains("whole tree restored from the whizzler depot"), "{}", stderr(&restored));
    assert_eq!(app_output(&proj, "debug"), expected);
}

/// A committed scratch project, built once so `Cargo.lock` is committed too.
fn committed_project(s: &Scratch) -> Option<PathBuf> {
    committed_project_with(s, |_| {})
}

fn committed_project_with(s: &Scratch, prepare: impl FnOnce(&Path)) -> Option<PathBuf> {
    let git = |dir: &Path, args: &[&str]| {
        Command::new("git")
            .args(["-c", "user.name=gate", "-c", "user.email=gate@example.invalid", "-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(dir)
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let proj = s.project();
    prepare(&proj);
    if !git(&proj, &["init", "-q"]) {
        return None;
    }
    assert_exit(&s.build_in(&proj, &["build", "--release", "--codegen", "llvm"], &[("WHIZZLER_REPLAY", "0")]), 0);
    assert!(git(&proj, &["add", "-A"]) && git(&proj, &["commit", "-qm", "gate"]));
    Some(proj)
}

#[test]
fn surface_whole_tree_key_follows_argument_files_in_rustflags() {
    let s = Scratch::new("castargs");
    let Some(proj) = committed_project(&s) else {
        eprintln!("skipping: git is not available");
        return;
    };
    let flags = s.root.join("flags.txt");
    std::fs::write(&flags, "-Copt-level=3\n").unwrap();
    let rustflags = format!("@{}", flags.display());
    let args = ["build", "--release", "--codegen", "llvm"];
    let envs = [("WHIZZLER_REPLAY_SYNC", "1"), ("RUSTFLAGS", rustflags.as_str())];
    assert_exit(&s.build_in(&proj, &args, &envs), 0);
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let same = s.build_in(&proj, &args, &envs);
    assert!(stderr(&same).contains("whole tree restored"), "unchanged flags restore: {}", stderr(&same));
    std::fs::write(&flags, "-Copt-level=2\n").unwrap();
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let changed = s.build_in(&proj, &args, &envs);
    assert_exit(&changed, 0);
    assert!(!stderr(&changed).contains("whole tree restored"), "a changed @file is a miss: {}", stderr(&changed));
    // An argument file that cannot be read: no whole-tree restore at all (and rustc says why).
    std::fs::remove_file(&flags).unwrap();
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let missing = s.build_in(&proj, &args, &envs);
    assert!(!stderr(&missing).contains("whole tree restored"), "{}", stderr(&missing));
}

#[cfg(target_os = "macos")]
#[test]
fn surface_whole_tree_key_follows_files_named_in_rustflags() {
    let s = Scratch::new("castsect");
    let Some(proj) = committed_project(&s) else {
        eprintln!("skipping: git is not available");
        return;
    };
    let payload = s.root.join("payload.bin");
    std::fs::write(&payload, b"WZ-PAYLOAD-ONE").unwrap();
    let rustflags = format!("-C link-arg=-Wl,-sectcreate,__DATA,__wzsect,{}", payload.display());
    let args = ["build", "--release", "--codegen", "llvm"];
    let envs = [("WHIZZLER_REPLAY_SYNC", "1"), ("RUSTFLAGS", rustflags.as_str())];
    let exe = proj.join("target/release/gateapp");
    let holds = |needle: &[u8]| std::fs::read(&exe).unwrap().windows(needle.len()).any(|w| w == needle);
    assert_exit(&s.build_in(&proj, &args, &envs), 0);
    assert!(holds(b"WZ-PAYLOAD-ONE"));
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let same = s.build_in(&proj, &args, &envs);
    assert!(stderr(&same).contains("whole tree restored"), "unchanged file restores: {}", stderr(&same));
    std::fs::write(&payload, b"WZ-PAYLOAD-TWO").unwrap();
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let changed = s.build_in(&proj, &args, &envs);
    assert_exit(&changed, 0);
    assert!(!stderr(&changed).contains("whole tree restored"), "{}", stderr(&changed));
    assert!(holds(b"WZ-PAYLOAD-TWO"), "the new bytes are linked in, never the old ones");
}

#[cfg(target_os = "macos")]
#[test]
fn surface_whole_tree_key_follows_files_named_by_build_scripts() {
    // A build script links an outside file in; whole-tree restore must match cold Cargo.
    let s = Scratch::new("castscript");
    let payload = s.root.join("bs.bin");
    std::fs::write(&payload, b"WZ-SCRIPT-ONE").unwrap();
    let script = format!(
        "fn main() {{ println!(\"cargo:rustc-link-arg-bins=-Wl,-sectcreate,__DATA,__wzbs,{}\"); }}\n",
        payload.display()
    );
    let Some(proj) = committed_project_with(&s, |proj| std::fs::write(proj.join("build.rs"), &script).unwrap()) else {
        eprintln!("skipping: git is not available");
        return;
    };
    let args = ["build", "--release", "--codegen", "llvm"];
    let envs = [("WHIZZLER_REPLAY_SYNC", "1")];
    let exe = proj.join("target/release/gateapp");
    let holds = |needle: &[u8]| std::fs::read(&exe).unwrap().windows(needle.len()).any(|w| w == needle);
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    assert_exit(&s.build_in(&proj, &args, &envs), 0);
    assert!(holds(b"WZ-SCRIPT-ONE"));
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let same = s.build_in(&proj, &args, &envs);
    assert!(stderr(&same).contains("whole tree restored"), "an unchanged outside input restores: {}", stderr(&same));
    assert!(holds(b"WZ-SCRIPT-ONE"));
    std::fs::write(&payload, b"WZ-SCRIPT-TWO").unwrap();
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let changed = s.build_in(&proj, &args, &envs);
    assert_exit(&changed, 0);
    assert!(!stderr(&changed).contains("whole tree restored"), "{}", stderr(&changed));
    assert!(holds(b"WZ-SCRIPT-TWO"), "the new bytes are linked in, never the old ones");
}

#[cfg(unix)]
#[test]
fn surface_dangling_depot_root_warns_exactly_once() {
    let s = Scratch::new("dangling");
    let proj = s.project();
    let link = s.root.join("store-link");
    std::os::unix::fs::symlink(s.root.join("gone"), &link).unwrap();
    let out = s.build_in(&proj, &["build", "--codegen", "llvm"], &[("WHIZZLER_STORE", link.to_str().unwrap())]);
    assert_exit(&out, 0);
    let text = stderr(&out);
    let warnings: Vec<&str> = text.lines().filter(|l| l.starts_with("[wz warn]")).collect();
    assert_eq!(warnings.len(), 1, "{text}");
    assert!(warnings[0].contains("which does not exist; building uncached"), "{text}");
}

#[test]
fn surface_hand_set_rustc_wrapper_runs_rustc_uncached() {
    // `RUSTC_WRAPPER=whizzler` set by hand: Cargo runs `whizzler <path to rustc> …` with no
    // marker and no handoff. argv shape wins: rustc runs, uncached, and nothing is created.
    let s = Scratch::new("handset");
    let rustc = sibling_rustc();
    let rustc_text = rustc.to_str().unwrap();
    let probe = s.run([rustc_text, "-vV"], &[]);
    assert_exit(&probe, 0);
    assert!(stdout(&probe).starts_with("rustc "), "{}", stdout(&probe));
    let unit = s.root.join("unit");
    std::fs::create_dir_all(unit.join("out")).unwrap();
    std::fs::write(unit.join("lib.rs"), "pub fn f() {}\n").unwrap();
    let compiled = s.run_in(&unit, [rustc_text, "--crate-name", "byhand", "--crate-type", "lib", "lib.rs", "--out-dir", "out"], &[]);
    assert_exit(&compiled, 0);
    assert!(unit.join("out/libbyhand.rlib").is_file(), "{}", stderr(&compiled));
    assert_eq!(count_files(&s.home()), 0, "nothing under WHIZZLER_HOME");
    assert!(std::fs::read_dir(s.home()).unwrap().next().is_none());
}

#[test]
fn surface_hand_set_wrapper_with_rustc_unset_compiles_through_cargo() {
    // RUSTC_WRAPPER=whizzler with RUSTC unset: Cargo runs `whizzler rustc -vV` and
    // `whizzler rustc --crate-name …`. Inside Cargo and outside a whizzler session that is
    // wrapper mode: rustc runs uncached and nothing is created under WHIZZLER_HOME.
    let s = Scratch::new("bare-rustc");
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let rustc_dir = sibling_rustc().parent().unwrap().to_path_buf();
    let path = std::env::join_paths(std::iter::once(rustc_dir).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap();
    let path = path.to_str().unwrap();
    let probe = s.run(["rustc", "-vV"], &[("CARGO", cargo.as_str()), ("PATH", path)]);
    assert_exit(&probe, 0);
    assert!(stdout(&probe).starts_with("rustc "), "{}", stdout(&probe));
    let proj = s.project();
    let built = Command::new(&cargo)
        .args(["build", "--quiet"])
        .current_dir(&proj)
        .env("RUSTC_WRAPPER", BIN)
        .env_remove("RUSTC")
        .env("PATH", path)
        .env("WHIZZLER_HOME", s.home())
        .env("CARGO_TARGET_DIR", proj.join("target"))
        .output()
        .unwrap();
    assert_exit(&built, 0);
    assert!(app_output(&proj, "debug").starts_with("sum=5 gen=42"));
    assert_eq!(count_files(&s.home()), 0, "nothing under WHIZZLER_HOME");
}

#[test]
fn surface_target_info_probe_without_cargo_set_is_the_wrapper() {
    // Cargo's target-info probe runs without `CARGO` in its environment. With
    // RUSTC_WRAPPER=whizzler and RUSTC unset, from a plain shell, the build must still
    // go through wrapper mode and create nothing under WHIZZLER_HOME.
    let s = Scratch::new("probe-no-cargo");
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let rustc_dir = sibling_rustc().parent().unwrap().to_path_buf();
    let path = std::env::join_paths(std::iter::once(rustc_dir).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).unwrap();
    let path = path.to_str().unwrap();
    let mut probe = Command::new(BIN);
    probe.args(["rustc", "-", "--crate-name", "___", "--print=file-names", "--crate-type", "bin"]);
    probe.env_remove("CARGO").env("PATH", path).env("WHIZZLER_HOME", s.home()).stdin(std::process::Stdio::null());
    let probe = probe.output().unwrap();
    assert_exit(&probe, 0);
    assert!(stdout(&probe).contains("___"), "{}", stdout(&probe));
    let proj = s.project();
    let built = Command::new(&cargo)
        .args(["build", "--quiet"])
        .current_dir(&proj)
        .env("RUSTC_WRAPPER", BIN)
        .env_remove("RUSTC")
        .env_remove("CARGO")
        .env("PATH", path)
        .env("WHIZZLER_HOME", s.home())
        .env("CARGO_TARGET_DIR", proj.join("target"))
        .output()
        .unwrap();
    assert_exit(&built, 0);
    assert!(app_output(&proj, "debug").starts_with("sum=5 gen=42"));
    assert_eq!(count_files(&s.home()), 0, "nothing under WHIZZLER_HOME");
}

#[test]
fn surface_whizzler_rustc_stays_cargo_rustc_without_compiler_arguments() {
    let s = Scratch::new("cargo-rustc");
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let help = s.run(["rustc", "--help"], &[("CARGO", cargo.as_str())]);
    assert_exit(&help, 0);
    assert!(stdout(&help).contains("Compile a package"), "{}", stdout(&help));
    // Inside a whizzler session a bare `rustc` is never the wrapper.
    let session = s.run(["rustc", "-vV"], &[("CARGO", cargo.as_str()), ("__WHIZZLER_SESSION", "s")]);
    assert!(!stdout(&session).starts_with("rustc "), "{}", stdout(&session));
}

#[test]
fn surface_the_recorder_listing_never_compiles() {
    // The background listing must only confirm a fresh tree: if a unit is stale (the
    // target was removed or rebuilt meanwhile), it fails instead of writing into a target
    // directory another command may be using.
    let s = Scratch::new("listing");
    let proj = s.project();
    let cargo = std::env::var("CARGO").expect("run under cargo");
    let listing = |proj: &Path| {
        Command::new(&cargo)
            .args(["build", "--message-format", "json"])
            .current_dir(proj)
            .env("RUSTC_WRAPPER", BIN)
            .env("RUSTC", sibling_rustc())
            .env("__WHIZZLER_WRAPPER", "1")
            .env("__WHIZZLER_LISTING", "1")
            .env("WHIZZLER_HOME", s.home())
            .env("CARGO_TARGET_DIR", proj.join("target"))
            .output()
            .unwrap()
    };
    let cold = listing(&proj);
    assert!(!cold.status.success(), "a listing over a stale tree fails");
    assert!(String::from_utf8_lossy(&cold.stderr).contains("nothing is compiled during a listing"), "{}", stderr(&cold));
    let built = proj.join("target/debug/deps");
    let rlibs = std::fs::read_dir(&built).map_or(0, |d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "rlib")).count());
    assert_eq!(rlibs, 0, "nothing was compiled");
    let normal = Command::new(&cargo)
        .args(["build"])
        .current_dir(&proj)
        .env("RUSTC", sibling_rustc())
        .env("CARGO_TARGET_DIR", proj.join("target"))
        .output()
        .unwrap();
    assert_exit(&normal, 0);
    let fresh = listing(&proj);
    assert_exit(&fresh, 0);
    assert!(String::from_utf8_lossy(&fresh.stdout).contains("\"fresh\":true"));
}


// ---- Part C: pool, fast edit, patch-linker (need the plugin and whizzlerd) ------

/// The plugin, the toolchain it was built for and the whizzlerd built beside it.
struct EngineKit {
    plugin: String,
    toolchain: String,
    daemon: String,
}

impl EngineKit {
    fn from_env(what: &str) -> Option<EngineKit> {
        let plugin = std::env::var("WZ_GATE_PLUGIN").ok().filter(|v| !v.is_empty());
        let toolchain = std::env::var("WZ_GATE_TOOLCHAIN").ok().filter(|v| !v.is_empty());
        let (Some(plugin), Some(toolchain)) = (plugin, toolchain) else {
            eprintln!("skipping {what}: set WZ_GATE_PLUGIN and WZ_GATE_TOOLCHAIN");
            return None;
        };
        let daemon = Path::new(&plugin).with_file_name(format!("whizzlerd-v2{}", std::env::consts::EXE_SUFFIX));
        if !daemon.is_file() {
            eprintln!("skipping {what}: no whizzlerd-v2 beside {plugin}");
            return None;
        }
        Some(EngineKit { plugin, toolchain, daemon: daemon.to_string_lossy().into_owned() })
    }

    fn plus(&self) -> String {
        format!("+{}", self.toolchain)
    }

    fn envs<'a>(&'a self, extra: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
        let mut envs = vec![("WHIZZLER_REPLAY", "0"), ("WHIZZLER_PLUGIN", self.plugin.as_str()), ("WHIZZLER_POOL_EXE", self.daemon.as_str())];
        envs.extend_from_slice(extra);
        envs
    }
}

/// The pids of the ready pool workers.
fn ready_worker_pids(s: &Scratch) -> std::collections::BTreeSet<u64> {
    let out = s.run(["pool", "list", "--format", "json"], &[]);
    assert_exit(&out, 0);
    let v: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    v["workers"].as_array().unwrap().iter().filter(|w| w["state"] == "ready").filter_map(|w| w["pid"].as_u64()).collect()
}

fn edit_file(path: &Path, from: &str, to: &str) {
    let text = std::fs::read_to_string(path).unwrap();
    assert!(text.contains(from), "{} lacks {from:?}", path.display());
    // Some file systems keep one-second times: make the change visible.
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(path, text.replacen(from, to, 1)).unwrap();
}

#[test]
fn surface_pool_lists_workers_and_never_reuses_one_across_depot_roots() {
    let Some(kit) = EngineKit::from_env("the pool case") else { return };
    let s = Scratch::new("crew");
    let proj = s.project();
    let plus = kit.plus();
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    let envs = kit.envs(&[("WHIZZLER_POOL_SIZE", "1")]);
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    let first = ready_worker_pids(&s);
    assert!(!first.is_empty(), "a plugin build leaves live workers");

    // Another depot root (WHIZZLER_STORE): the same units compile again, never on a
    // worker that served the first root.
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let other = s.root.join("other-depot");
    let other_root = other.to_string_lossy().into_owned();
    let mut envs = envs.clone();
    envs.push(("WHIZZLER_STORE", other_root.as_str()));
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    let second = ready_worker_pids(&s);
    assert!(!second.is_empty());
    assert!(first.is_disjoint(&second), "workers {first:?} were reused for another root: {second:?}");

    let halted = s.run(["pool", "shutdown"], &[]);
    assert_exit(&halted, 0);
    assert_eq!(stdout(&halted), format!("halted {} pool worker(s)\n", second.len()));
    assert!(ready_worker_pids(&s).is_empty(), "pool shutdown stops every worker");
}

/// The scratch project with a labelled function the edits below change (a body-only
/// edit of the same shape as the fast-edit gate's).
fn labelled_project(s: &Scratch) -> PathBuf {
    let proj = s.project();
    let lib = proj.join("gatelib/src/lib.rs");
    let text = std::fs::read_to_string(&lib).unwrap();
    std::fs::write(&lib, format!("{text}\n#[inline(never)]\npub fn label() -> &'static str {{\n    \"label-v1\"\n}}\n")).unwrap();
    std::fs::write(proj.join("src/main.rs"), "fn main() {\n    println!(\"sum={} label={}\", gatelib::add(2, 3), gatelib::label());\n}\n").unwrap();
    proj
}

/// Hosts where fast edit patches (§3.10).
fn fast_edit_host() -> bool {
    matches!(host_triple().as_str(), "aarch64-apple-darwin" | "x86_64-pc-windows-msvc" | "x86_64-unknown-linux-gnu" | "x86_64-apple-darwin")
}

#[test]
fn surface_fast_edit_patches_a_leaf_crate_like_a_full_build() {
    let Some(kit) = EngineKit::from_env("the fast-edit case") else { return };
    if !fast_edit_host() {
        return;
    }
    let s = Scratch::new("hot");
    let proj = labelled_project(&s);
    let plus = kit.plus();
    let envs = kit.envs(&[("WHIZZLER_HOTEDIT_EXPLAIN", "1"), ("WHIZZLER_HOTEDIT_SYNC", "1")]);
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    assert_eq!(app_output(&proj, "debug"), "sum=5 label=label-v1\n");

    edit_file(&proj.join("gatelib/src/lib.rs"), "\"label-v1\"", "\"label-v2\"");
    let patched = s.build_in(&proj, &build, &envs);
    assert_exit(&patched, 0);
    let exe = Path::new("target").join("debug").join(format!("gateapp{}", std::env::consts::EXE_SUFFIX));
    assert!(stderr(&patched).contains(&format!("Fast-patched {} in ", exe.display())), "{}", stderr(&patched));
    assert!(!stderr(&patched).contains("Compiling"), "Cargo ran: {}", stderr(&patched));
    let fast = app_output(&proj, "debug");
    assert_eq!(fast, "sum=5 label=label-v2\n");

    // A full build of the same sources prints the same.
    std::fs::remove_dir_all(proj.join("target")).unwrap();
    let full = s.build_in(&proj, &build, &kit.envs(&[("WHIZZLER_HOTEDIT_OFF", "1")]));
    assert_exit(&full, 0);
    assert_eq!(app_output(&proj, "debug"), fast);
}

/// Copies a project tree without its `target/`.
fn copy_project(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type().unwrap().is_dir() {
            if entry.file_name() != "target" {
                copy_project(&src, &dst);
            }
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

/// Fast edit patches only what it recompiles (§3.10). A library restored from the
/// depot has no baseline, and a build-script input feeds the code; in both cases the
/// build must give what the sources say, never a patch over stale code.
#[test]
fn surface_fast_edit_never_patches_over_code_it_did_not_recompile() {
    let Some(kit) = EngineKit::from_env("the stale fast-edit case") else { return };
    if !fast_edit_host() {
        return;
    }
    let s = Scratch::new("hotstale");
    let proj = labelled_project(&s);
    let build_rs = proj.join("gatelib/build.rs");
    edit_file(&build_rs, "\"cargo:rustc-env=WZ_GATE_GEN=42\"", "\"cargo:rustc-env=WZ_GATE_GEN={}\", std::env::var(\"WZ_GATE_FEED\").unwrap_or_default()");
    edit_file(&build_rs, "\"cargo:rerun-if-changed=build.rs\"", "\"cargo:rerun-if-changed=build.rs\");\n    println!(\"cargo:rerun-if-env-changed=WZ_GATE_FEED\"");
    std::fs::write(proj.join("src/main.rs"), "fn main() {\n    println!(\"sum={} label={} gen={}\", gatelib::add(2, 3), gatelib::label(), gatelib::GEN);\n}\n").unwrap();
    let plus = kit.plus();
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    let feed = |v: &'static str| kit.envs(&[("WHIZZLER_HOTEDIT_EXPLAIN", "1"), ("WHIZZLER_HOTEDIT_SYNC", "1"), ("WZ_GATE_FEED", v)]);
    assert_exit(&s.build_in(&proj, &build, &feed("a")), 0);

    // A second checkout of the same sources: gatelib comes from the depot.
    let twin = proj.with_file_name("twin");
    copy_project(&proj, &twin);
    assert_exit(&s.build_in(&twin, &build, &feed("a")), 0);
    assert_eq!(app_output(&twin, "debug"), "sum=5 label=label-v1 gen=a\n");
    edit_file(&twin.join("gatelib/src/lib.rs"), "\"label-v1\"", "\"label-v2\"");
    edit_file(&twin.join("src/main.rs"), "sum=", "total=");
    let out = s.build_in(&twin, &build, &feed("a"));
    assert_exit(&out, 0);
    assert!(!stderr(&out).contains("Fast-patched"), "gatelib has no baseline: {}", stderr(&out));
    assert_eq!(app_output(&twin, "debug"), "total=5 label=label-v2 gen=a\n");

    // The build script reads WZ_GATE_FEED: a new value with a source edit is Cargo's job.
    edit_file(&proj.join("src/main.rs"), "sum=", "total=");
    let out = s.build_in(&proj, &build, &feed("b"));
    assert_exit(&out, 0);
    assert!(!stderr(&out).contains("Fast-patched"), "{}", stderr(&out));
    assert_eq!(app_output(&proj, "debug"), "total=5 label=label-v1 gen=b\n");

    // With every input as recorded, the next edit is patched and matches the sources.
    edit_file(&proj.join("gatelib/src/lib.rs"), "\"label-v1\"", "\"label-v3\"");
    let out = s.build_in(&proj, &build, &feed("b"));
    assert_exit(&out, 0);
    assert!(stderr(&out).contains("Fast-patched"), "{}", stderr(&out));
    assert_eq!(app_output(&proj, "debug"), "total=5 label=label-v3 gen=b\n");
}

/// A binary whose own baseline is gone (a `WHIZZLER_DELTA=0` build drops it) or whose
/// recipe is empty has nothing that recompiles its sources: an edit to it together with
/// the library a sibling binary shares goes to Cargo, never a patch of the sibling alone.
#[test]
fn surface_fast_edit_needs_every_changed_binary_baseline() {
    let Some(kit) = EngineKit::from_env("the binary-baseline fast-edit case") else { return };
    if !fast_edit_host() {
        return;
    }
    let s = Scratch::new("hotbins");
    let proj = labelled_project(&s);
    std::fs::create_dir_all(proj.join("src/bin")).unwrap();
    std::fs::write(proj.join("src/bin/gatetwo.rs"), "fn main() {\n    println!(\"two label={}\", gatelib::label());\n}\n").unwrap();
    let plus = kit.plus();
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    let envs = kit.envs(&[("WHIZZLER_HOTEDIT_EXPLAIN", "1")]);
    let recipe = proj.join("target/debug/.whizzler-delta/recipes").join(format!("gateapp{}.recipe.json", std::env::consts::EXE_SUFFIX));
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    assert!(recipe.is_file(), "the executable's baseline is recorded at {}", recipe.display());

    edit_file(&proj.join("src/main.rs"), "sum=", "total=");
    assert_exit(&s.build_in(&proj, &build, &kit.envs(&[("WHIZZLER_DELTA", "0")])), 0);
    assert!(!recipe.exists(), "a build without deltas drops the baseline");
    for (round, how) in [(1, "missing"), (2, "empty")] {
        if how == "empty" {
            assert!(recipe.is_file());
            std::fs::write(&recipe, b"").unwrap();
        }
        let (from, to) = (format!("label-v{round}"), format!("label-v{}", round + 1));
        edit_file(&proj.join("gatelib/src/lib.rs"), &format!("\"{from}\""), &format!("\"{to}\""));
        let word = if round % 2 == 1 { ("total=", "sum=") } else { ("sum=", "total=") };
        edit_file(&proj.join("src/main.rs"), word.0, word.1);
        let out = s.build_in(&proj, &build, &envs);
        assert_exit(&out, 0);
        assert!(!stderr(&out).contains("Fast-patched"), "{how} recipe: {}", stderr(&out));
        assert_eq!(app_output(&proj, "debug"), format!("{}5 label={to}\n", word.1), "{how} recipe");
        let two = proj.join("target/debug").join(format!("gatetwo{}", std::env::consts::EXE_SUFFIX));
        assert_eq!(String::from_utf8(Command::new(&two).output().unwrap().stdout).unwrap(), format!("two label={to}\n"), "{how} recipe");
    }
}

/// A pooled compile reads every input fresh: a file `include_str!` reads changes the
/// library on a normal (incremental) build although no source file changed.
#[test]
fn surface_pooled_compiles_see_included_files_change() {
    let Some(kit) = EngineKit::from_env("the included-file case") else { return };
    let s = Scratch::new("included");
    let proj = labelled_project(&s);
    let lib = proj.join("gatelib/src/lib.rs");
    std::fs::write(proj.join("gatelib/note.txt"), "note-v1\n").unwrap();
    std::fs::write(&lib, format!("{}\npub fn note() -> &'static str {{ include_str!(\"../note.txt\").trim() }}\n", std::fs::read_to_string(&lib).unwrap())).unwrap();
    std::fs::write(proj.join("src/main.rs"), "fn main() {\n    println!(\"label={} note={}\", gatelib::label(), gatelib::note());\n}\n").unwrap();
    let plus = kit.plus();
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    let envs = kit.envs(&[]);
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    assert_exit(&s.build_in(&proj, &build, &envs), 0);
    for (n, word) in ["note-v2", "note-v3"].into_iter().enumerate() {
        std::fs::write(proj.join("gatelib/note.txt"), format!("{word}\n")).unwrap();
        if n == 1 {
            edit_file(&lib, "\"label-v1\"", "\"label-v2\"");
        }
        let out = s.build_in(&proj, &build, &envs);
        assert_exit(&out, 0);
        let label = if n == 1 { "label-v2" } else { "label-v1" };
        assert_eq!(app_output(&proj, "debug"), format!("label={label} note={word}\n"), "{}", stderr(&out));
    }
}

/// A module file that an include macro also reads, through a path the syntax does not
/// show (`concat!`) or from a proc macro's expansion, changes the library beyond its
/// module: fast edit and the pooled normal build both compile it in full. A plain
/// module edit is still fast-patched.
#[test]
fn surface_module_files_read_by_include_macros_compile_in_full() {
    let Some(kit) = EngineKit::from_env("the included-module case") else { return };
    let reads = [
        ("concat", "include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/m.rs\")).len()"),
        ("procmacro", "gatepm::pm_len!()"),
    ];
    for (name, read) in reads {
        let s = Scratch::new(&format!("incmod-{name}"));
        let proj = labelled_project(&s);
        let lib = proj.join("gatelib/src/lib.rs");
        let m = proj.join("gatelib/src/m.rs");
        std::fs::create_dir_all(proj.join("gatepm/src")).unwrap();
        std::fs::write(
            proj.join("gatepm/Cargo.toml"),
            "[package]\nname = \"gatepm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nproc-macro = true\n",
        )
        .unwrap();
        std::fs::write(
            proj.join("gatepm/src/lib.rs"),
            r#"use proc_macro::TokenStream;
#[proc_macro]
pub fn pm_len(_t: TokenStream) -> TokenStream {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../gatelib/src/m.rs");
    let n = std::fs::read_to_string(p).unwrap().len();
    format!("{{ const _: &[u8] = include_bytes!({p:?}); {n}usize }}").parse().unwrap()
}
"#,
        )
        .unwrap();
        let manifest = proj.join("gatelib/Cargo.toml");
        std::fs::write(&manifest, format!("{}\n[dependencies]\ngatepm = {{ path = \"../gatepm\" }}\n", std::fs::read_to_string(&manifest).unwrap()))
            .unwrap();
        std::fs::write(&m, "pub fn mv() -> u32 { 1 }\n").unwrap();
        std::fs::write(&lib, format!("{}\npub mod m;\npub fn mlen() -> usize {{ {read} }}\n", std::fs::read_to_string(&lib).unwrap())).unwrap();
        std::fs::write(
            proj.join("src/main.rs"),
            "fn main() {\n    println!(\"label={} mv={} mlen={}\", gatelib::label(), gatelib::m::mv(), gatelib::mlen());\n}\n",
        )
        .unwrap();
        let plus = kit.plus();
        let mut build = vec![plus.as_str(), "build"];
        if cfg!(windows) {
            build.push("--landing-pads");
        }
        let fast = kit.envs(&[("WHIZZLER_HOTEDIT_EXPLAIN", "1"), ("WHIZZLER_HOTEDIT_SYNC", "1")]);
        let pooled = kit.envs(&[("WHIZZLER_HOTEDIT_OFF", "1")]);
        assert_exit(&s.build_in(&proj, &build, &fast), 0);
        assert_exit(&s.build_in(&proj, &build, &fast), 0);
        let mut label = "label-v1";
        for (round, (body, envs)) in [("2222", &fast), ("333333", &pooled), ("4", &fast)].into_iter().enumerate() {
            let text = format!("pub fn mv() -> u32 {{ {body} }}\n");
            std::fs::write(&m, &text).unwrap();
            if round == 2 {
                label = "label-v2";
                edit_file(&lib, "\"label-v1\"", "\"label-v2\"");
            }
            let out = s.build_in(&proj, &build, envs);
            assert_exit(&out, 0);
            assert!(!stderr(&out).contains("Fast-patched "), "{name}: {}", stderr(&out));
            let want = format!("label={label} mv={body} mlen={}\n", text.len());
            assert_eq!(app_output(&proj, "debug"), want, "{name} round {round}: {}", stderr(&out));
        }
        if fast_edit_host() {
            edit_file(&lib, "\"label-v2\"", "\"label-v3\"");
            let out = s.build_in(&proj, &build, &fast);
            assert_exit(&out, 0);
            assert!(stderr(&out).contains("Fast-patched "), "{name}: {}", stderr(&out));
            assert_eq!(app_output(&proj, "debug"), "label=label-v3 mv=4 mlen=25\n");
        }
    }
}

/// After a fast patch the library's rlib is stale (its delta stands in for it). The
/// Cargo build that follows, with the executable's own code changed too, must link
/// cleanly: no failed link (exit 86) and no second full run. The builds after it give
/// the same answers as the sources.
#[test]
fn surface_cargo_build_after_a_fast_patch_links_cleanly() {
    let Some(kit) = EngineKit::from_env("the build-after-fast-patch case") else { return };
    if !fast_edit_host() {
        return;
    }
    let s = Scratch::new("hotthen");
    let proj = labelled_project(&s);
    let plus = kit.plus();
    let envs = kit.envs(&[("WHIZZLER_HOTEDIT_EXPLAIN", "1"), ("WHIZZLER_HOTEDIT_SYNC", "1")]);
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    let clean = |out: &Output| {
        let err = stderr(out);
        assert_exit(out, 0);
        for bad in ["exit status: 86", "delta patch of", "retrying build"] {
            assert!(!err.contains(bad), "{bad}: {err}");
        }
    };
    clean(&s.build_in(&proj, &build, &envs));
    edit_file(&proj.join("gatelib/src/lib.rs"), "\"label-v1\"", "\"label-v2\"");
    let patched = s.build_in(&proj, &build, &envs);
    clean(&patched);
    assert!(stderr(&patched).contains("Fast-patched "), "{}", stderr(&patched));

    // Fast edit stands aside (a manifest changed) and Cargo recompiles the executable.
    edit_file(&proj.join("src/main.rs"), "sum=", "total=");
    let manifest = proj.join("Cargo.toml");
    std::fs::write(&manifest, format!("{}\n# touched\n", std::fs::read_to_string(&manifest).unwrap())).unwrap();
    clean(&s.build_in(&proj, &build, &envs));
    assert_eq!(app_output(&proj, "debug"), "total=5 label=label-v2\n");

    for (from, to) in [("label-v2", "label-v3"), ("label-v3", "label-v4")] {
        edit_file(&proj.join("gatelib/src/lib.rs"), &format!("\"{from}\""), &format!("\"{to}\""));
        clean(&s.build_in(&proj, &build, &envs));
        assert_eq!(app_output(&proj, "debug"), format!("total=5 label={to}\n"));
    }
    edit_file(&proj.join("src/main.rs"), "total=", "sum=");
    clean(&s.build_in(&proj, &build, &envs));
    assert_eq!(app_output(&proj, "debug"), "sum=5 label=label-v4\n");
}

#[test]
fn surface_patch_linker_reports_patch_links() {
    let Some(kit) = EngineKit::from_env("the patch-link case") else { return };
    if !matches!(host_triple().as_str(), "aarch64-apple-darwin" | "x86_64-pc-windows-msvc") {
        return;
    }
    let s = Scratch::new("splice");
    let proj = labelled_project(&s);
    let plus = kit.plus();
    let mut build = vec![plus.as_str(), "build"];
    if cfg!(windows) {
        build.push("--landing-pads");
    }
    assert_exit(&s.build_in(&proj, &build, &kit.envs(&[])), 0);
    edit_file(&proj.join("gatelib/src/lib.rs"), "\"label-v1\"", "\"label-v3\"");
    let linked = s.build_in(
        &proj,
        &build,
        &kit.envs(&[("WHIZZLER_HOTEDIT_OFF", "1"), ("WHIZZLER_SPLICE_REPORT", "1")]),
    );
    assert_exit(&linked, 0);
    assert!(stderr(&linked).contains("Patch-linked gateapp ("), "{}", stderr(&linked));
    assert_eq!(app_output(&proj, "debug"), "sum=5 label=label-v3\n");
}

/// A crate whose build script compiles C through `cc` on PATH: the second run of the
/// build script (forced by a `rerun-if-env-changed` variable) is a C/C++ cache hit,
/// and the object it restores links into an app that prints the same answer.
#[cfg(unix)]
#[test]
fn surface_c_cache_hits_on_the_second_build_script_run() {
    let s = Scratch::new("ccache");
    let proj = s.project();
    std::fs::write(proj.join("gatelib/native.c"), "int gear_native(void) { return 41; }\n").unwrap();
    std::fs::write(
        proj.join("gatelib/build.rs"),
        "fn main() {\n    let out = std::path::PathBuf::from(std::env::var(\"OUT_DIR\").unwrap());\n    \
         let obj = out.join(\"native.o\");\n    \
         let ok = std::process::Command::new(\"cc\").args([\"-c\", \"native.c\", \"-o\"]).arg(&obj).status().unwrap().success();\n    \
         assert!(ok, \"cc failed\");\n    \
         let lib = out.join(\"libgearnative.a\");\n    \
         let _ = std::fs::remove_file(&lib);\n    \
         assert!(std::process::Command::new(\"ar\").arg(\"crs\").arg(&lib).arg(&obj).status().unwrap().success());\n    \
         println!(\"cargo:rustc-link-search=native={}\", out.display());\n    \
         println!(\"cargo:rustc-link-lib=static=gearnative\");\n    \
         println!(\"cargo:rustc-env=WZ_GATE_RUSTC=c\");\n    \
         println!(\"cargo:rustc-env=WZ_GATE_GEN=42\");\n    \
         println!(\"cargo:rerun-if-changed=build.rs\");\n    \
         println!(\"cargo:rerun-if-changed=native.c\");\n    \
         println!(\"cargo:rerun-if-env-changed=WZ_GATE_NATIVE_PASS\");\n}\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("gatelib/src/lib.rs"),
        "unsafe extern \"C\" {\n    fn gear_native() -> i32;\n}\n\n\
         pub fn add(a: i32, b: i32) -> i32 {\n    a + b + unsafe { gear_native() } - 41\n}\n\n\
         pub const GEN: &str = env!(\"WZ_GATE_GEN\");\npub const RUSTC_RELEASE: &str = env!(\"WZ_GATE_RUSTC\");\n",
    )
    .unwrap();
    let log = s.root.join("clock.tsv");
    let cc_rows = |verdict: &str| {
        std::fs::read_to_string(&log)
            .unwrap_or_default()
            .lines()
            .filter(|l| l.starts_with("cc\t") && l.ends_with(&format!("\t{verdict}")) && l.contains("native.c"))
            .count()
    };
    let build = |pass: &str| {
        s.build_in(
            &proj,
            &["build"],
            &[
                ("WZ_GATE_NATIVE_PASS", pass),
                ("WHIZZLER_TIMINGS_LOG", log.to_str().unwrap()),
                ("WHIZZLER_CC_BUILTIN", "1"),
            ],
        )
    };

    let first = build("1");
    assert_exit(&first, 0);
    assert_eq!(app_output(&proj, "debug"), "sum=5 gen=42 rustc=c\n");
    assert_eq!(cc_rows("hit"), 0, "the first compile is a miss: {}", std::fs::read_to_string(&log).unwrap_or_default());

    let second = build("2");
    assert_exit(&second, 0);
    assert!(stderr(&second).contains("Compiling gatelib"), "the build script reran: {}", stderr(&second));
    assert_eq!(cc_rows("hit"), 1, "{}", std::fs::read_to_string(&log).unwrap_or_default());
    assert_eq!(app_output(&proj, "debug"), "sum=5 gen=42 rustc=c\n");

    // Turned off, the same rerun compiles for real and records nothing.
    let off = s.build_in(&proj, &["build"], &[("WZ_GATE_NATIVE_PASS", "3"), ("WHIZZLER_TIMINGS_LOG", log.to_str().unwrap()), ("WHIZZLER_CC_OFF", "1")]);
    assert_exit(&off, 0);
    assert_eq!(cc_rows("hit"), 1);
}

/// A depot notice raised inside a compiler call (here a cached C object that fails its
/// hash check) goes to the session log, which the front end echoes, never to the
/// compiler's stderr: build scripts read that stderr (the `cc` crate's flag checks do).
#[cfg(unix)]
#[test]
fn surface_depot_notices_stay_off_a_compilers_stderr() {
    let s = Scratch::new("ccnotice");
    let proj = s.project();
    let store = s.root.join("store");
    std::fs::write(proj.join("gatelib/native.c"), "int gear_native(void) { return 41; }\n").unwrap();
    std::fs::write(
        proj.join("gatelib/build.rs"),
        "fn main() {\n    let out = std::path::PathBuf::from(std::env::var(\"OUT_DIR\").unwrap());\n    \
         let obj = out.join(\"native.o\");\n    \
         let run = std::process::Command::new(\"cc\").args([\"-c\", \"native.c\", \"-o\"]).arg(&obj).output().unwrap();\n    \
         assert!(run.status.success(), \"cc failed\");\n    \
         let pass = std::env::var(\"WZ_GATE_NATIVE_PASS\").unwrap();\n    \
         std::fs::write(format!(\"../cc-stderr-{pass}.txt\"), &run.stderr).unwrap();\n    \
         let lib = out.join(\"libgearnative.a\");\n    \
         let _ = std::fs::remove_file(&lib);\n    \
         assert!(std::process::Command::new(\"ar\").arg(\"crs\").arg(&lib).arg(&obj).status().unwrap().success());\n    \
         println!(\"cargo:rustc-link-search=native={}\", out.display());\n    \
         println!(\"cargo:rustc-link-lib=static=gearnative\");\n    \
         println!(\"cargo:rustc-env=WZ_GATE_RUSTC=c\");\n    \
         println!(\"cargo:rustc-env=WZ_GATE_GEN=42\");\n    \
         println!(\"cargo:rerun-if-changed=build.rs\");\n    \
         println!(\"cargo:rerun-if-env-changed=WZ_GATE_NATIVE_PASS\");\n}\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("gatelib/src/lib.rs"),
        "unsafe extern \"C\" {\n    fn gear_native() -> i32;\n}\n\n\
         pub fn add(a: i32, b: i32) -> i32 {\n    a + b + unsafe { gear_native() } - 41\n}\n\n\
         pub const GEN: &str = env!(\"WZ_GATE_GEN\");\npub const RUSTC_RELEASE: &str = env!(\"WZ_GATE_RUSTC\");\n",
    )
    .unwrap();
    let build = |pass: &str| {
        s.build_in(
            &proj,
            &["build"],
            &[
                ("WZ_GATE_NATIVE_PASS", pass),
                ("WHIZZLER_STORE", store.to_str().unwrap()),
                ("WHIZZLER_CC_BUILTIN", "1"),
            ],
        )
    };
    assert_exit(&build("1"), 0);
    assert_eq!(app_output(&proj, "debug"), "sum=5 gen=42 rustc=c\n");

    // Zero-fill every stored copy of the object (same size, wrong bytes).
    fn files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            match std::fs::symlink_metadata(&path) {
                Ok(m) if m.is_dir() => files(&path, out),
                Ok(m) if m.is_file() => out.push(path),
                _ => {}
            }
        }
    }
    let mut built = Vec::new();
    files(&proj.join("target"), &mut built);
    let object = built.iter().find(|p| p.file_name().is_some_and(|n| n == "native.o")).map(|p| std::fs::read(p).unwrap()).expect("native.o");
    let mut stored = Vec::new();
    files(&store, &mut stored);
    let mut spoiled = 0;
    for path in stored.iter().filter(|p| std::fs::read(p).is_ok_and(|b| b == object)) {
        std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
        std::fs::write(path, vec![0u8; object.len()]).unwrap();
        spoiled += 1;
    }
    assert!(spoiled > 0, "the object was stored");

    let second = build("2");
    assert_exit(&second, 0);
    assert_eq!(std::fs::read_to_string(proj.join("cc-stderr-2.txt")).unwrap(), "", "the compiler's stderr stays clean");
    assert!(stderr(&second).contains("failed its hash check"), "the notice is echoed by the front end: {}", stderr(&second));
    assert_eq!(app_output(&proj, "debug"), "sum=5 gen=42 rustc=c\n");
}

/// A whizzlerd stand-in that runs the real whizzlerd behind it and passes everything
/// through, except that the first `gatelib` library compile is cut off: it dies (with
/// its real worker) right before or right after forwarding rustc's `artifact` line.
#[cfg(unix)]
const CREW_CUTTER: &str = r#"
import json, os, shutil, socket, struct, subprocess, sys, tempfile
conf = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cutter.json")))
sock = sys.argv[sys.argv.index("--sock") + 1]
inner_dir = tempfile.mkdtemp(prefix="wzcut-", dir=os.path.realpath("/tmp"))
os.chmod(inner_dir, 0o700)
inner = os.path.join(inner_dir, "d.sock")
# Exactly a pool worker's environment: drop what a python launcher shim may add.
env = {k: v for k, v in os.environ.items() if k not in ("SDKROOT", "CPATH", "LIBRARY_PATH", "MANPATH", "LC_CTYPE")}
if sys.platform == "darwin" and conf.get("dyld_lib"):
    cur = env.get("DYLD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = conf["dyld_lib"] + (":" + cur if cur else "")
real = subprocess.Popen([conf["real"], "--sock", inner, "--idle-secs", "300"], stdout=subprocess.PIPE, env=env)
if real.stdout.readline().strip() != b"READY":
    shutil.rmtree(inner_dir, ignore_errors=True)
    print("ERROR the real whizzlerd did not start", flush=True)
    sys.exit(1)
inner_tok = ""
tok_path = inner + ".token"
if os.path.exists(tok_path):
    with open(tok_path) as f:
        inner_tok = f.read().strip()
try:
    os.unlink(sock)
except FileNotFoundError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock)
srv.listen(8)
srv.settimeout(1.0)
print("READY", flush=True)

def readline(s):
    buf = b""
    while True:
        c = s.recv(1)
        if not c:
            return buf if buf else None
        buf += c
        if c == b"\n":
            return buf

def take(s, n):
    buf = b""
    while len(buf) < n:
        c = s.recv(n - len(buf))
        if not c:
            return None
        buf += c
    return buf

def frame(conn, tag, payload):
    conn.sendall(tag + struct.pack(">I", len(payload)) + payload)

def die():
    open(conf["marker"], "w").write("cut\n")
    real.kill()
    real.wait()
    shutil.rmtree(inner_dir, ignore_errors=True)
    os.kill(os.getpid(), 9)

while real.poll() is None:
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        continue
    up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    up.connect(inner)
    if inner_tok:
        up.sendall(("AUTH " + inner_tok + "\n").encode())
        auth = readline(up)
        if not auth or auth.strip() != b"READY":
            conn.close()
            up.close()
            continue
    while True:
        line = readline(conn)
        if line is None:
            break
        text = line.decode(errors="replace").strip()
        if text.startswith("AUTH "):
            conn.sendall(b"READY\n")
            continue
        if text == "PING":
            up.sendall(b"PING\n")
            resp = readline(up)
            if resp is not None:
                conn.sendall(resp)
            continue
        if text == "SHUTDOWN":
            up.sendall(b"SHUTDOWN\n")
            resp = readline(up)
            if resp is not None:
                conn.sendall(resp)
            conn.close()
            up.close()
            real.wait()
            shutil.rmtree(inner_dir, ignore_errors=True)
            sys.exit(0)
        if not text.startswith("{"):
            up.sendall(line)
            resp = readline(up)
            if resp is not None:
                conn.sendall(resp)
            break
        up.sendall(line)
        args = json.loads(text).get("args", [])
        named = args[args.index("--crate-name") + 1] if "--crate-name" in args else ""
        with open(conf["marker"] + ".served", "a") as log:
            log.write(named + "\n")
        cut = named == "gatelib" and "lib" in args and not os.path.exists(conf["marker"])
        pending = b""
        while True:
            head = take(up, 5)
            if head is None:
                break
            tag, n = head[:1], struct.unpack(">I", head[1:])[0]
            body = take(up, n) or b""
            if tag != b"E" or not cut:
                if tag == b"R" and pending:
                    frame(conn, b"E", pending)
                frame(conn, tag, body)
                if tag == b"R":
                    break
                continue
            pending += body
            while b"\n" in pending:
                i = pending.index(b"\n") + 1
                one, pending = pending[:i], pending[i:]
                artifact = b'"$message_type":"artifact"' in one
                if artifact and conf["mode"] == "before-artifact":
                    die()
                frame(conn, b"E", one)
                if artifact and conf["mode"] == "after-artifact":
                    die()
        break
    conn.close()
    up.close()
"#;

#[cfg(unix)]
#[test]
fn surface_builds_survive_workers_dying_mid_compile() {
    use std::os::unix::fs::PermissionsExt;
    let Some(kit) = EngineKit::from_env("the dying-worker case") else { return };
    let Some(python) = ["/usr/bin/python3", "/usr/local/bin/python3", "/opt/homebrew/bin/python3"].into_iter().find(|p| Path::new(p).is_file())
    else {
        eprintln!("skipping the dying-worker case: no python3");
        return;
    };
    // Before the artifact line: the unit is compiled directly with rustc. After it
    // (Cargo may already compile dependents on that metadata): a fresh worker of the same
    // backend compiles it again. Either way the build succeeds and Cargo sees each line once.
    for mode in ["before-artifact", "after-artifact"] {
        let s = Scratch::new(&format!("cut-{}", &mode[..1]));
        let proj = s.project();
        let lib = proj.join("gatelib/src/lib.rs");
        let text = std::fs::read_to_string(&lib).unwrap();
        std::fs::write(&lib, format!("{text}\npub fn gate_noise() -> i32 {{\n    let gate_unused = 1;\n    7\n}}\n")).unwrap();
        let bin = s.root.join("cutter/bin");
        std::fs::create_dir_all(&bin).unwrap();
        let cutter = bin.join("whizzlerd");
        std::fs::write(&cutter, format!("#!{python}\n{CREW_CUTTER}")).unwrap();
        std::fs::set_permissions(&cutter, std::fs::Permissions::from_mode(0o755)).unwrap();
        // The pool reads the plugin a whizzlerd loads from beside it.
        std::os::unix::fs::symlink(&kit.plugin, bin.join(Path::new(&kit.plugin).file_name().unwrap())).unwrap();
        let marker = s.root.join("cutter/cut");
        let tc_sysroot = std::process::Command::new("rustc")
            .args([kit.plus().as_str(), "--print", "sysroot"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()).join("lib"))
            .filter(|p| p.is_dir());
        let conf = serde_json::json!({
            "real": kit.daemon,
            "mode": mode,
            "marker": marker,
            "dyld_lib": tc_sysroot,
        });
        std::fs::write(bin.join("cutter.json"), conf.to_string()).unwrap();
        let cutter_path = cutter.to_string_lossy().into_owned();
        let mut envs = kit.envs(&[("WHIZZLER_POOL_SIZE", "2")]);
        envs.retain(|(k, _)| *k != "WHIZZLER_POOL_EXE");
        envs.push(("WHIZZLER_POOL_EXE", cutter_path.as_str()));
        let out = s.build_in(&proj, &[kit.plus().as_str(), "build"], &envs);
        assert_exit(&out, 0);
        assert!(marker.is_file(), "{mode}: the gatelib compile was never cut off");
        let served = std::fs::read_to_string(s.root.join("cutter/cut.served")).unwrap();
        let pooled = served.lines().filter(|l| *l == "gatelib").count();
        assert_eq!(pooled, if mode == "before-artifact" { 1 } else { 2 }, "{mode}: direct rerun vs fresh worker: {served}");
        let err = stderr(&out);
        assert_eq!(err.matches("unused variable: `gate_unused`").count(), 1, "{mode}: Cargo saw the warning once: {err}");
        assert!(err.contains("`gatelib` (lib) generated 1 warning"), "{mode}: {err}");
        assert!(!err.contains("exit status: 101"), "{mode}: {err}");
        assert!(app_output(&proj, "debug").starts_with("sum=5 gen=42 rustc="), "{mode}: the app runs");
    }
}
