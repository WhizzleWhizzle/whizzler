//! Run with WHIZZLER_BACKEND_PLUGIN and WHIZZLER_DAEMON_BIN set to a matching v2 kit.
#![cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")
))]

use std::env;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use whizzler_conductor::splice::image::delta_sidecars;

struct Trial(PathBuf);

impl Trial {
    fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(self.0.join("ws"));
        for (key, _) in env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("WHIZZLER_")
                || name.starts_with("__WHIZZLER_")
                || name.starts_with("CARGO_BUILD_")
                || name.starts_with("CARGO_PROFILE_")
                || matches!(
                    name.as_ref(),
                    "RUSTFLAGS"
                        | "CARGO_ENCODED_RUSTFLAGS"
                        | "RUSTC_WRAPPER"
                        | "RUSTC_WORKSPACE_WRAPPER"
                )
            {
                cmd.env_remove(key);
            }
        }
        cmd.env("WHIZZLER_HOME", self.0.join("w"))
            .env("WHIZZLER_STRICT", "1")
            .env("WHIZZLER_HOTEDIT_SYNC", "1")
            .env("CARGO_HOME", self.0.join("cargo"))
            .env("CARGO_TARGET_DIR", self.0.join("target"))
            .env("CARGO_INCREMENTAL", "1");
        cmd
    }

    fn driver(&self) -> Command {
        self.command(&self.0.join("w/bin/whizzler"))
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        let _ = self.driver().args(["pool", "shutdown"]).output();
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{cmd:?}\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

// Support both the deps directory and Cargo's per-unit build layout.
fn artifact(debug: &Path, prefix: &str, suffix: &str) -> PathBuf {
    let mut dirs = vec![debug.join("deps"), debug.join("build")];
    let mut found = Vec::new();
    while let Some(dir) = dirs.pop() {
        if !dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_dir() {
                dirs.push(entry.path());
            } else if let Some(hash) = entry
                .file_name()
                .to_str()
                .and_then(|s| s.strip_prefix(prefix))
                .and_then(|s| s.strip_suffix(suffix))
                && !hash.is_empty()
                && hash.bytes().all(|b| b.is_ascii_hexdigit())
            {
                found.push(entry.path());
            }
        }
    }
    assert_eq!(found.len(), 1, "{found:?}");
    found.pop().unwrap()
}

#[test]
fn ordinary_links_rebuild_delta_inputs_for_binaries_and_tests() {
    let (Some(plugin), Some(daemon)) = (
        env::var_os("WHIZZLER_BACKEND_PLUGIN"),
        env::var_os("WHIZZLER_DAEMON_BIN").or_else(|| env::var_os("WHIZZLER_POOL_EXE")),
    ) else {
        eprintln!("skipping no-splice test without a v2 plugin and daemon");
        return;
    };
    for test in [false, true] {
        let root = Path::new("/tmp").canonicalize().unwrap().join(format!(
            "wz-{}",
            whizzler_conductor::session::mint_token_hex()
        ));
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        let trial = Trial(root);
        let ws = trial.0.join("ws");
        let debug = trial.0.join("target/debug");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("leaf/src")).unwrap();
        fs::DirBuilder::new()
            .mode(0o700)
            .create(trial.0.join("w"))
            .unwrap();
        run(trial
            .command(Path::new(env!("CARGO_BIN_EXE_whizzler")))
            .args(["kit", "deploy", "--plugin"])
            .arg(fs::canonicalize(&plugin).unwrap())
            .arg("--whizzlerd")
            .arg(fs::canonicalize(&daemon).unwrap()));

        fs::write(
            ws.join("Cargo.toml"),
            r#"[package]
name = "probe"
version = "0.1.0"
edition = "2021"
[dependencies]
leaf = { path = "leaf" }
[workspace]
members = ["leaf"]
default-members = ["."]
"#,
        )
        .unwrap();
        fs::write(
            ws.join("leaf/Cargo.toml"),
            "[package]\nname='leaf'\nversion='0.1.0'\nedition='2021'\n",
        )
        .unwrap();
        fs::write(
            ws.join("src/main.rs"),
            r#"fn main() { println!("{}", leaf::read()); }
#[test]
fn live() { main(); }
"#,
        )
        .unwrap();
        let edit = |value: &str| {
            fs::write(
                ws.join("leaf/src/lib.rs"),
                format!("pub fn read() -> &'static str {{ \"{value}\" }}\n"),
            )
            .unwrap();
        };
        let check = |off: bool, expected: &str| {
            let mut build = trial.driver();
            if test {
                build.args(["test", "--no-run"]);
            } else {
                build.arg("build");
            }
            build.args(["--offline", "--bin", "probe", "-j", "4"]);
            if off {
                build.env("WHIZZLER_SPLICE_OFF", "1");
            }
            run(&mut build);
            let out = if test {
                run(Command::new(artifact(&debug, "probe-", "")).args([
                    "--exact",
                    "live",
                    "--nocapture",
                ]))
            } else {
                run(&mut Command::new(debug.join("probe")))
            };
            assert!(
                out.contains(expected),
                "test={test} off={off} expected {expected}, got {out}"
            );
            fs::read(debug.join(".wz-config-id")).unwrap()
        };

        edit("DR_LIB_000");
        let enabled = check(false, "DR_LIB_000");
        edit("DR_LIB_001");
        check(false, "DR_LIB_001");
        let delta = delta_sidecars(&artifact(&debug, "libleaf-", ".rlib"));
        // Even hosts that took a full link must retire orphaned sidecars.
        fs::create_dir_all(delta.object.parent().unwrap()).unwrap();
        for file in [&delta.object, &delta.roots] {
            if !file.exists() {
                fs::write(file, b"orphan").unwrap();
            }
        }
        let disabled = check(true, "DR_LIB_001"); // No source change on the switch.
        assert_ne!(enabled, disabled);
        assert!(!delta.object.exists() && !delta.roots.exists());
        edit("DR_LIB_002");
        assert_eq!(disabled, check(true, "DR_LIB_002"));
        assert_eq!(enabled, check(false, "DR_LIB_002"));
    }
}
