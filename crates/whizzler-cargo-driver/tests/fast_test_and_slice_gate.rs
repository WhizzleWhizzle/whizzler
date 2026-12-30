//! End-to-end integration gates for:
//! 1. Zero-Cargo direct & fast-patch `whizzler test <filter>` (`test_fast`)
//! 2. Lock-free concurrent target-directory slot isolation (`slot_lock`)
//! 3. Cold isolated single-module AST test slicing (`test_slice`)

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

fn whizzler_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_whizzler"))
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wz-fast-test-gate-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_whizzler(cwd: &Path, home: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(whizzler_bin());
    cmd.args(args)
        .current_dir(cwd)
        .env("WHIZZLER_HOME", home)
        .env("WHIZZLER_HOTEDIT_SYNC", "1")
        .env_remove("CARGO_TARGET_DIR")
        .env_remove("WHIZZLER_STORE")
        .env_remove("WHIZZLER_TEST_SLICE")
        .env_remove("WHIZZLER_LOCK_SLOTS")
        .env_remove("WHIZZLER_FAST_TEST_OFF");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn whizzler")
}

#[test]
fn lock_free_slot_bypasses_held_cargo_lock_without_blocking() {
    let root = scratch("lock-slot");
    let home = root.join("home");
    let ws = root.join("ws");
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"slot_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("src/lib.rs"),
        "pub fn double(x: i32) -> i32 { x * 2 }\n\
         #[cfg(test)]\nmod tests {\n    #[test]\n    fn doubles() { assert_eq!(super::double(21), 42); }\n}\n",
    )
    .unwrap();

    // Hold an exclusive lock on `target/debug/.cargo-lock`, simulating a sibling `cargo check`.
    let debug_dir = ws.join("target/debug");
    std::fs::create_dir_all(&debug_dir).unwrap();
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(debug_dir.join(".cargo-lock"))
        .unwrap();
    lock_file.try_lock().expect("acquire simulated sibling cargo lock");

    let started = Instant::now();
    let out = run_whizzler(
        &ws,
        &home,
        &["test", "--codegen", "llvm", "--lib", "doubles"],
        &[("WHIZZLER_TEST_SLICE", "0")],
    );
    let elapsed = started.elapsed();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "lock-free slot test failed in {elapsed:?}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("using lock-free slot 0"),
        "expected lock-free slot note on stderr, got:\n{stderr}"
    );
    assert!(stdout.contains("1 passed"), "expected test output on stdout:\n{stdout}");
    assert!(
        elapsed < Duration::from_secs(60),
        "test should not block behind sibling lock; took {elapsed:?}"
    );
    assert!(
        home.join("slots").is_dir(),
        "slot directory should be created under WHIZZLER_HOME/slots"
    );

    drop(lock_file);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn isolated_slice_skips_heavy_build_script_and_runs_pure_unit_tests() {
    let root = scratch("slice-e2e");
    let home = root.join("home");
    let ws = root.join("ws");
    std::fs::create_dir_all(ws.join("crates/light/src")).unwrap();
    std::fs::create_dir_all(ws.join("crates/heavy_cmd/src")).unwrap();
    std::fs::create_dir_all(ws.join("crates/monolith/src/feature")).unwrap();

    std::fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n").unwrap();

    // Light pure-Rust crate.
    std::fs::write(
        ws.join("crates/light/Cargo.toml"),
        "[package]\nname = \"light-types\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/light/src/lib.rs"),
        "pub mod nav { #[derive(Clone, Debug, PartialEq, Eq)] pub struct Scope { pub id: u64 } }\n",
    )
    .unwrap();

    // Heavy sibling workspace crate whose build.rs would fail if compiled opaquely!
    std::fs::write(
        ws.join("crates/heavy_cmd/Cargo.toml"),
        "[package]\nname = \"heavy-cmd\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nlight-types = { path = \"../light\" }\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/heavy_cmd/build.rs"),
        "fn main() { panic!(\"heavy-cmd build.rs must never execute when sliced\"); }\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/heavy_cmd/src/lib.rs"),
        "pub use light_types::nav;\npub mod bus;\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/heavy_cmd/src/bus.rs"),
        "pub fn publish_bump(x: u64) -> u64 { x + 10 }\n\
         pub fn unreached_heavy() { compile_error!(\"unreached item must be pruned\"); }\n",
    )
    .unwrap();

    // Monolith crate whose build.rs would ALSO fail if compiled unsliced!
    std::fs::write(
        ws.join("crates/monolith/Cargo.toml"),
        "[package]\nname = \"mega-app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nheavy-cmd = { path = \"../heavy_cmd\" }\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/monolith/build.rs"),
        "fn main() { panic!(\"mega-app build.rs must never execute when sliced\"); }\n",
    )
    .unwrap();
    std::fs::write(ws.join("crates/monolith/fixture.txt"), "slice-ok").unwrap();
    std::fs::write(
        ws.join("crates/monolith/src/lib.rs"),
        "pub(crate) use heavy_cmd::nav;\npub(crate) use heavy_cmd::bus;\nmod feature;\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/monolith/src/feature.rs"),
        "use crate::nav::Scope;\npub mod cache;\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("crates/monolith/src/feature/cache.rs"),
        "use crate::feature::Scope;\n\
         const FIXTURE: &str = include_str!(\"../../fixture.txt\");\n\
         pub fn eval(scope: &Scope) -> u64 { crate::bus::publish_bump(scope.id) }\n\
         pub fn unused_desktop_boot() { compile_error!(\"unreached monolith code must be pruned\"); }\n\
         #[cfg(test)]\nmod tests {\n\
             use super::*;\n\
             #[test]\n\
             fn computes_in_slice() {\n\
                 assert_eq!(eval(&Scope { id: 32 }), 42);\n\
                 assert_eq!(FIXTURE, \"slice-ok\");\n\
                 assert!(std::path::Path::new(env!(\"CARGO_MANIFEST_DIR\")).join(\"fixture.txt\").is_file());\n\
             }\n\
         }\n",
    )
    .unwrap();

    // Auto-slice triggers automatically because `mega-app` has a `build.rs` and a filter was given.
    let out = run_whizzler(
        &ws,
        &home,
        &["test", "--codegen", "llvm", "-p", "mega-app", "--lib", "cache"],
        &[("WHIZZLER_TEST_SLICE_EXPLAIN", "1")],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "sliced test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("[wz slice] compiled 1 isolated test in `mega-app`"),
        "expected [wz slice] summary on stderr, got:\n{stderr}"
    );
    assert!(stdout.contains("1 passed"), "expected 1 passed test on stdout:\n{stdout}");

    // Warm repeat after a 1-line edit inside cache.rs must pick up the new behavior cleanly.
    let updated = std::fs::read_to_string(ws.join("crates/monolith/src/feature/cache.rs"))
        .unwrap()
        .replace("assert_eq!(eval(&Scope { id: 32 }), 42);", "assert_eq!(eval(&Scope { id: 33 }), 43);");
    std::fs::write(ws.join("crates/monolith/src/feature/cache.rs"), updated).unwrap();

    let out2 = run_whizzler(
        &ws,
        &home,
        &["test", "--codegen", "llvm", "-p", "mega-app", "--lib", "cache"],
        &[],
    );
    assert!(
        out2.status.success(),
        "warm sliced edit failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );

    let _ = std::fs::remove_dir_all(&root);
}

fn installed_v2_backend() -> Option<(PathBuf, PathBuf)> {
    let plugin = ["WHIZZLER_BACKEND_PLUGIN", "WHIZZLER_V2_PLUGIN", "WHIZZLER_PLUGIN"]
        .into_iter()
        .find_map(|k| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".whizzler/backend/librustc_codegen_whizzler_v2.dylib")));
    let daemon = std::env::var_os("WHIZZLER_POOL_EXE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".whizzler/bin/whizzlerd-v2")));
    match (plugin, daemon) {
        (Some(p), Some(d)) if p.is_file() && d.is_file() => Some((p, d)),
        _ => None,
    }
}

#[test]
fn zero_cargo_direct_and_fast_patch_test_execution() {
    let Some((plugin, daemon)) = installed_v2_backend() else {
        eprintln!("skipping live v2 fast-patch test: installed ~/.whizzler backend not present");
        return;
    };

    let root = scratch("fast-patch-test");
    let home = root.join("home");
    let ws = root.join("ws");
    std::fs::create_dir_all(&home).unwrap();
    #[cfg(unix)]
    if let Some(backend_dir) = plugin.parent() {
        let _ = std::os::unix::fs::symlink(backend_dir, home.join("backend"));
    }
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"patch_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        ws.join("src/lib.rs"),
        "pub fn val() -> i32 { 10 }\n\
         #[cfg(test)]\nmod tests {\n\
             #[test]\nfn test_a() { assert_eq!(super::val(), 10); }\n\
             #[test]\nfn test_b() { assert_eq!(super::val() * 2, 20); }\n\
         }\n",
    )
    .unwrap();

    let plugin_str = plugin.to_string_lossy().into_owned();
    let daemon_str = daemon.to_string_lossy().into_owned();
    let base_env = [
        ("WHIZZLER_V2_PLUGIN", plugin_str.as_str()),
        ("WHIZZLER_PLUGIN", plugin_str.as_str()),
        ("WHIZZLER_POOL_EXE", daemon_str.as_str()),
        ("WHIZZLER_TEST_SLICE", "0"),
    ];

    // 1. Cold test run warms HotState + HotHarness.
    let out1 = run_whizzler(&ws, &home, &["+1.101.0", "test", "--lib", "test_a"], &base_env);
    assert!(
        out1.status.success(),
        "initial test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(String::from_utf8_lossy(&out1.stdout).contains("test tests::test_a ... ok"));
    let hot_state = ws.join("target/debug/.whizzler-delta/hot-state-test.json");
    assert!(hot_state.is_file() || ws.join("target/debug/.whizzler-delta/hot-state.json").is_file());

    // 2. Switching filter to `test_b` (no source edits) runs directly without Cargo!
    let t0 = Instant::now();
    let out2 = run_whizzler(&ws, &home, &["+1.101.0", "test", "--lib", "test_b"], &base_env);
    let direct_ms = t0.elapsed().as_millis();
    assert!(
        out2.status.success(),
        "unchanged direct filter switch failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let out2_stdout = String::from_utf8_lossy(&out2.stdout);
    let out2_stderr = String::from_utf8_lossy(&out2.stderr);
    assert!(out2_stdout.contains("test tests::test_b ... ok"), "{out2_stdout}");
    assert!(!out2_stdout.contains("test_a"), "filter must only run test_b:\n{out2_stdout}");
    assert!(
        !out2_stderr.contains("Finished `test` profile"),
        "unchanged direct test should skip Cargo completely (took {direct_ms}ms):\n{out2_stderr}"
    );

    // 3. Body edit breaking `test_b` -> fast-patches harness in place and returns exit 101!
    std::fs::write(
        ws.join("src/lib.rs"),
        "pub fn val() -> i32 { 11 }\n\
         #[cfg(test)]\nmod tests {\n\
             #[test]\nfn test_a() { assert_eq!(super::val(), 10); }\n\
             #[test]\nfn test_b() { assert_eq!(super::val() * 2, 20); }\n\
         }\n",
    )
    .unwrap();
    let out3 = run_whizzler(&ws, &home, &["+1.101.0", "test", "--lib", "test_b"], &base_env);
    let out3_stderr = String::from_utf8_lossy(&out3.stderr);
    let out3_stdout = String::from_utf8_lossy(&out3.stdout);
    assert_eq!(
        out3.status.code(),
        Some(101),
        "broken body edit should exit 101:\nstdout:\n{out3_stdout}\nstderr:\n{out3_stderr}"
    );
    assert!(
        out3_stderr.contains("Fast-patched"),
        "expected in-place Fast-patched test harness:\nstderr:\n{out3_stderr}\nstdout:\n{out3_stdout}"
    );
    assert!(
        hot_state.is_file() || ws.join("target/debug/.whizzler-delta/hot-state.json").is_file(),
        "test failure must preserve hot-state-test.json for the next TDD edit"
    );

    // 4. Fixing `val()` back -> fast-patches again and passes!
    std::fs::write(
        ws.join("src/lib.rs"),
        "pub fn val() -> i32 { 10 }\n\
         #[cfg(test)]\nmod tests {\n\
             #[test]\nfn test_a() { assert_eq!(super::val(), 10); }\n\
             #[test]\nfn test_b() { assert_eq!(super::val() * 2, 20); }\n\
         }\n",
    )
    .unwrap();
    let out4 = run_whizzler(&ws, &home, &["+1.101.0", "test", "--lib", "test_b"], &base_env);
    let out4_stderr = String::from_utf8_lossy(&out4.stderr);
    assert!(
        out4.status.success(),
        "fixed body edit should pass:\nstdout:\n{}\nstderr:\n{out4_stderr}",
        String::from_utf8_lossy(&out4.stdout)
    );
    assert!(
        out4_stderr.contains("Fast-patched"),
        "expected second Fast-patched TDD hit:\n{out4_stderr}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
