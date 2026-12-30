//! Calls between code from this backend and code from LLVM, on macOS.
//!
//! `mixed_abi/callee.rs` and `mixed_abi/caller.rs` are compiled by different backends, both
//! ways round, linked and run. The caller checks every result itself.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug)]
enum Backend {
    Whizzler,
    Llvm,
}

fn backend_dylib() -> PathBuf {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    bin.with_file_name("librustc_codegen_whizzler_v2.dylib")
}

fn rustc() -> PathBuf {
    std::env::var_os("RUSTC")
        .map(PathBuf::from)
        .or_else(|| option_env!("WZ_MIR_BUILD_RUSTC").map(PathBuf::from))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| "rustc".into())
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().expect("spawn");
    assert!(
        out.status.success(),
        "{cmd:?} failed with {}:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn compile(backend: Backend, target: &str, opt: &str, source: &str, out: &Path, extra: &[String]) {
    let mut cmd = Command::new(rustc());
    if let Backend::Whizzler = backend {
        cmd.arg(format!("-Zcodegen-backend={}", backend_dylib().display()));
    }
    cmd.args(["--edition=2024", "-Ccodegen-units=1", "--target", target])
        .arg(format!("-Copt-level={opt}"))
        .args(extra)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mixed_abi").join(source))
        .arg("-o")
        .arg(out)
        .env("RUSTC_BOOTSTRAP", "1")
        .env_remove("WHIZZLER_V2_EMITTER")
        .env_remove("RUSTC_WRAPPER");
    run(&mut cmd);
}

fn check(target: &str) {
    let dir = std::env::temp_dir().join(format!("wz_mixed_abi_{target}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for opt in ["0", "3"] {
        for (callee, caller) in [
            (Backend::Whizzler, Backend::Llvm),
            (Backend::Llvm, Backend::Whizzler),
            (Backend::Whizzler, Backend::Whizzler),
        ] {
            let tag = format!("{callee:?}_{caller:?}_{opt}");
            let sub = dir.join(&tag);
            fs::create_dir_all(&sub).unwrap();
            let lib = sub.join("libmixed_abi_callee.rlib");
            let exe = sub.join(format!("caller_{tag}"));
            compile(callee, target, opt, "callee.rs", &lib, &["--crate-name=mixed_abi_callee".into()]);
            let dep = format!("--extern=mixed_abi_callee={}", lib.display());
            compile(caller, target, opt, "caller.rs", &exe, &[dep]);
            run(Command::new("codesign").args(["-s", "-", "-f"]).arg(&exe));
            assert_eq!(run(&mut Command::new(&exe)), "ok\n", "{tag}");
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn calls_cross_between_whizzler_and_llvm_on_arm64() {
    check("aarch64-apple-darwin");
}

/// Needs Rosetta and the `x86_64-apple-darwin` standard library, and passes without them.
#[test]
fn calls_cross_between_whizzler_and_llvm_on_x86_64() {
    let target = "x86_64-apple-darwin";
    let rosetta = Command::new("arch").args(["-x86_64", "/usr/bin/true"]).status();
    let libdir = run(Command::new(rustc()).args(["--print=target-libdir", "--target", target]));
    if !rosetta.is_ok_and(|s| s.success()) || !Path::new(libdir.trim()).is_dir() {
        eprintln!("skipped: {target} programs cannot be built and run here");
        return;
    }
    check(target);
}
