//! End-to-end parity and fail-closed verification for opt-in producer-side
//! `WHIZZLER_FAST_DEPS_SKIP` providers in `librustc_codegen_whizzler_v2`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_fast_deps_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn backend_dylib_path() -> PathBuf {
    let bin_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let target_dir = bin_exe
        .parent()
        .expect("whizzlerd-v2 must live in target dir");
    let filename = if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else if cfg!(target_os = "windows") {
        "rustc_codegen_whizzler_v2.dll"
    } else {
        "librustc_codegen_whizzler_v2.so"
    };
    let direct = target_dir.join(filename);
    if direct.is_file() {
        return direct;
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("debug")
        .join(filename);
    assert!(fallback.is_file(), "could not locate {filename}");
    fallback
}

fn rustc_path() -> PathBuf {
    if let Ok(rustc) = std::env::var("RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    if let Some(rustc) = option_env!("WZ_MIR_BUILD_RUSTC") {
        let p = PathBuf::from(rustc);
        if p.is_file() {
            return p;
        }
    }
    if let Ok(out) = Command::new("rustup")
        .args(["which", "--toolchain", "1.101.0", "rustc"])
        .output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("rustc")
}

fn run_rustc(
    cwd: &Path,
    src_path: &Path,
    out_dir: &Path,
    crate_name: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> Output {
    fs::create_dir_all(out_dir).expect("create out dir");
    let mut cmd = Command::new(rustc_path());
    cmd.arg(format!(
        "-Zcodegen-backend={}",
        backend_dylib_path().display()
    ))
    .arg(format!("--crate-name={crate_name}"))
    .arg("--edition=2024")
    .arg("--out-dir")
    .arg(out_dir)
    .args(args)
    .arg(src_path)
    .current_dir(cwd)
    .env("RUSTC_BOOTSTRAP", "1")
    .env_remove("RUSTC_WRAPPER")
    .env_remove("WHIZZLER_V2_EMITTER")
    .env_remove("WHIZZLER_FAST_DEPS_SKIP");
    if !cfg!(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"),
        all(target_arch = "x86_64", any(target_os = "linux", target_os = "macos")),
        all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    )) {
        cmd.env("WHIZZLER_V2_EMITTER", "ir-only");
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn rustc")
}

const PARITY_DEP_SRC: &str = r#"
pub struct Accumulator {
    values: Vec<u32>,
}

impl Accumulator {
    pub fn new(cap: usize) -> Self {
        Self { values: Vec::with_capacity(cap) }
    }

    pub fn push(&mut self, v: u32) {
        self.values.push(v);
    }

    pub fn sum(&self) -> u32 {
        let mut total = 0u32;
        for &v in &self.values {
            total = total.wrapping_add(v);
        }
        total
    }
}

pub fn plain_compute(a: u32, b: u32) -> u32 {
    let unused_local = a ^ b;
    let mut acc = Accumulator::new(4);
    acc.push(a);
    acc.push(b);
    acc.sum().wrapping_add(a.wrapping_mul(3))
}

pub fn generic_pair<T: Copy>(x: T) -> (T, T) {
    (x, x)
}

pub fn with_closure(xs: &[u32], bias: u32) -> u32 {
    let f = |v: u32| v.wrapping_add(bias);
    let mut out = 0u32;
    for &x in xs {
        out = out.wrapping_add(f(x));
    }
    out
}

pub fn rpit_range(n: u32) -> impl Iterator<Item = u32> {
    (0..n).map(|i| i.wrapping_mul(2))
}

pub async fn async_add(a: u32, b: u32) -> u32 {
    let p = plain_compute(a, b);
    p.wrapping_add(1)
}

pub const fn const_mix(a: u32, b: u32) -> u32 {
    a.wrapping_add(b) ^ 0x5a5a_5a5a
}

pub const MAGIC: u32 = const_mix(7, 11);
pub static TABLE: [u32; 2] = [MAGIC, const_mix(1, 2)];

pub fn bits_to_f32(bits: u32) -> f32 {
    // SAFETY: every 32-bit pattern is a valid `f32`.
    unsafe { core::mem::transmute::<u32, f32>(bits) }
}

fn dead_helper() -> u32 {
    42
}
"#;

const PLAIN_BORROWCK_ERR_SRC: &str = r#"
pub fn plain_borrowck_bug() -> i32 {
    let mut x = 1;
    let r = &mut x;
    let s = &x;
    *r = 2;
    *s
}
"#;

#[test]
fn eligible_registry_dep_rlib_is_byte_identical_with_fast_deps_skip() {
    let tmp = TempDirGuard(unique_temp_dir("parity"));
    let cargo_home = tmp.0.join(".cargo");
    let cargo_home_s = cargo_home.to_string_lossy().into_owned();
    let pkg_dir = cargo_home.join("registry/src/index.crates.io-test/parity_dep-0.1.0");
    let src_dir = pkg_dir.join("src");
    fs::create_dir_all(&src_dir).expect("create fake registry crate dir");
    let lib_rs = src_dir.join("lib.rs");
    fs::write(&lib_rs, PARITY_DEP_SRC).expect("write parity_dep source");

    let args = [
        "--crate-type=rlib",
        "-Copt-level=0",
        "-Ccodegen-units=1",
        "--cap-lints",
        "allow",
    ];

    let out_off = tmp.0.join("out_off");
    let res_off = run_rustc(
        &tmp.0,
        &lib_rs,
        &out_off,
        "parity_dep",
        &args,
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "0")],
    );
    assert!(
        res_off.status.success(),
        "baseline compile failed:\n{}",
        String::from_utf8_lossy(&res_off.stderr)
    );

    let out_on = tmp.0.join("out_on");
    let res_on = run_rustc(
        &tmp.0,
        &lib_rs,
        &out_on,
        "parity_dep",
        &args,
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
    );
    assert!(
        res_on.status.success(),
        "fast_deps_skip compile failed:\n{}",
        String::from_utf8_lossy(&res_on.stderr)
    );

    let bytes_off = fs::read(out_off.join("libparity_dep.rlib")).expect("read baseline rlib");
    let bytes_on = fs::read(out_on.join("libparity_dep.rlib")).expect("read fast_deps rlib");
    assert!(!bytes_off.is_empty());
    assert_eq!(
        bytes_off, bytes_on,
        "WHIZZLER_FAST_DEPS_SKIP=1 must produce a byte-identical .rlib vs WHIZZLER_FAST_DEPS_SKIP=0"
    );

    // Relative source path resolved against SourceMap::working_dir must also match cleanly.
    let out_rel = tmp.0.join("out_rel");
    let res_rel = run_rustc(
        &pkg_dir,
        Path::new("src/lib.rs"),
        &out_rel,
        "parity_dep",
        &args,
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
    );
    assert!(
        res_rel.status.success(),
        "relative-path fast_deps_skip compile failed:\n{}",
        String::from_utf8_lossy(&res_rel.stderr)
    );
}

#[test]
fn eligible_registry_dep_skips_plain_borrowck_but_delegates_closures_async_and_rpit() {
    let tmp = TempDirGuard(unique_temp_dir("borrowck_scope"));
    let cargo_home = tmp.0.join("custom_ch");
    let cargo_home_s = cargo_home.to_string_lossy().into_owned();
    let reg_src = cargo_home.join("registry/src/index.crates.io-test/probe_dep-0.1.0/src");
    fs::create_dir_all(&reg_src).expect("create fake registry dir");

    let plain_rs = reg_src.join("plain.rs");
    fs::write(&plain_rs, PLAIN_BORROWCK_ERR_SRC).expect("write plain borrowck test");
    let eligible_args = [
        "--crate-type=rlib",
        "-Copt-level=0",
        "-Ccodegen-units=1",
        "--cap-lints",
        "allow",
    ];

    let baseline = run_rustc(
        &tmp.0,
        &plain_rs,
        &tmp.0.join("out_base"),
        "probe_plain",
        &eligible_args,
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "0")],
    );
    assert!(!baseline.status.success(), "stock borrowck must reject E0502");
    assert!(String::from_utf8_lossy(&baseline.stderr).contains("E0502"));

    let skipped = run_rustc(
        &tmp.0,
        &plain_rs,
        &tmp.0.join("out_skip"),
        "probe_plain",
        &eligible_args,
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
    );
    assert!(
        skipped.status.success(),
        "eligible custom CARGO_HOME dep plain fn should bypass mir_borrowck when opted in:\n{}",
        String::from_utf8_lossy(&skipped.stderr)
    );

    // Direct backend invocations with WHIZZLER_PGO / WHIZZLER_LTO active MUST fail closed.
    for (k, v) in [("WHIZZLER_PGO", "record"), ("WHIZZLER_LTO", "thin")] {
        let out = run_rustc(
            &tmp.0,
            &plain_rs,
            &tmp.0.join(format!("out_env_{k}")),
            "probe_plain",
            &eligible_args,
            &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1"), (k, v)],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("E0502"),
            "{k}={v} must fail closed to stock mir_borrowck:\n{stderr}"
        );
    }

    for (name, src) in [
        (
            "closure",
            "pub fn bad_closure() -> i32 { let f = || { let mut x = 1; let r = &mut x; let s = &x; *r = 2; *s }; f() }\n",
        ),
        (
            "async_fn",
            "pub async fn bad_async() -> i32 { let mut x = 1; let r = &mut x; let s = &x; *r = 2; *s }\n",
        ),
        (
            "rpit",
            "pub fn bad_rpit() -> impl core::fmt::Debug { let mut x = 1i32; let r = &mut x; let s = &x; *r = 2; *s }\n",
        ),
    ] {
        let p = reg_src.join(format!("{name}.rs"));
        fs::write(&p, src).expect("write delegated borrowck test");
        let out = run_rustc(
            &tmp.0,
            &p,
            &tmp.0.join(format!("out_{name}")),
            &format!("probe_{name}"),
            &eligible_args,
            &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("E0502"),
            "case `{name}` must delegate to stock mir_borrowck even with WHIZZLER_FAST_DEPS_SKIP=1:\n{stderr}"
        );
    }
}

#[test]
fn workspace_and_rustlib_crates_always_run_full_borrowck() {
    let tmp = TempDirGuard(unique_temp_dir("workspace_fail_closed"));
    let cargo_home = tmp.0.join(".cargo");
    let cargo_home_s = cargo_home.to_string_lossy().into_owned();
    let args = [
        "--crate-type=rlib",
        "-Copt-level=0",
        "-Ccodegen-units=1",
        "--cap-lints",
        "allow",
    ];

    for (tag, rel) in [
        ("workspace", "my_workspace/crates/app/src/lib.rs"),
        ("spoof_cargo", "my_workspace/cargo/registry/src/local/src/lib.rs"),
        ("spoof_dot_cargo", "my_workspace/.cargo/registry/src/local/src/lib.rs"),
        ("rustlib", "sysroot/lib/rustlib/src/rust/library/fake_core/src/lib.rs"),
    ] {
        let path = tmp.0.join(rel);
        fs::create_dir_all(path.parent().unwrap()).expect("create source parent dir");
        fs::write(&path, PLAIN_BORROWCK_ERR_SRC).expect("write source");
        let out = run_rustc(
            &tmp.0,
            &path,
            &tmp.0.join(format!("out_{tag}")),
            &format!("ws_{tag}"),
            &args,
            &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("E0502"),
            "`{tag}` crate must never skip borrowck even with WHIZZLER_FAST_DEPS_SKIP=1:\n{stderr}"
        );
    }
}

#[test]
fn ineligible_flags_and_malformed_env_fail_closed() {
    let tmp = TempDirGuard(unique_temp_dir("flags_fail_closed"));
    let cargo_home = tmp.0.join(".cargo");
    let cargo_home_s = cargo_home.to_string_lossy().into_owned();
    let reg_src = cargo_home.join("registry/src/index.crates.io-test/gate_dep-0.1.0/src/lib.rs");
    fs::create_dir_all(reg_src.parent().unwrap()).expect("create fake registry dir");
    fs::write(&reg_src, PLAIN_BORROWCK_ERR_SRC).expect("write source");

    let cases: [(&str, &str, &[&str]); 6] = [
        (
            "force_warn",
            "gate_dep",
            &[
                "--crate-type=rlib",
                "-Copt-level=0",
                "--cap-lints",
                "allow",
                "--force-warn",
                "dead-code",
            ],
        ),
        (
            "opt_level_2",
            "gate_dep",
            &["--crate-type=rlib", "-Copt-level=2", "--cap-lints", "allow"],
        ),
        (
            "missing_cap_lints",
            "gate_dep",
            &["--crate-type=rlib", "-Copt-level=0"],
        ),
        (
            "build_script",
            "build_script_build",
            &["--crate-type=rlib", "-Copt-level=0", "--cap-lints", "allow"],
        ),
        (
            "metadata_only",
            "gate_dep",
            &[
                "--crate-type=rlib",
                "-Copt-level=0",
                "--cap-lints",
                "allow",
                "--emit=metadata",
            ],
        ),
        (
            "non_rlib_dylib",
            "gate_dep",
            &["--crate-type=dylib", "-Copt-level=0", "--cap-lints", "allow"],
        ),
    ];

    for (tag, crate_name, args) in cases {
        let out = run_rustc(
            &tmp.0,
            &reg_src,
            &tmp.0.join(format!("out_{tag}")),
            crate_name,
            args,
            &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "1")],
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("E0502"),
            "fail-closed case `{tag}` must still run full borrowck:\n{stderr}"
        );
    }

    let bad_env = run_rustc(
        &tmp.0,
        &reg_src,
        &tmp.0.join("out_bad_env"),
        "gate_dep",
        &["--crate-type=rlib", "-Copt-level=0", "--cap-lints", "allow"],
        &[("CARGO_HOME", &cargo_home_s), ("WHIZZLER_FAST_DEPS_SKIP", "maybe")],
    );
    let bad_stderr = String::from_utf8_lossy(&bad_env.stderr);
    assert!(!bad_env.status.success());
    assert!(
        bad_stderr.contains("invalid WHIZZLER_FAST_DEPS_SKIP value"),
        "malformed WHIZZLER_FAST_DEPS_SKIP must fail in init():\n{bad_stderr}"
    );
}
