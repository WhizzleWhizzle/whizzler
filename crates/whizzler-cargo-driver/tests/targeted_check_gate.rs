//! Targeted `whizzler check` / dirty-crate `whizzler clippy` gate: verifies the
//! body-only AST classifier, `pool/wire` targeted-check contract, and end-to-end
//! two-crate (`corelib -> app`) workspace behavior.

#[allow(dead_code)]
#[path = "../src/hotedit/analysis/classify.rs"]
mod classify;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use whizzler_conductor::pool::wire::{CrewOrder, parse_reply_with_fallback};

#[cfg(target_os = "macos")]
const BACKEND: &str = "librustc_codegen_whizzler_v2.dylib";
#[cfg(target_os = "linux")]
const BACKEND: &str = "librustc_codegen_whizzler_v2.so";
#[cfg(windows)]
const BACKEND: &str = "rustc_codegen_whizzler_v2.dll";
const EXE: &str = std::env::consts::EXE_SUFFIX;

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = if cfg!(windows) {
            env::temp_dir().join(format!("wz-{tag}-{}-{n}", std::process::id()))
        } else {
            PathBuf::from(format!("/tmp/wz-{tag}-{}-{n}", std::process::id()))
        };
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("cargo-home")).unwrap();
        fs::create_dir_all(root.join("home")).unwrap();
        Self { root }
    }

    fn ws(&self) -> PathBuf {
        self.root.join("ws")
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn whizzler_cmd(
        &self,
        whizzler: &Path,
        staged: Option<&(PathBuf, Option<PathBuf>)>,
    ) -> Command {
        let mut cmd = Command::new(whizzler);
        for (k, _) in env::vars_os() {
            let k = k.to_string_lossy();
            if k.starts_with("WHIZZLER") || k.starts_with("__WHIZZLER") {
                cmd.env_remove(k.as_ref());
            }
        }
        for k in [
            "RUSTC_BOOTSTRAP",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "CARGO_TARGET_DIR",
            "CARGO_BUILD_BUILD_DIR",
            "CARGO_INCREMENTAL",
            "CARGO_BUILD_INCREMENTAL",
            "CI",
        ] {
            cmd.env_remove(k);
        }
        cmd.env("WHIZZLER_HOME", self.home())
            .env("CARGO_HOME", self.root.join("cargo-home"))
            .env("CARGO_TERM_COLOR", "never")
            .env("WHIZZLER_HOTEDIT_EXPLAIN", "1");
        if let Some((plugin, daemon)) = staged {
            if let Some(pdir) = plugin.parent()
                && pdir.join("core.manifest.json").is_file()
            {
                let bdir = self.home().join("backend");
                let _ = fs::create_dir_all(&bdir);
                for leaf in ["core.manifest.json", "libwhizzler_core.dylib", "libwhizzler_core.so", "whizzler_core.dll"] {
                    if pdir.join(leaf).is_file() && !bdir.join(leaf).exists() {
                        let _ = fs::copy(pdir.join(leaf), bdir.join(leaf));
                    }
                }
            }
            cmd.env("WHIZZLER_PLUGIN", plugin)
                .env("WHIZZLER_PLUGIN_ALLOW_UNTRUSTED", "1");
            if let Some(d) = daemon {
                cmd.env("WHIZZLER_POOL_EXE", d);
            }
        }
        cmd
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
        let _ = self.whizzler_cmd(&bin, None).args(["pool", "shutdown"]).output();
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn discover_staged() -> (Option<(PathBuf, Option<PathBuf>)>, bool) {
    let explicit_plugin = ["WHIZZLER_BACKEND_PLUGIN", "WHIZZLER_PLUGIN", "WZ_GATE_PLUGIN"]
        .into_iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.is_empty()).map(PathBuf::from));
    let explicit_daemon = ["WHIZZLER_DAEMON_BIN", "WHIZZLER_POOL_EXE"]
        .into_iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.is_empty()).map(PathBuf::from));
    let wzd = format!("whizzlerd-v2{EXE}");
    if let Some(plugin) = explicit_plugin {
        assert!(plugin.is_file(), "explicit plugin missing: {}", plugin.display());
        let daemon = explicit_daemon
            .or_else(|| plugin.parent().map(|d| d.join(&wzd)).filter(|p| p.is_file()))
            .or_else(|| {
                plugin
                    .parent()
                    .and_then(Path::parent)
                    .map(|d| d.join("bin").join(&wzd))
                    .filter(|p| p.is_file())
            });
        return (Some((plugin, daemon)), true);
    }
    let repo_v2 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|r| r.join("v2/crates/wz-mir/target"));
    let home_wz = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(|h| PathBuf::from(h).join(".whizzler"));
    let mut dirs = Vec::new();
    if let Some(v2) = repo_v2 {
        dirs.push((v2.join("release").join(BACKEND), v2.join("release").join(&wzd)));
        dirs.push((v2.join("debug").join(BACKEND), v2.join("debug").join(&wzd)));
    }
    if let Some(h) = home_wz {
        dirs.push((h.join("backend").join(BACKEND), h.join("bin").join(&wzd)));
    }
    for (p, d) in dirs {
        if p.is_file() {
            return (Some((p, explicit_daemon.or_else(|| d.is_file().then_some(d)))), false);
        }
    }
    (None, false)
}

fn run_ws(
    scratch: &Scratch,
    whizzler: &Path,
    staged: Option<&(PathBuf, Option<PathBuf>)>,
    args: &[&str],
) -> Output {
    scratch
        .whizzler_cmd(whizzler, staged)
        .current_dir(scratch.ws())
        .args(args)
        .output()
        .expect("spawn whizzler")
}

fn write_two_crate_ws(ws: &Path) {
    fs::create_dir_all(ws.join("corelib/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"corelib\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("corelib/Cargo.toml"),
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("corelib/src/lib.rs"),
        "pub fn compute(x: i32) -> i32 {\n    x.wrapping_add(1)\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ncorelib = { path = \"../corelib\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/main.rs"),
        "fn main() {\n    let v = corelib::compute(10) + corelib::untouched(2);\n    println!(\"{v}\");\n}\n",
    )
    .unwrap();
}

#[test]
fn classifier_soundness_and_wire_contract() {
    let old = "pub fn f(x: i32) -> i32 { x + 1 }\npub fn g() -> i32 { 2 }\n";
    let body_only = "pub fn f(x: i32) -> i32 { x + 42 }\npub fn g() -> i32 { 2 }\n";
    let base_fp = classify::FileInterface::analyze(old).expect("analyze baseline");
    let body_fp = classify::FileInterface::analyze(body_only).expect("analyze body edit");
    assert_eq!(base_fp.fingerprint, body_fp.fingerprint, "body-only edit must keep identical interface fingerprint");

    let sig_change = "pub fn f(x: i64) -> i64 { x + 1 }\npub fn g() -> i32 { 2 }\n";
    let sig_fp = classify::FileInterface::analyze(sig_change).expect("analyze sig edit");
    assert_ne!(base_fp.fingerprint, sig_fp.fingerprint, "signature change must change interface fingerprint");

    let rpit_old = "pub fn mk() -> impl Copy { 1u32 }\n";
    let rpit_new = "pub fn mk() -> impl Copy { 1u64 }\n";
    let rpit_a = classify::FileInterface::analyze(rpit_old).expect("analyze rpit old");
    let rpit_b = classify::FileInterface::analyze(rpit_new).expect("analyze rpit new");
    assert_ne!(rpit_a.fingerprint, rpit_b.fingerprint, "RPIT body edit changes hidden opaque type and must fail closed");

    let order = CrewOrder {
        cwd: PathBuf::from("/tmp"),
        args: vec!["rustc".into()],
        targeted_check: true,
        changed_files: vec![PathBuf::from("/tmp/lib.rs")],
        ..CrewOrder::default()
    };
    let wire = order.render_line();
    assert!(wire.contains("\"targeted_check\":true"), "wire missing targeted_check: {wire}");
    assert!(wire.contains("changed_files"), "wire missing changed_files: {wire}");

    let (reply, reason) = parse_reply_with_fallback(
        br#"{"ok":true,"exit_code":0,"compile_ms":1.5,"delta_hit":false,"fallback_reason":"macro changed"}"#,
    )
    .expect("parse reply");
    assert!(reply.ok);
    assert_eq!(reason.as_deref(), Some("macro changed"));
}

#[test]
fn two_crate_check_body_error_signature_and_clippy_e2e() {
    let whizzler = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let (staged, _explicit) = discover_staged();
    let scratch = Scratch::new("targeted-check-e2e");
    write_two_crate_ws(&scratch.ws());

    // 1. Cold check seeds analysis state.
    let cold = run_ws(&scratch, &whizzler, staged.as_ref(), &["check", "--workspace"]);
    assert!(
        cold.status.success(),
        "cold check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cold.stdout),
        String::from_utf8_lossy(&cold.stderr)
    );

    // 2. Unchanged warm check must succeed quickly (no-op hit).
    let noop = run_ws(&scratch, &whizzler, staged.as_ref(), &["check", "--workspace"]);
    assert!(
        noop.status.success(),
        "unchanged check failed:\n{}",
        String::from_utf8_lossy(&noop.stderr)
    );

    // 3. Body-only clean edit in `corelib`: must pass.
    let core_lib = scratch.ws().join("corelib/src/lib.rs");
    fs::write(
        &core_lib,
        "pub fn compute(x: i32) -> i32 {\n    x.wrapping_add(99)\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    let clean_edit = run_ws(&scratch, &whizzler, staged.as_ref(), &["check", "--workspace"]);
    let clean_stderr = String::from_utf8_lossy(&clean_edit.stderr);
    assert!(
        clean_edit.status.success(),
        "body-only clean edit failed:\n{clean_stderr}"
    );
    if staged.as_ref().is_some_and(|(_, d)| d.is_some()) {
        assert!(
            clean_stderr.contains("analysis: verified"),
            "expected targeted check fast-path hit (`analysis: verified`), got:\n{clean_stderr}"
        );
    }

    // 4. Body-only type error in `corelib`: must fail non-zero with E0308 diagnostic.
    fs::write(
        &core_lib,
        "pub fn compute(x: i32) -> i32 {\n    \"not_an_i32\"\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    let err_edit = run_ws(&scratch, &whizzler, staged.as_ref(), &["check", "--workspace"]);
    let err_stderr = String::from_utf8_lossy(&err_edit.stderr);
    assert!(
        !err_edit.status.success(),
        "body-only type error MUST fail check! stderr:\n{err_stderr}"
    );
    assert!(
        err_stderr.contains("E0308") || err_stderr.contains("mismatched types"),
        "expected E0308 / mismatched types diagnostic, got:\n{err_stderr}"
    );
    if staged.as_ref().is_some_and(|(_, d)| d.is_some()) {
        assert!(
            err_stderr.contains("analysis: caught error"),
            "expected targeted check fast-fail hit (`analysis: caught error`), got:\n{err_stderr}"
        );
    }

    // 5. Restore valid body, then make a signature change that breaks downstream `app`:
    // must fall back to full Cargo and report the downstream error in `app/src/main.rs`.
    fs::write(
        &core_lib,
        "pub fn compute(x: i32, _y: i32) -> i32 {\n    x.wrapping_add(1)\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    let sig_edit = run_ws(&scratch, &whizzler, staged.as_ref(), &["check", "--workspace"]);
    let sig_stderr = String::from_utf8_lossy(&sig_edit.stderr);
    assert!(
        !sig_edit.status.success(),
        "signature change breaking downstream app MUST fail check! stderr:\n{sig_stderr}"
    );
    assert!(
        sig_stderr.contains("app/src/main.rs") || sig_stderr.contains("E0061"),
        "expected downstream error in app/src/main.rs (E0061), got:\n{sig_stderr}"
    );

    // Restore valid signature so clippy test runs on clean workspace.
    fs::write(
        &core_lib,
        "pub fn compute(x: i32) -> i32 {\n    x.wrapping_add(1)\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
    )
    .unwrap();
    let cold_clippy = run_ws(
        &scratch,
        &whizzler,
        staged.as_ref(),
        &["clippy", "--workspace", "--", "-D", "warnings"],
    );
    if cold_clippy.status.success() {
        // 6a. Clean body edit in `corelib` must hit dirty-crate clippy fast path (`analysis: verified`).
        fs::write(
            &core_lib,
            "pub fn compute(x: i32) -> i32 {\n    x.wrapping_add(7)\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
        )
        .unwrap();
        let clean_clippy = run_ws(
            &scratch,
            &whizzler,
            staged.as_ref(),
            &["clippy", "--workspace", "--", "-D", "warnings"],
        );
        let clean_clip_stderr = String::from_utf8_lossy(&clean_clippy.stderr);
        assert!(
            clean_clippy.status.success(),
            "dirty-crate clippy clean body edit failed:\n{clean_clip_stderr}"
        );
        if staged.as_ref().is_some_and(|(_, d)| d.is_some()) {
            assert!(
                clean_clip_stderr.contains("analysis: verified"),
                "expected dirty-crate clippy fast-path hit (`analysis: verified`), got:\n{clean_clip_stderr}"
            );
        }

        // 6b. Trigger a clippy warning in `corelib`'s body (`x + 0` -> clippy::identity_op).
        fs::write(
            &core_lib,
            "pub fn compute(x: i32) -> i32 {\n    x + 0\n}\n\npub fn untouched(x: i32) -> i32 {\n    x * 2\n}\n",
        )
        .unwrap();
        let dirty_clippy = run_ws(
            &scratch,
            &whizzler,
            staged.as_ref(),
            &["clippy", "--workspace", "--", "-D", "warnings"],
        );
        let clip_stderr = String::from_utf8_lossy(&dirty_clippy.stderr);
        assert!(
            !dirty_clippy.status.success(),
            "dirty-crate clippy -D warnings MUST catch identity_op! stderr:\n{clip_stderr}"
        );
        assert!(
            clip_stderr.contains("identity_op") || clip_stderr.contains("no effect"),
            "expected clippy::identity_op diagnostic, got:\n{clip_stderr}"
        );
        if staged.as_ref().is_some_and(|(_, d)| d.is_some()) {
            assert!(
                clip_stderr.contains("analysis: caught error"),
                "expected dirty-crate clippy fast-fail hit (`analysis: caught error`), got:\n{clip_stderr}"
            );
        }
    }
}
