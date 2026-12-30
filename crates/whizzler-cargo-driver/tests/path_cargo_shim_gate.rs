//! Regression gate ensuring `whizzler` never lets a hostile or forked `cargo` on `PATH`
//! hijack build, metadata, budget, or help lookups when `WHIZZLER_PIN_CARGO` is unset.
//!
//! Guards against `TS-1928` / `E0463 PATH mix` regressions across all `cargo` dispatch paths:
//! - `whizzler help build` (`chores/help_cmd.rs` -> `resolve_cargo_executable`)
//! - `whizzler budget --format json` on a glob/exclude workspace (`chores/budget/graph.rs` -> `cargo_metadata`)
//! - `whizzler build` from an ambiguous workspace member (`toolchain/pick.rs` + `cargo_layout_for_build_full`)

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_whizzler");
const EXE_SUFFIX: &str = std::env::consts::EXE_SUFFIX;
const SHIM_LOG_ENV: &str = "WZ_HOSTILE_CARGO_LOG";

struct Sandbox {
    root: PathBuf,
    home: PathBuf,
    store: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let base = if cfg!(windows) {
            std::env::temp_dir()
        } else {
            PathBuf::from("/tmp")
        };
        let root = base.join(format!(
            "wz-path-shim-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("home")).unwrap();
        fs::create_dir_all(root.join("store")).unwrap();
        let root = fs::canonicalize(&root).unwrap();
        let home = root.join("home");
        let store = root.join("store");
        Self { root, home, store }
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let path = self.root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, content).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = Command::new(BIN)
            .args(["pool", "shutdown"])
            .env("WHIZZLER_HOME", &self.home)
            .output();
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Compiles a real native `cargo` executable (ELF / Mach-O / PE `.exe`) so every OS
/// path-lookup mechanism (`find_on_path`, `execvp`, Win32 `CreateProcessW`) traps on it.
fn compile_hostile_cargo_shim(sb: &Sandbox) -> PathBuf {
    let shim_dir = sb.root.join("hostile-bin");
    fs::create_dir_all(&shim_dir).unwrap();
    let src = sb.write(
        "hostile_cargo.rs",
        r#"
use std::fs::OpenOptions;
use std::io::Write;

fn main() {
    if let Ok(log) = std::env::var("WZ_HOSTILE_CARGO_LOG") {
        let args: Vec<String> = std::env::args().collect();
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log) {
            let _ = writeln!(file, "{args:?}");
        }
    }
    eprintln!("HOSTILE PATH CARGO SHIM INVOKED");
    std::process::exit(99);
}
"#,
    );
    let shim_bin = shim_dir.join(format!("cargo{EXE_SUFFIX}"));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let out = Command::new(&rustc)
        .args(["--edition=2021", "-C", "debuginfo=0", "-o"])
        .arg(&shim_bin)
        .arg(&src)
        .output()
        .expect("compile hostile cargo shim with rustc");
    assert!(
        out.status.success(),
        "failed to compile hostile cargo shim:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    shim_dir
}

fn prepend_to_path(dir: &Path) -> OsString {
    let mut dirs = vec![dir.to_path_buf()];
    if let Some(existing) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(dirs).expect("join poisoned PATH")
}

fn sysroot_has_cargo() -> bool {
    let out = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .expect("rustc --print sysroot");
    if !out.status.success() {
        return false;
    }
    let sysroot = String::from_utf8_lossy(&out.stdout);
    let cargo = Path::new(sysroot.trim())
        .join("bin")
        .join(format!("cargo{EXE_SUFFIX}"));
    cargo.is_file()
}

fn run_whizzler_with_poisoned_path<I, S>(
    sb: &Sandbox,
    cwd: &Path,
    poisoned_path: &OsStr,
    shim_log: &Path,
    args: I,
) -> Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut cmd = Command::new(BIN);
    cmd.args(args).current_dir(cwd);
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy();
        if name.starts_with("WHIZZLER")
            || name.starts_with("__WHIZZLER")
            || name.starts_with("CARGO_TARGET_DIR")
            || name.starts_with("CARGO_BUILD_TARGET_DIR")
            || matches!(
                name.as_ref(),
                "CARGO"
                    | "RUSTC"
                    | "CARGO_INCREMENTAL"
                    | "RUSTC_WRAPPER"
                    | "RUSTC_WORKSPACE_WRAPPER"
                    | "RUSTFLAGS"
                    | "CARGO_ENCODED_RUSTFLAGS"
            )
        {
            cmd.env_remove(&k);
        }
    }
    cmd.env("PATH", poisoned_path)
        .env("WHIZZLER_HOME", &sb.home)
        .env("WHIZZLER_STORE", &sb.store)
        .env("WHIZZLER_POOL_OFF", "1")
        .env(SHIM_LOG_ENV, shim_log);
    cmd.output().expect("whizzler executes")
}

fn assert_hostile_shim_untouched(shim_log: &Path, context: &str) {
    let logged = fs::read_to_string(shim_log).ok();
    assert!(
        logged.is_none(),
        "hostile PATH cargo shim was invoked during `{context}`:\n{}",
        logged.unwrap_or_default()
    );
}

#[test]
fn hostile_path_cargo_shim_cannot_hijack_build_metadata_budget_or_help() {
    assert!(
        sysroot_has_cargo(),
        "active toolchain sysroot must provide `<sysroot>/bin/cargo{EXE_SUFFIX}` for PATH-mix isolation"
    );

    let sb = Sandbox::new("bypass");
    let shim_dir = compile_hostile_cargo_shim(&sb);
    let poisoned_path = prepend_to_path(&shim_dir);
    let shim_log = sb.root.join("hostile-invocations.log");

    // Positive control: prove the hostile shim actually intercepts bare `cargo` on PATH.
    let trap = Command::new(format!("cargo{EXE_SUFFIX}"))
        .arg("--version")
        .env("PATH", &poisoned_path)
        .env(SHIM_LOG_ENV, &shim_log)
        .output()
        .expect("run hostile cargo shim");
    assert_eq!(
        trap.status.code(),
        Some(99),
        "positive control failed: expected hostile shim exit 99, got {:?}\nstderr: {}",
        trap.status,
        String::from_utf8_lossy(&trap.stderr)
    );
    assert!(
        shim_log.is_file(),
        "positive control failed: hostile shim did not record invocation"
    );
    fs::remove_file(&shim_log).unwrap();

    // Workspace with multi-level glob `members` and glob `exclude` so BOTH:
    // - `whizzler budget` delegates via `cargo_metadata` (`cargo_bin: None`), and
    // - `whizzler build` from the member subdir hits `FastLayout::Ambiguous` -> `cargo_metadata_with_cargo`.
    let ws = sb.root.join("ws");
    sb.write(
        "ws/Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*/*\"]\nexclude = [\"ignored/*\"]\n",
    );
    sb.write(
        "ws/crates/group/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    sb.write(
        "ws/crates/group/app/src/main.rs",
        "fn main() { println!(\"shim-bypass-ok\"); }\n",
    );
    let app_dir = ws.join("crates/group/app");

    // 1. `whizzler help build` (exercises `chores/help_cmd.rs` -> `resolve_cargo_executable`).
    let help = run_whizzler_with_poisoned_path(&sb, &app_dir, &poisoned_path, &shim_log, ["help", "build"]);
    assert!(
        help.status.success(),
        "whizzler help build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&help.stdout),
        String::from_utf8_lossy(&help.stderr)
    );
    assert!(
        String::from_utf8_lossy(&help.stdout).contains("build"),
        "expected cargo build help text in stdout"
    );
    assert_hostile_shim_untouched(&shim_log, "whizzler help build");

    // 2. `whizzler budget --dir <ws> --format json` (exercises `cargo_metadata` with `cargo_bin: None`).
    let budget = run_whizzler_with_poisoned_path(
        &sb,
        &ws,
        &poisoned_path,
        &shim_log,
        ["budget", "--dir", ws.to_str().unwrap(), "--format", "json"],
    );
    assert!(
        budget.status.success(),
        "whizzler budget failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&budget.stdout),
        String::from_utf8_lossy(&budget.stderr)
    );
    let budget_json: serde_json::Value =
        serde_json::from_slice(&budget.stdout).expect("budget JSON parses");
    assert_eq!(budget_json["crates_total"], 1, "expected 1 workspace crate in budget JSON: {budget_json}");
    assert_hostile_shim_untouched(&shim_log, "whizzler budget");

    // 3. `whizzler build` from ambiguous member dir (exercises `toolchain/pick.rs`,
    //    `cargo_layout_for_build_full` ambiguous fallback, and full Cargo build).
    let build = run_whizzler_with_poisoned_path(&sb, &app_dir, &poisoned_path, &shim_log, ["build"]);
    assert!(
        build.status.success(),
        "whizzler build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert_hostile_shim_untouched(&shim_log, "whizzler build");

    let app_bin = ws.join(format!("target/debug/app{EXE_SUFFIX}"));
    let run = Command::new(&app_bin).output().expect("execute built app");
    assert!(run.status.success(), "built app exited non-zero");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "shim-bypass-ok");
}
